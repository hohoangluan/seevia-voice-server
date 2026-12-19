"""Làn C — Navigation Realtime (§11): JPEG -> hazard model -> luật mức -> cảnh báo.

Đường nóng nhất của hệ thống (mục tiêu khung -> bíp <= 300 ms), nên:
- chỉ xử lý khung MỚI NHẤT (`_Mailbox`), khung cũ bị đè chứ không xếp hàng;
- server chỉ gửi mã mức + hướng; kính phát âm từ flash, không qua TTS.

Câu nói của làn D (kết quả mở lộ trình trên điện thoại) đẩy vào
`session.outbox` và được đọc qua cùng WebSocket, không chặn vòng cảnh báo.
"""

import asyncio
import contextlib
import contextvars
import logging
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from weakref import WeakValueDictionary

import cv2
import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect

import config
from lanes.ocr_live import _Mailbox, receive_frames
from live import ego_motion, hazard, hazard_audio, hazard_label, protocol
from live.session import LiveSession, OutboxLine, sessions
from live.ws_adapter import LiveSocket
from pipeline import image_quality, speech, usage_sessions

logger = logging.getLogger("blind_assist")

_FRAME_WORKERS = 4
_FRAME_POOL = ThreadPoolExecutor(max_workers=_FRAME_WORKERS, thread_name_prefix="hazard")
# Mỗi loop dùng semaphore riêng. Các runner còn sống giữ chung một tham chiếu.
_slots: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakValueDictionary()


def _decode(jpeg: bytes) -> np.ndarray | None:
    if not jpeg:
        return None
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def _ego_meter() -> ego_motion.EgoMeter | ego_motion.AreaEgoMeter | None:
    if config.HAZARD_LOGIC == "predict":
        return ego_motion.EgoMeter()
    if config.HAZARD_LOGIC == "area" and config.HAZARD_AREA_V2 and config.HAZARD_EARLY_WARNING == "adaptive":
        return ego_motion.AreaEgoMeter()
    return None


def process_frame(
    det, tracker: hazard.HazardTracker, jpeg: bytes, t: float | None = None,
    meter: ego_motion.EgoMeter | ego_motion.AreaEgoMeter | None = None,
) -> tuple[hazard.Hazard, list[hazard.Detection], tuple[int, int]]:
    """-> (hazard, detections của khung, (rộng, cao) ảnh đã giải mã); hazard.levels là mức từng detection.

    `t` là mốc nhận khung. Mỗi phiên giữ một bộ đo chuyển động riêng.
    """
    bgr = _decode(jpeg)
    if bgr is None:
        if isinstance(meter, ego_motion.AreaEgoMeter):
            meter.reset()
        return hazard.Hazard(0, image_rejection=image_quality.SCENE_UNCLEAR), [], (0, 0)
    size = (bgr.shape[1], bgr.shape[0])
    # Khung mờ/tối vẫn chạy YOLO và luật cảnh báo: bỏ khung làm tụt recall vật cản (Obstacle-Dataset 76,7 % -> 75,5 %)
    # mà không bớt bíp nào trong replay 11/12. Cổng chỉ dùng để báo "đang không nhìn rõ".
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    reason = image_quality.scene_reject_reason(gray)
    if isinstance(meter, ego_motion.AreaEgoMeter):
        if reason is not None:
            meter.reset()
            ego = ego_motion.Ego(0.0, 0.0, False)
        else:
            try:
                ego = meter.measure(gray, t)
            except cv2.error:
                # Đo nền là tín hiệu bổ sung, lỗi không được ngắt cảnh báo.
                meter.reset()
                ego = ego_motion.Ego(0.0, 0.0, False)
                logger.warning("Không đo được chuyển động nền ở khung này")
    else:
        ego = meter.measure(bgr) if meter is not None else None
    detections = det.detect(bgr)
    result = tracker.assess(detections, t, ego)
    result.image_rejection = reason
    return result, detections, size


def _det_frame(result: hazard.Hazard, detections: list[hazard.Detection], size: tuple[int, int], sent: bool) -> dict:
    """Khung debug `det` cho trang demo: hộp chuẩn hoá 0..1 + mức từng hộp."""
    levels = result.levels or [0] * len(detections)
    names = getattr(result, "names", None)
    if names is None:
        names = [d.kind for d in detections]
    return {
        "t": "det", "w": size[0], "h": size[1],
        "boxes": [{"kind": name, "score": round(d.score, 3), "box": [round(v, 4) for v in d.box], "level": lvl}
                  for d, lvl, name in zip(detections, levels, names) if name is not None],
        "hazard": {"level": result.level, "dir": result.dir, "kind": result.kind} if result.level else None,
        "sent": sent,
    }


HAZARD_QUIET_S = 1.5  # sau hazard mức >= 2, chừng này giây im lặng mới được nói tiếp
_HIGH_LEVEL = 2
_VISIBILITY_NOTICE = "Cảnh báo đang không nhìn rõ phía trước."
_VISIBILITY_AFTER_S = 3.0
_VISIBILITY_REPEAT_S = 30.0
_VISIBILITY_FRAME_GAP_S = 1.5
NAV_AUTO_OFF = "Đã tự tắt cảnh báo vật cản sau 30 phút."
STATIC_SPEECH = (_VISIBILITY_NOTICE, NAV_AUTO_OFF)


class _Visibility:
    def __init__(self) -> None:
        self._since: float | None = None
        self._last_frame = -float("inf")
        self._last_notice = -float("inf")
        self._last_clear = -float("inf")

    def no_frame(self, opened: float, now: float) -> OutboxLine | None:
        """Socket còn mở nhưng camera chưa gửi ảnh hoặc đã ngừng gửi."""
        if now - max(opened, self._last_frame) < _VISIBILITY_AFTER_S:
            return None
        if now - self._last_notice < _VISIBILITY_REPEAT_S:
            return None
        self._last_notice = now
        last_clear = self._last_clear
        return OutboxLine(
            _VISIBILITY_NOTICE,
            current=lambda: self._last_clear == last_clear,
            expires_at=now + _VISIBILITY_REPEAT_S,
        )

    def observe(self, rejected: bool, arrived: float) -> OutboxLine | None:
        gap = arrived - self._last_frame
        self._last_frame = arrived
        if not rejected:
            self._last_clear = arrived
            self._since = None
            return None
        if self._since is None or gap > _VISIBILITY_FRAME_GAP_S:
            self._since = arrived
        since = self._since
        if arrived - since < _VISIBILITY_AFTER_S or arrived - self._last_notice < _VISIBILITY_REPEAT_S:
            return None
        self._last_notice = arrived
        return OutboxLine(
            _VISIBILITY_NOTICE,
            current=lambda: self._since == since and time.monotonic() - self._last_frame <= _VISIBILITY_FRAME_GAP_S,
            expires_at=arrived + _VISIBILITY_REPEAT_S,
        )


class _HazardClock:
    """Lần cuối thấy hazard mức >= 2. Dùng chung vòng cảnh báo và người đọc `outbox`."""

    def __init__(self) -> None:
        self._last_high = -1e9

    def mark(self) -> None:
        self._last_high = time.monotonic()

    def quiet(self) -> bool:
        return time.monotonic() - self._last_high >= HAZARD_QUIET_S


async def _speak_outbox(ws: WebSocket, session: LiveSession, clock: _HazardClock | None = None) -> None:
    """Đọc `session.outbox` qua socket nhưng nhường đường cho cảnh báo vật cản.

    Trên `WS /v2/session` khung hazard và audio trả lời dùng chung một socket (khoá gửi
    chỉ giữ từng khung nên hazard chen được giữa hai khối 0x02). Người khiếm thị đang
    nghe đọc lệnh thì tiếng đó không được che mất "xe máy phía trước": có hazard mức >= 2
    trong HAZARD_QUIET_S thì chưa nói, và đang nói thì dừng ngay, đưa câu về đầu hàng
    (đọc lại cả câu khi yên — thà nghe lại còn hơn nghe cụt).
    """
    clock = clock or _HazardClock()
    retry: str | OutboxLine | None = None
    while not session.closed.is_set():
        text = retry
        retry = None
        if text is None:
            try:
                text = session.outbox.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.1)
                continue
        if isinstance(text, OutboxLine) and not text.valid():
            continue
        if not clock.quiet():
            retry = text
            await asyncio.sleep(0.05)
            continue
        # Trên `/v2/session`: một kênh audio có thứ tự — chờ câu trả lời/kết quả đang phát xong (khoá FIFO),
        # rồi nói trọn câu. Cảnh báo không qua khoá nên vẫn tới ngay.
        async with getattr(ws, "audio_lock", None) or contextlib.nullcontext():
            if not clock.quiet():  # trong lúc chờ khoá có hazard mức >= 2
                retry = text
                continue
            item = text if isinstance(text, OutboxLine) else None
            if item is not None and not item.valid():
                continue
            if item is not None and (debug := getattr(ws, "debug", None)) is not None:
                debug({"t": "say", "turn": "navigation", "text": item.text})
            async with contextlib.aclosing(speech.adpcm_stream([item.text if item else text])) as stream:
                async for chunk in stream:
                    if item is not None and not item.valid():
                        break
                    if not clock.quiet():
                        retry = text
                        break
                    await ws.send_bytes(protocol.audio(chunk))
                else:
                    if item is not None and item.sent is not None:
                        item.sent.set()


async def _send_hazard(ws: WebSocket | LiveSocket, alert: hazard.Hazard) -> None:
    if isinstance(ws, LiveSocket):
        # Sự kiện nội bộ: /v2/session mở cửa sổ yên lặng rồi đổi thành clip âm thanh, không gửi JSON tới kính.
        await ws.send_text(protocol.hazard(alert.level, alert.dir, alert.kind))
    else:
        await hazard_audio.send(ws, alert.level, alert.dir, alert.kind)


async def run(ws: WebSocket, session: LiveSession) -> None:
    box = _Mailbox()
    receiver = asyncio.create_task(receive_frames(ws, box, session))
    clock = _HazardClock()
    talker = asyncio.create_task(_speak_outbox(ws, session, clock))
    debug = getattr(ws, "debug", None)  # chỉ có trên LiveSocket của phiên bật debug (demo)
    tracker, anti = hazard.make_tracker(), hazard.make_anti()
    labels = hazard_label.make()
    if labels is not None:
        tracker.verify_labels = True
    visibility = _Visibility()
    meter = _ego_meter()
    loop = asyncio.get_running_loop()
    slots = _slots.get(loop)
    if slots is None:
        slots = _slots[loop] = asyncio.Semaphore(_FRAME_WORKERS)
    frames, total_ms = 0, 0.0
    try:
        det = hazard.detector()
        camera_size = config.HAZARD_CAM_SIZE
        quality = 15 if camera_size == "qvga" else 12
        await ws.send_text(protocol.cam(camera_size, config.HAZARD_CAM_FPS, quality, mode="nav"))
        opened = time.monotonic()
        while not box.closed and not session.closed.is_set():
            if config.NAV_MAX_S > 0 and time.monotonic() - opened >= config.NAV_MAX_S:
                # 12/12 người dùng chốt: không tắt thì 30 phút sau mới tự tắt (pin kính + camera).
                logger.info("Nav live: tự tắt sau %.0f phút", config.NAV_MAX_S / 60)
                usage_sessions.close_kind(session.device, "alert_mode", "timeout")
                told = asyncio.Event()
                session.outbox.put(OutboxLine(NAV_AUTO_OFF, current=lambda: True, sent=told))
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(told.wait(), 8.0)
                session.closed.set()
                break
            if not await box.ready(0.5):
                if not box.closed and not session.closed.is_set():
                    if notice := visibility.no_frame(opened, time.monotonic()):
                        session.outbox.put(notice)
                continue
            started = time.perf_counter()
            # Chờ worker trước khi lấy JPEG để khung đến trong lúc chờ được ưu tiên.
            async with slots:
                frame = box.pop()
                if frame is None or det is None or box.closed or session.closed.is_set():
                    continue
                if labels is not None:
                    tracker.label_wait_s = labels.hold_s(box.taken_at)
                ctx = contextvars.copy_context()
                result, detections, size = await loop.run_in_executor(
                    _FRAME_POOL, ctx.run, process_frame, det, tracker, frame, box.taken_at, meter)
            if box.closed or session.closed.is_set():
                break
            session.latest_nav_frame = (box.taken_at, frame)
            rejected = result.image_rejection is not None
            if notice := visibility.observe(rejected, box.taken_at):
                session.outbox.put(notice)
            alert = anti.decide(result)
            # Vật mới lộ ra có thể được xác nhận lúc chọn bíp dù mức diện tích còn thấp.
            if result.level >= _HIGH_LEVEL or (alert is not None and alert.level >= _HIGH_LEVEL):
                clock.mark()  # TRƯỚC khi gửi: audio outbox phải dừng ngay, hazard đi trước
            if alert is not None:
                await _send_hazard(ws, alert)
                logger.info("hazard level=%d dir=%s kind=%s", alert.level, alert.dir, alert.kind)
                usage_sessions.alert_for(session.device, alert.level)  # chỉ cảnh báo đã phát (sau chống làm phiền)
            if debug is not None and size[0]:  # SAU hazard, không chờ gửi; JPEG hỏng (0x0) thì bỏ khung
                if alert is not None:
                    alert.levels = result.levels
                    alert.names = getattr(result, "names", None)
                debug({**_det_frame(alert or result, detections, size, alert is not None), protocol.DEBUG_JPEG: frame})
            if labels is not None:
                labels.offer(frame, result, box.taken_at)
            frames += 1
            total_ms += (time.perf_counter() - started) * 1000
        # "Tắt cảnh báo": báo kính tắt camera live. Không xét `box.closed`: kính vẫn stream nên luồng nhận
        # thoát ở khung kế tiếp và đặt cờ đó trước vòng này -> trước đây `end` không bao giờ được gửi.
        if session.closed.is_set() and not box.disconnected:
            await ws.send_text(protocol.end())
    except (WebSocketDisconnect, RuntimeError) as exc:
        logger.info("Nav live: kính ngắt kết nối (%r)", exc)
    finally:
        receiver.cancel()
        talker.cancel()
        if labels is not None:
            await labels.close()
        sessions.release(session)
        if frames:
            logger.info("Nav live: %d khung, xử lý trung bình %.1f ms", frames, total_ms / frames)
