"""Làn C — Navigation Realtime (§11): khung QVGA -> hazard model -> luật mức -> JSON.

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
from live import ego_motion, hazard, protocol
from live.session import LiveSession, OutboxLine, sessions
from pipeline import speech, usage_sessions

logger = logging.getLogger("blind_assist")

_FRAME_WORKERS = 4
_FRAME_POOL = ThreadPoolExecutor(max_workers=_FRAME_WORKERS, thread_name_prefix="hazard")
# Mỗi loop dùng semaphore riêng. Các runner còn sống giữ chung một tham chiếu.
_slots: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakValueDictionary()


def _decode(jpeg: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def process_frame(
    det, tracker: hazard.HazardTracker, jpeg: bytes, t: float | None = None,
    meter: "ego_motion.EgoMeter | None" = None,
) -> tuple[hazard.Hazard, list[hazard.Detection], tuple[int, int]]:
    """-> (hazard, detections của khung, (rộng, cao) ảnh đã giải mã); hazard.levels là mức từng detection.

    `t` = mốc thời gian lúc nhận khung (cho Kalman của predict), `meter` = đo chuyển động đầu (chỉ khi predict).
    """
    bgr = _decode(jpeg)
    if bgr is None:
        return hazard.Hazard(0), [], (0, 0)
    ego = meter.measure(bgr) if meter is not None else None
    detections = det.detect(bgr)
    return tracker.assess(detections, t, ego), detections, (bgr.shape[1], bgr.shape[0])


def _det_frame(result: hazard.Hazard, detections: list[hazard.Detection], size: tuple[int, int], sent: bool) -> dict:
    """Khung debug `det` cho trang demo: hộp chuẩn hoá 0..1 + mức từng hộp."""
    levels = result.levels or [0] * len(detections)
    return {
        "t": "det", "w": size[0], "h": size[1],
        "boxes": [{"kind": d.kind, "score": round(d.score, 3), "box": [round(v, 4) for v in d.box], "level": lvl}
                  for d, lvl in zip(detections, levels)],
        "hazard": {"level": result.level, "dir": result.dir, "kind": result.kind} if result.level else None,
        "sent": sent,
    }


HAZARD_QUIET_S = 1.5  # sau hazard mức >= 2, chừng này giây im lặng mới được nói tiếp
_HIGH_LEVEL = 2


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
        # rồi nói trọn câu. Khung JSON hazard không qua khoá nên vẫn tới ngay.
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


async def run(ws: WebSocket, session: LiveSession) -> None:
    box = _Mailbox()
    receiver = asyncio.create_task(receive_frames(ws, box, session))
    clock = _HazardClock()
    talker = asyncio.create_task(_speak_outbox(ws, session, clock))
    det = hazard.detector()
    debug = getattr(ws, "debug", None)  # chỉ có trên LiveSocket của phiên bật debug (demo)
    tracker, anti = hazard.make_tracker(), hazard.make_anti()
    meter = ego_motion.EgoMeter() if config.HAZARD_LOGIC == "predict" else None
    loop = asyncio.get_running_loop()
    slots = _slots.get(loop)
    if slots is None:
        slots = _slots[loop] = asyncio.Semaphore(_FRAME_WORKERS)
    frames, total_ms = 0, 0.0
    try:
        # Giữ "qvga": firmware đoán kiểu live theo cỡ khi `cam` không đi kèm reply (nav bật lại sau OCR) —
        # "vga" bị coi là OCR, tự dừng sau 45 s / khi bấm nút => tắt cảnh báo âm thầm. Muốn VGA (model
        # 11n 480: recall 0,373 -> 0,458) phải sửa firmware trước. Đo 08/12: docs/2026-12-08-ban-giao.md.
        await ws.send_text(protocol.cam("qvga", 8, quality=15))
        while not box.closed and not session.closed.is_set():
            if not await box.ready(0.5):
                continue
            started = time.perf_counter()
            # Chờ worker trước khi lấy JPEG để khung đến trong lúc chờ được ưu tiên.
            async with slots:
                frame = box.pop()
                if frame is None or det is None or box.closed or session.closed.is_set():
                    continue
                ctx = contextvars.copy_context()
                result, detections, size = await loop.run_in_executor(
                    _FRAME_POOL, ctx.run, process_frame, det, tracker, frame, box.taken_at, meter)
            if box.closed or session.closed.is_set():
                break
            if result.level >= _HIGH_LEVEL:
                clock.mark()  # TRƯỚC khi gửi: audio outbox phải dừng ngay, hazard đi trước
            # Mức dưới HAZARD_MIN_LEVEL coi như an toàn: không tới AntiAnnoy, không gửi kính.
            sent = anti.step(result.level if result.level >= config.HAZARD_MIN_LEVEL else 0, result.urgent)
            if sent:
                await ws.send_text(protocol.hazard(result.level, result.dir, result.kind))
                logger.info("hazard level=%d dir=%s kind=%s", result.level, result.dir, result.kind)
                usage_sessions.alert_for(session.device, result.level)  # chỉ cảnh báo đã phát (sau chống làm phiền)
            if debug is not None and size[0]:  # SAU hazard, không chờ gửi; JPEG hỏng (0x0) thì bỏ khung
                debug({**_det_frame(result, detections, size, bool(sent)), protocol.DEBUG_JPEG: frame})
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
        sessions.release(session)
        if frames:
            logger.info("Nav live: %d khung, xử lý trung bình %.1f ms", frames, total_ms / frames)
