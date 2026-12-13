"""Làn B — OCR Realtime (§10): căn khung qua WS -> chụp UXGA -> Gemma -> TTS.

Đường nhanh: ảnh buffer UXGA chụp lúc bấm nút đã đạt chuẩn căn khung (chạy
detector lúc prewarm) thì đọc luôn ngay trong response `/v2/turn`, không mở
WebSocket — bỏ hẳn vòng căn khung lẫn một lần chụp nữa.
"""

import asyncio
import contextlib
import io
import logging
import math
import re
import time
from collections.abc import AsyncIterator

import cv2
import numpy as np
from PIL import Image
from starlette.websockets import WebSocket, WebSocketDisconnect

import config
from handlers import read_money
from lanes import general, repeat_guard
from live import protocol, text_align
from live.session import LiveSession, sessions
from models import llm
from models.ocr import prompts
from pipeline import conversation, image_quality, speech, turn_audit, usage_sessions, usage_turn
from pipeline.usage_tasks import tracker
from pipeline.image_buffer import resize_jpeg
from services import llm_usage

logger = logging.getLogger("blind_assist")

_SUMMARIZE = prompts._COMMON + (
    "Tóm tắt nội dung chính của văn bản trong ảnh bằng tiếng Việt, 2 đến 4 câu "
    "ngắn, dễ nghe. Giữ đúng mọi con số, tên riêng, ngày tháng quan trọng."
)
NO_TEXT = "Không thấy chữ nào đọc được."
_NO_TEXT = NO_TEXT
_NO_TEXT_EARLY_S = 4.0
_BLANK_CUE_GAP_S = 8.0   # chế độ đọc chữ bền: không thấy chữ thì nhắc "nhìn quanh" thưa thế này
_REARM_COOLDOWN_S = 3.0  # sau khi đọc xong, chừng này giây mới nhận khung chữ mới
_THUMB_CHANGE = 25.0     # chênh lệch trung bình (thang 0-255) của ảnh thu nhỏ coi là chữ mới
_NO_TEXT_MAX_FRAME_GAP_S = 1.0
# Nói SAU câu trả lời khi có chữ số model đọc kém chắc (xác suất token < OCR_DIGIT_HEDGE_PROB).
# Đo dev 2026-10-21 (SROIE + ViTextVQA, 424 câu có số): AUROC 0,82; τ 0,9 bắt ~1/3 số đọc sai, gắn
# cảnh báo cho ~5 % câu — vẫn đọc số (không mất câu đúng), chỉ báo người mù nên kiểm lại.
DIGIT_HEDGE = "Có con số tôi đọc chưa chắc, bạn đưa lại gần để tôi đọc lại."
# Báo thoát chế độ cho người chỉ nghe (2-3 từ; dựng sẵn qua STATIC_SPEECH). Nói SAU nội dung chính, chỉ khi OCR live
# tự kết thúc: huỷ bằng lượt mới, kính ngắt kết nối hay phiên bị thay thì im (đã có việc khác đang nói).
EXIT_READ = "Thoát đọc chữ."
EXIT_MONEY = "Thoát đọc tiền."
READ_FAILED = "Chưa đọc được, bạn thử lại nhé."
# Nhánh Gemini (9router) không có logprobs: dặn model tự chấm độ chắc của các con số ở dòng cuối, như đọc tiền
# (`read_money.ALT_TAIL`). Dòng này bị cắt khỏi lời đọc; < OCR_ALT_MIN_CONF mới thêm DIGIT_HEDGE.
CONF_TAIL = (
    "\n\nSau khi đọc xong, nếu nội dung có con số (giá, số điện thoại, ngày giờ, mã, số nhà, số phòng), thêm MỘT dòng "
    "cuối đúng dạng [[chắc: N]]. N từ 0 đến 100 là bạn chắc bao nhiêu phần trăm rằng MỌI con số đã đọc đúng từng chữ "
    "số; chữ số mờ, nhỏ, bị che hoặc phân vân giữa hai chữ số (3/8, 1/7, 0/6) thì cho N thấp. "
    "Nếu trong ảnh có con số mà bạn bỏ qua không đọc vì không rõ, vẫn thêm dòng này với N thấp (dưới 50). "
    "Ảnh không có con số nào thì không thêm dòng này."
)
_CONF_RE = re.compile(r"\[\[[^\d\]]*(\d{1,3})")
STATIC_SPEECH: tuple[str, ...] = (EXIT_READ, EXIT_MONEY, READ_FAILED, NO_TEXT)
# Ảnh lượt tối/mờ: chờ khung live đủ sáng chừng này. Đo trên kính 11/12: đổi độ phân giải xong cảm biến còn ra khung
# tối ~1 s, bấm nút lúc đang đi đường có khi tới ~4 s.
_FRAME_RECOVERY_S = 5.0
_HOLD_FLASH_S = 0.65  # clip v2: 9802 mẫu ở 16 kHz, thêm một ít thời gian khởi phát

def last_text(device: str) -> str | None:
    return conversation.last_ocr(conversation.ledger(device).turns())


def _remember(device: str, text: str) -> None:
    conversation.ledger(device).append(
        conversation.Turn(time.monotonic(), "ocr", "B", "", text[:4500], text[:4500]),
    )


def _prompt(mode: str) -> str:
    if mode == "summarize":
        return _SUMMARIZE
    if mode == "money":
        return read_money._PROMPT
    if mode in ("raw", "specialized"):  # dùng lại đúng văn bản prompt của models/ocr/prompts.py
        return prompts.build(mode)
    return prompts.build("normal")


def pick_image(hi_res: bytes | None, fallback_jpeg: bytes | None, best_vga: bytes | None) -> bytes | None:
    """Hết trần căn khung mà chưa có ảnh UXGA mới: ưu tiên UXGA buffer (đọc chữ rõ hơn
    hẳn VGA), VGA căn khung tốt nhất chỉ là phương án cuối."""
    return hi_res or fallback_jpeg or best_vga


async def _strip_confidence(pieces: AsyncIterator[str], conf: list[int | None]) -> AsyncIterator[str]:
    """Cắt dòng "[[chắc: N]]" ở cuối lời đọc (đọc ra TTS thì thành tiếng) và ghi N vào `conf[0]`. Giữ lại từ "[[" trở
    đi tới hết luồng nên không lộ nửa dấu; "[" lẻ không phải dấu thì nhả ra khi hết luồng."""
    held = ""
    async for piece in pieces:
        text, held = held + piece, ""
        i = text.find("[[")
        if i >= 0:
            text, held = text[:i], text[i:]
        elif text.endswith("["):
            text, held = text[:-1], "["
        if text:
            yield text
    if held.startswith("[["):
        m = _CONF_RE.match(held)
        if m:
            conf[0] = int(m.group(1))
    elif held:
        yield held


async def read_image(jpeg: bytes, mode: str, device: str) -> AsyncIterator[str]:
    """Ảnh high-res -> từng mảnh text đọc lên. Lưu `last_text` khi xong."""
    if mode == "money":
        reason = await asyncio.to_thread(read_money.frame_rejection, jpeg)
    else:
        reason = await asyncio.to_thread(image_quality.lane_b_reject_reason, "ocr", jpeg)
    if reason is not None:
        yield reason
        return
    image = await asyncio.to_thread(resize_jpeg, jpeg, config.LLM_OCR_IMAGE_MAX_SIDE, 90)
    if mode == "money" and config.MONEY_MODE == "choice":
        async for piece in read_money.read_choice([image]):
            yield piece
        return
    message = llm.user_message(_prompt(mode), image)
    digit_probs: list[float] = []
    got_logprobs = [False]

    def seen(items: list[dict]) -> None:
        got_logprobs[0] = True
        digit_probs.extend(math.exp(it["logprob"]) for it in items
                           if it.get("logprob") is not None and any(c.isdigit() for c in it.get("token", "")))

    hedge = config.OCR_DIGIT_HEDGE_PROB > 0
    conf: list[int | None] = [None]
    with llm_usage.purpose("ocr"):
        extra = {"alt_tail": CONF_TAIL} if hedge else {}
        stream = llm.stream_chat([message], max_tokens=1024, temperature=0.0, on_logprobs=seen if hedge else None,
                                 **extra)
    head, released, reply, so_far = "", False, [], ""
    peek = len(prompts.NO_TEXT_SENTINEL) + 4
    async with contextlib.aclosing(_strip_confidence(speech.clean_model_stream(stream), conf)) as clean:
        async for piece in clean:
            so_far += piece
            if repeat_guard.cut_point(so_far) is not None:
                logger.warning("đọc chữ: Gemma lặp vòng (%d ký tự) -> dừng", len(so_far))
                break
            if released:
                reply.append(piece)
                yield piece
                continue
            head += piece
            if len(head.strip()) > peek:
                released = True
                reply.append(head)
                yield head
    if not released:
        if head.strip().strip(".").strip() == prompts.NO_TEXT_SENTINEL or not head.strip():
            capture = conversation.current_capture.get()
            if capture is not None:
                capture.resolve("", "NO_TEXT")
            yield _NO_TEXT
            return
        reply.append(head)
        yield head
    text = "".join(reply).strip()
    if hedge and digit_probs and min(digit_probs) < config.OCR_DIGIT_HEDGE_PROB:
        logger.info("đọc chữ: chữ số kém chắc (p min %.3f) -> cảnh báo", min(digit_probs))
        yield " " + DIGIT_HEDGE
    elif hedge and not got_logprobs[0] and (any(c.isdigit() for c in text) or conf[0] is not None):
        # Nhánh không trả logprobs (Gemini qua 9router): model tự chấm độ chắc ở dòng cuối. Thiếu dòng đó (model
        # bỏ qua lời dặn) = không biết chữ số chắc đến đâu -> vẫn cảnh báo.
        if conf[0] is None or conf[0] < config.OCR_ALT_MIN_CONF:
            logger.info("đọc chữ: tự chấm độ chắc %s < %d -> cảnh báo", conf[0], config.OCR_ALT_MIN_CONF)
            yield " " + DIGIT_HEDGE
        else:
            logger.info("đọc chữ: tự chấm độ chắc %d -> không cảnh báo", conf[0])
    if text and mode != "money":
        capture = conversation.current_capture.get()
        if capture is not None:
            capture.resolve(text, "success")
        else:
            _remember(device, text)


async def read_money_frame(jpeg: bytes, min_prob: float) -> tuple[str, list[tuple[str, float]] | None]:
    """Đọc tiền đúng MỘT khung (cỡ ảnh như `read_image`): (câu nói, top-2 nhãn; None khi lỗi mạng/model)."""
    reason = await asyncio.to_thread(read_money.frame_rejection, jpeg)
    if reason is not None:
        return reason, []
    image = await asyncio.to_thread(resize_jpeg, jpeg, config.LLM_OCR_IMAGE_MAX_SIDE, 90)
    return await read_money.read_ranked(image, min_prob)


def _timed_ocr(pieces, attempt_id: str | None):
    """Đo thời gian xử lý OCR (bắt đầu đọc ảnh -> mảnh chữ đầu tiên) cho thống kê, không giữ chữ.

    Không đo (không có lượt) hoặc nguồn không phải async iterator (test thay `spoken` bằng list): trả nguyên.
    """
    if attempt_id is None or not hasattr(pieces, "__aiter__"):
        return pieces
    return _timed_async(pieces, attempt_id)


async def _timed_async(pieces: AsyncIterator[str], attempt_id: str) -> AsyncIterator[str]:
    started = time.monotonic()
    first = True
    async for piece in pieces:
        if first:
            first = False
            tracker.mark(attempt_id, processing_ms=int((time.monotonic() - started) * 1000))
        yield piece


def spoken(jpeg: bytes, mode: str, device: str) -> AsyncIterator[str]:
    """`read_image` với câu đầu cắt ngắn (<= 8 từ) để TTS đọc ngay, như làn chat.

    Gemma ra token đầu sau ~0,2 s nhưng câu đầu của một trang sách thường dài; TTS chỉ
    bắt đầu khi gặp dấu hết câu nên phải chờ cả câu dài sinh xong.
    """
    return general.short_first_sentence(read_image(jpeg, mode, device))


def _thumb(gray) -> "np.ndarray":
    return cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _changed(last: "np.ndarray", gray) -> bool:
    """Khung hiện tại khác hẳn khung vừa đọc (tới chữ mới) hay vẫn là chữ cũ."""
    return float(np.abs(_thumb(gray) - last).mean()) >= _THUMB_CHANGE


def _jpeg_size(jpeg: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(jpeg)) as image:
            return image.size
    except Exception:  # noqa: BLE001
        return 0, 0


class _Mailbox:
    """Chỉ giữ khung MỚI NHẤT: xử lý chậm thì bỏ khung cũ, không xếp hàng trễ dần."""

    def __init__(self) -> None:
        self.frame: bytes | None = None
        self.received_at = 0.0  # lúc `put` khung đang giữ
        self.stream_since = 0.0
        self.frame_w = 0        # bề rộng khung đang giữ (chỉ biết khi đang chờ ảnh `capture`)
        self.want_width = 0     # > 0: đang chờ ảnh nét rộng >= số này (xem `expect`)
        self.taken_at = 0.0     # lúc NHẬN của khung `take` vừa trả (khác lúc xử lý khi vòng lặp bận)
        self.taken_stream_since = 0.0
        self.event = asyncio.Event()
        self.closed = False        # luồng nhận đã dừng (kính ngắt HOẶC phiên đóng)
        self.disconnected = False  # chỉ khi kính ngắt: khi đó không gửi gì nữa

    def expect(self, min_width: int) -> None:
        """Đặt TRƯỚC khi gửi `capture` (0 = hết chờ): ảnh nét tới sát khung live không bị bỏ theo trần fps,
        và khung nhỏ hơn không đè lên ảnh nét đã về mà vòng đọc chưa kịp lấy."""
        self.want_width = max(0, min_width)

    def put(self, frame: bytes, width: int = 0) -> None:
        if self.want_width and self.frame is not None and self.frame_w >= self.want_width > width:
            return  # ảnh nét đang chờ lấy: khung live nhỏ không được đè
        self.frame = frame
        self.frame_w = width
        now = time.monotonic()
        if not self.received_at or now - self.received_at > _NO_TEXT_MAX_FRAME_GAP_S:
            self.stream_since = now
        self.received_at = now
        self.event.set()

    async def ready(self, timeout: float) -> bool:
        try:
            async with asyncio.timeout(timeout):
                await self.event.wait()
        except asyncio.TimeoutError:
            return False
        return True

    def pop(self) -> bytes | None:
        self.event.clear()
        frame, self.frame, self.frame_w = self.frame, None, 0
        self.taken_at = self.received_at
        self.taken_stream_since = self.stream_since
        return frame

    async def take(self, timeout: float) -> bytes | None:
        return self.pop() if await self.ready(timeout) else None


class _LiveAudit:
    """Lưu mẫu khung live vào hồ sơ lượt đã mở phiên (`turn_audit`): `LIVE_AUDIT_FPS` khung/giây + mọi ảnh nét `capture`,
    tối đa `LIVE_AUDIT_MAX_FRAMES` ảnh. Tên `live-<chế độ>-<ms từ lúc mở>.jpg`; chế độ: nav | ocr | find."""

    def __init__(self, session: LiveSession) -> None:
        self.audit = turn_audit.current() if config.LIVE_AUDIT_FPS > 0 else None
        self.kind = "find" if session.params.get("find_text") else session.mode
        self.gap = 1.0 / config.LIVE_AUDIT_FPS if config.LIVE_AUDIT_FPS > 0 else 0.0
        self.t0 = time.monotonic()
        self.last = -math.inf
        self.saved = 0

    def offer(self, frame: bytes, now: float, capture: bool) -> None:
        if self.audit is None or self.saved >= config.LIVE_AUDIT_MAX_FRAMES:
            return
        if not capture and now - self.last < self.gap:
            return
        self.last = now
        self.saved += 1
        tag = "-capture" if capture else ""
        self.audit.save(f"live-{self.kind}-{int((now - self.t0) * 1000):07d}{tag}.jpg", frame)


async def receive_frames(ws: WebSocket, box: _Mailbox, session: LiveSession) -> None:
    min_gap = 1.0 / config.LIVE_MAX_FPS if config.LIVE_MAX_FPS > 0 else 0.0
    last = 0.0
    keep = _LiveAudit(session)
    try:
        while not session.closed.is_set():
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                box.disconnected = True
                break
            data = msg.get("bytes")
            if data:
                # Khung quá trần/quá fps: bỏ khung, KHÔNG đóng phiên (Task 9). Đang chờ ảnh `capture` thì không
                # áp trần fps: server gửi `capture` ngay sau một khung live nên ảnh nét hay tới sát khung đó.
                now = time.monotonic()
                if len(data) > config.LIVE_MAX_FRAME_BYTES or (now - last < min_gap and not box.want_width):
                    continue
                last = now
                frame = protocol.parse_frame(data)
                if frame is not None:
                    width = _jpeg_size(frame)[0] if box.want_width else 0
                    box.put(frame, width)
                    keep.offer(frame, now, bool(box.want_width) and width >= box.want_width)
    except (WebSocketDisconnect, RuntimeError):
        box.disconnected = True
    finally:
        box.closed = True
        box.event.set()


async def speak_ws(ws: WebSocket, text) -> None:
    """Text (iterable đồng bộ) -> TTS -> khung 0x02 ADPCM qua WS.

    Trên `/v2/session` giữ khoá audio của phiên (`ws.audio_lock`) trọn câu: kết quả hành động / câu trả lời
    lượt khác xếp hàng sau, không xen vào audio đọc chữ.
    """
    async with getattr(ws, "audio_lock", None) or contextlib.nullcontext():
        async with contextlib.aclosing(speech.adpcm_stream(text)) as chunks:
            async for chunk in chunks:
                await ws.send_bytes(protocol.audio(chunk))


async def _money_retry(ws: WebSocket, box: _Mailbox, session: LiveSession) -> bool | None:
    """Đọc tiền lại MỘT lần sau câu hướng dẫn (final_router._money): bỏ khung trong MONEY_RETRY_SETTLE_S đầu cho người
    dùng chỉnh tay, lấy khung đầu tiên đủ nét (độ nét >= MONEY_BLUR_HINT); hết MONEY_RETRY_TIMEOUT_S thì khung nét nhất
    đã thấy; không có khung nào thì nói "vẫn chưa đọc chắc". Không bao giờ đọc lần thứ hai (người khiếm thị không kẹt vòng lặp).
    Trả True khi đã nói được mệnh giá, False khi "vẫn chưa đọc chắc", None khi phiên đóng trước khi nói xong."""
    await ws.send_text(protocol.cam("vga", 5, mode="ocr"))
    # Đồng hồ tính từ SAU khi gửi `cam` (gửi chậm không được ăn vào thời gian chỉnh tay / hạn đọc).
    started = time.monotonic()
    settle_end, deadline = started + config.MONEY_RETRY_SETTLE_S, started + config.MONEY_RETRY_TIMEOUT_S
    best, best_score = None, -1.0
    rejected = None
    while not box.closed and not session.closed.is_set():
        left = deadline - time.monotonic()
        if left <= 0:
            break
        frame = await box.take(min(0.5, left))
        if frame is None or box.taken_at < settle_end:
            continue  # chưa có khung, hoặc khung NHẬN lúc người dùng còn đang chỉnh tay (không tính lúc xử lý)
        score = await asyncio.to_thread(read_money.blur_score, frame)
        if score is None:
            continue
        if score > best_score:
            reason = await asyncio.to_thread(read_money.frame_rejection, frame)
            if reason is not None:
                rejected = reason
                continue
            best, best_score = frame, score
        if score >= config.MONEY_BLUR_HINT:
            break
    if box.closed or session.closed.is_set():
        return None
    sentence = rejected or read_money.RETRY_FAILED
    if best is not None:
        logger.info("đọc tiền đọc lại: dùng khung nét %.0f (ngưỡng %.0f) sau %.1fs", best_score,
                    config.MONEY_BLUR_HINT, time.monotonic() - started)
        said, _ = await read_money_frame(best, config.MONEY_RETRY_PROB)
        sentence = said if said in read_money.LABELS or said == read_money.NO_MONEY else read_money.RETRY_FAILED
    else:
        logger.info("đọc tiền đọc lại: không có khung nào trong %.1fs", config.MONEY_RETRY_TIMEOUT_S)
    if box.closed or session.closed.is_set():
        return None
    await speak_ws(ws, [sentence])
    if box.closed or session.closed.is_set():
        return None
    capture = session.params.get("conversation_capture")
    success = sentence in read_money.LABELS
    if capture is not None:
        capture.resolve(sentence, "success" if success else "uncertain", spoken=True)
    await speak_ws(ws, [EXIT_MONEY])
    await ws.send_text(protocol.end())
    return success


_SIZE_W = {"svga": 800, **dict(text_align.CAPTURE_SIZES)}


def capture_size_for(boxes, gray_w: int, gray_h: int, native_w: int) -> str:
    """Cỡ `capture` nhỏ nhất cho dòng chữ vừa thấy ở khung live rộng `native_w` (ít byte nhất mà đủ nét)."""
    plan = text_align.plan_read(boxes, gray_w, gray_h, native_w)
    if plan.kind == "capture":
        return plan.size
    return "svga" if plan.kind == "read" else text_align.CAPTURE_SIZES[-1][0]


async def _wait_frame(box: _Mailbox, session: LiveSession, min_width: int,
                      timeout: float) -> tuple[bytes, int, int] | None:
    """Khung ĐẦU TIÊN rộng >= `min_width` trong `timeout` giây; None nếu hết giờ / phiên đóng."""
    deadline = time.monotonic() + timeout
    box.expect(min_width)
    try:
        while not box.closed and not session.closed.is_set():
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            frame = await box.take(min(0.5, left))
            if frame is not None:
                w, h = _jpeg_size(frame)
                if w >= min_width:
                    return frame, w, h
        return None
    finally:
        box.expect(0)


def _debug_capture(debug, frame: bytes, size: str, w: int, h: int, elapsed: float) -> None:
    if debug is not None:
        debug({"t": "ocr", "phase": "captured", "w": w, "h": h, "boxes": [], "cue": None, "capture": True,
               "capture_size": size, "capture_ms": max(0, round(elapsed * 1000)), protocol.DEBUG_JPEG: frame})


async def _request_capture(ws, box: _Mailbox, session: LiveSession, size: str, settle_s: float) -> float | None:
    remaining = await ws.send_text(protocol.cue("hold_still"))
    await asyncio.sleep(max(_HOLD_FLASH_S if remaining is None else remaining, settle_s))
    if box.closed or session.closed.is_set():
        return None
    box.expect(int(_SIZE_W[size] * 0.9))
    started = time.monotonic()
    await ws.send_text(protocol.capture(size))
    await ws.send_text(protocol.cue("shutter"))
    return started


async def _capture_once(ws: WebSocket, box: _Mailbox, session: LiveSession, size: str, settle_s: float = 0.0) -> bytes | None:
    """Đường nhanh khi đã biết chữ nhỏ (final_router._lane_b): xin ĐÚNG MỘT ảnh cỡ `size`, nhắn "Giữ yên." trong lúc
    chờ (clip trong flash). Ảnh tới mà bộ dò không còn thấy chữ (người dùng đã dời tay) thì bỏ, trả None để đọc ảnh lượt.
    Kính 4G đẩy UXGA ~14 s: `OCR_CAPTURE_WAIT_S` chặn trên."""
    capture_started = await _request_capture(ws, box, session, size, settle_s)
    if capture_started is None:
        return None
    captured = await _wait_frame(box, session, int(_SIZE_W.get(size, 1600) * 0.9), config.OCR_CAPTURE_WAIT_S)
    if captured is None:
        logger.info("OCR capture %s: không có ảnh trong %.0fs, dùng ảnh lượt", size, config.OCR_CAPTURE_WAIT_S)
        return None
    frame, w, h = captured
    _debug_capture(getattr(ws, "debug", None), frame, size, w, h, box.taken_at - capture_started)
    plan = await asyncio.to_thread(text_align.plan_jpeg, frame)
    if not plan.boxes:
        logger.info("OCR capture %s: ảnh mới không thấy chữ, dùng ảnh lượt", size)
        return None
    return frame


async def _speak_read(ws, session: LiveSession, image: bytes, mode: str, attempt_id: str | None) -> None:
    pieces = _timed_ocr(spoken(image, mode, session.device), attempt_id)
    stream = speech.sync_iter(pieces, asyncio.get_running_loop())
    capture = session.params.get("conversation_capture")
    token = conversation.current_capture.set(capture)
    try:
        await speak_ws(ws, stream)
    except asyncio.CancelledError:
        abort = getattr(stream, "abort", None)
        if abort is not None:
            abort()
        raise
    finally:
        conversation.current_capture.reset(token)


async def _usable_image(*images: bytes | None) -> tuple[bytes | None, str | None]:
    """Giữ thứ tự ưu tiên ảnh, bỏ qua ảnh bị gate từ chối nếu còn ảnh tốt."""
    first_reason = None
    for image in images:
        if image is None:
            continue
        reason = await asyncio.to_thread(image_quality.lane_b_reject_reason, "ocr", image)
        if reason is None:
            return image, None
        first_reason = first_reason or reason
    return None, first_reason


async def _finish_read(ws, box, session, image, reason, mode, attempt_id, outcome, *,
                       announce_exit=False, no_text=False, keep_live=False) -> None:
    try:
        if box.closed or session.closed.is_set():
            return
        if no_text:
            outcome.update(status="failed", error_code="NO_TEXT")
            await speak_ws(ws, [NO_TEXT])
        elif reason is not None:
            outcome.update(status="rejected_image", error_code=image_quality.reason_code(reason), keeps_open=True)
            await speak_ws(ws, [reason])
        elif image is None:
            outcome.update(status="failed", error_code="NO_IMAGE")
        else:
            await _speak_read(ws, session, image, mode, attempt_id)
            if not box.closed and not session.closed.is_set():
                outcome.update(status="success", error_code=None)
        if announce_exit and not box.closed and not session.closed.is_set():
            await speak_ws(ws, [EXIT_READ])
    except (llm.LLMError, TimeoutError) as exc:
        outcome.update(status="technical_error", error_code="MODEL_ERROR")
        logger.warning("OCR live: đọc ảnh lỗi (%s)", type(exc).__name__)
        if not box.closed and not session.closed.is_set():
            await speak_ws(ws, [READ_FAILED])
    finally:
        # Hủy trong lúc đọc nội dung hay câu báo lỗi đều phải im để nhường lượt mới.
        if (not keep_live and not box.closed and not session.closed.is_set()
                and not asyncio.current_task().cancelling()):
            await ws.send_text(protocol.end())


async def run(ws: WebSocket, session: LiveSession) -> None:
    if "find_text" in session.params:
        from lanes import find_live

        await find_live.run(ws, session, session.params["find_text"])
        return
    mode = session.params.get("mode", "read")
    box = _Mailbox()
    receiver = asyncio.create_task(receive_frames(ws, box, session))
    best_vga: bytes | None = None
    debug = getattr(ws, "debug", None)  # chỉ có trên LiveSocket của phiên bật debug (demo)
    attempt_id = session.params.get("usage_attempt")
    outcome: dict = {"status": "cancelled", "error_code": "live_closed", "align_ms": None}
    # Phiên thống kê `ocr_live` (thời lượng, thời gian căn khung). Đọc tiền lại không phải đọc chữ: không mở phiên.
    usage_session = usage_sessions.open_session("ocr_live", session.device) if mode != "money_retry" else None
    try:
        if mode == "money_retry":
            read = await _money_retry(ws, box, session)
            if read is not None:  # None: phiên đóng / kính ngắt trước khi nói -> giữ `cancelled`
                outcome.update(status="success" if read else "uncertain", error_code=None, keeps_open=not read)
            return
        fallback = session.params.get("fallback_jpeg")
        one_shot = session.params.get("capture_size")
        if one_shot:
            hi_res = await _capture_once(ws, box, session, one_shot, float(session.params.get("capture_settle_s") or 0))
            image, reason = await _usable_image(hi_res, fallback)
            await _finish_read(ws, box, session, image, reason, mode, attempt_id, outcome)
            return
        fallback_no_text = session.params.get("fallback_no_text", False)
        if fallback_no_text:
            fallback = None  # Ảnh lượt đã được model đọc và trả NO_TEXT.
        good_fallback, fallback_reason = await _usable_image(fallback)
        persist = config.OCR_LIVE_PERSIST
        first_round = True
        last_thumb = None       # thu nhỏ khung đã đọc ở vòng trước: chỉ đọc lại khi khung đổi hẳn (chữ mới)
        ready_at = 0.0          # trước mốc này không bắt đầu đọc vòng mới (nhường câu vừa đọc)
        while True:
            aligner = text_align.Aligner(opening_cue=first_round)  # vòng đầu: câu mở đầu đã gửi cùng reply
            det = text_align.detector()
            best_vga = None
            capture_thumb = None
            blank_announced = False
            fresh = last_thumb is None  # khung gần nhất có chữ khác chữ vừa đọc (hoặc chưa đọc gì)
            started = time.monotonic()
            deadline = started + config.OCR_ALIGN_TIMEOUT_S
            await ws.send_text(protocol.cam("vga", 5, mode="ocr"))
            recovery_deadline = time.monotonic() + _FRAME_RECOVERY_S
            capture_sent = False
            capture_started = 0.0
            capture_deadline = 0.0
            hi_res: bytes | None = None
            seen_text = False       # đã có khung nào thấy chữ chưa (hết trần mà chưa thấy thì xin UXGA cũng vô ích)
            blank_since = None
            no_text = False
            lit = False             # ảnh lượt hỏng nhưng camera live đã ra khung đủ sáng
            min_width = 1000        # khung rộng từ đây coi là ảnh `capture`; đặt lại theo cỡ thật khi xin chụp
            last_size = text_align.CAPTURE_SIZES[-1][0]
            while not box.closed and not session.closed.is_set():
                now = time.monotonic()
                recovering = fallback_reason is not None and not seen_text and not lit
                if recovering and now >= recovery_deadline:
                    break
                if not capture_sent and now >= deadline:
                    logger.info("OCR live: hết trần %.0fs%s", config.OCR_ALIGN_TIMEOUT_S,
                                ", chụp luôn" if seen_text else ", chưa thấy chữ -> đọc ảnh lượt")
                    if persist and (not seen_text or not fresh) and not (
                            first_round and not seen_text and fallback is not None):
                        # Chế độ đọc chữ giữ tới khi người dùng đổi chế độ: hết trần mà chưa có chữ mới thì canh tiếp.
                        deadline = now + config.OCR_ALIGN_TIMEOUT_S
                        seen_text = False
                        continue
                    if not seen_text:
                        break
                    min_width = int(_SIZE_W[last_size] * 0.9)
                    await asyncio.sleep(aligner.cue_wait())
                    capture_started = await _request_capture(ws, box, session, last_size, 0.0)
                    if capture_started is None:
                        break
                    capture_sent, capture_deadline = True, capture_started + 3.0 + config.OCR_CAPTURE_WAIT_S
                if capture_sent and now >= capture_deadline:
                    break
                frame = await box.take(min(0.5, recovery_deadline - now) if recovering else 0.5)
                if frame is None:
                    continue
                w, h = _jpeg_size(frame)
                if w >= min_width:
                    hi_res = frame
                    if capture_sent:
                        _debug_capture(debug, frame, last_size, w, h, box.taken_at - capture_started)
                    break
                if capture_sent:
                    continue
                decoded = await asyncio.to_thread(text_align.decode_gray, frame)
                if decoded is None:
                    blank_since = None
                    continue
                gray, native_w = decoded
                boxes = await asyncio.to_thread(det.detect, gray)
                if fallback_reason is None:
                    if not fallback_no_text or boxes:
                        best_vga = frame
                elif (await _usable_image(frame))[0] is not None:
                    lit = True  # camera đã sáng lại: chưa thấy chữ thì vẫn gợi ý căn khung như thường
                    if boxes:
                        best_vga = frame  # giữ khung đọc được nếu chụp lại không thành công
                elif recovering or boxes:
                    continue  # ảnh lượt hỏng: chờ khung live khác có chữ và đủ sáng
                fresh = last_thumb is None or _changed(last_thumb, gray)
                if boxes:
                    seen_text = True
                    last_size = capture_size_for(boxes, gray.shape[1], gray.shape[0], native_w)
                elif not seen_text and fallback_reason is None:
                    # Phản hồi sớm khi camera vẫn đều đặn gửi khung kiểm được.
                    # Một khung trống rồi mất tín hiệu không phải bằng chứng không có chữ.
                    at = box.taken_at
                    if blank_since is None or blank_since < box.taken_stream_since:
                        blank_since = at
                    if at - blank_since >= _NO_TEXT_EARLY_S:
                        logger.info("OCR live: %.1fs khung liên tục không thấy chữ", at - blank_since)
                        if persist:
                            # 12/12 người dùng chốt: giữ live tới khi đổi chế độ (thay quyết định 09/12 tắt ngay). Báo một
                            # lần rồi nhắc thưa, không nói dồn.
                            if not blank_announced:
                                blank_announced = True
                                aligner.slow_down(_BLANK_CUE_GAP_S)
                                await speak_ws(ws, [NO_TEXT])
                            continue
                        no_text = True
                        # Không còn chữ để đọc: thoát chế độ đọc chữ ngay, tắt camera live (người dùng chốt 09/12) thay vì
                        # giữ camera VGA tới hết trần căn khung. Muốn đọc tiếp thì nói lại "đọc chữ".
                        break
                action = aligner.step_gray(gray, boxes)
                holding = action is not None and action.kind == "capture"
                if debug is not None:
                    h, w = gray.shape
                    debug({"t": "ocr", "phase": "hold" if holding else "align", "w": w, "h": h,
                           "boxes": [[int(v) for v in b] for b in boxes],
                           "target": text_align.target_region(w, h), "guidance": aligner.problem,
                           "cue": action.cue if action is not None and action.kind == "cue" else None,
                           "capture": False,
                           protocol.DEBUG_JPEG: frame})
                if action is None:
                    continue
                if action.kind == "capture" and last_thumb is not None and (
                        now < ready_at or not _changed(last_thumb, gray)):
                    continue  # vẫn là khung chữ vừa đọc: không đọc lặp
                if action.kind == "cue":
                    remaining = await ws.send_text(protocol.cue(action.cue))
                    if remaining is not None:
                        aligner.audio_sent(remaining)
                else:
                    capture_thumb = _thumb(gray)
                    logger.info("OCR live: khung đạt sau %.1fs, chụp %s", time.monotonic() - started, last_size)
                    outcome["align_ms"] = int((time.monotonic() - started) * 1000)
                    min_width = int(_SIZE_W[last_size] * 0.9)
                    await asyncio.sleep(aligner.cue_wait())
                    capture_started = await _request_capture(ws, box, session, last_size, 0.0)
                    if capture_started is None:
                        break
                    capture_sent, capture_deadline = True, capture_started + 3.0 + config.OCR_CAPTURE_WAIT_S

            box.expect(0)
            if box.closed or session.closed.is_set():
                return
            image = pick_image(hi_res, fallback, best_vga)
            if no_text or (lit and not seen_text and hi_res is None) or (fallback_no_text and image is None):
                if persist:
                    outcome.update(status="failed", error_code="NO_TEXT")
                    if not blank_announced:
                        await speak_ws(ws, [NO_TEXT])
                else:
                    await _finish_read(ws, box, session, None, None, mode, attempt_id, outcome,
                                       announce_exit=True, no_text=True)
                    return
            elif image is None:  # hết trần mà không có ảnh nào: đừng im lặng như bị treo
                outcome.update(status="failed", error_code="NO_IMAGE")
                if not persist:
                    await speak_ws(ws, [EXIT_READ])
                    return
            else:
                image, reason = await _usable_image(hi_res, best_vga if fallback is None else None)
                image = image or good_fallback or (best_vga if fallback_reason is not None else None)
                reason = None if image is not None else reason or fallback_reason
                await _finish_read(ws, box, session, image, reason, mode, attempt_id, outcome,
                                   announce_exit=not persist, keep_live=persist)
            if not persist:
                return
            # Vòng kế: kính vẫn ở chế độ đọc chữ, canh khung chữ mới (ảnh lượt đã dùng xong).
            first_round = False
            fallback, good_fallback, fallback_reason, fallback_no_text = None, None, None, False
            last_thumb = capture_thumb if capture_thumb is not None else last_thumb
            ready_at = time.monotonic() + _REARM_COOLDOWN_S
    except (WebSocketDisconnect, RuntimeError) as exc:
        logger.info("OCR live: kính ngắt kết nối (%r), huỷ", exc)
    finally:
        # Phiên thống kê đóng TRƯỚC: các bước sau có lỗi thì phiên cũng không heartbeat mãi.
        usage_sessions.close_session(usage_session, "cancelled" if outcome["status"] == "cancelled" else "done",
                                     align_ms=outcome["align_ms"])
        receiver.cancel()
        sessions.release(session)
        capture = session.params.get("conversation_capture")
        if capture is not None:
            capture.finish_live(outcome["status"])
        usage_turn.live_done(attempt_id, **outcome)
