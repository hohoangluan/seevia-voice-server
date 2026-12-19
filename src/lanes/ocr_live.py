"""Làn B: chọn ảnh chữ đủ nét, đọc một lần rồi kết thúc live."""

import asyncio
import contextlib
import io
import logging
import math
import re
import time
from collections import deque
from collections.abc import AsyncIterator

from PIL import Image
from starlette.websockets import WebSocket, WebSocketDisconnect

import config
from handlers import read_money
from lanes import general, repeat_guard
from live import camera_caps, protocol, text_align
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
NO_TEXT = "Không thấy chữ trước mặt. Hướng kính về phía chữ rồi nói đọc chữ lại."
BLURRY = "Ảnh bị mờ. Giữ yên đầu rồi nói đọc chữ lại."
NO_IMAGE = "Chưa nhận được ảnh từ kính, bạn thử lại nhé."
_NO_TEXT_MAX_FRAME_GAP_S = 1.0
# Nói SAU câu trả lời khi có chữ số model đọc kém chắc (xác suất token < OCR_DIGIT_HEDGE_PROB).
# Đo dev 2026-10-21 (SROIE + ViTextVQA, 424 câu có số): AUROC 0,82; τ 0,9 bắt ~1/3 số đọc sai, gắn
# cảnh báo cho ~5 % câu — vẫn đọc số (không mất câu đúng), chỉ báo người mù nên kiểm lại.
DIGIT_HEDGE = "Có con số tôi đọc chưa chắc, bạn đưa lại gần để tôi đọc lại."
# Báo thoát chế độ cho người chỉ nghe (2-3 từ; dựng sẵn qua STATIC_SPEECH). Nói SAU nội dung chính, chỉ khi OCR live
# tự kết thúc: huỷ bằng lượt mới, kính ngắt kết nối hay phiên bị thay thì im (đã có việc khác đang nói).
EXIT_READ = "Thoát đọc chữ."
READ_FAILED = "Chưa đọc được, bạn thử lại nhé."
CAMERA_WAIT = "Chưa nhận được hình rõ từ kính. Tôi vẫn đang chờ ảnh."
# Nhánh 9router không có logprobs: dặn model tự chấm độ chắc của các con số ở dòng cuối. Dòng này bị cắt khỏi lời đọc;
# < OCR_ALT_MIN_CONF mới thêm DIGIT_HEDGE.
CONF_TAIL = (
    "\n\nNếu ảnh có số, sau khi đọc hãy thêm một dòng cuối [[chắc: N]]. N từ 0 đến 100 đánh giá "
    "cả việc đọc ĐỦ các cụm số và chép ĐÚNG từng chữ số. Rà lại cả các vùng nhỏ xung quanh. "
    "Có số bị che, thiếu hoặc mờ thì bỏ qua nguyên cụm đó, vẫn đọc các cụm rõ và cho N dưới 50 "
    "để máy báo một lần thay cho việc lặp câu không đọc rõ ở từng dòng. "
    "Ảnh không có số thì không thêm dòng này."
)
_CONF_MARKER = re.compile(r"\[\[\s*chắc\s*:[^\n]*?(?:\]\]|$)", re.IGNORECASE | re.MULTILINE)
_CONF_RE = re.compile(r"\[\[\s*chắc\s*:\s*(100|[0-9]{1,2})\s*\]\]", re.IGNORECASE)
_EMPTY_NUMBER = re.compile(
    r"\b(?:đt|sđt|điện thoại|hotline|giá|hạn dùng|hsd|ngày sinh)\s*:[ \t]*(?:\.{2,}|…|[?*_#]+)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_NUMBER_TAIL = re.compile(r"(?<!\d)\d[\d*#_`?Xx.…]*\Z")
_MASKED_NUMBER = re.compile(r"(?<!\d)\d+(?:(?:[*#_`?]+|[Xx]{2,}|\.{3,}|…)\d+)+")
STATIC_SPEECH: tuple[str, ...] = (EXIT_READ, READ_FAILED, NO_TEXT, BLURRY, NO_IMAGE, CAMERA_WAIT)


def last_text(device: str) -> str | None:
    return conversation.last_ocr(conversation.ledger(device).turns())


def _remember(device: str, text: str) -> None:
    conversation.ledger(device).append(
        conversation.Turn(time.monotonic(), "ocr", "B", "", text[:4500], text[:4500]),
    )


def _prompt(mode: str) -> str:
    if mode == "summarize":
        return _SUMMARIZE
    if mode in ("raw", "specialized"):  # dùng lại đúng văn bản prompt của models/ocr/prompts.py
        return prompts.build(mode)
    return prompts.build("normal")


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
    # Giữ nguyên ngoặc trong văn bản gốc. Chỉ tin đúng một điểm hợp lệ ở cuối.
    markers = list(_CONF_MARKER.finditer(held))
    if markers:
        # Có điểm nhưng hỏng hoặc mâu thuẫn: có thể toàn bộ số đã bị bỏ qua.
        conf[0] = 0
        if len(markers) == 1 and not held[markers[0].end():].strip():
            if grade := _CONF_RE.fullmatch(markers[0].group()):
                conf[0] = int(grade[1])
        held = _CONF_MARKER.sub("", held)
    if held:
        yield held


async def _safe_numbers(pieces: AsyncIterator[str]) -> AsyncIterator[str]:
    """Giữ cụm số đang viết để bước bỏ Markdown không biến 09***456 thành 09456."""
    tail = ""
    async with contextlib.aclosing(pieces):
        async for piece in pieces:
            text, tail = tail + piece, ""
            if m := _NUMBER_TAIL.search(text):
                text, tail = text[:m.start()], m[0]
            if text:
                yield _MASKED_NUMBER.sub("không đọc rõ số", text)
    if tail:
        yield _MASKED_NUMBER.sub("không đọc rõ số", tail)


async def read_image(jpeg: bytes, mode: str, device: str) -> AsyncIterator[str]:
    """Ảnh high-res -> từng mảnh text đọc lên. Lưu `last_text` khi xong."""
    reason = await asyncio.to_thread(image_quality.lane_b_reject_reason, "ocr", jpeg)
    if reason is not None:
        yield reason
        return
    image = await asyncio.to_thread(resize_jpeg, jpeg, config.LLM_OCR_IMAGE_MAX_SIDE, 90)
    message = llm.user_message(_prompt(mode), image)
    scored_digits: list[str] = []
    digit_probs: list[float] = []
    got_logprobs = [False]

    def seen(items: list[dict]) -> None:
        got_logprobs[0] = True
        for it in items:
            digits = "".join(c for c in (it.get("token") or "") if c.isdigit())
            lp = it.get("logprob")
            if digits and type(lp) in (int, float) and lp <= 0 and math.isfinite(lp):
                scored_digits.append(digits)
                digit_probs.append(math.exp(lp))

    hedge = config.OCR_DIGIT_HEDGE_PROB > 0
    conf: list[int | None] = [None]
    with llm_usage.purpose("ocr"):
        extra = {"alt_tail": CONF_TAIL} if hedge else {}
        stream = llm.stream_chat([message], max_tokens=1024, temperature=0.0, on_logprobs=seen if hedge else None,
                                 **extra)
    head, released, reply, so_far = "", False, [], ""
    peek = len(prompts.NO_TEXT_SENTINEL) + 4
    pieces = _strip_confidence(speech.clean_model_stream(stream), conf)
    async with contextlib.aclosing(_safe_numbers(pieces)) as clean:
        async for piece in clean:
            start = len(so_far)
            so_far += piece
            cut = repeat_guard.cut_point(so_far)
            if cut is not None:
                logger.warning("đọc chữ: Gemma lặp vòng (%d ký tự) -> dừng", len(so_far))
                # Một mảnh có thể chứa cả đáp án và phần lặp. Giữ phần còn đọc được.
                # Bộ chặn chỉ xét đuôi, tìm lần lặp đầu nếu nhận nhiều dòng cùng lúc.
                for end in re.finditer("\n", piece):
                    first = repeat_guard.cut_point(so_far[:start + end.end()])
                    if first is not None:
                        cut = first
                        break
                if not released:
                    head = so_far[:cut]
                elif cut > start:
                    reply.append(so_far[start:cut])
                    yield reply[-1]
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
        if not head.strip():
            raise llm.LLMError("OCR trả lời rỗng")
        if head.strip().strip(".").strip() == prompts.NO_TEXT_SENTINEL:
            capture = conversation.current_capture.get()
            if capture is not None:
                capture.resolve("", "NO_TEXT")
            yield NO_TEXT
            return
        reply.append(head)
        yield head
    text = "".join(reply).strip()
    digits = "".join(c for c in text if c.isdigit())
    if hedge:
        # Xác suất token chỉ nói về chữ đã sinh, không phát hiện được một số bị bỏ sót.
        unsure = conf[0] is not None and conf[0] < config.OCR_ALT_MIN_CONF
        if _EMPTY_NUMBER.search(text):
            unsure = True
        if digits and got_logprobs[0]:
            unsure |= "".join(scored_digits) != digits or min(digit_probs, default=0) < config.OCR_DIGIT_HEDGE_PROB
        elif digits and conf[0] is None:
            unsure = True  # Không có cả xác suất lẫn điểm tự chấm.
        if unsure:
            logger.info("đọc chữ: số bị khuyết hoặc kém chắc -> cảnh báo")
            yield " " + DIGIT_HEDGE
    if text:
        capture = conversation.current_capture.get()
        if capture is not None:
            capture.resolve(text, "success")
        else:
            _remember(device, text)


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


async def spoken_turn(jpeg: bytes, mode: str, device: str) -> AsyncIterator[str]:
    """Đọc ảnh lượt và phát lời báo lỗi qua cùng kênh TTS khi model hỏng."""
    try:
        async with contextlib.aclosing(spoken(jpeg, mode, device)) as pieces:
            async for piece in pieces:
                yield piece
    except (llm.LLMError, TimeoutError) as exc:
        logger.warning("OCR ảnh lượt: đọc ảnh lỗi (%s)", type(exc).__name__)
        capture = conversation.current_capture.get()
        if capture is not None:
            capture.resolve("", "technical_error")
        yield READ_FAILED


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


class _BurstMailbox(_Mailbox):
    """Giữ các khung đủ cỡ trong burst, kể cả khi bộ dò đang xử lý khung trước."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.expect(width)
        self.frames: deque[tuple[bytes, float]] = deque(maxlen=config.OCR_BURST_MAX_FRAMES)
        self.small: deque[bytes] = deque(maxlen=config.OCR_BURST_MAX_FRAMES)
        self.accepted = 0
        self.started: float | None = None

    def put(self, frame: bytes, width: int = 0) -> None:
        if self.started is None:
            return
        if width >= self.want_width:
            if self.accepted < config.OCR_BURST_MAX_FRAMES:
                self.accepted += 1
                self.frames.append((frame, time.monotonic()))
                self.event.set()
                self.small.clear()
        elif width and not self.accepted:
            self.small.append(frame)

    def pop(self) -> bytes | None:
        if self.frames:
            frame, self.taken_at = self.frames.popleft()
            if not self.frames:
                self.event.clear()
            return frame
        self.event.clear()
        return None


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
                    width = max(_jpeg_size(frame)) if box.want_width else 0  # cạnh dài: ảnh có thể đã xoay dọc
                    box.put(frame, width)
                    keep.offer(frame, now, not isinstance(box, _BurstMailbox) and 0 < box.want_width <= width)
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


def frame_rejection(plan: text_align.ReadPlan, *, require_text: bool = True) -> str | None:
    if plan.reason is not None:
        return plan.reason
    if not plan.boxes:
        return NO_TEXT if require_text else None
    return BLURRY if plan.score < config.OCR_SHARP_MIN else None


def _rank(plan: text_align.ReadPlan) -> tuple[bool, bool, float]:
    return plan.reason is None, bool(plan.boxes), plan.score


def _thumb_jpeg(jpeg: bytes) -> "np.ndarray | None":
    """Ảnh xám 64x48 để so hai khung liên tiếp (giải mã thu nhỏ 1/8, vài ms cho QXGA)."""
    import cv2
    import numpy as np

    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if gray is None:
        return None
    return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.int16)


def _steady(previous: "np.ndarray | None", current: "np.ndarray | None") -> bool:
    if previous is None or current is None or previous.shape != current.shape:
        return False
    return float(abs(current - previous).mean()) < config.OCR_STEADY_DIFF


async def _burst(ws, box: _BurstMailbox, session: LiveSession, size: str,
                 taken: list[tuple[bytes, text_align.ReadPlan]] | None = None):
    """Ảnh nét nhất của loạt. `taken` (đọc tiền) nhận mọi ảnh kèm điểm và dừng khi đã đủ ảnh đọc được."""
    await ws.send_text(protocol.cue("hold_still"))
    started = time.monotonic()
    box.started = started
    await ws.send_text(protocol.cam(size, config.OCR_BURST_FPS, config.OCR_BURST_QUALITY, mode="ocr"))
    deadline = started + config.OCR_BURST_WAIT_S
    best = None
    count = 0
    previous: tuple["np.ndarray | None", text_align.ReadPlan] | None = None
    while not box.closed and not session.closed.is_set() and count < config.OCR_BURST_MAX_FRAMES:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        jpeg = await box.take(min(0.5, left))
        if jpeg is None or box.taken_at < started:
            continue
        if count == 0:
            deadline = box.taken_at + config.OCR_BURST_S
        count += 1
        plan = await asyncio.to_thread(text_align.plan_jpeg, jpeg)
        thumb = await asyncio.to_thread(_thumb_jpeg, jpeg)
        if best is None or _rank(plan) > _rank(best[1]):
            best = jpeg, plan
        readable = bool(plan.boxes) and plan.reason is None
        if readable and plan.score >= config.OCR_SHARP_GOOD:
            if taken is not None:
                taken.append((jpeg, plan))
            break
        if taken is not None:
            taken.append((jpeg, plan))
            if sum(_rank(p)[:2] == (True, True) and p.score >= config.OCR_SHARP_MIN for _, p in taken) >= config.MONEY_IMAGES:
                break
            continue
        # Điểm nét phụ thuộc mật độ chữ (ảnh VinText thật nét chỉ 38-1.605 điểm), nên không chờ ngưỡng tuyệt đối:
        # hai khung liên tiếp gần như trùng nhau và đều đọc được nghĩa là tay đã yên, chụp thêm không nét hơn.
        if (readable and previous is not None and previous[1].boxes and previous[1].reason is None
                and plan.score >= 0.8 * previous[1].score and _steady(previous[0], thumb)):
            logger.info("OCR burst: camera yên sau %d khung, dừng sớm", count)
            break
        previous = thumb, plan
    elapsed = time.monotonic() - started
    return best, elapsed, count


async def _read_after_burst(ws, box, session, selected, mode, attempt_id, size, outcome):
    if box.closed or session.closed.is_set():
        return
    if selected is not None:
        image, plan = selected
        debug = getattr(ws, "debug", None)
        if debug is not None:
            width, height = _jpeg_size(image)
            gray_w, gray_h = plan.gray_size
            boxes = [[round(x0 * width / gray_w), round(y0 * height / gray_h),
                      round(x1 * width / gray_w), round(y1 * height / gray_h)]
                     for x0, y0, x1, y1 in plan.boxes]
            debug({"t": "ocr", "phase": "captured", "w": width, "h": height,
                   "boxes": boxes, "cue": None, "capture": True, "capture_size": size,
                   "score": round(plan.score, 2), "capture_ms": outcome["align_ms"],
                   protocol.DEBUG_JPEG: image})
        reason = frame_rejection(plan)
    else:
        reason = NO_IMAGE
    if reason is not None:
        code = {NO_TEXT: "NO_TEXT", NO_IMAGE: "NO_IMAGE", BLURRY: "blurry"}.get(reason)
        outcome.update(status="failed" if reason in (NO_TEXT, NO_IMAGE) else "rejected_image",
                       error_code=code or image_quality.reason_code(reason))
        await speak_ws(ws, [reason])
    else:
        await _speak_read(ws, session, image, mode, attempt_id)
        if not box.closed and not session.closed.is_set():
            outcome.update(status="success", error_code=None)
    if not box.closed and not session.closed.is_set():
        await speak_ws(ws, [EXIT_READ])


def _money_images(taken: list[tuple[bytes, text_align.ReadPlan]]) -> list[bytes]:
    """Các ảnh nét nhất theo bộ chấm của đọc chữ; không ảnh nào thấy chữ thì theo độ nét cả ảnh. Giữ thứ tự chụp."""
    def key(i: int):
        jpeg, plan = taken[i]
        return (*_rank(plan), 0.0 if plan.boxes else image_quality.jpeg_sharpness(jpeg))

    best = sorted(range(len(taken)), key=key, reverse=True)[:config.MONEY_IMAGES]
    return [read_money.prepare_frame(taken[i][0]) for i in sorted(best)]


async def _read_money(ws, box, session: LiveSession, taken, attempt_id, size: str, outcome: dict) -> None:
    if not taken:
        outcome.update(status="failed", error_code="NO_IMAGE")
        await speak_ws(ws, [NO_IMAGE])
        return
    images = await asyncio.to_thread(_money_images, taken)
    best = max(taken, key=lambda item: _rank(item[1]))
    logger.info("đọc tiền: %d khung, gửi %d ảnh, điểm nét %s", len(taken), len(images),
                " ".join(f"{plan.score:.0f}" for _, plan in taken))
    debug = getattr(ws, "debug", None)
    if debug is not None:
        width, height = _jpeg_size(best[0])
        debug({"t": "ocr", "phase": "captured", "w": width, "h": height, "boxes": [], "cue": None, "capture": True,
               "capture_size": size, "score": round(best[1].score, 2), "capture_ms": outcome["align_ms"],
               protocol.DEBUG_JPEG: best[0]})
    said: list[str] = []

    async def pieces() -> AsyncIterator[str]:
        async with contextlib.aclosing(general.count_money(session.params.get("money_text") or "", images)) as answer:
            async for piece in answer:
                said.append(piece)
                yield piece

    stream = speech.sync_iter(_timed_ocr(pieces(), attempt_id), asyncio.get_running_loop())
    try:
        await speak_ws(ws, stream)
    except asyncio.CancelledError:
        if (abort := getattr(stream, "abort", None)) is not None:
            abort()
        raise
    if box.closed or session.closed.is_set():
        return
    if not "".join(said).strip():
        raise llm.LLMError("đọc tiền: model không trả lời")
    found = usage_turn.judge("money", "".join(said))
    outcome.update(status=found[0] if found else "success", error_code=found[1] if found else None)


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


async def run(ws: WebSocket, session: LiveSession) -> None:
    if "find_text" in session.params:
        from lanes import find_live

        await find_live.run(ws, session, session.params["find_text"])
        return
    mode = session.params.get("mode", "read")
    size = camera_caps.of(ws).fit(config.OCR_BURST_SIZE)
    taken: list[tuple[bytes, text_align.ReadPlan]] | None = [] if mode == "money" else None
    box = _BurstMailbox(math.ceil(camera_caps.width(size) * 0.9))
    receiver = asyncio.create_task(receive_frames(ws, box, session))
    attempt_id = session.params.get("usage_attempt")
    outcome: dict = {"status": "cancelled", "error_code": "live_closed", "align_ms": None}
    usage_session = usage_sessions.open_session("ocr_live", session.device)
    try:
        if session.closed.is_set():
            return
        try:
            selected, elapsed, count = await _burst(ws, box, session, size, taken)
        finally:
            if (box.started is not None and not box.closed and not session.closed.is_set()
                    and not asyncio.current_task().cancelling()):
                await ws.send_text(protocol.end())
        if box.closed or session.closed.is_set():
            return
        outcome["align_ms"] = round(elapsed * 1000)
        if taken is not None:
            # Ảnh lượt chỉ thêm vào khi nó thấy chữ trên tiền, hoặc kính không gửi được khung nào.
            for jpeg in [session.params.get("fallback_jpeg"), *(() if taken else tuple(box.small))]:
                if jpeg is not None:
                    plan = await asyncio.to_thread(text_align.plan_jpeg, jpeg)
                    if plan.boxes or not taken:
                        taken.insert(0, (jpeg, plan))
            await _read_money(ws, box, session, taken, attempt_id, size, outcome)
            return
        if selected is None or frame_rejection(selected[1]) is not None:
            fallback = session.params.get("fallback_jpeg")
            plan = session.params.get("fallback_plan")
            if fallback is not None and plan is None:
                plan = await asyncio.to_thread(text_align.plan_jpeg, fallback)
            if fallback is not None and (selected is None or frame_rejection(plan) is None):
                selected = fallback, plan
            if count == 0 and (selected is None or frame_rejection(selected[1])):
                for jpeg in tuple(box.small):
                    if box.closed or session.closed.is_set():
                        return
                    small = await asyncio.to_thread(text_align.plan_jpeg, jpeg)
                    if selected is None or _rank(small) > _rank(selected[1]):
                        selected = jpeg, small
        logger.info("OCR burst %s: %d khung, %.0f ms, ảnh chọn %dpx điểm %.1f", size, count, elapsed * 1000,
                    selected[1].width if selected else 0, selected[1].score if selected else 0)
        await _read_after_burst(ws, box, session, selected, mode, attempt_id, size, outcome)
    except (llm.LLMError, TimeoutError, text_align.TextDetectionError) as exc:
        outcome.update(status="technical_error", error_code="MODEL_ERROR")
        logger.warning("OCR live: đọc ảnh lỗi (%s)", type(exc).__name__)
        if not box.closed and not session.closed.is_set():
            await speak_ws(ws, [READ_FAILED])
    except (WebSocketDisconnect, RuntimeError):
        logger.info("OCR live: kính ngắt kết nối")
    finally:
        usage_sessions.close_session(usage_session, "cancelled" if outcome["status"] == "cancelled" else "done",
                                     align_ms=outcome["align_ms"])
        receiver.cancel()
        sessions.release(session)
        capture = session.params.get("conversation_capture")
        if capture is not None:
            capture.finish_live(outcome["status"])
        usage_turn.live_done(attempt_id, **outcome)
        await asyncio.gather(receiver, return_exceptions=True)
