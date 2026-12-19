"""Sổ hội thoại trong RAM theo kính, giữ tối đa một ảnh vision gần nhất."""

import contextvars
import json
from collections import deque
from dataclasses import dataclass, field, replace
import threading
import time

import config
from pipeline import device_ctx
from pipeline.reply import ProgressNotice, Reply


def estimate_tokens(text: str) -> int:
    """Ước lượng rẻ theo ký tự Unicode, lấy khoảng ba ký tự mỗi token."""
    return (len(text) + 2) // 3


@dataclass
class PhoneAction:
    """Dấu huỷ dùng chung giữa lệnh và các lượt bổ sung cho lệnh đó."""

    book: "Ledger" = field(repr=False)
    cancelled: bool = False

    def cancel(self) -> None:
        with _lock:
            self.cancelled = True


@dataclass(frozen=True)
class Turn:
    t: float
    intent: str
    lane: str
    user_text: str
    reply_text: str
    result: str = ""
    status: str = "success"
    _action: PhoneAction | None = field(default=None, repr=False, compare=False)
    tokens: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        size = sum(map(estimate_tokens, (self.intent, self.user_text, self.reply_text, self.result)))
        object.__setattr__(self, "tokens", size + 8)  # Hai vai và dấu phân cách

    @property
    def cancelled(self) -> bool:
        return self.status == "cancelled" or (self._action is not None and self._action.cancelled)


_lock = threading.RLock()
_ledgers: dict[str, "Ledger"] = {}


class Ledger:
    def __init__(self, device: str) -> None:
        self.device = device
        self._turns: deque[Turn] = deque()
        self._tokens = 0
        self._expiry: threading.Timer | None = None
        self._image: tuple[float, bytes] | None = None

    def _retire(self) -> None:
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        self._turns.clear()
        self._tokens = 0
        self._image = None
        if _ledgers.get(self.device) is self:
            del _ledgers[self.device]

    def _remaining(self) -> float:
        return self._turns[-1].t + config.CHAT_HISTORY_TTL_SECONDS - time.monotonic()

    def _image_remaining(self) -> float:
        return self._image[0] + min(600, config.CHAT_HISTORY_TTL_SECONDS) - time.monotonic()

    def _prune_image(self) -> None:
        if self._image is not None and self._image_remaining() <= 0:
            self._image = None

    def _expire(self) -> None:
        with _lock:
            if _ledgers.get(self.device) is not self:
                return
            remaining = self._remaining() if self._turns else 0
            if remaining <= 0:
                self._retire()
            else:
                self._prune_image()
                if self._image is not None:
                    remaining = min(remaining, self._image_remaining())
                self._schedule(remaining)

    def _schedule(self, delay: float) -> None:
        self._expiry = threading.Timer(max(0, min(delay, config.CHAT_HISTORY_TTL_SECONDS)), self._expire)
        self._expiry.daemon = True
        self._expiry.start()

    def _trim(self) -> None:
        while self._turns and (
            len(self._turns) > config.CHAT_HISTORY_TURNS or self._tokens > config.CONTEXT_MAX_TOKENS
        ):
            self._tokens -= self._turns.popleft().tokens

    def turns(self) -> tuple[Turn, ...]:
        with _lock:
            if self._turns and self._remaining() <= 0:
                self._retire()
            return tuple(self._turns)

    def append(self, turn: Turn, *, image: tuple[float, bytes] | None = None) -> None:
        with _lock:
            if _ledgers.get(self.device) is not self:
                return  # Phiên cũ hoặc sổ đã hết hạn trong lúc đợi kết quả.
            self._turns.append(turn)
            self._tokens += turn.tokens
            self._trim()
            if image is not None:
                self._image = image
                self._prune_image()
            if self._expiry is None and self._turns:
                remaining = self._remaining()
                if self._image is not None:
                    remaining = min(remaining, self._image_remaining())
                self._schedule(remaining)

    def latest_image(self) -> bytes | None:
        with _lock:
            self.turns()
            self._prune_image()
            return self._image[1] if self._image is not None else None

    def replace(self, old: Turn, new: Turn) -> None:
        with _lock:
            self.turns()  # Không hồi sinh kết quả đã hết TTL.
            for index, item in enumerate(self._turns):
                if item is old:
                    self._turns[index] = new
                    self._tokens += new.tokens - old.tokens
                    self._trim()
                    break


def ledger(device: str | None = None) -> Ledger:
    device = device if device is not None else device_ctx.current.get()
    with _lock:
        current = _ledgers.get(device)
        if current is not None:
            current.turns()  # Kiểm TTL ngay cả khi bộ hẹn giờ chưa kịp chạy.
        if device not in _ledgers:
            _ledgers[device] = Ledger(device)
        return _ledgers[device]


def reset(device: str) -> None:
    with _lock:
        if device in _ledgers:
            _ledgers[device]._retire()


def forget_image(device: str) -> None:
    with _lock:
        if device in _ledgers:
            _ledgers[device]._image = None


def cancel_last_reprompt(device: str, reply_text: str) -> None:
    """Giữ lịch sử nhưng bỏ quyền dùng câu hỏi cuối để chạy lệnh ở lượt sau."""
    with _lock:
        book = _ledgers.get(device)
        turns = book.turns() if book is not None else ()
        if turns and turns[-1].status == "reprompt" and turns[-1].reply_text == reply_text:
            book.replace(turns[-1], replace(turns[-1], status="cancelled"))


def reset_all() -> None:
    with _lock:
        for item in list(_ledgers.values()):
            item._retire()


current_capture: contextvars.ContextVar["Capture | None"] = contextvars.ContextVar(
    "conversation_capture", default=None,
)
_RESULT_PARAMS = frozenset({"contact_name", "text", "destination", "song", "artist", "volume", "step"})


class Capture:
    """Gom lời đã sinh và cập nhật kết quả bất đồng bộ vào đúng lượt đã mở."""

    def __init__(self, book: Ledger, user_text: str) -> None:
        self.book = book
        self.user_text = user_text[:3000]
        self._turn: Turn | None = None
        self._resolution: tuple[str, str, bool] | None = None
        self._params = ""
        self._status = ""
        self.image: tuple[float, bytes] | None = None
        self._action = PhoneAction(book)
        self._question_actions: dict[str, PhoneAction] = {}

    def continue_action(self, intent: str, previous: PhoneAction) -> None:
        if self.book is previous.book:
            with _lock:
                self._question_actions[intent] = previous

    def action_for(self, intent: str) -> PhoneAction:
        with _lock:
            return self._question_actions.get(intent, self._action)

    def cancel_open_action(self) -> None:
        """Lượt bị ngắt sau khi đã lấy câu hỏi ra khỏi hàng chờ."""
        with _lock:
            self._action.cancelled = True
            for action in self._question_actions.values():
                action.cancelled = True

    def run(self, fn, *args, **kwargs):
        token = current_capture.set(self)
        try:
            return fn(*args, **kwargs)
        finally:
            current_capture.reset(token)

    def record(self, reply: Reply) -> None:
        if not reply.intent or not reply.lane:
            return
        self._params = json.dumps({
            key: value[:1000] if isinstance(value, str) else value
            for key, value in reply.params.items()
            if key in _RESULT_PARAMS and isinstance(value, (int, float, str))
        }, ensure_ascii=False)
        if self._params == "{}":
            self._params = ""
        self._status = (
            "pending" if reply.awaits_action or reply.live == "ocr"
            else "reprompt" if reply.reprompt
            else "no_image" if "no_image" in reply.cues
            else reply.error_code or reply.outcome
        )
        if reply.lane == "D":
            with _lock:
                cancelled = self._action.cancelled or reply.outcome == "cancelled"
                self._action = self.action_for(reply.intent)
                if cancelled:
                    self._action.cancelled = True
        if isinstance(reply.speech, (list, tuple)):
            self._commit(reply.intent, reply.lane, "".join(reply.speech))
        else:
            reply.speech = _RecordedSpeech(self, reply)

    def _commit(self, intent: str, lane: str, text: str) -> None:
        with _lock:
            if self._turn is not None:
                return
            self._turn = self._make_turn(time.monotonic(), intent, lane, text.strip()[:4500])
            self.book.append(self._turn, image=self.image if self._turn.status == "success" else None)
            self.image = None

    def _make_turn(self, stamp: float, intent: str, lane: str, reply: str) -> Turn:
        text, status, spoken = self._resolution or ("", self._status, False)
        if spoken and text and text not in reply:
            reply = "\n".join(filter(None, (reply, text)))[:4500]
        if lane == "D":
            result = " | ".join(filter(None, (self._params, status, text or reply)))
        else:
            result = text or (reply if status == "success" and reply else status)
        action = self._action if lane == "D" else None
        return Turn(stamp, intent, lane, self.user_text, reply, result[:4500], status, action)

    def resolve(self, text: str, status: str, *, spoken: bool = False,
                provisional: bool = False) -> None:
        with _lock:
            if provisional and self._resolution is not None:
                return
            self._resolution = (text.strip()[:4500], status, spoken)
            if status == "cancelled":
                self._action.cancelled = True
            old = self._turn
            if old is not None:
                self._turn = self._make_turn(old.t, old.intent, old.lane, old.reply_text)
                self.book.replace(old, self._turn)

    def finish_live(self, status: str) -> None:
        with _lock:
            if self._resolution is None:
                self.resolve("", status)
            elif status == "success":
                text, result_status, _ = self._resolution
                self.resolve(text, result_status, spoken=True)


class _RecordedSpeech:
    """Giữ giao diện huỷ/đóng của luồng TTS và chỉ ghi khi đã đọc hết nguồn."""

    def __init__(self, capture: Capture, reply: Reply) -> None:
        self._capture = capture
        self._intent, self._lane = reply.intent, reply.lane
        self._source = iter(reply.speech)
        self._text = ""
        self._aborted = False

    def __iter__(self):
        return self

    def __next__(self) -> str:
        if self._aborted:
            raise StopIteration
        try:
            piece = self._capture.run(next, self._source)
        except StopIteration:
            if not self._aborted:
                self._capture._commit(self._intent, self._lane, self._text)
            raise
        if not isinstance(piece, ProgressNotice) and len(self._text) < 4500:
            self._text += piece[:4500 - len(self._text)]
        return piece

    def abort(self) -> None:
        self._aborted = True
        abort = getattr(self._source, "abort", None)
        if abort is not None:
            abort()

    def close(self) -> None:
        self._aborted = True
        close = getattr(self._source, "close", None)
        if close is not None:
            close()


def note_action(status: str, text: str = "", *, provisional: bool = False) -> None:
    capture = current_capture.get()
    if capture is not None:
        capture.resolve(text, status, provisional=provisional)


_GROUP = {
    "space": "vision", "ask": "vision", "hazard": "vision", "find": "vision",
    "message_send": "contact", "contact_call": "contact", "message_read": "contact",
    "music_play": "music", "music_stop": "music", "music_volume": "music",
    "nav_start": "nav", "nav_stop": "nav", "alert_on": "alert", "alert_off": "alert",
}


def is_followup(score: float | None) -> bool:
    return score is not None and score >= config.CONTEXT_FOLLOWUP_MIN


def context_for(intent: str, followup: float | None, turns) -> list[dict]:
    """Chọn lịch sử theo ý định hiện tại và điểm nối tiếp, không sửa sổ."""
    from pipeline.intent_early import LANE  # Decision cũng đọc sổ này.

    group = _GROUP.get(intent, intent)
    if followup is None:
        selected = [turn for turn in turns if intent == turn.intent == "chat"]
    elif group == "vision":
        # Cảnh mới hoặc lượt xen ngang kết thúc ngữ cảnh của ảnh trước đó.
        last = turns[-1] if turns else None
        selected = [last] if (last and _GROUP.get(last.intent) == "vision"
                              and last.status == "success" and last.reply_text) else []
    elif is_followup(followup):
        selected = turns[-1:] if intent == "chat" and turns and turns[-1].status == "no_image" else turns
    else:
        selected = []
        for turn in reversed(turns):
            if _GROUP.get(turn.intent, turn.intent) != group:
                break
            selected.append(turn)
        selected.reverse()

    messages = []
    for_params = LANE.get(intent) == "D"
    for turn in selected:
        cancelled = turn.cancelled
        if for_params and cancelled:
            continue
        if turn.user_text:
            messages.append({"role": "user", "content": turn.user_text})
        reply = turn.reply_text
        if cancelled:
            reply = "\n".join(filter(None, (reply, "Lệnh đã huỷ.")))
        elif turn.result and turn.result != reply and turn.status != "no_image":
            result = f"Kết quả lượt {turn.intent}: {turn.result}"
            reply = "\n".join(filter(None, (reply, result)))
        if reply:
            messages.append({"role": "assistant", "content": reply})
    return messages


def last_ocr(turns) -> str | None:
    return next((turn.result for turn in reversed(turns)
                 if turn.intent == "ocr" and turn.status == "success" and turn.result), None)


extraction_history: contextvars.ContextVar[tuple[dict, ...]] = contextvars.ContextVar(
    "phone_extraction_history", default=(),
)
