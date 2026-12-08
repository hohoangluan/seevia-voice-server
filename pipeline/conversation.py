"""Sổ hội thoại trong RAM, theo kính. Không lưu ảnh hay ghi nội dung ra log."""

from collections import deque
from dataclasses import dataclass, field
import threading
import time

import config
from pipeline import device_ctx


def estimate_tokens(text: str) -> int:
    """Ước lượng rẻ theo ký tự Unicode, lấy khoảng ba ký tự mỗi token."""
    return (len(text) + 2) // 3


@dataclass(frozen=True)
class Turn:
    t: float
    intent: str
    lane: str
    user_text: str
    reply_text: str
    result: str = ""
    tokens: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        size = sum(map(estimate_tokens, (self.intent, self.user_text, self.reply_text, self.result)))
        object.__setattr__(self, "tokens", size + 8)  # Hai vai và dấu phân cách


_lock = threading.RLock()
_ledgers: dict[str, "Ledger"] = {}


class Ledger:
    def __init__(self, device: str) -> None:
        self.device = device
        self._turns: deque[Turn] = deque()
        self._tokens = 0
        self._expiry: threading.Timer | None = None

    def _retire(self) -> None:
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        self._turns.clear()
        self._tokens = 0
        if _ledgers.get(self.device) is self:
            del _ledgers[self.device]

    def _remaining(self) -> float:
        return self._turns[-1].t + config.CHAT_HISTORY_TTL_SECONDS - time.monotonic()

    def _expire(self) -> None:
        with _lock:
            if _ledgers.get(self.device) is not self:
                return
            remaining = self._remaining() if self._turns else 0
            if remaining <= 0:
                self._retire()
            else:
                self._schedule(remaining)

    def _schedule(self, delay: float) -> None:
        self._expiry = threading.Timer(max(0, delay), self._expire)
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

    def append(self, turn: Turn) -> None:
        with _lock:
            if _ledgers.get(self.device) is not self:
                return  # Phiên cũ hoặc sổ đã hết hạn trong lúc đợi kết quả.
            self._turns.append(turn)
            self._tokens += turn.tokens
            self._trim()
            if self._expiry is None and self._turns:
                self._schedule(self._remaining())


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


def reset_all() -> None:
    with _lock:
        for item in list(_ledgers.values()):
            item._retire()
