"""Hồ sơ từng lượt: tra theo kính/lượt hoặc request AB, ghi qua một thread nền."""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
import wave
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from copy import copy
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

import config
from pipeline import adpcm, device_ctx, metrics

logger = logging.getLogger("turn_audit")

_LIMIT = 2000
_lock = threading.Lock()
_turns: OrderedDict[tuple[str, str], Audit] = OrderedDict()
_requests: OrderedDict[str, Audit] = OrderedDict()
_suffixes: OrderedDict[Path, int] = OrderedDict()
_jobs: queue.Queue[Callable[[], None]] = queue.Queue()
_worker: threading.Thread | None = None
_warned: set[tuple[type, int | None]] = set()
# Giữ đúng bản hồ sơ nếu lượt khác cùng mã mở khi thread của lượt cũ còn chạy.
bound: ContextVar[Audit | None] = ContextVar("turn_audit", default=None)

_SECRET_KEY = re.compile(r"token|authorization", re.I)
_SECRET_VALUE = re.compile(
    r"""(["']?[\w-]*(?:token|authorization)[\w-]*["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s&;,}\]]+)""",
    re.I,
)
_BEARER = re.compile(r"\bBearer\s+[^\s\"',;}&]+", re.I)


def _redact(value):
    if isinstance(value, Mapping):
        return {key: "***" if _SECRET_KEY.search(str(key)) else _redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_redact(item) for item in value)
    if isinstance(value, str):
        return _SECRET_VALUE.sub(r"\1***", _BEARER.sub("Bearer ***", value))
    return value


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=lambda value: _redact(str(value))) + "\n")


def _run() -> None:
    while True:
        job = _jobs.get()
        try:
            job()
        except Exception as exc:  # noqa: BLE001
            key = (type(exc), getattr(exc, "errno", None))
            if key not in _warned:
                _warned.add(key)
                # Không in nội dung lỗi vì đường dẫn hoặc dữ liệu có thể chứa thông tin riêng.
                logger.warning("Không ghi được hồ sơ lượt (%s, errno=%s)", key[0].__name__, key[1])
        finally:
            _jobs.task_done()


def _enqueue(job: Callable[[], None]) -> bool:
    global _worker
    with _lock:
        if _worker is None:
            worker = threading.Thread(target=_run, name="turn-audit-writer", daemon=True)
            try:
                worker.start()
            except RuntimeError:
                # Không thể mở thread thì bỏ việc ghi để lượt vẫn trả lời được.
                return False
            _worker = worker
        _jobs.put_nowait(job)
    return True


def flush(timeout: float = 5.0) -> None:
    """Chờ hàng đợi ghi rỗng trong test."""
    deadline = time.monotonic() + timeout
    with _jobs.all_tasks_done:
        while _jobs.unfinished_tasks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            _jobs.all_tasks_done.wait(remaining)


def safe_component(value: str) -> str:
    name = re.sub(r"[^\w.-]", "_", value)[:60]
    return name if name not in ("", ".", "..") else f"anon-{uuid4().hex[:6]}"


def result_request_id(turn_id: str) -> str | None:
    if turn_id.startswith("result-"):
        request_id = turn_id[len("result-"):]
        # Request thật có thể kết thúc bằng số; chỉ bỏ đuôi của lượt phát lại khi không có mã nguyên.
        return request_id if for_request(request_id) is not None else re.sub(r"\.\d+$", "", request_id)


def _remember(store: OrderedDict, key, value) -> None:
    store[key] = value
    store.move_to_end(key)
    if len(store) > _LIMIT:
        store.popitem(last=False)


def _lookup(store: OrderedDict, key):
    entry = store.get(key)
    if entry is not None:
        store.move_to_end(key)
    return entry


def _numbered(base: Path, suffix: int) -> Path:
    return base if suffix == 1 else base.with_name(f"{base.name}-{suffix}")


class Audit:
    def __init__(self, device: str, turn_id: str, root: Path, base: Path, suffix: int, now: datetime):
        self.device, self.turn_id = device, turn_id
        self.dir = _numbered(base, suffix)
        self.t0 = time.monotonic()
        self._root, self._base, self._suffix = root, base, suffix
        self._ts = now.isoformat(timespec="seconds")
        self._ready = False
        self._files: set[str] = set()
        self._indexed = False

    def _prepare(self) -> None:
        if self._ready:
            return
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                # Tạo độc quyền để cả hồ sơ từ lần chạy server trước cũng không bị ghi đè.
                self.dir.mkdir()
            except FileExistsError:
                self._suffix += 1
                self.dir = _numbered(self._base, self._suffix)
            else:
                self._ready = True
                return

    def _write(self, job: Callable[[], None]) -> bool:
        def write():
            self._prepare()
            job()

        return _enqueue(write)

    def event(self, kind: str, **data) -> None:
        try:
            row = _redact({"t_ms": int((time.monotonic() - self.t0) * 1000), "kind": kind, **data})
        except Exception:  # noqa: BLE001 - dữ liệu chẩn đoán hỏng không được cản lượt.
            return
        self._write(lambda: _append(self.dir / "events.jsonl", row))

    def save(self, name: str, data: bytes) -> None:
        if re.fullmatch(r"[\w.-]+", name) and name not in (".", ".."):
            self._files.add(name)
            self._write(lambda: (self.dir / name).write_bytes(data))

    def save_pcm16(self, name: str, pcm: np.ndarray, rate: int) -> None:
        if not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
            return
        data = pcm.astype("<i2", copy=False).tobytes()
        self._files.add(name)

        def write():
            with wave.open(str(self.dir / name), "wb") as fh:
                fh.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                fh.writeframes(data)

        self._write(write)

    def save_adpcm(self, name: str, data: bytes | bytearray, *, append: bool = False) -> None:
        if not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
            return
        self._files.add(name)

        def write():
            target = self.dir / name
            if not append or not target.exists():
                target.write_bytes(adpcm.wav_header(len(data)) + data)
                return
            # Một request có thể đọc nhiều câu; nối các khối theo thứ tự và cập nhật độ dài WAV.
            with target.open("r+b") as fh:
                total = fh.seek(0, 2) - adpcm.WAV_HEADER_BYTES + len(data)
                fh.write(data)
                fh.seek(0)
                fh.write(adpcm.wav_header(total))

        self._write(write)

    def has(self, name: str) -> bool:
        return name in self._files

    def index(self, summary: dict) -> None:
        with _lock:
            if self._indexed:
                return
            self._indexed = True
        try:
            data = _redact(summary)
        except Exception:  # noqa: BLE001
            return
        self._write(lambda: _append(self._root / "index.jsonl", {
            "ts": self._ts, "device": self.device, "turn": self.turn_id, "dir": str(self.dir), **data,
        }))


def begin(device: str, turn_id: str, transport: str, **start_data) -> Audit | None:
    if not config.TURN_AUDIT:
        return None
    root = Path(config.TURN_AUDIT_DIR)
    now = datetime.now()
    base = root / now.date().isoformat() / safe_component(device) / f"{safe_component(turn_id)}-{now:%H%M%S}"
    with _lock:
        suffix = _suffixes.get(base, 0) + 1
        _remember(_suffixes, base, suffix)
        audit = Audit(device, turn_id, root, base, suffix, now)
        _remember(_turns, (device, turn_id), audit)
    audit.event("start", transport=transport, **start_data)
    return audit


def find(device: str, turn_id: str) -> Audit | None:
    if config.TURN_AUDIT:
        with _lock:
            return _lookup(_turns, (device, turn_id))


def for_request(request_id: str) -> Audit | None:
    if config.TURN_AUDIT:
        with _lock:
            return _lookup(_requests, request_id)


def current() -> Audit | None:
    if not config.TURN_AUDIT:
        return None
    turn_id = device_ctx.turn.get()
    device = device_ctx.current.get()
    audit = bound.get()
    if audit is not None and (audit.device, audit.turn_id) == (device, turn_id):
        return audit
    request_id = result_request_id(turn_id)
    if request_id is not None:
        audit = for_request(request_id)
        return audit if audit is not None and audit.device == device else None
    return find(device, turn_id) if turn_id else None


def event_current(kind: str, **data) -> None:
    audit = current()
    if audit is not None:
        audit.event(kind, **data)


def link_request(request_id: str, audit: Audit | None = None) -> None:
    audit = audit or current()
    if audit is not None and isinstance(request_id, str) and request_id:
        with _lock:
            _remember(_requests, request_id, audit)


class AuditLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if record.name == logger.name or record.name.startswith(logger.name + "."):
            return
        audit = current()
        if audit is None:
            return
        try:
            record = copy(record)
            record.args = _redact(record.args)
            line = _redact(self.format(record)) + "\n"
        except Exception:  # noqa: BLE001 - log hỏng không được cản lượt.
            return

        def write():
            with (audit.dir / "log.txt").open("a", encoding="utf-8") as fh:
                fh.write(line)

        audit._write(write)


def install_log_handler() -> None:
    root = logging.getLogger()
    with _lock:
        if not any(isinstance(handler, AuditLogHandler) for handler in root.handlers):
            handler = AuditLogHandler(logging.INFO)
            handler.setFormatter(logging.Formatter(metrics.LOG_FORMAT))
            handler.addFilter(metrics.TurnLogFilter())
            root.addHandler(handler)


def reset() -> None:
    with _lock:
        _turns.clear()
        _requests.clear()
        _suffixes.clear()
        _warned.clear()
