"""Non-blocking address book refresh, scoped to the authenticated glasses ID."""

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass

from pipeline import device_ctx
from services import visioncare_client

TTL_S = 600
_RETRY_S = 20
_MAX_BOOKS = 128

Book = dict[str, tuple[str, ...]]


@dataclass
class Snapshot:
    hash: str | None
    names: Book | None
    expires: float
    emergency: str | None = None  # tên người mà app sẽ gọi khi khẩn cấp


_books: OrderedDict[str, Snapshot] = OrderedDict()
_refreshing: dict[str, asyncio.Task] = {}


def cached(device: str) -> Book | None:
    if not device_ctx.per_device.get() or device != device_ctx.current.get():
        return None
    entry = _books.get(device)
    return entry.names if entry is not None and entry.expires > time.monotonic() else None


def emergency_name(device: str) -> str | None:
    return _books[device].emergency if cached(device) is not None else None


async def revalidate(device: str, timeout: float) -> None:
    """Hỏi lại AB ngay (cùng hash thì AB chỉ trả lời "không đổi"), chờ tối đa `timeout` giây."""
    if not device_ctx.per_device.get() or device != device_ctx.current.get():
        return
    task = _refreshing.get(device) or _start(device, _books.get(device))
    await asyncio.wait({task}, timeout=timeout)


async def _refresh(device: str, entry: Snapshot | None) -> None:
    try:
        data = await asyncio.to_thread(
            visioncare_client.phone_contacts, device, entry.hash if entry else None,
        )
        digest = data.get("hash")
        emergency = None
        rows = data.get("contacts")
        if rows is not None:
            names = {}
            spellings = {}
            for row in rows:
                name = spellings.setdefault(row["name"].casefold(), row["name"])
                tails = tuple(row["number_tails"])
                names[name] = (*names.get(name, ()), *tails)
                if row.get("emergency") is True:
                    emergency = name
        elif entry and digest and digest == entry.hash:
            names, emergency = entry.names, entry.emergency
        else:
            names = None
        snapshot = Snapshot(digest, names, time.monotonic() + (TTL_S if names is not None else _RETRY_S),
                            emergency)
    except (visioncare_client.VisionCareAPIError, ValueError, TypeError, KeyError):
        current = _books.get(device)
        if current is not None and current.names is not None and current.expires > time.monotonic():
            return  # AB lỗi thoáng qua: giữ danh bạ đang có tới hết hạn
        snapshot = Snapshot(None, None, time.monotonic() + _RETRY_S)
    _books[device] = snapshot
    _books.move_to_end(device)
    if len(_books) > _MAX_BOOKS:
        _books.popitem(last=False)


def prefetch(device: str, *, hello: bool = False) -> None:
    """Hỏi lại AB khi nối và ở đầu MỖI lượt; điện thoại đẩy danh bạ lên AB ngay khi có thay đổi.

    Chạy nền lúc người dùng còn đang nói nên không thêm độ trễ; danh bạ không đổi thì AB chỉ trả lời cùng hash.
    """
    if not device_ctx.per_device.get() or device != device_ctx.current.get():
        return
    entry = _books.get(device)
    backing_off = entry is not None and entry.names is None and entry.expires > time.monotonic()
    if device in _refreshing or (not hello and backing_off):
        return
    if hello:
        # A reconnect may follow a pairing change. Wait for revalidation in the background.
        _books.pop(device, None)
    _start(device, entry)


def _start(device: str, entry: Snapshot | None) -> asyncio.Task:
    task = asyncio.create_task(_refresh(device, entry))
    _refreshing[device] = task
    task.add_done_callback(lambda _: _refreshing.pop(device, None))
    return task
