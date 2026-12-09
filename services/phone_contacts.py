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


_books: OrderedDict[str, Snapshot] = OrderedDict()
_refreshing: dict[str, asyncio.Task] = {}


def cached(device: str) -> Book | None:
    if not device_ctx.per_device.get() or device != device_ctx.current.get():
        return None
    entry = _books.get(device)
    return entry.names if entry is not None and entry.expires > time.monotonic() else None


async def _refresh(device: str, entry: Snapshot | None) -> None:
    try:
        data = await asyncio.to_thread(
            visioncare_client.phone_contacts, device, entry.hash if entry else None,
        )
        digest = data.get("hash")
        rows = data.get("contacts")
        if rows is not None:
            names = {}
            spellings = {}
            for row in rows:
                name = spellings.setdefault(row["name"].casefold(), row["name"])
                tails = tuple(row["number_tails"])
                names[name] = (*names.get(name, ()), *tails)
        elif entry and digest and digest == entry.hash:
            names = entry.names
        else:
            names = None
        snapshot = Snapshot(digest, names, time.monotonic() + (TTL_S if names is not None else _RETRY_S))
    except (visioncare_client.VisionCareAPIError, ValueError, TypeError, KeyError):
        snapshot = Snapshot(None, None, time.monotonic() + _RETRY_S)
    _books[device] = snapshot
    _books.move_to_end(device)
    if len(_books) > _MAX_BOOKS:
        _books.popitem(last=False)


def prefetch(device: str, *, hello: bool = False) -> None:
    """Start revalidation on connection and when the current snapshot expires."""
    if not device_ctx.per_device.get() or device != device_ctx.current.get():
        return
    entry = _books.get(device)
    if device in _refreshing or (not hello and entry and entry.expires > time.monotonic()):
        return
    if hello:
        # A reconnect may follow a pairing change. Wait for revalidation in the background.
        _books.pop(device, None)
    task = asyncio.create_task(_refresh(device, entry))
    _refreshing[device] = task
    task.add_done_callback(lambda _: _refreshing.pop(device, None))
