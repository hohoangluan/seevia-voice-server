"""Danh bạ người thân của chủ kính (AB `GET /api/v1/service/messages/contacts`), cache theo kính.

Dùng để (1) dời ranh giới tên/lời nhắn sau khi LLM trích (`lanes.phone.repair`), (2) làm hotword STT tên người thân.
Không bao giờ chặn lượt: lỗi/chậm -> `None` (giữ nguyên tham số LLM), lần sau thử lại.
"""

import asyncio
import logging
import time

import config
from pipeline import device_ctx
from services import visioncare_client

logger = logging.getLogger("blind_assist")

_TTL_S = 300.0
_FAIL_RETRY_S = 30.0
_cache: dict[str, tuple[list[str] | None, float]] = {}


def reset() -> None:
    _cache.clear()


def _flatten(rows: list[dict]) -> list[str]:
    out: list[str] = []
    for row in rows or ():
        for name in (row.get("display_name"), *(row.get("aliases") or ())):
            if isinstance(name, str) and name.strip() and name.strip() not in out:
                out.append(name.strip())
    return out


def _set_hotwords(names: list[str]) -> None:
    try:
        from pipeline import stt

        stt.set_user_hotwords(names)
    except Exception:  # noqa: BLE001 - hotword chỉ là phụ
        logger.debug("hotword tên người thân lỗi")


def cached_names(device: str | None = None) -> list[str] | None:
    """Chỉ đọc tên đang còn hạn trong RAM của kính."""
    hit = _cache.get(device or device_ctx.current.get())
    if hit is not None and time.monotonic() - hit[1] < _TTL_S:
        return hit[0]
    return None


async def names(device: str | None = None, timeout: float = 1.0) -> list[str] | None:
    """Tên + bí danh (theo thứ tự ưu tiên của AB); `None` khi chưa lấy được."""
    device = device or device_ctx.current.get()
    now = time.monotonic()
    hit = _cache.get(device)
    if hit is not None and now - hit[1] < (_TTL_S if hit[0] is not None else _FAIL_RETRY_S):
        return hit[0]
    if not config.VISIONCARE_HOST_URL:
        return None
    token = device_ctx.current.set(device)  # to_thread chép ContextVar: client gửi đúng mã kính
    try:
        rows = await asyncio.to_thread(visioncare_client.contacts, timeout)
    except Exception:  # noqa: BLE001
        logger.info("danh bạ AB chưa lấy được")
        stale = hit[0] if hit is not None else None
        _cache[device] = (stale, now if stale is None else hit[1])
        return stale
    finally:
        device_ctx.current.reset(token)
    found = _flatten(rows)
    _cache[device] = (found, now)
    _set_hotwords(found)
    return found


def prefetch(device: str) -> None:
    """Lấy sẵn lúc kính nối (hotword cho lượt đầu, tách tên không phải chờ)."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    loop.create_task(names(device))
