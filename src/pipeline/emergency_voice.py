"""Tên liên hệ khẩn cấp để đọc trước khi gọi ("Đang gọi khẩn cấp cho Mẹ.").

Số khẩn cấp chỉ nằm trong điện thoại; app đánh dấu người đó trong danh bạ đồng bộ qua AB. Lệnh khẩn cấp chỉ chạy khi câu đọc lại
tới được kính, nên tên chỉ được dùng khi audio của câu đó đã dựng xong; không thì đọc câu chung đã dựng sẵn.
"""

import asyncio
import logging
import threading

from lanes import phone
from pipeline import tts
from services import phone_contacts

logger = logging.getLogger("blind_assist")

REVALIDATE_S = 0.3  # hỏi lại AB lúc khẩn cấp: vừa đổi người mà đọc tên cũ là báo sai
BUILD_S = 1.0  # chờ dựng giọng tối đa; quá thì đọc câu chung
_build_lock = threading.Lock()


def _build(line: str) -> bool:
    with _build_lock:
        if tts.prerendered(line) is None:
            pcm = b"".join(tts.synthesize_stream(line))
            if not pcm:
                return False
            tts.register_phrase(line, pcm)
    return True


async def ready_name(device: str, *, revalidate_s: float = REVALIDATE_S, build_s: float = BUILD_S) -> str | None:
    """Tên đã sẵn sàng để đọc, hoặc None (chưa đồng bộ, số không có trong danh bạ, AB/TTS chậm)."""
    try:
        await phone_contacts.revalidate(device, revalidate_s)
        name = phone_contacts.emergency_name(device)
        if not name:
            return None
        build = asyncio.ensure_future(asyncio.to_thread(_build, phone.emergency_line(name)))
        build.add_done_callback(lambda t: t.cancelled() or t.exception())  # quá giờ vẫn dựng nốt cho lần sau
        return name if await asyncio.wait_for(asyncio.shield(build), build_s) else None
    except Exception as exc:  # noqa: BLE001 - thiếu tên không bao giờ được chặn cuộc gọi khẩn cấp
        logger.warning("Không đọc được tên liên hệ khẩn cấp, dùng câu chung (%s)", type(exc).__name__)
        return None


async def prepare(device: str) -> None:
    """Dựng sẵn câu có tên ngay khi kính nối."""
    await ready_name(device, revalidate_s=5.0, build_s=30.0)
