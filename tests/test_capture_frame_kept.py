"""Ảnh nét `capture` không được bị bỏ vì tới sát khung live (lỗi 09/12: chờ 12 s rồi đọc ảnh lượt cũ)."""
import asyncio
import io

from PIL import Image

from lanes import ocr_live
from live import protocol
from live.session import LiveSession


def _frame(width: int) -> bytes:
    out = io.BytesIO()
    Image.new("L", (width, width * 3 // 4), 128).save(out, format="JPEG")
    return bytes([protocol.FRAME_JPEG]) + out.getvalue()


class _Ws:
    """Giả WebSocket: trả lần lượt các khung, xong thì ngắt."""

    def __init__(self, frames):
        self._frames = list(frames)

    async def receive(self):
        if self._frames:
            await asyncio.sleep(0)
            return {"type": "websocket.receive", "bytes": self._frames.pop(0)}
        return {"type": "websocket.disconnect"}


def _run(frames, want_width):
    async def go():
        box = ocr_live._Mailbox()
        box.expect(want_width)
        session = LiveSession("tok", "t", "ocr")
        await ocr_live.receive_frames(_Ws(frames), box, session)
        return box.frame

    return asyncio.run(go())


def test_big_frame_right_after_live_frame_is_kept():
    # khung live QVGA rồi ảnh SVGA cách < 1/LIVE_MAX_FPS: trước đây ảnh SVGA bị bỏ
    kept = _run([_frame(320), _frame(800)], want_width=720)
    assert ocr_live._jpeg_size(kept)[0] == 800


def test_small_live_frame_does_not_overwrite_big_capture():
    kept = _run([_frame(800), _frame(320)], want_width=720)
    assert ocr_live._jpeg_size(kept)[0] == 800


def test_without_pending_capture_fps_cap_still_applies():
    kept = _run([_frame(320), _frame(640)], want_width=0)
    assert ocr_live._jpeg_size(kept)[0] == 320  # khung thứ hai tới sát bị bỏ như cũ


def test_wait_frame_clears_expectation():
    async def go():
        box = ocr_live._Mailbox()
        session = LiveSession("tok", "t", "ocr")
        box.closed = True
        assert await ocr_live._wait_frame(box, session, 720, 1.0) is None
        return box.want_width

    assert asyncio.run(go()) == 0
