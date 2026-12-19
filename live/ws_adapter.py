"""Giả `WebSocket` cho `ocr_live.run` / `nav_live.run` chạy trên socket phiên `/v2/session`.

Hai runner live viết cho `WS /v2/live` riêng và chỉ gọi đúng 3 method trên socket
(đọc từ `lanes/ocr_live.py::receive_frames`, `speak_ws`, `run` và
`lanes/nav_live.py::run`, `_speak_outbox`):

    await ws.receive()      -> dict kiểu starlette ("websocket.receive" / "websocket.disconnect")
    await ws.send_text(s)
    await ws.send_bytes(b)

Chỉ cài đúng ba method đó. Vòng nhận của phiên là nơi DUY NHẤT đọc socket thật;
nó đẩy khung live vào đây bằng `feed_frame` (khung 0x04 của kính đổi về 0x01 + JPEG
là định dạng `protocol.parse_frame` mong đợi) và báo ngắt bằng `feed_disconnect`.
"""

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from functools import cache
from pathlib import Path

import config
from live import camera_caps, protocol
from pipeline import adpcm, cues, speech

_QUEUE_MAX = 8  # runner chỉ giữ khung mới nhất (_Mailbox); đầy thì bỏ khung cũ nhất


@cache
def _shutter() -> bytes:
    wav = Path(__file__).resolve().parents[1] / "assets/cues/shutter.wav"
    pcm, _, _ = adpcm.decode_wav(wav.read_bytes())
    return adpcm.encode_blocks(pcm.astype("<i2", copy=False).tobytes())


class LiveSocket:
    def __init__(
        self,
        send_text: Callable[[str], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        speak_cues: bool = False,
        audio_lock: asyncio.Lock | None = None,
        debug: Callable[[dict], None] | None = None,
        latest_only: bool = False,
        camera: camera_caps.CameraCaps = camera_caps.DEFAULT,
        upright: Callable[[bytes], bytes] | None = None,
    ) -> None:
        # Xoay khung cho đúng chiều (pipeline/orientation.py), chạy ở thread ngay trước khi runner nhận khung.
        self._upright = upright
        # Năng lực camera/loa kính khai trong hello (cỡ ảnh lớn nhất, khung âm thanh khẩn 0x05).
        self.camera = camera
        # Khoá kênh audio 0x02 của phiên: mỗi câu nói (outbox nav, OCR, cue đọc thay clip) giữ nó trọn câu
        # để không xen với câu trả lời của lượt / kết quả hành động. Khung JSON không cần khoá.
        self.audio_lock = audio_lock
        # Chỉ phiên bật `hello.debug` (trang demo) mới có: runner gửi khung det/ocr bằng móc này,
        # không chờ và không bao giờ ném lỗi (xem `DeviceSession.emit_debug`).
        self.debug = debug
        # Kính có `cue_version` cũ hơn server (không có clip trong flash): khung
        # {"t":"cue"} đổi thành câu nói TTS, giống `_send_reply` làm với cue của lượt.
        self._speak_cues = speak_cues
        self._send_text = send_text
        self._send_bytes = send_bytes
        # Nav không có ảnh capture cần giữ riêng. Khi vòng nhận xả một đợt
        # khung tới dồn, runner chỉ nên nhìn khung cuối, kể cả trước mailbox.
        self._inbox: asyncio.Queue = asyncio.Queue(1 if latest_only else _QUEUE_MAX)
        self._closed = False

    # --- phía vòng nhận của phiên ---
    def feed_frame(self, jpeg: bytes) -> None:
        if self._closed:
            return
        if self._inbox.full():
            self._inbox.get_nowait()
        self._inbox.put_nowait({"type": "websocket.receive", "bytes": bytes([protocol.FRAME_JPEG]) + jpeg})

    def feed_disconnect(self) -> None:
        if self._closed:
            return
        self._closed = True
        while not self._inbox.empty():
            self._inbox.get_nowait()
        self._inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})

    # --- phía runner ---
    async def receive(self) -> dict:
        msg = await self._inbox.get()
        if self._upright is not None and msg.get("bytes"):
            jpeg = await asyncio.to_thread(self._upright, msg["bytes"][1:])
            msg = {**msg, "bytes": msg["bytes"][:1] + jpeg}
        return msg

    async def send_text(self, data: str) -> float | None:
        """Với cue chuyển sang audio, trả số giây phát còn lại ước tính."""
        if self._speak_cues and '"cue"' in data:
            try:
                frame = json.loads(data)
            except ValueError:
                frame = None
            if isinstance(frame, dict) and frame.get("t") == "cue":
                cue_id = str(frame.get("id", ""))
                text = cues.fallback_text(cue_id)
                loop = asyncio.get_running_loop()
                audio_until = 0.0
                async with self.audio_lock or contextlib.nullcontext():
                    if cue_id == "shutter":
                        await self._send_bytes(protocol.audio(_shutter()))
                    elif text:
                        async with contextlib.aclosing(speech.adpcm_stream([text])) as chunks:
                            async for chunk in chunks:
                                await self._send_bytes(protocol.audio(chunk))
                                now = loop.time()
                                if audio_until <= now:
                                    audio_until = now + config.V2_AUDIO_PREROLL_SECONDS
                                audio_until += len(chunk) / adpcm.BYTE_RATE
                return max(0.0, audio_until - loop.time())
        await self._send_text(data)
        return None

    async def send_bytes(self, data: bytes) -> None:
        await self._send_bytes(data)
