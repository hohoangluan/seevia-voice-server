"""12/12 người dùng chốt: đọc chữ là chế độ live bền (giữ tới khi đổi chế độ), nav tự tắt sau 30 phút."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

import config
from lanes import nav_live, ocr_live
from live.session import LiveSession
from live.ws_adapter import LiveSocket

CAPTURED = b"capture"


class _Rig:
    def __init__(self, monkeypatch, *, boxes=((150, 180, 490, 230),)):
        self.texts: list[dict] = []
        self.reads: list[bytes] = []
        self.said: list[str] = []
        self.level = {b"a": 50, b"b": 200, b"blank": 128}

        async def send_text(s):
            self.texts.append(json.loads(s))

        async def send_bytes(b):
            pass

        async def speak(ws, text):
            self.said.append("".join(text))

        async def fake_read(ws, session, jpeg, mode, attempt_id):
            self.reads.append(jpeg)

        monkeypatch.setattr(config, "OCR_LIVE_PERSIST", True)
        monkeypatch.setattr(config, "OCR_GOOD_FRAMES", 1)
        monkeypatch.setattr(config, "LIVE_MAX_FPS", 0)
        monkeypatch.setattr(ocr_live, "_REARM_COOLDOWN_S", 0.0)
        monkeypatch.setattr(ocr_live, "_NO_TEXT_EARLY_S", 0.2)
        monkeypatch.setattr(ocr_live, "speak_ws", speak)
        monkeypatch.setattr(ocr_live, "_speak_read", fake_read)
        monkeypatch.setattr(ocr_live, "_jpeg_size", lambda f: (1600, 1200) if f == CAPTURED else (640, 480))
        monkeypatch.setattr(ocr_live.text_align, "decode_gray",
                            lambda f: (np.full((480, 640), self.level.get(f, 128), np.uint8), 640))
        monkeypatch.setattr(ocr_live.text_align, "detector",
                            lambda: SimpleNamespace(detect=lambda g: list(boxes) if g[0, 0] != 128 else []))
        self.ws = LiveSocket(send_text, send_bytes)
        self.session = LiveSession("tok", "dev-persist", "ocr", {"mode": "read"})

    def captures(self) -> int:
        return sum(1 for t in self.texts if t["t"] == "capture")

    async def until(self, predicate, timeout=6.0):
        async with asyncio.timeout(timeout):
            while not predicate():
                await asyncio.sleep(0.02)


def test_reads_again_only_when_new_text_arrives_and_never_exits(monkeypatch):
    rig = _Rig(monkeypatch)

    async def go():
        task = asyncio.create_task(ocr_live.run(rig.ws, rig.session))
        try:
            rig.ws.feed_frame(b"a")
            await rig.until(lambda: rig.captures() == 1)
            rig.ws.feed_frame(CAPTURED)
            await rig.until(lambda: len(rig.reads) == 1)
            for _ in range(6):  # vẫn là chữ cũ: không đọc lặp
                rig.ws.feed_frame(b"a")
                await asyncio.sleep(0.05)
            assert rig.captures() == 1 and not task.done()
            rig.ws.feed_frame(b"b")  # chữ mới
            await rig.until(lambda: rig.captures() == 2)
            rig.ws.feed_frame(CAPTURED)
            await rig.until(lambda: len(rig.reads) == 2)
            await asyncio.sleep(0.1)
            assert not task.done(), "đọc xong vẫn ở chế độ đọc chữ"
        finally:
            rig.session.closed.set()  # người dùng đổi chế độ
            rig.ws.feed_disconnect()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 3)

    asyncio.run(go())
    assert all(t["t"] != "end" for t in rig.texts)
    assert ocr_live.EXIT_READ not in rig.said


def test_no_text_is_announced_once_and_mode_stays_on(monkeypatch):
    rig = _Rig(monkeypatch)

    async def go():
        task = asyncio.create_task(ocr_live.run(rig.ws, rig.session))
        try:
            for _ in range(30):
                rig.ws.feed_frame(b"blank")
                await asyncio.sleep(0.05)
            assert not task.done()
        finally:
            rig.session.closed.set()
            rig.ws.feed_disconnect()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 3)

    asyncio.run(go())
    assert rig.said.count(ocr_live.NO_TEXT) == 1
    assert ocr_live.EXIT_READ not in rig.said and all(t["t"] != "end" for t in rig.texts)


def test_nav_turns_itself_off_after_max_seconds(monkeypatch):
    monkeypatch.setattr(config, "NAV_MAX_S", 0.3)
    texts, outbox_texts = [], []

    async def send_text(s):
        texts.append(json.loads(s))

    async def send_bytes(b):
        pass

    monkeypatch.setattr(nav_live.hazard, "detector", lambda: SimpleNamespace(detect=lambda b: []))
    session = LiveSession("tok", "dev-nav-expiry", "nav", {})
    ws = LiveSocket(send_text, send_bytes)

    async def drain():  # thay người đọc outbox: phát câu rồi báo đã nói
        while True:
            try:
                item = session.outbox.get_nowait()
            except Exception:
                await asyncio.sleep(0.02)
                continue
            outbox_texts.append(item.text)
            item.sent.set()

    async def go():
        drainer = asyncio.create_task(drain())
        monkeypatch.setattr(nav_live, "_speak_outbox", lambda *a, **k: asyncio.sleep(3600))
        try:
            await asyncio.wait_for(nav_live.run(ws, session), 5)
        finally:
            drainer.cancel()

    asyncio.run(go())
    assert outbox_texts == [nav_live.NAV_AUTO_OFF]
    assert session.closed.is_set() and any(t["t"] == "end" for t in texts)


def test_new_phrase_is_prerendered():
    assert nav_live.NAV_AUTO_OFF in nav_live.STATIC_SPEECH
    assert config.NAV_MAX_S == 1800 or "NAV_MAX_S" in __import__("os").environ
