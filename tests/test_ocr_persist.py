"""OCR kết thúc sau một lần đọc. Nav tự tắt sau thời gian cấu hình."""

import asyncio
import json
from types import SimpleNamespace

import config
from lanes import nav_live, ocr_live
from live.session import LiveSession
from live.ws_adapter import LiveSocket


def test_ocr_reads_only_one_image_even_if_more_are_already_buffered(monkeypatch):
    from tests.test_anh_ocr import BurstRig, _jpeg, _plan

    rig = BurstRig(monkeypatch)
    monkeypatch.setattr(ocr_live.text_align, "plan_jpeg", lambda _: _plan(score=config.OCR_SHARP_GOOD))
    first, second = _jpeg(2048, 18), _jpeg(2048, 18, (140, 140, 140))
    asyncio.run(rig.run(first, second))
    assert rig.events[2:] == [{"t": "end"}, first, ocr_live.EXIT_READ]
    assert rig.session.closed.is_set()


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
