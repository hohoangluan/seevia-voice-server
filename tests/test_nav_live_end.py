"""nav_live.run: "tắt cảnh báo" phải gửi {"t":"end"} để firmware tắt camera live.

Lỗi cũ (đo bằng seevia-test-kit 21/11): kính vẫn stream khung 0x04 nên luồng nhận thoát ở khung kế tiếp
và đặt `box.closed`; runner hiểu nhầm là kính ngắt kết nối nên không gửi `end` -> camera kính chạy mãi.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock


import config
from lanes import nav_live
from live import hazard, session as live_session
from live.session import LiveSession
from live.ws_adapter import LiveSocket
from pipeline import image_quality, phrases, tts
from tests.test_image_quality import _flat


def _setup(monkeypatch):
    texts: list[dict] = []

    async def send_text(s):
        texts.append(json.loads(s))

    async def send_bytes(b):
        pass

    monkeypatch.setattr(config, "LIVE_MAX_FPS", 0)
    monkeypatch.setattr(nav_live.hazard, "detector", lambda: object())
    safe = hazard.Hazard(0)
    monkeypatch.setattr(nav_live, "process_frame", lambda *a, **k: (safe, [], (0, 0)))
    ws = LiveSocket(send_text, send_bytes)
    session = LiveSession("tok-nav", "dev-nav-end", "nav", {})
    return ws, session, texts


async def _stream(ws, stop: asyncio.Event):
    while not stop.is_set():
        ws.feed_frame(b"\xff\xd8jpeg")  # kính vẫn gửi khung như ESP32 thật (8 fps)
        await asyncio.sleep(0.01)


def test_alert_off_sends_end_while_glasses_keep_streaming(monkeypatch):
    ws, session, texts = _setup(monkeypatch)

    async def scenario():
        stop = asyncio.Event()
        feeder = asyncio.create_task(_stream(ws, stop))
        runner = asyncio.create_task(nav_live.run(ws, session))
        await asyncio.sleep(0.15)
        session.closed.set()  # sessions.close_device(..., "nav") khi người dùng nói "tắt cảnh báo"
        await asyncio.wait_for(runner, 2.0)
        stop.set()
        await feeder

    asyncio.run(scenario())
    kinds = [t["t"] for t in texts]
    assert kinds[0] == "cam" and kinds[-1] == "end"


def test_nav_marks_bad_frames_but_still_detects():
    # Khung tối vẫn qua YOLO + luật cảnh báo (giữ recall vật cản); chỉ gắn lý do để báo "không nhìn rõ".
    detector, tracker = Mock(), Mock()
    detector.detect.return_value = []
    tracker.assess.return_value = nav_live.hazard.Hazard(0)
    result, detections, _ = nav_live.process_frame(detector, tracker, _flat(8), 123.0, None)
    assert result.image_rejection == image_quality.SCENE_DARK
    detector.detect.assert_called_once()
    tracker.assess.assert_called_once()


def test_nav_broken_jpeg_is_unclear_without_detection():
    detector, tracker = Mock(), Mock()
    result, detections, _ = nav_live.process_frame(detector, tracker, b"broken jpeg", 123.0, None)
    assert result.image_rejection == image_quality.SCENE_UNCLEAR and result.level == 0 and not detections
    assert not detector.mock_calls and not tracker.mock_calls


def test_nav_keeps_alert_rules_on_rejected_frames(monkeypatch):
    det, anti = Mock(), Mock()
    det.detect.return_value = []
    anti.decide.return_value = None
    monkeypatch.setattr(nav_live.hazard, "detector", lambda: det)
    monkeypatch.setattr(nav_live.hazard, "make_anti", lambda: anti)
    monkeypatch.setattr(config, "LIVE_MAX_FPS", 0)
    monkeypatch.setattr(config, "HAZARD_LOGIC", "area")

    async def run():
        rendered = asyncio.Event()

        async def send(_):
            pass

        ws = LiveSocket(send, send, debug=lambda _: rendered.set())
        session = LiveSession("tok-nav", "nav-visibility-test", "nav")
        runner = asyncio.create_task(nav_live.run(ws, session))
        try:
            dark, clear = _flat(8), _flat(128)
            for frame in (dark, clear):
                rendered.clear()
                ws.feed_frame(frame)
                await asyncio.wait_for(rendered.wait(), 2)
                assert session.latest_nav_frame[1] == frame
        finally:
            ws.feed_disconnect()
            await asyncio.wait_for(runner, 2)

    asyncio.run(run())
    assert det.detect.call_count == 2
    assert anti.decide.call_count == 2


def test_nav_visibility_notice_requires_continuous_loss_and_obeys_repeat_limit(monkeypatch):
    visibility = nav_live._Visibility()
    now = 100.0
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(nav_live, "time", clock)
    monkeypatch.setattr(live_session, "time", clock)
    for now in (100.0, 101.0, 102.0):
        assert visibility.observe(True, now) is None
    now = 103.0
    first = visibility.observe(True, now)
    assert first is not None and first.text == nav_live._VISIBILITY_NOTICE and first.valid()
    for now in range(104, 133):
        assert visibility.observe(True, now) is None
    now = 133.0
    second = visibility.observe(True, now)
    assert second is not None and second.valid() and not first.valid()
    assert visibility.observe(False, 133.1) is None
    assert not second.valid()
    for now in (160.0, 161.0, 162.0, 166.0, 167.0, 168.0):
        assert visibility.observe(True, now) is None
    assert visibility.observe(True, 169.0) is not None


def test_nav_reads_visibility_notice_without_an_obstacle_beep(monkeypatch):
    monkeypatch.setattr(nav_live, "_VISIBILITY_AFTER_S", 0)
    det = Mock()
    det.detect.return_value = []
    monkeypatch.setattr(nav_live.hazard, "detector", lambda: det)
    heard, frames = [], []

    async def fake_audio(lines):
        heard.extend(lines)
        yield b"notice-adpcm"

    monkeypatch.setattr(nav_live.speech, "adpcm_stream", fake_audio)

    async def run():
        audio_sent = asyncio.Event()

        async def send_text(text):
            frames.append(json.loads(text)["t"])

        async def send_bytes(block):
            assert block == b"\x02notice-adpcm"
            audio_sent.set()

        ws = LiveSocket(send_text, send_bytes)
        session = LiveSession("tok-nav", "nav-notice-test", "nav")
        runner = asyncio.create_task(nav_live.run(ws, session))
        try:
            ws.feed_frame(_flat(8))
            await asyncio.wait_for(audio_sent.wait(), 2)
        finally:
            ws.feed_disconnect()
            await asyncio.wait_for(runner, 2)

    asyncio.run(run())
    assert frames == ["cam"]
    assert heard == [nav_live._VISIBILITY_NOTICE]


def test_nav_visibility_and_scene_refusals_are_prerendered():
    speech = phrases.collect()
    for text in (image_quality.SCENE_DARK, image_quality.SCENE_BLUR, image_quality.SCENE_GLARE,
                 image_quality.SCENE_UNCLEAR, nav_live._VISIBILITY_NOTICE):
        assert tts.phrase_key(text) in speech


def test_disconnect_does_not_send_end(monkeypatch):
    ws, session, texts = _setup(monkeypatch)

    async def scenario():
        runner = asyncio.create_task(nav_live.run(ws, session))
        ws.feed_frame(b"\xff\xd8jpeg")
        await asyncio.sleep(0.05)
        ws.feed_disconnect()
        await asyncio.wait_for(runner, 2.0)

    asyncio.run(scenario())
    assert "end" not in [t["t"] for t in texts]


def test_nav_socket_drops_stale_burst_before_receiver_runs():
    async def send(_):
        pass

    async def scenario():
        ws = LiveSocket(send, send, latest_only=True)
        for i in range(8):
            ws.feed_frame(bytes([i]))
        msg = await ws.receive()
        assert msg["bytes"] == b"\x01\x07"

        ws.feed_frame(b"old")
        ws.feed_disconnect()
        assert (await ws.receive())["type"] == "websocket.disconnect"

    asyncio.run(scenario())


def test_nav_runs_while_default_executor_is_busy(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    ws, session, _ = _setup(monkeypatch)
    entered = asyncio.Event()
    unblock = threading.Event()

    async def scenario():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        busy = loop.run_in_executor(None, unblock.wait)
        process = nav_live.process_frame

        def observed(*args):
            loop.call_soon_threadsafe(entered.set)
            return process(*args)

        monkeypatch.setattr(nav_live, "process_frame", observed)
        runner = asyncio.create_task(nav_live.run(ws, session))
        try:
            ws.feed_frame(b"\xff\xd8jpeg")
            await asyncio.wait_for(entered.wait(), 1)
        finally:
            unblock.set()
            await busy
            ws.feed_disconnect()
            await asyncio.wait_for(runner, 2)

    asyncio.run(scenario())


def test_no_frames_warns_at_start_and_after_loss_then_invalidates_on_recovery(monkeypatch):
    visibility = nav_live._Visibility()
    now = 100.0
    monkeypatch.setattr(live_session, "time", SimpleNamespace(monotonic=lambda: now))
    assert visibility.no_frame(100, 102.9) is None
    now = 103.0
    first = visibility.no_frame(100, now)
    assert first is not None and first.valid()
    assert visibility.no_frame(100, 105) is None
    visibility.observe(False, 106)
    visibility.observe(True, 107)
    assert not first.valid()
    visibility.observe(False, 140)
    assert visibility.no_frame(100, 141) is None
    now = 143.0
    second = visibility.no_frame(100, now)
    assert second is not None and second.valid()
    visibility.observe(False, 144)
    assert not second.valid()


def test_open_socket_without_camera_frames_announces_loss_without_hazard(monkeypatch):
    ws, session, texts = _setup(monkeypatch)
    monkeypatch.setattr(nav_live, "_VISIBILITY_AFTER_S", 0)
    heard = []

    async def run():
        spoken = asyncio.Event()

        async def audio(lines):
            heard.extend(lines)
            spoken.set()
            yield b"notice"

        monkeypatch.setattr(nav_live.speech, "adpcm_stream", audio)
        runner = asyncio.create_task(nav_live.run(ws, session))
        try:
            await asyncio.wait_for(spoken.wait(), 2)
        finally:
            ws.feed_disconnect()
            await asyncio.wait_for(runner, 2)

    asyncio.run(run())
    assert heard == [nav_live._VISIBILITY_NOTICE]
    assert [t["t"] for t in texts] == ["cam"]
