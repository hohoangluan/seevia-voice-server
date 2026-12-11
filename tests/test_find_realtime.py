"""Luật chỉ hướng và hợp đồng WebSocket tìm đồ với detector giả."""

import asyncio
import queue
import threading
import time
from types import SimpleNamespace

import pytest

import config
from lanes import find_live, ocr_live
from live import device_session, find_grounding, find_vlm, protocol
from live.find_detector import Box
from live.session import sessions
from models import clef, llm
from pipeline import final_router
from pipeline.intent_early import Decision
from tests.test_v2_api import world  # noqa: F401
from tests.test_v2_session import _hello, _recv_until_end, _send_turn, _sync, client


def _box(x=0.5, scale=0.2, score=0.8):
    return Box(x - scale / 2, 0.5 - scale / 2, x + scale / 2, 0.5 + scale / 2, score)


def _settle(guide, seconds, boxes):
    for frame in range(3):
        guide.observe(boxes, seconds + frame * 0.08)
    return guide.announcement(seconds + 0.16)


def test_direction_growth_center_and_completion():
    guide = find_live.Guidance()
    assert _settle(guide, 0, [_box(x=0.33)]) == "left"
    assert _settle(guide, 0.3, [_box(x=0.33)]) is None
    assert _settle(guide, 1.6, [_box(x=0.67)]) == "right"
    assert _settle(guide, 3.2, [_box()]) == "center"
    assert _settle(guide, 3.6, [_box(scale=0.25)]) is None  # chưa đến nhịp nói tiếp
    assert _settle(guide, 4.0, [_box(scale=0.25)]) is None
    assert _settle(guide, 4.4, [_box(scale=0.28)]) is None
    assert _settle(guide, 4.8, [_box(scale=0.28)]) == "closer"
    assert _settle(guide, 5.2, [_box(scale=0.36)]) is None
    assert _settle(guide, 5.6, [_box(scale=0.44)]) is None
    assert _settle(guide, 6.0, [_box(scale=0.44)]) is None
    assert _settle(guide, 6.4, [_box(scale=0.44)]) == "near"


def test_ambiguous_and_missing_frames_do_not_guess_direction():
    guide = find_live.Guidance()
    assert _settle(guide, 0, [_box(0.3), _box(0.7)]) == "scan_left"
    assert _settle(guide, 1.6, []) is None
    assert _settle(guide, 2, [_box(0.3)]) == "left"
    guide.observe([], 2.3)
    guide.observe([_box(0.3)], 2.38)
    assert guide.announcement(4) is None
    assert _settle(guide, 4.2, []) == "scan_right"


def test_isolated_large_box_and_old_track_cannot_finish():
    guide = find_live.Guidance()
    for t in (0.0, 1.0, 2.0):
        guide.observe([_box(scale=0.5)], t)
        assert guide.announcement(t) is None
    guide.observe([], 2.1)
    assert guide.announcement(2.1) is None


def test_grounding_recovery_tracks_fresh_box_and_drops_lost_object(monkeypatch, tmp_path):
    import cv2
    import numpy as np

    image = np.zeros((180, 240), dtype=np.uint8)
    image[60:120, 80:160] = np.random.default_rng(7).integers(0, 256, size=(60, 80), dtype=np.uint8)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 7], [0, 1, 2]]), (240, 180))
    original = Box(80 / 240, 60 / 180, 160 / 240, 120 / 180, 0.85)
    monkeypatch.setattr(find_grounding, "_probe", lambda *args: [original])

    def jpeg(frame):
        return cv2.imencode(".jpg", frame)[1].tobytes()

    async def check():
        recovery = find_grounding.Recovery(tmp_path, "metal key")
        try:
            assert await recovery.update(jpeg(image), 1.0) == []
            await recovery.task
            shifted = await recovery.update(jpeg(moved), 1.08)
            assert shifted and shifted[0].center_x == pytest.approx(original.center_x + 7 / 240, abs=0.01)
            assert await recovery.update(jpeg(np.zeros_like(image)), 1.16) == []
        finally:
            await recovery.reset()

    asyncio.run(check())


def test_vietnamese_targets_preserve_distinguishing_words(monkeypatch):
    prompts = []

    async def complete(messages, **kwargs):
        prompts.extend(messages)
        return '```json\n{"target": "red spectacles case"}\n```'

    monkeypatch.setattr(llm, "complete", complete)
    assert asyncio.run(find_live.target_prompt("Tìm chìa khoá")) == "key"
    assert asyncio.run(find_live.target_prompt("Điện thoại tôi đâu?")) == "cell phone"
    assert asyncio.run(find_live.target_prompt("Tìm cái cốc")) == "cup, drinking glass"
    assert asyncio.run(find_live.target_prompt("Tìm cái ly")) == "cup, drinking glass"
    assert asyncio.run(find_live.target_prompt("Tìm giúp tôi cái")) is None
    assert prompts == []
    assert asyncio.run(find_live.target_prompt("Tìm hộp kính màu đỏ")) == "red spectacles case"
    assert "hộp kính màu đỏ" in str(prompts)


def test_find_without_live_support_reports_unavailable(monkeypatch):
    monkeypatch.setattr(find_live, "available", lambda: False)
    ctx = final_router.TurnContext("find-test", "turn", None, None)
    reply = asyncio.run(final_router._lane_b(ctx, Decision("find"), "Tìm cái cốc"))
    assert (reply.lane, reply.live, reply.error_code) == ("B", None, "FIND_UNAVAILABLE")
    assert reply.speech == [find_vlm.UNAVAILABLE]


def test_vlm_can_open_camera_without_local_weights(monkeypatch):
    monkeypatch.setattr(find_live, "_has_detector", lambda: False)
    monkeypatch.setenv("FIND_LIVE", "1")
    monkeypatch.setattr(config, "FIND_VLM", False)
    assert not find_live.available()
    monkeypatch.setattr(config, "FIND_VLM", True)
    assert find_live.available()
    monkeypatch.setenv("FIND_LIVE", "0")
    assert not find_live.available()


@pytest.fixture
def live_find(world, monkeypatch):
    recognizer, labels, _ = world
    recognizer.text = "TÌM CHÌA KHOÁ"
    labels["tìm chìa khoá"] = clef.ClefResult("find", 0.98)
    monkeypatch.setattr(find_live, "available", lambda: True)
    monkeypatch.setattr(find_live, "_has_detector", lambda: True)
    monkeypatch.setattr(config, "FIND_VLM", False)
    monkeypatch.setattr(config, "LIVE_MAX_FPS", 0)
    spoken = []

    async def speak(ws, phrases):
        spoken.extend(phrases)
        await ws.send_bytes(b"\x02audio")

    monkeypatch.setattr(ocr_live, "speak_ws", speak)
    return recognizer, labels, spoken


def _start(ws):
    _hello(ws, device="find-live-test")
    assert ws.receive_json()["t"] == "hello_ok"
    _send_turn(ws, "find")  # command alone suffices, even without a still image
    reply, _, _ = _recv_until_end(ws, "find")
    assert reply["live"] == "ocr"
    assert ws.receive_json() == {"t": "cam", "size": "vga", "fps": 12, "quality": 12, "mode": "ocr"}


def test_websocket_find_near_then_end(live_find, monkeypatch):
    _, _, spoken = live_find
    calls = queue.Queue()

    def detect(jpeg, target, received_at):
        calls.put((jpeg, target))
        return [_box(scale=0.5)]

    monkeypatch.setattr(find_live, "detect", detect)
    with client.websocket_connect("/v2/session") as ws:
        _start(ws)
        for i in range(3):
            jpeg = bytes([i])
            ws.send_bytes(b"\x04" + jpeg)
            assert calls.get(timeout=2) == (jpeg, "key")
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_json()["t"] == "end"
        _sync(ws)
        assert sessions.active("find-live-test") is None
    assert spoken == ["Ngay trước mặt, đưa tay ra."]


def test_websocket_unknown_description_gets_guidance_without_translation(live_find, monkeypatch):
    import cv2
    import numpy as np

    rec, labels, spoken = live_find
    rec.text = "TÌM VÍ MÀU NÂU"
    labels["tìm ví màu nâu"] = clef.ClefResult("find", 0.98)
    monkeypatch.setattr(config, "FIND_VLM", True)
    monkeypatch.setattr(find_live, "timeout_s", lambda: 2.0)
    called = []

    async def locate(frame, command):
        called.append(command.lower())
        return find_vlm.Location(_box(scale=0.5))

    async def unexpected(*args, **kwargs):
        pytest.fail("Tên lạ phải vào thẳng VLM ảnh")

    monkeypatch.setattr(find_vlm, "locate", locate)
    monkeypatch.setattr(find_live, "target_prompt", unexpected)
    frame = np.random.default_rng(3).integers(40, 180, size=(180, 240), dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
    with client.websocket_connect("/v2/session") as ws:
        _start(ws)
        for _ in range(10):
            ws.send_bytes(b"\x04" + jpeg)
            time.sleep(0.06)
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_json()["t"] == "end"
        _sync(ws)
    assert called == ["tìm ví màu nâu"]
    assert spoken == ["Ngay trước mặt, đưa tay ra."]


def test_websocket_find_timeout_without_frames(live_find, monkeypatch):
    monkeypatch.setattr(find_live, "timeout_s", lambda: 0.15)
    with client.websocket_connect("/v2/session") as ws:
        _start(ws)
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_json()["t"] == "end"
        _sync(ws)
        assert sessions.active("find-live-test") is None
    assert live_find[2] == ["Hết thời gian tìm đồ."]


@pytest.mark.parametrize("stop", ("cancel", "turn_start"))
def test_websocket_cancel_while_detector_running(live_find, monkeypatch, stop):
    recognizer, labels, spoken = live_find
    entered, release = threading.Event(), threading.Event()

    def detect(*args):
        entered.set()
        release.wait(2)
        return [_box(scale=0.5)]

    monkeypatch.setattr(find_live, "detect", detect)
    try:
        with client.websocket_connect("/v2/session") as ws:
            _start(ws)
            ws.send_bytes(b"\x04frame")
            assert entered.wait(2)
            if stop == "turn_start":
                recognizer.text = "DỪNG"
                labels["dừng"] = clef.ClefResult("chat", 0.98)
                _send_turn(ws, "stop")
                assert ws.receive_json()["t"] == "end"
                assert _recv_until_end(ws, "stop")[0].get("live") is None
            else:
                ws.send_json({"t": "cancel"})
                assert ws.receive_json()["t"] == "end"
            _sync(ws)
            assert sessions.active("find-live-test") is None
    finally:
        release.set()
    assert spoken == []


def test_find_sends_frames_and_boxes_to_the_monitor_page(monkeypatch):
    seen, frames = [], [b"frame-1", b"frame-2", b"frame-3"]

    class Frames:
        closed, taken_at = False, 0.0

        async def take(self, timeout):
            self.taken_at = find_live.time.monotonic()
            return frames.pop(0)

    async def speak(ws, phrases):
        pass

    monkeypatch.setattr(find_live, "detect", lambda *args: [_box(scale=0.5)])
    monkeypatch.setattr(find_live, "_has_detector", lambda: True)
    monkeypatch.setattr(ocr_live, "speak_ws", speak)

    async def go():
        session = SimpleNamespace(closed=asyncio.Event())
        ws = SimpleNamespace(debug=seen.append)
        return await find_live._follow(ws, Frames(), session, "key", find_live.Guidance(), None)

    assert asyncio.run(go())[0] == "success"
    assert [f[protocol.DEBUG_JPEG] for f in seen] == [b"frame-1", b"frame-2", b"frame-3"]
    assert seen[0]["t"] == "det" and seen[0]["sent"] is False and seen[0]["hazard"] is None
    assert seen[0]["boxes"] == [{"kind": "key", "score": 0.8, "box": [0.25, 0.25, 0.75, 0.75], "level": 0}]


@pytest.mark.parametrize(("params", "ocr", "find"), [({"find_text": "tìm cốc"}, False, True), ({}, True, False)])
def test_mode_frame_tells_find_apart_from_reading(monkeypatch, params, ocr, find):
    monkeypatch.setattr(device_session.sessions, "active", lambda device: SimpleNamespace(mode="ocr", params=params))
    frame = device_session.DeviceSession._mode_frame(SimpleNamespace(device="d-mode", walking=None))
    assert frame["ocr"] is ocr and frame.get("find", False) is find
