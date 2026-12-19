"""Luật chỉ hướng và hợp đồng WebSocket tìm đồ với detector giả."""

import asyncio
import io
import json
import queue
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

import config
from lanes import find_live, ocr_live
from live import camera_caps, device_session, find_grounding, find_vlm, protocol
from live.find_detector import Box
from live.session import sessions
from models import clef, llm
from pipeline import final_router
from pipeline.intent_early import Decision
from tests.test_v2_api import world as world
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


def _live_jpeg(width, pixel=0):
    file = io.BytesIO()
    Image.new("L", (width, width * 3 // 4), pixel).save(file, format="JPEG")
    return file.getvalue()


def _start(ws):
    _hello(ws, device="find-live-test")
    assert ws.receive_json()["t"] == "hello_ok"
    _send_turn(ws, "find")  # command alone suffices, even without a still image
    reply, _, _ = _recv_until_end(ws, "find")
    assert reply["live"] == "ocr"
    assert ws.receive_json() == {"t": "cam", "size": "uxga", "fps": 4, "quality": 12, "mode": "ocr"}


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
            jpeg = _live_jpeg(1600, i)
            ws.send_bytes(b"\x04" + jpeg)
            assert calls.get(timeout=2) == (jpeg, "key")
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_json()["t"] == "end"
        _sync(ws)
        assert sessions.active("find-live-test") is None
    assert spoken == ["Thấy chìa khoá ngay trước mặt.", find_live._FOUND]


def test_websocket_unknown_description_gets_guidance_without_translation(live_find, monkeypatch):
    import cv2
    import numpy as np

    rec, labels, spoken = live_find
    rec.text = "TÌM VÍ MÀU NÂU"
    labels["tìm ví màu nâu"] = clef.ClefResult("find", 0.98)
    monkeypatch.setattr(config, "FIND_VLM", True)
    monkeypatch.setattr(config, "FIND_GEMMA_WHERE", True)
    monkeypatch.setattr(find_live, "timeout_s", lambda: 2.0)
    called = []

    async def locate(frame, command, *, with_where=False):
        called.append(command.lower())
        assert with_where
        return find_vlm.Location(_box(scale=0.5), where="trên bàn")

    async def unexpected(*args, **kwargs):
        pytest.fail("Tên lạ phải vào thẳng VLM ảnh")

    monkeypatch.setattr(find_vlm, "locate", locate)
    monkeypatch.setattr(find_live, "target_prompt", unexpected)
    frame = np.random.default_rng(3).integers(40, 180, size=(180, 240), dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", cv2.resize(frame, (1600, 1200)))[1].tobytes()
    with client.websocket_connect("/v2/session") as ws:
        _start(ws)
        for _ in range(10):
            ws.send_bytes(b"\x04" + jpeg)
            time.sleep(0.06)
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_json()["t"] == "end"
        _sync(ws)
    assert called == ["tìm ví màu nâu"]
    assert spoken == ["Thấy ví màu nâu ngay trước mặt, trên bàn.", find_live._FOUND]


def test_websocket_find_timeout_without_frames(live_find, monkeypatch):
    monkeypatch.setattr(find_live, "timeout_s", lambda: 0.15)
    with client.websocket_connect("/v2/session") as ws:
        _start(ws)
        assert ws.receive_bytes() == b"\x02audio"
        assert ws.receive_json()["t"] == "end"
        _sync(ws)
        assert sessions.active("find-live-test") is None
    assert live_find[2] == ["Tôi không nhận được hình từ kính. Kiểm tra kết nối rồi thử lại."]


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
            ws.send_bytes(b"\x04" + _live_jpeg(1600))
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


def test_missing_target_keeps_spoken_guidance_without_repeating_every_frame():
    guide = find_live.Guidance()
    hints = []
    for frame in range(480):
        now = frame / 12
        guide.observe([], now)
        if line := guide.announcement(now):
            hints.append((now, line))
    assert [line for _, line in hints] == ["scan_left", "scan_right", "scan_left", "scan_right", "scan_left"]
    for first, second in zip(hints, hints[1:]):
        assert 7.9 <= second[0] - first[0] <= 8.2


def test_no_duplicate_scan_while_recovery_owns_the_guidance():
    guide = find_live.Guidance()
    for frame in range(480):
        now = frame / 12
        guide.observe([], now)
        assert guide.announcement(now, allow_scan=False) is None


@pytest.mark.parametrize("text", ("Tìm cái ghế", "Tìm giúp tôi cái cốc", "Kiếm ly nhé"))
def test_generic_target_accepts_one_stable_candidate(text):
    assert find_live._generic_request(text)
    small, large = _box(x=0.23, score=0.81), _box(x=0.65, scale=0.33, score=0.77)
    assert find_live._generic_boxes([small, large], None) == [large]
    assert find_live._generic_boxes([small, large], small) == [small]
    assert find_live._generic_boxes([large], small) == []
    assert not find_live._generic_boxes([_box(score=0.46)], None)
    assert not find_live._generic_boxes([_box(0.2, score=0.61), _box(0.75, score=0.6)], None)


@pytest.mark.parametrize("text", ("Tìm ghế màu đỏ", "Tìm cốc của tôi", "Tìm chìa khóa", "Ví đâu rồi"))
def test_specific_object_never_chooses_arbitrary_candidate(text):
    assert not find_live._generic_request(text)


def test_camera_gap_is_spoken_once_until_new_frames(monkeypatch):
    spoken = []
    guidance = find_live.Guidance()
    guidance.last_said = "right"
    async def speak(ws, phrases):
        spoken.extend(phrases)

    class Frames:
        closed = False
        n = 0
        async def take(self, timeout):
            self.n += 1
            self.closed = self.n >= 5
            return None

    frames = Frames()
    times = [10, 11, 14, 15, 17, 19]
    monkeypatch.setattr(find_live, "time", SimpleNamespace(monotonic=lambda: times[frames.n]))
    monkeypatch.setattr(ocr_live, "speak_ws", speak)
    async def run():
        return await find_live._follow(None, frames, SimpleNamespace(closed=asyncio.Event()),
                                       None, guidance, None)
    asyncio.run(run())
    assert spoken == [ocr_live.CAMERA_WAIT]
    for i in range(3):
        guidance.observe([_box(x=0.75)], 17 + i / 12)
    assert guidance.announcement(17.2) == "right"
    assert guidance.announcement(19.2) is None


@pytest.mark.parametrize("text", ("Tiếng giúp tôi cái ghế", "Giúp tôi tìm chiếc ghế", "Kiếm hộ em cái ghế"))
def test_find_lane_recovers_noun_when_help_phrase_is_clear(text):
    assert find_live.target_name(text) == "ghế"
    assert find_live._generic_request(text)
    assert not find_live._generic_request(text + " màu xanh")
    assert not find_live._generic_request(text + " của tôi")


def test_camera_counts_received_frames_and_steps_down_to_xga(monkeypatch, caplog):
    now = 10.0
    monkeypatch.setattr(find_live, "time", SimpleNamespace(monotonic=lambda: now))
    caplog.set_level("INFO", logger="blind_assist")
    commands = []

    async def send(text):
        commands.append(json.loads(text))

    async def check():
        nonlocal now
        box = find_live._FindMailbox()
        ws = SimpleNamespace(send_text=send, camera=camera_caps.CameraCaps("ov3660", "qxga"))
        await box.camera(ws, camera_caps.of(ws).fit(config.FIND_CAM_SIZE))
        old = _live_jpeg(800)
        box.put(old)
        assert box.frame is None
        fresh = _live_jpeg(1600)
        for _ in range(5):
            box.put(fresh)  # kể cả JPEG bị mailbox ghi đè
        assert box.frames == 5 and box.bytes == 5 * len(fresh)
        now += 3
        assert await box.adapt(ws, now)
        assert box.frame is None
        box.put(old)
        assert box.frames == 0  # ảnh nhỏ hơn ngưỡng SXGA
        now += 3
        assert await box.adapt(ws, now)
        now += 3
        assert not await box.adapt(ws, now)
        assert [cmd["size"] for cmd in commands] == ["uxga", "sxga", "xga"]
        assert all(cmd["fps"] == 4 and cmd["mode"] == "ocr" for cmd in commands)
        assert "1.67 fps, 5 khung" in caplog.text

    asyncio.run(check())


def test_camera_svga_glasses_start_at_svga_and_never_step_down(monkeypatch):
    """Kính XIAO 16/12 khai `max: svga`: tìm đồ xin SVGA, nhận ảnh 800 px, fps thấp cũng không hạ cỡ (không có cỡ nhỏ hơn
    đáng dùng) và không bao giờ xin lớn hơn."""
    now = 10.0
    monkeypatch.setattr(find_live, "time", SimpleNamespace(monotonic=lambda: now))
    commands = []

    async def send(text):
        commands.append(json.loads(text))

    async def check():
        nonlocal now
        box = find_live._FindMailbox()
        ws = SimpleNamespace(send_text=send, camera=camera_caps.parse({"camera": {"sensor": "ov2640", "max": "svga"}}))
        await box.camera(ws, camera_caps.of(ws).fit(config.FIND_CAM_SIZE))
        jpeg = _live_jpeg(800)
        box.put(jpeg)
        assert box.frame is not None and box.frames == 1
        now += 3
        assert not await box.adapt(ws, now)
        assert [cmd["size"] for cmd in commands] == ["svga"]

    asyncio.run(check())


def test_camera_keeps_uxga_at_min_fps_and_honors_legacy_ceiling(monkeypatch):
    now = 10.0
    monkeypatch.setattr(find_live, "time", SimpleNamespace(monotonic=lambda: now))

    async def send(text):
        assert json.loads(text)["size"] == "uxga"

    async def check():
        nonlocal now
        box = find_live._FindMailbox()
        ws = SimpleNamespace(send_text=send)
        await box.camera(ws, camera_caps.of(ws).fit("qxga"))
        jpeg = _live_jpeg(1440)
        for _ in range(6):
            box.put(jpeg)
        now += 3
        assert not await box.adapt(ws, now)
        assert box.frames == 6

    asyncio.run(check())
