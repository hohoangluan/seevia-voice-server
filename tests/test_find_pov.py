"""Cross-camera regressions from recorded and public video."""
import asyncio
import base64
import io
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

import config
from lanes import find_live
from live import find_vlm, find_vlm_recovery
from live.find_detector import Box
from models.llm import client


def test_gemma_request_isolated_from_cloudflare_and_router(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", True)
    monkeypatch.setattr(config, "FIND_GEMMA_MODEL", "local-gemma")
    monkeypatch.setattr(config, "FIND_GEMMA_BASE_URL", "https://gemma.test/v1")
    monkeypatch.setattr(config, "FIND_GEMMA_API_KEY", "only-gemma")
    monkeypatch.setattr(config, "LLM_ALT_SERVICE_TIER", "priority")
    monkeypatch.setattr(config, "LLM_MODEL", "other-model")
    monkeypatch.setattr(config, "LLM_STRUCTURED", True)
    monkeypatch.setattr(config, "FIND_GEMMA_SOFT_TOKENS", 1120)
    monkeypatch.setattr(config, "FIND_GEMMA_IMAGE_SIDE", 896)
    monkeypatch.setattr(config, "FIND_GEMMA_WHERE", True)

    async def complete(branch, messages, max_tokens, purpose, ledger, extra):
        assert branch.order == ["https://gemma.test/v1"]
        assert branch.headers() == {"Authorization": "Bearer only-gemma"}
        assert purpose == "find"
        body = client._body_for(branch, messages, max_tokens, False, **extra)
        assert body["model"] == "local-gemma"
        assert body["mm_processor_kwargs"] == {"max_soft_tokens": 1120}
        image_url = body["messages"][0]["content"][0]["image_url"]["url"]
        with Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1]))) as jpeg:
            assert jpeg.size == (896, 672)
        assert '"where"' in messages[0]["content"][1]["text"]
        assert "service_tier" not in body
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "y first" in messages[0]["content"][1]["text"]
        assert "cốc màu trắng" in messages[0]["content"][1]["text"]
        return {"message": {"content": '{"box_2d":[120,720,420,890],"where":"trên bàn, cạnh máy tính"}'}}

    monkeypatch.setattr(client, "_complete_once", complete)
    jpg = io.BytesIO()
    Image.new("RGB", (1600, 1200)).save(jpg, format="JPEG")
    loc = asyncio.run(find_vlm.locate(jpg.getvalue(), "Tìm cốc màu trắng", with_where=True))
    assert loc.box == Box(0.72, 0.12, 0.89, 0.42)
    assert loc.where == "trên bàn, cạnh máy tính"
    assert find_vlm.direction(loc.box) == "right"


@pytest.mark.parametrize("bad", ["null", "{}", '{"box":[0,0,1,1]}', '{"box_2d":[0.1,0.2,0.3,0.4]}',
                                 '{"box_2d":[0,true,1,900]}', '{"box_2d":[100,0,20,120]}',
                                 '{"box_2d":[1,5,1001,500]}', '{"box_2d":[1,50,200,50]}'])
def test_gemma_no_guessing_axis_or_scale(bad):
    with pytest.raises(ValueError):
        find_vlm.parse_gemma(bad)


@pytest.mark.parametrize("raw,box", [
    ('```json\n[\n  {"box_2d": [432, 275, 581, 381]}\n]\n```', (0.275, 0.432, 0.381, 0.581)),
    ('```json\n[721, 775, 842, 814]\n```', (0.775, 0.721, 0.814, 0.842)),
    ('[{"box_2d": [0, 0, 100, 100], "label": "cái ghế"}, {"box_2d": [500, 500, 900, 900], "label": "cái ghế"}]',
     (0.5, 0.5, 0.9, 0.9)),
])
def test_gemma_native_list_format(raw, box):
    """16/12: ở 1120 token ảnh Gemma trả danh sách phát hiện gốc; 45/140 phản hồi đúng hộp từng bị coi là lỗi."""
    assert find_vlm.parse_gemma(raw).box == Box(*box)


def test_gemma_empty_list_is_not_found():
    assert find_vlm.parse_gemma('{"box_2d":[]}') == find_vlm.Location()
    assert find_vlm.parse_gemma("```json\n[]\n```") == find_vlm.Location()


def test_explicit_negative():
    assert find_vlm.parse_gemma('{"box_2d":null}') == find_vlm.Location()
    text = "I did not find any bounding box detections for cái ghế."
    assert find_vlm.parse_gemma(text) == find_vlm.Location()


def test_optional_specialist_never_broadens_prompt(monkeypatch):
    calls = []
    monkeypatch.setenv("FIND_LIVE_COCO", "1")
    specialist = SimpleNamespace(detect=lambda jpeg, target: calls.append(("static", target)))
    old = SimpleNamespace(detect=lambda jpeg, target, score: calls.append(("open", target)))
    monkeypatch.setattr(find_live, "_common_detector", lambda path: specialist)
    monkeypatch.setattr(find_live, "_detector", lambda *args: old)
    for target in ("chair", "red chair", "water bottle", "key", "remote control"):
        find_live.detect(b"frame", target, find_live.time.monotonic())
    assert calls == [("static", "chair"), ("open", "red chair"), ("open", "water bottle"),
                     ("open", "key"), ("static", "remote control")]
    monkeypatch.setattr(find_live, "_common_detector", lambda path: None)
    find_live.detect(b"frame", "chair", find_live.time.monotonic())
    assert calls[-1] == ("open", "chair")


def test_bounds_and_final_hint_do_not_invent_success_or_a_current_location():
    g = find_live.Guidance()
    clipped = Box(0.20, 0.35, 0.80, 1.0)
    assert g.timeout_line(0) == find_live._NO_IMAGE
    g.observe([], -0.1)
    assert g.timeout_line(0) == find_live._NOT_FOUND
    for i in range(3):
        g.observe([clipped], i / 12)
    assert g.announcement(0.2) == "down_center"
    assert "Hơi cúi xuống." in g.timeout_line(0.21)
    assert g.tracked_at(1.1) is None
    assert "không còn thấy rõ" in g.timeout_line(1.1)
    assert g.timeout_line(3.5) == find_live._NO_IMAGE
    assert find_vlm.placement(Box(0.8, 0, 1, 0.43)) == "up_right"
    assert find_vlm.placement(Box(0.04, 0.84, 0.25, 0.96)) == "down_left"


def test_fixed_region_rejects_object_removed_from_same_background():
    im = np.zeros((160, 200), np.uint8)
    im[48:112, 60:140] = np.random.default_rng(0).integers(0, 255, (64, 80), dtype=np.uint8)
    jpg = cv2.imencode(".jpg", im)[1].tobytes()
    box = Box(0.30, 0.30, 0.70, 0.70)
    track = find_vlm_recovery._FixedRegion(jpg, box)
    assert track.update(jpg) == box
    im[48:112, 60:140] = 100
    assert track.update(cv2.imencode(".jpg", im)[1].tobytes()) is None


@pytest.mark.parametrize("candidate", [Box(0.12, 0.2, 0.18, 0.29), Box(0, 0.468, 0.073, 0.643)])
def test_small_or_cropped_gemma_box_needs_fresh_second_detection(monkeypatch, candidate):
    monkeypatch.setattr(config, "FIND_GEMMA", True)
    monkeypatch.setattr(config, "FIND_VLM_INFLIGHT", 1)
    monkeypatch.setattr(config, "FIND_VLM_STAGGER_S", 0.0)
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 0.0)
    monkeypatch.setattr(find_vlm_recovery, "_sharpness", lambda frame: 1)
    monkeypatch.setattr(find_vlm_recovery, "_seed", lambda *args: (SimpleNamespace(update=lambda frame: candidate), candidate))

    async def locate(*args, **kwargs):
        return find_vlm.Location(candidate)

    monkeypatch.setattr(find_vlm, "locate", locate)
    monkeypatch.setattr(find_vlm_recovery, "_verify_detail", locate)

    async def check():
        r = find_vlm_recovery.Recovery("Tìm điện thoại", 0, known=False)
        for i, expected in [(0, None), (0.5, candidate)]:
            await r.update(b"a", i)
            await r.probes[0].task
            assert await r.update(b"b", i + 0.35) == expected
        assert await r.update(b"c", 2.5) == candidate
        assert not r.probes
        await r.reset()
        assert r.previous is None

    asyncio.run(check())


def test_acquisition_keeps_confirmed_object_but_rejects_uncertain_start():
    weak = Box(0.3, 0.2, 0.7, 0.5, 0.61)
    for name in ("bowl", "laptop", "cell phone"):
        assert find_live._acquire([weak], name, None) == []
        assert find_live._acquire([weak], name, weak) == [weak]
    partial = Box(0.37, 0, 0.59, 0.76, 0.93)
    assert find_live._acquire([partial], "bottle", None) == []
    assert find_live._acquire([partial], "bottle", partial) == [partial]
    assert find_live._acquire([partial], "water bottle", None) == [partial]


def test_missing_or_unreadable_specialist_keeps_open_detector(monkeypatch, tmp_path):
    path = tmp_path / "yolo26m.pt"
    assert find_live._common_detector(path) is None
    corrupt = tmp_path / "invalid.pt"
    corrupt.touch()

    def fail(weights):
        raise RuntimeError("incompatible")

    monkeypatch.setattr(find_live, "CommonDetector", fail)
    assert find_live._common_detector(corrupt) is None


@pytest.mark.parametrize("source", ["dino", "vlm"])
def test_recovery_cannot_reintroduce_clipped_bottle(monkeypatch, source):
    partial = Box(0.37, 0, 0.59, 0.77, 0.93)
    spoken = []

    class Frames:
        closed = False
        n = 0

        async def take(self, timeout):
            self.n += 1
            self.closed = self.n > 8
            self.taken_at = find_live.time.monotonic()
            return b"frame"

    async def supply(*args, **kwargs):
        return [partial] if source == "dino" else partial

    async def say(ws, lines):
        spoken.extend(lines)

    async def run():
        guide = find_live.Guidance()
        session = SimpleNamespace(closed=asyncio.Event())
        rescue = SimpleNamespace(track=object(), task=None, update=supply, hint=None, hint_at=0.0)
        await find_live._follow(None, Frames(), session, "bottle", guide,
                                rescue if source == "dino" else None,
                                rescue if source == "vlm" else None)
        assert guide.box is None
        assert not guide.reported_object

    monkeypatch.setattr(find_live, "_has_detector", lambda: True)
    monkeypatch.setattr(find_live, "detect", lambda *args: [partial])
    monkeypatch.setattr(find_live.ocr_live, "speak_ws", say)
    asyncio.run(run())
    assert all(line.startswith("Chưa thấy") for line in spoken)


def test_small_region_maps_to_original_view_and_rejects_other_items(monkeypatch):
    frame = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    original = Box(0, 0.47, 0.05, 0.53)
    answers = iter([Box(0, 0.38, 0.2, 0.62), Box(0.65, 0.1, 0.8, 0.3), None])

    async def locate(jpeg, command):
        assert command == "Tìm điện thoại đen"
        return find_vlm.Location(next(answers))

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        for expected in (original, None, None):
            result = await find_vlm_recovery._verify_detail(frame, "Tìm điện thoại đen", original)
            if expected is None:
                assert result is None
            else:
                assert result.box.iou(expected) > 0.999

    asyncio.run(check())
    assert find_vlm_recovery._detail(b"", original) is None


def test_unchanged_empty_gemma_view_waits_but_new_view_triggers_immediately(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", True)
    monkeypatch.setattr(config, "FIND_VLM_INFLIGHT", 1)
    monkeypatch.setattr(config, "FIND_VLM_STAGGER_S", 0.0)
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 0.0)
    monkeypatch.setattr(find_vlm_recovery, "_sharpness", lambda frame: 1)
    calls = []

    async def locate(frame, command, *, with_where=False):
        calls.append(frame)
        return find_vlm.Location()

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        recovery = find_vlm_recovery.Recovery("Tìm bút", 0, False)
        for i, frame in [(0, b"a"), (0.1, b"a"), (0.4, b"a"), (0.7, b"b"), (0.8, b"b"), (2.5, b"b")]:
            await recovery.update(frame, i)
            if recovery.probes:
                await recovery.probes[0].task
        assert calls == [b"a", b"b", b"b"]
        await recovery.reset()
        assert not recovery.empty_frame

    asyncio.run(check())


def test_preload_specialist_and_find_speech(monkeypatch):
    from pipeline import phrases, tts

    monkeypatch.setenv("FIND_LIVE", "1")
    monkeypatch.setenv("ONNX_DEVICE", "cuda")
    monkeypatch.setattr(find_live, "_has_detector", lambda: True)
    warmed = []
    detector = SimpleNamespace(detect=lambda jpg, target: warmed.append((jpg[:2], target)))
    monkeypatch.setattr(find_live, "_common_detector", lambda p: detector)
    find_live.warm_common_detector()
    monkeypatch.setenv("FIND_LIVE_COCO", "0")
    find_live.warm_common_detector()
    assert warmed == [(b"\xff\xd8", "chair")]
    assert tts.phrase_key(find_live._LINES["left"]) in phrases.collect()


def test_detail_tracks_camera_but_needs_an_independent_detection(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", True)
    monkeypatch.setattr(config, "FIND_VLM_INFLIGHT", 1)
    monkeypatch.setattr(config, "FIND_VLM_STAGGER_S", 0.0)
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 0.0)
    monkeypatch.setattr(find_vlm_recovery, "_sharpness", lambda frame: 1)
    original = Box(0.3, 0.4, 0.35, 0.47)
    moved = Box(0.55, 0.4, 0.6, 0.47)
    track = SimpleNamespace(update=lambda frame: moved if frame == b"new" else None)
    monkeypatch.setattr(find_vlm_recovery, "_seed", lambda *args: (track, original))
    checks = []

    async def locate(frame, command, *, with_where=False):
        return find_vlm.Location(original)

    async def reject(frame, command, candidate):
        checks.append((frame, candidate))
        return None

    monkeypatch.setattr(find_vlm, "locate", locate)
    monkeypatch.setattr(find_vlm_recovery, "_verify_detail", reject)

    async def check():
        r = find_vlm_recovery.Recovery("Tìm cốc", 0, False)
        for now, frame in [(0, b"old"), (0.5, b"new")]:
            assert await r.update(frame, now) is None
            await r.probes[0].task
            assert await r.update(frame, now + 0.3) is None
            assert r.track is None
        assert checks == [(b"new", moved)]
        assert r.hint is None
        await r.reset()
        assert r.detail is None

    asyncio.run(check())


def test_first_stale_detection_leaves_time_for_local_confirmation(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", True)
    monkeypatch.setattr(config, "FIND_VLM_INFLIGHT", 1)
    monkeypatch.setattr(config, "FIND_VLM_STAGGER_S", 0.0)
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 0.0)
    monkeypatch.setattr(find_vlm_recovery, "_sharpness", lambda frame: 1)
    monkeypatch.setattr(find_vlm_recovery, "_seed", lambda *args: (None, None))

    async def locate(frame, command, *, with_where=False):
        return find_vlm.Location(Box(0.2, 0.15, 0.37, 0.32))

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        r = find_vlm_recovery.Recovery("Tìm bút", 0, False)
        for now, hint in [(0, None), (0.8, find_vlm_recovery.HOLD_STILL)]:
            await r.update(b"start", now)
            await r.probes[0].task
            assert await r.update(b"end", now + 0.4) is None
            assert r.hint == hint
        await r.reset()

    asyncio.run(check())


def test_reflection_does_not_replace_confirmed_cup_and_name_only_spoken_once(monkeypatch):
    physical = Box(0.80, 0.62, 0.89, 0.80, 0.80)
    reflection = Box(0.76, 0.52, 0.86, 0.625)
    spoken, resets = [], []

    class Frames:
        closed = False
        n = 0

        async def take(self, timeout):
            self.n += 1
            self.closed = self.n > 5
            self.taken_at = find_live.time.monotonic()
            return b"valid"

    frames = Frames()

    async def update(*args, **kwargs):
        return reflection if frames.n == 3 else None

    async def reset():
        resets.append(frames.n)

    async def speak(ws, lines):
        spoken.extend(lines)

    monkeypatch.setattr(find_live, "_has_detector", lambda: True)
    monkeypatch.setattr(find_live, "detect", lambda *args: [physical])
    monkeypatch.setattr(find_live.ocr_live, "speak_ws", speak)

    async def run():
        guidance = find_live.Guidance()
        fallback = SimpleNamespace(update=update, reset=reset, hint_at=0.0, hint=None)
        await find_live._follow(None, frames, SimpleNamespace(closed=asyncio.Event()),
                                "cup, drinking glass", guidance, None, fallback)
        assert guidance.box == physical
        assert resets == [3]
        assert spoken == ["Thấy cốc ở bên phải.", find_live._RIGHT]

    asyncio.run(run())


def test_first_direction_names_only_known_classes_and_is_cached():
    from pipeline import phrases, tts

    assert set(find_live._OBJECTS) == set(find_live.COMMON_TARGETS)
    assert set(find_live._POSITIONS) == set(find_vlm.DIRECTIONS) | {"near"}
    lines = phrases.collect()
    for phrase in find_live._NAMED_LINES.values():
        assert all(tts.phrase_key(s) in lines for s in tts._sentences([phrase]))


def test_unconfirmed_frames_get_one_early_scan_prompt_then_wait(monkeypatch):
    spoken = []
    now = 10.0

    class Frames:
        closed = False
        i = 0

        async def take(self, timeout):
            nonlocal now
            self.i += 1
            self.closed = self.i > 110
            now = self.taken_at = 10 + self.i / 12
            return b"valid"

    async def update(*args, **kwargs):
        return None

    async def speak(ws, lines):
        spoken.append((now, lines))

    async def check():
        fallback = SimpleNamespace(update=update, hint_at=float("-inf"), hint=None)
        await find_live._follow(None, Frames(), SimpleNamespace(closed=asyncio.Event()),
                                None, find_live.Guidance(), None, fallback)
        assert spoken == [(12.0, [find_live._LINES["scan_left"]]), (19.0, [find_live._SEARCHING])]

    monkeypatch.setattr(find_live, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(find_live.ocr_live, "speak_ws", speak)
    asyncio.run(check())
