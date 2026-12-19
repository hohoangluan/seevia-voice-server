"""Đo độ dịch của cảnh trên JPEG, không cần YOLO hoặc camera thật."""

import cv2
import numpy as np
import pytest

import config
from lanes import nav_live
from live import ego_motion, hazard
from live.hazard_path import CameraTurn


def _scene(seed=3):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (240, 320), np.uint8)
    return cv2.GaussianBlur(image, (5, 5), 0)


def _jpeg(image):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 15])
    assert ok
    return buf.tobytes()


def _frame(gray):
    return cv2.imdecode(np.frombuffer(_jpeg(gray), np.uint8), cv2.IMREAD_GRAYSCALE)


@pytest.mark.parametrize("px", [-16, -5, 0, 3, 12])
def test_qvga_jpeg_sign_and_fraction(px):
    original = _scene()
    meter = ego_motion.AreaEgoMeter()
    first = meter.measure(_frame(original), 0.0)
    assert not first.reliable and first.shift_x == 0
    result = meter.measure(_frame(np.roll(original, px, axis=1)), 1 / 15)
    assert result.reliable and abs(result.shift_x * 320 - px) < 0.5
    assert np.isfinite(result.blur) and result.blur > 0


def test_central_moving_object_is_not_a_camera_turn():
    original = _scene()
    moving = original.copy()
    moving[:, 88:232] = np.roll(moving[:, 88:232], 15, axis=1)
    meter = ego_motion.AreaEgoMeter()
    meter.measure(_frame(original), 0.0)
    result = meter.measure(_frame(moving), 0.1)
    assert result.reliable and abs(result.shift_x) < 0.5 / 320


@pytest.mark.parametrize("case", ["plain", "repeat", "cut", "disagree", "one_side", "large", "new_size"])
def test_uncertain_or_out_of_range_shift_is_not_used(case):
    before = _scene()
    if case == "plain":
        before.fill(64)
    if case == "repeat":
        before = np.tile(before[:8, :8], (30, 40))
    if case == "one_side":
        before[:, 160:] = 0
    after = np.roll(before, 12 if case != "large" else 40, axis=1)
    if case == "cut":
        after = _scene(seed=4)
    elif case == "disagree":
        after[:, 160:] = np.roll(before[:, 160:], -12, axis=1)
    elif case == "new_size":
        after = cv2.resize(after, (640, 480))
    meter = ego_motion.AreaEgoMeter()
    meter.measure(before, 0.0)
    result = meter.measure(after, 0.1)
    assert not result.reliable and result.shift_x == 0


@pytest.mark.parametrize("t", [0.9, 1.0, 1.46])
def test_dropped_or_reordered_frames_do_not_accumulate_old_offsets(t):
    meter = ego_motion.AreaEgoMeter()
    a = _scene()
    meter.measure(a, 1.0)
    b = np.roll(a, 8, axis=1)
    assert not meter.measure(b, t).reliable
    result = meter.measure(np.roll(b, -4, axis=1), t + 0.1)
    assert result.reliable and abs(result.shift_x * 320 + 4) < 0.5


@pytest.mark.parametrize("dt,px", [(0.16, -40), (0.2, 52), (0.26, -60), (0.32, 60), (0.45, 56)])
def test_qvga_wide_search_uses_receive_interval(dt, px):
    original = _scene()
    meter = ego_motion.AreaEgoMeter()
    meter.measure(_frame(original), 0.0)
    result = meter.measure(_frame(np.roll(original, px, axis=1)), dt)
    assert result.reliable and abs(result.shift_x * 320 - px) < 0.5


def test_slow_jitter_allows_a_wide_shift_on_xiao():
    image = cv2.resize(_scene(), (400, 300))
    meter = ego_motion.AreaEgoMeter()
    meter.measure(_frame(image), 0.0)
    meter.measure(_frame(image), 0.16)
    result = meter.measure(_frame(np.roll(image, 65, axis=1)), 0.48)
    assert result.reliable and abs(result.shift_x * 400 - 65) < 1


def test_isolated_gap_after_dense_frames_still_resets_the_meter():
    image = _scene()
    meter = ego_motion.AreaEgoMeter()
    meter.measure(image, 0.0)
    assert meter.measure(image, 1 / 15).reliable
    assert not meter.measure(image, 1 / 15 + 0.26).reliable


@pytest.mark.parametrize("repeating", [False, True])
def test_wide_search_rejects_a_cut_or_repetitive_pattern(repeating):
    before = _scene()
    if repeating:
        before = np.tile(before[:8, :8], (30, 40))
    after = np.roll(before, 48, axis=1) if repeating else _scene(seed=4)
    meter = ego_motion.AreaEgoMeter()
    meter.measure(_frame(before), 0.0)
    assert not meter.measure(_frame(after), 0.26).reliable


@pytest.mark.parametrize("times", [[0.0, 1 / 15, 2 / 15, 3 / 15], [0.0, 0.16, 0.36, 0.68]])
def test_three_trusted_pairs_support_turn_compensation(times):
    turn = CameraTurn()
    ego = ego_motion.Ego(0.03, 10.0)
    assert turn.update(times[0], None) == 0.0
    assert turn.update(times[1], ego) == 0.0
    assert turn.update(times[2], ego) == ego.shift_x
    assert not turn.supported
    assert turn.update(times[3], ego) == ego.shift_x
    assert turn.supported
    assert turn.update(times[3] + 0.36, ego) == 0.0
    assert not turn.supported


@pytest.mark.parametrize("logic,v2,early,expected", [
    ("predict", True, "adaptive", ego_motion.EgoMeter),
    ("area", True, "adaptive", ego_motion.AreaEgoMeter),
    ("area", False, "adaptive", None),
    ("area", True, "off", None),
    ("area", True, "fast", None),
])
def test_meter_only_during_requested_modes(monkeypatch, logic, v2, early, expected):
    monkeypatch.setattr(config, "HAZARD_LOGIC", logic)
    monkeypatch.setattr(config, "HAZARD_AREA_V2", v2)
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", early)
    meter = nav_live._ego_meter()
    if expected is None:
        assert meter is None
    else:
        assert type(meter) is expected
        assert meter is not nav_live._ego_meter()


@pytest.mark.parametrize("broken", [b"bad frame", _jpeg(np.zeros((240, 320), dtype=np.uint8))])
def test_live_session_passes_optional_ego_and_rearms_after_invalid_jpeg(broken):
    seen = []

    class Detector:
        def detect(self, bgr):
            return []

    class Tracker:
        def assess(self, dets, t, ego):
            seen.append((t, ego))
            return hazard.Hazard(0)

    meter = ego_motion.AreaEgoMeter()
    image = _scene()
    frames = [_jpeg(image), _jpeg(np.roll(image, 6, axis=1)), broken, _jpeg(image)]
    for i, frame in enumerate(frames):
        nav_live.process_frame(Detector(), Tracker(), frame, i / 15, meter)
    assert not seen[0][1].reliable
    assert seen[1][1].reliable and abs(seen[1][1].shift_x * 320 - 6) < 0.5
    assert not seen[-1][1].reliable and seen[-1][0] == 3 / 15
    assert all(not ego.reliable for _, ego in seen[2:])


def test_optional_motion_failure_never_stops_detector_or_alert(monkeypatch):
    from unittest.mock import Mock

    def fail(gray, t):
        raise cv2.error("bad frame")

    meter = ego_motion.AreaEgoMeter()
    meter.measure(_scene(), 0.0)
    detector, tracker = Mock(), Mock()
    tracker.assess.return_value = hazard.Hazard(3, "center", "person")
    with monkeypatch.context() as patch:
        patch.setattr(meter, "measure", fail)
        result, _, _ = nav_live.process_frame(detector, tracker, _jpeg(_scene()), 0.1, meter)
    assert result.level == 3
    detector.detect.assert_called_once()
    assert not tracker.assess.call_args.args[2].reliable
    assert not meter.measure(_scene(), 0.2).reliable
