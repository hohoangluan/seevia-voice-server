"""Cảnh báo dựa trên giao nhau theo không gian và thời gian. Không dùng nhãn khi chạy."""

import math

import pytest

import config
from live.ego_motion import Ego
from live.hazard import Detection
from live.hazard_area import AreaAlerts, AreaFrame, AreaTracker, _Candidate, _Track
from live.hazard_geom import Camera, CLASS_HEIGHT_M, CLASS_WIDTH_M
from live.hazard_path import CameraTurn, intersection, project


@pytest.fixture(autouse=True)
def adaptive(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", "adaptive")
    monkeypatch.setattr(config, "HAZARD_MIN_LEVEL", 2)


def box(kind, x, z, shift=0.0, score=0.89):
    cam = Camera.default()
    width = CLASS_WIDTH_M[kind]
    height = 3.0 if kind == "pole" else CLASS_HEIGHT_M[kind]
    u = cam.f_px / (cam.w * z)
    v = cam.f_px / (cam.h * z)
    left, right = 0.5 + (x - width / 2) * u + shift, 0.5 + (x + width / 2) * u + shift
    top, bottom = 0.5 + (cam.height_m - height) * v, 0.5 + cam.height_m * v
    if left > 0.99 or right < 0.01 or top > 0.985:
        return []
    group = {"person": "person", "dog": "person", "motorbike": "vehicle", "car": "vehicle"}.get(kind, "static")
    return [Detection(kind, group, score, (max(0, left), max(0, top), min(1, right), min(1, bottom)))]


def play(kind, path, frames=74):
    tracker, alerts = AreaTracker(), AreaAlerts()
    previous = 0
    result = []
    for k in range(frames):
        now = k / 15
        x, z, shift = path(now)
        frame = tracker.assess(box(kind, x, z, shift), now, Ego(shift - previous, 110))
        previous = shift
        if cue := alerts.decide(frame):
            result.append((now, cue.level, cue.dir))
    return result


@pytest.mark.parametrize(
    "kind",
    [
        "pole",
        "bench",
        "chair",
        "reflective_cone",
        "warning_column",
        "fire_hydrant",
        "ashcan",
        "spherical_roadblock",
        "plant",
        "dog",
        "person",
        "car",
        "motorbike",
    ],
)
def test_walking_into_stationary_obstacle_and_walking_past_it(kind):
    def walk(x):
        return play(kind, lambda t: (x, 8 - 1.2 * t, 0))

    hits = walk(0.0)
    assert hits and hits[0][0] < 5.0 and hits[0][2] == "center"
    assert not walk(1.35)


@pytest.mark.parametrize("side,direction", [(-1, "left"), (1, "right")])
def test_crossing_enters_only_when_depth_and_lateral_overlap(side, direction):
    incoming = play("person", lambda t: (side * (2.4 - 1.1 * t), 6 - 1.6 * t, 0), frames=41)
    assert incoming and incoming[0][0] < (2.4 - 0.6) / 1.1 and incoming[0][2] == direction
    assert not play("person", lambda t: (side * (3 - 1.5 * t), 9 - t, 0), frames=58)
    # Vật di chuyển ngang trước mặt, bề rộng hộp gần như không đổi.
    lateral = play("person", lambda t: (side * (1.1 - 0.85 * t), 1.95, 0), frames=32)
    assert lateral and lateral[0][2] == direction
    assert not play("person", lambda t: (side * (0.95 + 0.85 * t), 1.95, 0), frames=32)


def test_time_windows_and_direction_of_motion():
    assert intersection(0.2, 6, 0, 2, 0.6) == pytest.approx(2)
    assert intersection(-1.5, 1.8, 1, 0, 0.6) == pytest.approx(0.9)
    assert intersection(1.5, 4, -0.5, 1, 0.6) == pytest.approx(2)
    assert math.isinf(intersection(1, 7, -1, 2, 0.6))  # Đã đi qua trước khi tới gần.
    assert math.isinf(intersection(1, 1.5, -0.8, 5, 0.6))  # Đã qua người đeo trước khi vào lối.
    assert math.isinf(intersection(0.1, 4, 0, -1, 0.6))
    assert math.isinf(intersection(0.1, 12, 0, 1, 0.6))


@pytest.mark.parametrize("sign", [-1, 1])
def test_yaw_does_not_make_passing_person_enter_path(sign):
    def facing(x):
        return play("person", lambda t: (x, 10 - t * 2.4, sign * 0.12 * math.sin(1.8 * t)), frames=52)

    assert not facing(sign)
    assert not facing(-sign)
    forward = facing(0)
    assert forward and forward[0][0] < (10 - 2) / 2.4 - 1.5


def test_turn_rejects_single_jitter_and_resets_after_outage():
    turn = CameraTurn()
    turn.update(0, None)
    assert not turn.update(0.07, Ego(0.06, 120))
    assert not turn.update(0.14, Ego(0.08, 120, False))
    assert not turn.update(0.21, Ego(math.nan, 120))
    assert turn.update(0.28, Ego(0.04, 120)) > 0 and turn.offset > 0
    assert not turn.update(1.0, Ego(0.1, 120))
    assert turn.offset == 0


def test_tracker_compensates_for_blank_frame_in_a_pan():
    tracker = AreaTracker()
    for i, shift in enumerate((0, 0.03, 0.06)):
        frame = tracker.assess(box("person", 0, 5, shift), i / 15, Ego(0.03 if i else 0, 100))
    track = frame.candidates[0].track
    tracker.assess([], 3 / 15, Ego(0.04, 100))
    resumed = tracker.assess(box("person", 0, 5, 0.14), 4 / 15, Ego(0.04, 100))
    assert resumed.candidates[0].track is track


def test_repeating_frame_and_stale_history_do_not_confirm_projection():
    tracker = AreaTracker()
    for i in range(80):
        now = i / 15
        dets = box("chair", 0, 8 - 1.2 * now)
        frame = tracker.assess(dets, now)
        candidate = frame.candidates[0]
        if candidate.track.projected_at == now:
            break
    else:
        pytest.fail("expected evidence of an approaching chair")
    assert not candidate.confirmed
    assert not tracker.assess(dets, now).candidates[0].confirmed
    assert not tracker.assess(dets, now + 0.45).candidates[0].confirmed
    follow = tracker.assess(dets, now + 0.52).candidates[0]
    assert math.isinf(project(follow.track.motion, Camera.default(), True).seconds)


def test_priority_uses_first_entry_before_confidence_with_urgent_override():
    def candidate(kind, level, seconds, score):
        det = box(kind, 0, 3, score=score)[0]
        track = _Track(det.group, det.box, 0, "center", level=level)
        return _Candidate(track, det, True, True, True, seconds)

    for urgent in (False, True):
        first = candidate("person", 2, 0.4, 0.6)
        later = candidate("chair", 2, 1.4, 0.97)
        choices = [later, first]
        if urgent:
            choices.append(candidate("motorbike", 3, math.inf, 0.75))
        cue = AreaAlerts().decide(AreaFrame(3 if urgent else 2, t=1, candidates=choices))
        assert cue.kind == ("motorbike" if urgent else "person")


@pytest.mark.parametrize("kind", ["chair", "reflective_cone", "warning_column", "dog", "person", "bench", "pole"])
def test_do_not_extrapolate_after_walker_stops_at_three_metres(kind):
    assert not play(kind, lambda t: (0, max(7 - 1.2 * t, 3), 0), frames=90)
