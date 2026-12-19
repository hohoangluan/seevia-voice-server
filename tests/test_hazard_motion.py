"""Chấm cảnh báo đã được phát, cả khi tốc độ khung thay đổi hoặc mất hình."""

import pytest

import config
from live import hazard_geom
from live.hazard import Detection
from live.hazard_area import AreaAlerts, AreaTracker
from live.hazard_motion import Motion
from live.hazard_track import match_iou


def _box(kind, depth, lateral=0, shake=0, score=0.89):
    group, width, height = {
        "motorbike": ("vehicle", 0.80, 1.20),
        "car": ("vehicle", 1.80, 1.50),
        "person": ("person", 0.50, 1.65),
        "pole": ("static", 0.15, 3.00),
        "bench": ("static", 1.50, 0.45),
    }[kind]
    x = 0.5 + 0.77 * lateral / depth
    dx = 0.77 * width / depth / 2
    top = max(0.0, 0.5 + 1.027 * (1.6 - height) / depth + shake)
    bottom = min(1.0, 0.5 + 1.027 * 1.6 / depth + shake)
    if top >= bottom - 0.015:
        return []
    return [Detection(kind, group, score, (x - dx, top, x + dx, bottom))]


def _listen(monkeypatch, frames, mode="adaptive"):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", mode)
    monkeypatch.setattr(config, "HAZARD_MIN_LEVEL", 2)
    tracker, alerts = AreaTracker(), AreaAlerts()
    heard = []
    for t, boxes in frames:
        alert = alerts.decide(tracker.assess(boxes, t))
        if alert:
            heard.append((t, alert.level, alert.dir))
    return heard


@pytest.mark.parametrize("fps", [8, 12, 15])
@pytest.mark.parametrize("kind,speed", [("motorbike", 4.0), ("person", 2.6)])
def test_growth_despite_vertical_shake(monkeypatch, fps, kind, speed):
    danger = (14.0 - 2.0) / speed
    frames = [
        (i / fps, _box(kind, 14.0 - speed * i / fps, shake=(-1) ** i * 0.028)) for i in range(int(fps * danger))
    ]
    current = _listen(monkeypatch, frames)
    baseline = _listen(monkeypatch, frames, mode="fast")
    assert current[0][1:] == (2, "center")
    assert current[0][0] <= danger - 1.5
    assert not baseline or current[0][0] < baseline[0][0]
    if kind == "motorbike":
        assert any(level == 3 for _, level, _ in current)


@pytest.mark.parametrize("kind", ["bench", "pole"])
def test_clipped_obstacle_and_stop(monkeypatch, kind):
    def path(stop):
        return [(i / 15, _box(kind, max(stop, 7.0 - 1.2 * i / 15))) for i in range(90)]

    assert not _listen(monkeypatch, path(3.0))
    hits = _listen(monkeypatch, path(2.0))
    assert hits and hits[0][0] < 5.0 / 1.2 and hits[0][1:] == (2, "center")


def test_no_vote_from_stale_frames_low_scores_or_receding(monkeypatch):
    for frames in (
        [(i / 15, _box("person", 4.5 + i / 15)) for i in range(90)],
        [(i / 15, _box("motorbike", 14 - 4 * i / 15, score=0.40)) for i in range(45)],
        [(i / 15, _box("motorbike", 8, lateral=1.5)) for i in range(90)],
        [(i, _box("motorbike", 12 - i)) for i in range(6)],
    ):
        assert not _listen(monkeypatch, frames)


def test_history_expires_and_does_not_bridge_classes_or_duplicate_time():
    motion, cam = Motion(), hazard_geom.Camera.default()
    for i in range(100):
        motion.update(_box("motorbike", 8)[0], i / 30, cam)
    assert len(motion.samples) <= 48
    motion.update(_box("car", 8)[0], 3.4, cam)
    motion.update(_box("car", 6)[0], 3.4, cam)
    assert len(motion.samples) == 1
    motion.update(_box("car", 5)[0], 4.1, cam)
    assert len(motion.samples) == 1


@pytest.mark.parametrize("shift", [-0.21, 0.0, 0.13, 1.0])
def test_small_matching_same_as_vector_path_including_ties_and_edges(shift):
    tracks = [_box("person", 3, x)[0] for x in (0.1, 0.1, -0.5)]
    dets = [*tracks, _box("motorbike", 4)[0], Detection("person", "person", 1, (0.5, 0.5, 0.5, 0.5))]
    ignored = Detection("other", "unused", 1, (0, 0, 1, 1))
    for size in (1, 3):
        few = tracks[:size]
        assert match_iou(few, dets, shift) == match_iou(few + [ignored] * 5, dets, shift)


def test_rider_and_bike_one_warning_but_rising_danger_still_cuts_in(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", "adaptive")
    tracker, anti = AreaTracker(), AreaAlerts()
    rider = Detection("person", "person", 0.96, (0.39, 0.26, 0.61, 0.86))
    bike = Detection("motorbike", "vehicle", 0.9, (0.38, 0.60, 0.62, 0.95))
    results = [anti.decide(tracker.assess([rider, bike], k / 15)) for k in range(10)]
    assert [(r.kind, r.level) for r in results if r] == [("person", 2)]
    larger = Detection("motorbike", "vehicle", 0.9, (0.34, 0.55, 0.66, 0.99))
    assert anti.decide(tracker.assess([rider, larger], 10 / 15)).level == 3


def test_truck_does_not_switch_to_bus_on_a_single_frame(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", "adaptive")
    tracker, alerts = AreaTracker(), AreaAlerts()
    for i in range(4):
        truck = Detection("truck", "vehicle", 0.86, (0.21, 0.46, 0.43, 0.75))
        assert alerts.decide(tracker.assess([truck], i / 15)) is None
    mislabel = Detection("bus", "vehicle", 0.61, (0.19, 0.44, 0.47, 0.78))
    emitted = alerts.decide(tracker.assess([mislabel], 4 / 15))
    assert (emitted.kind, emitted.dir, emitted.level) == ("truck", "left", 3)
    assert mislabel.kind == "bus"
    assert tracker.assess([mislabel], 1.1).candidates[0].det.kind == "bus"


def test_low_score_band_needs_a_better_overlapping_box_to_be_discarded(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", "adaptive")
    band = Detection("person", "person", 0.41, (0.01, 0.55, 0.88, 0.74))
    person = Detection("person", "person", 0.91, (0.38, 0.50, 0.59, 0.99))
    assert AreaTracker().assess([band], 0).levels == [2]
    assert AreaTracker().assess([band, person], 0).levels == [0, 2]


def test_side_filter_never_delays_a_new_fast_approach(monkeypatch):
    frames = []
    for i, width in enumerate((0.14, 0.15, 0.18, 0.21, 0.25)):
        center = 0.18
        box = (center - width / 2, 0.45, center + width / 2, 0.45 + 1.8 * width)
        frames.append((i / 10, [Detection("motorbike", "vehicle", 0.9, box)]))
    baseline = _listen(monkeypatch, frames, "fast")
    assert baseline and baseline[0][1:] == (2, "left")
    assert _listen(monkeypatch, frames)[0] == baseline[0]
