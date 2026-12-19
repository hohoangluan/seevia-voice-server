"""Check emitted side-entry alerts on real area tracks at 15 frames per second."""

import pytest

import config
from live.hazard import Detection
from live.hazard_area import AreaAlerts, AreaTracker


def _entry(monkeypatch, *, side=1, bike=False, turning=False, gap=False, urgent=False, mode="adaptive",
           times=None, hidden=()):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", mode)
    monkeypatch.setattr(config, "HAZARD_MIN_LEVEL", 2)
    tracker, alerts = AreaTracker(), AreaAlerts()
    # Distances and dimensions in metres, projected with the nominal 66° camera.
    if bike:
        kind, group, width, height = "motorbike", "vehicle", 0.8, 1.1
        lateral, depth, vx, vz = 2.0, 5.5, 1.7, 3.2
    else:
        kind, group, width, height = "person", "person", 0.5, 1.65
        lateral, depth, vx, vz = 1.2, 4.0, 0.9, 1.2
    sent = []
    if times is None:
        times = [i / 15 for i in range(6)]
    warmup = [i / 15 for i in range(-10, 0)]
    for i, t in enumerate(warmup + times, start=-len(warmup)):
        # A stationary reference, or an isolated roadside object during a head turn.
        dets = [] if turning else [Detection("pole", "static", 0.9, (0.49, 0.3, 0.51, 0.65))]
        if i >= 0 and i not in hidden:
            z = depth - vz * t
            shift = 0.77 * lateral / z - 0.18 * t if turning else 0.77 * (lateral - vx * t) / z
            cx = 0.5 + side * shift
            half = width * 0.77 / z / 2
            box = (cx - half, 0.5 + (1.6 - height) * 1.027 / z, cx + half, 0.5 + 1.6 * 1.027 / z)
            dets.append(Detection(kind, group, 0.85, box))
        if urgent and i == 2:
            dets.append(Detection("car", "vehicle", 0.95, (0.1, 0.1, 0.9, 0.99)))
        now = 1 + t + (0.5 if gap and i >= 1 else 0)
        if hit := alerts.decide(tracker.assess(dets, now)):
            sent.append((i, hit.kind, hit.level, hit.dir))
    return sent


@pytest.mark.parametrize("side,direction", [(-1, "left"), (1, "right")])
def test_side_entry_warns_once_in_the_correct_direction(monkeypatch, side, direction):
    assert _entry(monkeypatch, side=side) == [(2, "person", 2, direction)]
    assert _entry(monkeypatch, side=side, bike=True) == [(2, "motorbike", 2, direction)]


def test_walking_while_turning_toward_a_stationary_pedestrian(monkeypatch):
    assert not _entry(monkeypatch, turning=True)


def test_entry_does_not_bridge_camera_outage_or_change_fast_mode(monkeypatch):
    assert not _entry(monkeypatch, bike=True, gap=True)
    assert not _entry(monkeypatch, bike=True, mode="fast")


def test_immediate_danger_takes_priority_over_side_entry(monkeypatch):
    assert _entry(monkeypatch, urgent=True) == [(2, "car", 3, "center")]


@pytest.mark.parametrize("times", [[0.0, 0.2, 0.4], [0.0, 0.16, 0.48], [0.0, 0.32, 0.48]])
def test_side_entry_with_longer_and_uneven_intervals(monkeypatch, times):
    assert _entry(monkeypatch, bike=True, times=times) == [(2, "motorbike", 2, "right")]


def test_entry_does_not_use_a_nonconsecutive_long_window(monkeypatch):
    assert not _entry(monkeypatch, bike=True, times=[0.0, 0.08, 0.16, 0.32], hidden=(1,))
