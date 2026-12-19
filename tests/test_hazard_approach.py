"""Check actual spoken alert decisions across cadences, not just detector levels."""

import pytest

import config
from live import hazard
from live.hazard_area import AreaAlerts, AreaTracker


def _sequence(
    monkeypatch,
    fps,
    *,
    mode="fast",
    kind="motorbike",
    speed=4.0,
    x=0.15,
    score=0.85,
    gap=False,
    shake=False,
):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", mode)
    tracker, anti = AreaTracker(), AreaAlerts()
    group, width, height = {
        "motorbike": ("vehicle", 0.8, 1.1),
        "person": ("person", 0.5, 1.7),
        "pole": ("static", 0.15, 3.0),
    }[kind]
    alerts = []
    for frame in range(fps * 12):
        t = frame / fps
        z = 13.0 - t * speed
        if z < 2:
            break
        center = 0.5 + x * 0.77 / z
        half = width * 0.77 / z / 2
        bob = 0.045 * (-1 if frame % 2 else 1) if shake else 0
        box = (
            center - half,
            max(0, 0.5 + (1.6 - height) * 1.027 / z + bob),
            center + half,
            min(1.0, 0.5 + 1.6 * 1.027 / z + bob),
        )
        dets = (
            [] if gap and frame % fps else [hazard.Detection(kind, group, score, box)]
        )
        if sent := anti.decide(tracker.assess(dets, t)):
            alerts.append((t, sent.level, sent.dir))
    return alerts


@pytest.mark.parametrize("fps", [8, 12, 15])
def test_earlier_motion_alert_keeps_urgent_level(monkeypatch, fps):
    old = _sequence(monkeypatch, fps, mode="off")
    new = _sequence(monkeypatch, fps)
    assert new[0][0] < old[0][0]
    assert new[0][1:] == (2, "center")
    assert any(level == 3 for _, level, _ in new)


def test_pole_near_center_does_not_have_to_cover_ten_percent(monkeypatch):
    assert not _sequence(monkeypatch, 15, kind="pole", speed=1.2, mode="off")
    assert _sequence(monkeypatch, 15, kind="pole", speed=1.2)[0][1:] == (2, "center")
    assert not _sequence(monkeypatch, 15, kind="pole", speed=1.2, x=1.4)


def test_no_early_alert_for_jitter_gaps_low_confidence_or_stationary_boxes(monkeypatch):
    for kwargs in (dict(gap=True), dict(shake=True), dict(score=0.39), dict(speed=0)):
        assert _sequence(monkeypatch, 15, **kwargs) == _sequence(
            monkeypatch, 15, mode="off", **kwargs
        )


def test_low_bench_approaching_leaves_frame_before_walker_reaches_it(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", "fast")
    for stop_at, should_warn in ((3.0, False), (2.0, True)):
        tracker, anti = AreaTracker(), AreaAlerts()
        alerts = []
        for i in range(90):
            now = i / 15
            z = max(stop_at, 7.0 - 1.2 * now)
            top = 0.5 + 1.027 * (1.6 - 0.45) / z
            half = 0.77 * 0.75 / z
            box = (0.5 - half, top, 0.5 + half, min(1, 0.5 + 1.027 * 1.6 / z))
            dets = (
                [hazard.Detection("bench", "static", 0.85, box)]
                if top <= 1 - 4 / 240
                else []
            )
            if emitted := anti.decide(tracker.assess(dets, now)):
                assert emitted.level == 2 and emitted.dir == "center" and z > 2
                alerts.append(z)
        assert bool(alerts) == should_warn
