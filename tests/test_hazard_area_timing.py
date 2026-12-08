"""Thời gian của luật diện tích khi làn C nhận khung nhanh hơn 8 fps."""

import pytest

import config
from live import hazard


def _bike(area: float) -> hazard.Detection:
    return hazard.Detection("motorbike", "vehicle", 0.9, (0.375, 0.0, 0.625, area * 4))


def test_approach_uses_nearest_sample_at_least_100_ms_old():
    """Nhìn lại 125 ms với dung sai 20% (100 ms), cùng dung sai với make_anti."""
    tracker = hazard.HazardTracker()
    for ms, area in [(0, 0.06), (30, 0.075), (60, 0.08), (90, 0.085)]:
        assert tracker.assess([_bike(area)], 11 + ms / 1000).level == 2
    assert tracker.assess([_bike(0.09)], 11.100).level == 3  # so mốc 0 ms, diện tích 0,06
    assert tracker.assess([_bike(0.09)], 11.185).level == 2  # dùng mốc 60 ms, diện tích 0,08


def test_jittered_8fps_frame_still_compares_previous_frame():
    """Khung 8 fps đến sớm 15 ms vì lệch nhịp vẫn so với khung ngay trước, không nhảy về 2 khung."""
    tracker = hazard.HazardTracker()
    assert tracker.assess([_bike(0.07)], 20.0).level == 2
    assert tracker.assess([_bike(0.085)], 20.125).level == 3   # 0,085 > 0,07 × 1,15
    assert tracker.assess([_bike(0.09)], 20.235).level == 2    # so 0,085 (110 ms trước), không phải 0,07


def test_area_legacy_compares_previous_frame_and_resets_on_absence():
    tracker = hazard.HazardTracker()
    assert tracker.assess([_bike(0.07)]).level == 2
    assert tracker.assess([_bike(0.09)]).level == 3
    assert tracker.assess([]).level == 0
    assert tracker.assess([_bike(0.09)]).level == 2
    assert tracker.assess([_bike(0.07)], 10.0).level == 2
    assert tracker.assess([], 10.125).level == 0
    assert tracker.assess([_bike(0.09)], 10.25).level == 2


@pytest.mark.parametrize("fps,confirm_frame", [(8, 1), (15, 2), (20, 3), (30, 4)])
def test_area_confirms_after_time(monkeypatch, fps, confirm_frame):
    monkeypatch.setattr(config, "HAZARD_LOGIC", "area")
    now = 0.0
    anti = hazard.make_anti(lambda: now)
    for k in range(confirm_frame + 1):
        now = 100 + k / fps
        assert anti.step(2) == (k == confirm_frame)
    assert anti.step(3)  # mức 3 vẫn phát ngay


def test_area_confirmation_restarts_when_level_changes(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_LOGIC", "area")
    now = 0.0
    anti = hazard.make_anti(lambda: now)
    for now, level in [(0.00, 2), (0.07, 2), (0.08, 0), (0.15, 2), (0.22, 2)]:
        assert not anti.step(level)
    now = 0.255
    assert anti.step(2)


def test_legacy_anti_still_confirms_in_two_frames():
    anti = hazard.AntiAnnoy(clock=lambda: 10.0)
    assert not anti.step(2)
    assert anti.step(2)
