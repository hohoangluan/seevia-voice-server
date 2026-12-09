"""Thời gian của luật diện tích khi làn C nhận khung nhanh hơn 8 fps."""

import pytest

import config
from live import hazard


@pytest.fixture(autouse=True)
def _legacy_area_rules(monkeypatch):
    """Test của luật area cũ (nhắc lại mỗi 2 s, xe đứng yên lên mức 3). Từ 09/12 mặc định là luật v2
    (`HAZARD_AREA_V2=1`, test riêng ở test_hazard_area_timing); luật cũ vẫn là đường lùi nên giữ test."""
    import config as _config

    monkeypatch.setattr(_config, "HAZARD_AREA_V2", False)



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


def _v2(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_LOGIC", "area")
    monkeypatch.setattr(config, "HAZARD_AREA_V2", True)
    return hazard.make_tracker(), hazard.make_anti()


@pytest.mark.parametrize("kind,group", [("car", "vehicle"), ("bench", "static")])
def test_v2_stationary_object_alerts_once_and_rearms_after_absence(monkeypatch, kind, group):
    tracker, anti = _v2(monkeypatch)
    obj = hazard.Detection(kind, group, 0.9, (0.25, 0.1, 0.75, 0.85))
    results = [anti.decide(tracker.assess([obj], n / 8)) for n in range(240)]
    assert [r.level for r in results if r] == [2]
    assert anti.decide(tracker.assess([], 30)) is None
    assert anti.decide(tracker.assess([obj], 30.5)) is None
    assert anti.decide(tracker.assess([], 30.625)) is None
    assert anti.decide(tracker.assess([obj], 32.625)) is None
    assert anti.decide(tracker.assess([obj], 32.75)).level == 2


def test_v2_stationary_winner_does_not_mask_second_track(monkeypatch):
    tracker, anti = _v2(monkeypatch)
    large = hazard.Detection("car", "vehicle", 0.95, (0.12, 0.0, 0.82, 0.7))
    other = hazard.Detection("car", "vehicle", 0.9, (0.38, 0.75, 0.64, 1.0))
    assert anti.decide(tracker.assess([large], 0)).level == 3
    assert anti.decide(tracker.assess([large, other], 0.125)) is None
    alert = anti.decide(tracker.assess([other, large], 0.25))
    assert alert.level == 2


@pytest.mark.parametrize("fps", [5, 8])
@pytest.mark.parametrize("kind,group", [("motorbike", "vehicle"), ("person", "person")])
def test_v2_closing_object_immediately_escalates(monkeypatch, fps, kind, group):
    tracker, anti = _v2(monkeypatch)
    start = hazard.Detection(kind, group, 0.9, (0.39, 0.32, 0.61, 0.84))
    near = hazard.Detection(kind, group, 0.9, (0.36, 0.26, 0.64, 0.90))
    assert anti.decide(tracker.assess([start], 0)) is None
    assert anti.decide(tracker.assess([near], 1 / fps)).level == 3


def test_v2_vehicle_score_floor_and_static_level(monkeypatch):
    tracker, anti = _v2(monkeypatch)
    low = hazard.Detection("car", "vehicle", 0.54, (0.05, 0, 0.95, 1))
    bench = hazard.Detection("bench", "static", 0.99, low.box)
    assert tracker.assess([low, bench], 0).levels == [0, 2]
    assert anti.decide(tracker.assess([low, bench], 0.125)).kind == "bench"


def test_v2_slow_growth_of_parked_car_beside_path_stays_below_alert(monkeypatch):
    tracker, anti = _v2(monkeypatch)
    for n in range(8):
        width = 0.15 + n * 0.01
        car = hazard.Detection("car", "vehicle", 0.9, (0.57, 0.15, 0.57 + width, 0.75))
        assert anti.decide(tracker.assess([car], n / 8)) is None
