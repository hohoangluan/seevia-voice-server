"""Các ca đối chứng đường đi. Chấm cảnh báo gửi ra kính ở thời điểm quan sát."""

import pytest

import config
from live.hazard import Detection
from live.hazard_area import AreaAlerts, AreaTracker


def person(cx, width, height, bottom):
    return Detection(
        "person",
        "person",
        0.95,
        (cx - width / 2, bottom - height, cx + width / 2, bottom),
    )


def listen(frames):
    tracker, alerts = AreaTracker(), AreaAlerts()
    sent = []
    for i, boxes in enumerate(frames):
        if alert := alerts.decide(tracker.assess(boxes, i / 15)):
            sent.append((i, alert.level, alert.dir))
    return sent


@pytest.fixture(autouse=True)
def adaptive(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_EARLY_WARNING", "adaptive")
    monkeypatch.setattr(config, "HAZARD_MIN_LEVEL", 2)


def test_jitter_between_pedestrian_and_vehicle_is_not_enough():
    def car(k):
        return Detection("car", "vehicle", 0.95, (0.84 + 0.006 * k, 0.41, 0.99, 0.90))

    frames = [[car(0)] for _ in range(10)]
    frames.extend([car(k), person(0.82 - 0.003 * k, 0.1, 0.38, 0.86)] for k in range(3))
    assert not listen(frames)


def test_width_change_with_visible_stationary_feet():
    assert not listen([[person(0.5, 0.118 + 0.005 * k, 0.39, 0.94)] for k in range(10)])


def test_steady_approach_is_still_urgent_after_crossing_threshold():
    frames = [
        [person(0.5, 0.13 + 0.0015 * k, 0.45 + 0.015 * k, 0.94)] for k in range(6)
    ]
    frames.append([person(0.5, 0.15, 0.57, 0.94)])
    assert listen(frames) == [(6, 3, "center")]


def test_single_inflated_box_does_not_trigger_stop():
    still = [person(0.5, 0.12, 0.5, 0.94)]
    frames = [still] * 16 + [[person(0.5, 0.15, 0.57, 0.94)]] + [still] * 5
    assert not listen(frames)


@pytest.mark.parametrize("side", [1, -1])
def test_person_leaving_on_the_side_is_not_in_the_corridor(side):
    frames = [
        [person(0.5 + side * (0.15 + k * 0.004), 0.11, 0.65, 0.99)] for k in range(7)
    ]
    frames += [[person(0.5 + side * 0.19, 0.135, 0.61, 0.99)]] * 6
    assert not any(level == 2 for k, level, direction in listen(frames))


@pytest.mark.parametrize("lateral", [0.0, 1.1])
def test_full_body_track_with_arm_swing_and_irregular_visibility(lateral):
    frames = []
    for k in range(28):
        depth = 10.0 - 2.5 * k / 15
        # Chiều rộng dao động theo sải tay khi người tiến về camera.
        width = 0.385 / depth * (1.0 + (0.09 if k % 4 < 2 else -0.09))
        height = 1.69 / depth
        bottom = 0.5 + 1.64 / depth + (-1) ** k * 0.03
        frames.append(
            []
            if k in (2, 7, 15)
            else [person(0.5 + 0.77 * lateral / depth, width, height, bottom)]
        )
    result = listen(frames)
    if lateral:
        assert not result
    else:
        assert result and result[0][1:] == (2, "center")
        assert 3.2 - result[0][0] / 15 >= 1.5


@pytest.mark.parametrize("sign,side", [(-1, "left"), (1, "right")])
def test_person_emerging_from_parked_vehicle_is_announced_even_when_feet_do_not_move_down(
    sign, side
):
    edge = (0.805, 0.45, 0.99, 0.99) if sign == 1 else (0.01, 0.45, 0.195, 0.99)
    car = Detection("car", "vehicle", 0.9, edge)
    frames = [[car]] * 10
    frames.extend(
        [car, person(0.5 + sign * (0.26 - 0.013 * k), 0.1, 0.405, 0.89)]
        for k in range(3)
    )
    assert listen(frames) == [(12, 2, side)]


def test_urgent_only_suppresses_early_warning_but_not_real_escalation(monkeypatch):
    approaching = []
    # Tiếp tục qua mốc 2 m để bắt được lần tăng mức khi hộp đủ lớn.
    for k in range(68):
        z = 12.0 - 2.5 * k / 15
        bottom = min(1.0, 0.5 + 1.64 / z)
        approaching.append([person(0.5, 0.385 / z, bottom - (0.5 - 0.05 / z), bottom)])
    both = listen(approaching)
    monkeypatch.setattr(config, "HAZARD_MIN_LEVEL", 3)
    only = listen(approaching)
    assert both[0][1] == 2 and only[0][1] == 3
    assert both[0][0] < 60 < only[0][0] and only[0] in both
