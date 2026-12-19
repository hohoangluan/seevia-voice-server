"""Gemma kiểm nhãn vật cản: chỉ nêu tên khi chắc, vật lạ vẫn báo, sàn/tường thì bỏ, Gemma lỗi không làm mất cảnh báo."""
import asyncio

import cv2
import numpy as np
import pytest

import config
from lanes import nav_live
from live import hazard, hazard_audio, hazard_label
from live.hazard import Detection
from live.hazard_area import AreaAlerts, AreaTracker
from models.llm.client import LLMError

JPEG = cv2.imencode(".jpg", np.full((300, 400, 3), 120, np.uint8))[1].tobytes()
FLOOR = (0.02, 0.0, 1.0, 1.0)


def run(answer, det, seconds=2.0, fps=5, delay=0.28):
    """Chạy luật thật theo đồng hồ giả: trả (các lần báo, tên hiện ở khung cuối)."""
    calls, alerts = [], []

    async def classify(prompt, jpeg, choices):
        calls.append(choices)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def go():
        tracker, anti, checker = AreaTracker(), AreaAlerts(), hazard_label.LabelChecker(classify)
        tracker.verify_labels = True
        pending, t, result = [], 100.0, None
        original = checker._ask

        async def later(*args):  # Gemma trả lời sau `delay` giây của đồng hồ giả
            event = asyncio.Event()
            pending.append((t + delay, event))
            await event.wait()
            await original(*args)

        checker._ask = later
        for i in range(int(seconds * fps)):
            t = 100.0 + i / fps
            for due, event in pending:
                if due <= t:
                    event.set()
            for _ in range(20):
                await asyncio.sleep(0.001)
            tracker.label_wait_s = checker.hold_s(t)
            result = tracker.assess([det(i)], t)
            alert = anti.decide(result)
            if alert is not None:
                alerts.append((round(t - 100, 2), alert.level, alert.kind))
            checker.offer(JPEG, result, t)
        names = result.names
        await checker.close()
        return names

    names = asyncio.run(go())
    return alerts, names, calls


def still(kind, group, score=0.95, box=FLOOR):
    return lambda i: Detection(kind, group, score, box)


def test_floor_called_car_is_never_announced_or_drawn():
    alerts, names, calls = run(("nothing", 0.99), still("car", "vehicle"))
    assert alerts == [] and names == [None]
    assert len(calls) <= 2  # đã kiểm thì không hỏi dồn


def test_unknown_object_still_warns_without_inventing_a_name():
    alerts, names, _ = run(("unknown_object", 0.9), still("car", "vehicle"))
    assert [a[1:] for a in alerts[:1]] == [(3, "object")] and names == ["object"]
    assert alerts[0][0] <= 1.0


def test_unsure_label_is_shown_as_unknown():
    _, names, _ = run(("truck", 0.45), still("car", "vehicle"))
    assert names == ["object"]


def test_scooter_called_person_gets_its_real_name():
    alerts, names, _ = run(("motorbike", 0.99), still("person", "person", box=(0.3, 0.2, 0.75, 0.95)))
    assert names == ["motorbike"] and alerts and {a[2] for a in alerts} <= {"object", "motorbike"}  # không bao giờ "person"


def test_indoor_label_uses_static_rule():
    alerts, names, _ = run(("bag", 0.99), still("dog", "person", box=(0.3, 0.45, 0.7, 1.0)))
    assert names == ["bag"] and {a[2] for a in alerts} <= {"object", "bag"}


@pytest.mark.parametrize("answer", [LLMError("HTTP 429"), TimeoutError()])
def test_gemma_failure_never_silences_the_alert(answer):
    alerts, names, calls = run(answer, still("car", "vehicle"))
    assert alerts and alerts[0][0] <= 1.0 and names == ["object"]
    assert len(calls) == 1  # nghỉ rồi mới thử lại


def test_approaching_vehicle_is_announced_before_gemma_answers():
    def coming(i):
        w = 0.22 * 1.35 ** i
        return Detection("motorbike", "vehicle", 0.9, (max(0.0, 0.5 - w / 2), 0.3, min(1.0, 0.5 + w / 2), min(1.0, 0.6 + w)))

    baseline, tracker, anti = None, AreaTracker(), AreaAlerts()
    for i in range(10):
        if anti.decide(tracker.assess([coming(i)], 100 + i / 5)) is not None:
            baseline = round(i / 5, 2)
            break
    alerts, _, _ = run(("motorbike", 0.99), coming, delay=5.0)
    assert alerts[0][0] == baseline and alerts[0][2] == "object"


def test_empty_verdict_expires_when_the_box_grows():
    def grows(i):
        return Detection("car", "vehicle", 0.95, (0.35, 0.4, 0.65, 0.8) if i < 4 else (0.25, 0.3, 0.75, 0.95))

    alerts, names, _ = run(("nothing", 0.99), grows, seconds=1.2)
    assert alerts and names != [None]


def test_disabled_checker_keeps_yolo_names(monkeypatch):
    monkeypatch.setattr(config, "HAZARD_LABEL", False)
    assert hazard_label.make() is None
    result = AreaTracker().assess([Detection("car", "vehicle", 0.9, FLOOR)], 1.0)
    assert result.names is None and result.kind == "car"


def test_debug_frame_hides_empty_boxes_and_uses_checked_names():
    dets = [Detection("car", "vehicle", 0.9, FLOOR), Detection("dog", "person", 0.5, (0.1, 0.1, 0.4, 0.5))]
    result = hazard.Hazard(0, levels=[0, 1])
    result.names = [None, "bag"]
    frame = nav_live._det_frame(result, dets, (400, 300), False)
    assert [b["kind"] for b in frame["boxes"]] == ["bag"]


def test_every_label_has_a_spoken_name():
    spoken = set(hazard_audio._NAMES)
    assert set(hazard_label.CHOICES) - {"unknown_object", "nothing"} <= spoken
    assert hazard_audio._NAMES.get(hazard_label.OBJECT, hazard_audio._UNKNOWN) == "Vật cản"
