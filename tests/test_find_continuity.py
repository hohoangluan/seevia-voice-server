"""Tìm đồ qua một vài khung mờ và khi kết nối camera bị gián đoạn."""

import asyncio
from types import SimpleNamespace

from lanes import find_live
from live import find_detector
from live.find_detector import Box, CommonDetector, continuing_boxes


def test_weaker_detection_needs_a_recent_local_match_and_cannot_extend_itself():
    guide = find_live.Guidance()
    bottle = Box(0.10, 0.32, 0.22, 0.55, 0.8)
    weak = Box(0.12, 0.32, 0.24, 0.55, 0.46)
    assert guide.recent_detection(0, "bottle") is None
    guide.observe([bottle], 0, local=[bottle])
    for t in (0.08, 0.16):
        prior = guide.recent_detection(t, "bottle")
        assert prior
        found = continuing_boxes([weak], "bottle", prior)
        guide.observe(found, t, local=found)
    assert guide.announcement(0.16) == "left"
    assert guide.recent_detection(0.39, "bottle") is None
    guide.observe([bottle], 0.27, local=[bottle])
    guide.observe([], 0.35)
    assert guide.recent_detection(0.43, "bottle") is None


def test_uncertain_identity_or_nonlocal_track_cannot_relax_detection():
    guide = find_live.Guidance()
    clear = Box(0.1, 0.2, 0.3, 0.6, 0.8)
    narrow = Box(0.1, 0.2, 0.12, 0.6, 0.9)
    guide.observe([narrow], 0, local=[narrow])
    assert guide.recent_detection(0.08, "bottle") is None
    guide.observe([clear], 1, local=[clear])
    assert guide.recent_detection(1.05, "water bottle") is None
    assert guide.recent_detection(1.05, "bowl") is None
    assert guide.recent_detection(1.05, "bottle") == clear
    guide.observe([clear], 1.1, local=[])
    assert guide.recent_detection(1.15, "bottle") is None


def test_lower_score_cannot_switch_targets_guess_close_range_or_resolve_ties():
    prior = Box(0.10, 0.32, 0.22, 0.55, 0.8)
    weak = Box(0.12, 0.32, 0.24, 0.55, 0.46)
    other = Box(0.70, 0.32, 0.82, 0.55, 0.50)
    strong = Box(0.71, 0.32, 0.83, 0.55, 0.75)
    near = Box(0.20, 0.2, 0.80, 0.8, 0.48)
    assert not continuing_boxes([other], "bottle", prior)
    assert not continuing_boxes([weak, weak], "bottle", prior)
    assert not continuing_boxes([near], "bottle", near)
    assert continuing_boxes([strong, weak], "bottle", prior) == [strong]


def test_initial_threshold_unchanged_and_no_extra_inference(monkeypatch):
    prior = Box(0.10, 0.32, 0.22, 0.55, 0.8)
    weak = Box(0.12, 0.32, 0.24, 0.55, 0.46)
    thresholds = []

    def predict(model, device, letterbox, jpeg, threshold, *args, **kwargs):
        thresholds.append(threshold)
        return [weak] if weak.score > threshold else []

    monkeypatch.setattr(find_detector, "_predict", predict)
    detector = SimpleNamespace(
        ids={"bottle": 39}, model=None, device=None, letterbox=None
    )
    assert CommonDetector.detect(detector, b"frame", "bottle") == []
    assert CommonDetector.detect(detector, b"frame", "bottle", prior) == [weak]
    assert thresholds == [0.60, 0.40]


def test_camera_reconnection_discards_pre_gap_search_results(monkeypatch):
    events = []

    class Frames:
        closed = False
        times = iter([10.0, 13.5])

        async def take(self, timeout):
            self.taken_at = next(self.times, None)
            self.closed = self.taken_at is None
            return b"frame" if not self.closed else None

    async def check():
        async def clear_local():
            events.append("local reset")

        async def clear_remote():
            events.append("remote reset")

        async def update(frame, captured, **kwargs):
            events.append(captured)

        guidance = find_live.Guidance()
        recovery = SimpleNamespace(reset=clear_local, task=None, track=None)
        fallback = SimpleNamespace(
            reset=clear_remote, update=update, hint_at=0.0, hint=None
        )
        session = SimpleNamespace(closed=asyncio.Event())
        await find_live._follow(
            None, Frames(), session, None, guidance, recovery, fallback
        )

    monkeypatch.setattr(find_live, "time", SimpleNamespace(monotonic=lambda: 10))
    asyncio.run(check())
    assert events == [10.0, "local reset", "remote reset", 13.5]


def test_narrow_low_score_needs_longer_confirmation_but_does_not_stall():
    guide = find_live.Guidance()
    narrow = Box(0.10, 0.40, 0.13, 0.60, 0.61)
    for i in range(4):
        guide.observe([narrow], i / 12)
        assert guide.announcement(i / 12) is None
    guide.observe([narrow], 4 / 12)
    assert guide.announcement(4 / 12) == "left"


def test_waiting_for_local_detector_still_reports_progress(monkeypatch):
    import threading

    release = threading.Event()
    spoken = []

    class Frames:
        closed = False
        taken_at = 0.0

        async def take(self, timeout):
            if self.taken_at:
                self.closed = True
                return None
            self.taken_at = find_live.time.monotonic()
            return b"frame"

    def detect(*args):
        release.wait(1)
        return []

    async def speak(ws, lines):
        spoken.extend(lines)
        release.set()

    monkeypatch.setattr(find_live, "_PROGRESS_GAP_S", 0.025)
    monkeypatch.setattr(find_live, "_has_detector", lambda: True)
    monkeypatch.setattr(find_live, "detect", detect)
    monkeypatch.setattr(find_live.ocr_live, "speak_ws", speak)

    async def check():
        session = SimpleNamespace(closed=asyncio.Event())
        await find_live._follow(None, Frames(), session, "key", find_live.Guidance(), None)

    asyncio.run(check())
    assert spoken == [find_live._SEARCHING]
