"""Luật chọn ảnh, bám hộp và dừng request VLM trong phiên live."""

import asyncio
import time

import cv2
import numpy as np
import pytest

import config
from live import find_vlm, find_vlm_recovery
from live.find_detector import Box


@pytest.fixture(autouse=True)
def single_request(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", False)
    monkeypatch.setattr(config, "FIND_VLM_STAGGER_S", 0.0)


def _jpeg(shift=0):
    image = np.zeros((180, 240), dtype=np.uint8)
    image[60:120, 80 + shift:160 + shift] = np.random.default_rng(7).integers(
        0, 256, size=(60, 80), dtype=np.uint8,
    )
    return cv2.imencode(".jpg", image)[1].tobytes()


def test_wait_for_detector_selects_sharpest_and_tracks_result(monkeypatch):
    monkeypatch.setattr(config, "FIND_VLM_AFTER_S", 2.5)
    sharp, soft, moved = _jpeg(), _jpeg(1), _jpeg(12)
    monkeypatch.setattr(find_vlm_recovery, "_sharpness", lambda frame: 2 if frame == sharp else 1)
    entered, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def locate(frame, command, *, with_where=False):
        requests.append((frame, command))
        entered.set()
        await release.wait()
        return find_vlm.Location(Box(80/240, 60/180, 160/240, 120/180))

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        now = time.monotonic()
        recovery = find_vlm_recovery.Recovery("Tìm cốc", now, known=True)
        await recovery.update(sharp, now + 1)
        assert not recovery.probes
        await recovery.update(sharp, now + 2.2)
        await recovery.update(soft, now + 2.5)
        await asyncio.wait_for(entered.wait(), 1)
        assert requests == [(sharp, "Tìm cốc")]
        assert await recovery.update(soft, now + 2.6) is None
        assert recovery.probes and not recovery.probes[0].task.done()
        release.set()
        await recovery.probes[0].task
        box = await recovery.update(moved, now + 2.8)
        assert box.center_x == pytest.approx(0.55, abs=0.01)
        assert await recovery.update(moved, now + 2.9) is not None
        assert await recovery.update(moved, now + 3, confirmed=True) is None
        assert recovery.track is None and not recovery.probes

    asyncio.run(check())


@pytest.mark.parametrize("outside", [None, "left"])
def test_unknown_object_starts_immediately_retries_with_new_frames_and_stops_at_five(monkeypatch, outside):
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 3.0)
    monkeypatch.setattr(config, "FIND_VLM_MAX_ATTEMPTS", 5)
    monkeypatch.setattr(config, "FIND_VLM_HINT_GAP_S", 0.0)
    requests = []

    async def locate(frame, command, *, with_where=False):
        requests.append((frame, command))
        return find_vlm.Location(outside=outside)

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        now = time.monotonic()
        recovery = find_vlm_recovery.Recovery("Tìm ví màu nâu", now, known=False)
        for i in range(5):
            captured = now + i * 4
            fresh = _jpeg(i)
            await recovery.update(fresh, captured)
            await recovery.probes[0].task
            assert await recovery.update(fresh, captured + 0.5) is None
            if outside:
                assert recovery.hint == find_vlm.OUTSIDE[outside]
            else:
                assert ("phải" if i % 2 == 0 else "trái") in recovery.hint
            await recovery.update(fresh, captured + 3.4)
            assert not recovery.probes
        await recovery.update(_jpeg(9), now + 50)
        assert recovery.attempts == len(requests) == 5
        assert len({frame for frame, _ in requests}) == 5
        assert all(command == "Tìm ví màu nâu" for _, command in requests)

    asyncio.run(check())


def test_cancel_recovery_cancels_network_request(monkeypatch):
    entered, stopped = asyncio.Event(), asyncio.Event()

    async def locate(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        now = time.monotonic()
        recovery = find_vlm_recovery.Recovery("Tìm ví màu nâu", now, known=False)
        await recovery.update(_jpeg(), now)
        await asyncio.wait_for(entered.wait(), 1)
        await recovery.reset()
        assert stopped.is_set() and not recovery.probes and recovery.track is None

    asyncio.run(check())


def test_discard_outside_direction_from_previous_camera_view(monkeypatch):
    async def locate(*args, **kwargs):
        return find_vlm.Location(outside="left")

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        now = time.monotonic()
        recovery = find_vlm_recovery.Recovery("Tìm ví màu nâu", now, known=False)
        await recovery.update(_jpeg(), now)
        await recovery.probes[0].task
        different = cv2.imencode(".jpg", np.full((180, 240), 240, dtype=np.uint8))[1].tobytes()
        assert await recovery.update(different, now + 0.2) is None
        assert recovery.hint == "Chưa thấy, xoay đầu chậm sang phải."

    asyncio.run(check())


def test_default_is_continuous_one_request_at_a_time_and_sparse_hints(monkeypatch):
    monkeypatch.setattr(config, "FIND_VLM_AFTER_S", 0.0)
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 0.0)
    monkeypatch.setattr(config, "FIND_VLM_MAX_ATTEMPTS", 30)
    monkeypatch.setattr(config, "FIND_VLM_HINT_GAP_S", 4.0)
    running, peak, requests = 0, 0, []

    async def locate(frame, command, *, with_where=False):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        requests.append(frame)
        await asyncio.sleep(0)
        running -= 1
        return find_vlm.Location()

    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        now = time.monotonic()
        recovery = find_vlm_recovery.Recovery("Tìm cốc", now, known=True)
        hints = []
        for i in range(20):  # 20 khung cách nhau 0,25 s = 5 s
            await recovery.update(_jpeg(i), now + i * 0.25)
            if recovery.probes:
                await recovery.probes[0].task
            if recovery.hint:
                hints.append(recovery.hint)
                recovery.hint = None
        assert len(requests) >= 8 and peak == 1
        assert len(hints) == 2  # đầu tiên + sau 4 s, không đọc mỗi lượt
        assert hints[0] != hints[1]

    asyncio.run(check())


def test_staggered_gemma_uses_per_probe_history_and_ignores_older_result(monkeypatch):
    from types import SimpleNamespace

    now = 10.0
    monkeypatch.setattr(config, "FIND_GEMMA", True)
    monkeypatch.setattr(config, "FIND_VLM_INFLIGHT", 2)
    monkeypatch.setattr(config, "FIND_VLM_STAGGER_S", 0.25)
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 0.0)
    monkeypatch.setattr(find_vlm_recovery, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(find_vlm_recovery, "_sharpness", lambda frame: float(frame != b"blur"))
    seeds = []
    left = Box(.1, .3, .3, .7)
    right = Box(.7, .3, .9, .7)
    replies = {b"old": asyncio.Event(), b"new": asyncio.Event()}

    def seed(source, newer, box):
        seeds.append((source, newer, box))
        return SimpleNamespace(update=lambda frame: box), box

    async def locate(frame, command, *, with_where=False):
        await replies[frame].wait()
        return find_vlm.Location(left if frame == b"old" else right)

    monkeypatch.setattr(find_vlm_recovery, "_seed", seed)
    monkeypatch.setattr(find_vlm, "locate", locate)

    async def check():
        nonlocal now
        recovery = find_vlm_recovery.Recovery("Tìm cốc", now, False)
        try:
            await recovery.update(b"old", now)
            now = 10.10
            await recovery.update(b"blur", now)
            assert len(recovery.probes) == 1
            now = 10.25
            await recovery.update(b"new", now)
            old_probe, new_probe = recovery.probes
            assert new_probe.source == b"new" and list(new_probe.newer) == []
            assert list(old_probe.newer) == [b"blur", b"new"]
            now = 10.5
            await recovery.update(b"fourth", now)
            assert len(recovery.probes) == 2

            replies[b"new"].set()
            await new_probe.task
            now = 10.75
            assert await recovery.update(b"fifth", now) == right
            assert seeds == [(b"new", [b"fourth", b"fifth"], right)]
            replies[b"old"].set()
            await old_probe.task
            now = 11.0
            assert await recovery.update(b"sixth", now) == right
            assert len(seeds) == 1
        finally:
            await recovery.reset()

    asyncio.run(check())


def test_reset_cancels_all_gemma_probes_including_crop(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", True)
    monkeypatch.setattr(config, "FIND_VLM_INFLIGHT", 2)
    monkeypatch.setattr(config, "FIND_VLM_RETRY_S", 0.0)
    monkeypatch.setattr(find_vlm_recovery, "_sharpness", lambda frame: 1)
    stopped = []

    async def pending(frame, *args):
        try:
            await asyncio.Future()
        finally:
            stopped.append(frame)

    async def locate(frame, command, *, with_where=False):
        if frame == b"small":
            return find_vlm.Location(Box(.1, .1, .15, .15))
        await pending(frame)

    from types import SimpleNamespace
    monkeypatch.setattr(find_vlm, "locate", locate)
    monkeypatch.setattr(find_vlm_recovery, "_verify_detail", pending)
    monkeypatch.setattr(find_vlm_recovery, "_seed",
                        lambda source, newer, box: (SimpleNamespace(update=lambda frame: box), box))

    async def check():
        r = find_vlm_recovery.Recovery("Tìm cốc", 0, False)
        await r.update(b"small", 0)
        await r.probes[0].task
        await r.update(b"crop", .25)
        await r.update(b"whole", .5)
        assert [probe.verifying for probe in r.probes] == [True, False]
        await asyncio.sleep(0)
        await r.reset()
        assert set(stopped) == {b"crop", b"whole"}
        assert not r.probes and r.detail is None

    asyncio.run(check())
