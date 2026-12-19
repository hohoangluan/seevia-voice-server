"""Bám hộp trả về từ VLM khi camera kính vẫn đang gửi khung."""

import asyncio
import time
from collections import deque
from dataclasses import dataclass

import config
from live import find_vlm
from live.find_detector import Box
from live.find_grounding import OpticalTrack, _gray

_LOOKBACK_S = 0.55
_DETAIL_WINDOW_S = 2.5
_TRACK_S = 3.0
HOLD_STILL = "Giữ đầu yên một chút để tôi xác định lại vị trí."
_SCAN = ("Chưa thấy, xoay đầu chậm sang trái.", "Chưa thấy, xoay đầu chậm sang phải.")


def _sharpness(jpeg: bytes) -> float:
    import cv2

    gray = _gray(jpeg)
    if gray is None or gray.shape[0] < 2 or gray.shape[1] < 2:
        return -1
    small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_32F).var())


def _seed(source: bytes, newer: list[bytes], box: Box) -> tuple[OpticalTrack, Box | None]:
    track = OpticalTrack(source, box)
    if not newer:
        return track, box
    moved = track.update(newer[-1])
    if moved is None:
        # Phản hồi tới muộn khi kính đã quay: thử bám qua từng khung trung gian.
        for frame in newer:
            moved = track.update(frame)
            if moved is None:
                break
    return track, moved


def _same_view(source: bytes, frame: bytes) -> bool:
    import cv2

    first, last = _gray(source), _gray(frame)
    if first is None or last is None:
        return False
    first, last = (cv2.resize(image, (32, 24), interpolation=cv2.INTER_AREA) for image in (first, last))
    return cv2.mean(cv2.absdiff(first, last))[0] < 20


def _detail(jpeg: bytes, box: Box) -> tuple[bytes, Box] | None:
    """Phóng vùng nghi vấn, giữ tọa độ thực của vùng cắt sau khi chặn biên."""
    import cv2
    import numpy as np

    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
    if im is None:
        return None
    h, w = im.shape[:2]
    scale = min(1.0, max(0.25, (box.x2 - box.x1) * 2.2, (box.y2 - box.y1) * 2.2))
    if scale == 1.0:
        return jpeg, Box(0, 0, 1, 1)
    cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
    left = min(w - cw, max(0, int(box.center_x * w) - cw // 2))
    top = min(h - ch, max(0, int((box.y1 + box.y2) * h / 2) - ch // 2))
    enlarged = cv2.resize(im[top:top + ch, left:left + cw], (w, h))
    ok, encoded = cv2.imencode(".jpg", enlarged, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return None
    return encoded.tobytes(), Box(left / w, top / h, (left + cw) / w, (top + ch) / h)


async def _verify_detail(frame: bytes, command: str, candidate: Box) -> find_vlm.Location | None:
    detail = await asyncio.to_thread(_detail, frame, candidate)
    if detail is None:
        return None
    jpeg, region = detail
    result = await find_vlm.locate(jpeg, command)
    if result is None or result.box is None:
        return None
    b = result.box
    w, h = region.x2 - region.x1, region.y2 - region.y1
    mapped = Box(region.x1 + w * b.x1, region.y1 + h * b.y1,
                 region.x1 + w * b.x2, region.y1 + h * b.y2)
    if mapped.iou(candidate) < 0.40:
        return None
    return find_vlm.Location(mapped)


def _needs_detail(box: Box) -> bool:
    return box.area < 0.01 or min(box.x1, box.y1, 1 - box.x2, 1 - box.y2) <= 0.005


class _FixedRegion:
    """Chỉ giữ vùng đã được hai ảnh xác nhận khi cả cảnh và vùng vật còn khớp."""

    def __init__(self, source: bytes, box: Box) -> None:
        self.image = _gray(source)
        self.box = box

    def update(self, frame: bytes) -> Box | None:
        import cv2

        image = _gray(frame)
        if self.image is None or image is None or image.shape != self.image.shape:
            return None
        if cv2.mean(cv2.absdiff(image, self.image))[0] >= 20:
            return None
        h, w = image.shape
        b = self.box
        region = (slice(int(b.y1 * h), int(b.y2 * h)), slice(int(b.x1 * w), int(b.x2 * w)))
        old, new = self.image[region], image[region]
        if min(old.shape) < 24 or old.std() < 15 or cv2.mean(cv2.absdiff(old, new))[0] >= 30:
            return None
        correlation = cv2.matchTemplate(new, old, cv2.TM_CCOEFF_NORMED)[0, 0]
        return b if correlation >= 0.5 else None


@dataclass
class _Probe:
    task: asyncio.Task[find_vlm.Location | None]
    source_at: float
    source: bytes
    newer: deque[bytes]
    verifying: bool
    where: str | None = None


class Recovery:
    """Mỗi yêu cầu giữ các khung đến sau ảnh nguồn để bám vào ảnh hiện tại."""

    def __init__(self, command: str, started: float, known: bool) -> None:
        self.command = command
        self.started = started
        self.next_probe = started + (config.FIND_VLM_AFTER_S if known else 0)
        self.limit = config.FIND_VLM_INFLIGHT if config.FIND_GEMMA else 1
        self.stagger = config.FIND_VLM_STAGGER_S if config.FIND_GEMMA else 0.0
        self.attempts = 0
        self.hint_at = float("-inf")
        self.probes: list[_Probe] = []
        self.candidates: deque[tuple[float, float, bytes]] = deque(maxlen=12)
        self.track: OpticalTrack | _FixedRegion | None = None
        self.latest_sent = self.latest_applied = self.last_launch = float("-inf")
        self.previous: tuple[float, Box] | None = None
        self.detail: tuple[float, Box, OpticalTrack, str | None] | None = None
        self.empty_frame = b""
        self.empty_at = float("-inf")
        self.track_until = 0.0
        self.where: str | None = None
        self.hint: str | None = None
        self.scan_right = True

    async def update(self, frame: bytes, captured: float, *, confirmed: bool = False) -> Box | None:
        if confirmed:
            await self.reset()
            self.next_probe = max(self.next_probe, captured + config.FIND_VLM_AFTER_S)
            return None

        finished = []
        for probe in self.probes:
            if captured > probe.source_at:
                probe.newer.append(frame)
            if probe.task.done():
                finished.append(probe)
        for probe in finished:
            self.probes.remove(probe)
        if finished:
            self.next_probe = max(self.next_probe, captured + config.FIND_VLM_RETRY_S)
        completed = [(p, p.task.result()) for p in finished]
        valid = ((p, result) for p, result in completed if result is not None
                 and p.source_at > self.latest_applied and captured - p.source_at <= _TRACK_S)
        best = max(valid, key=lambda item: item[0].source_at, default=None)
        if best is not None:
            probe, result = best
            self.latest_applied = probe.source_at
            tracked = await self._finish(probe, result, captured)
            if tracked is not None or self.limit == 1:
                return tracked

        if self.track is not None:
            if captured <= self.track_until:
                moved = await asyncio.to_thread(self.track.update, frame)
                if moved is not None:
                    return moved
            self.track, self.where = None, None
        if self.attempts >= config.FIND_VLM_MAX_ATTEMPTS or captured < self.next_probe - _LOOKBACK_S:
            return None
        if self.empty_frame and captured - self.empty_at < 1.5 and frame == self.empty_frame:
            return None

        score = await asyncio.to_thread(_sharpness, frame)
        if score >= 0 and captured > self.latest_sent:
            self.candidates.append((captured, score, frame))
        oldest = max(captured - _LOOKBACK_S, self.detail[0] if self.detail else float("-inf"))
        while self.candidates and self.candidates[0][0] < oldest:
            self.candidates.popleft()
        if (self.candidates and captured >= self.next_probe and len(self.probes) < self.limit
                and time.monotonic() - self.last_launch >= self.stagger):
            await self._launch()
        return None

    async def _launch(self) -> None:
        selected_at, _, source = max(self.candidates, key=lambda item: (item[1], item[0]))
        max_history = max(32, int(config.FIND_CAM_FPS * config.FIND_VLM_TIMEOUT_S) + 4)
        newer = deque((jpeg for received, _, jpeg in self.candidates if received > selected_at),
                      maxlen=max_history)
        while self.candidates and self.candidates[0][0] <= selected_at:
            self.candidates.popleft()
        self.latest_sent = selected_at
        self.attempts += 1

        detail, self.detail = self.detail, None
        if detail is not None:
            at, candidate, track, location = detail
            if 0 <= selected_at - at <= _DETAIL_WINDOW_S:
                moved = await asyncio.to_thread(track.update, source)
                task = asyncio.create_task(_verify_detail(source, self.command, moved or candidate))
                self.probes.append(_Probe(task, selected_at, source, newer, True, location))
                self.last_launch = time.monotonic()
                return
        task = asyncio.create_task(find_vlm.locate(source, self.command, with_where=config.FIND_GEMMA_WHERE))
        self.probes.append(_Probe(task, selected_at, source, newer, False))
        self.last_launch = time.monotonic()

    async def _finish(self, probe: _Probe, result: find_vlm.Location, captured: float) -> Box | None:
        self.track, self.where = None, None
        previous, self.previous = self.previous, None
        self.detail = None
        self.empty_frame = b""
        if config.FIND_GEMMA and not result.box and not result.outside:
            self.empty_frame, self.empty_at = probe.source, captured
        box = result.box
        if box is not None:
            self.previous = probe.source_at, box
            repeated = (previous is not None and 0 < probe.source_at - previous[0] <= _DETAIL_WINDOW_S
                        and box.iou(previous[1]) >= 0.70)
            track, moved = await asyncio.to_thread(_seed, probe.source, list(probe.newer), box)
            if config.FIND_GEMMA and _needs_detail(box) and not probe.verifying:
                if moved is not None:
                    self.detail = captured, moved, track, result.where
                return None
            if moved is not None:
                self.track, self.track_until = track, captured + _TRACK_S
                self.where = probe.where if probe.verifying else result.where
                self.hint = None
                return moved
            if repeated and box.area >= 0.04 and captured - probe.source_at <= 0.8 and probe.newer:
                region = await asyncio.to_thread(_FixedRegion, probe.source, box)
                if await asyncio.to_thread(region.update, probe.newer[-1]) is not None:
                    self.track, self.track_until = region, captured + 0.5
                    self.where = probe.where if probe.verifying else result.where
                    self.hint = None
                    return box
        if captured - self.hint_at < config.FIND_VLM_HINT_GAP_S:
            return None
        if box is not None:
            if config.FIND_GEMMA and captured - self.started < 1.0:
                return None
            self.hint = HOLD_STILL
        elif (result.outside and probe.newer
              and await asyncio.to_thread(_same_view, probe.source, probe.newer[-1])):
            self.hint = find_vlm.OUTSIDE[result.outside]
        else:
            self.hint = _SCAN[self.scan_right]
            self.scan_right = not self.scan_right
        self.hint_at = captured
        return None

    async def reset(self) -> None:
        self.track = self.hint = self.previous = self.detail = self.where = None
        self.empty_frame = b""
        self.candidates.clear()
        if self.probes:
            tasks = [probe.task for probe in self.probes]
            self.probes.clear()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.next_probe = time.monotonic() + config.FIND_VLM_RETRY_S
