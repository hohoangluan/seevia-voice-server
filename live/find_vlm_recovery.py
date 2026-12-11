"""Bám hộp trả về từ VLM khi camera kính vẫn đang gửi khung."""

import asyncio
import time
from collections import deque

import config
from live import find_vlm
from live.find_detector import Box
from live.find_grounding import OpticalTrack, _gray

_LOOKBACK_S = 0.5
_TRACK_S = 3.0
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


class Recovery:
    """Một request ảnh đang chạy, luân phiên gợi ý quét và bám hộp có thời hạn."""

    def __init__(self, command: str, started: float, known: bool) -> None:
        self.command = command
        self.next_probe = started + (config.FIND_VLM_AFTER_S if known else 0)
        self.attempts = 0
        self.hint_at = float("-inf")
        self.task: asyncio.Task | None = None
        self.source = b""
        self.candidates: deque[tuple[float, float, bytes]] = deque(maxlen=12)
        self.newer: deque[bytes] = deque(maxlen=120)
        self.track: OpticalTrack | None = None
        self.track_until = 0.0
        self.hint: str | None = None
        self.scan_right = True

    async def update(self, frame: bytes, captured: float, *, confirmed: bool = False) -> Box | None:
        if confirmed:
            await self.reset()
            self.next_probe = max(self.next_probe, captured + config.FIND_VLM_AFTER_S)
            return None
        if self.track is not None:
            if captured <= self.track_until:
                moved = await asyncio.to_thread(self.track.update, frame)
                if moved is not None:
                    return moved
            self.track = None
        if self.task is not None:
            self.newer.append(frame)
            if self.task.done():
                return await self._finish(captured)
            return None
        if self.attempts >= config.FIND_VLM_MAX_ATTEMPTS or captured < self.next_probe - _LOOKBACK_S:
            return None
        score = await asyncio.to_thread(_sharpness, frame)
        if score >= 0:
            self.candidates.append((captured, score, frame))
        while self.candidates and self.candidates[0][0] < captured - _LOOKBACK_S:
            self.candidates.popleft()
        if self.candidates and captured >= self.next_probe:
            selected_at, _, self.source = max(self.candidates, key=lambda item: (item[1], item[0]))
            self.newer.extend(jpeg for received, _, jpeg in self.candidates if received > selected_at)
            self.candidates.clear()
            self.hint = None
            self.attempts += 1
            self.task = asyncio.create_task(find_vlm.locate(self.source, self.command))
        return None

    async def _finish(self, captured: float) -> Box | None:
        task, self.task = self.task, None
        result = task.result()
        source, self.source = self.source, b""
        newer = list(self.newer)
        self.newer.clear()
        self.next_probe = captured + config.FIND_VLM_RETRY_S
        if result is not None and result.box is not None:
            track, moved = await asyncio.to_thread(_seed, source, newer, result.box)
            if moved is not None:
                self.track, self.track_until = track, captured + _TRACK_S
                return moved
        if captured - self.hint_at < config.FIND_VLM_HINT_GAP_S:
            return None  # Kết quả tới liên tục: chỉ nhắc xoay đầu thưa, không đọc mỗi lượt.
        if result is not None and result.outside and await asyncio.to_thread(_same_view, source, newer[-1]):
            self.hint = find_vlm.OUTSIDE[result.outside]
        else:
            self.hint = _SCAN[self.scan_right]
            self.scan_right = not self.scan_right
        self.hint_at = captured
        return None

    async def reset(self) -> None:
        self.track, self.hint = None, None
        self.candidates.clear()
        self.newer.clear()
        self.source = b""
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
            self.next_probe = time.monotonic() + config.FIND_VLM_RETRY_S
