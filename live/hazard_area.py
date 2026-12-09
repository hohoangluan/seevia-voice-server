"""Luật diện tích v2: theo từng vật, giữ lịch sử ngắn để đo tăng kích thước."""

import statistics
import time
from collections import deque
from dataclasses import dataclass, field

import config
from live import hazard
from live.hazard_track import match_iou

_FORGET_S = 2.0
_WINDOW_S = 1.0
_GROWTH = 1.20
_DIRECTION_MARGIN = 0.025


@dataclass
class _Track:
    group: str
    box: tuple[float, float, float, float]
    seen: float
    direction: str
    areas: deque[tuple[float, float]] = field(default_factory=deque)
    level: int = 0
    since: float = 0.0
    announced: tuple[str, int, float, float] | None = None  # hướng, mức, diện tích, thời điểm


@dataclass
class _Candidate:
    track: _Track
    det: hazard.Detection
    closing: bool
    growing: bool


@dataclass
class AreaFrame(hazard.Hazard):
    t: float = 0.0
    candidates: list[_Candidate] = field(default_factory=list, repr=False, compare=False)


def _direction(cx: float, previous: str) -> str:
    lower = 1 / 3 + (_DIRECTION_MARGIN if previous == "left" else -_DIRECTION_MARGIN)
    upper = 2 / 3 + (-_DIRECTION_MARGIN if previous == "right" else _DIRECTION_MARGIN)
    if cx < lower:
        return "left"
    if cx > upper:
        return "right"
    return "center"


def _level(det: hazard.Detection, closing: bool, growing: bool) -> int:
    area = det.area
    if 0.3 <= det.cx <= 0.7:
        if det.group == "vehicle":
            # Xe bên lề có thể lớn dần khi người đeo đi ngang. Chỉ tin chuyển
            # động chậm nếu hộp còn giao với dải giữa ảnh.
            if not closing and (det.box[0] > 0.55 or det.box[2] < 0.45):
                return int(area > 0.02)
            # Khi xe thấp bị cắt đáy ảnh, diện tích có thể giảm dù xe còn tiến.
            clipped_near = det.box[3] >= 0.98 and det.box[2] - det.box[0] > 0.20
            if ((closing or growing) and (area > 0.06 or clipped_near)) or (area > 0.45 and det.score >= 0.85):
                return 3
            if area > 0.04:
                return 2
        elif det.group == "person":
            if (closing or growing) and (area > 0.16 or (area > 0.08 and det.box[3] - det.box[1] > 0.55)):
                return 3
            if area > 0.08:
                return 2
        elif closing and area > 0.35:
            return 3
        elif area > 0.10:
            return 2
    elif det.group == "vehicle" and closing and area > 0.05:
        return 2
    return int(area > 0.02)


class AreaTracker:
    def __init__(self) -> None:
        self._tracks: list[_Track] = []

    def assess(self, detections: list[hazard.Detection], t: float | None = None, ego=None) -> AreaFrame:
        now = time.monotonic() if t is None else t
        self._tracks = [tr for tr in self._tracks if 0 <= now - tr.seen < _FORGET_S]
        matched = {
            di: self._tracks[ti]
            for ti, di in match_iou(self._tracks, detections)
        }
        result = AreaFrame(0, levels=[0] * len(detections), t=now)
        for i, det in enumerate(detections):
            track = matched.get(i)
            if track is None:
                track = _Track(det.group, det.box, now, hazard.direction(det.cx), since=now)
                self._tracks.append(track)
            elif now - track.seen > 0.4:
                track.areas.clear()
                track.since = now
            heading = _direction(det.cx, track.direction)
            while track.areas and track.areas[0][0] < now - _WINDOW_S - 1e-9:
                track.areas.popleft()
            area = det.area
            # Nhánh nhanh cho ca tiến sát. Cần một mốc cách ít nhất 100 ms để tránh
            # so hai khung đến dồn; chọn mốc mới nhất trong 250 ms vừa qua.
            recent = next(
                (a for ts, a in reversed(track.areas) if 0.1 - 1e-9 <= now - ts <= 0.25 + 1e-9),
                None,
            )
            closing = (
                recent is not None and now - track.seen <= 0.25
                and area > recent * _GROWTH
            )
            track.areas.append((now, area))
            growing = False
            if now - track.areas[0][0] >= 0.6 and len(track.areas) >= 4:
                samples = [a for _, a in track.areas]
                growing = statistics.median(samples[-2:]) > _GROWTH * statistics.median(samples[:2])
            # Hộp điểm thấp vẫn cập nhật track, nhưng không tự sinh cảnh báo xe.
            score_ok = det.group != "vehicle" or det.score >= config.HAZARD_VEHICLE_MIN_SCORE
            level = _level(det, closing, growing) if score_ok else 0
            if (level, heading) != (track.level, track.direction):
                track.since = now
            track.box, track.seen, track.direction, track.level = det.box, now, heading, level
            result.levels[i] = level
            result.candidates.append(_Candidate(track, det, closing, growing))
            if level > result.level:
                result.level, result.dir, result.kind = level, heading, det.kind
        return result


class AreaAlerts:
    """Xác nhận và ghi nhận bíp trên từng track, chỉ phát một bíp mỗi khung."""

    def __init__(self) -> None:
        self._last_l1 = -float("inf")

    def decide(self, result: hazard.Hazard) -> hazard.Hazard | None:
        if not isinstance(result, AreaFrame):
            return None
        now = result.t
        for candidate in sorted(result.candidates, key=lambda c: (c.track.level, c.det.score), reverse=True):
            track, det = candidate.track, candidate.det
            if track.level < max(1, config.HAZARD_MIN_LEVEL):
                break
            if track.level < 3 and now - track.since + 1e-9 < 0.8 * config.HAZARD_CONFIRM_MS / 1000:
                continue
            if track.level == 1 and now - self._last_l1 < config.HAZARD_LEVEL1_GAP_S:
                continue
            if track.announced is not None:
                heading, level, area, sent = track.announced
                escalated = track.level > level and (candidate.closing or candidate.growing)
                repeat = (
                    track.level >= 2 and now - sent >= config.HAZARD_REPEAT_S
                    and candidate.growing and det.area > area * _GROWTH
                )
                if heading == track.direction and not (escalated or repeat):
                    continue
            track.announced = (track.direction, track.level, det.area, now)
            if track.level == 1:
                self._last_l1 = now
            return hazard.Hazard(track.level, track.direction, det.kind)
        return None
