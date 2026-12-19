"""Phát hiện vật bất ngờ đi vào từ bên cạnh. Mỗi phiên giữ lịch sử riêng."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING

import config
from live import hazard, hazard_geom

if TYPE_CHECKING:
    from live.hazard_area import _Candidate, _Track

_MAX_GAP_S = 0.35
_MAX_SPAN_S = 2 * _MAX_GAP_S
_SHORT_SPAN_S = 0.25


@dataclass
class _Entry:
    first: float
    track: _Track
    frames: list[hazard.Detection]
    reference: dict[int, hazard.Detection]
    last: float
    consecutive: bool = True
    shortest_gap: float = float("inf")


class SuddenAlerts:
    """Xét ba khung của vật mới lộ ra. Nhường ưu tiên cho tín hiệu khẩn."""

    def __init__(self) -> None:
        self.camera = hazard_geom.Camera.default()
        self.start = self.last = None
        self.recent: dict[tuple[str, int], float] = {}
        self.entries: dict[tuple[str, int], _Entry] = {}

    def update(self, now: float, candidates: list[_Candidate]) -> _Candidate | None:
        previous = self.last
        if previous is not None and now < previous:
            self.recent.clear()
        if previous is None or not 0 < now - previous <= _MAX_GAP_S:
            self.start = now
            self.entries.clear()
        self.last = now
        self.entries = {k: v for k, v in self.entries.items() if now - v.first <= _MAX_SPAN_S}
        visible = {}
        for c in candidates:
            d = c.det
            if d.kind not in ("person", "motorbike", "bicycle", "car", "truck", "bus", "tricycle"):
                continue
            for sign in (-1, 1):
                if sign * (d.cx - 0.5) >= -0.08:
                    visible.setdefault((d.group, sign), []).append(c)
        best = None
        for key, group in visible.items():
            seen = self.recent.get(key, -float("inf"))
            self.recent[key] = now
            if len(group) != 1 or now - self.start < 0.35:
                self.entries.pop(key, None)
                continue
            c = group[0]
            track, d = c.track, c.det
            if track.announced is not None or abs(d.cx - 0.5) < 0.09:
                self.entries.pop(key, None)
                continue
            if now - seen > 2.0 and len(track.areas) == 1:
                background = {id(v.track): v.det for v in candidates if v is not c and len(v.track.areas) >= 3}
                self.entries[key] = _Entry(now, track, [], background, now)
            entry = self.entries.get(key)
            if not entry or entry.track is not track or (entry.frames and d.kind != entry.frames[0].kind):
                self.entries.pop(key, None)
                continue
            if entry.frames:
                entry.consecutive &= entry.last == previous
                entry.shortest_gap = min(entry.shortest_gap, now - entry.last)
            entry.frames.append(d)
            entry.last = now
            if len(entry.frames) == 3:
                self.entries.pop(key, None)
                if self._incoming(entry, candidates, now - entry.first):
                    if best is None or d.score > best.det.score:
                        best = c
        return best

    def _incoming(self, entry: _Entry, candidates: list[_Candidate], dt: float) -> bool:
        """Đòi hỏi đồng thời tiến gần và dịch ngang về lối đi."""
        # Chỉ nới cửa sổ khi cả hai khoảng đều dài. Một khung rớt đơn lẻ
        # không đủ để kéo dài cửa sổ xác nhận.
        if dt < 0.07 or (dt > _SHORT_SPAN_S
                         and (not entry.consecutive or entry.shortest_gap <= _SHORT_SPAN_S / 2)):
            return False
        frames = entry.frames
        a, b, c = frames
        vehicle = c.group == "vehicle"
        cutoff = config.HAZARD_VEHICLE_MIN_SCORE if vehicle else 0.45
        if c.score < cutoff or max(a.score, b.score) < cutoff:
            return False
        if any(d.box[3] <= 0.7 or d.box[2] - d.box[0] < 0.045 for d in frames):
            return False
        if any(d.box[3] <= d.box[1] for d in frames):
            return False
        if c.box[0] <= 0.01 or c.box[2] >= 0.99:
            return False
        heights = [d.box[3] - d.box[1] for d in frames]
        feet = [d.box[3] - 0.5 for d in frames]
        widths = [d.box[2] - d.box[0] for d in frames]
        cam = self.camera
        scale = cam.height_m * cam.w / cam.h
        offsets = [abs(d.cx - 0.5) * scale / y for d, y in zip(frames, feet)]
        depth = cam.f_px * cam.height_m / (cam.h * feet[-1])
        if depth > 6.0 or offsets[-1] > 3 or offsets[-1] < config.HAZARD_LANE_HALF_M:
            return False
        lateral = (offsets[0] - offsets[-1]) / dt
        if (not vehicle and 0.45 <= lateral <= 3.0
                and (offsets[-1] - config.HAZARD_LANE_HALF_M) / lateral <= 1.4
                and self._emerging_person(entry, candidates, side=1 if c.cx > 0.5 else -1)):
            return True
        if lateral < 0.45 or lateral > 7 or abs(c.cx - 0.5) > abs(a.cx - 0.5) + 0.01:
            return False
        if not offsets[-1] - 0.10 <= offsets[1] <= offsets[0] + 0.10:
            return False
        growth = [(v[-1] / v[0] - 1) / dt for v in (feet, heights, widths)]
        rate = median(growth)
        if rate < 0.18 or growth[0] < 0.10 or growth[1] < 0.06:
            return False
        # Khi vừa bước vừa quay đầu, vật tĩnh có thể trông như đang lao tới.
        # Với chuyển động chậm, đòi thêm mốc không trượt cùng chiều.
        if depth * rate < 1.9:
            side = 1 if c.cx > 0.5 else -1
            for other in candidates:
                previous = entry.reference.get(id(other.track))
                if previous is None or previous.kind != other.det.kind:
                    continue
                # Dùng cạnh phía trong khi vật mốc bị cắt ở rìa ảnh.
                edge = 0 if previous.cx > 0.5 else 2
                if not (0.01 < previous.box[edge] < 0.99 and 0.01 < other.det.box[edge] < 0.99):
                    continue
                if side * (other.det.box[edge] - previous.box[edge]) >= 0:
                    break
            else:
                return False
        ttc = (depth - config.HAZARD_DANGER_Z_M) / (depth * rate)
        if not 0.1 < ttc <= 2.5:
            return False
        enter = (offsets[-1] - config.HAZARD_LANE_HALF_M) / lateral
        leave = (offsets[-1] + config.HAZARD_LANE_HALF_M) / lateral
        return enter <= min(1.4, ttc + 0.35) and leave >= ttc - 0.35

    def _emerging_person(self, entry: _Entry, candidates: list[_Candidate], side: int) -> bool:
        """Người vừa ra khỏi mép xe. Đo chuyển động so với xe để giảm ảnh hưởng quay đầu."""
        a, b, c = entry.frames
        if c.kind != "person" or not all(side * (p.cx - 0.5) > 0 for p in entry.frames):
            return False
        height = median(p.box[3] - p.box[1] for p in entry.frames)
        width = median(p.box[2] - p.box[0] for p in entry.frames)
        if height < 0.32 or not 2.4 * width < height < 6 * width:
            return False
        if c.box[3] < a.box[3] - 0.025 or c.box[2] - c.box[0] < 0.90 * width:
            return False
        if side * (c.cx - a.cx) > -0.05 * width or abs(b.cx - (a.cx + c.cx) / 2) > 0.35 * width:
            return False
        edge = 0 if side > 0 else 2
        for other in candidates:
            prev = entry.reference.get(id(other.track))
            car = other.det
            if prev is None or prev.kind != car.kind or car.kind not in ("car", "truck", "bus"):
                continue
            if min(prev.score, car.score) < config.HAZARD_VEHICLE_MIN_SCORE or car.box[3] < c.box[3] - 0.05:
                continue
            if not all(0.01 < d.box[edge] < 0.99 and side * (d.cx - p.cx) > 0
                       and d.box[1] < p.box[3] - height / 2 for d, p in ((prev, a), (car, c))):
                continue
            start = side * (prev.box[edge] - a.cx) / width
            end = side * (car.box[edge] - c.cx) / width
            if -0.5 <= start <= 1.0 and 0.15 <= end <= 1.5 and end - start > 0.15:
                return True
        return False

    @staticmethod
    def emit(candidate: _Candidate | None, now: float) -> hazard.Hazard | None:
        if candidate is None or config.HAZARD_MIN_LEVEL > 2:
            return None
        track, det = candidate.track, candidate.det
        if track.announced is not None:
            return None
        heading = "left" if det.cx < 0.5 else "right"
        track.announced = (heading, 2, det.area, now)
        return hazard.Hazard(2, heading, det.kind)
