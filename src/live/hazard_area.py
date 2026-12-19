"""Luật diện tích v2: theo từng vật, giữ lịch sử ngắn để đo tăng kích thước."""

import statistics
import time
from collections import deque
from dataclasses import dataclass, field, replace

import config
from live import hazard, hazard_geom
from live.hazard_entry import SuddenAlerts
from live.hazard_motion import Motion
from live.hazard_path import CameraTurn, project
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
    approach: deque[tuple[float, float, float, float]] = field(default_factory=lambda: deque(maxlen=64))
    kind: str = ""
    projected_at: float = -float("inf")
    motion: Motion = field(default_factory=Motion)
    heavy_labels: deque[str] = field(default_factory=lambda: deque(maxlen=5))
    # Kiểm nhãn bằng Gemma (live/hazard_label.py). `name`: tên được phép nêu; `physical`: (lớp, nhóm) dùng cho luật mức.
    yolo: str = ""
    name: str | None = None
    physical: tuple[str, str] | None = None
    empty_area: float = 0.0
    empty_until: float = -float("inf")
    asking: bool = False
    asked: float = -float("inf")
    wait_until: float = -float("inf")

    def accept(self, name: str, kind: str, group: str) -> None:
        """Đổi lớp mà giữ nguyên lịch sử chuyển động: vật vẫn là vật đó, chỉ tên khác."""
        self.name, self.physical = name, (kind, group)
        self.kind = self.motion.kind = kind


@dataclass
class _Candidate:
    track: _Track
    det: hazard.Detection
    closing: bool
    growing: bool
    confirmed: bool = False
    seconds: float = float("inf")
    view: hazard.Detection | None = None
    empty: bool = False


@dataclass
class AreaFrame(hazard.Hazard):
    t: float = 0.0
    candidates: list[_Candidate] = field(default_factory=list, repr=False, compare=False)
    # Tên để nói/hiện của từng hộp khi bật kiểm nhãn; None = hộp trống (sàn, tường), không hiện.
    names: list[str | None] | None = field(default=None, repr=False, compare=False)

    def name_of(self, track: _Track, det: hazard.Detection) -> str:
        return det.kind if self.names is None else track.name or "object"


def _fills_view(det: hazard.Detection) -> bool:
    x0, y0, x1, y1 = det.box
    return (x0 <= 0.02) + (y0 <= 0.02) + (x1 >= 0.98) + (y1 >= 0.98) >= 3


def _direction(cx: float, previous: str) -> str:
    lower = 1 / 3 + (_DIRECTION_MARGIN if previous == "left" else -_DIRECTION_MARGIN)
    upper = 2 / 3 + (-_DIRECTION_MARGIN if previous == "right" else _DIRECTION_MARGIN)
    if cx < lower:
        return "left"
    if cx > upper:
        return "right"
    return "center"


def _consistent_expansion(history: deque[tuple[float, float, float, float]]) -> bool:
    """Khi đáy hộp bị cắt, chỉ tin độ rộng nếu nhiều mẫu cùng cho thấy đang tới gần.

    Ở tốc độ tương đối gần đều, nghịch đảo bề rộng giảm gần tuyến tính. Dùng
    sai số tương đối để không phụ thuộc độ phân giải hay kích thước vật.
    """
    if len(history) < 6 or history[-1][0] - history[0][0] < 0.65:
        return False
    first = statistics.median(1 / history[i][1] for i in (0, 1, 2))
    last = statistics.median(1 / history[i][1] for i in (-3, -2, -1))
    t0 = history[1][0]
    slope = (last - first) / (history[-2][0] - t0)
    errors = [abs((first + slope * (t - t0)) * w - 1) for t, w, _, _ in history]
    return statistics.median(errors) < 0.04 and max(errors[-3:]) < 0.08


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


def _leaving_path(track: _Track) -> bool:
    """Cả hai cụm quan sát đều nằm ngoài cùng một mép lối, chưa dịch vào trong."""
    rows = track.motion.samples
    if len(rows) < 6 or rows[-1].t - rows[0].t < 0.35:
        return False
    size = hazard_geom.CLASS_WIDTH_M["person"]
    lane = config.HAZARD_LANE_HALF_M
    last = list(rows)[-6:]
    previous, current = (statistics.median(r.offset for r in part) * size for part in (last[:3], last[3:]))
    # Khi bề rộng thay đổi, chỉ so tâm có thể bỏ qua người sắp lấn
    # vào lối. Xét cả cạnh trong, sát trục nhìn nhất, ở hai đoạn.
    def inside_edge(part):
        return statistics.median((abs(r.offset) - 0.5) * r.width for r in part)

    return (previous * current > 0 and min(abs(previous), abs(current)) > lane
            and abs(rows[-1].offset * size) > lane
            and inside_edge(last[3:]) >= inside_edge(last[:3]))


def _isolated_jump(track: _Track, det: hazard.Detection) -> bool:
    """Một hộp người vừa vượt ngưỡng nhưng các khung trước không hề tiến gần."""
    rows = track.motion.samples
    if len(rows) < 6 or det.area >= 0.10 or rows[-1].t - rows[-2].t > 0.2:
        return False
    history = list(rows)[:-1]
    if history[-1].t - history[0].t < 0.3:
        return False
    recent = history[-3:]
    w = statistics.median(r.width for r in recent)
    if (w > statistics.median(r.width for r in history[:3]) * 1.10
            or statistics.median(r.height for r in recent) > statistics.median(r.height for r in history[:3]) * 1.06
            or statistics.median(r.width * r.height for r in recent)
            > statistics.median(r.width * r.height for r in history[:3]) * 1.12):
        return False
    return (max(r.width * r.height for r in recent) <= 0.08
            and statistics.median(r.width * r.height for r in recent) < 0.90 * det.area)


class AreaTracker:
    def __init__(self) -> None:
        self._tracks: list[_Track] = []
        self._early = config.HAZARD_EARLY_WARNING
        self._camera = hazard_geom.Camera.default()
        self._turn = CameraTurn()
        self.verify_labels = False
        self.label_wait_s = 0.0

    def _approaching(self, track: _Track, det: hazard.Detection, now: float) -> bool:
        """Chỉ báo sớm khi bề rộng và đáy hộp đều tiến tới, tâm còn nằm trong lối.

        Hai nhóm mẫu cách nhau theo giây, không phụ thuộc nhịp gửi khung. Không
        dùng một hộp đơn lẻ để khẳng định khoảng cách hay ghi đè mức khẩn cấp.
        """
        history = track.approach
        if track.kind != det.kind or now - track.seen > 0.35:
            history.clear()
        track.kind = det.kind
        x0, _, x1, bottom = det.box
        if (not 0.32 <= det.cx <= 0.68 or not 0.6 < bottom <= 1
                or not 0.01 < x0 < x1 < 0.99 or det.kind in ("traffic_light", "stop_sign")):
            history.clear()
            return False
        if history and history[-1][0] >= now:
            return False
        while history and now - history[0][0] > _WINDOW_S + 1e-9:
            history.popleft()
        history.append((now, x1 - x0, bottom, det.cx))
        if len(history) < 5 or now - history[0][0] < 0.5 or bottom < 0.65:
            return False
        # Dùng trung vị để một khung rung không tạo ra vận tốc lớn giả.
        first = [history[i] for i in (0, 1, 2)]
        last = [history[i] for i in (-3, -2, -1)]
        dt = last[1][0] - first[1][0]
        if dt < 0.28:
            return False
        width, foot, center = (statistics.median(row[i] for row in last) for i in (1, 2, 3))
        old_width, old_foot, old_center = (statistics.median(row[i] for row in first) for i in (1, 2, 3))
        if abs(center - old_center) > 0.05 * dt:
            return False
        cam = self._camera
        # Chặn tình huống quay đầu về phía xe đỗ hoặc người lướt qua. Một tâm
        # trùng trục nhìn trong chốc lát không chứng minh vật đang trong lối.
        lateral_scale = cam.height_m * cam.w / cam.h
        offsets = [(x - 0.5) * lateral_scale / (y - 0.5) for _, _, y, x in history]
        if (abs(statistics.median(offsets)) > config.HAZARD_LANE_HALF_M * 0.75
                or max(offsets) - min(offsets) > config.HAZARD_LANE_HALF_M):
            return False
        # Cả cột và ghế cũng có thể đổi kích thước khi quay đầu. Hai đầu
        # cửa sổ gần nhau chưa loại trừ việc camera quét ngang rồi quay về.
        centers = [sample[3] for sample in history]
        if max(centers) - min(centers) > 0.04:
            return False
        # Cột có thể bị cắt cả hai đầu, còn ghế băng thấp dần khuất
        # dưới ảnh dù vẫn tiến gần. Đáy hộp lúc này không cho biết độ sâu.
        pole = det.kind == "pole" and det.box[1] <= 0.08
        bench = det.kind == "bench" and det.box[1] >= 0.88 and det.box[3] >= 0.98
        if (pole or bench) and foot >= 0.98 and width > old_width * (1 + 0.25 * dt):
            apparent_z = hazard_geom.CLASS_WIDTH_M[det.kind] * cam.f_px / (width * cam.w)
            # Ghế rời khung sớm hơn cột. Cần còn đủ thời gian xác nhận nhiều khung.
            if (apparent_z < config.HAZARD_DANGER_Z_M + (0.80 if bench else 0.55)
                    and _consistent_expansion(history)):
                return True
        growth = min(width / old_width, (foot - 0.5) / (old_foot - 0.5)) - 1
        if growth < 0.17 * dt:
            return False
        distance = cam.height_m * cam.f_px / ((foot - 0.5) * cam.h)
        if distance > 12:
            return False
        speed = distance * growth / dt
        if self._early in ("fast", "adaptive"):
            if det.group == "static" or speed < 2.1 or distance < 4.0:
                return False
            if now - history[0][0] < 0.75 or max(map(abs, offsets)) > config.HAZARD_LANE_HALF_M:
                return False
            # Ảnh rung mạnh có thể bị tách thành hai track xen kẽ. Không
            # ngoại suy từ một nửa chuỗi khi còn một hộp cạnh tranh cùng trục.
            if any(other is not track and other.kind == det.kind and now - other.seen < 0.35
                   and abs((other.box[0] + other.box[2]) / 2 - center) < width * 0.5
                   for other in self._tracks):
                return False
            # Tránh hai đầu cửa sổ đánh lừa khi đầu quay qua rồi quay về,
            # hoặc đáy hộp nhấp nhô theo bước chân. Luật gần vẫn chạy độc lập.
            lowest_edge = 0.0
            for _, _, y, _ in history:
                if lowest_edge - y > 0.025:
                    return False
                lowest_edge = max(lowest_edge, y)
        return (distance - config.HAZARD_DANGER_Z_M) <= speed * 2.4

    def assess(self, detections: list[hazard.Detection], t: float | None = None, ego=None) -> AreaFrame:
        now = time.monotonic() if t is None else t
        self._tracks = [tr for tr in self._tracks if 0 <= now - tr.seen < _FORGET_S]
        shift = self._turn.update(now, ego) if self._early == "adaptive" else 0.0
        yaw = self._turn.offset
        if shift:
            # Dời cả hộp đang mất dấu, để hai khung quay liên tiếp cộng dồn
            # đúng độ trượt khi detector nhận lại vật.
            for tr in self._tracks:
                a, b, c, d = tr.box
                tr.box = (a + shift, b, c + shift, d)
        matched = {
            di: self._tracks[ti]
            for ti, di in match_iou(self._tracks, detections)
        }
        result = AreaFrame(0, levels=[0] * len(detections), t=now, names=[] if self.verify_labels else None)
        for i, det in enumerate(detections):
            track = matched.get(i)
            if track is None:
                track = _Track(det.group, det.box, now, hazard.direction(det.cx), since=now,
                               wait_until=now + self.label_wait_s)
                self._tracks.append(track)
            elif now - track.seen > 0.4:
                track.areas.clear()
                track.since = now
            track.yolo = det.kind
            if track.physical is not None and track.physical != (det.kind, det.group):
                det = replace(det, kind=track.physical[0], group=track.physical[1])
            if self._early == "adaptive":
                # Xe tải và xe buýt dễ đổi nhãn qua lại khi bị cắt một phần.
                # Giữ nhãn đa số trong một đoạn liên tục, vẫn dùng hộp và điểm mới.
                if now - track.seen > 0.35 or det.kind not in ("truck", "bus"):
                    track.heavy_labels.clear()
                if det.kind in ("truck", "bus"):
                    track.heavy_labels.append(det.kind)
                    other = "truck" if det.kind == "bus" else "bus"
                    if track.heavy_labels.count(other) >= 3:
                        det = replace(det, kind=other)
            view = det
            if abs(yaw) > 0.01:
                a, b, c, d = det.box
                view = replace(det, box=(a - yaw, b, c - yaw, d))
            heading = _direction(view.cx, track.direction)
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
            if self._early != "off" and self._approaching(track, view, now) and score_ok:
                level = max(level, 2)
            confirmed = False
            seconds = float("inf")
            if self._early == "adaptive":
                crowded = (det.group == "vehicle" and any(
                    other is not track and other.kind == det.kind and now - other.seen < 0.35
                    for other in self._tracks
                ))
                repeated = (track.motion.kind == view.kind and track.seen == track.projected_at
                            and 0 < now - track.projected_at <= 0.23)
                approaching, outside = track.motion.update(view, now, self._camera, crowded)
                fresh = track.motion.samples and track.motion.samples[-1].t == now and now > track.seen
                path = project(track.motion, self._camera, self._turn.supported) if score_ok and fresh else None
                hazard_expected = (path is not None and not crowded and path.seconds < float("inf")
                                   and path.seconds <= config.HAZARD_TTE_L2_S)
                if hazard_expected:
                    track.projected_at = now
                if hazard_expected and repeated:
                    seconds = path.seconds
                    level = max(level, 2)
                    confirmed = True
                    if track.announced is None and abs(path.lateral) > config.HAZARD_LANE_HALF_M:
                        heading = "right" if path.lateral > 0 else "left"
                elif outside or (path and path.outside and level < 3 and not approaching):
                    # Không trì hoãn xe lớn đang áp sát mép lối đi.
                    if level == 3 and det.kind in ("truck", "bus") and det.box[0] < 0.55 and det.box[2] > 0.45:
                        heading = "left" if det.cx < 0.5 else "right"
                    else:
                        level = min(level, 1)
                elif approaching and score_ok:
                    level = max(level, 2)
                    confirmed = True
                    if det.group == "vehicle" and track.announced is None:
                        heading = track.motion.incoming_side() or heading
                elif level == 2 and det.kind == "person" and _leaving_path(track):
                    level = 1
                elif level == 3 and det.kind == "person" and _isolated_jump(track, det):
                    # Dùng thời gian xác nhận mức 2 sẵn có khi chỉ một khung bị phình.
                    level = 2
                # Một hộp ngang gần hết ảnh có thể gộp nhiều vật. Chỉ bỏ
                # cảnh báo trùng khi đang có hộp người rõ hơn cùng vị trí.
                if (det.kind == "person" and det.score < 0.5 and det.box[2] - det.box[0] > 0.70
                        and det.box[2] - det.box[0] > 3 * (det.box[3] - det.box[1])
                        and any(d.kind == "person" and d.score > 0.75 and det.box[0] < d.cx < det.box[2]
                                and d.box[1] < det.box[1] and d.box[3] > det.box[3] for d in detections)):
                    level = 0
            # Gemma thấy chỗ này chỉ có sàn/tường. Hộp lớn lên rõ rệt thì không tin kết luận cũ nữa.
            empty = now < track.empty_until and det.area <= track.empty_area * 1.5 and not closing
            if empty:
                level = 0
            if (level, heading) != (track.level, track.direction):
                track.since = now
            track.box, track.seen, track.direction, track.level = det.box, now, heading, level
            result.levels[i] = level
            result.candidates.append(_Candidate(track, det, closing, growing, confirmed, seconds, view, empty))
            if result.names is not None:
                result.names.append(None if empty else result.name_of(track, det))
            if level > result.level:
                result.level, result.dir, result.kind = level, heading, result.name_of(track, det)
        return result


def _rider_duplicate(candidate: _Candidate, frame: AreaFrame) -> bool:
    """Tránh bíp kép khi YOLO tách người lái và xe hai bánh thành hai hộp."""
    if candidate.det.kind not in ("person", "bicycle", "motorbike"):
        return False
    for other in frame.candidates:
        heard = other.track.announced
        if not heard or heard[1] < 2 or frame.t - heard[3] >= 0.9:
            continue
        rider, bike = candidate.det, other.det
        if bike.kind == "person":
            rider, bike = bike, rider
        if rider.kind != "person" or bike.kind not in ("bicycle", "motorbike"):
            continue
        x0, y0, x1, y1 = rider.box
        a, b, c, d = bike.box
        # Cùng trục, thân người nằm trên xe và chồng lên phần trên của xe.
        if (y0 < b < y1 <= d + 0.04 and y1 - b >= 0.20 * (d - b)
                and abs(rider.cx - bike.cx) < 0.25 * min(x1 - x0, c - a)):
            return True
    return False


class AreaAlerts:
    """Xác nhận và ghi nhận bíp trên từng track, chỉ phát một bíp mỗi khung."""

    def __init__(self) -> None:
        self._last_l1 = -float("inf")
        self._adaptive = config.HAZARD_EARLY_WARNING == "adaptive"
        self._entry = SuddenAlerts() if self._adaptive else None

    def decide(self, result: hazard.Hazard) -> hazard.Hazard | None:
        if not isinstance(result, AreaFrame):
            return None
        now = result.t
        entry = None
        if self._entry:
            corrected = [replace(c, det=c.view) if c.view is not None and c.view is not c.det else c
                         for c in result.candidates if not c.empty]
            entry = self._entry.update(now, corrected)
        # Giữ quyền ưu tiên của báo khẩn. Cùng mức thì chọn vật sắp
        # vào lối trước, chỉ dùng điểm bộ dò khi thời điểm bằng nhau.
        def priority(c: _Candidate):
            return c.track.level, -c.seconds, c.det.score

        for candidate in sorted(result.candidates, key=priority, reverse=True):
            track, det = candidate.track, candidate.det
            if entry and track.level < 2 and config.HAZARD_MIN_LEVEL <= 2:
                break
            if track.level < max(1, config.HAZARD_MIN_LEVEL):
                break
            # Nhánh nhiều khung đã xác nhận chuyển động, không chờ lần thứ hai.
            if (not candidate.confirmed and track.level < 3
                    and now - track.since + 1e-9 < 0.8 * config.HAZARD_CONFIRM_MS / 1000):
                continue
            # Hộp trùm gần hết khung mà không tiến gần (sàn nhà bị gọi là "car"): chờ Gemma tối đa 0,8 s. Chỉ chờ
            # với hộp kiểu này: mô phỏng 5 và 15 fps trùng từng ca với khi không chờ; chờ mọi vật mới thì hụt 1-2 ca xe máy lao ra.
            if (now < track.wait_until and _fills_view(det)
                    and not (candidate.confirmed or candidate.closing or candidate.growing)):
                continue
            if track.level == 1 and now - self._last_l1 < config.HAZARD_LEVEL1_GAP_S:
                continue
            if track.announced is not None:
                heading, level, area, sent = track.announced
                if self._adaptive and track.level == 2 and level >= 2 and not candidate.confirmed:
                    if level == 3 and now - sent < config.HAZARD_REPEAT_S:
                        continue
                    if det.area <= area and not (candidate.growing or candidate.closing):
                        continue
                if (self._adaptive and track.level == 2 and level >= 2 and heading == "center"
                        and track.direction != "center" and det.area <= area and not candidate.closing):
                    continue  # Đã báo chính giữa, vật chuyển sang bên và không lớn thêm.
                escalated = track.level > level and (candidate.closing or candidate.growing)
                repeat = (
                    track.level >= 2 and now - sent >= config.HAZARD_REPEAT_S
                    and candidate.growing and det.area > area * _GROWTH
                )
                if heading == track.direction and not (escalated or repeat):
                    continue
                if (self._adaptive and not escalated and now - sent < config.HAZARD_REPEAT_S
                        and (now - track.since < 0.25 or now - sent < 0.85)):
                    continue  # tránh lặp khi tâm hộp lắc qua biên trái/giữa/phải
            if self._adaptive and track.level == 2 and _rider_duplicate(candidate, result):
                continue
            track.announced = (track.direction, track.level, det.area, now)
            if track.level == 1:
                self._last_l1 = now
            return hazard.Hazard(track.level, track.direction, result.name_of(track, det))
        alert = self._entry.emit(entry, now) if self._entry else None
        if alert is not None and entry is not None:
            alert.kind = result.name_of(entry.track, entry.det)
        return alert
