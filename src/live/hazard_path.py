"""Ước lượng lúc vật và người đeo cùng chiếm một phần lối đi, từ hộp và thời gian."""

import math
from collections import deque
from statistics import median
from typing import NamedTuple

import config
from live import hazard_geom
from live.ego_motion import Ego
from live.hazard_motion import Motion


class CameraTurn:
    """Độ lệch ngắn hạn so với hướng nhìn trung bình, theo bề rộng ảnh.

    Không có IMU để biết hướng đi tuyệt đối. Dùng độ trượt của nền qua
    hai khung để ghép vật, và bỏ dần phần bù khi người đeo đã đổi hướng.
    """

    def __init__(self) -> None:
        self.last = None
        self.recent = deque(maxlen=10)
        self.confidence = deque(maxlen=3)
        self.supported = False
        self.baseline = deque(maxlen=96)
        self.travel = 0.0
        self.until = -math.inf
        self.offset = 0.0

    def update(self, t: float, ego: Ego | None) -> float:
        last, self.last = self.last, t
        if last is None or not 0 < t - last <= 0.35:
            self.offset = 0.0
            self.supported = False
            self.recent.clear()
            self.confidence.clear()
            self.travel = 0.0
            self.baseline.clear()
            self.until = -math.inf
            return 0.0
        valid = ego is not None and ego.reliable
        shift = ego.shift_x if valid else 0.0
        if not math.isfinite(shift) or abs(shift) > 0.25:
            shift, valid = 0.0, False
        # Một phép đo trượt đơn lẻ có thể chỉ là nhiễu do bước chân.
        self.confidence.append((t, valid))
        self.recent.append((t, shift, valid))
        while self.recent and t - self.recent[0][0] > 0.34:
            self.recent.popleft()
        net = sum(dx for _, dx, _ in self.recent)
        self.travel += shift
        self.baseline.append((t, self.travel))
        while t - self.baseline[0][0] > 3.0:
            self.baseline.popleft()
        turning = abs(net) > 0.052 and abs(net) > 0.75 * sum(abs(dx) for _, dx, _ in self.recent)
        # Ba cặp liên tiếp có thể dài hơn cửa sổ tính góc quay khi khung đến thưa.
        self.supported = valid and (sum(ok for _, _, ok in self.recent) >= 3
                                    or (len(self.confidence) == 3 and t - self.confidence[0][0] <= 0.65
                                        and all(ok for _, ok in self.confidence)))
        if turning and sum(dx * net > 0 and abs(dx) > 0.005 for _, dx, _ in self.recent) >= 2:
            self.until = t + 0.65
        if t > self.until:
            self.offset *= math.exp(-(t - last) / 0.30)
            return 0.0
        average = sum(u for _, u in self.baseline) / len(self.baseline)
        # Dùng hướng ban đầu cho tới khi có đủ thời gian lấy trung bình.
        fraction = min(1.0, max(0.0, (t - self.baseline[0][0] - 1.0) / 1.6))
        self.offset = max(-0.20, min(0.20, self.travel - fraction * average))
        return shift


class Projection(NamedTuple):
    seconds: float = math.inf  # Thời điểm đầu tiên có thể vào vùng gần, tính từ hiện tại.
    lateral: float = 0.0
    outside: bool = False


UNKNOWN = Projection()


def intersection(x: float, z: float, vx: float, closing: float, lane: float) -> float:
    """Giao của hai khoảng thời gian |X| <= lane và 0 < Z <= ngưỡng gần."""
    danger = config.HAZARD_DANGER_Z_M
    if z <= 0 or (closing <= 0 and z > danger):
        return math.inf
    start = max(0.0, (z - danger) / closing) if closing > 0 else 0.0
    end = min(config.HAZARD_HORIZON_S, z / closing) if closing > 0 else config.HAZARD_HORIZON_S
    if closing < 0:
        end = min(end, (danger - z) / -closing)
    if abs(vx) < 1e-5:
        return start if abs(x) <= lane and start <= end else math.inf
    enter, leave = sorted(((-lane - x) / vx, (lane - x) / vx))
    start = max(start, enter)
    return start if start <= min(end, leave) else math.inf


def project(motion: Motion, cam: hazard_geom.Camera, stabilized: bool) -> Projection:
    """Dùng vận tốc tương đối, kể cả khi chỉ có người đeo di chuyển."""
    kind, samples = motion.kind, motion.samples
    size = hazard_geom.CLASS_WIDTH_M.get(kind)
    if not size or kind in ("traffic_light", "stop_sign") or len(samples) < 6:
        return UNKNOWN
    end = samples[-1]
    if end.t - samples[-2].t > 0.23 or end.t - samples[0].t < 0.45:
        return UNKNOWN
    rows = []
    for r in reversed(samples):
        if end.t - r.t > 1.20 or (rows and rows[-1].t - r.t > 0.35):
            break
        rows.append(r)
    rows.reverse()
    if len(rows) < 6 or rows[-1].t - rows[0].t < 0.45 or end.bottom < 0.54:
        return UNKNOWN
    n = min(6, len(rows) // 3)
    first, middle, last = rows[:n], rows[n:-n], rows[-n:]
    at, bt = median(r.t for r in first), median(r.t for r in last)
    dt = bt - at
    if dt < 0.30:
        return UNKNOWN
    # X tính theo bề rộng gần như không đổi khi chỉ tiến thẳng. Dùng trung
    # vị theo cụm để hạn chế nhiễu ở hai đầu, nhất là khi chân ra khỏi ảnh.
    xa, xm, xb = (median(r.offset for r in part) * size for part in (first, middle, last))
    vx = (xb - xa) / dt
    lane = config.HAZARD_LANE_HALF_M
    # Lối tối thiểu theo cấu hình. Vật rộng có thể chạm vai dù tâm
    # ở ngoài lối, cộng 18 cm mỗi bên vào nửa bề rộng ước tính.
    side = max(lane, size / 2 + 0.18)
    if (
        xa * xb > 0
        and xm * xb > 0
        and end.offset * xb > 0
        and min(abs(xa), abs(xm), abs(xb)) > side + 0.10
        and abs(xb) >= abs(xa) - 0.10
        and abs(end.offset * size) > side
    ):
        return Projection(outside=True)
    if abs(xb) > 2.5 or abs(xm - (xa + xb) / 2) > 0.36 or abs(vx) > 4.5:
        return UNKNOWN
    wa, wm, wb = (median(r.width for r in part) for part in (first, middle, last))
    scale = size * cam.f_px / cam.w
    zb = scale / wb
    speed = (scale / wa - zb) / dt
    person = kind == "person"
    bike = kind in ("motorbike", "bicycle")
    crossing = (
        xa * vx < 0
        and abs(xa) > lane
        and abs(xb) < abs(xa) - 0.28
        and 0.45 < abs(vx) < 3.5
        and abs(xm) < abs(xa) - 0.08
        and abs(xb) < abs(xm) - 0.08
    )
    # So cả chiều cao, chiều rộng và đáy hộp khi vật băng ngang.
    # Tránh nhầm một vật bên lề với người sẽ đi qua trước mặt.
    if crossing and person and stabilized and abs(xb) < 1.7 and abs(xa) - abs(xb) > 0.58 and dt > 0.53:
        projected = _crossing_person(cam, first, last, dt, size, side)
        if projected.seconds < math.inf:
            return projected
    # Một vật rời xa ở rìa ảnh đôi khi lọt vào dải giữa khi người đeo quay đầu.
    if (
        person
        and dt > 0.6
        and wb < 0.92 * wa
        and abs(xb) > 0.7 * side
        and median(r.height for r in last) <= median(r.height for r in first)
    ):
        return Projection(outside=True)
    # Vật cắt ngang ngay trước mặt có thể giữ nguyên kích thước.
    if (
        crossing
        and zb <= config.HAZARD_DANGER_Z_M
        and abs(xb) > side
        and end.bottom >= 0.95
        and 0.93 < wb / wa < 1.12
        and abs(vx) > 0.75
        and dt >= 0.4
    ):
        enter = intersection(xb, zb, vx, 0.0, side)
        if enter <= 1.0:
            return Projection(enter, xb)
    # Xe có thể vừa lạng vào lối. Phần đầu lịch sử giúp đo tốc độ
    # tiến, còn vài khung mới nhất cho biết tốc độ đổi hướng.
    if (
        bike
        and dt >= 0.55
        and abs(xa) > 1.5 * lane
        and abs(xm) > lane
        and xa * xm > 0
        and xm * xb > 0
        and abs(xb) < abs(xm) - 0.20
        and abs(xa) - abs(xb) > 0.35
        and abs(xb) < 2.5 * lane
        and 3.0 <= speed <= 10
        and zb < 12
        and wb >= 1.25 * wa
        and median(r.height for r in last) > 1.22 * median(r.height for r in first)
    ):
        turn = (end.offset * size - xm) / (end.t - median(r.t for r in middle))
        if (
            xb * turn < 0
            and abs(turn) > 0.7
            and abs(end.offset * size) < abs(xb) - 0.06
            and (zb - config.HAZARD_DANGER_Z_M) / speed <= 2.6
        ):
            # Xét khả năng xe giữ hướng thẳng sau khi lạng vào lối.
            enter = max(0.0, (abs(end.offset * size) - side) / abs(turn))
            depth_t = max(0.0, (zb - config.HAZARD_DANGER_Z_M) / speed - (end.t - bt))
            if enter < min(1.0, depth_t + 0.2) and abs(end.offset * size + turn * min(0.7, depth_t)) <= side:
                return Projection(max(enter, depth_t), end.offset * size)
    if wb < 1.09 * wa or wm < 0.97 * wa or wb < 0.98 * wm or speed < 0.45:
        return UNKNOWN
    if end.width < 0.8 * wb or end.width > 1.35 * wb or abs(end.offset * size - xb) > 0.50:
        return UNKNOWN
    # Kiểm tra chéo bằng chiều cao khi còn thấy trọn vật.
    complete = end.bottom < 0.985 and end.bottom - end.height > 0.01 and kind not in hazard_geom.NO_HEIGHT_KINDS
    if complete:
        ha, hm, hb = (median(r.height for r in part) for part in (first, middle, last))
        if hb < 1.09 * ha or hm < 0.98 * ha or hb < 0.97 * hm:
            return UNKNOWN
        size_h = hazard_geom.CLASS_HEIGHT_M[kind] * cam.f_px / cam.h
        zh = size_h / hb
        if not 0.55 < zh / zb < 1.60:
            return UNKNOWN
        vh = (size_h / ha - zh) / dt
        if min(vh, speed) < 0.38 * max(vh, speed):
            return UNKNOWN
        speed = 0.65 * vh + 0.35 * speed
        zb = 0.65 * zh + 0.35 * zb
    elif min(wm / wa, wb / wm) < 1.04 or wb < 1.20 * wa:
        return UNKNOWN
    # Dời ước lượng từ trung điểm cụm cuối tới khung hiện tại.
    z = zb - (end.t - bt) * speed
    x = xb + (end.t - bt) * vx
    if abs(x) < lane and not crossing and abs(vx) < 0.28:
        vx = 0.0
    t = intersection(x, z, vx, speed, side)
    if not math.isfinite(t) or t > config.HAZARD_TTE_L2_S or z > 13 or speed > 12:
        return UNKNOWN
    # Vật thấp có thể biến mất qua đáy ảnh sớm hơn người hoặc xe.
    limited = person or bike or kind in ("pole", "bench")
    near_limit = config.HAZARD_DANGER_Z_M + (0.38 if limited else 0.90)
    width_limit = config.HAZARD_DANGER_Z_M + (0.60 if limited else 0.95)

    if crossing:
        u0, um, u1 = (median(r.offset * r.width for r in part) for part in (first, middle, last))
        if (
            not (person or bike)
            or z > 5.5
            or not complete
            or dt < 0.45
            or t > 2.2
            or abs(vx) < 0.7
            or abs(xb) > 1.6
            or abs(u0) - abs(u1) < 0.085
            or not stabilized
            and (abs(xb) > side + 0.2 or abs(u0) - abs(u1) < 0.14)
            or abs(um) >= abs(u0) - 0.012
            or abs(u1) >= abs(um) - 0.012
            or abs(xa) - abs(xb) < 0.47
        ):
            return UNKNOWN
    elif z > near_limit:
        # Chỉ ngoại suy xa nếu nhiều khung xác nhận đang tiến nhanh.
        if (
            not complete
            or dt < 0.58
            or t > 2.5
            or speed < (2.1 if person else 2.6)
            or z > (8 if person else 12 if bike else 6)
            or (person and vh < 2.1)
            or min(hm / ha, hb / hm) < 1.04
            or min(wm / wa, wb / wm) < 1.03
            or wb / wa < 1.16
            or hb / ha < 1.17
            or max(abs(xa), abs(xm), abs(xb)) > side
            or abs(xb) > abs(xa) + 0.12
            or abs(xb) > 0.85 * side
            or max(xa, xm, xb) - min(xa, xm, xb) > 0.50
        ):
            return UNKNOWN
        # Với vận tốc đều, độ sâu giảm gần tuyến tính. Nhún theo bước chân
        # có thể làm sai cả hai kích thước ở hai đầu cửa sổ đo.
        if person:
            if not _steady_approach(rows, size_h, vh, bt, zh, hb - ha, n):
                return UNKNOWN
            if not stabilized:
                # Quay đầu có thể làm người đi bên cạnh trông như nằm giữa lối.
                if any(abs(median(r.offset * size for r in part)) > side for part in (list(samples)[:4], last)):
                    return UNKNOWN
                if max(xa, xm, xb) - min(xa, xm, xb) > 0.36 or dt < 0.78:
                    return UNKNOWN
    elif (
        end.bottom < 0.92
        or abs(xb) > side
        or abs(xb) > abs(xa) + 0.22
        or scale / wb > width_limit
        or kind in ("pole", "bench")
        and (abs(vx) > 0.3 or speed > 2.1 or scale / wb > config.HAZARD_DANGER_Z_M + 0.35)
    ):
        return UNKNOWN
    if not stabilized and person and not complete and abs(xb) > 0.75 * side:
        return UNKNOWN
    return Projection(t, x)


def _crossing_person(cam: hazard_geom.Camera, first, last, dt: float, size: float, lane: float) -> Projection:
    def position(part):
        foot = median(r.bottom for r in part) - 0.5
        width = median(r.width for r in part)
        height = median(r.height for r in part)
        center = median(r.offset * r.width for r in part)
        ground = cam.height_m * cam.f_px / cam.h / max(0.05, foot)
        body = hazard_geom.CLASS_HEIGHT_M["person"] * cam.f_px / cam.h / height
        depth = median((ground, body, size * cam.f_px / cam.w / width))
        return center, depth, center * cam.w / cam.f_px * depth

    u0, z0, x0 = position(first)
    u, z, x = position(last)
    if (
        not config.HAZARD_DANGER_Z_M + 0.2 < z <= 5.5
        or u0 * u <= 0
        or abs(u0) - abs(u) < 0.08
        or abs(x0) - abs(x) < 0.50
    ):
        return UNKNOWN
    vx, closing = (x - x0) / dt, (z0 - z) / dt
    if not 0.65 < abs(vx) < 2.8 or not 0.65 < closing < 3:
        return UNKNOWN
    delay = last[-1].t - median(r.t for r in last)
    x += vx * delay
    z -= closing * delay
    t = intersection(x, z, vx, closing, lane)
    if t <= 2.35:
        return Projection(t, x)
    return UNKNOWN


def _steady_approach(rows, size_h, vh, bt, zh, growth, n) -> bool:
    fit = [size_h / r.height + vh * (r.t - bt) for r in rows]
    if median(abs(v - zh) for v in fit) > 0.045 * zh:
        return False
    # So tốc độ hai cụm với hệ số góc trên cả đoạn. Không để vài
    # khung đúng đỉnh nhún biến bước đi chậm thành chạy tới.
    mean_time = sum(r.t for r in rows) / len(rows)
    slope = sum((mean_time - r.t) * size_h / r.height for r in rows) / sum((r.t - mean_time) ** 2 for r in rows)
    if slope < 2.0 or abs(slope - vh) > 0.25 * vh:
        return False
    # Khi thấy cả bàn chân, đáy hộp phải hạ xuống khi người tiến lại.
    visible = [r for r in rows if r.bottom < 0.985]
    if len(visible) >= 8:
        foot = median(r.bottom for r in visible[-n:]) - median(r.bottom for r in visible[:n])
        if foot < 0.60 * growth:
            return False
    if abs(size_h / rows[-1].height - zh) > 0.30 * zh:
        return False
    return True
