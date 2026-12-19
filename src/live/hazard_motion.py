"""Ước lượng xu hướng tiến gần từ các hộp của một vật, không cần biết độ sâu thật."""

from collections import deque
from statistics import median
from typing import NamedTuple

import config
from live import hazard, hazard_geom


class _Sample(NamedTuple):
    t: float
    width: float
    height: float
    offset: float  # Độ lệch khỏi trục camera, theo đơn vị bề rộng vật.
    score: float
    bottom: float


def _oncoming_person(rows: list[_Sample], camera: hazard_geom.Camera) -> bool:
    """Báo trước khi người còn nhỏ trong ảnh và đang tiến nhanh vào lối.

    Chiều cao ít dao động theo sải tay hơn chiều rộng. Khi thấy đủ người,
    ước lượng khoảng cách từ chiều cao, dùng bề rộng để kiểm tra chéo.
    Đơn vị là mét theo kích thước người danh nghĩa, tương đối với camera.
    """
    last = rows[-1]
    if (len(rows) < 9 or last.t - rows[0].t < 1.15 or last.t - rows[-2].t > 0.20
            or not 0.17 < last.height < 0.55 or last.bottom >= 0.99
            or last.bottom - last.height <= 0.01 or abs(last.offset) > 1.4):
        return False
    n = len(rows) // 3
    first, mid, recent = rows[:n], rows[n:-n], rows[-n:]
    h0, hm, h1 = (median(r.height for r in part) for part in (first, mid, recent))
    if h1 < 1.22 * h0 or hm < 1.06 * h0 or h1 < 1.06 * hm or last.height < 0.90 * h1:
        return False
    w0, w1 = (median(r.width for r in part) for part in (first, recent))
    if w1 < 1.12 * w0 or not 0.7 < (w1 / w0) / (h1 / h0) < 1.4:
        return False
    t0, t1 = (median(r.t for r in part) for part in (first, recent))
    scale = hazard_geom.CLASS_HEIGHT_M["person"] * camera.f_px / camera.h
    z = scale / h1
    speed = (scale / h0 - z) / (t1 - t0)
    if not 1.9 <= speed <= 5.0 or z - config.HAZARD_DANGER_Z_M > speed * (2.6 + last.t - t1):
        return False
    # Sai số một vài pixel ở xa có thể biến tốc độ đi bộ thành chạy.
    # Đòi cả hai kích thước cùng cho thấy đang tiến nhanh qua nhiều cặp khung.
    width_scale = hazard_geom.CLASS_WIDTH_M["person"] * camera.f_px / camera.w
    if z > 7.5 or not 0.7 < z * w1 / width_scale < 1.35:
        return False
    pairs = [(a, b) for a in first for b in recent if b.t - a.t >= 0.6]
    if len(pairs) < 6:
        return False
    vh = median(scale * (1 / a.height - 1 / b.height) / (b.t - a.t) for a, b in pairs)
    vw = median(width_scale * (1 / a.width - 1 / b.width) / (b.t - a.t) for a, b in pairs)
    if vh < 2.1 or vw < 1.7 or min(vh, vw) < 0.55 * max(vh, vw):
        return False
    # Rung theo bước chân, đổi người hoặc quay đầu có thể làm hộp lớn lên.
    # Kiểm tra cả xu hướng dài và vị trí từng đoạn trong hành lang đi lại.
    error = median(abs((z + speed * (t1 - r.t)) * r.height / scale - 1) for r in rows)
    if error > 0.05:
        return False
    lateral_scale = scale * camera.w / camera.f_px
    x0, xm, x1 = (median(r.offset * r.width * lateral_scale / r.height for r in part)
                  for part in (first, mid, recent))
    lane = config.HAZARD_LANE_HALF_M
    return (max(abs(x0), abs(xm), abs(x1)) <= lane
            and abs(x1) < 0.85 * lane and abs(x1) <= abs(x0) + 0.20
            and max(x0, xm, x1) - min(x0, xm, x1) < 0.45)


def _closing_below_frame(rows: list[_Sample], camera: hazard_geom.Camera) -> bool:
    """Chân đã ra khỏi ảnh. Không đợi diện tích tăng nếu chiều rộng vẫn tăng đều."""
    if len(rows) < 8 or rows[-1].t - rows[0].t < 0.60 or rows[-1].bottom < 0.91:
        return False
    scale = hazard_geom.CLASS_WIDTH_M["person"] * camera.f_px / camera.w
    n = min(5, len(rows) // 3)
    first, mid, last = rows[:n], rows[n:-n], rows[-n:]
    w = median(r.width for r in last)
    if (scale / w > config.HAZARD_DANGER_Z_M + 0.45 or rows[-1].width < w * 0.85
            or median(r.bottom for r in last) < 0.93):
        return False
    w0, wm = median(r.width for r in first), median(r.width for r in mid)
    # Khi còn thấy chân, độ rộng tăng do dang tay không phải tiến tới.
    if median(r.bottom for r in last) < 0.98 and (
        median(r.bottom for r in last) < median(r.bottom for r in first) + 0.04
        or median(r.height for r in last) < 1.1 * median(r.height for r in first)
    ):
        return False
    if median(r.height for r in last) < 0.92 * median(r.height for r in first):
        return False
    if wm < 1.08 * w0 or w < 1.08 * wm or w < 1.27 * w0 or min(r.width for r in last) < 0.8 * w:
        return False
    offsets = [median(r.offset for r in part) for part in (first, mid, last)]
    lane = config.HAZARD_LANE_HALF_M / hazard_geom.CLASS_WIDTH_M["person"]
    return (abs(offsets[-1]) < 0.85 * lane and abs(offsets[-1]) < abs(offsets[0]) + 0.35
            and max(offsets) - min(offsets) < lane)


def _oncoming_bike(rows: list[_Sample], camera: hazard_geom.Camera, size: float) -> bool:
    """Xe hai bánh tiến nhanh gần trục nhìn. Dùng thời gian thật khi khung bị mất."""
    if len(rows) < 7 or rows[-1].t - rows[0].t < 0.65 or rows[-1].bottom < 0.6:
        return False
    n = min(5, len(rows) // 3)
    first, middle, last = rows[:n], rows[n:-n], rows[-n:]
    if max(abs(median(r.offset for r in part)) * size for part in (first, middle, last)) > config.HAZARD_LANE_HALF_M:
        return False
    if abs(rows[-1].offset * size) > config.HAZARD_LANE_HALF_M:
        return False
    w0, wm, w1 = (median(r.width for r in part) for part in (first, middle, last))
    h0, hm, h1 = (median(r.height for r in part) for part in (first, middle, last))
    if min(wm / w0, w1 / wm, hm / h0, h1 / hm) < 1.05 or min(w1 / w0, h1 / h0) < 1.24:
        return False
    dt = median(r.t for r in last) - median(r.t for r in first)
    if dt < 0.4:
        return False
    z = size * camera.f_px / (camera.w * w1)
    speed = z * min(w1 / w0 - 1, h1 / h0 - 1) / dt
    return speed >= 2.8 and z < 12 and z - config.HAZARD_DANGER_Z_M <= speed * 2.5


class Motion:
    """Giữ tối đa 1,55 giây trên từng track. Kết quả là (tiến gần, xe ngoài lối)."""

    def __init__(self) -> None:
        self.samples: deque[_Sample] = deque(maxlen=48)
        self.kind = ""
        self._last_oncoming = -float("inf")

    def incoming_side(self) -> str | None:
        """Chỉ đổi hướng đọc khi xe xuất phát từ bên cạnh, tránh lệch do một khung rung."""
        last = self.samples[-1]
        if (
            min(abs(median(r.offset for r in list(self.samples)[-4:])), abs(last.offset)) > 0.85
            and abs(last.offset) * hazard_geom.CLASS_WIDTH_M[self.kind] > config.HAZARD_LANE_HALF_M * 0.9
            and abs(median(r.offset for r in list(self.samples)[:4])) > 1.1
        ):
            return "left" if last.offset < 0 else "right"
        return None

    def update(
        self, det: hazard.Detection, now: float, camera: hazard_geom.Camera, crowded: bool = False
    ) -> tuple[bool, bool]:
        samples = self.samples
        if self.kind != det.kind or (samples and now - samples[-1].t > 0.55):
            samples.clear()
            self._last_oncoming = -float("inf")
        self.kind = det.kind
        if samples and now <= samples[-1].t:
            return False, False
        left, top, right, bottom = det.box
        width, height = right - left, bottom - top
        if width <= 0 or height <= 0:
            return False, False
        while samples and now - samples[0].t > 1.55:
            samples.popleft()
        offset = (det.cx - 0.5) / width
        samples.append(_Sample(now, width, height, offset, det.score, bottom))
        if det.kind in ("bench", "pole"):
            return near_static(samples, det, camera), False
        if det.kind not in ("person", "motorbike", "bicycle", "car", "truck", "bus") or len(samples) < 3:
            return False, False
        size = hazard_geom.CLASS_WIDTH_M[det.kind]
        half_lane = config.HAZARD_LANE_HALF_M / size
        history = list(samples)
        last = history[-4:]
        x = median(r.offset for r in last)
        # Lệch ngang theo đơn vị bề rộng thật. Đòi nhiều lần quan sát cùng bên
        # để loại trừ xe dọc lề. Xe đang đổi hướng vào lối vẫn được xét ngay.
        if det.group == "vehicle":
            if not any(r.score >= config.HAZARD_VEHICLE_MIN_SCORE for r in last[:-1]):
                return False, False
            side = max(0.55, half_lane + 0.05)
            recent = history[-7:]
            # Nếu xe hai bánh vừa lộ diện hoặc phình nhanh ở cả hai
            # chiều, bằng chứng xe đứng ngoài lối chưa đủ để hạ mức gốc.
            bike = det.kind in ("motorbike", "bicycle")
            if (bike and not crowded and det.score >= config.HAZARD_VEHICLE_MIN_SCORE
                    and left > 0.005 and right < 0.995 and _oncoming_bike(history, camera, size)):
                return True, False
            rapid = (
                bike
                and not crowded
                and (
                    now - history[0].t < 0.55
                    or (
                        median(r.width for r in last) > 1.45 * median(r.width for r in history[:3])
                        and median(r.height for r in last) > 1.35 * median(r.height for r in history[:3])
                    )
                )
            )
            if (
                not rapid
                and abs(median(r.offset for r in recent)) > side
                and abs(x) > side * 0.90
                and abs(offset) > max(0.50, side * 0.7)
                and x * offset > 0
                and abs(x) >= abs(recent[0].offset) - 0.35
                and not (len(history) < 8 and abs(offset) < abs(recent[0].offset) - 0.2)
            ):
                return False, True
        if det.kind not in ("person", "motorbike", "bicycle"):
            return False, False
        if not (left > 0.005 and right < 0.995 and bottom > 0.55):
            return False, False
        if det.kind == "person":
            # Một chuyển động quay đầu có thể làm người bên lề tạm thời
            # trùng với trục nhìn. Chỉ xác nhận dự báo xa ở hai quan sát
            # liên tiếp. Nhánh gần và mức khẩn cấp vẫn được xét ngay.
            if _oncoming_person(history, camera):
                confirmed = history[-2].t == self._last_oncoming
                self._last_oncoming = now
                if confirmed:
                    return True, False
            if height > 0.3 and _closing_below_frame(history, camera):
                return True, False
        centered = abs(x) < half_lane * 0.78 and abs(offset) < 1.1 * half_lane
        if not centered and (det.kind == "person" or abs(x) > half_lane * 2.4):
            return False, False
        w = median(r.width for r in last)
        h = median(r.height for r in last)
        z = size * camera.f_px / (camera.w * w)
        span = now - samples[0].t
        # Đáy đã bị cắt. Cần xác nhận vật thật sự lớn dần so với các khung trước.
        if (
            centered
            and det.kind == "person"
            and len(history) >= 9
            and span >= 0.6
            and bottom > 0.94
            and z < config.HAZARD_DANGER_Z_M + 0.40
            and h > 0.30
        ):
            # Khi chân đã ra khỏi hình, đòi bề rộng tăng đều ở cả hai
            # khoảng. Một cụm hộp nhiễu sau lúc dừng không đủ để báo.
            n = len(history) // 3
            old_w = median(r.width for r in history[:n])
            mid_w = median(r.width for r in history[n:-n])
            if (
                mid_w > old_w * 1.12
                and w > mid_w * 1.12
                and width > 0.82 * w
                and abs(median(r.offset for r in history[-n:])) < half_lane
                and median(r.width for r in history[-n:]) > old_w * 1.35
                and abs(x) <= abs(median(r.offset for r in history[:n])) + 0.35
            ):
                return True, False
        if (
            centered
            and det.group == "vehicle"
            and z < config.HAZARD_DANGER_Z_M + 0.50
            and bottom > 0.93
            and len(samples) >= 5
            and span >= 0.25
        ):
            if (
                w > 1.18 * median(r.width for r in history[:3])
                and h > 0.27
                and (
                    len(history) < 10
                    or median(r.width for r in history[3:-3]) > 1.07 * median(r.width for r in history[:3])
                )
            ):
                return True, False
        if len(samples) < 8 or span < 0.8 or z > 13:
            return False, False
        # Dùng nhiều mẫu ở cả hai đầu. So chéo hai ước lượng tốc độ từ
        # bề rộng và chiều cao, tránh nội suy từ một khung hình rung.
        n = min(6, len(history) // 3)
        first, last = history[:n], history[-n:]
        w = median(r.width for r in last)
        h = median(r.height for r in last)
        dw = w / median(r.width for r in first) - 1
        dh = h / median(r.height for r in first) - 1
        dt = median(r.t for r in last) - median(r.t for r in first)
        if dt < 0.4 or min(dw, dh) < 0.15:
            return False, False
        z = size * camera.f_px / (camera.w * w)
        speed = z * (0.45 * dw + 0.55 * dh) / dt
        x0 = median(r.offset for r in first)
        mid = history[n:-n]
        xm = median(r.offset for r in mid)
        person = det.kind == "person"
        if (
            speed < (2.05 if person else 2.6)
            or abs(x) > abs(x0) + half_lane * 0.55
            or max(dw, dh) > 2.25 * min(dw, dh)
        ):
            return False, False
        if person:
            # Mép dưới bị cắt hoặc rung ngang khi quay đầu có thể làm một
            # người đi bên cạnh trông như sắp đến gần. Cần thấy vai và
            # chiều cao cùng tăng, độ lệch ngang ổn định ở cả ba đoạn.
            offsets = [r.offset for r in history]
            if (
                max(abs(x0), abs(xm), abs(x)) > half_lane * 0.83
                or max(x0, xm, x) - min(x0, xm, x) > 0.48
                or median(abs(v - xm) for v in offsets) > 0.26
                or dt < 0.72
                or len(history) < 10
                or (z > 6.0 and (dt < 0.90 or speed < 2.55))
                or min(dw, dh) < 0.22
                or z * min(dw, dh) / dt < 1.93
            ):
                return False, False
        # Xe hai bánh có thể đổi hướng vào lối khi còn ở xa. Kiểm
        # tra cả xu hướng dài và những khung mới nhất trước khi báo.
        if not person and (not centered or abs(x) > half_lane * 0.7 or abs(xm) > half_lane * 1.8):
            old = median(r.offset for r in history[-8:-4])
            if (
                crowded
                or speed < 3.3
                or min(dw, dh) < 0.29
                or x * old <= 0
                or abs(x0) < half_lane * 1.25
                or abs(xm - x0) > 0.60
                or abs(xm) > 3.2 * half_lane
                or min(abs(x), abs(offset)) < max(0.90, 1.1 * half_lane)
                or abs(median(r.offset for r in history[:4])) < 1.15
                or abs(old) - abs(x) < 0.25
                or abs(xm) - abs(x) < 0.35
                or abs(offset) > abs(x) + 0.08
                or abs(offset) > 1.9 * half_lane
            ):
                return False, False
        if min(w / median(r.width for r in mid), h / median(r.height for r in mid)) < 1.06:
            return False, False
        return (z - config.HAZARD_DANGER_Z_M) < 2.65 * speed, False


def near_static(samples: deque[_Sample], det: hazard.Detection, camera: hazard_geom.Camera) -> bool:
    """Xét cột và ghế thấp bị cắt sát mép ảnh khi tiến lại gần."""
    if det.kind not in ("pole", "bench") or abs(det.cx - 0.5) > 0.14:
        return False
    if len(samples) < 6 or det.box[3] < 0.94 or det.box[0] < 0.01 or det.box[2] > 0.99:
        return False
    bench = det.kind == "bench"
    if (bench and det.box[1] < 0.86) or (not bench and det.box[1] > 0.15):
        return False
    now = samples[-1].t
    rows = [r for r in samples if now - r.t <= 1.25]
    if len(rows) < 6 or now - rows[0].t < 0.5:
        return False
    # Vật tĩnh giữ độ lệch ngang gần như cố định. Hộp càng rộng, sai số càng lớn.
    size = hazard_geom.CLASS_WIDTH_M[det.kind]
    n = max(3, len(rows) // 3)
    left, right = (median(size * r.offset for r in window) for window in (rows[:n], rows[-n:]))
    if max(abs(left), abs(right)) > 0.9 * config.HAZARD_LANE_HALF_M:
        return False
    if abs(right - left) > 0.10 + 0.18 * size:
        return False
    # Nghịch đảo bề rộng giảm đều nếu tốc độ ổn định. So các cặp cách nhau
    # theo thời gian thực để giảm ảnh hưởng của rung hình.
    scale = size * camera.f_px / camera.w
    depth = [(r.t - now, scale / r.width) for r in rows]
    speed = median((p - q) / (b - a) for a, p in depth for b, q in depth if b - a > 0.35)
    if not 0.6 <= speed <= 2.0:
        return False
    current = [d + speed * t for t, d in depth]
    estimate = median(current)
    if estimate > config.HAZARD_DANGER_Z_M + (0.54 if bench else 0.30):
        return False
    if median(abs(v - estimate) for v in current) > 0.13:
        return False
    if not bench:
        return median(d for _, d in depth[-n:]) <= config.HAZARD_DANGER_Z_M + 0.60

    # Với ghế thấp, mép trên vẫn phải dịch xuống sau khi bị cắt.
    tops = [(r.t, r.bottom - r.height) for r in rows if now - r.t <= 0.8]
    if len(tops) < 6:
        return False
    n = max(3, len(tops) // 3)
    latest = tops[-1][1]
    descent = median((q - p) / (b - a) for (a, p), (b, q) in zip(tops[-2 * n : -n], tops[-n:]))
    return (
        descent >= 0.11
        and latest - tops[-n][1] >= 0.09 * (now - tops[-n][0])
        and median(abs(y - latest + descent * (now - t)) for t, y in tops) < 0.012
    )
