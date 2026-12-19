"""Đo độ trượt ngang của cảnh giữa hai khung, không cần IMU.

Predict dùng tương quan pha trên ảnh 80×60. Area đo riêng hai bên để
không coi chuyển động của một vật giữa ảnh là chuyển động của cả cảnh.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

import config

_W, _H = 80, 60
_MAX_SHIFT = 0.25      # tỉ lệ bề rộng; trượt lớn hơn là nhiễu hoặc cảnh đổi hẳn, không tin
_MIN_RESPONSE = 0.05   # độ tin cậy phaseCorrelate: dưới mức này (ảnh trống/tối) coi như không trượt


@dataclass(frozen=True)
class Ego:
    shift_x: float  # tỉ lệ bề rộng ảnh, dương = cảnh trượt sang phải
    blur: float     # phương sai Laplacian: càng thấp càng nhoè
    reliable: bool = True


class EgoMeter:
    def __init__(self) -> None:
        self._prev: np.ndarray | None = None
        self._window = cv2.createHanningWindow((_W, _H), cv2.CV_32F)  # bỏ hiệu ứng biên khi tương quan pha

    def measure(self, bgr: np.ndarray) -> Ego:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        small = cv2.resize(gray, (_W, _H), interpolation=cv2.INTER_AREA).astype(np.float32)
        shift = 0.0
        if self._prev is not None:
            (dx, _), response = cv2.phaseCorrelate(self._prev, small, self._window)
            if response >= _MIN_RESPONSE and abs(dx) / _W <= _MAX_SHIFT:
                shift = dx / _W
        self._prev = small
        return Ego(shift, blur)


_AREA_SIZE = (160, 120)
_PATCH = 16
_DX, _DY = 12, 7
_MAX_GAP_S = 0.45
_X_SEARCH_PX_S = 280
_MAX_DX = 40


def _patch_shift(previous: np.ndarray, current: np.ndarray, x: int, y: int, dx: int) -> tuple[float, int] | None:
    tile = previous[y:y + _PATCH, x:x + _PATCH]
    if cv2.meanStdDev(tile)[1][0, 0] < 6:
        return None
    window = current[y - _DY:y + _PATCH + _DY, x - dx:x + _PATCH + dx]
    scores = cv2.matchTemplate(window, tile, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    if best < 0.70 or not (0 < u < 2 * dx and 0 < v < 2 * _DY):
        return None
    # Nội suy dưới một pixel để các lần xoay chậm không bị làm tròn về 0.
    a, b = float(scores[v, u - 1]), float(scores[v, u + 1])
    curvature = 2 * best - a - b
    if curvature <= 0.01:
        return None
    scores[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = -1
    if cv2.minMaxLoc(scores)[1] > best - 0.04:
        return None  # họa tiết lặp, có nhiều vị trí khớp gần như nhau
    return u - dx + 0.5 * (b - a) / curvature, v - _DY


def _yaw_votes(votes: list[tuple[int, int, float, int]], focal: float) -> Iterator[tuple[int, float, float]]:
    """Quy dịch lệch tâm về trục nhìn khi khung quay ngang qua một góc lớn."""
    w, h = _AREA_SIZE
    for x, y, dx, dy in votes:
        u = (x + _PATCH / 2 - w / 2) / focal
        yaw = dx / (1 + u * (u + dx / focal))
        tangent = yaw / focal
        vertical_scale = math.sqrt(1 + tangent * tangent) / (1 - u * tangent)
        yield x, yaw, dy - (y + _PATCH / 2 - h / 2) * (vertical_scale - 1)


class AreaEgoMeter:
    """Chỉ nhận độ dịch khớp nhiều vùng nền bên trái và bên phải của cùng phiên."""

    def __init__(self) -> None:
        self._prev: np.ndarray | None = None
        self._time: float | None = None
        self._shape: tuple[int, ...] | None = None
        self._interval: float | None = None
        self._focal = _AREA_SIZE[0] / (2 * math.tan(math.radians(config.HAZARD_CAM_HFOV_DEG / 2)))

    def reset(self) -> None:
        self._prev = None
        self._time = None
        self._shape = None
        self._interval = None

    def measure(self, gray: np.ndarray, t: float | None = None) -> Ego:
        """Ảnh xám cùng thời điểm nhận. Độ nhoè đo trên bản 160×120."""
        small = cv2.resize(gray, _AREA_SIZE, interpolation=cv2.INTER_AREA)
        blur = float(cv2.meanStdDev(cv2.Laplacian(small, cv2.CV_32F))[1][0, 0]) ** 2
        previous = self._prev
        dt = t - self._time if t is not None and self._time is not None else None
        previous_dt = self._interval
        # Một quãng ngắt giữa các khung dày không chứng minh nền còn liên tục.
        limit = _MAX_GAP_S if previous_dt is None else min(_MAX_GAP_S, max(0.25, 3 * previous_dt))
        if self._shape != gray.shape or (dt is not None and not 0 < dt <= limit):
            previous = None
        self._prev, self._shape, self._time = small, gray.shape, t
        self._interval = dt if previous is not None else None
        if previous is None:
            return Ego(0.0, blur, False)
        # Nới vùng tìm theo số giây giữa hai khung, vẫn giữ hai vùng nền tách nhau.
        search_dt = dt or 0.0
        if previous_dt is not None:
            search_dt = min(search_dt, 1.5 * previous_dt)
        extra = int(max(0.0, search_dt - 0.11) * _X_SEARCH_PX_S)
        radius = min(_MAX_DX, _DX + extra)
        votes = []
        left = max(24, radius)
        for x in (left, min(120, _AREA_SIZE[0] - _PATCH - radius)):
            for y in (14, 52, 90):
                if (delta := _patch_shift(previous, small, x, y, radius)) is not None:
                    votes.append((x, y, *delta))
        if len(votes) >= 3:
            dx = median(v[2] for v in votes)
            dy = median(v[3] for v in votes)
            agree = [(x, u) for x, _, u, v in votes if abs(u - dx) <= 1.5 and abs(v - dy) <= 2]
            if len(agree) >= 3 and len(agree) * 2 > len(votes) and len({x for x, _ in agree}) == 2:
                shift = median(u for _, u in agree)
                # Khi quay nhanh, nền hai biên dịch nhiều hơn trục nhìn.
                # Chỉ tinh chỉnh bằng hai vùng giữa nếu cả hai khớp nền.
                if abs(shift) > 2:
                    center = [_patch_shift(previous, small, 72, y, radius) for y in (14, 90)]
                    if all(p and abs(p[0] - shift) < 0.23 * abs(shift) and abs(p[1] - dy) <= 2 for p in center):
                        shift = median(p[0] for p in center if p is not None)
                return Ego(shift / _AREA_SIZE[0], blur)
            if radius > _DX and abs(dx) >= _DX and len(votes) >= 4:
                yaw_votes = list(_yaw_votes(votes, self._focal))
                yaw = median(u for _, u, _ in yaw_votes)
                vertical = median(v for _, _, v in yaw_votes)
                agree = [(x, u) for x, u, v in yaw_votes if abs(u - yaw) <= 1.5 and abs(v - vertical) <= 2]
                # Hai mẫu mỗi bên phải đồng ý cả chiều dịch ngang và chiều dọc.
                left_count = sum(x == left for x, _ in agree)
                if left_count >= 2 and len(agree) - left_count >= 2:
                    return Ego(median(u for _, u in agree) / _AREA_SIZE[0], blur)
        return Ego(0.0, blur, False)
