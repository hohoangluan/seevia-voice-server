"""Năng lực camera/loa kính khai trong `hello` (17/12, OV3660).

Kính cũ không khai gì: coi như OV2640, cỡ lớn nhất `uxga`, không có khung âm thanh khẩn `0x05`.
Kính mới khai:

    "camera": {"sensor": "ov3660", "max": "qxga"},
    "urgent_audio": true

Server chỉ xin cỡ ảnh <= `max` (kính cũ gặp tên cỡ lạ sẽ lùi về VGA, mất độ nét mà không báo lỗi).
"""

from __future__ import annotations

from dataclasses import dataclass

# Thứ tự từ nhỏ đến lớn. Bề rộng dùng để nhận ảnh `capture`/khung lớn (>= 90 % bề rộng xin).
SIZES: dict[str, tuple[int, int]] = {
    "qvga": (320, 240),
    "vga": (640, 480),
    "svga": (800, 600),
    "xga": (1024, 768),
    "hd": (1280, 720),
    "sxga": (1280, 1024),
    "uxga": (1600, 1200),
    "qxga": (2048, 1536),
}
_ORDER = list(SIZES)
_LEGACY_MAX = "uxga"


def width(size: str) -> int:
    return SIZES.get(size, SIZES["vga"])[0]


def _pixels(size: str) -> int:
    w, h = SIZES[size]
    return w * h


@dataclass(frozen=True)
class CameraCaps:
    sensor: str = "ov2640"
    max_size: str = _LEGACY_MAX
    urgent_audio: bool = False
    declared: bool = False  # kính có khai `camera` trong hello hay không

    def fit(self, size: str) -> str:
        """Cỡ xin `size` nếu kính làm được, không thì cỡ lớn nhất kính có."""
        if size not in SIZES:
            return self.max_size
        return size if _pixels(size) <= _pixels(self.max_size) else self.max_size

    def largest(self, ceiling: str | None = None) -> str:
        """Cỡ lớn nhất kính có, chặn trên bởi `ceiling` (cấu hình server)."""
        return self.fit(ceiling) if ceiling else self.max_size


DEFAULT = CameraCaps()


def parse(hello: dict) -> CameraCaps:
    camera = hello.get("camera")
    urgent = hello.get("urgent_audio") is True
    if not isinstance(camera, dict):
        return CameraCaps(urgent_audio=urgent)
    sensor = str(camera.get("sensor") or "unknown").strip().lower()[:16]
    max_size = str(camera.get("max") or "").strip().lower()
    if max_size not in SIZES:
        max_size = _LEGACY_MAX
    return CameraCaps(sensor=sensor or "unknown", max_size=max_size, urgent_audio=urgent, declared=True)


def of(ws) -> CameraCaps:
    """Năng lực của kính sau một socket live (LiveSocket có `camera`; socket thử/test thì mặc định)."""
    caps = getattr(ws, "camera", None)
    return caps if isinstance(caps, CameraCaps) else DEFAULT
