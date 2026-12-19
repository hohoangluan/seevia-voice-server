"""Tự nhận chiều ảnh kính (0/90/180/270 độ) và xoay lại cho đúng trước khi bất kỳ chỗ nào dùng ảnh.

Kính XIAO gắn/cầm ngược thì camera gửi ảnh lộn 180 độ (17/12: mọi ảnh nhìn ngang từ 12/12). Khi đó trái/phải của vật
cản bị đảo, model vật cản và đọc chữ/tiền kém hẳn. Không đặt cứng được vì hôm gắn xuôi, hôm gắn ngược.

Model: EfficientNetV2-S 4 lớp (DuarteBarbosa/deep-image-orientation-detection, MIT), chấm trên cả 4 chiều xoay rồi lấy
trung bình: cảnh thật ~0,92, ảnh bị tay che/tường trơn gần như đều. Vẫn có cảnh lạ làm nó tự tin sai cả chục giây (cửa
kính dán hoa văn), trong khi chiều gắn kính hầu như không đổi. Nên quyết định = chiều hay thấy của CHÍNH KÍNH ĐÓ x
bằng chứng của ảnh này: ảnh rõ lật được chiều sau 1-2 ảnh, ảnh vô nghĩa thì theo chiều cũ.

`CAMERA_ROTATE`: `auto` (mặc định) | `0` tắt | `90`/`180`/`270` khoá cứng (số độ xoay THEO chiều kim đồng hồ).
"""

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

import config

logger = logging.getLogger("blind_assist")

_SIDE = 384
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_CV_ROTATE = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}
_DARK = 30.0  # ảnh tối: vài đốm đèn cũng đủ làm model "chắc" một chiều bất kỳ
# Trước khi có lần nhận nào: kính gắn xuôi hoặc ngược là thường, xoay ngang là hiếm.
_PRIOR = np.array([1.0, 0.25, 1.0, 0.25])
_VOTE_MIN = 0.9  # chỉ ảnh thật rõ mới được ghi vào thói quen
_VOTE_KEEP = 0.85  # mỗi lần ghi mới, các lần cũ nhạt bớt
_LIVE_VOTE = 0.5  # khung live liền nhau cùng một cảnh: không được tính như ảnh của các lượt khác nhau
# Nhận chiều chạy nền cho luồng live: không được chen vào đường nóng cảnh báo vật cản.
_LIVE_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orient")


@lru_cache(maxsize=1)
def _runner():
    """(hàm chạy, tên đầu vào) hoặc None khi thiếu file model."""
    if not os.path.exists(config.ORIENT_MODEL_PATH):
        logger.warning("Không có model nhận chiều ảnh (%s): giữ nguyên ảnh kính gửi", config.ORIENT_MODEL_PATH)
        return None
    from models import onnx_session

    sess = onnx_session.session(config.ORIENT_MODEL_PATH)
    return onnx_session.runner(sess), sess.get_inputs()[0].name


def warm() -> None:
    if _fixed() is None and _runner() is not None:
        estimate(np.zeros((300, 400, 3), np.uint8))


def _softmax(batch: np.ndarray) -> np.ndarray:
    run, name = _runner()
    out = run(None, {name: batch})[0]
    out = np.exp(out - out.max(axis=1, keepdims=True))
    return out / out.sum(axis=1, keepdims=True)


def estimate(bgr: np.ndarray) -> np.ndarray:
    """Xác suất cần xoay thêm k x 90 độ theo kim đồng hồ để ảnh đứng thẳng, k = 0..3."""
    small = cv2.resize(bgr, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    x = (small.astype(np.float32) / 255.0 - _MEAN) / _STD
    probs = _softmax(np.stack([np.rot90(x, -r).transpose(2, 0, 1) for r in range(4)]))  # ảnh r: đã xoay sẵn r
    return sum(np.roll(p, r) for r, p in enumerate(probs)) / 4  # đã xoay r mà còn cần k -> tổng r + k


def _fixed() -> int | None:
    """Số lần xoay khoá cứng, None khi tự nhận."""
    value = config.CAMERA_ROTATE
    return None if value == "auto" else (int(value) // 90) % 4 if value.isdigit() else 0


def _decode(jpeg: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def rotate_jpeg(jpeg: bytes, quarter: int) -> bytes:
    if not quarter:
        return jpeg
    bgr = _decode(jpeg)
    return jpeg if bgr is None else _encode(bgr, quarter, jpeg)


def _encode(bgr: np.ndarray, quarter: int, original: bytes) -> bytes:
    ok, out = cv2.imencode(".jpg", cv2.rotate(bgr, _CV_ROTATE[quarter]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out.tobytes() if ok else original


class Upright:
    """Chiều ảnh của MỘT kính. Gọi từ nhiều thread."""

    def __init__(self, device: str = "") -> None:
        self.device = device
        self.quarter = 0  # chiều đang dùng cho khung live
        self._votes = np.zeros(4)
        self._lock = threading.Lock()
        self._checked = -1e9
        self._checking = False

    def _judge(self, bgr: np.ndarray, weight: float) -> int:
        """Chiều của ảnh này; ảnh rõ thì ghi thêm vào thói quen của kính."""
        if _runner() is None or bgr[::8, ::8].mean() < _DARK:
            return self.quarter
        probs = estimate(bgr)
        with self._lock:
            # Căn bậc hai: model hay quá tự tin, một ảnh không được lật ngay thói quen đã thấy nhiều lần.
            quarter = int(((_PRIOR + self._votes) * np.sqrt(probs)).argmax())
            if probs.max() >= _VOTE_MIN:
                self._votes *= _VOTE_KEEP
                self._votes[int(probs.argmax())] += weight
            usual = int((_PRIOR + self._votes).argmax())
            if self._votes.any() and usual != self.quarter:
                logger.info("chiều ảnh kính %s: xoay %d -> %d độ", self.device, self.quarter * 90, usual * 90)
                self.quarter = usual
        return quarter

    def turn_image(self, jpeg: bytes) -> tuple[bytes, int]:
        """Ảnh của lượt hỏi (chạy ở thread): (ảnh đứng thẳng, số độ đã xoay)."""
        fixed = _fixed()
        try:
            if fixed is not None:
                return rotate_jpeg(jpeg, fixed), fixed * 90
            bgr = _decode(jpeg)
            quarter = 0 if bgr is None else self._judge(bgr, 1.0)
            return (_encode(bgr, quarter, jpeg), quarter * 90) if quarter else (jpeg, 0)
        except Exception:  # noqa: BLE001 - nhận chiều hỏng thì dùng ảnh gốc, không được mất ảnh
            logger.exception("nhận chiều ảnh lỗi")
            return jpeg, 0

    def live_frame(self, jpeg: bytes, now: float | None = None) -> bytes:
        """Khung live: xoay ngay theo chiều quen của kính, kiểm lại chiều ở nền mỗi `ORIENT_LIVE_EVERY_S`."""
        fixed = _fixed()
        if fixed is not None:
            return rotate_jpeg(jpeg, fixed)
        now = time.monotonic() if now is None else now
        with self._lock:
            check = not self._checking and now - self._checked >= config.ORIENT_LIVE_EVERY_S
            if check:
                self._checking, self._checked = True, now
        if check:
            _LIVE_POOL.submit(self._check_live, jpeg)
        return rotate_jpeg(jpeg, self.quarter)

    def _check_live(self, jpeg: bytes) -> None:
        try:
            if (bgr := _decode(jpeg)) is not None:
                self._judge(bgr, _LIVE_VOTE)
        except Exception:  # noqa: BLE001
            logger.exception("nhận chiều khung live lỗi")
        finally:
            self._checking = False


_devices: dict[str, Upright] = {}
_devices_lock = threading.Lock()


def active() -> bool:
    """Có việc phải làm với ảnh không (tắt thì ảnh đi thẳng, không tốn một thread)."""
    return _fixed() != 0


def of(device: str) -> Upright:
    """Giữ chiều qua các lần kính nối lại."""
    with _devices_lock:
        item = _devices.get(device)
        if item is None:
            item = _devices[device] = Upright(device)
        return item
