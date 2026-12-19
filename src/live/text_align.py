"""Làn B: text detector + luật căn khung (§10).

Vòng căn khung chạy MỖI KHUNG nên không bao giờ gọi model lớn: chỉ dò hộp chữ
(PP-OCRv4 det mobile trên onnxruntime-gpu; thiếu file model thì bộ dò hình
thái OpenCV vài ms trên CPU), rồi luật thuần tính ra một cue hoặc lệnh chụp.

Hướng `look_*` là hướng QUAY ĐẦU: hộp chữ chạm mép trái nghĩa là chữ còn tràn
ra ngoài bên trái -> quay sang trái.
"""

import io
import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

import config
from pipeline import image_quality

logger = logging.getLogger("blind_assist")

Box = tuple[int, int, int, int]  # x0, y0, x1, y1

_EDGE_MARGIN = 0.02  # hộp cách mép dưới 2% khung = chạm mép
_OVERFLOW_FILL = 0.9  # chữ phủ > 90% cả hai chiều = tràn khung
_CUE_REFRESH_S = 1.8


def target_region(w: int, h: int) -> tuple[float, float, float, float]:
    """Khung trong lề dùng để xét hộp chạm mép. Cỡ chữ và độ nét xét riêng."""
    mx, my = w * _EDGE_MARGIN, h * _EDGE_MARGIN
    return mx, my, w - mx, h - my


def decode_gray(jpeg: bytes, max_side: int = 800) -> tuple[np.ndarray, int] | None:
    """JPEG -> (ảnh xám đã thu nhỏ, chiều rộng GỐC). Giải mã thẳng ở 1/2, 1/4."""
    buf = np.frombuffer(jpeg, dtype=np.uint8)
    full = cv2.imdecode(buf, cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if full is None:
        return None
    width = full.shape[1] * 2
    if width <= max_side:
        full = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    while full.shape[1] > max_side:
        full = cv2.resize(full, (full.shape[1] // 2, full.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return full, width


class MorphDetector:
    """Dò vùng chữ cổ điển: gradient hình thái -> Otsu -> nối ngang -> contour."""

    name = "morph"

    def detect(self, gray: np.ndarray) -> list[Box]:
        h, w = gray.shape
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kw = max(9, w // 40)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, bw_, bh = cv2.boundingRect(c)
            if bh < 5 or bw_ < 2 * bh or bh > h * 0.3:
                continue  # không giống một dòng chữ
            if cv2.contourArea(c) < 0.35 * bw_ * bh:
                continue
            boxes.append((x, y, x + bw_, y + bh))
        return boxes


class PPOCRDetector:
    """PP-OCRv4 det mobile (DB) qua onnxruntime-gpu — hộp theo từng dòng chữ.

    Tự hậu xử lý DB (ngưỡng bản đồ xác suất -> contour -> nở hộp) thay vì dùng
    gói rapidocr: gói đó kéo `onnxruntime` CPU, đè mất `onnxruntime-gpu`.
    """

    name = "ppocr-det"
    _MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
    _STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

    def __init__(self, path: str) -> None:
        from models import onnx_session

        self._sess = onnx_session.session(path, threads=4)
        self._run = onnx_session.runner(self._sess)
        self._input = self._sess.get_inputs()[0].name
        self.provider = self._sess.get_providers()[0]

    def detect(self, gray: np.ndarray) -> list[Box]:
        h, w = gray.shape
        # Cạnh là bội của 32 (yêu cầu của mạng DB); khung VGA giữ gần nguyên cỡ.
        nh, nw = max(32, int(round(h / 32)) * 32), max(32, int(round(w / 32)) * 32)
        img = cv2.resize(gray, (nw, nh)) if (nh, nw) != (h, w) else gray
        rgb = np.repeat(img[:, :, None], 3, axis=2).astype(np.float32)
        blob = ((rgb - self._MEAN) / self._STD).transpose(2, 0, 1)[None]
        prob = self._run(None, {self._input: blob})[0][0, 0]
        mask = (prob > 0.3).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        sx, sy = w / nw, h / nh
        boxes = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bh < 3 or bw < 3 or float(prob[y:y + bh, x:x + bw].mean()) < 0.5:
                continue
            # DB co vùng chữ lại khi huấn luyện; nở ra ~ (unclip 1.5) để ra hộp dòng thật.
            pad = int(round(bh * 0.4))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(nw, x + bw + pad), min(nh, y + bh + pad)
            boxes.append((int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)))
        return boxes


@lru_cache(maxsize=1)
def detector():
    path = config.TEXT_DET_MODEL_PATH
    if config.TEXT_DETECTOR in ("auto", "ppocr") and path and os.path.exists(path):
        det = PPOCRDetector(path)
        for _ in range(3):  # warm-up: cuDNN dò thuật toán conv ở lượt đầu
            det.detect(np.zeros((480, 640), np.uint8))
        logger.info("Text detector: PP-OCR det trên %s", det.provider)
        return det
    if config.TEXT_DETECTOR == "ppocr":
        raise FileNotFoundError(path)
    logger.info("Không có PP-OCR det (%s) -> dùng bộ dò hình thái", path)
    return MorphDetector()


def sharpness(gray: np.ndarray, boxes: list[Box]) -> float:
    """Độ nét CHỈ trong vùng chữ (Laplacian trên cả ảnh vô dụng với camera này)."""
    if not boxes:
        return 0.0
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def assess(boxes: list[Box], frame_w: int, frame_h: int, scale_to_capture: float) -> str | None:
    """Vấn đề căn khung (id cue), hoặc `None` nếu khung đã đạt. Không xét độ nét.

    `scale_to_capture`: nhân chiều cao dòng trên khung này ra pixel trên ảnh
    chụp UXGA — ngưỡng tính bằng pixel ảnh chụp, đổi camera không đổi ngưỡng.
    """
    if not boxes:
        return "look_around"
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    tx0, ty0, tx1, ty1 = target_region(frame_w, frame_h)
    left, right = x0 <= tx0, x1 >= tx1
    top, bottom = y0 <= ty0, y1 >= ty1

    if (left and right and (x1 - x0) >= frame_w * _OVERFLOW_FILL) and (top or bottom):
        return "move_away"
    if left and right and top and bottom:
        return "move_away"
    if left and not right:
        return "look_left"
    if right and not left:
        return "look_right"
    if top and not bottom:
        return "look_up"
    if bottom and not top:
        return "look_down"

    heights = sorted(b[3] - b[1] for b in boxes)
    line_px = heights[len(heights) // 2] * scale_to_capture
    if line_px < config.OCR_MIN_LINE_PX:
        return "move_closer"
    return None


# Cỡ ảnh `capture` mà kính chụp được (OV2640), nhỏ -> lớn: (tên, chiều rộng px). Thêm byte mạng tăng theo diện tích
# (docs/reference/GLASSES_PROTOCOL.md: SVGA ~30 KB, XGA ~50, SXGA ~80, UXGA ~127 KB mức nén 10).
CAPTURE_SIZES: tuple[tuple[str, int], ...] = (("xga", 1024), ("sxga", 1280), ("uxga", 1600))


@dataclass(frozen=True)
class ReadPlan:
    """Cách đọc chữ cho MỘT lượt, quyết ngay khi biết intent (ảnh lượt đã tới trước):

    - `read`: ảnh lượt đủ nét cho dòng chữ -> đọc thẳng, không tốn mạng;
    - `capture`: có chữ nhưng nhỏ -> xin ĐÚNG MỘT ảnh cỡ `size` (nhỏ nhất đủ), không stream;
    - `try`: bộ dò không thấy hộp chữ (nhưng nó bỏ sót ~6 % ảnh có chữ rõ) -> thử đọc luôn, Gemma nói "không có chữ"
      thì mới `align`;
    - `align`: chữ quá nhỏ cả ở UXGA, hoặc ảnh không giải mã được -> căn khung live để hướng dẫn người dùng.
    `line_px` = chiều cao hộp dòng (trung vị) tính bằng pixel THẬT của ảnh lượt; `box` = vùng chữ (x0,y0,x1,y1) trên
    ảnh lượt, để cắt trước khi gửi Gemma."""

    kind: str
    size: str = ""
    line_px: float = 0.0
    width: int = 0
    boxes: tuple[Box, ...] = ()
    box: Box | None = None
    blur: float = 0.0  # `blur_ratio` của vùng chữ trong phép đo căn khung cũ.
    gray_size: tuple[int, int] = (0, 0)  # hệ tọa độ của boxes
    score: float = 0.0
    reason: str | None = None


class TextDetectionError(RuntimeError):
    """Bộ dò chữ không xử lý được khung."""


def line_height(boxes: list[Box], gray_w: int, native_w: int) -> float:
    """Chiều cao dòng điển hình (pixel thật của ảnh gốc): trung vị hộp, bỏ hộp quá dẹt/bé (nhiễu của bộ dò). Không có hộp
    dạng dòng nào (toàn chữ dựng đứng / chữ rời) thì lấy trung vị mọi hộp đủ lớn, đừng coi là "không có chữ"."""
    heights = sorted(b[3] - b[1] for b in boxes if (b[2] - b[0]) >= 1.5 * (b[3] - b[1]) and (b[3] - b[1]) >= 3)
    if not heights:
        heights = sorted(b[3] - b[1] for b in boxes if (b[3] - b[1]) >= 3 and (b[2] - b[0]) >= 3)
    if not heights:
        return 0.0
    return heights[len(heights) // 2] * native_w / gray_w


def text_region(boxes: list[Box], gray_w: int, gray_h: int, margin: float = 0.04) -> Box:
    """Hợp mọi hộp chữ + lề (tỉ lệ cạnh ngắn), trong toạ độ ảnh xám đã thu nhỏ."""
    m = int(margin * gray_w)
    return (max(0, min(b[0] for b in boxes) - m), max(0, min(b[1] for b in boxes) - m),
            min(gray_w, max(b[2] for b in boxes) + m), min(gray_h, max(b[3] for b in boxes) + m))


def blur_ratio(gray: np.ndarray, boxes: list[Box]) -> float:
    """Độ mờ của vùng chữ, KHÔNG phụ thuộc độ tương phản: phương sai Laplacian trước / sau khi làm mờ nhẹ (sigma 1,5).
    Ảnh nét mất rất nhiều năng lượng cao tần khi bị làm mờ (VinText SVGA: trung vị 38, phân vị 5 % = 14); ảnh đã mờ
    thì gần như không đổi (rung tay sigma 2 px: 3,3; sigma 3: 3,1). 0 khi vùng chữ quá nhỏ để đo."""
    if not boxes:
        return 0.0
    h, w = gray.shape
    x0, y0, x1, y1 = text_region(boxes, w, h, 0.0)
    roi = gray[y0:y1, x0:x1]
    if roi.shape[0] < 16 or roi.shape[1] < 16:
        return 0.0
    after = float(cv2.Laplacian(cv2.GaussianBlur(roi, (0, 0), 1.5), cv2.CV_64F).var())
    return float(cv2.Laplacian(roi, cv2.CV_64F).var()) / max(after, 1e-6)


def plan_read(boxes: list[Box], gray_w: int, gray_h: int, native_w: int, gray: np.ndarray | None = None) -> ReadPlan:
    """Quyết định cách đọc từ hộp chữ dò được trên ảnh lượt (thuần luật, không model)."""
    if not boxes:
        return ReadPlan("try", width=native_w, gray_size=(gray_w, gray_h))
    line = line_height(boxes, gray_w, native_w)
    k = native_w / gray_w
    box = text_region(boxes, gray_w, gray_h)
    box = (int(box[0] * k), int(box[1] * k), int(box[2] * k), int(box[3] * k))
    common = dict(line_px=line, width=native_w, boxes=tuple(boxes), box=box, gray_size=(gray_w, gray_h),
                  blur=blur_ratio(gray, boxes) if gray is not None else 0.0)
    if line >= config.OCR_READ_LINE_PX:
        return ReadPlan("read", **common)
    for name, w in CAPTURE_SIZES:
        if w > native_w and line * w / native_w >= config.OCR_TARGET_LINE_PX:
            return ReadPlan("capture", size=name, **common)
    # Cả UXGA cũng không đủ: chữ thật sự nhỏ. Còn đọc được đại khái thì xin UXGA, nhỏ hơn nữa thì bảo người dùng lại gần.
    if native_w < CAPTURE_SIZES[-1][1] and line * CAPTURE_SIZES[-1][1] / native_w >= config.OCR_HOPELESS_LINE_PX:
        return ReadPlan("capture", size=CAPTURE_SIZES[-1][0], **common)
    if line >= config.OCR_HOPELESS_LINE_PX:
        return ReadPlan("read", **common)
    return ReadPlan("align", **common)


def plan_jpeg(jpeg: bytes) -> ReadPlan:
    """Dò chữ và chấm ảnh lượt hoặc ảnh burst trên cùng thang rộng 800 px."""
    try:
        with Image.open(io.BytesIO(jpeg)) as image:
            native_w = max(image.size)  # cạnh dài: ảnh kính có thể đã xoay dọc
    except (OSError, ValueError, Image.DecompressionBombError):
        return ReadPlan("burst", reason=image_quality._UNREADABLE_IMAGE)
    flag = cv2.IMREAD_GRAYSCALE if native_w <= 800 else cv2.IMREAD_REDUCED_GRAYSCALE_2
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if gray is None:
        return ReadPlan("burst", reason=image_quality._UNREADABLE_IMAGE)
    if native_w > 800:
        scale = 800 / max(gray.shape)
        gray = cv2.resize(gray, (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    brightness = cv2.mean(gray)[0]
    reason = image_quality.check(0.0, brightness, need_sharpness=False)
    if reason == image_quality._TOO_DARK:
        return ReadPlan("burst", width=native_w, gray_size=(w, h), reason=reason)
    try:
        detected = detector().detect(gray)
    except Exception as exc:
        raise TextDetectionError("Không chạy được bộ dò chữ") from exc
    boxes = tuple((max(0, x0), max(0, y0), min(w, x1), min(h, y1))
                  for x0, y0, x1, y1 in detected
                  if min(w, x1) - max(0, x0) >= 4 and min(h, y1) - max(0, y0) >= 4)
    score = text_score(gray, boxes)
    if boxes:
        # Giảm ưu tiên chi tiết giả ở khung nén/mờ, nhất là khi các hộp thay đổi giữa hai khung.
        relative = blur_ratio(gray, list(boxes))
        if relative:
            score *= min(1.0, relative / 15.0)
    return ReadPlan("burst", width=native_w, boxes=boxes, gray_size=(w, h), score=score)


def text_score(gray: np.ndarray, boxes: tuple[Box, ...]) -> float:
    """Độ nét điển hình của các dòng chữ, giảm điểm vùng tối và vùng cháy sáng."""
    scores = []
    for x0, y0, x1, y1 in boxes:
        roi = gray[y0:y1, x0:x1]
        # Gaussian nhẹ giảm nhiễu cảm biến và biên khối JPEG trước khi đo Laplacian.
        smooth = cv2.GaussianBlur(roi, (3, 3), 0.5)
        detail = cv2.Laplacian(smooth, cv2.CV_32F)[1:-1, 1:-1]
        dark = float(np.mean(roi <= 24))
        clipped = float(np.mean(roi >= 250))
        # Giấy trắng thường chiếm phần lớn hộp. Chỉ phạt mạnh nếu hầu hết hộp đã bão hòa.
        exposure = (1.0 - dark) * (1.0 - max(0.0, (clipped - 0.75) / 0.25))
        scores.append(float(detail.var()) * exposure)
    return float(np.median(scores)) if scores else 0.0


@dataclass
class Action:
    kind: str  # "cue" | "capture"
    cue: str = ""


class Aligner:
    """Trạng thái căn khung của MỘT phiên: chống nói dồn, đếm khung đạt."""

    def __init__(self, clock=time.monotonic, *, opening_cue: bool = False) -> None:
        self._clock = clock
        self._last_problem: str | None = None
        self._streak = 0
        self._bad_since: float | None = None
        self._good = 0
        self._last_cue_at = clock() if opening_cue else -float("inf")
        self._audio_until = 0.0
        self._gap = min(_CUE_REFRESH_S, max(1.5, config.OCR_CUE_MIN_GAP_S))
        self._best_sharpness = 0.0
        self.problem: str | None = None

    def slow_down(self, gap_s: float) -> None:
        """Nhắc thưa hơn (chế độ đọc chữ bền: không thấy chữ lâu thì đừng nói dồn)."""
        self._gap = max(self._gap, gap_s)

    def audio_sent(self, remaining_s: float) -> None:
        self._audio_until = self._clock() + remaining_s

    def cue_wait(self) -> float:
        return max(0.0, max(self._last_cue_at + self._gap, self._audio_until) - self._clock())

    def step_gray(self, gray: np.ndarray, boxes: list[Box]) -> Action | None:
        h, w = gray.shape
        problem = assess(boxes, w, h, config.OCR_CAPTURE_WIDTH / w)
        if problem is None:
            sharp = sharpness(gray, boxes)
            self._best_sharpness = max(self._best_sharpness, sharp)
            # Mờ chỉ so tương đối trong phiên: dưới nửa khung nét nhất đã thấy.
            if sharp < 0.5 * self._best_sharpness:
                problem = "hold_still"
        return self._decide(problem)

    def _decide(self, problem: str | None) -> Action | None:
        now = self._clock()
        if problem is None:
            self._good += 1
            self._last_problem, self._streak = None, 0
            self._bad_since = None
            if self._good >= config.OCR_GOOD_FRAMES:
                self.problem = None
                return Action("capture")
            return None

        self._good = 0
        if self._bad_since is None:
            self._bad_since = now
        if problem == self._last_problem:
            self._streak += 1
        else:
            self._last_problem, self._streak = problem, 1
        # Lọc nhiễu một khung, nhưng vẫn nhắc nếu vấn đề đổi liên tục.
        if self._streak < 2 and now - max(self._bad_since, self._last_cue_at) < _CUE_REFRESH_S:
            return None
        self.problem = problem
        if self.cue_wait() > 0:
            return None
        self._last_cue_at = now
        return Action("cue", problem)
