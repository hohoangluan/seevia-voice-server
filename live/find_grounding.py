"""Dò lại vật YOLOE bỏ sót, rồi bám hộp giữa các lần xác nhận."""

import asyncio
import io
import logging
from pathlib import Path
import threading
import time
from functools import lru_cache

import config
from live.find_detector import Box, prompt_labels, unambiguous_box

_VERIFY_S = 1.4
_MAX_GROUND_AGE_S = 0.75
_GROUND_LOCK = threading.Lock()
logger = logging.getLogger("blind_assist")


def model_folder() -> Path | None:
    default = Path(config.STORAGE_DIR) / "find-realtime" / "grounding-dino-tiny"
    path = Path(config.get("FIND_LIVE_GROUNDING_DIR", str(default)))
    if (path / "model.safetensors").is_file() and (path / "config.json").is_file():
        return path
    return None


class Grounder:
    def __init__(self, folder: Path, *, device: str = "cuda:0") -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Dò lại đồ cần GPU CUDA")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            folder, local_files_only=True, dtype=self.dtype,
        ).to(self.device).eval()

    def detect(self, jpeg: bytes, target: str, confidence: float = 0.50) -> list[Box]:
        from PIL import Image, UnidentifiedImageError
        import torch

        try:
            with Image.open(io.BytesIO(jpeg)) as image:
                image = image.convert("RGB")
        except (UnidentifiedImageError, OSError):
            return []
        w, h = image.size
        labels = ["metal house key"] if target == "key" else prompt_labels(target)
        inputs = self.processor(images=image, text=labels, return_tensors="pt",
                                size={"shortest_edge": 384, "longest_edge": 640}).to(self.device, self.dtype)
        with torch.inference_mode():
            predictions = self.model(**inputs)
            output = self.processor.post_process_grounded_object_detection(
                predictions, inputs.input_ids, threshold=confidence, text_threshold=0.22, target_sizes=[(h, w)],
            )[0]
        return [Box(max(0, x1 / w), max(0, y1 / h), min(1, x2 / w), min(1, y2 / h), score)
                for (x1, y1, x2, y2), score in zip(output["boxes"].tolist(), output["scores"].tolist())
                if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h]


@lru_cache(maxsize=1)
def _grounder(folder: Path) -> Grounder:
    return Grounder(folder)


def _probe(folder: Path, jpeg: bytes, target: str, received_at: float) -> list[Box]:
    with _GROUND_LOCK:
        if time.monotonic() - received_at > _MAX_GROUND_AGE_S:
            return []
        return _grounder(folder).detect(jpeg, target)


def _gray(jpeg: bytes):
    import cv2
    import numpy as np

    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if jpeg else None


class OpticalTrack:
    """Luồng quang học hai chiều chỉ giữ điểm đang bám được trên hộp vừa xác nhận."""

    def __init__(self, jpeg: bytes, box: Box) -> None:
        import cv2
        import numpy as np

        self.box = box
        self.image = _gray(jpeg)
        self.points = None
        if self.image is not None:
            h, w = self.image.shape
            mask = np.zeros_like(self.image)
            mask[int(box.y1 * h):int(box.y2 * h), int(box.x1 * w):int(box.x2 * w)] = 255
            self.points = cv2.goodFeaturesToTrack(self.image, maxCorners=40, qualityLevel=0.015,
                                                  minDistance=4, mask=mask)

    def update(self, jpeg: bytes) -> Box | None:
        import cv2
        import numpy as np

        image = _gray(jpeg)
        if self.points is None or len(self.points) < 6 or image is None or image.shape != self.image.shape:
            return None
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(self.image, image, self.points, None)
        if moved is None or ok is None:
            return None
        back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(image, self.image, moved, None)
        if back is None or reverse_ok is None:
            return None
        consistent = (ok.ravel() != 0) & (reverse_ok.ravel() != 0)
        consistent &= np.linalg.norm((back - self.points).reshape(-1, 2), axis=1) <= 1.5
        if consistent.sum() < max(6, len(self.points) * 0.6):
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(self.points[consistent], moved[consistent],
                                                     ransacReprojThreshold=2.0)
        if matrix is None or inliers is None or inliers.sum() < max(6, consistent.sum() * 0.7):
            return None
        scale = np.hypot(matrix[0, 0], matrix[0, 1])
        if not 0.80 <= scale <= 1.25:
            return None
        h, w = image.shape
        b = self.box
        corners = np.array([[[b.x1 * w, b.y1 * h], [b.x1 * w, b.y2 * h],
                             [b.x2 * w, b.y1 * h], [b.x2 * w, b.y2 * h]]], dtype=np.float32)
        transformed = cv2.transform(corners, matrix)[0] / [w, h]
        x1, y1 = transformed.min(axis=0)
        x2, y2 = transformed.max(axis=0)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            return None
        self.box = Box(x1, y1, x2, y2, b.score)
        self.image = image
        self.points = moved[consistent][inliers.ravel().astype(bool)]
        return self.box


class Recovery:
    def __init__(self, folder: Path, target: str) -> None:
        self.folder = folder
        self.target = target
        self.task: asyncio.Task | None = None
        self.source: tuple[bytes, float] = (b"", 0.0)
        self.track: OpticalTrack | None = None
        self.next_probe = 0.0
        self.confirmed_at = 0.0
        self.disabled = False

    async def update(self, frame: bytes, captured: float) -> list[Box]:
        if self.disabled:
            return []
        if self.task is not None and self.task.done():
            task, self.task = self.task, None
            try:
                boxes = task.result()
                source, received = self.source
                if captured - received <= _MAX_GROUND_AGE_S:
                    best = unambiguous_box(boxes)
                    self.track = await asyncio.to_thread(OpticalTrack, source, best) if best else None
                    self.confirmed_at = received
            except Exception as exc:
                self.disabled, self.track = True, None
                logger.warning("Dò lại đồ gặp lỗi %s", type(exc).__name__)
                return []
        now = time.monotonic()
        if self.task is None and now >= self.next_probe:
            self.source = frame, captured
            self.task = asyncio.create_task(asyncio.to_thread(_probe, self.folder, frame, self.target, captured))
            self.next_probe = now + _VERIFY_S
        if self.track is None or captured - self.confirmed_at > _VERIFY_S + _MAX_GROUND_AGE_S:
            self.track = None
            return []
        box = await asyncio.to_thread(self.track.update, frame)
        if box is None:
            self.track = None
        return [box] if box else []

    async def reset(self) -> None:
        self.track = None
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
