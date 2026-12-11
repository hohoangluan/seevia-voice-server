"""GPU text-prompted detection for the live find lane."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2

    def iou(self, other: "Box") -> float:
        width = max(0, min(self.x2, other.x2) - max(self.x1, other.x1))
        height = max(0, min(self.y2, other.y2) - max(self.y1, other.y1))
        overlap = width * height
        union = self.area + other.area - overlap
        return overlap / union if union > 0 else 0.0


def unambiguous_box(boxes: list[Box]) -> Box | None:
    best = max(boxes, key=lambda box: box.score, default=None)
    if best and any(best.score - box.score < 0.10 and best.iou(box) < 0.25 for box in boxes):
        return None
    return best


def prompt_labels(target: str) -> list[str]:
    return [label.strip() for label in target.split(",")]


class Detector:
    """Một model dùng lại cho nhiều prompt. Bên gọi tuần tự hoá set_classes + predict."""

    def __init__(self, weights: Path, text_weights: Path | None = None, *,
                 size: int = 640, device: str = "cuda:0") -> None:
        if not weights.is_file() or (text_weights is not None and not text_weights.is_file()):
            raise FileNotFoundError("Thiếu bộ trọng số tìm đồ")
        import torch
        from ultralytics import YOLOE, YOLOWorld

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Tìm đồ realtime cần GPU CUDA")
        from ultralytics.data.augment import LetterBox

        self.target = None
        self.letterbox = LetterBox(new_shape=(size, size), auto=True, stride=32)
        self.world = text_weights is None
        if self.world:
            model = YOLOWorld(str(weights)).model
        else:
            model = YOLOE(str(weights)).model
        self.model = model.to(self.device).eval().fuse(verbose=False)
        self.model = self.model.half() if self.device.type == "cuda" else self.model.float()
        if text_weights is not None:
            from ultralytics.nn.text_model import MobileCLIPTS

            self.model.clip_model = MobileCLIPTS(self.device, str(text_weights))

    def set_target(self, target: str) -> None:
        if target == self.target:
            return
        import torch

        labels = prompt_labels(target)
        with torch.inference_mode():
            if self.world:
                self.model.set_classes(labels, cache_clip_model=True)
            else:
                embeddings = self.model.get_text_pe(labels, cache_clip_model=True)
                self.model.set_classes(labels, embeddings)
        self.num_classes = len(labels)
        self.target = target

    def detect(self, jpeg: bytes, target: str, confidence: float) -> list[Box]:
        import cv2
        import numpy as np
        import torch
        from ultralytics.utils import nms, ops

        if not jpeg:
            return []
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return []
        h, w = frame.shape[:2]
        image = self.letterbox(image=frame)
        rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        # Dùng cùng nn.Module khi đổi prompt. Predictor mặc định giữ một bản sao model riêng.
        with torch.inference_mode():
            self.set_target(target)
            dtype = next(self.model.parameters()).dtype
            tensor = torch.from_numpy(rgb).to(device=self.device, dtype=dtype).unsqueeze(0) / 255.0
            prediction = self.model(tensor)
            # YOLOE segment trả ((prediction, prototypes), features). Chỉ dùng hộp.
            if not self.world:
                prediction = prediction[0][0]
            det = nms.non_max_suppression(prediction, confidence, nc=self.num_classes, max_det=8,
                                          end2end=getattr(self.model, "end2end", False))[0]
            det[:, :4] = ops.scale_boxes(image.shape[:2], det[:, :4], (h, w))
            det[:, [0, 2]] /= w
            det[:, [1, 3]] /= h
            return [Box(*row) for row in det[:, :5].cpu().tolist()]
