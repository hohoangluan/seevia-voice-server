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

    @property
    def narrow(self) -> bool:
        return min(self.x2 - self.x1, self.y2 - self.y1) < 0.04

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
        if not jpeg:
            return []
        self.set_target(target)
        return _predict(self.model, self.device, self.letterbox, jpeg, confidence,
                        self.num_classes, segment=not self.world)


# Chỉ khớp toàn bộ prompt đã đo. "water bottle" và "red backpack" không được
# rút gọn thành "bottle" hay "backpack" vì sẽ bỏ mất yêu cầu riêng của người dùng.
COMMON_TARGETS = {
    "cup, drinking glass": ("cup", 0.55),
    "chair": ("chair", 0.65),
    "bottle": ("bottle", 0.60),
    "bowl": ("bowl", 0.45),
    "backpack": ("backpack", 0.50),
    "handbag": ("handbag", 0.50),
    "cell phone": ("cell phone", 0.50),
    "laptop": ("laptop", 0.45),
    "book": ("book", 0.60),
    "remote control": ("remote", 0.65),
    "spoon": ("spoon", 0.45),
}


_CONTINUE_CONFIDENCE = 0.40


def continuing_boxes(boxes: list[Box], target: str, previous: Box) -> list[Box]:
    """Chỉ bù nhịp tụt điểm khi vật vẫn được nhận dạng trong chính ảnh mới."""
    threshold = COMMON_TARGETS[target][1]
    strong = [b for b in boxes if b.score > threshold]
    if strong:
        return strong
    # Không dùng hộp yếu để kết thúc phiên khi vật đã ở giữa và lấp đầy khung.
    matches = [b for b in boxes if b.score > _CONTINUE_CONFIDENCE and b.iou(previous) >= 0.50
               and not (0.42 <= b.center_x <= 0.58 and b.area >= 0.18)]
    return matches if len(matches) == 1 else []


class CommonDetector:
    """Bộ dò COCO cố định, dùng lại cùng trọng số khi đổi loại vật."""

    def __init__(self, weights: Path) -> None:
        if not weights.is_file():
            raise FileNotFoundError(weights)
        import torch
        from ultralytics import YOLO
        from ultralytics.data.augment import LetterBox

        self.device = torch.device("cuda:0")
        self.letterbox = LetterBox(new_shape=(640, 640), auto=True, stride=32)
        model = YOLO(str(weights)).model
        self.ids = {name: i for i, name in model.names.items()}
        if not all(label in self.ids for label, _ in COMMON_TARGETS.values()):
            raise ValueError("Trọng số tìm đồ thiếu lớp COCO")
        self.model = model.to(self.device).eval().fuse(verbose=False).half()

    def detect(self, jpeg: bytes, target: str, previous: Box | None = None) -> list[Box]:
        label, confidence = COMMON_TARGETS[target]
        score = confidence if previous is None else _CONTINUE_CONFIDENCE
        boxes = _predict(self.model, self.device, self.letterbox, jpeg, score,
                         len(self.ids), class_id=self.ids[label])
        return boxes if previous is None else continuing_boxes(boxes, target, previous)


def _predict(model, device, letterbox, jpeg: bytes, confidence: float, nc: int, *,
             segment: bool = False, class_id: int | None = None) -> list[Box]:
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
    image = letterbox(image=frame)
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    # Dùng cùng nn.Module khi đổi prompt. Predictor mặc định giữ một bản sao model riêng.
    with torch.inference_mode():
        dtype = next(model.parameters()).dtype
        tensor = torch.from_numpy(rgb).to(device=device, dtype=dtype).unsqueeze(0) / 255.0
        prediction = model(tensor)
        # YOLOE segment trả ((prediction, prototypes), features). Chỉ dùng hộp.
        if segment:
            prediction = prediction[0][0]
        det = nms.non_max_suppression(prediction, confidence, nc=nc, max_det=100 if class_id is not None else 8,
                                      end2end=getattr(model, "end2end", False))[0]
        if class_id is not None:
            # Các lớp khác có thể chiếm cả tám vị trí đầu.
            det = det[det[:, 5] == class_id][:8]
        det[:, :4] = ops.scale_boxes(image.shape[:2], det[:, :4], (h, w))
        det[:, [0, 2]] /= w
        det[:, [1, 3]] /= h
        return [Box(*row) for row in det[:, :5].cpu().tolist()]
