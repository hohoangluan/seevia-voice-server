"""Gemma UIT kiểm nhãn hộp vật cản; YOLO vẫn giữ vị trí, mức và thời điểm báo.

YOLO `ft_11s` học ảnh đường phố nên trong nhà gán bừa (ba lô "dog", sàn gạch "car" 0,96). Đo 17/12 trên 150 hộp khung kính
thật: nhãn sai 128 -> 20; 250 vật thật ngoài đường: giữ đúng 241, không vật nào bị coi là trống; p50/p90 273/301 ms
(`evaluations/results/gemma_label_2026-12-17/`).

- Có nhãn chắc: hộp mang nhãn của Gemma (kể cả khi khác YOLO).
- Có vật mà không rõ là gì, hoặc chưa kiểm xong: "object", vẫn báo mức 2 và 3 ("Vật cản phía trước.").
- Chỉ có sàn, tường, đốm sáng: bỏ hộp, cho tới khi hộp lớn lên rõ rệt.
Gemma lỗi hay chậm thì cảnh báo chạy như khi không có bước này, chỉ không nêu tên vật.
"""

import asyncio
import logging
import time

import cv2
import numpy as np

import config
from models.llm.client import LLMError, classify_box

logger = logging.getLogger("blind_assist")

OBJECT = "object"
_STREET = {
    "person": "person", "bicycle": "vehicle", "motorbike": "vehicle", "car": "vehicle", "bus": "vehicle",
    "truck": "vehicle", "tricycle": "vehicle", "dog": "person", "chair": "static", "bench": "static", "plant": "static",
    "pole": "static", "warning_column": "static", "reflective_cone": "static", "spherical_roadblock": "static",
    "ashcan": "static", "fire_hydrant": "static", "stop_sign": "static", "traffic_light": "static",
    "parking_meter": "static",
}
_INDOOR = ("bag", "table", "screen", "door", "stairs", "cabinet", "bed", "fan")
_UNKNOWN, _NOTHING = "unknown_object", "nothing"
CHOICES = [*_STREET, *_INDOOR, _UNKNOWN, _NOTHING]

_PROMPT = (
    "This is a blind pedestrian's camera frame with one red detection box. The detector's label is often wrong, so judge "
    "only from the pixels.\n"
    "What is the main physical object inside the red box? Answer with one label: person, bicycle, motorbike (also scooter), "
    "car, bus, truck, tricycle, dog, chair, bench, plant, pole, warning_column (bollard), reflective_cone, "
    "spherical_roadblock, ashcan (trash bin), fire_hydrant, stop_sign, traffic_light, parking_meter, bag (also backpack), "
    "table, screen (monitor, laptop, phone), door, stairs, cabinet, bed, fan.\n"
    "Answer unknown_object if a real object is there but it is not in the list or you are not sure what it is (cable, "
    "hammock, cup, small item).\n"
    "Answer nothing if it is only floor, ground, wall, sky, shadow, reflection, light spots or a tile line."
)

_INFLIGHT = 2          # khoá UIT dùng chung
_MIN_AREA = 0.01
_AGAIN_S = 2.0         # kiểm lại vật còn trong khung
_RETRY_S = 0.5
_EMPTY_S = 4.0         # kết luận "trống" hết hạn nếu không được kiểm lại
_HOLD_S = 0.8          # hộp mới trùm gần hết khung chờ Gemma tối đa chừng này trước bíp đầu
_DOWN_S = 5.0          # Gemma lỗi: nghỉ rồi thử lại


def _draw(jpeg: bytes, box) -> bytes:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Khung kiểm nhãn không hợp lệ")
    h, w = image.shape[:2]
    cv2.rectangle(image, (int(box[0] * w), int(box[1] * h)), (int(box[2] * w), int(box[3] * h)), (0, 0, 255), 2)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Không mã hoá được khung kiểm nhãn")
    return data.tobytes()


class LabelChecker:
    """Một phiên nav. `offer` gọi sau mỗi khung, không bao giờ chờ mạng."""

    def __init__(self, classify=None) -> None:
        self._classify = classify or classify_box
        self._tasks: set[asyncio.Task] = set()
        self._down_until = -float("inf")

    def hold_s(self, now: float) -> float:
        """Vật mới được chờ kết quả kiểm nhãn bao lâu; Gemma đang lỗi thì không chờ."""
        return 0.0 if now < self._down_until else _HOLD_S

    def offer(self, jpeg: bytes, result, now: float) -> None:
        if now < self._down_until:
            return
        waiting = [c for c in getattr(result, "candidates", ()) if self._due(c, now)]
        waiting.sort(key=lambda c: (c.track.name is None, c.track.level, c.det.area), reverse=True)
        for c in waiting[:max(0, _INFLIGHT - len(self._tasks))]:
            track = c.track
            track.asking, track.asked = True, now
            task = asyncio.create_task(self._ask(jpeg, track, c.det.box, c.det.area, now))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    @staticmethod
    def _due(c, now: float) -> bool:
        track = c.track
        if track.asking or c.det.area < _MIN_AREA:
            return False
        return now - track.asked >= (_RETRY_S if track.name is None and not track.empty_area else _AGAIN_S)

    async def _ask(self, jpeg: bytes, track, box, area: float, asked: float) -> None:
        started = time.monotonic()
        try:
            async with asyncio.timeout(config.HAZARD_LABEL_TIMEOUT_S):
                image = await asyncio.to_thread(_draw, jpeg, box)
                label, confidence = await self._classify(_PROMPT, image, CHOICES)
            self._apply(track, label, confidence, area, asked)
            logger.info("kiểm nhãn vật cản: YOLO %s -> %s (%.2f) %.0f ms", track.yolo, label, confidence,
                        (time.monotonic() - started) * 1000)
        except (LLMError, TimeoutError, ValueError) as exc:
            self._down_until = asked + _DOWN_S
            logger.warning("kiểm nhãn vật cản: Gemma lỗi (%s), nghỉ %.0f s", type(exc).__name__, _DOWN_S)
        finally:
            track.asking = False
            track.wait_until = -float("inf")

    @staticmethod
    def _apply(track, label: str, confidence: float, area: float, asked: float) -> None:
        if label == _NOTHING and confidence >= config.HAZARD_LABEL_EMPTY_MIN:
            track.name, track.physical, track.empty_area = None, None, area
            track.empty_until = asked + _EMPTY_S
        else:
            track.empty_area, track.empty_until = 0.0, -float("inf")
            if label in _STREET and confidence >= config.HAZARD_LABEL_MIN:
                track.accept(label, label, _STREET[label])
            elif label in _INDOOR and confidence >= config.HAZARD_LABEL_MIN:
                track.accept(label, "chair", "static")  # luật khoảng cách của một vật tĩnh cỡ người
            else:
                track.name, track.physical = OBJECT, None

    async def close(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def make() -> LabelChecker | None:
    if not (config.HAZARD_LABEL and config.FIND_GEMMA_BASE_URL and config.HAZARD_LOGIC == "area" and config.HAZARD_AREA_V2):
        return None
    return LabelChecker()

