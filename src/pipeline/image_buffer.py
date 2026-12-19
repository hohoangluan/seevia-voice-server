"""Image Buffer (§6): ảnh lúc bấm nút, giữ trong RAM theo `(device, turn)`, hạn 30 s.

Từ 17/12 kính được gửi tới `TURN_IMAGE_MAX` ảnh trong một lượt (lúc bấm rồi trong lúc nói). `get()` trả ảnh tốt nhất:
ảnh mới nhất nếu đủ nét, không thì ảnh nét hơn hẳn (xem `_pick`). Chỉ chấm độ nét khi lượt có từ hai ảnh.

Ảnh tới TRƯỚC audio, nên mọi bước tiền xử lý (giải mã, thu nhỏ cho Gemma) chạy
ngay lúc ảnh vào, ở thread nền — khi bản ghi cuối xong thì ảnh đã sẵn, không
nằm trên đường chờ. Không ghi đĩa (spec: không lưu ảnh giấy tờ).
"""

import io
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from PIL import Image

import config

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="image-prep")
logger = logging.getLogger("blind_assist")


def resize_jpeg(jpeg: bytes, max_side: int, quality: int = 85) -> bytes:
    """JPEG -> JPEG có cạnh dài <= `max_side`. Ảnh đã đủ nhỏ thì trả nguyên.

    `draft()` bảo libjpeg giải mã thẳng ở tỉ lệ 1/2, 1/4, 1/8 (DCT scaling)
    thay vì giải trọn 1600x1200 rồi mới thu nhỏ: UXGA -> 896 nhanh hơn ~3 lần.
    """
    img = Image.open(io.BytesIO(jpeg))
    if max(img.size) <= max_side:
        return jpeg
    img.draft("RGB", (max_side, max_side))
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.BILINEAR)
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality)
    return out.getvalue()


class Entry:
    __slots__ = ("jpeg", "arrived_at", "_llm", "_sharp")

    def __init__(self, jpeg: bytes) -> None:
        self.jpeg = jpeg
        self.arrived_at = time.monotonic()
        self._llm: Future = _POOL.submit(self._prepare)
        self._sharp: Future | None = None

    def score_soon(self) -> None:
        if self._sharp is None:
            from pipeline import image_quality  # cv2 nạp chậm: chỉ cần khi lượt có nhiều ảnh

            self._sharp = _POOL.submit(image_quality.jpeg_sharpness, self.jpeg)

    def sharpness(self) -> float:
        self.score_soon()
        try:
            return self._sharp.result()
        except Exception:  # noqa: BLE001 - ảnh hỏng không thắng ảnh nào
            return -1.0

    def _prepare(self) -> bytes:
        try:
            return resize_jpeg(self.jpeg, config.LLM_IMAGE_MAX_SIDE)
        except Exception:  # noqa: BLE001 - ảnh hỏng: để Gemma tự nói không thấy gì
            return self.jpeg

    def prepared(self) -> bool:
        return self._llm.done()

    def llm_jpeg(self) -> bytes:
        """Bản đã thu nhỏ cho Gemma (chờ nếu thread nền chưa xong)."""
        return self._llm.result()


def _pick(entries: list[Entry]) -> Entry:
    """Ảnh mới nhất nếu đủ nét; chưa đủ thì ảnh nét hơn nó ít nhất TURN_IMAGE_SHARPER lần (nếu có)."""
    latest = entries[-1]
    if len(entries) == 1:
        return latest
    scores = [entry.sharpness() for entry in entries]
    best = max(range(len(entries)), key=scores.__getitem__)
    keep = scores[-1] >= config.TURN_IMAGE_SHARP_OK or scores[best] < scores[-1] * config.TURN_IMAGE_SHARPER
    choice = len(entries) - 1 if keep else best
    logger.info("ảnh lượt: chọn %d/%d (độ nét %s)", choice + 1, len(entries), " ".join(f"{v:.2f}" for v in scores))
    return entries[choice]


class _Slot:
    __slots__ = ("entries", "choice")

    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self.choice: tuple[int, Entry] | None = None  # (số ảnh lúc chọn, ảnh đã chọn)


class ImageBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], _Slot] = {}
        # Sự kiện "ảnh đã tới", kèm lúc tạo để dọn cả những lượt không bao giờ có ảnh.
        self._arrived: dict[tuple[str, str], tuple[threading.Event, float]] = {}

    def _event(self, key: tuple[str, str]) -> threading.Event:
        item = self._arrived.get(key)
        if item is None:
            item = self._arrived[key] = (threading.Event(), time.monotonic())
        return item[0]

    def _prune(self, now: float) -> None:
        ttl = config.IMAGE_BUFFER_TTL_S
        for key in [k for k, slot in self._entries.items() if now - slot.entries[-1].arrived_at > ttl]:
            del self._entries[key]
        for key in [k for k, (_, t) in self._arrived.items() if now - t > ttl]:
            del self._arrived[key]

    def put(self, device: str, turn: str, jpeg: bytes) -> Entry:
        """Thêm một ảnh của lượt, giữ `TURN_IMAGE_MAX` ảnh mới nhất."""
        entry = Entry(jpeg)
        with self._lock:
            self._prune(entry.arrived_at)
            slot = self._entries.get((device, turn))
            if slot is None:
                slot = self._entries[(device, turn)] = _Slot()
            slot.entries = [*slot.entries, entry][-config.TURN_IMAGE_MAX:]
            slot.choice = None
            several = len(slot.entries) > 1
            entries = slot.entries
            self._event((device, turn)).set()
        if several:
            for item in entries:  # chấm nền ngay khi có ảnh thứ hai: lúc router cần thì đã xong
                item.score_soon()
        return entry

    def count(self, device: str, turn: str) -> int:
        with self._lock:
            slot = self._entries.get((device, turn))
            return len(slot.entries) if slot is not None else 0

    def get(self, device: str, turn: str) -> Entry | None:
        with self._lock:
            slot = self._entries.get((device, turn))
            if slot is None or time.monotonic() - slot.entries[-1].arrived_at > config.IMAGE_BUFFER_TTL_S:
                return None
            entries, choice = slot.entries, slot.choice
        if choice is not None and choice[0] == len(entries):
            return choice[1]
        picked = _pick(entries)  # ngoài khoá: chờ chấm độ nét vài ms
        with self._lock:
            if slot.entries is entries:
                slot.choice = (len(entries), picked)
        return picked

    def wait(self, device: str, turn: str, timeout: float) -> Entry | None:
        """Chờ ảnh của lượt này tới (kính gửi ảnh và audio tuần tự)."""
        entry = self.get(device, turn)
        if entry is not None or timeout <= 0:
            return entry
        with self._lock:
            event = self._event((device, turn))
        event.wait(timeout)
        return self.get(device, turn)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._arrived.clear()


image_buffer = ImageBuffer()
