"""Gỡ lỗi một lượt WS: mốc thời gian server nhận/gửi + chữ rút gọn gửi kèm cho kính in Serial.

Ghép với log kính để tách "chậm ở mạng" khỏi "chậm ở xử lý": `turn_start`, `turn_end` đo trên cùng đồng hồ server, trừ
đi thời gian giữ nút kính khai (`t_release_ms - t_press_ms`) ra phần đường lên bị dồn.
"""

import time

# Kính ghép khung text vào bộ đệm 1536 byte, dài hơn thì BỎ cả khung (mất `reply_end` là kính kẹt): chữ gỡ lỗi phải ngắn.
STT_MAX_BYTES = 240
TEXT_MAX_BYTES = 600


def clip(text: str, max_bytes: int) -> str:
    """Một dòng (trình đọc JSON của firmware không hiểu `\\n`), không quá `max_bytes` byte UTF-8."""
    flat = " ".join("".join(c if c.isprintable() else " " for c in text or "").split())
    raw = flat.encode("utf-8")
    if len(raw) <= max_bytes:
        return flat
    ellipsis = "…"
    return raw[:max_bytes - len(ellipsis.encode("utf-8"))].decode("utf-8", "ignore").rstrip() + ellipsis


class Marks:
    """Mốc của một lượt, tính bằng ms từ lúc nhận `turn_start`."""

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.start_wall = time.time()
        self.ms: dict[str, int] = {}
        self.image_bytes = 0
        self.audio_bytes = 0

    def mark(self, name: str, first_only: bool = False) -> None:
        if first_only and name in self.ms:
            return
        self.ms[name] = round((time.monotonic() - self.start) * 1000)

    def image(self, size: int) -> None:
        self.image_bytes = size
        self.mark("image")

    def audio(self, size: int) -> None:
        self.audio_bytes += size
        self.mark("audio_first", first_only=True)
        self.mark("audio_last")

    def record(self) -> dict:
        return {**self.ms, "image_bytes": self.image_bytes, "audio_bytes": self.audio_bytes}

    def line(self, turn: str, glasses: dict, stt: str, cues: list[str]) -> str:
        def at(name: str) -> str:
            return f"+{self.ms[name]}ms" if name in self.ms else "-"

        clock = time.strftime("%H:%M:%S", time.localtime(self.start_wall)) + f".{int(self.start_wall * 1000) % 1000:03d}"
        parts = [
            f"v2 mốc {turn} | turn_start {clock}",
            f"ảnh {at('image')} ({self.image_bytes} B)",
            f"audio {at('audio_first')}..{at('audio_last')} ({self.audio_bytes} B)",
            f"turn_end {at('turn_end')}",
            f"reply {at('reply')}",
            f"tiếng đầu {at('first_audio')}",
            f"reply_end {at('reply_end')}",
        ]
        press, release = glasses.get("t_press_ms"), glasses.get("t_release_ms")
        if isinstance(press, (int, float)) and isinstance(release, (int, float)) and "turn_end" in self.ms:
            hold = round(release - press)
            parts.append(f"giữ nút {hold}ms, đường lên trễ thêm {self.ms['turn_end'] - hold}ms")
        parts += [f"nghe='{stt}'", f"cues={','.join(cues) or '-'}"]
        return " | ".join(parts)
