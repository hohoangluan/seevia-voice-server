"""Khung lệnh `WS /v2/live` (§5.3). Kính chỉ làm đúng lệnh vừa nhận."""

import json
from typing import Literal

FRAME_JPEG = 0x01  # kính -> server: 0x01 + JPEG
FRAME_AUDIO = 0x02  # server -> kính: 0x02 + khối ADPCM
# Khoá đặc biệt trong khung debug det/ocr: JPEG server vừa xử lý, chỉ dành cho người xem (`WS /v2/observe`),
# `DeviceSession.emit_debug` gỡ nó ra trước khi gửi đi đâu khác.
DEBUG_JPEG = "_jpeg"


def cam(size: str, fps: int, quality: int = 12, *, mode: Literal["nav", "ocr"]) -> str:
    return json.dumps({"t": "cam", "size": size, "fps": fps, "quality": quality, "mode": mode})


def capture(size: str = "uxga") -> str:
    return json.dumps({"t": "capture", "size": size})


def cue(cue_id: str) -> str:
    return json.dumps({"t": "cue", "id": cue_id})


def hazard(level: int, direction: str, kind: str) -> str:
    return json.dumps({"t": "hazard", "level": level, "dir": direction, "kind": kind})


def end() -> str:
    return json.dumps({"t": "end"})


def audio(chunk: bytes) -> bytes:
    return bytes([FRAME_AUDIO]) + chunk


def parse_frame(data: bytes) -> bytes | None:
    """Khung nhị phân của kính -> JPEG, hoặc `None` nếu không phải khung ảnh."""
    if len(data) > 1 and data[0] == FRAME_JPEG:
        return data[1:]
    return None
