"""Dựng clip cảnh báo ngoài đường gửi WebSocket."""

import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from live import camera_caps, protocol
from pipeline import adpcm

logger = logging.getLogger("blind_assist")

# Nhãn từ hazard._CLASSES và hazard_obstacle_classes.json.
_NAMES = {
    "person": "Người", "bicycle": "Xe đạp", "car": "Ô tô", "motorbike": "Xe máy",
    "bus": "Xe buýt", "truck": "Xe tải", "dog": "Chó", "traffic_light": "Đèn giao thông",
    "hydrant": "Trụ cứu hỏa", "fire_hydrant": "Trụ cứu hỏa", "stop_sign": "Biển báo",
    "parking_meter": "Trụ đỗ xe", "bench": "Ghế dài", "chair": "Ghế", "plant": "Cây",
    "reflective_cone": "Cọc tiêu", "ashcan": "Thùng rác", "warning_column": "Cọc cảnh báo",
    "spherical_roadblock": "Trụ chắn", "pole": "Cột", "tricycle": "Xe ba bánh",
    # Nhãn trong nhà chỉ Gemma gán (live/hazard_label.py).
    "bag": "Túi", "table": "Bàn", "screen": "Màn hình", "door": "Cửa", "stairs": "Cầu thang", "cabinet": "Tủ",
    "bed": "Giường", "fan": "Quạt",
}
_UNKNOWN = "Vật cản"
_DIRECTIONS = {"left": " bên trái", "center": " phía trước", "right": " bên phải", "": ""}
_STOP = "Dừng lại!"
_OBJECT_LINES = tuple(dict.fromkeys(
    f"{name}{direction}." for name in (*_NAMES.values(), _UNKNOWN) for direction in _DIRECTIONS.values()
))
STATIC_SPEECH = (_STOP, *_OBJECT_LINES)

_LIMIT_SAMPLES = int(1.5 * adpcm.SAMPLE_RATE) // adpcm.SAMPLES_PER_BLOCK * adpcm.SAMPLES_PER_BLOCK
_GAP = bytes(2 * int(0.03 * adpcm.SAMPLE_RATE))


def _beep(urgent: bool) -> bytes:
    if not urgent:
        wav = Path(__file__).resolve().parents[2] / "assets/cues/hazard_1.wav"
        pcm, rate, _ = adpcm.decode_wav(wav.read_bytes())
        return pcm[:int(0.08 * rate)].astype("<i2").tobytes()
    # Một nhịp 80 ms, cao dần để phân biệt mức 3 với bíp cố định.
    t = np.arange(int(0.08 * adpcm.SAMPLE_RATE)) / adpcm.SAMPLE_RATE
    phase = 2 * np.pi * (950 * t + 3750 * t**2)
    envelope = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.008)
    return (12000 * envelope * np.sin(phase)).astype("<i2").tobytes()


_BEEPS = {False: _beep(False), True: _beep(True)}
_BEEP_CLIPS = {urgent: adpcm.encode_blocks(pcm) for urgent, pcm in _BEEPS.items()}
_clips: dict[tuple[int, str], bytes] = {}


def _trim(pcm: bytes) -> bytes:
    samples = np.frombuffer(pcm, dtype="<i2")
    voiced = np.flatnonzero(np.abs(samples.astype(np.int32)) > 250)
    if not len(voiced):
        return b""
    margin = int(0.008 * adpcm.SAMPLE_RATE)
    return samples[max(0, voiced[0] - margin):voiced[-1] + margin + 1].tobytes()


# Câu cảnh báo phải nghe rõ ngay lần đầu: chỉ nói nhanh hơn tối đa 1,15 lần để gần ngân sách 1,5 s; câu dài hơn thì
# để clip dài thêm (mức 3 "Dừng lại! Xe máy bên trái." ~1,7 s) thay vì nén lời tới mức khó nghe.
_MAX_STRETCH = 1.15


def _encode(level: int, speech: bytes) -> bytes:
    prefix = _BEEPS[level >= 3] + _GAP
    budget = _LIMIT_SAMPLES - len(prefix) // 2
    samples_in = len(speech) // 2
    if samples_in > budget:
        # Giữ cao độ và nói đủ từ khi câu dài hơn ngân sách clip.
        from librosa.effects import time_stretch

        rate = min(_MAX_STRETCH, samples_in / budget)
        samples = np.frombuffer(speech, dtype="<i2").astype(np.float32) / 32768
        faster = time_stretch(samples, rate=rate, n_fft=512)
        speech = (np.clip(faster, -1, 1) * 32767).astype("<i2").tobytes()
    return adpcm.encode_blocks(prefix + speech)


def warm(load_phrase: Callable[[str], bytes]) -> None:
    """Nạp từng clip hoàn chỉnh. Phiên đang chạy luôn có thể lấy bíp ngay."""
    started = time.monotonic()
    try:
        stop = _trim(load_phrase(_STOP))
    except Exception:
        logger.exception("Không dựng được lời dừng cho cảnh báo")
        stop = b""
    for line in _OBJECT_LINES:
        try:
            speech = _trim(load_phrase(line))
            if speech:
                _clips[2, line] = _encode(2, speech)
                if stop:
                    _clips[3, line] = _encode(3, stop + _GAP + speech)
        except Exception:
            logger.exception("Không dựng được clip cảnh báo: %s", line)
    logger.info("Dựng sẵn %d/%d clip cảnh báo (%.2fs, %d byte ADPCM)", len(_clips),
                2 * len(_OBJECT_LINES), time.monotonic() - started, sum(map(len, _clips.values())))


def clip(level: int, direction: str | None, kind: str | None) -> bytes:
    """Tra clip đã dựng, không I/O, mã hóa hay gọi TTS trên đường gửi."""
    if level < 2:
        return _BEEP_CLIPS[False]
    line = f"{_NAMES.get(kind, _UNKNOWN)}{_DIRECTIONS.get(direction, '')}."
    return _clips.get((level, line), _BEEP_CLIPS[level >= 3])


async def send(ws, level: int, direction: str | None, kind: str | None) -> None:
    data = clip(level, direction, kind)
    frame = protocol.urgent_audio if camera_caps.of(ws).urgent_audio else protocol.audio
    await ws.send_bytes(frame(data))
