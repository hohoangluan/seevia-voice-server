import asyncio
import json
import time

import numpy as np
import pytest

import config
from lanes import nav_live
from live import camera_caps, hazard, hazard_audio, protocol
from live.device_session import DeviceSession
from live.ws_adapter import LiveSocket
from pipeline import adpcm, phrases


def test_warm_all_hazard_clips_and_decode(monkeypatch):
    monkeypatch.setattr(hazard_audio, "_clips", {})
    # Giả lập PCM đã dựng, có khoảng lặng đầu và cuối.
    t = np.arange(7200) / adpcm.SAMPLE_RATE
    tone = (7000 * np.sin(2 * np.pi * 440 * t)).astype("<i2").tobytes()
    used = []

    def load(line):
        used.append(line)
        return bytes(400) + tone + bytes(400)

    assert hazard_audio.clip(3, "center", "motorbike") == hazard_audio._BEEP_CLIPS[True]
    assert hazard_audio.clip(1, "left", "car") == hazard_audio._BEEP_CLIPS[False]
    assert hazard_audio._BEEP_CLIPS[True] != hazard_audio._BEEP_CLIPS[False]
    hazard_audio.warm(load)
    assert tuple(used) == hazard_audio.STATIC_SPEECH
    assert len(hazard_audio._clips) == 2 * (len(used) - 1)
    for clip in hazard_audio._clips.values():
        assert len(clip) % adpcm.BLOCK_ALIGN == 0
        pcm = adpcm.decode_blocks(clip)
        # Lời chỉ nhanh hơn tối đa _MAX_STRETCH lần; câu dài thì clip dài thêm thay vì khó nghe.
        assert len(pcm) <= 2.2 * adpcm.SAMPLE_RATE
        assert np.any(pcm[:1280]) and np.any(pcm[2000:])
    assert hazard_audio.clip(3, "center", "motorbike") == hazard_audio._clips[3, "Xe máy phía trước."]
    assert hazard_audio.clip(2, "left", "pole") == hazard_audio._clips[2, "Cột bên trái."]
    assert hazard_audio.clip(3, None, "unknown") == hazard_audio._clips[3, "Vật cản."]


def test_long_speech_is_not_squeezed_past_max_stretch():
    rate = adpcm.SAMPLE_RATE
    speech = (6000 * np.sin(2 * np.pi * 300 * np.arange(int(2.0 * rate)) / rate)).astype("<i2").tobytes()
    pcm = adpcm.decode_blocks(hazard_audio._encode(3, speech))
    # 2,0 s lời / 1,15 = ~1,74 s, cộng bíp + khoảng lặng: dài hơn 1,5 s nhưng không bị cắt hay nén quá tay.
    assert 1.6 * rate < len(pcm) < 2.0 * rate


def test_hazard_phrase_cache_reuses_pcm(tmp_path, monkeypatch):
    pcm = bytes(16000)
    calls = []

    def synthesize(line):
        calls.append(line)
        yield pcm

    monkeypatch.setattr(phrases.tts, "synthesize_stream", synthesize)
    assert phrases._hazard_phrase("Cột bên trái.") == pcm
    assert phrases._hazard_phrase("Cột bên trái.") == pcm
    assert calls == ["Cột bên trái."]
    assert len(list(tmp_path.glob("tts_phrases/hazard/*.pcm"))) == 1


def test_startup_prerenders_hazard_in_background(monkeypatch):
    monkeypatch.setattr(config, "TTS_PRERENDER", True)
    monkeypatch.setattr(phrases, "collect", lambda _: ())

    async def go():
        loop = asyncio.get_running_loop()
        warmed = asyncio.Event()

        def warm(load):
            assert load is phrases._hazard_phrase
            loop.call_soon_threadsafe(warmed.set)

        monkeypatch.setattr(hazard_audio, "warm", warm)
        assert phrases.warm() == 0
        await asyncio.wait_for(warmed.wait(), 1)

    asyncio.run(go())


@pytest.mark.parametrize("urgent,kind", [(True, 0x05), (False, 0x02)])
def test_session_hazard_uses_one_frame_and_refreshes_quiet_window(monkeypatch, urgent, kind):
    monkeypatch.setattr(nav_live, "HAZARD_QUIET_S", 0.04)
    rendered = b"x" * adpcm.BLOCK_ALIGN
    monkeypatch.setattr(hazard_audio, "_clips", {(3, "Xe máy phía trước."): rendered})

    async def go():
        frames = []
        ended = asyncio.Event()

        class WS:
            async def send_text(self, data):
                frames.append(data)

            async def send_bytes(self, data):
                frames.append(data)

        session = DeviceSession(WS(), None)
        session.camera = camera_caps.parse({"urgent_audio": urgent})
        session._kick_results = ended.set
        session._phone_events.append((time.monotonic(), {"type": "sms"}))
        assert session._announcement_ready()
        ws = LiveSocket(session._send_live_text, session.send_bytes, audio_lock=session._audio_lock, camera=session.camera)
        alert = hazard.Hazard(3, "center", "motorbike")
        async with session._audio_lock:
            await asyncio.wait_for(nav_live._send_hazard(ws, alert), 0.5)
            first_timer = session._hazard_timer
            assert first_timer is not None
            assert not session._announcement_ready()
            await asyncio.wait_for(nav_live._send_hazard(ws, alert), 0.5)
            assert first_timer.cancelled()
            assert session._hazard_timer is not first_timer
        await asyncio.wait_for(ended.wait(), 0.5)
        assert session._hazard_timer is None
        assert session._announcement_ready()
        assert frames == [bytes([kind]) + rendered] * 2

    asyncio.run(go())
