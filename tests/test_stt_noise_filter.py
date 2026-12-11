"""Lỗi kính thật 08/12: chữ STT bịa từ tạp âm, VAD bỏ sót lời, tên không có trong danh bạ."""

import asyncio
import wave

import numpy as np
import pytest

import config
from lanes import phone, phone_tools
from pipeline import pending_action, final_router, intent_early, stt, stt_filter, turn, turn_audit, vad
from pipeline.intent_early import Decision
from pipeline.stt_stream import StreamingTranscriber


@pytest.mark.parametrize("text", ["Đây", "Đấy.", "đây đây", "<", "", "Trong đó", "Ờ", "Và"])
def test_noise_only_text_is_noise(text):
    assert stt_filter.is_noise(text)


@pytest.mark.parametrize("text", ["Có", "Không", "Ừ", "Dừng", "Tắt", "Thôi", "Rồi", "Mẹ", "Cấp cứu", "Gọi cho mẹ",
                                  "Đây là tờ bao nhiêu", "Đọc cái này"])
def test_real_short_answers_are_kept(text):
    assert not stt_filter.is_noise(text)


@pytest.mark.parametrize("text, lp, ok", [
    ("Bật cảnh báo vật cản", -0.4, True),
    ("Và tiếp tục", -2.05, False),   # chữ bịa nhiều từ cao nhất trên tạp âm mô phỏng
    ("Đây", -0.1, False),            # từ đệm: không bao giờ nhận
    ("Không", -3.0, False),          # tạp âm thuần cho một token -2,9…-3,6
    ("Dừng", -0.5, True),
    ("Gọi cho mẹ", None, False),     # không có điểm tin cậy
])
def test_fallback_needs_confidence(text, lp, ok):
    assert stt_filter.accept_fallback(text, lp) is ok


class _Silent:
    """Detector Silero giả: không bao giờ báo tiếng."""

    def accept_waveform(self, _):
        pass

    def is_speech_detected(self):
        return False

    def empty(self):
        return True


def _transcriber(level: float, seconds: float = 1.0):
    pcm = (np.random.default_rng(0).standard_normal(int(16000 * seconds)) * level * 32767).clip(-32768, 32767)
    t = StreamingTranscriber("audio/pcm", vad=vad.Segmenter(_Silent()), dual=False)
    t._format, t._header_done = 1, True  # PCM16 thô
    t.feed(pcm.astype("<i2").tobytes())
    return t


def test_fallback_decodes_when_vad_misses_audible_speech(monkeypatch):
    seen = []

    def scored(samples, hotwords=None):
        seen.append(len(samples))
        return "BẬT CẢNH BÁO VẬT CẢN", -0.3

    monkeypatch.setattr(stt, "decode_scored", scored)
    t = _transcriber(0.05)  # ~ -26 dBFS như lượt t106f-1
    assert not t.has_speech
    assert t.fallback() == "Bật cảnh báo vật cản"
    assert seen == [16000]
    assert t.fallback_info == ("Bật cảnh báo vật cản", -0.3, True)


def test_fallback_skips_true_silence_and_rejects_noise_words(monkeypatch):
    calls = []
    monkeypatch.setattr(stt, "decode_scored", lambda s, h=None: calls.append(1) or ("ĐÂY", -0.2))
    assert _transcriber(0.0005).fallback() == ""  # ~ -66 dBFS: im thật, không giải
    assert calls == []
    t = _transcriber(0.05)
    assert t.fallback() == ""
    assert t.fallback_info == ("Đây", -0.2, False)


# ── cả lượt: chữ bịa không tới bộ phân loại ──────────────────────────────────────

class _Rec:
    def __init__(self, text, probs):
        self.text, self.probs = text, probs

    def create_stream(self, *_):
        rec = self

        class S:
            result = type("R", (), {"text": rec.text, "ys_log_probs": rec.probs})()

            def accept_waveform(self, rate, samples):
                pass
        return S()

    def decode_stream(self, stream):
        pass


def _run_turn(monkeypatch, text, probs, *, vad_speech: bool, device_state=None):
    classified = []

    async def classify(t, device=None):
        classified.append(t)
        return None

    monkeypatch.setattr(stt, "_load_asr", lambda: _Rec(text, probs))
    monkeypatch.setattr(intent_early.classifier, "available", lambda: True)
    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    monkeypatch.setattr(vad, "available", lambda: True)
    monkeypatch.setattr(vad, "_make_detector",
                        (lambda: type("D", (_Silent,), {"is_speech_detected": lambda self: True})()) if vad_speech
                        else _Silent)
    monkeypatch.setattr(config, "VAD_EARLY_FINAL", False)
    result = asyncio.run(turn.run("kinh-loc", "t-loc", "audio/wav", _wav_body(),
                                  device_state=device_state or {}))
    return result, classified


async def _wav_body():
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as fh:
        fh.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        fh.writeframes((np.random.default_rng(1).standard_normal(16000) * 0.05 * 32767).astype("<i2").tobytes())
    yield buf.getvalue()


def test_turn_drops_hallucinated_day(monkeypatch):
    result, classified = _run_turn(monkeypatch, "ĐÂY", [-1.9], vad_speech=True)
    assert result.source == "no_speech" and result.transcript == ""
    assert result.reply.cues == ["no_speech"]
    assert classified == []


def test_turn_recovers_command_vad_missed(monkeypatch):
    result, classified = _run_turn(monkeypatch, "TẮT CẢNH BÁO VẬT CẢN", [-0.2] * 5, vad_speech=False)
    assert result.transcript == "Tắt cảnh báo vật cản"
    assert result.source != "no_speech"


def test_turn_fallback_rejects_low_confidence(monkeypatch):
    result, classified = _run_turn(monkeypatch, "VÀ TIẾP TỤC", [-2.1] * 3, vad_speech=False)
    assert result.source == "no_speech" and classified == []


def test_long_press_with_vad_silence_ignores_unmatched_text_during_active_mode(monkeypatch):
    result, classified = _run_turn(monkeypatch, "DƯƠNG CHÍ PHƯỢNG", [-0.2] * 3, vad_speech=False,
                                   device_state={"alerting": True})
    assert result.transcript == "" and result.reply.cues == ["no_speech"] and classified == []


@pytest.mark.parametrize("mode", ["music_playing", "navigating", "walking_navigation", "alerting"])
def test_button_stop_uses_audio_duration_without_valid_firmware_timestamps(mode):
    from pipeline.turn import _button_stop

    assert _button_stop({mode: True}, None, 0.3)
    assert not _button_stop({mode: True}, None, 3)
    assert not _button_stop({mode: True}, {"t_press_ms": 20, "t_release_ms": False}, 3)
    assert _button_stop({mode: True}, {"t_press_ms": 20, "t_release_ms": 320}, 3)
    assert not _button_stop({}, None, 0.3)


def test_turn_audit_keeps_input_audio(monkeypatch, audit_root):
    _run_turn(monkeypatch, "ĐÂY", [-1.9], vad_speech=True)
    turn_audit.flush()
    audio, = audit_root.glob("*/*/*/input.wav")
    with wave.open(str(audio)) as fh:
        assert fh.getframerate() == 16000 and fh.getnframes() == 16000


# ── tên không có trong danh bạ ────────────────────────────────────────────────

def test_name_outside_ab_book_is_read_back_for_phone_lookup(monkeypatch):
    async def tool(messages, spec):
        return {"contact": phone_tools.NO_CONTACT, "contact_heard": "mẹ"}

    monkeypatch.setattr(phone.config, "LLM_EXTRACT_TOOLS", True)
    monkeypatch.setattr(phone.contacts, "cached_names", lambda: ["em iu", "em yêu"])
    monkeypatch.setattr(phone.contacts, "cached_groups", lambda: [("em iu", "em yêu")])
    monkeypatch.setattr(phone.llm, "complete_tool", tool)

    async def run():
        ctx = final_router.TurnContext("kinh-danh-ba", "t", None, asyncio.get_running_loop())
        d = Decision("contact_call", backend="gemma", confidence=1.0, confidence_known=True)
        return await final_router._lane_d(ctx, d, "Gọi cho mẹ")

    reply = asyncio.run(run())
    assert reply.speech == ["Đang gọi cho mẹ."]
    assert reply.params == {"contact_name": "mẹ"} and reply.awaits_action
    pending_action.cancel("kinh-danh-ba", "test")
