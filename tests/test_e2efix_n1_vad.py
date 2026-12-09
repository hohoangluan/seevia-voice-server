import io
import wave

import numpy as np

import config
from pipeline import stt_dual, vad
from pipeline.stt_stream import StreamingTranscriber


class _DelayedDetector:
    """Giả các mốc khung Silero báo bắt đầu và kết thúc tiếng."""

    def __init__(self, first_frame, last_frame):
        self._frame = -1
        self._first = first_frame
        self._last = last_frame

    def accept_waveform(self, _samples):
        self._frame += 1

    def is_speech_detected(self):
        return self._first <= self._frame < self._last

    def empty(self):
        return True


def test_delayed_onset_keeps_first_word_in_partial_and_final(monkeypatch):
    monkeypatch.setattr(config, "VAD_PRE_PAD_S", 0.4)
    monkeypatch.setattr(config, "VAD_PAD_S", 0.2)
    window = vad.WINDOW
    audio = np.zeros(51 * window, dtype="<i2")
    # Phụ âm bắt đầu giữa khung 8 (400 ms trước khi detector báo tiếng).
    onset = 21 * window - 6400
    audio[onset:9 * window] = 16384
    audio[9 * window:31 * window] = 8192
    pcm = audio.tobytes()
    encoded = io.BytesIO()
    with wave.open(encoded, "wb") as wav:
        wav.setparams((1, 2, vad.RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    snapshots = []

    def decode(samples, _hotwords):
        snapshots.append(samples.copy())
        return stt_dual.Hyp("Tắt cảnh báo" if np.max(samples) > 0.4 else "Cảnh báo")

    monkeypatch.setattr(stt_dual, "decode_branch1", decode)
    segmenter = vad.Segmenter(_DelayedDetector(21, 31))
    transcriber = StreamingTranscriber("audio/wav", vad=segmenter, dual=False)
    head = encoded.getvalue()[:-len(pcm)]
    transcriber.feed(head + pcm[:40 * window])
    assert transcriber.partial() == ""
    assert snapshots == []
    transcriber.feed(pcm[40 * window:48 * window])
    assert transcriber.partial() == "Tắt cảnh báo"
    assert transcriber.decoded_key[0] == onset

    transcriber.feed(pcm[48 * window:])
    assert transcriber.final() == "Tắt cảnh báo"
    assert transcriber.final_key == (onset, 31 * window + 3200)
    assert snapshots[0][0] == snapshots[1][0] > 0.4


def test_pre_pad_clamps_to_buffer_start():
    segmenter = vad.Segmenter(_DelayedDetector(1, 3), pad_s=0.2, pre_pad_s=0.5)
    segmenter.feed(np.zeros(5 * vad.WINDOW, dtype=np.float32))
    assert segmenter.span() == (0, 5 * vad.WINDOW)


def test_explicit_legacy_pad_still_applies_to_both_ends(monkeypatch):
    monkeypatch.setattr(config, "VAD_PRE_PAD_S", 0.4)
    segmenter = vad.Segmenter(_DelayedDetector(21, 31), pad_s=0.1)
    segmenter.feed(np.zeros(41 * vad.WINDOW, dtype=np.float32))
    assert segmenter.span() == (21 * vad.WINDOW - 1600, 31 * vad.WINDOW + 1600)
