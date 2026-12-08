import json
import wave

from pipeline import stt, vad
from tests.test_stt_noise_filter import _Silent
from tools import turn_audit


def test_find_and_render(tmp_path):
    parent = tmp_path / "2026-12-08" / "kinh-a"
    older = parent / "t1-1-101010"
    newer = parent / "t1-1-111111"
    restart = parent / "t1-1-111111-10"
    unrelated = parent / "t1-11-111111"
    for folder in (older, newer, restart, unrelated):
        folder.mkdir(parents=True)
    events = [
        {"t_ms": 2, "kind": "stt_final", "text": "Mở nhạc"},
        {"t_ms": 1, "kind": "partial", "text": "Mở"},
        {"t_ms": 3, "kind": "decision", "intent": "music_play"},
        {"t_ms": 4, "kind": "reply", "cues": ["ack"], "speech": ["Đang mở nhạc."]},
        {"t_ms": 5, "kind": "spoken", "text": "Đang mở nhạc."},
        {"t_ms": 6, "kind": "ab_request", "request_id": "rid-1"},
        {"t_ms": 7, "kind": "ab_callback", "data": {"status": "succeeded"}},
    ]
    (newer / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    (newer / "input.wav").touch()
    (newer / "log.txt").write_text("".join(f"dòng log {i:02d}\n" for i in range(42)))

    assert turn_audit.find_dirs(tmp_path, "t1-1", "kinh-a") == [restart, newer, older]
    assert turn_audit.find_dirs(tmp_path, "t1-1", "kinh-b") == []
    rendered = turn_audit.render(newer)
    for part in ("Mở nhạc", "music_play", "Đang mở nhạc.", "ack", "rid-1", "succeeded", str(newer / "input.wav")):
        assert part in rendered
    assert rendered.index("Mở") < rendered.index("Mở nhạc")
    assert "dòng log 00" not in rendered and "dòng log 02" in rendered and "dòng log 41" in rendered


def test_list_last(tmp_path):
    rows = [{"device": device, "turn": turn} for device, turn in [("kinh-a", "A"), ("kinh-b", "B"), ("kinh-a", "C")]]
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows) + "{")
    assert turn_audit.list_last(tmp_path, 2) == [rows[2], rows[1]]
    assert turn_audit.list_last(tmp_path, 2, device="kinh-b") == [rows[1]]
    assert turn_audit.list_last(tmp_path, 0) == []


def test_replay_uses_current_stt(tmp_path, monkeypatch):
    with wave.open(str(tmp_path / "input.wav"), "wb") as fh:
        fh.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        fh.writeframes(b"\x01\x00" * 16000)
    monkeypatch.setattr(stt, "decode_scored", lambda samples: ("ĐÂY", -1.9))
    monkeypatch.setattr(vad, "_make_detector", _Silent)
    result = turn_audit.replay(tmp_path)
    assert result == {"vad_span": None, "text": "Đây", "mean_log_prob": -1.9, "noise": True, "fallback_ok": False}


def test_cli_exit_codes(tmp_path, capsys):
    assert turn_audit.main(["không-có", "--root", str(tmp_path)]) == 1
    assert "Không thấy" in capsys.readouterr().out
    assert turn_audit.main(["--last", "1", "--root", str(tmp_path)]) == 0
