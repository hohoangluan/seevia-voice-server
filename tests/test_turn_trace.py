"""Gỡ lỗi phía kính: `stt`/`intent` trong `reply`, `text` trong `reply_end`, một dòng mốc thời gian mỗi lượt."""

import json
import logging

import numpy as np

import config
from pipeline import metrics, turn_trace
from pipeline.stt_stream import StreamingTranscriber
from tests.test_v2_api import _adpcm_chunks, _scene, world  # noqa: F401 (fixture)
from tests.test_v2_session import _chat, _hello, client

FIRMWARE_TEXT_BUFFER = 1536  # g_txt của firmware: khung text dài hơn bị kính bỏ cả khung


def test_clip_bounds_bytes_and_flattens_control_chars():
    out = turn_trace.clip("Dòng một\n\nDòng\thai " + "ữ" * 500, 100)
    assert len(out.encode("utf-8")) <= 100
    assert out.startswith("Dòng một Dòng hai ữ") and out.endswith("…")
    assert turn_trace.clip("  ngắn  ", 100) == "ngắn"
    assert turn_trace.clip("", 100) == ""


def test_level_dbfs_of_fed_audio():
    transcriber = StreamingTranscriber("audio/x-adpcm-ima; rate=16000; channels=1; block=256")
    assert transcriber.level_dbfs() is None
    for chunk in _adpcm_chunks():
        transcriber.feed(chunk)
    rms, peak = transcriber.level_dbfs()
    assert -30 < rms < -18 and rms < peak <= 0  # nhiễu chuẩn biên độ 2000/32768 ≈ -24 dBFS


def _frames(ws, turn, image=None):
    ws.send_text(json.dumps({"t": "turn_start", "turn": turn, "t_press_ms": 1000}))
    if image is not None:
        ws.send_bytes(b"\x01" + image)
    for chunk in _adpcm_chunks():
        ws.send_bytes(b"\x03" + chunk)
    ws.send_text(json.dumps({"t": "turn_end", "turn": turn, "t_release_ms": 2000}))
    seen, sizes = {}, []
    while True:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            continue
        sizes.append(len(msg["text"].encode("utf-8")))
        frame = json.loads(msg["text"])
        seen[frame["t"]] = frame
        if frame["t"] == "reply_end":
            return seen, max(sizes)


def test_reply_carries_stt_and_reply_end_carries_spoken_text(world):  # noqa: F811
    _chat(world)
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "ws-trace")
        ws.receive_text()
        seen, longest = _frames(ws, "t1")
    assert seen["reply"]["stt"].lower() == "kể chuyện cười đi"
    assert seen["reply"]["intent"] == "chat"
    assert seen["reply_end"]["text"].strip()
    assert longest < FIRMWARE_TEXT_BUFFER


def test_long_transcript_stays_within_firmware_buffer(world):  # noqa: F811
    rec, labels, _ = world
    _chat(world)
    rec.text = "KỂ CHUYỆN CƯỜI ĐI " * 200
    labels[rec.text.strip().lower()] = labels["kể chuyện cười đi"]
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "ws-trace-long")
        ws.receive_text()
        seen, longest = _frames(ws, "t1")
    assert seen["reply"]["stt"].endswith("…")
    assert longest < FIRMWARE_TEXT_BUFFER


def test_turn_marks_are_logged_and_recorded(world, tmp_path, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path))
    _chat(world)
    image = _scene()
    with caplog.at_level(logging.INFO, logger="blind_assist"):
        with client.websocket_connect("/v2/session") as ws:
            _hello(ws, "ws-marks")
            ws.receive_text()
            _frames(ws, "m1", image=image)
            ws.send_text('{"t":"ping"}')
            ws.receive_text()
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("v2 mốc m1 "))
    assert "kể chuyện cười đi" in line.lower() and f"{len(image)} B" in line and "giữ nút 1000ms" in line
    metrics.flush()
    with open(metrics.path(), encoding="utf-8") as f:
        rows = [json.loads(row) for row in f]
    marks = next(r["server_ms"] for r in rows if r.get("turn") == "m1" and "server_ms" in r)
    order = [marks[k] for k in ("image", "audio_first", "audio_last", "turn_end", "reply", "reply_end")]
    assert order == sorted(order) and order[0] >= 0
    assert marks["image_bytes"] == len(image) and marks["audio_bytes"] > 0
    row = next(r for r in rows if r.get("turn") == "m1" and "audio_rms_dbfs" in r)
    assert np.isfinite(row["audio_rms_dbfs"]) and row["audio_peak_dbfs"] <= 0
