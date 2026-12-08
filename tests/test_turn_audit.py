import json
import logging
import re
from datetime import datetime

import pytest

import config
from pipeline import device_ctx, turn_audit


def _events(audit):
    turn_audit.flush()
    return [json.loads(line) for line in (audit.dir / "events.jsonl").read_text().splitlines()]


def test_begin_writes_events_and_files(audit_root):
    audit = turn_audit.begin("kinh-a", "t1-1", "ws")
    audit.event("vad", span=[0, 100])
    audit.save("image.jpg", b"\xff\xd8x")
    assert audit.has("image.jpg")
    assert audit.dir.parent.parent.name == datetime.now().date().isoformat()
    assert audit.dir.parent.name == "kinh-a"
    assert re.fullmatch(r"t1-1-\d{6}", audit.dir.name)
    events = _events(audit)
    assert [event["kind"] for event in events] == ["start", "vad"]
    assert all(isinstance(event["t_ms"], int) for event in events)
    assert (audit.dir / "image.jpg").read_bytes() == b"\xff\xd8x"


def test_disabled_returns_none(audit_root, monkeypatch):
    monkeypatch.setattr(config, "TURN_AUDIT", False)
    assert turn_audit.begin("a", "t1-1", "ws") is None
    assert list(audit_root.iterdir()) == []


def test_same_turn_two_devices_and_restart(audit_root, monkeypatch):
    class FixedTime(datetime):
        @classmethod
        def now(cls):
            return cls(2026, 12, 8, 10, 10, 10)

    monkeypatch.setattr(turn_audit, "datetime", FixedTime)
    first = turn_audit.begin("a", "t1-1", "ws")
    other = turn_audit.begin("b", "t1-1", "ws")
    second = turn_audit.begin("a", "t1-1", "ws")
    assert first.dir != other.dir
    assert second.dir.name == first.dir.name + "-2"
    assert turn_audit.find("a", "t1-1") is second
    turn_audit.flush()
    turn_audit.reset()
    third = turn_audit.begin("a", "t1-1", "ws")
    turn_audit.flush()
    assert third.dir.name == first.dir.name + "-3"


def test_unsafe_turn_ids(audit_root):
    audit = turn_audit.begin("..", "../x y", "post")
    assert audit.dir.resolve().is_relative_to(audit_root)
    assert audit.dir.name.startswith(".._x_y-")
    assert re.fullmatch(r"anon-[0-9a-f]{6}-\d{6}", turn_audit.begin("a", "", "post").dir.name)


def test_redacts_tokens(audit_root):
    audit = turn_audit.begin("a", "t1-1", "ws")
    audit.event("hello", token="bí-mật", nested=[{"Authorization": "Bearer x"}], ok=1)
    event = _events(audit)[-1]
    assert event["token"] == "***" and event["nested"] == [{"Authorization": "***"}]
    assert event["ok"] == 1


def test_log_handler_routes_by_turn(audit_root, caplog):
    turn_audit.install_log_handler()
    turn_audit.install_log_handler()
    caplog.set_level(logging.INFO)
    audit = turn_audit.begin("a", "t1-1", "ws")
    with device_ctx.use("a"):
        token = device_ctx.turn.set("t1-1")
        try:
            logging.getLogger("blind_assist").info("xin chào %s", {"Authorization": "Bearer bí-mật"})
            device_ctx.turn.set("khac")
            logging.getLogger("blind_assist").info("không phải")
        finally:
            device_ctx.turn.reset(token)
    turn_audit.flush()
    log = (audit.dir / "log.txt").read_text()
    assert log.count("xin chào") == 1
    assert "không phải" not in log and "bí-mật" not in log


def test_request_link_and_result_turn(audit_root):
    audit = turn_audit.begin("a", "t1-1", "ws")
    with device_ctx.use("a"):
        token = device_ctx.turn.set("t1-1")
        try:
            turn_audit.link_request("rid-9")
            assert turn_audit.for_request("rid-9") is audit
            device_ctx.turn.set("result-rid-9.1")
            assert turn_audit.current() is audit
        finally:
            device_ctx.turn.reset(token)


def test_write_failure_is_silent(audit_root, monkeypatch, caplog):
    blocked = audit_root / "blocked"
    blocked.touch()
    monkeypatch.setattr(config, "TURN_AUDIT_DIR", str(blocked))
    turn_audit.install_log_handler()
    audit = turn_audit.begin("a", "t1-1", "ws")
    audit.event("vad")
    audit.save("image.jpg", b"x")
    with device_ctx.use("a"):
        token = device_ctx.turn.set("t1-1")
        try:
            logging.getLogger("turn_audit").warning("cảnh báo thử")
        finally:
            device_ctx.turn.reset(token)
    turn_audit.flush()
    assert blocked.read_bytes() == b""
    warnings = [r for r in caplog.records if r.name == "turn_audit"]
    assert len(warnings) == 2


def test_turn_run_writes_full_record(audit_root, monkeypatch):
    import wave

    from tests.test_stt_noise_filter import _run_turn

    _run_turn(monkeypatch, "TẮT CẢNH BÁO VẬT CẢN", [-0.2] * 5, vad_speech=True)
    turn_audit.flush()
    folders = list(audit_root.glob("*/*/*"))
    assert len(folders) == 1
    audit = turn_audit.find("kinh-loc", "t-loc")
    with wave.open(str(audit.dir / "input.wav")) as fh:
        assert fh.getnframes() == 16000
    events = {event["kind"]: event for event in _events(audit)}
    assert {"start", "vad", "stt_final", "decision", "reply", "timings"} <= events.keys()
    assert events["stt_final"]["text"] == "Tắt cảnh báo vật cản"
    assert events["decision"]["intent"] == events["reply"]["intent"]
    rows = [json.loads(line) for line in (audit_root / "index.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["turn"] == "t-loc" and rows[0]["transport"] == "post"


@pytest.mark.parametrize("raw, vad_speech, info", [
    ("ĐÂY", True, {"kind": "stt_filtered", "text": "Đây"}),
    ("VÀ TIẾP TỤC", False, {"kind": "stt_fallback", "text": "Và tiếp tục", "accepted": False}),
])
def test_turn_run_records_filtered_and_fallback(audit_root, monkeypatch, raw, vad_speech, info):
    from tests.test_stt_noise_filter import _run_turn

    _run_turn(monkeypatch, raw, [-2.1] * 3, vad_speech=vad_speech)
    audit = turn_audit.find("kinh-loc", "t-loc")
    assert audit is not None
    event = next(event for event in _events(audit) if event["kind"] == info["kind"])
    assert info.items() <= event.items()
