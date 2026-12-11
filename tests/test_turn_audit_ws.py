import asyncio
import json
import threading

from live import device_session
from pipeline import adpcm, device_ctx, turn_audit, turn_trace, tts
from tests.conftest import TEST_DEVICE_TOKEN
from tests.test_turn_audit import _events
from tests.test_v2_api import _adpcm_chunks, world  # noqa: F401 (fixture)
from tests.test_v2_session import _chat, _hello, _recv_result_reply, _recv_until_end, _send_turn, _sync, client


def test_ws_turn_record_has_in_out_and_audio(world, audit_root):
    _chat(world)
    jpeg = b"\xff\xd8\xff\xd9"
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws)
        assert ws.receive_json()["t"] == "hello_ok"
        ws.send_json({"t": "turn_start", "turn": "t-audit", "nested": {"Authorization": "secret-frame"}})
        ws.send_bytes(b"\x01" + jpeg)
        for chunk in _adpcm_chunks():
            ws.send_bytes(b"\x03" + chunk)
        ws.send_json({"t": "turn_end", "turn": "t-audit"})
        payload = bytearray()
        frames = []
        while len(frames) < 2:
            message = ws.receive()
            if "bytes" in message:
                assert message["bytes"][0] == 2
                payload.extend(message["bytes"][1:])
            else:
                frames.append(json.loads(message["text"]))
        assert [frame["t"] for frame in frames] == ["reply", "reply_end"]
        ws.send_json({"t": "played", "turn": "t-audit", "first_byte_ms": 1, "first_audio_ms": 2})
        _sync(ws)

    audit = turn_audit.find("ws-dev", "t-audit")
    events = _events(audit)
    assert list(audit_root.glob("*/*/*")) == [audit.dir]
    assert (audit.dir / "input.wav").is_file()
    assert (audit.dir / "image.jpg").read_bytes() == jpeg
    assert payload and (audit.dir / "reply.wav").read_bytes() == adpcm.wav_header(len(payload)) + payload
    inbound = [event["frame"] for event in events if event["kind"] == "ws_in"]
    assert [frame["t"] for frame in inbound] == ["turn_start", "turn_end"]
    assert inbound[0]["nested"]["Authorization"] == "***"
    assert [event["frame"] for event in events if event["kind"] == "ws_out"] == frames
    assert {"spoken", "marks", "played"} <= {event["kind"] for event in events}
    assert next(event for event in events if event["kind"] == "played")["first_audio_ms"] == 2
    marks = next(event["server_ms"] for event in events if event["kind"] == "marks")
    assert marks["turn_end"] <= marks["reply"] <= marks["first_tts_text"] <= marks["first_audio"]


def test_ws_cancelled_turn_still_indexed(world, audit_root, monkeypatch):
    _chat(world)
    finish = threading.Event()

    def slow_pcm(_text):
        yield b"\x10\x00" * 16000
        finish.wait(timeout=3)
        yield b"\x10\x00" * 16000

    monkeypatch.setattr(tts, "synthesize_stream", slow_pcm)
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws)
        ws.receive_json()
        _send_turn(ws, "cut")
        assert ws.receive_json()["t"] == "reply"
        first = ws.receive_bytes()
        assert first[0] == 2
        try:
            ws.send_json({"t": "turn_start", "turn": "next"})
            _sync(ws)
        finally:
            finish.set()

    audit = turn_audit.find("ws-dev", "cut")
    events = _events(audit)
    assert any(event["kind"] == "cancelled" and event["where"] == "send" for event in events)
    assert not any(event.get("frame", {}).get("t") == "reply_end" for event in events)
    data = (audit.dir / "reply.wav").read_bytes()
    assert data.startswith(b"RIFF") and data[adpcm.WAV_HEADER_BYTES:].startswith(first[1:])
    rows = [json.loads(line) for line in (audit_root / "index.jsonl").read_text().splitlines()]
    assert sum(row["turn"] == "cut" for row in rows) == 1


def test_hello_token_not_recorded(world, audit_root):
    _chat(world)
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws)
        ws.receive_json()
        _send_turn(ws, "hello-secret")
        _recv_until_end(ws, "hello-secret")

    turn_audit.flush()
    files = [path for path in audit_root.rglob("*") if path.is_file()]
    assert files
    assert all(TEST_DEVICE_TOKEN.encode() not in path.read_bytes() for path in files)


def test_result_audio_and_played_are_attached_to_original_turn(world, audit_root):
    _chat(world)
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws)
        ws.receive_json()
        _send_turn(ws, "original")
        _recv_until_end(ws, "original")
        audit = turn_audit.find("ws-dev", "original")
        turn_audit.link_request("rid.2", audit)
        assert device_session.push_result("ws-dev", "Đang chờ điện thoại.", "rid.2")
        _, first_size, _ = _recv_until_end(ws, "result-rid.2")
        assert device_session.push_result("ws-dev", "Đã gọi cho mẹ.", "rid.2.1")
        _, last_size, _ = _recv_until_end(ws, "result-rid.2.1")
        ws.send_json({"t": "played", "turn": "result-rid.2.1", "first_audio_ms": 3})
        _sync(ws)

    events = _events(audit)
    assert list(audit_root.glob("*/*/*")) == [audit.dir]
    results = [event for event in events if event["kind"] == "result_spoken"]
    assert [event["text"] for event in results] == ["Đang chờ điện thoại.", "Đã gọi cho mẹ."]
    assert all(event["request_id"] == "rid.2" for event in results)
    assert any(event["kind"] == "played" and event["first_audio_ms"] == 3 for event in events)
    audio = (audit.dir / "result-rid.2.wav").read_bytes()
    assert len(audio) == adpcm.WAV_HEADER_BYTES + first_size + last_size
    assert audio.startswith(adpcm.wav_header(first_size + last_size))


def test_result_without_ab_id_uses_origin_context(world, audit_root):
    _chat(world)
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws)
        ws.receive_json()
        _send_turn(ws, "origin")
        _recv_until_end(ws, "origin")
        with device_ctx.use("ws-dev"):
            token = device_ctx.turn.set("origin")
            try:
                assert device_session.push_result("ws-dev", "Không kết nối được với điện thoại.")
            finally:
                device_ctx.turn.reset(token)
        frame, size, _ = _recv_result_reply(ws)

    audit = turn_audit.find("ws-dev", "origin")
    request_id = frame["turn"].removeprefix("result-")
    assert turn_audit.for_request(request_id) is audit
    events = _events(audit)
    assert any(event["kind"] == "result_spoken" and event["request_id"] == request_id for event in events)
    assert (audit.dir / f"result-{request_id}.wav").stat().st_size == adpcm.WAV_HEADER_BYTES + size


def test_ws_cancelled_before_run_still_indexed(audit_root):
    async def cancel_before_scheduling():
        session = device_session.DeviceSession(None, None)
        session.device = "ws-instant"
        turn = device_session._Turn("instant")
        turn.marks = turn_trace.Marks()
        turn.audit = turn_audit.begin(session.device, turn.id, "ws")
        session._turn = turn
        turn.task = asyncio.create_task(session._run_turn(turn, {}, 0))
        await session._cancel_work("kính huỷ")
        return turn.audit

    audit = asyncio.run(cancel_before_scheduling())
    assert {"cancelled", "marks"} <= {event["kind"] for event in _events(audit)}
    rows = [json.loads(line) for line in (audit_root / "index.jsonl").read_text().splitlines()]
    assert [row["turn"] for row in rows] == ["instant"]
