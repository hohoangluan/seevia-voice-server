"""Read actual SIM results through the action flow and acknowledge each message on playback."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import config
from handlers import action_flow, phone, result_speech
from live import device_session, messages
from pipeline import conversation, device_ctx, final_router, turn_audit
from services.action_callbacks import ActionCallbackRegistry


def _inbox(count=4):
    return {"request_state": "succeeded", "result": {"messages": [
        {"id": str(i), "from": "Viettel", "text": f"Tin mẫu {i}",
         "received_at": f"2026-12-09T01:00:{i:02d}Z"}
        for i in range(count, 0, -1)
    ]}}


@pytest.fixture
def phone_result(monkeypatch):
    result = _inbox()
    monkeypatch.setattr(action_flow, "action_callbacks", ActionCallbackRegistry())

    def post(path, body):
        assert path == "api/v1/service/messages/sms/read"
        assert set(body) == {"request_id"}
        if audit := turn_audit.current():
            turn_audit.link_request(body["request_id"], audit)
        return {"data": {"request_id": body["request_id"]}}

    monkeypatch.setattr(action_flow, "call_service_api", post)
    monkeypatch.setattr(action_flow, "get_request_status", lambda _: result)
    return result


def test_callback_formatting_does_not_consume_messages(phone_result):
    capture = SimpleNamespace(resolve=lambda *_: None)
    token = conversation.current_capture.set(capture)
    try:
        with device_ctx.use("kinh-a"):
            lines = list(phone.handle_message_read_sim(None, "đọc tin nhắn"))
    finally:
        conversation.current_capture.reset(token)
    assert lines[1:] == ["Viettel vừa nhắn tin với nội dung: Tin mẫu 2", "Viettel vừa nhắn tin với nội dung: Tin mẫu 3",
                         "Viettel vừa nhắn tin với nội dung: Tin mẫu 4", "Còn 1 tin nữa."]
    assert not any(messages.was_spoken(messages.sms_key("kinh-a", str(i))) for i in range(1, 5))
    assert "Tin mẫu" not in result_speech.speak_result("sms_read", phone_result)


@pytest.mark.parametrize(("data", "expected"), [
    (_inbox(0), "Không có tin nhắn mới."),
    ({"request_state": "failed", "error": {"code": "SMS_READ_PERMISSION_DENIED"}},
     "Điện thoại chưa cấp quyền đọc tin nhắn."),
    ({"request_state": "failed", "error": {"code": "UNSUPPORTED_ACTION"}},
     "Điện thoại cần cập nhật ứng dụng để đọc tin nhắn."),
    ({"request_state": "failed", "error": {"code": "SMS_READ_FAILED"}},
     "Chưa đọc được tin nhắn. Bạn thử lại nhé."),
    ({"request_state": "succeeded", "result": {}}, "Chưa đọc được tin nhắn. Bạn thử lại nhé."),
])
def test_sms_read_distinguishes_empty_and_failed(phone_result, data, expected):
    phone_result.clear()
    phone_result.update(data)
    assert list(phone.handle_message_read_sim(None, "đọc tin nhắn"))[-1] == expected


def test_ws_sms_read_commits_only_the_messages_played(phone_result, monkeypatch, tmp_path, caplog):
    asyncio.run(_ws_sms_read(monkeypatch, tmp_path, caplog))


async def _ws_sms_read(monkeypatch, tmp_path, caplog):
    sent = asyncio.Queue()
    lines = []

    async def reply_audio(reply, *_):
        line = next(iter(reply.speech))
        lines.append(line)
        return {}, iter([b"audio"])

    async def send_json(frame, tee=True):
        if frame["t"] == "reply_end":
            assert "Tin mẫu" not in frame["text"]
            if frame["turn"].startswith("result-sms-"):
                assert tee
            sent.put_nowait(frame)

    async def send_bytes(_, tee=True):
        pass

    session = device_session.DeviceSession(None, reply_audio)
    session.device = "kinh-a"
    monkeypatch.setattr(session, "send_json", send_json)
    monkeypatch.setattr(session, "send_bytes", send_bytes)
    monkeypatch.setattr(session, "emit_mode", lambda: None)
    monkeypatch.setattr(config, "TURN_AUDIT", True)
    monkeypatch.setattr(config, "TURN_AUDIT_DIR", str(tmp_path))

    async def played(frame):
        await session._on_text(json.dumps({"t": "played", "turn": frame["turn"]}))

    async def next_reply():
        frame = await asyncio.wait_for(sent.get(), 1)
        await played(frame)
        return frame

    with device_ctx.use(session.device):
        turn = device_session._Turn("t42")
        turn.audit = turn_audit.begin(session.device, turn.id, "ws")
        reply = await final_router._lane_d(
            SimpleNamespace(device=session.device), final_router.Decision("message_read"),
            "đọc tin nhắn", {},
        )
        token = device_ctx.turn.set(turn.id)
        try:
            task = asyncio.create_task(session._send_reply(turn, reply, 0))
        finally:
            device_ctx.turn.reset(token)
        try:
            await next_reply()  # Câu xác nhận.
            first = await next_reply()  # Tin 2 phát xong.
            second = await asyncio.wait_for(sent.get(), 1)  # Tin 3 đã gửi nhưng chưa phát xong.
            assert first["turn"] != second["turn"]
            assert messages.was_spoken(messages.sms_key("kinh-a", "2"))
            assert not messages.was_spoken(messages.sms_key("kinh-a", "3"))
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert lines[-2:] == ["Viettel vừa nhắn tin với nội dung: Tin mẫu 2", "Viettel vừa nhắn tin với nội dung: Tin mẫu 3"]
        assert list(phone.handle_message_read_sim(None, "đọc tin nhắn"))[1:] == [
            "Viettel vừa nhắn tin với nội dung: Tin mẫu 1", "Viettel vừa nhắn tin với nội dung: Tin mẫu 3", "Viettel vừa nhắn tin với nội dung: Tin mẫu 4",
        ]
    with device_ctx.use("kinh-b"):
        assert list(phone.handle_message_read_sim(None, "đọc tin nhắn"))[1] == "Viettel vừa nhắn tin với nội dung: Tin mẫu 2"
    turn_audit.flush()
    records = "\n".join(f.read_text() for f in tmp_path.rglob("*.jsonl"))
    assert "ab_callback" in records
    assert "Tin mẫu" not in records
    assert "Tin mẫu" not in caplog.text
