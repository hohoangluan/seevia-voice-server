"""Phone callbacks route only to the paired session and honor playback priority."""

import asyncio
import json
from types import SimpleNamespace

from starlette.testclient import TestClient

import app
import config
from handlers import phone
from live import device_session, messages
from pipeline import device_ctx


def test_device_callback_uses_ab_shape_auth_and_rejects_message_content(monkeypatch):
    monkeypatch.setattr(config, "VISIONCARE_CALLBACK_TOKEN", "test-callback")
    monkeypatch.setattr(config, "CALLBACK_ALLOWED_NETWORKS", ("127.0.0.1/32",))
    seen = []
    session = SimpleNamespace(per_device=True, receive_phone_event=seen.append)
    monkeypatch.setattr(device_session, "session_for", lambda device: session if device == "k1" else None)
    client = TestClient(app.app, client=("127.0.0.1", 1234))
    incoming = {"device_id": "k1", "type": "call_incoming", "caller": {"name": "Mẹ"}}
    assert client.post("/internal/device-events", json=incoming).status_code == 401
    headers = {"Authorization": "Bearer test-callback"}
    def post(event):
        return client.post("/internal/device-events", json=event, headers=headers)

    assert post(incoming).json()["data"]["matched"]
    assert not post({**incoming, "device_id": "k2"}).json()["data"]["matched"]
    assert post({"device_id": "k1", "type": "sms_received", "sender": "Mẹ",
                 "number_tail": "768", "text": "Tin mẫu"}).status_code == 422
    assert len(seen) == 1


def test_announcements_wait_for_user_playback_call_and_alert_and_dedupe(monkeypatch):
    async def run():
        lines = []
        frames = asyncio.Queue()

        async def audio(reply, *_):
            lines.extend(reply.speech)
            assert reply.private_speech
            return {}, iter([b"audio"])

        session = device_session.DeviceSession(None, audio)
        session.device = "k1"

        async def send_json(frame, tee=True):
            assert not tee
            if frame["t"] == "reply_end":
                frames.put_nowait(frame["turn"])

        async def send_bytes(_, tee=True):
            assert not tee

        async def played(turn):
            await session._on_text(json.dumps({"t": "played", "turn": turn}))

        monkeypatch.setattr(session, "send_json", send_json)
        monkeypatch.setattr(session, "send_bytes", send_bytes)
        monkeypatch.setattr(config, "MSG_ANNOUNCE", "name")

        receive = session.receive_phone_event
        receive({"type": "call_incoming", "caller": {"number_tail": "768"}})
        await played(await asyncio.wait_for(frames.get(), 1))
        sms = {"type": "sms_received", "sender": "Mẹ", "number_tail": "768"}
        receive(sms)
        receive(sms)
        assert lines == ["Số lạ đuôi 768 đang gọi tới điện thoại."]
        session._hazard_timer = asyncio.get_running_loop().call_later(10, lambda: None)
        receive({"type": "call_ended"})
        assert frames.empty()
        session._hazard_timer.cancel()
        session._end_hazard_window()
        await played(await asyncio.wait_for(frames.get(), 1))
        await session._result_task
        assert lines[-1] == "Mẹ vừa nhắn tin cho bạn. Nói đọc tin nhắn để nghe."
        assert len(lines) == 2

        session._track_playback("user-turn", 10)
        receive({"type": "app_message_received", "app": "Grab", "sender": "Grab"})
        assert frames.empty()
        await played("user-turn")
        await played(await asyncio.wait_for(frames.get(), 1))
        await session._result_task
        assert lines[-1] == "Grab có thông báo mới. Nói đọc tin nhắn để nghe."

        monkeypatch.setattr(config, "MSG_ANNOUNCE", "off")
        receive({"type": "app_message_received", "app": "Zalo", "sender": "Bố"})
        assert frames.empty()

    asyncio.run(run())


def test_auto_read_selects_announced_sender_and_formats_apps():
    inbox = {"request_state": "succeeded", "result": {"messages": [
        {"id": "app:1", "from": "Mẹ", "text": "Tin mẫu", "app": "Zalo", "received_at": "2026-12-09T01:00:00Z"},
        {"id": "app:2", "from": "Grab", "title": "Đơn hàng", "text": "Đang giao", "app": "Grab",
         "received_at": "2026-12-09T00:00:00Z"},
        {"id": "app:3", "from": "Mẹ", "text": "Tin nhóm", "app": "Zalo", "group": True,
         "received_at": "2026-12-08T23:00:00Z"},
    ]}}
    messages.reset()
    with device_ctx.use("k1"):
        assert list(phone._read_sms_result(inbox)) == [
            "Mẹ nhắn trên Zalo: Tin nhóm", "Grab: Đơn hàng. Đang giao", "Mẹ nhắn trên Zalo: Tin mẫu",
        ]
        assert list(phone._read_sms_result(inbox, app="Zalo", sender="Mẹ")) == ["Mẹ nhắn trên Zalo: Tin mẫu"]


def test_full_announcement_uses_sms_read_and_acknowledges_message(monkeypatch):
    async def run():
        frames = asyncio.Queue()
        lines = []
        reads = []

        def read(_image, _command, *, app, sender, number_tail):
            reads.append((app, sender, number_tail))
            yield messages.SmsUtterance("Mẹ nhắn trên Zalo: Tin mẫu", messages.sms_key("k1", "app:1"))

        async def audio(reply, *_):
            assert reply.private_speech
            lines.extend(reply.speech)
            return {}, iter([b"audio"])

        async def send_json(frame, tee=True):
            assert not tee
            if frame["t"] == "reply_end":
                frames.put_nowait(frame["turn"])

        async def send_bytes(_, tee=True):
            assert not tee

        session = device_session.DeviceSession(None, audio)
        session.device = "k1"
        monkeypatch.setattr(session, "send_json", send_json)
        monkeypatch.setattr(session, "send_bytes", send_bytes)
        monkeypatch.setattr(phone, "handle_message_read_sim", read)
        monkeypatch.setattr(config, "MSG_ANNOUNCE", "full")
        messages.reset()
        session.receive_phone_event({"type": "app_message_received", "app": "Zalo", "sender": "Mẹ"})
        for _ in range(2):
            turn = await asyncio.wait_for(frames.get(), 1)
            await session._on_text(json.dumps({"t": "played", "turn": turn}))
        await session._result_task
        assert reads == [("Zalo", "Mẹ", None)]
        assert lines == ["Mẹ vừa nhắn tin cho bạn trên Zalo.", "Mẹ nhắn trên Zalo: Tin mẫu"]
        assert messages.was_spoken(messages.sms_key("k1", "app:1"))
        messages.reset()

    asyncio.run(run())


def test_full_sms_does_not_read_another_contact_with_the_same_name():
    inbox = {"request_state": "succeeded", "result": {"messages": [
        {"id": "1", "from": "Mẹ", "text": "Tin mẫu", "number_tail": "768", "received_at": "2026-12-09T01:00:00Z"},
        {"id": "2", "from": "Mẹ", "text": "Tin khác", "number_tail": "123", "received_at": "2026-12-09T00:00:00Z"},
    ]}}
    messages.reset()
    assert list(phone._read_sms_result(inbox, sender="Mẹ", number_tail="768")) == ["Mẹ nhắn: Tin mẫu"]


def test_lost_call_ended_does_not_mute_messages_forever(monkeypatch):
    async def run():
        session = device_session.DeviceSession(None, None)
        monkeypatch.setattr(session, "_kick_results", lambda: None)
        session.receive_phone_event({"type": "call_ended"})  # `call_ended` đến trước mọi cuộc gọi
        monkeypatch.setattr(device_session, "_SIM_CALL_MAX_S", 0.01)
        session.receive_phone_event({"type": "call_incoming", "caller": {"name": "Mẹ"}})
        assert session._sim_call
        await asyncio.sleep(0.05)
        assert not session._sim_call

    asyncio.run(run())
