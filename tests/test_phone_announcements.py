"""Phone callbacks route only to the paired session and honor playback priority."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

import app
import config
from handlers import phone
from lanes import phone as lane_phone
from live import device_session, messages, phone_events
from pipeline import device_ctx, final_router
from pipeline.reply import Reply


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


@pytest.fixture
def glasses(monkeypatch):
    """Phiên kính giả: `lines` = câu đã đọc, `played()` = kính báo phát xong câu kế."""
    def make():
        lines, frames = [], asyncio.Queue()

        async def audio(reply, *_):
            lines.extend(reply.speech)
            assert reply.private_speech
            return {}, iter([b"audio"])

        async def send_json(frame, tee=True):
            assert tee  # ban giám khảo xem và nghe đủ như kính (17/12)
            if frame["t"] == "reply_end":
                frames.put_nowait(frame["turn"])

        async def send_bytes(_, tee=True):
            assert tee  # ban giám khảo xem và nghe đủ như kính (17/12)

        session = device_session.DeviceSession(None, audio)
        session.device = "k1"
        monkeypatch.setattr(session, "send_json", send_json)
        monkeypatch.setattr(session, "send_bytes", send_bytes)

        async def played(turn=None):
            turn = turn or await asyncio.wait_for(frames.get(), 1)
            await session._on_text(json.dumps({"t": "played", "turn": turn}))
            if session._result_task is not None:
                await asyncio.sleep(0)

        return SimpleNamespace(session=session, receive=session.receive_phone_event, lines=lines, frames=frames,
                               played=played)

    lane_phone.clear_pending("k1")
    yield make
    lane_phone.clear_pending("k1")


SMS = {"type": "sms_received", "sender": "Mẹ", "number_tail": "768"}
ZALO = {"type": "app_message_received", "app": "Zalo", "sender": "Bố"}
ASK = " Bạn có muốn nghe đọc không?"


def test_messages_wait_for_playback_call_and_alert(glasses):
    async def run():
        g = glasses()
        g.receive({"type": "call_incoming", "caller": {"number_tail": "768"}})
        await g.played()
        g.receive(SMS)
        assert g.lines == ["Số lạ đuôi 768 đang gọi tới điện thoại. Nói nghe máy để nghe."]
        g.session._hazard_timer = asyncio.get_running_loop().call_later(10, lambda: None)
        g.receive({"type": "call_ended"})
        assert g.frames.empty()
        g.session._hazard_timer.cancel()
        g.session._end_hazard_window()
        await g.played()
        await g.session._result_task
        assert g.lines[1:] == ["Bạn có tin nhắn SMS mới." + ASK]

    asyncio.run(run())


def test_burst_is_counted_per_app_in_one_sentence(glasses):
    async def run():
        g = glasses()
        g.session._track_playback("user-turn", 10)
        for event in (ZALO, ZALO, SMS, {**ZALO, "app": "Shopee", "sender": "Shopee"}):
            g.receive(event)
        assert g.frames.empty()
        await g.played("user-turn")
        await g.played()
        await g.session._result_task
        assert g.lines == ["Bạn có 2 thông báo mới từ Zalo, 1 tin nhắn SMS mới, 1 thông báo mới từ Shopee." + ASK]
        # Tin tới ngay sau đó: đợi hết khoảng nghỉ, rồi báo tổng số chưa nghe.
        g.receive(ZALO)
        await asyncio.sleep(0)
        assert g.frames.empty()
        g.session._notice_timer.cancel()
        g.session._end_notice_gap()
        await g.played()
        await g.session._result_task
        assert g.lines[-1].startswith("Bạn có 3 thông báo mới từ Zalo, ")
        assert lane_phone.peek_confirm("k1", "message_read") == {"sources": {"Zalo": 3, "SMS": 1, "Shopee": 1}}

    asyncio.run(run())


def test_notice_does_not_replace_another_open_question(glasses):
    async def run():
        g = glasses()
        lane_phone.set_pending_confirm("k1", "contact_call", {"contact_name": "Mẹ"})
        g.receive(ZALO)
        await g.played()
        await g.session._result_task
        assert g.lines == ["Bạn có 1 thông báo mới từ Zalo. Nói đọc tin nhắn để nghe."]
        assert lane_phone.peek_confirm("k1", "contact_call") is not None

    asyncio.run(run())


def test_interrupted_notice_is_repeated_once_without_double_counting(glasses):
    async def run():
        g = glasses()
        g.receive(ZALO)
        cut = await asyncio.wait_for(g.frames.get(), 1)  # đang phát, kính chưa báo xong
        g.session._result_task.cancel()  # người dùng bấm nút
        await asyncio.gather(g.session._result_task, return_exceptions=True)
        assert lane_phone.peek_confirm("k1", "message_read") == {"sources": {"Zalo": 1}}  # "đọc đi" vẫn dùng được
        await g.played(cut)  # kính báo câu bị cắt
        await g.played()
        await g.session._result_task
        assert g.lines == ["Bạn có 1 thông báo mới từ Zalo." + ASK] * 2

    asyncio.run(run())


def test_question_survives_a_reconnect_but_other_questions_do_not(glasses):
    """Kính thật 17/12 07:07: báo tin xong thì rớt mạng, nối lại, "Đọc đi" thành đọc chữ trước mặt."""
    async def run():
        g = glasses()
        g.receive(ZALO)
        await g.played()
        await g.session._result_task
        await g.session.shutdown("phiên mới thay thế")
        assert lane_phone.peek_confirm("k1", "message_read") == {"sources": {"Zalo": 1}}
        lane_phone.set_pending_confirm("k1", "contact_call", {"contact_name": "Mẹ"})
        await glasses().session.shutdown("socket đóng")
        assert not lane_phone.has_pending("k1")

    asyncio.run(run())


def test_notice_cut_by_a_reconnect_is_repeated_without_double_counting(glasses, monkeypatch):
    async def run():
        monkeypatch.setattr(phone_events, "_missed", {})
        g = glasses()
        g.receive({**ZALO, "device_id": "k1"})
        await asyncio.wait_for(g.frames.get(), 1)  # đang phát thì rớt mạng
        await g.session.shutdown("socket đóng")
        new = glasses()
        for event in phone_events.take_missed("k1"):
            new.receive(event)
        await new.played()
        await new.session._result_task
        assert new.lines == ["Bạn có 1 thông báo mới từ Zalo." + ASK]

    asyncio.run(run())


@pytest.mark.parametrize("params,left", [({"sources": {"Zalo": 1}}, 1), ({}, 0)])
def test_reading_announced_messages_keeps_the_ones_not_announced_yet(glasses, monkeypatch, params, left):
    async def run():
        g = glasses()
        g.session._phone_events.extend([(0.0, {**ZALO, "announced": True}), (0.0, SMS)])
        monkeypatch.setattr(g.session, "_send_sms_reply", _nothing)
        monkeypatch.setattr(g.session, "emit_mode", lambda: None)
        reply = Reply(speech=[], intent="message_read", lane="D", params=params, private_speech=True)
        await g.session._send_reply(device_session._Turn("t1"), reply, 0.0)
        assert [event for _, event in g.session._phone_events] == [SMS] * left

    asyncio.run(run())


async def _nothing(*_):
    pass


def test_observer_sees_and_hears_the_notice_but_it_is_not_logged(monkeypatch, caplog):
    """Trang giám sát nhận câu chữ lẫn tiếng của thông báo; hồ sơ lượt và log thì không có."""
    sent, seen = [], []

    class Socket:
        async def send_text(self, text):
            sent.append(text)

        async def send_bytes(self, data):
            sent.append(data)

    monkeypatch.setattr(device_session.observers, "text", lambda device, obj, key=None: seen.append(obj))
    monkeypatch.setattr(device_session.observers, "binary", lambda device, data: seen.append(data))
    monkeypatch.setattr(device_session.observers, "any", lambda device: True)
    monkeypatch.setattr(device_session.observers, "publish", lambda device, frames, key=None: seen.extend(frames))

    async def run():
        async def audio(reply, *_):
            def body():
                for line in reply.speech:
                    device_ctx.announce(line)
                    yield b"audio"
            return {}, body()

        session = device_session.DeviceSession(Socket(), audio)
        session.device = "k1"
        session.receive_phone_event({**ZALO, "device_id": "k1"})
        for _ in range(100):
            await asyncio.sleep(0.01)
            end = [json.loads(x) for x in sent if isinstance(x, str) and '"reply_end"' in x]
            if end:
                break
        await session._on_text(json.dumps({"t": "played", "turn": end[0]["turn"]}))
        await session._result_task

    with device_ctx.use("k1"):
        asyncio.run(run())
    notice = "Bạn có 1 thông báo mới từ Zalo." + ASK
    said = [json.loads(x) for x in seen if isinstance(x, str) and '"say"' in x]
    assert [x["text"] for x in said] == [notice]
    assert any(isinstance(x, bytes) and x.endswith(b"audio") for x in seen)
    assert "Zalo" not in caplog.text


def test_announcements_can_be_turned_off(glasses, monkeypatch):
    async def run():
        monkeypatch.setattr(config, "MSG_ANNOUNCE", "off")
        g = glasses()
        g.receive(ZALO)
        assert g.session._result_task is None

    asyncio.run(run())


def test_messages_missed_while_offline_are_kept_for_a_short_time(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(phone_events, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(phone_events, "_missed", {})
    event = {**ZALO, "device_id": "k1"}
    phone_events.keep_missed(event)
    phone_events.keep_missed({"device_id": "k1", "type": "call_incoming", "caller": {}})  # cuộc gọi đã qua
    assert phone_events.take_missed("k2") == []
    assert phone_events.take_missed("k1") == [event]
    assert phone_events.take_missed("k1") == []
    phone_events.keep_missed(event)
    now[0] += phone_events.MISSED_S
    assert phone_events.take_missed("k1") == []


@pytest.mark.parametrize("event,ok", [
    ({**SMS, "device_id": "k1"}, True),
    ({"device_id": "k1", "type": "sms_received", "sender": "số đuôi 768"}, True),
    ({"device_id": "k1", "type": "sms_received", "sender": "0900000768"}, False),
    ({**ZALO, "device_id": "k1", "app": "Một ứng dụng bất kỳ"}, True),
    ({**ZALO, "device_id": "k1", "app": ""}, False),
])
def test_events_accept_strangers_and_any_app_but_no_full_number(event, ok):
    assert phone_events.valid(event) is ok


INBOX = {"request_state": "succeeded", "result": {"messages": [
    {"id": "app:1", "from": "Mẹ", "text": "Tin mẫu", "app": "Zalo", "received_at": "2026-12-09T01:00:00Z"},
    {"id": "app:2", "from": "Grab", "title": "Đơn hàng", "text": "Đang giao", "app": "Grab",
     "received_at": "2026-12-09T00:00:00Z"},
    {"id": "app:3", "from": "Bố", "text": "Tin nhóm", "app": "Zalo", "group": True,
     "received_at": "2026-12-08T23:00:00Z"},
    {"id": "4", "from": "0900000768", "text": "Chào", "received_at": "2026-12-08T22:00:00Z"},
]}}


def test_reading_names_the_sender_the_app_and_the_content():
    with device_ctx.use("k1"):
        assert list(phone._read_sms_result(INBOX, {"SMS": 1, "Grab": 1, "Zalo": 1})) == [
            "Số 0 9 0 0, 0 0 0, 7 6 8 vừa nhắn tin với nội dung: Chào",
            "Grab: Đơn hàng. Đang giao",
            "Mẹ vừa nhắn trên Zalo với nội dung: Tin mẫu",
        ]
        assert list(phone._read_sms_result(INBOX, {"Zalo": 5})) == [
            "Bố vừa nhắn trong nhóm Zalo với nội dung: Tin nhóm", "Mẹ vừa nhắn trên Zalo với nội dung: Tin mẫu",
        ]
        assert list(phone._read_sms_result(INBOX, {"Telegram": 1})) == [phone.MSG_NONE]


@pytest.mark.parametrize("number,spoken", [
    ("+84 900 000 768", "Số 0 9 0 0, 0 0 0, 7 6 8"), ("191", "Số 1 9 1"), ("9029", "Số 9, 0 2 9"),
    ("Viettel", "Viettel"), ("em iu", "em iu"),
])
def test_unknown_numbers_are_read_digit_by_digit(number, spoken):
    assert messages.sender_name(number) == spoken


@pytest.mark.parametrize("text,label,read", [
    ("Đọc đi", "ocr", True), ("Có", "chat", True), ("Độc đi", "chat", True), ("Ừ đọc tin nhắn đi", "message_read", True),
    ("Không", "chat", False), ("Thôi để sau", "chat", False), ("Đọc chữ trước mặt", "ocr", None),
    ("Có muốn", "chat", True), ("Đọc đi bạn", "ocr", True), ("Đúng", "chat", True),
    ("Không đọc", "ocr", False), ("Không đọc đi", "message_read", False), ("Không muốn nghe", "chat", False),
    ("Không cần đâu", "chat", False), ("Để sau đi", "message_read", False), ("Lát nữa đọc", "message_read", False),
    ("Chưa đọc", "ocr", False), ("Đọc tin nhắn chưa đọc", "message_read", True), ("Không thấy đường", "chat", None),
])
def test_answer_to_the_notice(monkeypatch, text, label, read):
    ran = []
    monkeypatch.setitem(lane_phone.HANDLERS, "message_read", lambda image, text, params=None: ran.append(params) or iter(["xong"]))
    monkeypatch.setattr(final_router, "_dispatch", _dispatched)
    ctx = final_router.TurnContext("k1", "t1", None, None)
    sources = {"sources": {"Zalo": 2}}
    lane_phone.set_pending_confirm("k1", "message_read", sources)
    reply = asyncio.run(final_router.route(ctx, final_router.Decision(label, source="model", backend="clef", confidence=.9), text))
    if read is None:
        assert reply == "lệnh mới" and not ran
    else:
        assert reply.intent == "message_read"
        assert list(reply.speech) == (["xong"] if read else [final_router.MESSAGES_LATER])
        assert ran == ([sources] if read else [])


async def _dispatched(*_):
    return "lệnh mới"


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
