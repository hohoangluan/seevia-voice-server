import asyncio
import json
import time

import httpx
import pytest

import config
from lanes import general, phone, phone_tools
from live import call_bridge, device_session
from models import llm
from pipeline import conversation, device_ctx, final_router, pending_action, turn
from pipeline.intent_early import Decision
from services import visioncare_client


@pytest.fixture
def glasses(monkeypatch):
    device = "n3-test-glasses"
    transcript = ""
    decision = None
    posts = []

    class Transcriber:
        has_speech = True
        seconds = 0

        def __init__(self, *args, **kwargs):
            pass

        async def final_async(self):
            return transcript

        def cancel_prefetch(self):
            pass

        def level_dbfs(self):
            return None

        def dual_info(self):
            return None

    async def decide(self, text):
        return decision

    async def body():
        for chunk in ():
            yield chunk

    async def submit(text, intent, *, followup=0.9):
        nonlocal transcript, decision
        transcript = text
        decision = Decision(intent, backend="clef", source="model", followup=followup)
        gen = pending_action.begin_turn(device)
        with device_ctx.use(device, True):
            result = await turn.run(device, str(gen), None, body(), {}, gen=gen, single_shot=True)
            return result.reply, await asyncio.to_thread(list, result.reply.speech)

    def post(request):
        posts.append((request.method, json.loads(request.content)))
        return httpx.Response(409, json={"error": {
            "code": "MULTIPLE_CONTACTS_FOUND", "details": {"candidates": ["Nam Anh", "Nam Bình"]},
        }})

    monkeypatch.setattr(config, "LLM_EXTRACT_TOOLS", True)
    monkeypatch.setattr(config, "CONTACT_CHANNEL", "internet")
    monkeypatch.setattr(config, "SPECULATIVE_FINAL", False)
    monkeypatch.setattr(turn.vad, "available", lambda: False)
    monkeypatch.setattr(turn, "StreamingTranscriber", Transcriber)
    monkeypatch.setattr(turn.EarlyIntent, "decide", decide)
    monkeypatch.setattr(turn.metrics, "record_turn", lambda row: None)
    monkeypatch.setattr(final_router, "_call_blocker", lambda ctx: None)
    monkeypatch.setattr(call_bridge, "unavailable_reason", lambda *args: None)
    monkeypatch.setattr(phone.contacts, "cached_names", lambda: ["mẹ", "Nam", "Nam Anh", "Nam Bình"])
    monkeypatch.setattr(phone.contacts, "cached_groups", lambda: [("mẹ",), ("Nam Anh", "Nam"), ("Nam Bình", "Nam")])
    with httpx.Client(transport=httpx.MockTransport(post)) as client:
        monkeypatch.setattr(visioncare_client, "_client", lambda: client)
        yield device, submit, posts
    pending_action.cancel(device, "kết thúc test")
    pending_action.take_recent_cancel(device)
    phone.clear_pending(device)
    conversation.reset(device)


@pytest.mark.parametrize("cancel", ["huỷ", "thôi", "không", "khung cancel", "socket đóng"])
def test_cancel_waiting_body_cannot_recover_recipient(glasses, monkeypatch, cancel):
    device, submit, posts = glasses
    prompts = []

    async def extract(messages, tool):
        prompts.append(messages[0]["content"])
        if messages[-1]["content"] == '"Nhắn tin cho mẹ"':
            return {"contact": "mẹ", "contact_heard": "mẹ", "text": ""}
        # Bắt chước model suy ra người nhận từ câu hỏi đã huỷ nếu câu đó còn trong prompt.
        known = "Bạn muốn nhắn gì cho mẹ?" in prompts[-1]
        return {"contact": "mẹ" if known else phone_tools.NO_CONTACT,
                "contact_heard": "mẹ" if known else "", "text": "Con sẽ về muộn"}

    async def run():
        _, spoken = await submit("Nhắn tin cho mẹ", "message_send")
        assert spoken == ["Bạn muốn nhắn gì cho mẹ?"]
        session = device_session.DeviceSession(None, None)
        session.device = device
        if cancel == "khung cancel":
            await session._on_text('{"t":"cancel"}')
        elif cancel == "socket đóng":
            await session._cancel_work("socket đóng")
        else:
            _, spoken = await submit(cancel, "chat")
            assert spoken == ["Đã huỷ."]
        reply, spoken = await submit("Con sẽ về muộn", "message_send")
        assert spoken != ["Nhắn cho mẹ phải không?"]
        assert reply.params.get("contact_name") is None
        assert "Bạn muốn nhắn gì cho mẹ?" not in prompts[-1]
        history = conversation.context_for("chat", 0.9, conversation.ledger(device).turns())
        assert any("Bạn muốn nhắn gì cho mẹ?" in msg["content"] and "đã huỷ" in msg["content"] for msg in history)

    monkeypatch.setattr(llm, "complete_tool", extract)
    asyncio.run(run())
    assert posts == []


def test_cancel_readback_marks_preceding_question_and_answer(glasses, monkeypatch):
    device, submit, posts = glasses

    async def extract(messages, tool):
        return {"contact": "mẹ", "contact_heard": "mẹ", "text": ""}

    async def run():
        monkeypatch.setattr(pending_action, "readback_delay", lambda line: 30)
        await submit("Nhắn tin cho mẹ", "message_send")
        reply, spoken = await submit("Con sẽ về muộn", "chat")
        assert spoken == ["Nhắn cho mẹ: Con sẽ về muộn."]
        assert reply.awaits_action
        reply.on_audio_start(0)
        _, spoken = await submit("thôi", "chat")
        assert spoken == ["Đã huỷ."]
        book = conversation.ledger(device)
        assert not any("mẹ" in m["content"] or "về muộn" in m["content"]
                       for m in conversation.context_for("message_send", 0.9, book.turns()))

    monkeypatch.setattr(llm, "complete_tool", extract)
    asyncio.run(run())
    assert posts == []


def test_device_cancel_during_slot_extraction_marks_question(glasses, monkeypatch):
    device, submit, posts = glasses

    async def run():
        extracting = asyncio.Event()

        async def extract(messages, tool):
            if messages[-1]["content"] == '"Nhắn tin"':
                return {"contact": phone_tools.NO_CONTACT, "contact_heard": "", "text": ""}
            extracting.set()
            await asyncio.Future()

        monkeypatch.setattr(llm, "complete_tool", extract)
        _, spoken = await submit("Nhắn tin", "message_send")
        assert spoken == ["Bạn muốn nhắn cho ai?"]
        session = device_session.DeviceSession(None, None)
        session.device = device
        session._turn = device_session._Turn("đang bổ sung tên")
        session._turn.task = asyncio.create_task(submit("Nhắn tin cho mẹ", "message_send"))
        await asyncio.wait_for(extracting.wait(), 1)
        await session._on_text('{"t":"cancel"}')
        assert conversation.ledger(device).turns()[-1].cancelled

    asyncio.run(run())
    assert posts == []


@pytest.mark.parametrize("command, model_choice", [
    ("Gọi cho Nam", None),
    ("Nhờ kính gọi cho Nam", phone_tools.NO_CONTACT),
    ("Nhờ kính gọi cho Nam", "Nam"),
    ("Nhờ kính gọi cho Nam", "Nam Anh"),
])
def test_shared_alias_reaches_ab_and_voice_cancel_clears_choice(glasses, monkeypatch, command, model_choice):
    device, submit, posts = glasses
    delivered = asyncio.Event()
    outcomes = []

    async def extract(messages, tool):
        assert model_choice is not None, "Bí danh nói rõ và trùng trong cache không cần gọi LLM"
        return {"contact": model_choice, "contact_heard": "Nam"}

    async def run():
        loop = asyncio.get_running_loop()

        def push_result(device, text, request_id):
            outcomes.append(text)
            loop.call_soon_threadsafe(delivered.set)

        monkeypatch.setattr(device_session, "push_result", push_result)
        monkeypatch.setattr(pending_action, "readback_delay", lambda line: 0)
        monkeypatch.setattr(config, "ACTION_TTS_LEAD_S", 0)
        reply, spoken = await submit(command, "contact_call")
        assert spoken == ["Gọi cho Nam phải không?"]
        assert reply.params == {"contact_name": "Nam"}
        reply, spoken = await submit("đúng", "chat")
        assert spoken == ["Đang gọi cho Nam."]
        reply.on_audio_start(0)
        await asyncio.wait_for(delivered.wait(), 1)
        assert outcomes == ["Bạn muốn gọi ai: Nam Anh hay Nam Bình?"]
        _, spoken = await submit("huỷ", "chat")
        assert spoken == ["Đã huỷ."]
        book = conversation.ledger(device)
        assert not any("Nam" in msg["content"]
                       for msg in conversation.context_for("contact_call", 0.9, book.turns()))

    monkeypatch.setattr(llm, "complete_tool", extract)
    asyncio.run(run())
    assert [(method, payload["contact_alias"]) for method, payload in posts] == [("POST", "Nam")]


@pytest.mark.parametrize("name, choice", [("Hoa Phương", phone_tools.NO_CONTACT), ("Tuấn", "Nam Anh")])
def test_unknown_contact_reprompts_without_post(glasses, monkeypatch, name, choice):
    _, submit, posts = glasses

    async def extract(messages, tool):
        return {"contact": choice, "contact_heard": name}

    monkeypatch.setattr(llm, "complete_tool", extract)
    reply, spoken = asyncio.run(submit(f"Gọi cho {name}", "contact_call"))
    assert not reply.params
    if choice == phone_tools.NO_CONTACT:  # nghe rõ tên nhưng danh bạ không có: nói thẳng, không hỏi như chưa nghe
        assert spoken == [f"Danh bạ chưa có {name}. Bạn muốn gọi cho ai?"]
    else:
        assert reply.cues == ["ask_contact_name"]
    assert reply.on_audio_start is None
    assert posts == []


def test_ride_cancel_confirmation_asks_about_cancelling(glasses):
    _, submit, posts = glasses
    reply, spoken = asyncio.run(submit("Huỷ chuyến xe", "ride_confirm"))
    assert reply.params == {"confirm": False}
    assert spoken == ["Huỷ chuyến xe phải không?"]
    assert posts == []


def test_current_image_has_priority_over_past_description():
    history = [{"role": "assistant", "content": "Ảnh phòng học có hai học sinh."}]
    messages = general.messages("ask", "Hình vuông nằm ở bên nào?", b"anh-moi", history=history)
    assert "ảnh trước" in messages[0]["content"].lower()
    content = messages[-1]["content"]
    assert [part["type"] for part in content] == ["image_url", "text"]
    assert "ảnh hiện tại" in content[-1]["text"].lower()


def test_image_followup_reuses_only_latest_image_in_same_conversation(glasses, monkeypatch):
    import base64

    from pipeline.image_buffer import image_buffer

    device, submit, _ = glasses
    seen = []

    async def stream(messages, **kwargs):
        image = messages[-1]["content"][0]["image_url"]["url"]
        seen.append(base64.b64decode(image.split(",", 1)[1]))
        yield "Có một hình vuông."

    monkeypatch.setattr(llm, "stream_chat", stream)
    monkeypatch.setattr(final_router.image_quality, "reject_reason", lambda *args: None)
    monkeypatch.setattr(config, "IMAGE_WAIT_S", 0)

    async def run():
        image_buffer.put(device, str(pending_action.generation(device) + 1), b"anh-cu")
        await submit("Mô tả cảnh.", "space")
        follow, _ = await submit("Còn gì nữa không?", "chat")
        assert follow.intent == "ask" and follow.lane == "A"
        assert seen == [b"anh-cu", b"anh-cu"]
        image_buffer.put(device, str(pending_action.generation(device) + 1), b"anh-moi")
        await submit("Còn hình bên phải?", "ask")
        await submit("Nó ở bên nào?", "ask")
        assert seen[-2:] == [b"anh-moi", b"anh-moi"]
        monkeypatch.setattr(config, "CHAT_HISTORY_TTL_SECONDS", 0)
        expired, _ = await submit("Nó ở bên nào?", "ask")
        assert expired.cues == ["no_image"]
        assert len(seen) == 4

    asyncio.run(run())


def test_image_followup_can_use_description_from_older_text_only_history(glasses, monkeypatch):
    device, submit, _ = glasses

    async def stream(messages, **kwargs):
        assert messages[-2]["content"] == "Hình vuông ở bên trái."
        assert isinstance(messages[-1]["content"], str)
        yield "Hình vuông ở bên trái."

    book = conversation.ledger(device)
    book.append(conversation.Turn(time.monotonic(), "find", "A", "Vật nào bên trái?", "Hình vuông ở bên trái."))
    monkeypatch.setattr(llm, "stream_chat", stream)
    _, spoken = asyncio.run(submit("Còn gì nữa không?", "space"))
    assert "".join(spoken).strip() == "Hình vuông ở bên trái."


def test_unanswered_turn_breaks_old_topic(glasses, monkeypatch):
    device, submit, _ = glasses
    prompts = []

    async def stream(messages, **kwargs):
        prompts.append(messages)
        yield "Tokyo nổi tiếng với tháp Tokyo."

    book = conversation.ledger(device)
    book.append(conversation.Turn(time.monotonic(), "chat", "A", "Vịnh Hạ Long ở tỉnh nào?", "Quảng Ninh."))
    monkeypatch.setattr(llm, "stream_chat", stream)

    async def run():
        failed, _ = await submit("Đồ của Nhật Bản là gì?", "ask", followup=0)
        assert failed.cues == ["no_image"]
        followup, _ = await submit("Ở đó nổi tiếng về gì?", "space")
        assert followup.cues == ["no_image"]
        await submit("Tokyo nổi tiếng về gì?", "chat")

    asyncio.run(run())
    assert len(prompts) == 1
    assert "Hạ Long" not in repr(prompts[0])


def test_standalone_chat_uses_at_most_last_exchange():
    history = [
        {"role": "user", "content": "Vịnh Hạ Long ở tỉnh nào?"},
        {"role": "assistant", "content": "Quảng Ninh."},
        {"role": "user", "content": "Đồ của Nhật Bản là gì?"},
        {"role": "assistant", "content": "Bạn nói lại nhé."},
    ]
    messages = general.messages("chat", "Tokyo nổi tiếng về gì?", history=history)
    assert messages[1:-1] == history[-2:]
