"""Chỉ dẫn cảnh vật, kiểm tra đường đi, hỏi chi tiết và đọc chữ là các yêu cầu khác nhau."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import config
from lanes import general, phone
from models.clef import ClefResult
from pipeline import conversation, cues, final_router, image_quality, intent_early, turn
from pipeline.image_buffer import Entry
from pipeline.intent_early import Decision, EarlyIntent
from tests.test_image_quality import _flat


@pytest.mark.parametrize(("text", "decoded"), [
    ("Hãy tả lại cảnh vật quanh đây.", "ask"),
    ("Mô tả giúp mình căn phòng này.", "chat"),
    ("Quang cảnh trước mắt tôi ra sao?", "hazard"),
    ("Kính ơi, đọc tên những đồ vật trong phòng này nhé!", "ocr"),
    ("Nhìn phía trước có cửa thoát hiểm không?", "hazard"),
    ("Cảnh bên ngoài thế nào?", "ask"),
    ("Kể tên các vật dụng trước mặt.", None),
])
def test_explicit_scene_request_corrects_coarse_decision(monkeypatch, text, decoded):
    result = ClefResult(decoded, 0.98, needs_web=True, followup=0.97, go_action="question") if decoded else None
    classify = AsyncMock(return_value=result)
    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    d = asyncio.run(EarlyIntent().decide(text))
    assert (d.intent, d.lane) == ("space", "A")
    assert not d.needs_web and not d.go_action and not d.followup


@pytest.mark.parametrize(("text", "intent"), [
    ("Kiểm tra phía trước cho tôi", "hazard"),
    ("Quét xem phía trước có gì", "hazard"),
    ("Phía trước có an toàn để đi không?", "hazard"),
    ("Trước mặt có gì chắn đường không?", "hazard"),
    ("Tôi có thể đi qua lối thoát phía trước không?", "hazard"),
    ("Bật cảnh báo vật cản phía trước.", "alert_on"),
    ("Đọc tên trên biển trước mặt.", "ocr"),
    ("Đọc nhãn chai trong phòng.", "ocr"),
    ("Màn hình phía trước hiện gì?", "ask"),
    ("Cái ghế trước mặt tôi màu gì?", "ask"),
    ("Bên ngoài thế nào?", "ask"),
    ("Tìm chiếc cốc xung quanh tôi", "find"),
    ("Nhắn cho mẹ là phía trước có gì?", "message_send"),
    ("Có gì mới hôm nay?", "chat"),
    ("Từ không gian có nghĩa là gì?", "chat"),
    ("Đừng mô tả xung quanh.", "chat"),
    ("Cảnh", "chat"),
    ("Phòng", "chat"),
])
def test_do_not_overrule_hazard_or_capture_other_commands(monkeypatch, text, intent):
    assert not intent_early.is_scene_request(text)
    classifier = AsyncMock(return_value=ClefResult(intent, 0.999))
    monkeypatch.setattr(intent_early.classifier, "classify", classifier)
    assert asyncio.run(EarlyIntent().decide(text)).intent == intent


def test_model_cannot_change_scene_prewarm_to_ocr(monkeypatch):
    monkeypatch.setattr(intent_early.classifier, "available", lambda: True)
    monkeypatch.setattr(config, "EARLY_CLASSIFY_STABLE_S", 0.0)
    decoder = AsyncMock(return_value=ClefResult("ocr", 0.98))
    monkeypatch.setattr(intent_early.classifier, "classify", decoder)

    async def run():
        early = EarlyIntent()
        text = "Đọc tên những vật dụng trước mặt"
        early.on_partial(text, now=0)
        early.on_partial(text, now=1)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert early.guess == ("space", "read")
        assert (await early.decide(text)).intent == "space"

    asyncio.run(run())
    decoder.assert_awaited_once()


@pytest.mark.parametrize("pending", ["nav_start", "contact_call"])
def test_scene_does_not_fill_pending_destination_or_contact(monkeypatch, pending):
    async def run():
        ctx = final_router.TurnContext("scene-pending", "turn", None, asyncio.get_running_loop())
        ctx.single_shot = True
        phone.set_pending(ctx.device, pending)
        try:
            reply = await final_router.route(ctx, Decision("space"), "Xung quanh tôi có gì?")
            assert (reply.intent, reply.lane, reply.cues) == ("space", "A", ["no_image"])
            assert not phone.has_pending(ctx.device)
        finally:
            phone.clear_pending(ctx.device)

    monkeypatch.setattr(final_router, "_lane_d", AsyncMock(side_effect=AssertionError("phone action")))
    asyncio.run(run())


def test_speculation_and_final_route_share_only_the_current_image(monkeypatch):
    text = "Đọc tên các đồ vật trong phòng này"
    frame = Entry(_flat(125))
    frame.llm_jpeg()
    calls = []

    async def answer(intent, command, image, *, history):
        calls.append((intent, command, image, history))
        yield "Có một cái ghế."

    monkeypatch.setattr(config, "SPECULATIVE_FINAL", True)
    monkeypatch.setattr(turn.image_buffer, "get", lambda *_: frame)
    monkeypatch.setattr(general, "answer", answer)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, stream: stream)

    async def run():
        ctx = final_router.TurnContext("scene-spec", "turn", None, asyncio.get_running_loop())
        ctx.single_shot = True
        ctx.context_turns = (conversation.Turn(time.monotonic(), "space", "A", "Tả cảnh", "Có bàn"),)
        turn._speculate(ctx, SimpleNamespace(guess=("ask", "read")), text)
        assert ctx.spec_answer.key == ("space", text)
        reply = await final_router._lane_a(ctx, Decision("space", followup=0.9), text)
        assert [part async for part in reply.speech] == ["Có một cái ghế."]

    asyncio.run(run())
    assert calls == [("space", text, frame.jpeg, [])]


def test_speculation_is_dropped_when_a_sharper_turn_image_wins(monkeypatch):
    """17/12: kính gửi thêm ảnh trong lúc nói; ảnh được chọn lúc route khác ảnh lúc đoán thì sinh lại theo ảnh mới."""
    text = "Đọc tên các đồ vật trong phòng này"
    first, sharper = Entry(_flat(125)), Entry(_flat(140))
    first.llm_jpeg(), sharper.llm_jpeg()
    current = [first]
    calls = []

    async def answer(intent, command, image, *, history):
        calls.append(image)
        yield "Ảnh mới." if image == sharper.jpeg else "Ảnh cũ."

    monkeypatch.setattr(config, "SPECULATIVE_FINAL", True)
    monkeypatch.setattr(turn.image_buffer, "get", lambda *_: current[0])
    monkeypatch.setattr(final_router.image_buffer, "get", lambda *_: current[0])
    monkeypatch.setattr(general, "answer", answer)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, stream: stream)

    async def run():
        ctx = final_router.TurnContext("scene-spec-2", "turn", None, asyncio.get_running_loop())
        ctx.single_shot = True
        turn._speculate(ctx, SimpleNamespace(guess=("ask", "read")), text)
        assert ctx.spec_answer.source is first
        current[0] = sharper
        reply = await final_router._lane_a(ctx, Decision("space"), text)
        assert [part async for part in reply.speech] == ["Ảnh mới."]

    asyncio.run(run())
    assert calls[-1] == sharper.jpeg


@pytest.mark.parametrize(("turn", "age", "expected"), [
    (None, None, "no_image"),
    (None, 2.5, "no_image"),
    (None, -10, "no_image"),
    (None, float("nan"), "no_image"),
    (None, 0, "live"),
    ("dark", 0, "live"),
    ("bad_jpeg", 0, "live"),
    ("turn", 0, "turn"),
    ("bad_jpeg", None, "rejected"),
    ("dark", 3.5, "rejected"),
])
def test_current_scene_uses_only_a_usable_new_view(monkeypatch, turn, age, expected):
    current, live = _flat(124), _flat(160)
    images = {"turn": current, "live": live, "dark": _flat(2), "bad_jpeg": b"broken"}
    session = SimpleNamespace(mode="nav", latest_nav_frame=None)
    monkeypatch.setattr(final_router.sessions, "active", lambda device: session)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, stream: stream)

    async def answer(intent, text, image, *, history):
        assert intent == "space" and not history
        assert image == images[expected]
        yield "Bên phải có một chiếc bàn."

    monkeypatch.setattr(general, "answer", answer)

    async def run():
        ctx = final_router.TurnContext("scene-current", "turn", None, asyncio.get_running_loop())
        old = conversation.Turn(time.monotonic(), "space", "A", "Tả cảnh", "Bàn ở bên trái.")
        ctx.context_turns = (old,)
        ctx.image = AsyncMock(return_value=Entry(images[turn]) if turn else None)
        if age is not None:
            session.latest_nav_frame = (time.monotonic() - age, live)
        reply = await final_router._lane_a(ctx, Decision("space", followup=0.99), "Mô tả trước mặt tôi.")
        if expected == "no_image":
            assert reply.cues == ["no_image"]
        elif expected == "rejected":
            assert reply.outcome == "rejected_image"
        else:
            assert [part async for part in reply.speech] == ["Bên phải có một chiếc bàn."]

    asyncio.run(run())


@pytest.mark.parametrize("intent", ["ask", "space"])
def test_broken_photo_never_answers_from_old_context(intent):
    async def run():
        ctx = final_router.TurnContext("scene-invalid", "turn", None, asyncio.get_running_loop())
        ctx.image = AsyncMock(return_value=Entry(b"invalid jpeg"))
        ctx.context_turns = (conversation.Turn(time.monotonic(), "ask", "A", "Màu gì", "Xanh."),)
        reply = await final_router._lane_a(ctx, Decision(intent, followup=0.9), "Còn cái kia?")
        assert reply.outcome == "rejected_image"
        assert image_quality.reason_code(reply.speech[0]) == "unreadable"

    asyncio.run(run())


@pytest.mark.parametrize("parts", [
    ["Lối đi thông ", "thoáng. Có thể đi tiếp."],
    ["Có cửa ở bên trái. ", "Bạn nên rẽ trái."],
    ["Đằng trước là ghế. ", "Hãy bước lên hai bước."],
    ["Trong phần lối đi tôi nhìn rõ, chưa thấy vật cản."],
    ["Không có lối thoát."],
    ["", "   "],
])
def test_scene_never_speaks_unchecked_movement_advice(monkeypatch, parts):
    async def stream(*args, **kwargs):
        for part in parts:
            yield part

    async def run():
        return [piece async for piece in general.answer("space", "Tả cảnh", b"jpeg")]

    monkeypatch.setattr(general.llm, "stream_chat", stream)
    assert asyncio.run(run()) == [image_quality.SCENE_UNCLEAR + "\n"]


def test_scene_keeps_valid_positions_and_visible_objects(monkeypatch):
    async def stream(messages, **kwargs):
        prompt = messages[-1]["content"][-1]["text"]
        assert "bên trái" in prompt and "bên phải" in prompt
        yield "Có bàn ở giữa, "
        yield "bên trái có ghế."

    async def run():
        return "".join([piece async for piece in general.answer("space", "Mô tả cảnh", b"jpeg")])

    monkeypatch.setattr(general.llm, "stream_chat", stream)
    assert asyncio.run(run()).strip() == "Có bàn ở giữa, bên trái có ghế."


def test_detail_reuses_large_source_only_when_needed(monkeypatch):
    monkeypatch.setattr(config, "ASK_IMAGE_MAX_SIDE", None)
    monkeypatch.setattr(config, "LLM_OCR_IMAGE_MAX_SIDE", 1600)
    monkeypatch.setattr(config, "LLM_IMAGE_MAX_SIDE", 896)
    source = _flat(127, (1300, 900))
    entry = Entry(source)
    assert general.vision_frame(entry, "ask", "Đơn vị nào tổ chức?") == source
    assert general.vision_frame(entry, "ask", "Ghế màu gì?") != source
    assert general.vision_frame(entry, "space", "Khu vực nào?") != source


def test_image_size_override_only_applies_to_ask_and_space(monkeypatch):
    monkeypatch.setattr(config, "LLM_IMAGE_MAX_SIDE", 896)
    monkeypatch.setattr(config, "ASK_IMAGE_MAX_SIDE", 0)
    source = _flat(126, (2048, 1536))
    entry = Entry(source)
    assert general.vision_frame(entry, "ask", "Tôi đang cầm gì?") == source
    assert general.vision_frame(entry, "space", "Tả cảnh") == source
    assert general.vision_frame(entry, "hazard", "Tả vật cản") != source


def test_ask_exact_date_keeps_literal_prompt_and_full_frame(monkeypatch):
    monkeypatch.setattr(config, "ASK_OPEN_PROMPT", True)
    monkeypatch.setattr(config, "ASK_IMAGE_MAX_SIDE", 1024)
    monkeypatch.setattr(config, "LLM_IMAGE_MAX_SIDE", 1024)
    monkeypatch.setattr(config, "LLM_OCR_IMAGE_MAX_SIDE", 1600)
    photo = _flat(125, (1500, 1100))
    text = "Hạn dùng đến ngày nào?"
    frame = general.vision_frame(Entry(photo), "ask", text)
    assert frame == photo
    prompt = general.messages("ask", text, frame)[-1]["content"][-1]["text"]
    assert "giữ đúng chữ số, số 0 đầu, thứ tự và dấu phân cách" in prompt


@pytest.mark.parametrize("text", ["Tôi đang cầm gì thế?", "Mình đang cầm cái gì vậy?", "Kính ơi, tôi cầm vật gì đây?"])
def test_held_item_goes_to_ask_without_classifier(monkeypatch, text):
    classifier = AsyncMock(side_effect=AssertionError("Câu hỏi rõ đang cầm vật gì"))
    monkeypatch.setattr(intent_early.classifier, "classify", classifier)
    assert intent_early.keyword_rule(text) == ("ask", "read")
    assert asyncio.run(EarlyIntent().decide(text)).intent == "ask"


def test_item_use_question_has_its_own_image_intent(monkeypatch):
    classifier = AsyncMock(side_effect=AssertionError("Câu hỏi rõ về công dụng của vật này"))
    monkeypatch.setattr(intent_early.classifier, "classify", classifier)
    assert asyncio.run(EarlyIntent().decide("Cái này dùng làm gì?")).intent == "ask"


def test_image_question_does_not_fill_pending_navigation(monkeypatch):
    monkeypatch.setattr(final_router, "_lane_d", AsyncMock(side_effect=AssertionError("Điểm đến không phải câu hỏi ảnh")))

    async def run():
        ctx = final_router.TurnContext("ask-with-pending", "turn", None, asyncio.get_running_loop())
        ctx.image = AsyncMock(return_value=None)
        phone.set_pending(ctx.device, "nav_start")
        try:
            question = "Tôi đang cầm gì thế?"
            reply = await final_router.route(ctx, await EarlyIntent().decide(question), question)
            assert (reply.intent, reply.cues) == ("ask", ["no_image"])
        finally:
            phone.clear_pending(ctx.device)

    asyncio.run(run())


def test_open_image_prompt_has_one_full_frame_and_supports_questions_about_use(monkeypatch):
    async def model(messages, **kwargs):
        parts = messages[-1]["content"]
        assert [part["type"] for part in parts] == ["image_url", "text"]
        task = parts[-1]["text"]
        assert "thêm hãng và vị" in task
        assert "kiến thức chung" in task
        assert "Không nhận dạng danh tính người" in task and "Không đọc mệnh giá khi chưa chắc" in task
        yield "Đây là chai dầu ăn Neptune Light."

    async def run():
        return "".join([part async for part in general.answer("ask", "Tôi đang cầm gì thế?", b"jpeg", open_prompt=True)])

    monkeypatch.setattr(general.llm, "stream_chat", model)
    assert "chai dầu ăn Neptune Light" in asyncio.run(run()).replace("\n", " ").strip()


@pytest.mark.parametrize("with_photo", [True, False])
def test_image_followup_routes_to_ask_and_reuses_two_turns(monkeypatch, with_photo):
    previous = _flat(129)
    current = _flat(155)
    now = time.monotonic()
    first = conversation.Turn(now, "ask", "A", "Tôi đang cầm gì thế?", "Chai dầu ăn Neptune.")
    second = conversation.Turn(now, "ask", "A", "Cái này dùng làm gì?", "Để chiên và xào.")
    older = conversation.Turn(now, "ask", "A", "Tôi đang cầm gì?", "Chai nước.")

    async def model(messages, **kwargs):
        assert [msg["content"] for msg in messages[1:-1]] == [
            first.user_text, first.reply_text, second.user_text, second.reply_text,
        ]
        views = messages[-1]["content"]
        assert views[0] == general.llm.image_part(current if with_photo else previous)
        assert ("ảnh từ lượt trước" in views[-1]["text"]) == (not with_photo)
        yield "Chưa thấy mặt sau."

    async def run():
        ctx = final_router.TurnContext("ask-followup", "test", None, asyncio.get_running_loop())
        book = conversation.ledger(ctx.device)
        try:
            book.append(older)
            book.append(first, image=(now, previous))
            book.append(second)
            ctx.context_turns = book.turns()
            ctx.capture = conversation.Capture(book, "Còn mặt sau ghi gì?")
            ctx.image = AsyncMock(return_value=Entry(current) if with_photo else None)
            result = await final_router.route(ctx, Decision("chat"), "Còn mặt sau ghi gì?")
            assert result.intent == "ask"
            assert "".join([p async for p in result.speech]).strip() == "Chưa thấy mặt sau."
        finally:
            conversation.reset(ctx.device)

    monkeypatch.setattr(general.llm, "stream_chat", model)
    monkeypatch.setattr(config, "ASK_OPEN_PROMPT", True)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, stream: stream)
    asyncio.run(run())


@pytest.mark.parametrize("parts", [None, [""], ["<END_", "ANSWER>"]])
def test_empty_or_failed_image_answer_is_audible(parts):
    async def model():
        if parts is None:
            raise general.llm.LLMError("Unavailable")
        for piece in parts:
            yield piece

    async def run():
        return "".join([part async for part in final_router._audible_image_answer(model())]).strip()

    assert asyncio.run(run()) == cues.CUES["system_busy"]
