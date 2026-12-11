"""Hồi quy router và Decision sau E2E kính 08/12."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lanes import phone
from models.clef import client as clef
from pipeline import conversation, final_router, hearfix, image_quality, intent_early
from pipeline.intent_early import Decision
from pipeline.reply import Reply


FEATURE_QUESTIONS = [
    ("Nếu bật cảnh báo vật cản thì kính báo bằng cách nào?", "alert_on"),
    ("Cảnh báo vật cản hoạt động thế nào?", "alert_on"),
    ("Làm sao để biết kính đang bật cảnh báo vật cản?", "alert_on"),
    ("Khi nào thì nên dùng tính năng cấp cứu của kính?", "emergency_call"),
    ("Bật cảnh báo vật cản là gì?", "alert_on"),
    ("Kính có thể bật cảnh báo vật cản không?", "alert_on"),
    ("Kính có đọc được tin nhắn không?", "message_read"),
    ("Nếu đeo kính thì mình gọi cho người thân bằng cách nào?", "contact_call"),
    ("Tính năng gọi người thân hoạt động thế nào?", "contact_call"),
    ("Kính có gửi tin nhắn cho người thân được không?", "message_send"),
    ("Nó có thể phát nhạc được không?", "music_play"),
    ("Máy có thể chỉ đường cho tôi không?", "nav_start"),
    ("Chế độ đọc chữ là gì?", "ocr"),
    ("Cách tắt cảnh báo vật cản là gì?", "alert_off"),
    ("Làm sao để đặt xe bằng kính?", "nav_start"),
    ("Mình có thể nhờ kính mở nhạc được không?", "music_play"),
    ("Tôi dùng kính để đọc tin nhắn được không?", "message_read"),
    ("Dùng kính để gọi điện được không?", "contact_call"),
    ("Các bước để chỉnh âm lượng trên kính là gì?", "music_volume"),
    ("Chức năng đọc tin nhắn có hoạt động khi không có mạng không?", "message_read"),
]

POLITE_COMMANDS = [
    ("Gọi cho mẹ được không?", "contact_call"),
    ("Bật cảnh báo giúp tôi được không?", "alert_on"),
    ("Bạn có thể tắt cảnh báo vật cản giúp tôi được không?", "alert_off"),
    ("Làm ơn đọc tin nhắn mới cho tôi được không?", "message_read"),
    ("Bạn có thể nhắn cho anh Nam là tôi về trễ được không?", "message_send"),
    ("Mở nhạc Trịnh cho mình được không?", "music_play"),
    ("Tắt nhạc giúp tôi được không?", "music_stop"),
    ("Làm ơn chỉ đường cho tôi tới thư viện được không?", "nav_start"),
    ("Giúp tôi chỉnh nhỏ âm lượng được không?", "music_volume"),
]


@pytest.fixture
def ctx():
    ctx = final_router.TurnContext("e2efix-n2", "test", Mock(), None)
    ctx.prewarmer.session.return_value = SimpleNamespace(token="test-token")
    ctx.image = AsyncMock(return_value=None)
    phone.clear_pending(ctx.device)
    yield ctx
    phone.clear_pending(ctx.device)


@pytest.fixture
def lanes(monkeypatch):
    mocks = {}
    for lane in "abd":
        async def fake_lane(ctx, d, text, params=None, lane=lane.upper()):
            return Reply(intent=d.intent, lane=lane)
        mocks[lane] = AsyncMock(side_effect=fake_lane)
        monkeypatch.setattr(final_router, "_lane_" + lane, mocks[lane])
    return mocks


def label(intent, **kwargs):
    return Decision(intent, source="model", backend="clef", confidence=0.99, **kwargs)


def test_n21_missing_alert_verb_does_the_only_possible_switch(ctx, monkeypatch):
    # 09/12: thiếu động từ thì làm việc duy nhất làm được (đang tắt -> bật, đang bật -> tắt), không hỏi lại.
    monkeypatch.setattr(final_router.sessions, "close_device", Mock())
    ctx.device_state["alerting"] = False
    reply = asyncio.run(final_router.route(ctx, label("alert_on"), "Cảnh báo vật cản"))
    assert reply.live == "nav" and list(reply.speech) == [final_router.SAFE_MODE_ON]
    ctx.device_state["alerting"] = True
    reply = asyncio.run(final_router.route(ctx, label("alert_on"), "Cảnh báo vật cản"))
    assert reply.live is None and list(reply.speech) == [final_router.SAFE_MODE_OFF]


@pytest.mark.parametrize("text", [
    "Đừng bật cảnh báo vật cản", "Không bật cảnh báo vật cản", "Thôi bật cảnh báo",
    "Bật hay tắt cảnh báo vật cản", "Tắt cảnh báo rồi bật cảnh báo",
    "Bật cảnh báo vật cản, tắt đi", "Bật cảnh báo nhưng đừng mở cảnh báo nữa",
])
def test_n22_negation_and_conflict_never_enable(ctx, text):
    for intent in ("alert_off", "alert_on"):
        reply = asyncio.run(final_router.route(ctx, label(intent), text))
        assert reply.live is None and reply.speech
        if intent == "alert_off" and text.startswith(("Đừng", "Không")):
            assert list(reply.speech) == ["Cảnh báo đang tắt rồi"]
    ctx.prewarmer.session.assert_not_called()


def test_n22_decision_off_idle_without_verb(ctx):
    # Đang tắt, thiếu động từ: chỉ bật được -> bật luôn (vô hại, bíp báo đã bật).
    reply = asyncio.run(final_router.route(ctx, label("alert_off"), "Cảnh báo"))
    assert reply.live == "nav" and list(reply.speech) == [final_router.SAFE_MODE_ON]


def test_n22_contextual_stop_clears_active_alert(ctx, monkeypatch):
    ctx.device_state["alerting"] = True
    close = Mock()
    monkeypatch.setattr(final_router.sessions, "close_device", close)
    reply = asyncio.run(final_router.route(ctx, label("alert_off"), "Thôi đừng báo nữa"))
    assert list(reply.speech) == [final_router.SAFE_MODE_OFF]
    close.assert_called_once_with(ctx.device, "nav")


def test_n21_alert_clarification_accepts_short_answer(ctx):
    ctx.context_turns = (
        conversation.Turn(0, "alert_on", "C", "Cảnh báo", "Bạn muốn bật hay tắt cảnh báo?", status="reprompt"),
    )
    reply = asyncio.run(final_router.route(ctx, label("chat"), "Bật"))
    assert reply.live == "nav"


def test_n21_explicit_obstacle_reminder_survives_stt_variant(ctx):
    reply = asyncio.run(final_router.route(ctx, label("alert_on"), "Ở vật chắn đường thì nhắc tôi ngay"))
    assert reply.live == "nav"


@pytest.mark.parametrize("text,wrong", FEATURE_QUESTIONS)
def test_n23_n25_feature_questions_override_action(ctx, lanes, monkeypatch, text, wrong):
    monkeypatch.setattr(hearfix, "suggest", Mock(return_value=hearfix.Suggestion("act", "alert_on", 0.99)))
    reply = asyncio.run(final_router.route(ctx, label(wrong), text))
    assert (reply.intent, reply.lane) == ("chat", "A")
    assert reply.live is None and not phone.has_pending(ctx.device)
    ctx.prewarmer.session.assert_not_called()
    ctx.image.assert_not_awaited()
    lanes["d"].assert_not_awaited()


@pytest.mark.parametrize("text,intent", POLITE_COMMANDS + [
    ("Nhắn cho mẹ là nếu mai mưa thì mình đi bằng cách nào?", "message_send"),
    ("Nhắn cho mẹ là bật cảnh báo rồi tắt cảnh báo.", "message_send"),
])
def test_n23_n25_polite_commands_still_dispatch(ctx, lanes, text, intent):
    ctx.device_state["alerting"] = intent == "alert_off"
    reply = asyncio.run(final_router.route(ctx, label(intent), text))
    assert reply.intent == intent
    assert reply.lane == intent_early.LANE[intent]
    if intent == "alert_on":
        assert reply.live == "nav"
    elif intent == "alert_off":
        assert list(reply.speech) == [final_router.SAFE_MODE_OFF]


def test_n25_feature_question_does_not_fill_pending_message(ctx, lanes):
    phone.set_pending_body(ctx.device, "mẹ")
    text = "Kính có đọc được tin nhắn không?"
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert (reply.intent, reply.lane) == ("chat", "A")
    lanes["d"].assert_not_awaited()


@pytest.mark.parametrize("text,intent,prob", [
    ("Hôm qua tôi gọi cho mẹ", "contact_call", 0.87),
    ("Lúc nãy mở bài Lạc Trôi trên đài", "music_play", 0.95),
    ("Hồi sáng mình gọi điện cho anh Nam", "contact_call", 0.9),
    ("Tôi đã phát nhạc lúc đang đi bộ", "music_play", 0.9),
])
def test_n24_hearfix_does_not_turn_narrative_into_action(ctx, lanes, monkeypatch, text, intent, prob):
    suggest = Mock(return_value=hearfix.Suggestion("confirm", intent, prob))
    monkeypatch.setattr(hearfix, "suggest", suggest)
    monkeypatch.setattr(phone, "extract", AsyncMock(return_value={}))
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert (reply.intent, reply.lane) == ("chat", "A")
    suggest.assert_not_called()
    phone.extract.assert_not_awaited()
    assert not phone.has_pending(ctx.device)


def test_n24_hearfix_still_rescues_a_command_with_a_time_reference(ctx, monkeypatch):
    monkeypatch.setattr(hearfix, "suggest", Mock(return_value=hearfix.Suggestion("confirm", "contact_call", 0.9)))
    monkeypatch.setattr(phone, "extract", AsyncMock(return_value={"contact_name": "mẹ"}))
    reply = asyncio.run(final_router.route(ctx, label("chat"), "Tội lại cho mẹ như hôm qua"))
    assert reply.reprompt == ["hearfix"]
    assert phone.take_pending_confirm(ctx.device) == ("contact_call", {"contact_name": "mẹ"})


@pytest.mark.parametrize("text,intent,mode,prior", [
    ("Nhân đôi", "ocr", "reread", "Số phòng là 27."),
    ("Cộng thêm 5", "ocr", "read", "Số phòng là 27."),
    ("Còn mấy giờ nữa mới mở?", "ocr", "read", "Giờ mở cửa là tám giờ."),
    ("Bao lâu nữa đến giờ đóng cửa?", "chat", "read", "Giờ đóng cửa là mười bảy giờ."),
    ("Cái đầu rẻ hơn bao nhiêu?", "money", "read", "Món đầu 20 nghìn, món sau 30 nghìn."),
])
def test_n26_inference_after_ocr_uses_history_without_an_image(ctx, monkeypatch, text, intent, mode, prior):
    monkeypatch.setattr(final_router.config, "ASK_WEB_TOOL", False)  # canh đường tra mạng cũ (needs_web)
    ctx.context_turns = (conversation.Turn(0, "ocr", "B", "Đọc bảng", "Đã đọc.", prior),)
    answer = Mock(return_value=())
    monkeypatch.setattr(final_router.general, "answer", answer)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, stream: stream)
    monkeypatch.setattr(hearfix, "suggest", Mock())
    reply = asyncio.run(final_router.route(ctx, label(intent, ocr_mode=mode, followup=0.95, needs_web=True), text))
    assert (reply.intent, reply.lane) == ("chat", "A")
    assert reply.live is None and not reply.cues
    ctx.image.assert_not_awaited()
    hearfix.suggest.assert_not_called()
    answer.assert_called_once_with(
        "chat", text, None, history=conversation.context_for("chat", 0.95, ctx.context_turns),
    )
    assert prior in answer.call_args.kwargs["history"][-1]["content"]


def test_n26_ocr_repeat_still_reads_the_result(ctx):
    prior = "Số phòng là 27."
    ctx.context_turns = (conversation.Turn(0, "ocr", "B", "Đọc bảng", prior, prior),)
    reply = asyncio.run(final_router.route(ctx, label("ocr", ocr_mode="reread", followup=0.95), "Đọc lại giúp tôi"))
    assert list(reply.speech) == [prior]
    ctx.image.assert_not_awaited()


def test_n23_n25_decision_prompt_distinguishes_features_and_polite_commands():
    question = clef._questions()["intent"]
    assert "cách dùng" in question["criteria"]["ask"]
    assert "Gọi cho mẹ được không" in question["instructions"]
    assert "Mẹ có nhắn gì không" in clef._questions()["contact_action"]["criteria"]["message_read"]


def test_n27_clef_log_includes_followup(monkeypatch, caplog):
    body = {"answers": {"intent": {"choice": "ask", "confidence": 0.99}, "followup": {"noul": 0.87}}}
    response = Mock()
    response.json.return_value = body
    monkeypatch.setattr(clef, "available", lambda: True)
    monkeypatch.setattr(clef, "_google", lambda: True)
    monkeypatch.setattr(clef, "_get_client", lambda: SimpleNamespace(post=AsyncMock(return_value=response)))
    with caplog.at_level("INFO", logger="blind_assist"):
        result = asyncio.run(clef.classify("Nhân đôi"))
    assert result.followup == 0.87
    assert "followup=0.87" in caplog.text


@pytest.mark.parametrize("text", [
    "Mát cành máu vật cản", "Mách cành máu vật cản", "Một chế độ cảnh báo chướng ngại vật",
    "Mat canh bao vat can", "Mo canh bao chuong ngai vat",
])
def test_e2e09_object_anchors_misheard_alert_on(ctx, text):
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert (reply.intent, reply.live, list(reply.speech)) == ("alert_on", "nav", [final_router.SAFE_MODE_ON])


@pytest.mark.parametrize("text", ["Các chế độ cảnh báo chướng ngại vật", "Tat canh bao vat can"])
def test_e2e09_object_anchors_misheard_alert_off(ctx, monkeypatch, text):
    ctx.device_state["alerting"] = True
    close = Mock()
    monkeypatch.setattr(final_router.sessions, "close_device", close)
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert (reply.intent, reply.live, list(reply.speech)) == ("alert_off", None, [final_router.SAFE_MODE_OFF])
    close.assert_called_once_with(ctx.device, "nav")


@pytest.mark.parametrize("text", [
    "Mát cành máu vật cản hay tắt cảnh báo", "Đừng mát cành máu vật cản",
    "Mẹ bảo mát cành máu vật cản", "Mát cành máu vật cản hoạt động thế nào",
])
def test_e2e09_fuzzy_alert_does_not_override_qualifiers(ctx, lanes, text):
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert reply.live is None


def test_e2e09_chat_about_unspecified_alert_turns_it_on(ctx, lanes):
    reply = asyncio.run(final_router.route(ctx, label("chat"), "Chế độ cảnh báo chướng ngại vật"))
    assert reply.live == "nav" and list(reply.speech) == [final_router.SAFE_MODE_ON]
    lanes["a"].assert_not_awaited()


def test_e2e09_ambiguous_off_never_becomes_on(ctx):
    reply = asyncio.run(final_router.route(ctx, label("chat"), "Các chế độ cảnh báo chướng ngại vật"))
    assert (reply.intent, reply.live, reply.speech) == ("alert_off", None, [final_router.ALERT_CHOICE])


@pytest.mark.parametrize("text", [
    "Mẹ bảo tôi nhớ gọi điện cho bà vào cuối tuần",
    "Có nhiều người đi ngang qua các gian hàng trong hội chợ rồi mới ghé vào quán ở phía bên kia đường",
])
def test_e2e09_confident_chat_skips_hearfix(ctx, lanes, monkeypatch, text):
    suggest = Mock(return_value=hearfix.Suggestion("confirm", "contact_call", 0.87))
    monkeypatch.setattr(hearfix, "suggest", suggest)
    monkeypatch.setattr(phone, "extract", AsyncMock(return_value={}))
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert (reply.intent, reply.lane) == ("chat", "A")
    suggest.assert_not_called()


@pytest.mark.parametrize("text,state,intent,params", [
    ("Tin gắn đường", "navigating", "nav_stop", None),
    ("Phim ngắn đường", "navigating", "nav_stop", None),
])
def test_e2e09_stateful_stop_beats_ocr(ctx, lanes, text, state, intent, params):
    ctx.device_state[state] = True
    reply = asyncio.run(final_router.route(ctx, label("ocr", ocr_mode="reread"), text))
    assert (reply.intent, reply.lane) == (intent, "D")
    if params:
        assert lanes["d"].await_args.kwargs["params"] == params
    ctx.device_state.clear()
    reply = asyncio.run(final_router.route(ctx, label("ocr"), text))
    assert (reply.intent, reply.lane) == ("ocr", "B")


@pytest.mark.parametrize("text", ["Mấy giờ rồi", "Hôm nay là ngày mấy", "Một ngày thứ mấy"])
def test_e2e09_local_clock_skips_decision(monkeypatch, text):
    model = AsyncMock(return_value=None)
    monkeypatch.setattr(intent_early.classifier, "available", lambda: True)
    monkeypatch.setattr(intent_early.classifier, "classify", model)

    async def decide():
        early = intent_early.EarlyIntent()
        early.on_partial(text, now=10)
        early.on_partial(text, now=20)
        return await early.decide(text)

    d = asyncio.run(decide())
    assert (d.intent, d.lane) == ("chat", "A")
    model.assert_not_awaited()


def test_e2e09_vocative_and_future_self_action_stay_chat(monkeypatch):
    classifier = AsyncMock(return_value=clef.ClefResult("message_send", 0.95))
    monkeypatch.setattr(intent_early.classifier, "classify", classifier)
    d = asyncio.run(intent_early.EarlyIntent().decide("Lan ơi lát nữa em gọi bố nhé"))
    assert (d.intent, d.lane) == ("chat", "A")
    classifier.assert_not_awaited()


def test_e2e09_explicit_no_more_music_is_stop(ctx, lanes):
    text = "Thôi đừng mờ nhạc nữa để tôi yên một chút"
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert (reply.intent, reply.lane) == ("music_stop", "D")


@pytest.mark.parametrize("text,intent", [("Táo ấy", "chat"), ("Đọc cái đó", "ocr")])
def test_e2e09_short_reference_needs_a_verb_to_reread(ctx, lanes, text, intent):
    reply = asyncio.run(final_router.route(ctx, label("ocr", ocr_mode="reread"), text))
    assert (reply.intent, reply.lane) == (intent, "A")


@pytest.mark.parametrize("prior_image", [False, True])
def test_e2e09_short_reference_requires_visual_context_for_ask(ctx, lanes, prior_image):
    if prior_image:
        ctx.context_turns = (conversation.Turn(0, "ask", "A", "Quả này là gì?", "Một quả táo."),)
    reply = asyncio.run(final_router.route(ctx, label("ask"), "Táo ấy"))
    assert (reply.intent, reply.lane) == ("ask" if prior_image else "chat", "A")


@pytest.mark.parametrize("frame_age", [0.0, 2.0, None])
def test_hazard_question_uses_only_fresh_live_frame(ctx, monkeypatch, frame_age):
    from live.session import sessions

    active = sessions.claim(sessions.create(ctx.device, "nav").token)
    if frame_age is not None:
        active.latest_nav_frame = (time.monotonic() - frame_age, b"live")
    ctx.device_state["alerting"] = True
    ctx.image.return_value = SimpleNamespace(
        jpeg=b"turn", arrived_at=time.monotonic(), llm_jpeg=lambda: b"turn",
    )
    monkeypatch.setattr(final_router.image_quality, "reject_reason", lambda *_: None)
    monkeypatch.setattr(final_router, "_sync", lambda _ctx, stream: stream)
    used_images = []

    async def fake_answer(intent, text, image, **kwargs):
        assert intent == "hazard"
        used_images.append(image)
        yield "Có ghế ở phía trước."

    monkeypatch.setattr(final_router.general, "answer", fake_answer)

    async def run():
        command = clef.decode({
            "intent": {"choice": "go", "confidence": 0.95},
            "go_action": {"choice": "question"},
        }, ctx.device_state)
        reply = await final_router.route(ctx, label(command.intent, go_action=command.go_action),
                                         "Đi thẳng được không?")
        assert (reply.intent, reply.lane, reply.live) == ("hazard", "A", None)
        assert [p async for p in reply.speech] == ["Có ghế ở phía trước."]

    try:
        asyncio.run(run())
        assert used_images == [b"live" if frame_age == 0 else b"turn"]
        assert ctx.image.await_count == (0 if frame_age == 0 else 1)
        assert sessions.active(ctx.device) is active
    finally:
        sessions.release(active)


@pytest.mark.parametrize("intent", sorted(image_quality.SCENE_INTENTS))
@pytest.mark.parametrize("usable_source", ["nav", "turn", None])
def test_lane_a_checks_both_scene_sources_before_speaking(ctx, monkeypatch, intent, usable_source):
    from live.session import sessions
    from tests.test_image_quality import _flat

    usable, dark = _flat(130), _flat(8)
    session = sessions.claim(sessions.create(ctx.device, "nav").token)
    session.latest_nav_frame = (time.monotonic(), usable if usable_source == "nav" else dark)
    turn = usable if usable_source == "turn" else dark
    ctx.image.return_value = SimpleNamespace(jpeg=turn, arrived_at=time.monotonic(), llm_jpeg=lambda: turn)
    monkeypatch.setattr(final_router, "_sync", lambda _ctx, stream: stream)

    async def answer(label, text, image, **kwargs):
        assert image == usable
        yield "Bên trái có ghế."

    monkeypatch.setattr(final_router.general, "answer", answer)

    async def run():
        reply = await final_router._lane_a(ctx, Decision(intent), "Mô tả phía trước.")
        assert (reply.intent, reply.lane) == (intent, "A")
        if usable_source is None:
            assert reply.speech == [image_quality.SCENE_DARK]
            assert reply.outcome == "rejected_image"
        else:
            assert [p async for p in reply.speech] == ["Bên trái có ghế."]

    try:
        asyncio.run(run())
    finally:
        sessions.release(session)


def test_go_stop_closes_manual_obstacle_mode_and_stops_route(ctx, monkeypatch):
    from live.session import sessions

    active = sessions.claim(sessions.create(ctx.device, "nav").token)
    ctx.device_state.update(navigating=True, alerting=True)
    spoken = Mock(return_value=iter(["Đã dừng chỉ đường."]))
    monkeypatch.setattr(final_router.phone, "speech", spoken)
    result = asyncio.run(final_router.route(ctx, label("nav_stop", go_action="stop"), "Tắt cảnh báo vật cản."))
    assert result.intent == "nav_stop"
    assert active.closed.is_set()
    spoken.assert_called_once_with("nav_stop", "Tắt cảnh báo vật cản.", {})
    assert list(result.speech) == [final_router.SAFE_MODE_OFF, "Đã dừng chỉ đường."]


def test_go_start_without_destination_uses_obstacle_mode(ctx):
    result = asyncio.run(final_router.route(ctx, label("alert_on", go_action="start"),
                                            "Bật chế độ di chuyển an toàn."))
    assert result.intent == "alert_on" and result.live == "nav"
