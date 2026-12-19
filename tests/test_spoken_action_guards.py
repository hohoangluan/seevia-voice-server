"""Không để nhãn hay tham số AI lấn át lời người dùng khi điều khiển kính và SIM."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from lanes import phone
from pipeline import final_router
from pipeline.intent_early import Decision


@pytest.fixture
def ctx(monkeypatch):
    device = "qa-spoken-actions"
    phone.clear_pending(device)
    for owner, name in ((final_router, "_fire_after_readback"), (phone, "speech"),
                        (final_router.sessions, "close_device")):
        monkeypatch.setattr(owner, name, Mock(side_effect=AssertionError(name)))
    yield final_router.TurnContext(device, "qa", Mock(), None)
    phone.clear_pending(device)


def route(ctx, text, guess):
    decision = Decision(guess, source="model", backend="gemma", confidence=0.999)
    return asyncio.run(final_router.route(ctx, decision, text))


@pytest.mark.parametrize("intent", ["alert_off", "alert_on", "nav_stop", "music_stop"])
@pytest.mark.parametrize("answer", ["Không", "Thôi", "Hủy đi"])
def test_refusal_beats_model_repeating_previous_intent(ctx, intent, answer):
    phone.set_pending_confirm(ctx.device, intent, {})
    reply = route(ctx, answer, intent)
    assert reply.outcome == "cancelled" and not reply.live
    assert list(reply.speech) == [final_router.KEEP_MESSAGE]
    assert not phone.has_pending(ctx.device)


@pytest.mark.parametrize("text", ["Đừng tắt cảnh báo", "Tôi không muốn tắt cảnh báo vật cản"])
def test_keep_active_alert_even_if_model_says_stop(ctx, text):
    ctx.device_state["alerting"] = True
    reply = route(ctx, text, "alert_off")
    assert list(reply.speech) == [final_router.KEEP_MESSAGE]


@pytest.mark.parametrize("intent, text", [
    ("emergency_call", "Đừng gọi cấp cứu"),
    ("emergency_call", "Tôi không muốn gọi khẩn cấp"),
    ("emergency_call", "Nếu cần gọi cấp cứu"),
    ("message_send", "Đừng nhắn cho mẹ"),
    ("contact_call", "Tôi không muốn gọi cho mẹ"),
])
def test_confident_prediction_cannot_override_negative_or_conditional(ctx, intent, text):
    params = {} if intent == "emergency_call" else {"contact_name": "mẹ", "text": "về nhà"}
    d = Decision(intent, source="model", backend="gemma", confidence=0.999)
    reply = asyncio.run(final_router._lane_d(ctx, d, text, params))
    assert reply.reprompt or reply.outcome == "cancelled"
    assert not reply.awaits_action


@pytest.mark.parametrize("cancel", ["Hủy, không nhắn nữa", "Đừng gửi", "Không gửi tin nhắn nữa", "Thôi bỏ đi"])
def test_cancel_is_not_the_sms_body(ctx, cancel):
    phone.set_pending_body(ctx.device, "Mẹ")
    reply = route(ctx, cancel, "chat")
    assert reply.outcome == "cancelled" and not phone.has_pending(ctx.device)


@pytest.mark.parametrize("body", ["Con không về nữa", "Đừng quên đón con", "Mai đừng gửi tiền nữa"])
def test_normal_negative_sentence_can_still_be_dictated(ctx, monkeypatch, body):
    phone.set_pending_body(ctx.device, "Mẹ")
    fire = Mock(return_value=("đọc lại", Mock()))
    monkeypatch.setattr(final_router, "_fire_after_readback", fire)
    reply = route(ctx, body, "chat")
    assert reply.params == {"contact_name": "Mẹ", "text": body}
    fire.assert_called_once()


@pytest.mark.parametrize("spoken, heard, choice", [
    ("Gọi giúp tôi cho Lan", "", "Mẹ"),
    ("Gọi cho Lan", "Mẹ", "Mẹ"),
    ("Gọi Minh Anh", "Minh Anh", "Minh Khang"),
    ("Gọi anh Minh Anh", "Minh", "Minh"),
])
def test_generated_or_partial_name_needs_confirmation(ctx, monkeypatch, spoken, heard, choice):
    monkeypatch.setattr(phone, "_tool_args", AsyncMock(return_value={
        "contact": choice, "contact_heard": heard, "candidates": [],
    }))
    result = asyncio.run(phone.extract_phone_contact("contact_call", spoken, {choice: ("***123",)}))
    assert "contact_name" not in result


def test_explicit_sms_body_keeps_last_word_and_does_not_use_name_in_body(ctx, monkeypatch):
    book = {"Mẹ": ("***123",), "Lan": ("***456",)}
    result = asyncio.run(phone.extract_phone_contact("message_send", "Nhắn cho mẹ là gọi Lan ngay", book))
    assert result == {"contact_name": "Mẹ", "phone_book": True, "text": "gọi Lan ngay"}
    monkeypatch.setattr(phone, "_tool_args", AsyncMock(return_value={
        "contact": "Lan", "contact_heard": "Lan", "text": "về nhà", "candidates": [],
    }))
    result = asyncio.run(phone.extract_phone_contact("message_send", "Nhắn cho Minh là gọi Lan ngay", book))
    assert "contact_name" not in result
    assert result.get("text") == "gọi Lan ngay"


@pytest.mark.parametrize("intent, words", [
    ("music_stop", "Đừng tắt nhạc"),
    ("nav_stop", "Đừng dừng chỉ đường"),
    ("alert_on", "Không bật cảnh báo"),
    ("alert_off", "Kính ơi, đừng tắt cảnh báo"),
])
def test_negated_command_cannot_confirm_repeated_action(ctx, intent, words):
    phone.set_pending_confirm(ctx.device, intent, {})
    result = route(ctx, words, intent)
    assert result.outcome == "cancelled" and not result.live
    assert not phone.has_pending(ctx.device)


@pytest.mark.parametrize("intent, words", [
    ("music_stop", "Đừng tắt nhạc"),
    ("nav_stop", "Tôi không muốn dừng dẫn đường"),
    ("message_read", "Kính ơi, đừng đọc tin nhắn"),
    ("music_volume", "Không cần tăng âm lượng"),
])
def test_negative_direct_controls_do_not_perform_action(ctx, intent, words, monkeypatch):
    monkeypatch.setattr(final_router, "_params", AsyncMock(return_value={}))
    result = route(ctx, words, intent)
    assert result.outcome == "cancelled" and not result.awaits_action


def test_missing_verb_when_music_playing_needs_confirmation(ctx, monkeypatch):
    ctx.device_state["music_playing"] = True
    unclear = Decision("", source="no_speech")
    result = asyncio.run(final_router.route(ctx, unclear, "Nhạc lại"))
    assert list(result.speech) == [phone.STOP_QUESTIONS["music_stop"]]
    assert result.reprompt and not result.awaits_action
    monkeypatch.setattr(phone, "speech", Mock(return_value=["Dừng nhạc"]))
    assert route(ctx, "Có", "chat").intent == "music_stop"
    phone.speech.assert_called_once()


@pytest.mark.parametrize("noise", ["", "Các bạn", "Lại", "Anh đi", "Mở lại"])
def test_unclear_speech_does_not_offer_unrelated_music_stop(ctx, noise):
    ctx.device_state["music_playing"] = True
    result = asyncio.run(final_router.route(ctx, Decision("", source="no_speech"), noise))
    assert result.cues == ["no_speech"] and not phone.has_pending(ctx.device)


@pytest.mark.parametrize("text", ["Đừng mở nhạc nữa", "Thôi, dừng nhạc"])
def test_request_to_end_playback_still_stops(ctx, text, monkeypatch):
    monkeypatch.setattr(phone, "speech", Mock(return_value=["Dừng nhạc"]))
    assert route(ctx, text, "music_stop").intent == "music_stop"
    phone.speech.assert_called_once()


def test_unrecognized_fragment_does_not_create_stop_question_when_idle(ctx):
    result = asyncio.run(final_router.route(ctx, Decision("", source="no_speech"), "Nhạc lại"))
    assert result.cues == ["no_speech"] and not phone.has_pending(ctx.device)


@pytest.mark.parametrize("answer", ["Không", "Có"])
def test_unclear_sms_verb_asks_before_using_literal_recipient_and_body(ctx, monkeypatch, answer):
    book = {"Mẹ": ("***123",), "Lan": ("***456",)}
    monkeypatch.setattr(final_router.phone_contacts, "cached", lambda device: book)
    monkeypatch.setattr(phone, "_tool_args", AsyncMock(return_value={
        "contact": "Lan", "contact_heard": "Lan", "text": "ngay", "candidates": [],
    }))
    utterance = "Khiến cho mẹ là gọi Lan ngay"
    params = asyncio.run(phone.extract_phone_contact("message_send", utterance, book))
    d = Decision("message_send", source="model", backend="gemma", confidence=0.999)
    question = asyncio.run(final_router._lane_d(ctx, d, utterance, params))
    assert list(question.speech) == ["Nhắn cho Mẹ phải không?"]
    assert not question.awaits_action
    fire = Mock(return_value=("đọc lại", Mock()))
    monkeypatch.setattr(final_router, "_fire_after_readback", fire)
    result = route(ctx, answer, "chat")
    if answer == "Có":
        assert result.params == {"contact_name": "Mẹ", "text": "gọi Lan ngay", "phone_book": True}
        fire.assert_called_once()
    else:
        assert result.outcome == "cancelled"
        fire.assert_not_called()


@pytest.mark.parametrize("body, wrong", [
    ("gọi cấp cứu ngay", "emergency_call"),
    ("tắt cảnh báo vật cản", "alert_off"),
    ("dừng nhạc", "music_stop"),
    ("dừng chỉ đường", "nav_stop"),
    ("gọi cho Lan", "contact_call"),
])
@pytest.mark.parametrize("answer", ["Có", "Không"])
def test_sms_content_never_executes_embedded_command(ctx, monkeypatch, body, wrong, answer):
    book = {"Mẹ": ("***123",), "Lan": ("***456",)}
    monkeypatch.setattr(final_router.phone_contacts, "cached", lambda device: book)
    phone.set_pending_confirm(ctx.device, wrong, {})
    result = route(ctx, "Nhắn cho mẹ là " + body, wrong)
    assert result.intent == "message_send" and result.reprompt and not result.awaits_action
    fire = Mock(return_value=("đọc lại", Mock()))
    monkeypatch.setattr(final_router, "_fire_after_readback", fire)
    result = route(ctx, answer, wrong)
    if answer == "Có":
        assert result.intent == "message_send"
        assert result.params == {"contact_name": "Mẹ", "text": body, "phone_book": True}
        fire.assert_called_once()
    else:
        assert result.outcome == "cancelled"
        fire.assert_not_called()


@pytest.mark.parametrize("wrong", ["music_stop", "nav_stop"])
def test_repeating_model_label_does_not_confirm_unrelated_sentence(ctx, wrong):
    phone.set_pending_confirm(ctx.device, wrong, {})
    assert route(ctx, "Tôi đang suy nghĩ", wrong).outcome == "cancelled"


@pytest.mark.parametrize("old, command, new", [
    ("nav_stop", "Dừng nhạc", "music_stop"),
    ("music_stop", "Dừng chỉ đường", "nav_stop"),
])
def test_new_stop_command_cannot_confirm_old_target(ctx, monkeypatch, old, command, new):
    phone.set_pending_confirm(ctx.device, old, {})
    monkeypatch.setattr(phone, "speech", Mock(return_value=["Đã dừng"]))
    monkeypatch.setattr(final_router, "_stop_obstacle_mode", Mock(return_value=False))
    assert route(ctx, command, old).intent == new
    phone.speech.assert_called_once_with(new, command, {})


@pytest.mark.parametrize("words", ["Tôi không muốn gửi nữa", "Đừng nhắn cho mẹ nữa", "Làm ơn đừng gửi"])
def test_decline_after_question_is_not_sms(ctx, words):
    phone.set_pending_body(ctx.device, "Mẹ")
    assert route(ctx, words, "chat").outcome == "cancelled"


def test_unclear_boundary_never_authorizes_name_from_end_of_sms(monkeypatch):
    monkeypatch.setattr(phone, "_tool_args", AsyncMock(return_value={
        "contact": "Lan", "contact_heard": "Lan", "text": "ngay", "candidates": [],
    }))
    result = asyncio.run(phone.extract_phone_contact(
        "message_send", "Nhắn cho mẹ gọi Lan ngay", {"Mẹ": ("***123",), "Lan": ("***456",)},
    ))
    assert not result.get("contact_name") and not result["candidates"]


def test_sms_without_device_book_uses_full_spoken_name_and_text(monkeypatch):
    monkeypatch.setattr(phone.phone_contacts, "cached", lambda device: None)
    monkeypatch.setattr(phone, "_tool_args", AsyncMock(side_effect=AssertionError("unneeded tool")))
    result = asyncio.run(phone.extract("message_send", "Nhắn cho anh Minh Anh là gọi Lan ngay nhé"))
    assert result == {"contact_name": "anh Minh Anh", "text": "gọi Lan ngay nhé"}


@pytest.mark.parametrize("intent", ["contact_call", "message_send", "emergency_call"])
def test_ambiguous_answer_does_not_repeat_sensitive_action(ctx, intent):
    phone.set_pending_confirm(ctx.device, intent, {"contact_name": "Mẹ"})
    reply = route(ctx, "Chờ tôi một chút", intent)
    assert reply.outcome == "cancelled" and not phone.has_pending(ctx.device)


def test_sms_command_overrides_pending_stop_even_when_body_names_another_control(ctx, monkeypatch):
    phone.set_pending_confirm(ctx.device, "nav_stop", {})
    monkeypatch.setattr(phone.phone_contacts, "cached", lambda device: {"Mẹ": ("***123",)})
    fire = Mock(return_value=("đọc lại", Mock()))
    monkeypatch.setattr(final_router, "_fire_after_readback", fire)
    reply = route(ctx, "Nhắn cho mẹ là dừng nhạc", "message_send")
    assert reply.intent == "message_send" and reply.params["text"] == "dừng nhạc"
    assert not phone.has_pending(ctx.device)
    fire.assert_called_once()


def test_oversize_sms_is_rejected_before_readback_or_scheduling(ctx, monkeypatch):
    monkeypatch.setattr(phone.phone_contacts, "cached", lambda device: {"Mẹ": ("***123",)})
    reply = route(ctx, "Nhắn cho mẹ là " + "ế" * 321, "message_send")
    assert not reply.awaits_action and reply.on_audio_start is None
    assert "320" in "".join(reply.speech) and not phone.has_pending(ctx.device)


@pytest.mark.parametrize("size", [320, 321])
def test_sms_handler_never_sends_a_truncated_message(monkeypatch, size):
    from handlers import phone as handler

    run_action = Mock(return_value=iter(["ok"]))
    monkeypatch.setattr(handler, "run_action", run_action)
    body = "ế" * size
    speech = list(handler.handle_message_sms(b"", "", {"contact_name": "Mẹ", "text": body}))
    if size == 321:
        assert "320" in "".join(speech)
        run_action.assert_not_called()
    else:
        assert run_action.call_args.args[2]["text"] == body


@pytest.mark.parametrize("suggested, expected", [("Chị Hoa", "Chị Hoa"), ("Lan", None), ("Hoa", None)])
def test_reference_can_only_use_the_previous_recipient_not_body(ctx, monkeypatch, suggested, expected):
    monkeypatch.setattr(phone.phone_contacts, "cached", lambda device: None)
    monkeypatch.setattr(phone.llm, "generate_json", AsyncMock(return_value={
        "contact_name": suggested, "text": "nội dung cũ",
    }))
    ctx.phone_context = [{"role": "assistant", "content": "Nhắn cho Chị Hoa: gọi Lan."}]
    result = asyncio.run(final_router._params(ctx, "message_send", "Nhắn thêm cho chị ấy là về ngay nhé"))
    assert result.get("contact_name") == expected
    assert result["text"] == "về ngay nhé"


@pytest.mark.parametrize("status", ["failed", "cancelled", "pending"])
def test_reference_cannot_reuse_failed_or_incomplete_turn(ctx, monkeypatch, status):
    from pipeline import conversation

    ctx.context_turns = (conversation.Turn(
        1, "contact_call", "D", "Gọi cho Chị Hoa", "Đang gọi cho Chị Hoa.", status=status,
    ),)
    monkeypatch.setattr(phone.llm, "generate_json", AsyncMock(side_effect=AssertionError("no basis")))
    d = Decision("message_send", backend="gemma", confidence=1.0, followup=1.0)
    result = asyncio.run(final_router.route(ctx, d, "Nhắn cho chị ấy là gọi Lan ngay"))
    assert not result.awaits_action and not phone.has_pending(ctx.device)
    assert result.outcome == "failed"


@pytest.mark.parametrize("answer", ["Có", "Không"])
def test_reference_asks_about_exact_prior_name_before_sending_new_body(ctx, monkeypatch, answer):
    from pipeline import conversation

    book = {"Chị Hoa": ("***123",), "Lan": ("***456",)}
    monkeypatch.setattr(phone.phone_contacts, "cached", lambda device: book)
    ctx.context_turns = (conversation.Turn(
        1, "message_send", "D", "Nhắn cho Chị Hoa là gọi Lan", "Nhắn cho Chị Hoa: gọi Lan.", status="succeeded",
    ),)
    d = Decision("message_send", backend="gemma", confidence=1.0, followup=1.0)
    result = asyncio.run(final_router.route(ctx, d, "Nhắn thêm cho chị ấy là con về muộn nhé"))
    assert list(result.speech) == ["Nhắn cho Chị Hoa phải không?"] and not result.awaits_action
    fire = Mock(return_value=("đọc lại", Mock()))
    monkeypatch.setattr(final_router, "_fire_after_readback", fire)
    reply = route(ctx, answer, "chat")
    if answer == "Có":
        assert reply.params == {"contact_name": "Chị Hoa", "text": "con về muộn nhé", "phone_book": True}
        fire.assert_called_once()
    else:
        assert reply.outcome == "cancelled"
        fire.assert_not_called()


def test_explicit_new_recipient_takes_priority_over_history(ctx, monkeypatch):
    ctx.phone_context = [{"role": "assistant", "content": "Đã gọi cho Chị Hoa."}]
    monkeypatch.setattr(phone.phone_contacts, "cached", lambda device: None)
    result = asyncio.run(final_router._params(ctx, "message_send", "Nhắn thêm cho Lan là gọi Chị Hoa ngay"))
    assert result == {"contact_name": "Lan", "text": "gọi Chị Hoa ngay"}
