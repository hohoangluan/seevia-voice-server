import asyncio
from unittest.mock import Mock

import pytest

import config
from lanes import phone
from models.clef import ClefResult
from pipeline import final_router, intent_early
from pipeline.intent_early import Decision, EarlyIntent


@pytest.mark.parametrize("text", ["Anh đi", "Luôn nên", "Ở đây", "Em yêu", "Đi", "Các bạn"])
def test_short_unmatched_noise_skips_classifier_even_with_an_active_alert(monkeypatch, text):
    async def classify(*args):
        pytest.fail("Câu ngắn không khớp lệnh không được vào model")

    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    decision = asyncio.run(EarlyIntent({"alerting": True}).decide(text))
    assert decision.source == "no_speech" and not decision.intent


@pytest.mark.parametrize(("text", "mode", "expected"), [
    ("Dừng", "alerting", "alert_off"),
    ("Tắt", "music_playing", "music_stop"),
    ("Tắt ngay", "navigating", "nav_stop"),
    ("Rừng đi", "walking_navigation", "nav_stop"),
])
def test_short_stop_uses_the_active_mode(text, mode, expected):
    decision = asyncio.run(EarlyIntent({mode: True}).decide(text))
    assert (decision.intent, decision.source) == (expected, "keyword-stop")


@pytest.mark.parametrize(("text", "intent"), [
    ("Tin nhắn", "message_read"), ("Bật cảnh báo", "alert_on"), ("Mấy giờ", "chat"),
])
def test_clear_short_command_survives_without_model(monkeypatch, text, intent):
    async def unavailable(*args):
        return None

    monkeypatch.setattr(intent_early.classifier, "classify", unavailable)
    assert asyncio.run(EarlyIntent().decide(text)).intent == intent


def test_low_confidence_switch_does_not_overrule_visual_keyword(monkeypatch):
    async def classify(*args):
        return ClefResult("alert_on", config.ALERT_MIN_CONF - 0.01, go_action="start")

    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    decision = asyncio.run(EarlyIntent().decide("Đồng chung trước mặt giúp đỡ"))
    assert (decision.intent, decision.source) == ("space", "keyword")


@pytest.fixture
def ctx():
    result = final_router.TurnContext("state-command-test", "test", Mock(), None)
    result.prewarmer.session.return_value.token = "alert-test"
    yield result
    phone.clear_pending(result.device)


@pytest.mark.parametrize(("confidence", "known", "expected"), [
    (0.01, True, None), (1.0, False, None), (1.0, True, "nav"),
])
def test_implicit_alert_requires_a_known_high_score(ctx, confidence, known, expected):
    decision = Decision("alert_on", source="model-cache", backend="clef", go_action="start",
                        confidence=confidence, confidence_known=known)
    reply = asyncio.run(final_router.route(ctx, decision, "Luôn theo dõi giúp tôi"))
    assert reply.live == expected
    if expected is None:
        assert reply.reprompt == ["clarify_alert"]


@pytest.mark.parametrize(("intent", "text", "params", "clear_text"), [
    ("music_play", "Bài đó rất hay", {"song": "Gọi tên em"}, "Mở bài Gọi tên em"),
    ("nav_start", "Chỗ đó rất đẹp", {"destination": "Chợ Bến Thành"}, "Chỉ đường đến chợ Bến Thành"),
])
def test_phone_start_requires_clear_words_or_high_confidence(monkeypatch, ctx, intent, text, params, clear_text):
    arm = Mock()
    fire = Mock(return_value=("Đã nghe.", arm))
    monkeypatch.setattr(final_router, "_fire_after_readback", fire)
    decision = Decision(intent, source="model", backend="clef", confidence=config.ALERT_MIN_CONF - 0.01)
    reply = asyncio.run(final_router._lane_d(ctx, decision, text, params))
    assert reply.reprompt == ["confirm"]
    fire.assert_not_called()

    assert asyncio.run(final_router._lane_d(ctx, decision, clear_text, params)).on_audio_start is arm
    decision.confidence = config.ALERT_MIN_CONF
    assert asyncio.run(final_router._lane_d(ctx, decision, text, params)).on_audio_start is arm


@pytest.mark.parametrize(("intent", "expected"), [
    ("nav_stop", ["confirm"]), ("music_stop", ["confirm"]), ("music_volume", []),
])
def test_uncertain_model_cannot_stop_or_change_volume(monkeypatch, ctx, intent, expected):
    ran = Mock()
    monkeypatch.setattr(phone, "speech", ran)
    decision = Decision(intent, source="model", backend="clef", confidence=0.5)
    reply = asyncio.run(final_router._lane_d(ctx, decision, "Đoạn đó nghe nhỏ", {}))
    assert reply.reprompt == expected
    if intent == "music_volume":
        assert reply.cues == ["no_speech"]
    ran.assert_not_called()
