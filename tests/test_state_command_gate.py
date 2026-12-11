import asyncio

import pytest

import config
from models.clef import ClefResult
from pipeline import intent_early
from pipeline.intent_early import EarlyIntent


@pytest.mark.parametrize(("text", "label"), [
    ("Anh đi", "alert_on"), ("Luôn nên", "alert_on"), ("Đi", "alert_on"), ("Các bạn", "alert_off"),
    ("Em yêu", "music_play"), ("Ở đây", "nav_start"),
])
def test_short_unmatched_noise_never_changes_state(monkeypatch, text, label):
    async def classify(*args):
        return ClefResult(label, 0.99, go_action="start")

    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    decision = asyncio.run(EarlyIntent({"alerting": True}).decide(text))
    assert decision.source == "no_speech" and not decision.intent


@pytest.mark.parametrize(("text", "label"), [
    ("Gọi mẹ", "contact_call"), ("Thời tiết", "chat"), ("Tả cảnh", "space"), ("Xin chào", "chat"),
])
def test_short_real_commands_still_reach_the_classifier(monkeypatch, text, label):
    async def classify(*args):
        return ClefResult(label, 0.99)

    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    assert asyncio.run(EarlyIntent().decide(text)).intent == label


def test_short_unmatched_text_is_noise_when_classifier_fails(monkeypatch):
    async def unavailable(*args):
        return None

    monkeypatch.setattr(intent_early.classifier, "classify", unavailable)
    assert asyncio.run(EarlyIntent().decide("Em yêu")).source == "no_speech"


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
