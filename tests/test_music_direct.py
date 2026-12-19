"""Nhạc: nghe rõ lệnh thì phát luôn, không hỏi lại; hạn chờ ngắn; không nói bừa tiến độ."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import config
from handlers import music
from lanes import phone
from pipeline import final_router
from pipeline.intent_early import Decision


@pytest.fixture
def ctx(monkeypatch):
    ctx = final_router.TurnContext("music-direct", "test", Mock(), None)
    ctx.prewarmer.session.return_value = SimpleNamespace(token="t")
    ctx.image = AsyncMock(return_value=None)
    phone.clear_pending(ctx.device)
    monkeypatch.setattr(final_router, "_fire_after_readback",
                        lambda ctx, intent, text, params, deliver=None: (phone.readback(intent, params), lambda s: None))
    yield ctx
    phone.clear_pending(ctx.device)


def run(ctx, intent, params, backend="clef", confidence=0.94):
    d = Decision(intent, source="model", backend=backend, confidence=confidence)
    return asyncio.run(final_router._lane_d(ctx, d, "mở bài lạc trôi", dict(params)))


def test_clear_music_command_plays_without_question(ctx):
    reply = run(ctx, "music_play", {"song": "lạc trôi của sơn tùng"})
    assert list(reply.speech) == ["Mở nhạc lạc trôi của sơn tùng."]
    assert not reply.reprompt


# 09/12 người dùng chốt: lệnh nhầm vô hại (nhạc, chỉ đường) làm luôn sau đọc lại, không hỏi "phải không?".
@pytest.mark.parametrize("backend,confidence", [("hearfix", 0.99), ("clef", 0.5), ("", 0.99)])
def test_unsure_music_command_plays_after_readback(ctx, backend, confidence):
    reply = run(ctx, "music_play", {"song": "lạc trôi"}, backend, confidence)
    assert not reply.reprompt
    assert list(reply.speech) == ["Mở nhạc lạc trôi."]


def test_navigation_starts_after_readback(ctx):
    reply = run(ctx, "nav_start", {"destination": "chợ Bến Thành"}, confidence=1.0)
    assert not reply.reprompt
    assert list(reply.speech) == ["Điểm đến là chợ Bến Thành. Nếu sai, bấm nút để huỷ."]


def test_music_wait_is_short_and_progress_claims_nothing():
    assert config.VISIONCARE_MUSIC_RESULT_TIMEOUT_SECONDS <= 13
    assert not any("Đã mở" in line for line in music._PLAY_PROGRESS)


def run_text(ctx, intent, text, params, confidence=0.94):
    d = Decision(intent, source="model", backend="clef", confidence=confidence)
    return asyncio.run(final_router._lane_d(ctx, d, text, dict(params)))


def test_emergency_calls_without_question(ctx):
    for text in ("Cấp cứu gọi người thân giúp tôi", "Tôi không thở được, cấp cứu"):
        reply = run_text(ctx, "emergency_call", text, {})
        assert list(reply.speech) == ["Đang gọi người thân khẩn cấp.\nBấm nút để huỷ.\n"], text


@pytest.mark.parametrize("text", ["Đừng gọi cấp cứu", "Không cần cấp cứu đâu", "Nếu cấp cứu thì kính làm gì",
                                  "Thôi khỏi cấp cứu"])
def test_emergency_negated_or_hypothetical_still_asks(ctx, text):
    assert run_text(ctx, "emergency_call", text, {}).reprompt == ["confirm"]


def test_message_reads_whole_content_then_sends(ctx, monkeypatch):
    reply = run_text(ctx, "message_send", "nhắn cho mẹ là con không cần đón",
                     {"contact_name": "mẹ", "text": "con không cần đón"})
    assert list(reply.speech) == ["Nhắn cho mẹ: con không cần đón."]
    reply = run_text(ctx, "message_send", "đừng nhắn cho mẹ", {"contact_name": "mẹ", "text": "x"})
    assert reply.reprompt == ["confirm"]


def test_phone_call_still_asks(ctx, monkeypatch):
    assert run_text(ctx, "contact_call", "gọi cho mẹ", {"contact_name": "mẹ"}, 1.0).reprompt == ["confirm"]
