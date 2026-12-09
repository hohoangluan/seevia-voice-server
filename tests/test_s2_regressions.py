import asyncio

import pytest

from handlers import result_speech
from lanes import phone
from live import messages
from pipeline import final_router
from pipeline.intent_early import Decision


@pytest.fixture
def ctx(monkeypatch):
    ctx = final_router.TurnContext("s2-regression", "t1", None, None)
    monkeypatch.setattr(final_router, "_fire_after_readback",
                        lambda ctx, intent, text, params: (phone.readback(intent, params), lambda _: None))
    yield ctx
    phone.clear_pending(ctx.device)


@pytest.mark.parametrize("text", ["Mở bài nào đó", "Mưa bay nào đó", "Mở một bài", "Mở bài bất kỳ"])
def test_generic_song_prompts_for_title(ctx, text):
    reply = asyncio.run(final_router._lane_d(
        ctx, Decision("music_play", backend="gemma", confidence=0.99), text, {"song": text}
    ))
    assert list(reply.speech) == ["Bạn muốn nghe bài gì?"]
    assert reply.on_audio_start is None


@pytest.mark.parametrize(("score", "uri", "direct"), [
    (0.25, "spotify:track:123", False),
    (0.99, None, False),
    (0.99, "spotify:track:123", True),
])
def test_named_track_needs_clear_title_and_catalog(ctx, monkeypatch, score, uri, direct):
    ctx.song_confidence = lambda title: score

    async def match(_):
        return uri

    monkeypatch.setattr(final_router, "_match_song", match, raising=False)
    reply = asyncio.run(final_router._lane_d(
        ctx, Decision("music_play", backend="gemma", confidence=0.99), "Mở bài Lạc Trôi",
        {"song": "Lạc Trôi"},
    ))
    if direct:
        assert reply.on_audio_start is not None
        assert reply.params["spotify_uri"] == uri
    else:
        assert list(reply.speech) == ["Mở bài Lạc Trôi phải không?"]
        assert reply.on_audio_start is None


@pytest.mark.parametrize("intent", ["chat", "message_send"])
@pytest.mark.parametrize("followup", [0.0, 0.05, 0.15, 0.3, 0.49])
def test_sms_followup_keeps_recipient(ctx, monkeypatch, intent, followup):
    async def extract(*_):
        return {"text": "Con sẽ về muộn"}

    monkeypatch.setattr(final_router, "_params", extract)
    monkeypatch.setattr(final_router, "_call_blocker", lambda _: None, raising=False)
    phone.set_pending_body(ctx.device, "Mẹ")
    reply = asyncio.run(final_router.route(
        ctx, Decision(intent, backend="gemma", confidence=0.95, followup=followup), "Con sẽ về muộn"
    ))
    assert list(reply.speech) == ["Nhắn cho Mẹ: Con sẽ về muộn."]
    assert reply.params["contact_name"] == "Mẹ"


def test_confirmed_sms_receipt_survives_cache_reset(monkeypatch, tmp_path):
    monkeypatch.setattr(messages, "SMS_LEDGER_PATH", tmp_path / "sms.sqlite3", raising=False)
    messages.reset()
    try:
        assert messages.mark_spoken("sms:kinh-a:1")
        messages.reset()
        assert messages.was_spoken("sms:kinh-a:1")
        assert not messages.was_spoken("sms:kinh-b:1")
    finally:
        messages.reset()


@pytest.mark.parametrize(("before", "after", "expected"), [
    (15, 15, "Âm lượng đã ở mức cao nhất."),
    (0, 0, "Âm lượng đã ở mức thấp nhất."),
    (7, 7, "Âm lượng vẫn ở mức 47 phần trăm."),
    (9, 10, "Âm lượng hiện ở mức 67 phần trăm."),
])
def test_volume_speech_uses_actual_stream_steps(before, after, expected):
    assert result_speech.speak_result("music_volume", {"request_state": "succeeded", "result": {
        "volume_state": "changed", "level": (after * 100 + 7) // 15,
        "before_step": before, "after_step": after, "max_step": 15,
    }}) == expected
