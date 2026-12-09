import asyncio

import pytest

import app

from handlers import result_speech
from lanes import phone
from live import messages
from pipeline import final_router
from pipeline.intent_early import Decision
from pipeline.reply import Reply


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


# 09/12: không hỏi lại tên bài nữa. Khớp được Spotify thì gửi URI, không khớp thì để Android tìm (vẫn xác nhận bài thật).
@pytest.mark.parametrize(("score", "uri", "direct"), [
    (0.25, "spotify:track:123", True),
    (0.99, None, True),
    (0.54, "spotify:track:123", True),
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
        assert reply.params["spotify_uri"] == (uri or "spotify:search:L%E1%BA%A1c%20Tr%C3%B4i")
    else:
        assert list(reply.speech) == ["Mở bài Lạc Trôi phải không?"]
        assert reply.on_audio_start is None


@pytest.mark.parametrize("intent", ["chat", "message_send"])
@pytest.mark.parametrize("followup", [0.0, 0.05, 0.15, 0.3, 0.49])
def test_sms_followup_keeps_recipient(ctx, monkeypatch, intent, followup):
    async def extract(*_):
        return {"text": "Con sẽ về muộn"}

    monkeypatch.setattr(final_router, "_params", extract)
    phone.set_pending_body(ctx.device, "Mẹ")
    reply = asyncio.run(final_router.route(
        ctx, Decision(intent, backend="gemma", confidence=0.95, followup=followup), "Con sẽ về muộn"
    ))
    assert list(reply.speech) == ["Nhắn cho Mẹ: Con sẽ về muộn."]
    assert reply.params["contact_name"] == "Mẹ"


def test_web_question_is_not_sent_as_sms_body(ctx, monkeypatch):
    async def answer(*_):
        return Reply(speech=["Để tôi tra thời tiết."], intent="chat", lane="A")

    monkeypatch.setattr(final_router, "_lane_a", answer)
    phone.set_pending_body(ctx.device, "Mẹ")
    reply = asyncio.run(final_router.route(
        ctx, Decision("chat", needs_web=True), "Thời tiết ở Hà Nội hôm nay thế nào?"
    ))
    assert reply.lane == "A"
    assert reply.on_audio_start is None


def test_confirmed_sms_receipt_is_persisted_and_device_scoped():
    key = messages.sms_key("kinh-a", "1")
    assert messages.mark_spoken(key)
    assert messages.was_spoken(key)  # opens a new database connection
    assert not messages.mark_spoken(key)
    assert not messages.was_spoken(messages.sms_key("kinh-b", "1"))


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


def test_vh_does_not_expose_internet_call_or_message_callbacks():
    routes = {route.path for route in app.app.routes}
    assert routes.isdisjoint({"/v2/call", "/internal/calls", "/internal/messages"})
    assert "/internal/device-events" in routes
