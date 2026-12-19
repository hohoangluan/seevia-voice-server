"""Phản hồi kính 17/12: "đây là đâu" vừa địa chỉ vừa cảnh, hỏi được khi đang cảnh báo, "Cản đi" tắt cảnh báo."""

import asyncio
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from handlers import chat
from lanes import general
from pipeline import final_router, intent_early
from pipeline.intent_early import Decision, EarlyIntent
from services import visioncare_client


def _photo():
    out = io.BytesIO()
    Image.effect_noise((640, 480), 80).save(out, format="JPEG")
    return out.getvalue()


def _ctx(jpeg, **state):
    ctx = final_router.TurnContext("k-where", "t1", None, asyncio.get_running_loop())
    ctx.device_state = state

    async def image():
        return None if jpeg is None else SimpleNamespace(jpeg=jpeg, llm_jpeg=lambda: jpeg, arrived_at=0.0)

    ctx.image = image
    return ctx


def _ask(monkeypatch, jpeg, text="Đây là đâu?", place="Bạn đang ở Đường Mẫu.", scene="Bạn ở trong quán cà phê.", **state):
    async def answer(intent, question, image, **_):
        assert intent == "space" and image is not None
        if isinstance(scene, Exception):
            raise scene
        yield scene

    monkeypatch.setattr(general, "answer", answer)
    monkeypatch.setattr(chat, "where_am_i", lambda: place)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, agen: agen)

    async def run():
        reply = await final_router.route(_ctx(jpeg, **state), Decision("chat", source="keyword-location"), text)
        spoken = [p async for p in reply.speech] if hasattr(reply.speech, "__aiter__") else list(reply.speech)
        return reply, " ".join("".join(spoken).split())

    return asyncio.run(run())


@pytest.mark.parametrize("state", [{}, {"alerting": True}])
def test_where_am_i_says_the_address_and_the_scene(monkeypatch, state):
    reply, spoken = _ask(monkeypatch, _photo(), **state)
    assert "Bạn đang ở Đường Mẫu." in spoken and "Bạn ở trong quán cà phê." in spoken
    assert reply.intent == "space"


def test_where_am_i_without_photo_still_says_the_address(monkeypatch):
    reply, spoken = _ask(monkeypatch, None)
    assert spoken == "Bạn đang ở Đường Mẫu." and reply.intent == "chat"


def test_where_am_i_keeps_the_address_when_the_model_fails(monkeypatch):
    _, spoken = _ask(monkeypatch, _photo(), scene=RuntimeError("mất mạng"))
    assert spoken.startswith("Bạn đang ở Đường Mẫu.")


@pytest.mark.parametrize("code,said", [
    ("LOCATION_DISABLED", "đang tắt định vị"), ("LOCATION_PERMISSION_DENIED", "chưa được cấp quyền"),
    ("CURRENT_LOCATION_UNAVAILABLE", "Chưa lấy được vị trí"),
])
def test_missing_address_names_the_reason(monkeypatch, code, said):
    monkeypatch.setattr(chat, "_LOCATION_CACHE", {})
    monkeypatch.setattr(visioncare_client, "call_service_api", lambda *_: {"data": {"request_id": "r"}})
    monkeypatch.setattr(visioncare_client, "wait_for_result",
                        lambda *_, **__: {"request_state": "failed", "error": {"code": code}})
    assert said in chat.where_am_i()


@pytest.mark.parametrize("text,yes", [
    ("Đây là đâu", True), ("Tôi đang đứng ở đâu vậy?", True), ("Tôi ở đâu", True), ("Chỗ này là khu nào", True),
    ("Ở đâu", False), ("Mẹ đang ở đâu", False), ("Quán phở ở đâu", False),
])
def test_location_question(text, yes):
    assert intent_early.is_location_question(text) is yes


def _decide(monkeypatch, text, intent, confidence=.95, needs_web=False, **state):
    async def classify(*_):
        return SimpleNamespace(intent=intent, ocr_mode="read", needs_web=needs_web, confidence=confidence, source="clef")

    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    return asyncio.run(EarlyIntent(state).decide(text)).intent


@pytest.mark.parametrize("text,needs_web,expected", [
    ("Cô gái trước mặt tôi là ai", False, "ask"), ("Bên trái tôi là cái bàn hả", False, "ask"),
    ("Quán nào ngon xung quanh mình", True, "chat"), ("Kể chuyện cười đi nào", False, "chat"),
])
def test_question_about_the_view_uses_the_photo(monkeypatch, text, needs_web, expected):
    assert _decide(monkeypatch, text, "chat", needs_web=needs_web, alerting=True) == expected


@pytest.mark.parametrize("text,alerting,confidence,expected", [
    ("Cản đi", True, .99, "alert_off"), ("Cản đi", False, .99, ""), ("Cản đi", True, .6, ""), ("Anh đi", True, .99, ""),
])
def test_clipped_alert_off_works_only_while_alerting(monkeypatch, text, alerting, confidence, expected):
    assert _decide(monkeypatch, text, "alert_off", confidence, alerting=alerting) == expected


@pytest.mark.parametrize("text", ["Đếm tiền giúp tôi", "Tôi cầm mấy tờ", "Đọc tiền", "Tổng bao nhiêu tiền"])
def test_counting_money_is_a_money_question(text):
    assert intent_early.keyword_rule(text) == ("money", "read")


def test_chat_model_gets_the_nearest_named_place_not_the_raw_address(monkeypatch):
    """17/12: hỏi vị trí qua đường trò chuyện thì nghe "Bạn đang ở Tân Triều, Đồng Nai, Việt Nam"."""
    from handlers import chat

    monkeypatch.setattr(chat.visioncare_client, "get_device_location", lambda *_: {
        "lat": 11.05, "lng": 106.83, "address": "Tân Triều, Đồng Nai, Việt Nam", "captured_at": None})
    monkeypatch.setattr(chat.goong, "nearby_place", lambda *_: ("Salon Xe Ngọc Phượng", "ĐT768, Tân Triều"))
    chat.reset_location_cache()
    assert chat.refresh_location_once()
    text = chat._location_text()
    assert "gần Salon Xe Ngọc Phượng, ĐT768, Tân Triều." in text and "11.05" not in text
    monkeypatch.setattr(chat.goong, "nearby_place", lambda *_: None)
    assert chat.refresh_location_once()
    assert "Tân Triều, Đồng Nai, Việt Nam." in chat._location_text()
    chat.reset_location_cache()


@pytest.mark.parametrize("text", [
    "tui đang ở đâu", "Tui ở đâu?", "bây giờ tui đang ở đâu", "tui đang ở đâu dậy", "giờ mình đang ở đâu vậy",
    "cho tui hỏi tui đang ở đâu", "tớ đang ở đâu thế", "hiện tại tôi đang ở chỗ nào", "tui đang ở đâu rồi", "đây là đâu",
])
def test_location_question_accepts_everyday_pronouns(text):
    assert intent_early.is_location_question(text)


@pytest.mark.parametrize("text", [
    "em yêu đang ở đâu", "mẹ đang ở đâu", "nhắn mẹ là tui đang ở đâu", "cái ví của tui ở đâu", "quán cà phê ở đâu",
    "tui đang ở đâu thì gọi mẹ", "bạn đang ở đâu",
])
def test_location_question_is_about_the_speaker_only(text):
    assert not intent_early.is_location_question(text)


def test_southern_pronoun_reaches_the_same_rules():
    for text in ("{} đang cầm bao nhiêu tiền", "trước mặt {} là cái gì", "đọc chữ cho {}", "tìm giúp {} cái ly"):
        assert intent_early.keyword_rule(text.format("tui")) == intent_early.keyword_rule(text.format("tôi"))
    assert intent_early.is_about_view("cô gái trước mặt tui là ai")
