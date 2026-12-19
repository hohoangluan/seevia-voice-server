"""Hồi quy từ buổi thử kính thật 09/12 (BAO_LOI_SERVER_2026-12-09.md): hỏi đi hỏi lại, mất ngữ cảnh, huỷ không được,
danh bạ khớp lỏng."""
import asyncio
import time

import pytest

from lanes import contact_names, phone
from pipeline import device_ctx, final_router, stt_filter, turn
from pipeline.intent_early import Decision

DEV = "kinh-that-0912"
BOOK = {name: ("***123",) for name in ("CSKH", "Mẹ bé iu", "em iu")}


class _Prewarmer:
    class _Session:
        token = "tok"

    def session(self, mode):
        return self._Session()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from services import phone_contacts

    monkeypatch.setattr(phone_contacts, "cached", lambda device=None: BOOK)
    phone.clear_pending(DEV)
    token = device_ctx.current.set(DEV)
    yield
    device_ctx.current.reset(token)
    phone.clear_pending(DEV)


def _route(text, intent, state=None, backend="clef", confidence=0.9):
    async def go():
        ctx = final_router.TurnContext(DEV, "t", _Prewarmer(), asyncio.get_running_loop())
        ctx.device_state = state or {}
        return await final_router.route(ctx, Decision(intent, source="model", backend=backend,
                                                      confidence=confidence), text)
    return asyncio.run(go())


@pytest.mark.parametrize("text", ["Đúng vậy", "Đúng rồi", "Có chứ", "Vâng ạ", "Ừ"])
def test_yes_words_with_tails(text):
    assert phone.is_yes(text) and not phone.is_no(text)


@pytest.mark.parametrize("text", ["Hủy, không nhắn nữa", "Mình không chăng nữa", "Để xuôi bỏ đi", "Thôi, bỏ đi"])
def test_cancel_phrases(text):
    assert phone.is_cancel(text)


@pytest.mark.parametrize("text", ["Con không về nữa đâu", "Gửi tin nhắn cho mẹ", "Có gì trước mặt"])
def test_not_cancel(text):
    assert not phone.is_cancel(text)


def test_late_yes_says_question_expired(monkeypatch):
    phone.set_pending_confirm(DEV, "contact_call", {"contact_name": "em iu"})
    intent, params, at, action = phone._CONFIRM[DEV]
    phone._CONFIRM[DEV] = (intent, params, at - phone._CONFIRM_TTL_S - 5, action)
    reply = _route("Đúng rồi", "chat")
    assert list(reply.speech) == [final_router.EXPIRED_MESSAGE]
    assert not phone.has_pending(DEV)


def test_answer_after_40s_still_counts():
    assert phone._CONFIRM_TTL_S >= 60 and phone._PENDING_TTL_S >= 60


def test_cancel_escapes_contact_choice():
    phone.set_contact_question(DEV, contact_names.Question("message_send", {"phone_book": True},
                                                           ("Mẹ bé iu", "em iu")))
    reply = _route("Mình không chăng nữa", "message_send")
    assert list(reply.speech) == ["Đã huỷ."]


def test_llm_candidates_unlike_heard_name_are_dropped(monkeypatch):
    async def tool(messages, tool):
        return {"contact": "UNKNOWN", "contact_heard": "xà lách", "text": "tối nay về muộn",
                "candidates": ["CSKH", "Mẹ bé iu", "em iu"]}

    monkeypatch.setattr(phone.llm, "complete_tool", tool)
    found = asyncio.run(phone.extract_phone_contact("message_send", "Gửi tin nhắn cho xà lách tối nay về muộn", BOOK))
    assert found["candidates"] == () and found["heard"] == "xà lách"


def test_llm_choice_unlike_heard_name_is_only_offered(monkeypatch):
    async def tool(messages, tool):
        return {"contact": "em iu", "contact_heard": "xà lách", "candidates": []}

    monkeypatch.setattr(phone.llm, "complete_tool", tool)
    found = asyncio.run(phone.extract_phone_contact("contact_call", "Gọi cho xà lách", BOOK))
    assert "contact_name" not in found and found["candidates"] == ("em iu",)


def test_unknown_clear_name_reports_not_found(monkeypatch):
    async def tool(messages, tool):
        return {"contact": "UNKNOWN", "contact_heard": "chú bảy xà lách", "candidates": []}

    monkeypatch.setattr(phone.llm, "complete_tool", tool)
    reply = _route("Gọi điện cho chú bảy xà lách", "contact_call")
    assert list(reply.speech) == ["Không tìm thấy chú bảy xà lách trong danh bạ."]
    assert not phone.has_contact_question(DEV)


def test_sentence_after_dropped_music_confirm_is_not_a_song(monkeypatch):
    phone.set_pending_confirm(DEV, "music_play", {"song": "một hai ba"})
    seen = []

    async def lane_a(ctx, d, text, params=None):
        seen.append(d.intent)
        return final_router.Reply(intent=d.intent, lane="A")

    async def lane_d(ctx, d, text, params=None):
        raise AssertionError("không được mở nhạc")

    monkeypatch.setattr(final_router, "_lane_a", lane_a)
    monkeypatch.setattr(final_router, "_lane_d", lane_d)
    monkeypatch.setattr(final_router, "_hearfix", lambda ctx, text: asyncio.sleep(0, None))
    _route("Nợ tiền bao nhiêu năm", "music_play")
    assert seen == ["chat"]


def test_fuzzy_yes_confirms_harmless_music():
    phone.set_pending_confirm(DEV, "music_play", {"song": "Lạc Trôi"})
    reply = _route("Năm rồi", "music_play")
    assert reply.intent == "music_play" and not reply.reprompt


def test_press_without_speech_turns_alert_off(monkeypatch):
    closed = []
    monkeypatch.setattr(final_router.sessions, "close_device", lambda dev, mode=None: closed.append(mode))
    assert turn._button_stop({"alerting": True}, {"t_press_ms": 0, "t_release_ms": 300}, 0.3)
    reply = turn._bypass(DEV, {"alerting": True})
    assert reply.intent == "alert_off" and list(reply.speech) == [final_router.SAFE_MODE_OFF] and closed == ["nav"]


def test_noise_em_is_dropped():
    assert stt_filter.is_noise("Em")


def test_weather_search_gets_phone_location_first(monkeypatch):
    from handlers import chat
    from models import search

    queries = []

    async def fake_search(q):
        queries.append(q)
        return []

    async def fake_answer(intent, text, image, results=None, **kw):
        yield "ok"

    monkeypatch.setattr(search, "available", lambda: True)
    monkeypatch.setattr(search, "search", fake_search)
    monkeypatch.setattr(final_router.general, "answer", fake_answer)
    monkeypatch.setattr(chat.visioncare_client, "get_device_location", lambda timeout_seconds=12.0: {
        "lat": 10.77, "lng": 106.70, "address": "Phường Bến Thành, Quận 1", "captured_at": None})
    chat.reset_location_cache()

    async def go():
        return [p async for p in final_router._web_answer(Decision("chat", needs_web=True), "Thời tiết hôm nay thế nào")]

    asyncio.run(go())
    assert queries == ["Thời tiết hôm nay thế nào Phường Bến Thành, Quận 1"]


# 16/12: Terra chọn đúng tên nhưng câu có từ đệm quanh tên -> trước đây luôn hỏi "Ý bạn là … phải không?" (21/64 đúng).
FAMILY = {name: ("***123",) for name in ("mẹ", "bà", "long", "út", "vợ", "vợ tôi", "bác hùng", "bà ngoại")}


def _fake_tool(monkeypatch, contact, heard, text=None):
    async def tool(messages, tool):
        args = {"contact": contact, "contact_heard": heard, "candidates": []}
        if "text" in tool["function"]["parameters"]["properties"]:
            args["text"] = text or ""
        return args

    monkeypatch.setattr(phone.llm, "complete_tool", tool)


@pytest.mark.parametrize("spoken, heard", [
    ("Gọi cho mẹ giúp con với", "mẹ"),
    ("Gọi vào số của long", "long"),
    ("Gọi cho vợ để tôi nói chuyện", "vợ"),
])
def test_call_name_framed_by_fillers_is_called_directly(monkeypatch, spoken, heard):
    _fake_tool(monkeypatch, heard, heard)
    found = asyncio.run(phone.extract_phone_contact("contact_call", spoken, FAMILY))
    assert found.get("contact_name") == heard


@pytest.mark.parametrize("spoken, contact", [
    ("Gọi cho bà ngoại Hai Lựu giúp tôi", "bà ngoại"),  # người lạ có tên bắt đầu bằng tên danh bạ
    ("Gọi út anh", "út"),
    ("Gọi mẹ à nhầm cho bà cố", "bà"),
])
def test_longer_stranger_name_is_still_asked(monkeypatch, spoken, contact):
    _fake_tool(monkeypatch, contact, contact)
    found = asyncio.run(phone.extract_phone_contact("contact_call", spoken, FAMILY))
    assert "contact_name" not in found


@pytest.mark.parametrize("spoken, contact, body", [
    ("Nhắn cho mẹ con sắp về", "mẹ", "con sắp về"),
    ("Nhắn hộ tớ cho bà cháu ăn cơm rồi ạ", "bà", "cháu ăn cơm rồi ạ"),
    ("Gửi cho mẹ lời nhắn con khỏe đừng lo nghe", "mẹ", "con khỏe đừng lo nghe"),
    ("Ờ nhắn cho mẹ con sắp về nhá", "mẹ", "con sắp về nhá"),
    ("Nhắn cho mẹ à không cho bà cháu tới rồi", "bà", "cháu tới rồi"),
])
def test_sms_clear_name_boundary_is_sent_without_asking(monkeypatch, spoken, contact, body):
    _fake_tool(monkeypatch, contact, contact, body)
    found = asyncio.run(phone.extract_phone_contact("message_send", spoken, FAMILY))
    assert found.get("contact_name") == contact and found.get("text") == body


@pytest.mark.parametrize("spoken, contact", [
    ("Báo qua tin nhắn cho út anh về trễ nghen", "út"),  # "út Anh" cũng là tên
    ("Nhắn cho vợ tôi về muộn", "vợ"),                  # danh bạ có "vợ tôi": ranh giới không rõ
])
def test_sms_ambiguous_name_boundary_is_asked(monkeypatch, spoken, contact):
    _fake_tool(monkeypatch, contact, contact)
    found = asyncio.run(phone.extract_phone_contact("message_send", spoken, FAMILY))
    assert "contact_name" not in found and found["candidates"] == (contact,)


@pytest.mark.parametrize("spoken, contact", [
    ("Tôi cần gửi tin tới bác hùng", "bác hùng"),
    ("À gửi tin cho mẹ hộ tôi", "mẹ"),
])
def test_bodiless_sms_takes_name_then_asks_body(monkeypatch, spoken, contact):
    _fake_tool(monkeypatch, contact, contact)
    found = asyncio.run(phone.extract_phone_contact("message_send", spoken, FAMILY))
    assert found.get("contact_name") == contact and not found.get("text")


def test_sms_body_that_is_only_filler_is_dropped(monkeypatch):
    _fake_tool(monkeypatch, "bác hùng", "bác hùng")
    found = asyncio.run(phone.extract_phone_contact("message_send", "Gửi cho bác hùng một tin nhắn", FAMILY))
    assert found.get("contact_name") == "bác hùng" and not found.get("text")
