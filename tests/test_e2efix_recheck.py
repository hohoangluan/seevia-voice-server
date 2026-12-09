"""Hồi quy các lỗi còn lại sau khi kiểm lại E2E (reports/recheck-faults.md, 08/12)."""

import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from handlers import chat
from lanes import general, phone
from models.clef import client as clef
from pipeline import conversation, final_router
from pipeline.intent_early import Decision
from pipeline.reply import Reply

CHOICE = final_router.ALERT_CHOICE


@pytest.fixture
def ctx():
    ctx = final_router.TurnContext("e2efix-recheck", "test", Mock(), None)
    ctx.prewarmer.session.return_value = SimpleNamespace(token="test-token")
    ctx.image = AsyncMock(return_value=None)
    phone.clear_pending(ctx.device)
    yield ctx
    phone.clear_pending(ctx.device)


@pytest.fixture
def lanes(monkeypatch):
    mocks = {}
    for lane in "abd":
        async def fake_lane(ctx, d, text, *args, lane=lane.upper()):
            return Reply(intent=d.intent, lane=lane)
        mocks[lane] = AsyncMock(side_effect=fake_lane)
        monkeypatch.setattr(final_router, "_lane_" + lane, mocks[lane])
    return mocks


def label(intent, **kwargs):
    return Decision(intent, source="model", backend="clef", confidence=0.99, **kwargs)


# A. STT nghe "Hôm nay thứ mấy" thành "Ngày thứ mấy" / "Một ngày thứ mấy": vẫn trả lời tại chỗ.
@pytest.mark.parametrize("text", ["Hôm nay thứ mấy", "Ngày thứ mấy", "Một ngày thứ mấy?", "Nay thứ mấy", "Thứ mấy rồi"])
def test_clock_date_survives_stt_head_errors(text):
    now = datetime(2026, 12, 8, 15, 0)
    assert chat.clock_answer(text, now).startswith("Hôm nay là thứ Ba")


@pytest.mark.parametrize("text", ["Ngày thứ mấy thì mở cửa", "Thứ mấy bạn rảnh"])
def test_clock_date_keeps_detailed_questions_for_llm(text):
    assert chat.clock_answer(text) is None


# B. Sau "Bạn muốn bật hay tắt cảnh báo?", câu trả lời ngắn bị STT nghe sai vẫn được hiểu.
def _after_choice(ctx):
    ctx.context_turns = (conversation.Turn(0, "alert_on", "C", "Cảnh báo", CHOICE, status="reprompt"),)


@pytest.mark.parametrize("text", ["Bật", "Mát", "Mất", "Một", "Bịt lên", "Bật lên", "Luật"])
def test_alert_choice_answer_on_variants(ctx, text):
    _after_choice(ctx)
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert reply.live == "nav"


@pytest.mark.parametrize("text", ["Tắt", "Tắc", "Tất", "Thôi", "Không"])
def test_alert_choice_answer_off_variants(ctx, text):
    _after_choice(ctx)
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert reply.live is None
    assert list(reply.speech) == [final_router.ALERT_ALREADY_OFF]


def test_alert_choice_unclear_answer_does_not_turn_on(ctx):
    _after_choice(ctx)
    reply = asyncio.run(final_router.route(ctx, label("chat"), "Hôm nay trời đẹp quá"))
    assert reply.live is None


# C. Decision không thấy lượt làn D đã huỷ (không kéo "Con sẽ về muộn" về message_send).
def test_clef_state_skips_cancelled_turns():
    book = conversation.Ledger("e2efix-recheck-clef")
    action = conversation.PhoneAction(book)
    action.cancel()
    asked = conversation.Turn(0, "message_send", "D", "Nhắn cho mẹ", "Bạn muốn nhắn gì cho mẹ?",
                              status="reprompt", _action=action)
    cancelled = conversation.Turn(1, "message_send", "D", "Huỷ", "Đã huỷ.", status="cancelled", _action=action)
    other = conversation.Turn(2, "chat", "A", "Trời hôm nay thế nào", "Trời nắng.")
    state = clef._state("Con sẽ về muộn", {}, [other, asked, cancelled])
    assert state["lượt_trước"] == ["chat: Trời hôm nay thế nào → Trời nắng."]
    assert "lượt_trước" not in clef._state("Con sẽ về muộn", {}, [asked, cancelled])


# D. Chuyến xe đang chờ: câu hỏi khác (không nói tới xe, không phải có/không) không thành ride_confirm.
@pytest.mark.parametrize("text", ["Còn gì nữa không?", "Trong ảnh có màu gì không?"])
def test_pending_ride_does_not_capture_unrelated_question(ctx, lanes, text):
    ctx.device_state["ride_quote_pending"] = True
    ctx.context_turns = (conversation.Turn(0, "space", "A", "Tả ảnh", "Một hình vuông màu xanh."),)
    reply = asyncio.run(final_router.route(ctx, label("ride_confirm", followup=0.9), text))
    assert reply.lane == "A" and reply.intent == "ask"
    lanes["d"].assert_not_awaited()


@pytest.mark.parametrize("text", ["Huỷ chuyến xe", "Đồng ý", "Chốt chuyến này", "Không"])
def test_pending_ride_still_accepts_ride_answers(ctx, lanes, text):
    ctx.device_state["ride_quote_pending"] = True
    reply = asyncio.run(final_router.route(ctx, label("ride_confirm"), text))
    assert reply.intent == "ride_confirm"


# E. Hỏi tiếp không có ảnh: chỉ dựa vào mô tả cũ, không thêm vật.
def test_followup_without_image_forbids_new_objects():
    history = [{"role": "user", "content": "Tả ảnh"}, {"role": "assistant", "content": "Một hình vuông màu xanh."}]
    system = general.messages("ask", "Còn gì nữa không?", None, history=history)[0]["content"]
    assert "không thêm" in system.lower()


# G. STT nghe "Tăng" thành "Căng".
@pytest.mark.parametrize("text", ["Căng âm lượng lên", "Căng tiếng lên"])
def test_volume_up_stt_variant(text):
    assert asyncio.run(phone.extract("music_volume", text)) == {"direction": "up"}


@pytest.mark.parametrize("text", ["Một mình", "Bịt lên đi", "Bật quạt", "Vật cản"])
def test_e2e09_alert_choice_requires_short_direction(ctx, text):
    _after_choice(ctx)
    reply = asyncio.run(final_router.route(ctx, label("chat"), text))
    assert reply.live is None


@pytest.mark.parametrize("pieces", [
    ("Tôi ", "đã b", "ật cảnh báo vật cản rồi."),
    ("Tôi đã\n", "bật cảnh báo."),
    ("Được. ", "Tôi sẽ bật ngay cảnh báo."),
    ("Đã tắt cảnh báo.",),
    ("Tôi vừa gọi điện cho mẹ.",),
    ("Cuộc gọi ", "thành công."),
    ("Tin nhắn đã được gửi đi.",),
    ("Tôi đang phát bài bạn chọn.",),
    ("Được rồi. Tôi đã bật cảnh báo vật cản. Bạn cần gì nữa không?",),
])
def test_e2e09_chat_does_not_speak_unconfirmed_actions(monkeypatch, pieces):
    async def fake_stream(messages, **_kwargs):
        assert "không được khẳng định" in messages[0]["content"].lower()
        for piece in pieces:
            yield piece

    monkeypatch.setattr(general.llm, "stream_chat", fake_stream)

    async def answer():
        return "".join([piece async for piece in general.answer("chat", "giúp tôi")])

    spoken = asyncio.run(answer())
    assert spoken.strip()
    assert all(phrase not in spoken.lower() for phrase in (
        "đã bật", "sẽ bật", "đã tắt", "vừa gọi", "cuộc gọi thành công", "đã được gửi", "đang phát",
    ))
