"""Hỏi giờ/ngày trả lời tại chỗ (không gọi LLM): vẫn đúng khi Gemma 429; câu khác vẫn đi LLM."""

import asyncio
from datetime import datetime

import pytest

from handlers import chat
from lanes import general

NOW = datetime(2026, 11, 21, 21, 11)  # thứ Bảy


@pytest.mark.parametrize("text", [
    "Bây giờ là mấy giờ rồi", "mấy giờ rồi", "Mấy giờ rồi nhỉ?", "giờ là mấy giờ", "cho tôi hỏi mấy giờ rồi",
    "hiện tại là mấy giờ", "Đến giờ là mấy giờ rồi", "Đến giờ mấy giờ nhỉ?",
])
def test_time_questions(text):
    assert chat.clock_answer(text, NOW) == "Bây giờ là 21 giờ 11 phút."


@pytest.mark.parametrize("text", ["hôm nay là thứ mấy", "Hôm nay ngày mấy rồi?", "hôm nay là ngày bao nhiêu"])
def test_date_questions(text):
    assert chat.clock_answer(text, NOW) == "Hôm nay là thứ Bảy, ngày 21 tháng 11 năm 2026."


@pytest.mark.parametrize("text", [
    "mấy giờ siêu thị mở cửa", "ở Mỹ bây giờ là mấy giờ", "hôm nay thời tiết thế nào",
    "mấy giờ thì trận đấu bắt đầu", "đến giờ là mấy giờ ở Mỹ", "kể chuyện cười", "",
    "hôm nay là ngày gì", "hôm nay là ngày gì đặc biệt",
])
def test_other_questions_go_to_llm(text):
    assert chat.clock_answer(text, NOW) is None


def test_answer_does_not_call_llm_for_time(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("không được gọi LLM")

    monkeypatch.setattr(general.llm, "stream_chat", boom)

    async def collect():
        return "".join([p async for p in general.answer("chat", "Bây giờ là mấy giờ rồi")])

    out = asyncio.run(collect())
    assert out.startswith("Bây giờ là ") and out.endswith("phút.\n")


def test_clock_stt_variant_routes_locally_without_classifier(monkeypatch):
    from pipeline import final_router, intent_early

    async def fail(*args):
        pytest.fail("Không được phân loại bằng model")

    async def route():
        text = "Đến giờ là mấy giờ rồi"
        decision = await intent_early.EarlyIntent().decide(text)
        ctx = final_router.TurnContext("clock-test", "clock", None, asyncio.get_running_loop())
        return await final_router.route(ctx, decision, text)

    monkeypatch.setattr(intent_early.classifier, "classify", fail)
    assert asyncio.run(route()).speech[0].startswith("Bây giờ là ")
