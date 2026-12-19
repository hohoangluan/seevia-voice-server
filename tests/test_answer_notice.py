"""Phát lời báo chờ đúng một lần, không lưu vào lịch sử hay che lỗi của model."""
import asyncio

import pytest

from pipeline import conversation, final_router, tts
from pipeline.reply import Reply


def stream(intent, agen):
    ctx = final_router.TurnContext("notice", "test", None, asyncio.get_running_loop())
    return final_router._answer_stream(ctx, intent, agen)


@pytest.mark.parametrize("intent", ["ask", "space", "chat", "hazard"])
def test_fast_answer_skips_notice(intent):
    async def answer():
        yield "Đây là câu trả lời."

    async def run():
        return await asyncio.to_thread(list, stream(intent, answer()))

    assert asyncio.run(run()) == ["Đây là câu trả lời."]


@pytest.mark.parametrize("intent", ["ask", "space", "chat"])
def test_slow_answer_has_one_separate_notice_outside_memory(monkeypatch, intent):
    monkeypatch.setattr(final_router, "_ANSWER_NOTICE_S", 0.02)

    async def run():
        ready = asyncio.Event()

        async def answer():
            await ready.wait()
            yield "Đây là "
            yield "kết quả."

        book = conversation.ledger("notice-" + intent)
        reply = Reply(intent=intent, lane="A", speech=stream(intent, answer()))
        conversation.Capture(book, "Hỏi").record(reply)
        sentences = tts._sentences(reply.speech)
        line = await asyncio.wait_for(asyncio.to_thread(next, sentences), 1)
        assert line == (final_router._ANSWER_NOTICE if intent == "chat" else final_router._IMAGE_NOTICE)
        ready.set()
        assert await asyncio.to_thread(list, sentences) == ["Đây là kết quả."]
        assert book.turns()[-1].reply_text == "Đây là kết quả."

    asyncio.run(run())


@pytest.mark.parametrize("method", ["abort", "close"])
def test_disconnect_after_notice_cancels_model(monkeypatch, method):
    monkeypatch.setattr(final_router, "_ANSWER_NOTICE_S", 0.02)

    async def run():
        stopped = asyncio.Event()

        async def answer():
            try:
                await asyncio.Event().wait()
                yield "Không tới đây."
            finally:
                stopped.set()

        source = stream("ask", answer())
        assert await asyncio.to_thread(next, source) == final_router._IMAGE_NOTICE + "\n"
        getattr(source, method)()
        await asyncio.wait_for(stopped.wait(), 1)

    asyncio.run(run())


def test_model_timeout_is_not_a_notice():
    async def answer():
        raise TimeoutError("model failed")
        yield "Không tới đây."

    async def run():
        await asyncio.to_thread(list, stream("ask", answer()))

    with pytest.raises(TimeoutError, match="model failed"):
        asyncio.run(run())
