"""Rút kết nối sau gói thoại đầu, khi luồng tạo âm thanh tả cảnh vẫn chạy."""

import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

from lanes import general
from live import device_session
from pipeline import device_ctx, final_router
from pipeline.image_buffer import Entry
from pipeline.intent_early import Decision
from tests.test_image_quality import _flat


@pytest.mark.parametrize("late_error", [False, True])
def test_scene_audio_finishes_after_websocket_loop_closes(monkeypatch, late_error):
    release = threading.Event()
    errors, workers = [], []
    start = device_ctx.run_in_thread

    def track_worker(fn, *, name):
        def tracked():
            try:
                fn()
            except Exception as exc:
                errors.append(exc)

        workers.append(start(tracked, name=name))
        return workers[-1]

    async def model(*args, **kwargs):
        yield "Bên trái có ghế."

    async def listen():
        ctx = final_router.TurnContext("scene-disconnect", "turn", None, asyncio.get_running_loop())
        ctx.image = AsyncMock(return_value=Entry(_flat(125)))
        reply = await final_router._lane_a(ctx, Decision("space"), "Tả cảnh")

        def audio():
            yield next(reply.speech).strip().encode()
            assert release.wait(5)
            if late_error:
                raise ValueError("TTS stopped after disconnect")
            yield b"late"

        stream = device_session._iter_in_thread(audio(), reply.speech.abort)
        try:
            assert await asyncio.wait_for(anext(stream), 2) == "Bên trái có ghế.".encode()
        finally:
            await stream.aclose()

    monkeypatch.setattr(device_ctx, "run_in_thread", track_worker)
    monkeypatch.setattr(general.llm, "stream_chat", model)
    try:
        asyncio.run(listen())
    finally:
        release.set()
        for worker in workers:
            worker.join(2)
    assert workers and all(not w.is_alive() for w in workers)
    assert not errors


def test_connected_consumer_still_sees_audio_failure():
    def audio():
        yield b"voice"
        raise ValueError("TTS failed")

    async def listen():
        stream = device_session._iter_in_thread(audio())
        assert await anext(stream) == b"voice"
        with pytest.raises(ValueError, match="TTS failed"):
            await anext(stream)

    asyncio.run(listen())
