"""nav_live.run: "tắt cảnh báo" phải gửi {"t":"end"} để firmware tắt camera live.

Lỗi cũ (đo bằng seevia-test-kit 21/11): kính vẫn stream khung 0x04 nên luồng nhận thoát ở khung kế tiếp
và đặt `box.closed`; runner hiểu nhầm là kính ngắt kết nối nên không gửi `end` -> camera kính chạy mãi.
"""

import asyncio
import json
from types import SimpleNamespace

import config
from lanes import nav_live
from live.session import LiveSession
from live.ws_adapter import LiveSocket


def _setup(monkeypatch):
    texts: list[dict] = []

    async def send_text(s):
        texts.append(json.loads(s))

    async def send_bytes(b):
        pass

    monkeypatch.setattr(config, "LIVE_MAX_FPS", 0)
    monkeypatch.setattr(nav_live.hazard, "detector", lambda: object())
    safe = SimpleNamespace(level=0, dir="center", kind="", urgent=False)
    monkeypatch.setattr(nav_live, "process_frame", lambda *a, **k: (safe, [], (0, 0)))
    ws = LiveSocket(send_text, send_bytes)
    session = LiveSession("tok-nav", "dev-nav-end", "nav", {})
    return ws, session, texts


async def _stream(ws, stop: asyncio.Event):
    while not stop.is_set():
        ws.feed_frame(b"\xff\xd8jpeg")  # kính vẫn gửi khung như ESP32 thật (8 fps)
        await asyncio.sleep(0.01)


def test_alert_off_sends_end_while_glasses_keep_streaming(monkeypatch):
    ws, session, texts = _setup(monkeypatch)

    async def scenario():
        stop = asyncio.Event()
        feeder = asyncio.create_task(_stream(ws, stop))
        runner = asyncio.create_task(nav_live.run(ws, session))
        await asyncio.sleep(0.15)
        session.closed.set()  # sessions.close_device(..., "nav") khi người dùng nói "tắt cảnh báo"
        await asyncio.wait_for(runner, 2.0)
        stop.set()
        await feeder

    asyncio.run(scenario())
    kinds = [t["t"] for t in texts]
    assert kinds[0] == "cam" and kinds[-1] == "end"


def test_disconnect_does_not_send_end(monkeypatch):
    ws, session, texts = _setup(monkeypatch)

    async def scenario():
        runner = asyncio.create_task(nav_live.run(ws, session))
        ws.feed_frame(b"\xff\xd8jpeg")
        await asyncio.sleep(0.05)
        ws.feed_disconnect()
        await asyncio.wait_for(runner, 2.0)

    asyncio.run(scenario())
    assert "end" not in [t["t"] for t in texts]


def test_nav_socket_drops_stale_burst_before_receiver_runs():
    async def send(_):
        pass

    async def scenario():
        ws = LiveSocket(send, send, latest_only=True)
        for i in range(8):
            ws.feed_frame(bytes([i]))
        msg = await ws.receive()
        assert msg["bytes"] == b"\x01\x07"

        ws.feed_frame(b"old")
        ws.feed_disconnect()
        assert (await ws.receive())["type"] == "websocket.disconnect"

    asyncio.run(scenario())


def test_nav_runs_while_default_executor_is_busy(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    ws, session, _ = _setup(monkeypatch)
    entered = asyncio.Event()
    unblock = threading.Event()

    async def scenario():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        busy = loop.run_in_executor(None, unblock.wait)
        process = nav_live.process_frame

        def observed(*args):
            loop.call_soon_threadsafe(entered.set)
            return process(*args)

        monkeypatch.setattr(nav_live, "process_frame", observed)
        runner = asyncio.create_task(nav_live.run(ws, session))
        try:
            ws.feed_frame(b"\xff\xd8jpeg")
            await asyncio.wait_for(entered.wait(), 1)
        finally:
            unblock.set()
            await busy
            ws.feed_disconnect()
            await asyncio.wait_for(runner, 2)

    asyncio.run(scenario())
