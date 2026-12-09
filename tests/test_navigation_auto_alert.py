"""Successful phone navigation may own the existing obstacle mode."""

import asyncio

import config
from handlers import action_flow, navigation
from live import device_session
from live.session import sessions
from pipeline import device_ctx
from services.action_callbacks import ActionCallbackRegistry


def test_navigation_results_drive_alert_ownership(monkeypatch):
    monkeypatch.setattr(config, "NAV_PROVIDER", "google")
    async def check():
        session = device_session.DeviceSession(None, None)
        session.device = "nav-test"
        monkeypatch.setitem(device_session._registry, session.device, session)
        monkeypatch.setattr(session, "emit_mode", lambda: None)
        monkeypatch.setattr("live.hazard.detector", lambda: object())
        monkeypatch.setattr(config, "NAV_AUTO_ALERT", True)
        monkeypatch.setattr(action_flow, "action_callbacks", ActionCallbackRegistry())
        result = {}

        def launch(live):
            session._live_session = live

        monkeypatch.setattr(session, "_launch_live", launch)
        monkeypatch.setattr(action_flow, "call_service_api",
                            lambda _path, body: {"data": {"request_id": body["request_id"]}})
        monkeypatch.setattr(action_flow, "get_request_status", lambda _: result.copy())

        def perform(handler, data):
            result.clear()
            result.update(data)
            return asyncio.to_thread(lambda: list(handler(None, "", {"destination": "Chợ"})))

        start = {"request_state": "succeeded", "result": {"navigation_id": "nav-1", "navigation_state": "navigating"}}
        stop = {"request_state": "succeeded", "result": {"navigation_state": "stopped"}}

        with device_ctx.use(session.device):
            assert not any("Đã bật cảnh báo" in line for line in await perform(
                navigation.handle_start, {"request_state": "failed"}))
            assert sessions.active(session.device) is None
            assert (await perform(navigation.handle_start, start))[-1] == "Đã bật chế độ di chuyển an toàn."
            assert sessions.active(session.device).mode == "nav"
            await perform(navigation.handle_stop, stop)
            assert sessions.active(session.device) is None

            manual = sessions.claim(sessions.create(session.device, "nav").token)
            launch(manual)
            assert not any("Đã bật cảnh báo" in line for line in await perform(navigation.handle_start, start))
            await perform(navigation.handle_stop, stop)
            assert sessions.active(session.device) is manual
            sessions.release(manual)

            await perform(navigation.handle_start, start)
            sessions.close_device(session.device, "nav")
            session.drop_suspended_nav()
            assert action_flow.device_state()["navigating"]
            manual = sessions.claim(sessions.create(session.device, "nav").token)
            launch(manual)
            await perform(navigation.handle_stop, stop)
            assert sessions.active(session.device) is manual
            sessions.release(manual)

            monkeypatch.setattr("live.hazard.detector", lambda: None)
            assert (await perform(navigation.handle_start, start))[-1] == "Chưa bật được chế độ di chuyển an toàn."
            assert sessions.active(session.device) is None

            monkeypatch.setattr(config, "NAV_AUTO_ALERT", False)
            await perform(navigation.handle_start, start)
            assert sessions.active(session.device) is None

    asyncio.run(check())
