import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

import config
from app import app
from live import device_session, walking
from live.walking import LocationFix, WalkingNavigation


def test_gps_callback_requires_network_token_and_matching_authenticated_session(monkeypatch):
    async def check():
        monkeypatch.setattr(config, "VISIONCARE_CALLBACK_TOKEN", "walking-test")
        monkeypatch.setattr(config, "CALLBACK_ALLOWED_NETWORKS", ("127.0.0.0/8",))
        async def wait_for_stop(_):
            await asyncio.Future()

        monkeypatch.setattr(WalkingNavigation, "_run", wait_for_stop)
        session = SimpleNamespace(device="walking-test", per_device=True, _shut=False)
        walking = WalkingNavigation(session, uuid4(), "Chợ Bến Thành", None)
        session.walking = walking
        monkeypatch.setitem(device_session._registry, session.device, session)
        capture = datetime.now(UTC)
        fix = {
            "device_id": session.device, "navigation_id": str(walking.id), "lat": 10.7769,
            "lng": 106.7009, "accuracy_m": 5, "captured_at": capture.isoformat(),
        }
        path = "/internal/navigation/location"
        token = {"Authorization": "Bearer walking-test"}
        try:
            for host, headers, status in [
                ("192.0.2.7", token, 403),
                ("127.0.0.1", {}, 401),
            ]:
                transport = httpx.ASGITransport(app=app, client=(host, 1111))
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    assert (await client.post(path, json=fix, headers=headers)).status_code == status
            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 1111))
            async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=token) as client:
                assert (await client.post(path, json={**fix, "lng": 200})).status_code == 422
                assert (await client.post(path, json={**fix, "navigation_id": str(uuid4())})).json()[
                    "data"] == {"active": False}
                stale = {**fix, "captured_at": (capture - timedelta(seconds=30)).isoformat()}
                assert (await client.post(path, json=stale)).json()["data"] == {"active": True}
                assert walking._last_fix is None
                assert (await client.post(path, json={**fix, "accuracy_m": 60})).json()["data"] == {"active": True}
                assert walking._last_fix is None
                assert (await client.post(path, json=fix)).json()["data"] == {"active": True}
                assert walking._last_fix == capture
                session.per_device = False
                assert (await client.post(path, json=fix)).json()["data"] == {"active": False}
        finally:
            await walking.stop()

    asyncio.run(check())


def test_destination_question_accepts_one_ordinal_or_an_unambiguous_name():
    from lanes.phone import walking_selection
    from services.poi import Place

    first = Place("Chợ Bến Thành", 10.77, 106.69)
    second = Place("Chợ Bến Thành", 10.78, 106.7)
    assert walking_selection("Chọn điểm thứ nhất", (first, second)) == first
    assert walking_selection("Điểm hai", (first, second)) == second
    assert walking_selection("Chợ Bến Thành", (first, second)) is None
    assert walking_selection("Có", (first, second)) is None
    different = Place("Ga Bến Thành", 10.77, 106.7)
    assert walking_selection("Ga Ben Thanh", (first, different)) == different


@pytest.mark.parametrize("event", ["silence", "fix", "denied", "cancel"])
def test_first_location_notice_and_result(monkeypatch, event):
    async def check():
        monkeypatch.setattr(walking, "_LOCATION_NOTICE_S", 0)
        monkeypatch.setattr(walking, "_FIRST_FIX_TIMEOUT_S", 0.1 if event == "silence" else 3)
        monkeypatch.setattr(walking.visioncare_client, "call_service_api", lambda *_: {})
        monkeypatch.setattr(walking, "action_callbacks", walking.action_callbacks.__class__())
        notice = asyncio.Event()
        queued = []

        def enqueue(request_id, text, *, valid):
            queued.append((text, valid))
            if text == walking.LOCATING:
                notice.set()

        async def run_first_fix(nav):
            return await nav._first_fix()

        monkeypatch.setattr(WalkingNavigation, "_run", run_first_fix)
        owner = SimpleNamespace(device="walking-no-fix-test", _enqueue_result=enqueue, emit_mode=lambda: None)
        nav = owner.walking = WalkingNavigation(owner, uuid4(), "Thư viện", None)
        try:
            await asyncio.wait_for(notice.wait(), timeout=3)
            assert len(queued) == 1 and queued[0][1]()
            if event == "fix":
                fix = LocationFix(device_id=owner.device, navigation_id=nav.id, lat=10, lng=106,
                                  accuracy_m=10, captured_at=datetime.now(UTC))
                assert nav.accept(fix)
                assert await nav.task == fix
                assert len(queued) == 1
            elif event == "cancel":
                await nav.stop()
                assert len(queued) == 1
            else:
                if event == "denied":
                    walking.action_callbacks.resolve(str(nav.id), {
                        "request_state": "failed", "error": {"code": "LOCATION_PERMISSION_DENIED"},
                    })
                assert await nav.task is None and nav.status == "unavailable"
                expected = "Ứng dụng chưa được cấp quyền vị trí." if event == "denied" else walking.WAIT_FOR_GPS
                assert len(queued) == 2 and queued[-1][0] == expected and queued[-1][1]()
            assert not queued[0][1]()  # Lời chờ còn xếp hàng đã hết hiệu lực.
        finally:
            await nav.stop()

    asyncio.run(check())


def test_expired_result_is_checked_after_waiting_for_the_audio_lock(monkeypatch):
    async def check():
        from unittest.mock import AsyncMock

        session = device_session.DeviceSession(AsyncMock(), AsyncMock())
        send = AsyncMock()
        monkeypatch.setattr(session, "_send_reply_locked", send)
        valid = True
        async with session._audio_lock:
            session._enqueue_result("locating", walking.LOCATING, valid=lambda: valid)
            await asyncio.sleep(0)
            send.assert_not_awaited()
            valid = False
        await session._result_task
        send.assert_not_awaited()

    asyncio.run(check())
