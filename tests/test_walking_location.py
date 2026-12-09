import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx

import config
from app import app
from live import device_session
from live.walking import WalkingNavigation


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
