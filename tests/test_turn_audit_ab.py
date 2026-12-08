import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest

import config
from lanes import phone
from pipeline import device_ctx, final_router, pending_action, turn_audit
from pipeline.intent_early import Decision
from services import visioncare_client
from services.action_callbacks import ActionCallbackRegistry
from tests.test_turn_audit import _events


def test_ab_call_links_to_turn(audit_root, monkeypatch):
    sent = []

    def post(url, *, content, headers):
        sent.append(json.loads(content))
        return SimpleNamespace(status_code=202, content=b"{}", json=lambda: {})

    monkeypatch.setattr(visioncare_client, "_client", lambda: SimpleNamespace(post=post))
    audit = turn_audit.begin("a", "t1", "ws")
    with device_ctx.use("a"):
        token = device_ctx.turn.set("t1")
        try:
            visioncare_client.call_service_api("/api/v1/service/music/play", {"song": "x", "media_token": "secret"})
        finally:
            device_ctx.turn.reset(token)

    request_id = sent[0]["request_id"]
    assert turn_audit.for_request(request_id) is audit
    events = {event["kind"]: event for event in _events(audit)}
    assert sent[0]["media_token"] == "secret"
    assert events["ab_request"]["request_id"] == request_id
    assert events["ab_request"]["payload"]["song"] == "x"
    assert events["ab_request"]["payload"]["media_token"] == "***"
    assert events["ab_response"]["status"] == 202


def test_ab_callback_recorded(audit_root):
    audit = turn_audit.begin("a", "t1", "ws")
    turn_audit.link_request("rid-1", audit)
    registry = ActionCallbackRegistry()
    registry.register("rid-1", "music_play", lambda _: None)
    registry.move("rid-1", "rid-returned")
    assert registry.resolve("rid-returned", {"status": "succeeded", "result": {"access_token": "secret"}})
    assert registry.resolve("rid-returned", {"status": "failed"})
    events = [event for event in _events(audit) if event["kind"] == "ab_callback"]
    assert len(events) == 1
    assert events[0]["request_id"] == "rid-returned"
    assert events[0]["data"]["status"] == "succeeded"
    assert events[0]["data"]["result"]["access_token"] == "***"


@pytest.mark.parametrize("connection, status", [(True, None), (False, 422)])
def test_ab_error_recorded_without_changing_exception(audit_root, monkeypatch, connection, status):
    def post(*args, **kwargs):
        if connection:
            raise httpx.ConnectError("mất kết nối")
        return SimpleNamespace(status_code=status, json=lambda: {"authorization": "secret"})

    monkeypatch.setattr(visioncare_client, "_client", lambda: SimpleNamespace(post=post))
    audit = turn_audit.begin("a", "t1", "ws")
    with device_ctx.use("a"):
        token = device_ctx.turn.set("t1")
        try:
            with pytest.raises(visioncare_client.VisionCareAPIError) as caught:
                visioncare_client.call_service_api("api/v1/service/music/play", {"song": "x"})
        finally:
            device_ctx.turn.reset(token)
    error = next(event for event in _events(audit) if event["kind"] == "ab_error")
    assert caught.value.connection == error["connection"] == connection
    assert error["status"] == status
    if status:
        assert caught.value.details == {"authorization": "secret"}
        assert error["details"] == {"authorization": "***"}


def test_background_action_carries_turn(audit_root, monkeypatch):
    seen = []
    fired = threading.Event()

    def run_background(*args, **kwargs):
        seen.append((device_ctx.turn.get(), turn_audit.current()))
        fired.set()

    monkeypatch.setattr(final_router, "_call_blocker", lambda ctx: None)
    monkeypatch.setattr(config, "ACTION_TTS_LEAD_S", 0)
    monkeypatch.setattr(pending_action, "readback_delay", lambda _: 0)
    monkeypatch.setattr(phone, "run_background", run_background)

    async def turn():
        audit = turn_audit.begin("a", "t-background", "ws")
        with device_ctx.use("a"):
            ctx = final_router.TurnContext("a", "t-background", None, asyncio.get_running_loop())
            decision = Decision("contact_call", backend="gemma", confidence=1.0)
            reply = await final_router._lane_d(ctx, decision, "Gọi cho mẹ", {"contact_name": "mẹ"})
            assert reply.awaits_action
            reply.on_audio_start(0)
        return audit

    audit = asyncio.run(turn())
    assert fired.wait(2)
    assert seen == [("t-background", audit)]
