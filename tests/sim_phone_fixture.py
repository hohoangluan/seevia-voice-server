"""TestClient and simulated AB reports for SIM command tests."""

import hashlib
import json
import time

import anyio.from_thread
import httpx
import pytest
from fastapi.testclient import TestClient

import config
from app import app
from handlers import phone as phone_handlers
from lanes import phone
from pipeline import guard
from services import visioncare_client
from tests.test_v2_api import _gemma, world  # noqa: F401 (fixture)
from tests.test_v2_session import _hello as _hello_frame

TOK, DEV, CB_TOKEN = "tok-kinh-c6-" + "c" * 20, "dev-c6", "test-callback-token"


def _ok(data):
    return 200, {"status": "ok", "data": data}


@pytest.fixture
def rig(tmp_path, monkeypatch, world):  # noqa: F811
    """Kính DEV có token riêng (KHÔNG có user chung: AB suy chủ từ glasses_device_id) + AB giả ghi lại mọi request."""
    path = tmp_path / "device_tokens.json"
    path.write_text(json.dumps({DEV: hashlib.sha256(TOK.encode()).hexdigest()}))
    monkeypatch.setattr(config, "VISIONCARE_DEVICE_TOKENS", str(path))
    monkeypatch.setattr(config, "VISIONCARE_CALLBACK_TOKEN", CB_TOKEN)
    monkeypatch.setitem(phone.HANDLERS, "contact_call", phone_handlers.handle_contact)
    monkeypatch.setitem(phone.HANDLERS, "message_send", phone_handlers.handle_message_sms)
    monkeypatch.setitem(phone.HANDLERS, "message_read", phone_handlers.handle_message_read_sim)
    monkeypatch.setitem(phone.HANDLERS, "emergency_call", phone_handlers.handle_emergency)
    replies: dict[str, tuple[int, dict]] = {}
    sent: list[tuple[str, dict]] = []

    def ab(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else dict(request.url.params)  # GET: ghi query
        sent.append((request.url.path, body))
        for suffix, (status, out) in replies.items():
            if request.url.path.endswith(suffix):
                return httpx.Response(status, json=out)
        return httpx.Response(200, json={"status": "ok", "data": {}})

    monkeypatch.setattr(visioncare_client, "_CLIENT", httpx.Client(transport=httpx.MockTransport(ab)))
    with anyio.from_thread.start_blocking_portal() as portal:
        client = TestClient(app)
        client.portal = portal
        cb = TestClient(app, client=("127.0.0.1", 12345))
        cb.portal = portal
        yield type("Rig", (), {"client": client, "cb": cb, "ab": sent, "replies": replies, "world": world})
    visioncare_client.reset_client()


def _wait(cond, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _hello(ws):
    _hello_frame(ws, device=DEV, token=TOK)
    assert json.loads(ws.receive_text())["t"] == "hello_ok"


def _starts(rig, suffix):
    return [b for p, b in rig.ab if p.endswith(suffix)]


def _say(rig, text, intent):
    rec, labels, _ = rig.world
    rec.text = text.upper()
    labels[text.lower()] = _gemma(intent)
