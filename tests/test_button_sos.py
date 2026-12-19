"""Bấm nút kính 3 lần liên tiếp = gọi người thân khẩn cấp (17/12)."""

import dataclasses
import json
import time

import pytest
from fastapi.testclient import TestClient

import config
from app import app
from lanes import phone
from live import device_session
from live.sos_taps import SosTaps
from pipeline import device_ctx, emergency_voice, final_router, pending_action, tts
from services import phone_contacts
from tests.test_v2_api import _gemma, world  # noqa: F401 (fixture)
from tests.test_v2_session import _adpcm_chunks, _hello

client = TestClient(app)
READBACK = "Đang gọi người thân khẩn cấp. Bấm nút để huỷ."
FIRST_S = 1.0  # câu đầu dài chừng này thì tới "Bấm nút để huỷ"


# ── bộ đếm ───────────────────────────────────────────────────────────────────

def _press(taps, press, release, repeat=False):
    return taps.released(press, release, repeat)


def test_three_quick_taps_from_real_glasses_log():
    """Đúng nhịp kính thật 17/12 00:19:32: giữ 195, 89, 114 ms."""
    taps = SosTaps()
    assert [_press(taps, 0, 195), _press(taps, 662, 751), _press(taps, 1180, 1294)] == [None, None, "now"]


@pytest.mark.parametrize("presses", [
    [(0, 100), (600, 700)],                        # mới hai lần
    [(0, 100), (1500, 1600), (3000, 3100)],        # bấm rải rác
    [(0, 100), (600, 1500), (1800, 1900)],         # lần giữa là giữ nút nói
    [(None, None), (None, None), (None, None)],    # kính cũ không gửi mốc
    [(500, 100), (600, 50), (700, 60)],            # đồng hồ kính lùi
    [(0, 0), (0, 0), (0, 0)],                      # đồng hồ kính đứng
])
def test_not_an_sos(presses):
    taps = SosTaps()
    assert [_press(taps, *p) for p in presses] == [None] * len(presses)


def test_repeat_is_always_an_emergency_unless_spoken():
    taps = SosTaps()
    assert _press(taps, 0, 100, True) == "now"
    assert _press(taps, 500, 1800, True) == "silent"  # giữ lâu: chờ xem có lời không


def test_hammering_to_cancel_does_not_call_again():
    taps = SosTaps()
    taps.cancelled()
    assert [_press(taps, t, t + 100) for t in range(5000, 9000, 500)] == [None] * 8
    # Ngừng bấm rồi bấm 3 lần: khẩn cấp mới.
    assert [_press(taps, t, t + 100) for t in (12000, 12500, 13000)] == [None, None, "now"]


def test_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(config, "BUTTON_SOS", False)
    taps = SosTaps()
    assert [_press(taps, *p) for p in ((0, 100), (500, 600), (1000, 1100))] == [None] * 3


# ── cả phiên WS ──────────────────────────────────────────────────────────────

@pytest.fixture
def fired(world, monkeypatch):  # noqa: F811
    world[0].text = ""
    runs = []
    monkeypatch.setattr(phone, "run_background", lambda intent, *a, **k: runs.append(intent))
    monkeypatch.setattr(pending_action, "readback_delay", lambda text: 0.0)
    monkeypatch.setattr(config, "ACTION_TTS_LEAD_S", 0.2)
    monkeypatch.setattr(config, "EMERGENCY_CANCEL_EXTRA_S", 1.8)
    monkeypatch.setattr(config, "V2_AUDIO_PREROLL_SECONDS", 0.0)
    monkeypatch.setattr(device_session, "_HEAR_LAG_S", 0.0)
    monkeypatch.setattr(tts, "speaking_seconds", lambda text: FIRST_S)
    return runs


def _tap(ws, turn, press, release, audio=False):
    ws.send_json({"t": "turn_start", "turn": turn, "t_press_ms": press})
    if audio:
        for chunk in _adpcm_chunks():
            ws.send_bytes(b"\x03" + chunk)
    ws.send_json({"t": "turn_end", "turn": turn, "t_release_ms": release})


def _until(ws, turn):
    """Đọc tới hết lượt `turn`, bỏ khung của các lượt trước đó. -> (reply, câu server đã đọc, số byte audio)."""
    reply, audio = None, 0
    while True:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            audio += len(msg["bytes"]) - 1 if reply else 0
            continue
        frame = json.loads(msg["text"])
        if frame.get("turn") != turn:
            continue
        if frame["t"] == "reply":
            reply = frame
        elif frame["t"] == "reply_end":
            return reply, frame["text"], audio


def _wait(runs, seconds=3.0):
    end = time.monotonic() + seconds
    while not runs and time.monotonic() < end:
        time.sleep(0.02)
    return runs


def _sos(ws):
    for name, press in (("a", 0), ("b", 600), ("c", 1200)):
        _tap(ws, name, press, press + 100)


def test_three_taps_read_back_then_call(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-1")
        ws.receive_text()
        _sos(ws)
        reply, text, audio = _until(ws, "c")
        assert reply["intent"] == "emergency_call" and reply["cues"] == []
        assert text == READBACK and audio > 0
        assert fired == []  # còn cửa sổ huỷ
        assert _wait(fired) == ["emergency_call"]


def test_two_taps_do_not_call(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-2")
        ws.receive_text()
        _tap(ws, "a", 0, 100)
        _tap(ws, "b", 600, 700)
        assert _until(ws, "b")[0]["cues"] == ["no_speech"]
        assert _wait(fired, 1.2) == []


@pytest.mark.parametrize("held", [100, 900])
def test_fourth_press_repeats_the_readback_and_calls_once(fired, held):
    """Kính bỏ câu trả lời của lượt cũ: lần bấm thừa phải đọc lại dưới mã lượt mới."""
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, f"sos-3-{held}")
        ws.receive_text()
        _sos(ws)
        _tap(ws, "d", 1700, 1700 + held)
        reply, text, _ = _until(ws, "d")
        assert reply["intent"] == "emergency_call" and text == READBACK
        _wait(fired)
        time.sleep(1.0)
        assert fired == ["emergency_call"]


def test_later_press_cancels_and_says_so(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-4")
        ws.receive_text()
        _sos(ws)
        _until(ws, "c")
        time.sleep(FIRST_S + 0.1)  # đã nghe tới "Bấm nút để huỷ"
        _tap(ws, "x", 2600, 2700)
        _, text, _ = _until(ws, "x")
        assert text == final_router.EMERGENCY_CANCELLED
        for i in range(4):  # bấm dồn để huỷ cho chắc
            _tap(ws, f"y{i}", 3000 + 400 * i, 3100 + 400 * i)
        assert _until(ws, "y3")[0]["cues"] == ["no_speech"]
        assert _wait(fired, 2.5) == []


def test_hammering_before_the_hint_still_calls(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-10")
        ws.receive_text()
        _sos(ws)
        for i in range(6):
            _until(ws, "c" if i == 0 else f"z{i - 1}")
            time.sleep(0.4)
            _tap(ws, f"z{i}", 1800 + 500 * i, 1900 + 500 * i)
        assert _until(ws, "z5")[1] == READBACK
        assert fired == []
        assert _wait(fired) == ["emergency_call"]


def test_single_unhurried_press_cancels_even_before_the_hint(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-16")
        ws.receive_text()
        _sos(ws)
        _until(ws, "c")
        _tap(ws, "x", 1300 + config.BUTTON_SOS_RAPID_MS + 1, 3000)
        assert _until(ws, "x")[1] == final_router.EMERGENCY_CANCELLED
        assert _wait(fired, 2.5) == []


@pytest.mark.parametrize("hint_heard", [False, True])
def test_press_during_a_spoken_emergency(fired, world, hint_heard):  # noqa: F811
    """Lệnh nói: một lần bấm là huỷ. Bấm dồn 3 lần khi chưa nghe "Bấm nút để huỷ" là khẩn cấp; nghe rồi thì không."""
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, f"sos-11-{hint_heard}")
        ws.receive_text()
        world[0].text = "Gọi khẩn cấp"
        world[1]["gọi khẩn cấp"] = _gemma("emergency_call")
        _tap(ws, "a", 0, 1500, audio=True)
        assert _until(ws, "a")[1] == READBACK
        world[0].text = ""
        if hint_heard:
            time.sleep(FIRST_S + 0.1)
        _tap(ws, "b", 2000, 2100)
        assert _until(ws, "b")[1] == final_router.EMERGENCY_CANCELLED
        _tap(ws, "c", 2500, 2600)
        _tap(ws, "d", 3000, 3100)
        reply, text, _ = _until(ws, "d")
        assert text == ("" if hint_heard else READBACK)
        assert _wait(fired, 3.0) == ([] if hint_heard else ["emergency_call"])


# ── đọc tên liên hệ khẩn cấp ─────────────────────────────────────────────────

@pytest.fixture
def book(monkeypatch):
    """Danh bạ AB trả về; kính dùng token riêng."""
    data = {"hash": "h1", "contacts": [{"name": "Nam", "number_tails": ["***222"]},
                                       {"name": "Mẹ", "number_tails": ["***111"], "emergency": True}]}

    def fetch(device, known_hash, timeout=1.0):
        return {"hash": data["hash"], "contacts": None if known_hash == data["hash"] else data["contacts"]}

    monkeypatch.setattr(phone_contacts.visioncare_client, "phone_contacts", fetch)
    phone_contacts._books.clear()
    real = device_session.guard.authenticate

    def per_device(*args):
        auth = real(*args)
        return None if auth is None else auth._replace(per_device=True) if hasattr(auth, "_replace") \
            else dataclasses.replace(auth, per_device=True)

    monkeypatch.setattr(device_session.guard, "authenticate", per_device)
    yield data
    phone_contacts._books.clear()


def test_readback_names_the_emergency_contact(fired, book):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-12")
        ws.receive_text()
        _sos(ws)
        assert _until(ws, "c")[1] == "Đang gọi khẩn cấp cho Mẹ. Bấm nút để huỷ."
        assert _wait(fired) == ["emergency_call"]


def test_changed_contact_is_named_right_away(fired, book):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-13")
        ws.receive_text()
        time.sleep(0.3)  # đã nạp danh bạ cũ
        book.update(hash="h2", contacts=[{"name": "Nam", "number_tails": ["***222"], "emergency": True}])
        _sos(ws)
        assert _until(ws, "c")[1] == "Đang gọi khẩn cấp cho Nam. Bấm nút để huỷ."


@pytest.mark.parametrize("broken", ["ab", "tts", "unknown"])
def test_missing_name_never_blocks_the_call(fired, book, monkeypatch, broken):
    if broken == "ab":
        monkeypatch.setattr(phone_contacts.visioncare_client, "phone_contacts",
                            lambda *a, **k: time.sleep(1.0) or {})
    elif broken == "tts":
        def fail(line):
            raise RuntimeError("hết bộ nhớ GPU")
        monkeypatch.setattr(emergency_voice, "_build", fail)
    else:
        book["contacts"][1].pop("emergency")
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, f"sos-14-{broken}")
        ws.receive_text()
        _sos(ws)
        assert _until(ws, "c")[1] == READBACK
        assert _wait(fired) == ["emergency_call"]


@pytest.mark.parametrize("tail, said", [("***111", "Mẹ"), ("***999", "***999")])
def test_result_names_the_person_only_if_the_dialled_number_matches(monkeypatch, tail, said):
    from handlers import phone as handler

    monkeypatch.setattr(handler, "run_action", lambda *a, render_result, **k: render_result(
        {"request_state": "succeeded", "result": {"contact": tail, "sms_sent": True}}))
    monkeypatch.setattr(phone_contacts, "cached", lambda device: {"Mẹ": ("***111",)})
    with device_ctx.use("sos-15", True):
        assert list(handler.handle_emergency(None, "", {"contact_name": "Mẹ"})) == [
            f"Đang gọi khẩn cấp tới {said}, đã gửi tin nhắn khẩn cấp."]


def test_spoken_word_after_three_taps_is_not_overridden(fired, world):  # noqa: F811
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-5")
        ws.receive_text()
        _sos(ws)
        world[0].text = "Thôi"
        _tap(ws, "x", 1900, 3000, audio=True)
        reply, text, _ = _until(ws, "x")
        assert reply["intent"] != "emergency_call" and text != READBACK
        assert _wait(fired, 1.2) == []


def test_disconnect_cancels(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-6")
        ws.receive_text()
        _sos(ws)
        _until(ws, "c")
    assert _wait(fired, 1.2) == []


def test_rate_limit_cannot_drop_a_repeated_sos(fired, monkeypatch):
    """Lần bấm thừa huỷ lệnh cũ rồi mới bị từ chối vì quá nhiều lượt thì cuộc gọi mất trong im lặng."""
    from live import device_session

    class Limiter:
        left = 3

        def allow(self, key):
            self.left -= 1
            return self.left >= 0

    limiter = Limiter()
    monkeypatch.setattr(device_session.guard, "limiters", lambda: (limiter, limiter))
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-7")
        ws.receive_text()
        _sos(ws)
        _tap(ws, "d", 1700, 1800)
        assert _until(ws, "d")[1] == READBACK
        assert _wait(fired) == ["emergency_call"]


def test_cancel_after_the_call_started_does_not_claim_cancelled(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-8")
        ws.receive_text()
        _sos(ws)
        _until(ws, "c")
        assert _wait(fired) == ["emergency_call"]
        _tap(ws, "x", 9000, 9100)
        reply, text, _ = _until(ws, "x")
        assert reply["cues"] == ["no_speech"] and text != final_router.EMERGENCY_CANCELLED


def test_repeated_turn_end_is_not_another_tap(fired):
    with client.websocket_connect("/v2/session") as ws:
        _hello(ws, "sos-9")
        ws.receive_text()
        _tap(ws, "a", 0, 100)
        for _ in range(3):
            ws.send_json({"t": "turn_end", "turn": "a", "t_release_ms": 100})
        assert _until(ws, "a")[0]["cues"] == ["no_speech"]
        assert _wait(fired, 1.2) == []


def test_readback_is_prebuilt():
    """TTS bận hay hỏng thì câu đọc lại không tới kính và lệnh khẩn cấp không chạy: câu này phải dựng sẵn."""
    from pipeline import phrases

    ready = phrases.collect()
    spoken = list(tts._sentences([phone.readback("emergency_call", {})]))
    assert spoken == ["Đang gọi người thân khẩn cấp.", "Bấm nút để huỷ."]
    assert all(tts.phrase_key(s) in ready for s in spoken)
