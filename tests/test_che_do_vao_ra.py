"""Báo vào/ra chế độ cho người chỉ nghe: lời báo cực ngắn, KHÔNG làm trễ đường đi chính.

- DeviceSession: OCR live thay nav live -> "Tạm tắt cảnh báo."; dựng lại nav -> "Bật lại cảnh báo."
  "tắt cảnh báo" lúc đang tạm dừng thì không bao giờ tự bật lại.
- ocr_live.run: đọc xong / không thấy chữ / hết trần không ảnh -> "Thoát đọc chữ." SAU nội dung;
  đọc tiền lại xong -> "Thoát đọc tiền."; huỷ hoặc ngắt kết nối -> im.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

import config
from lanes import nav_live, ocr_live
from live import device_session
from live.device_session import DeviceSession
from live.session import LiveSession, sessions
from live.ws_adapter import LiveSocket
from pipeline import final_router, phrases, speech
from pipeline.intent_early import Decision
from pipeline.reply import Reply

DEV = "dev-mode"
PAUSED, RESUMED = "Tạm tắt cảnh báo.", "Bật lại cảnh báo."
EXIT_READ = "Thoát đọc chữ."


# ── DeviceSession: tạm dừng / dựng lại cảnh báo ──────────────────────────────────────────────
class _World:
    """Phiên thiết bị giả: runner nav/ocr giả sống tới khi bị đóng, `said` ghi mọi câu nói của phiên."""

    def __init__(self, monkeypatch):
        self.said: list[str] = []
        self.ran: list[str] = []
        self.ocr_done = asyncio.Event()

        async def adpcm_stream(text):
            self.said.append("".join(text))
            yield b"\x00"

        async def nav_run(sock, live):
            self.ran.append("nav")
            try:
                while not live.closed.is_set():
                    await asyncio.sleep(0.005)
            finally:
                sessions.release(live)

        async def ocr_run(sock, live):
            self.ran.append("ocr")
            try:
                while not live.closed.is_set() and not self.ocr_done.is_set():
                    await asyncio.sleep(0.005)
            finally:
                sessions.release(live)

        class Ws:
            async def send_text(self, data):
                pass

            async def send_bytes(self, data):
                pass

        monkeypatch.setattr(speech, "adpcm_stream", adpcm_stream)
        monkeypatch.setattr(nav_live, "run", nav_run)
        monkeypatch.setattr(ocr_live, "run", ocr_run)
        self.session = DeviceSession(Ws(), None)
        self.session.device = DEV
        monkeypatch.setitem(device_session._registry, DEV, self.session)

    def start_nav(self):
        self.session._launch_live(sessions.claim(sessions.create(DEV, "nav").token))

    async def start_ocr(self):
        token = sessions.create(DEV, "ocr", {"mode": "read"}).token
        await self.session._start_live(Reply(live="ocr", live_token=token))

    async def settle(self, seconds=0.15):
        await asyncio.sleep(seconds)

    async def finish_ocr(self):
        self.ocr_done.set()
        await self.settle()

    async def close(self):
        await self.session._cancel_work("test")
        await self.settle(0.02)


def _run(monkeypatch, scenario):
    async def go():
        world = _World(monkeypatch)
        try:
            await scenario(world)
        finally:
            await world.close()
            sessions.clear()

    asyncio.run(go())


def test_ocr_replacing_nav_says_pause_once_then_resume(monkeypatch):
    async def scenario(w):
        w.start_nav()
        await w.settle()
        assert w.said == []  # bật nav bằng cue của lượt, lời báo mới không nói gì thêm
        await w.start_ocr()
        await w.settle()
        assert w.said == [PAUSED] and w.session._nav_suspended
        await w.finish_ocr()
        assert w.said == [PAUSED, RESUMED]
        assert w.ran == ["nav", "ocr", "nav"] and not w.session._nav_suspended

    _run(monkeypatch, scenario)


def test_alert_off_while_paused_never_turns_alert_back_on(monkeypatch):
    async def scenario(w):
        w.start_nav()
        await w.settle()
        await w.start_ocr()
        await w.settle()
        assert w.session._nav_suspended
        ctx = SimpleNamespace(device=DEV, single_shot=False, device_state={})
        reply = await final_router._lane_c(ctx, Decision("alert_off"), "tắt cảnh báo")
        assert list(reply.speech) == [final_router.SAFE_MODE_OFF]
        assert not w.session._nav_suspended
        await w.finish_ocr()
        assert w.said == [PAUSED]  # không "Bật lại cảnh báo."
        assert w.ran == ["nav", "ocr"] and sessions.active(DEV) is None

    _run(monkeypatch, scenario)


def test_new_turn_that_turns_alert_off_cancels_the_resume(monkeypatch):
    """Lượt mới huỷ OCR là "tắt cảnh báo": không được nói "Bật lại cảnh báo." rồi mới "Đã tắt" (ca đua nhau thật ở e2e)."""
    async def scenario(w):
        w.start_nav()
        await w.settle()
        await w.start_ocr()
        await w.settle()
        w.session._turn_idle.clear()  # turn_start đã nhận, lượt đang xử lý
        await w.session._cancel_work("lượt mới", keep_nav=True)
        await w.settle()
        assert w.said == [PAUSED] and sessions.active(DEV) is None  # chưa dựng lại: chờ lượt
        ctx = SimpleNamespace(device=DEV, single_shot=False, device_state={})
        await final_router._lane_c(ctx, Decision("alert_off"), "tắt cảnh báo")
        w.session._turn_idle.set()
        await w.settle()
        assert w.said == [PAUSED] and sessions.active(DEV) is None
        assert w.ran == ["nav", "ocr"]

    _run(monkeypatch, scenario)


def test_new_turn_that_is_not_alert_off_resumes_after_it_finishes(monkeypatch):
    async def scenario(w):
        w.start_nav()
        await w.settle()
        await w.start_ocr()
        await w.settle()
        w.session._turn_idle.clear()
        await w.session._cancel_work("lượt mới", keep_nav=True)
        await w.settle()
        assert w.said == [PAUSED]
        w.session._turn_idle.set()  # lượt xong (vd. hỏi giờ)
        await w.settle()
        assert w.said == [PAUSED, RESUMED] and w.ran == ["nav", "ocr", "nav"]

    _run(monkeypatch, scenario)


def test_alert_off_with_no_session_is_harmless(monkeypatch):
    monkeypatch.setattr(device_session, "_registry", {})
    ctx = SimpleNamespace(device="khong-co-phien", single_shot=False, device_state={})
    reply = asyncio.run(final_router._lane_c(ctx, Decision("alert_off"), "tắt cảnh báo"))
    assert list(reply.speech) == [final_router.SAFE_MODE_OFF]


def test_ocr_without_prior_nav_says_nothing_about_alert(monkeypatch):
    async def scenario(w):
        await w.start_ocr()
        await w.settle()
        await w.finish_ocr()
        assert w.said == [] and w.ran == ["ocr"]

    _run(monkeypatch, scenario)


def test_cancel_by_new_turn_still_resumes_with_one_announcement(monkeypatch):
    """Lượt mới huỷ OCR giữa chừng: nav vẫn dựng lại (hành vi cũ) và đúng MỘT lời báo mỗi chiều."""
    async def scenario(w):
        w.start_nav()
        await w.settle()
        await w.start_ocr()
        await w.settle()
        await w.session._cancel_work("lượt mới", keep_nav=True)
        await w.settle()
        assert w.said == [PAUSED, RESUMED] and w.ran == ["nav", "ocr", "nav"]

    _run(monkeypatch, scenario)


def test_status_phrases_do_not_delay_main_path(monkeypatch):
    """`_start_live` trả về ngay dù TTS lời báo chậm: lời báo chạy ở task riêng."""
    async def scenario(w):
        gate = asyncio.Event()

        async def slow(text):
            await gate.wait()
            yield b"\x00"

        monkeypatch.setattr(speech, "adpcm_stream", slow)
        w.start_nav()
        await w.settle()
        await asyncio.wait_for(w.start_ocr(), 0.5)
        assert w.session._live_session is not None and w.session._live_session.mode == "ocr"
        gate.set()

    _run(monkeypatch, scenario)


class _Box:
    def __init__(self, monkeypatch, mode="read", content=("Nội dung."), fallback=None):
        self.events: list[str] = []
        self.texts: list[dict] = []
        self.hold: asyncio.Event | None = None
        self.on_speak = None

        async def send_text(s):
            self.texts.append(json.loads(s))
            if self.texts[-1]["t"] == "end":
                self.events.append("end")

        async def send_bytes(b):
            pass

        async def speak(ws, text):
            said = "".join(text)
            if self.hold is not None:
                await self.hold.wait()
            self.events.append(said)
            if self.on_speak is not None:
                self.on_speak()

        monkeypatch.setattr(ocr_live, "speak_ws", speak)
        monkeypatch.setattr(ocr_live.speech, "sync_iter", lambda agen, loop: agen)
        monkeypatch.setattr(ocr_live, "spoken", lambda jpeg, mode, device: list(content))
        monkeypatch.setattr(config, "LIVE_MAX_FPS", 0)
        params = {"mode": mode}
        if fallback is not None:
            params["fallback_jpeg"] = fallback
        self.ws = LiveSocket(send_text, send_bytes)
        self.session = LiveSession("tok", "dev-ocr", "ocr", params)


def test_ocr_mailbox_preserves_camera_cadence_when_detector_skips_frames(monkeypatch):
    arrivals = iter((10.0, 10.4, 10.8, 11.2, 13.0))
    monkeypatch.setattr(ocr_live, "time", SimpleNamespace(monotonic=lambda: next(arrivals)))

    async def run():
        box = ocr_live._Mailbox()
        box.put(b"first")
        assert await box.take(0.1) == b"first"
        for frame in (b"second", b"third", b"fourth"):
            box.put(frame)
        assert await box.take(0.1) == b"fourth"
        assert box.taken_stream_since == 10.0
        box.put(b"after-gap")
        await box.take(0.1)
        assert box.taken_stream_since == 13.0

    asyncio.run(run())


def test_disconnect_before_reading_is_silent(monkeypatch):
    from tests.test_anh_ocr import BurstRig

    rig = BurstRig(monkeypatch)

    async def go():
        job = asyncio.create_task(ocr_live.run(rig.ws, rig.session))
        await rig.cam.wait()
        rig.ws.feed_disconnect()
        await asyncio.wait_for(job, 1)

    asyncio.run(go())
    assert [frame["t"] for frame in rig.events] == ["cue", "cam"]


def test_cancel_after_camera_end_is_silent(monkeypatch):
    from tests.test_anh_ocr import BurstRig, _jpeg, _plan

    rig = BurstRig(monkeypatch)
    started = asyncio.Event()

    async def read(*_):
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(ocr_live, "_speak_read", read)
    monkeypatch.setattr(ocr_live.text_align, "plan_jpeg", lambda _: _plan(score=config.OCR_SHARP_GOOD))

    async def go():
        task = asyncio.create_task(ocr_live.run(rig.ws, rig.session))
        await rig.cam.wait()
        rig.ws.feed_frame(_jpeg(2048, 18))
        await started.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
    assert [frame["t"] for frame in rig.events] == ["cue", "cam", "end"]
    assert rig.session.closed.is_set()


# ── câu dựng sẵn ─────────────────────────────────────────────────────────────────────────────
def test_new_phrases_are_prerendered():
    keys = set(phrases.collect())
    from pipeline import tts

    for line in (PAUSED, RESUMED, *ocr_live.STATIC_SPEECH):
        assert all(tts.phrase_key(sentence) in keys for sentence in tts._sentences([line])), line


def test_constants_match_spec():
    assert device_session.NAV_PAUSED == PAUSED and device_session.NAV_RESUMED == RESUMED
    assert ocr_live.EXIT_READ == EXIT_READ
