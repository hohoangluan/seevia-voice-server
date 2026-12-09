"""`WS /v2/session`: một WebSocket mỗi kính, ghép kênh lượt + audio trả lời + live OCR/nav.

Vì sao một socket: qua Cloudflare tunnel mỗi HTTP request là một lần bắt tay + proxy
gom body, còn WS giữ kết nối nóng nên audio tới server theo từng mảnh đúng lúc nói
(đoán sớm/prewarm có tác dụng) và câu trả lời đi ngược lại không chờ header.

Giao thức (JSON text; binary có byte đầu là loại):
    kính -> server  hello | turn_start | 0x01 JPEG lượt | 0x03 ADPCM lượt | turn_end
                    | 0x04 JPEG khung live | cancel | played | ping
                    | 0x05 ADPCM mic cuộc gọi | call_answer | call_hangup
    server -> kính  hello_ok | reply | 0x02 khối audio | reply_end | cam/capture/cue/hazard/end
                    (live, giữ nguyên `live/protocol.py`) | call_state | pong | error

Khung debug (`hello.debug=true`, dùng cho công cụ kiểm; kính thật không gửi nên không đổi gì): trace | say | det | ocr
| mode, JSON text, gửi không chờ khoá audio và nuốt mọi lỗi gửi (xem `docs/FIRMWARE_ENDPOINTS.md`, mục Debug).
Trang demo của ban giám khảo KHÔNG đóng vai kính: nó xem qua `WS /v2/observe` (`live/observers.py`), nhận một bản sao
mọi thứ kính gửi/nhận cùng khung debug mà kính không phải khai `debug`.

Ngữ nghĩa huỷ (an toàn làn D): `turn_start` mới, `cancel`, đóng socket và phiên mới
của cùng kính đều: huỷ task `turn.run` + stream audio, huỷ live, rồi `begin_turn`
(tăng thế hệ + huỷ lệnh chờ làn D) — lệnh "gọi mẹ" đang chờ đọc xong không được chạy
khi kính đã rớt mạng hay bấm lại.
"""

import asyncio
import collections
import contextlib
import contextvars
import json
import logging
import secrets
import threading
import time
from collections.abc import Awaitable, Callable

from starlette.websockets import WebSocket, WebSocketDisconnect

import config
from lanes import phone
from live import call_bridge, messages, phone_events, protocol
from live.call_bridge import calls
from live.observers import ANY_DEVICE, observers
from live.session import sessions
from live.ws_adapter import LiveSocket
from pipeline import conversation, final_router
from pipeline import adpcm, cues, device_ctx, guard, metrics, pending_action, speech, usage_sessions, usage_turn
from pipeline import turn_audit, turn_trace
from pipeline import turn as turn_v2
from pipeline.image_buffer import image_buffer
from pipeline.reply import Reply
from services import contacts

logger = logging.getLogger("blind_assist")

T_TURN_IMAGE = 0x01
T_TURN_AUDIO = 0x03
T_LIVE_FRAME = 0x04
T_CALL_AUDIO = 0x05  # mic kính trong cuộc gọi (tách khỏi 0x03 của lượt lệnh)
PING_S = 25
IDLE_TIMEOUT_S = PING_S * 2 + 10  # cho phép lỡ một ping, đóng trước mốc 70 s của kính
HELLO_TIMEOUT_S = 10.0
AUDIO_CONTENT_TYPE = "audio/x-adpcm-ima; rate=16000; channels=1; block=256"
RESPONSE_FORMAT = "adpcm_stream"  # khối 256 byte trần: không header RIFF qua WS
_MAX_DEVICE_LEN = 64
_DEBUG_QUEUE_MAX = 64
_DEBUG_LATEST = ("det", "ocr")  # khung tốc độ cao: chậm thì bỏ khung cũ, giữ mới nhất

ReplyAudio = Callable[..., Awaitable[tuple[dict, object]]]

# Báo đổi chế độ cho người chỉ nghe (cực ngắn; dựng sẵn qua `STATIC_SPEECH`, không có cue vì cue nằm trong flash kính).
# Kính chỉ có MỘT phiên live: OCR live thay nav live thì cảnh báo vật cản tắt, phải nói ra; dựng lại thì nói lại.
NAV_PAUSED = "Tạm tắt cảnh báo."
NAV_RESUMED = "Bật lại cảnh báo."
RESUME_WAIT_S = 20.0  # trần chờ lượt đang xử lý trước khi dựng lại cảnh báo
STATIC_SPEECH: tuple[str, ...] = (NAV_PAUSED, NAV_RESUMED)

# device -> phiên đang mở (phiên mới thay phiên cũ)
_registry: dict[str, "DeviceSession"] = {}


def _audio_expected(reply: Reply, cue_ok: bool) -> bool:
    """Có audio sau `reply` không (cùng điều kiện với `app._reply_audio`)."""
    speech = reply.speech
    if speech is not None and not (isinstance(speech, (list, tuple)) and not speech):
        return True
    return not cue_ok and any(cues.fallback_text(c) for c in reply.cues)


class _Turn:
    def __init__(self, turn_id: str) -> None:
        self.id = turn_id
        self.audio_q: asyncio.Queue = asyncio.Queue()  # bytes | None (None = nhả nút)
        self.audio_bytes = 0
        self.task: asyncio.Task | None = None
        self.started = False
        self.cancelled_in_run = False
        self.glasses: dict = {}  # t_press_ms / t_release_ms từ turn_start / turn_end
        self.attempt_id: str | None = None  # lượt thống kê (pipeline/usage_turn.py)
        self.first_chunk_at: float | None = None  # lúc gửi khối audio đầu của lời đáp (monotonic)
        self.marks: turn_trace.Marks | None = None  # None: câu server tự đẩy (`result-*`)
        self.stt = ""  # chữ nghe được, gửi kèm `reply` cho kính in Serial
        self.cues: list[str] = []
        self.audit: turn_audit.Audit | None = None
        self.intent = ""
        self.spoken = ""

    async def body(self):
        while True:
            chunk = await self.audio_q.get()
            if chunk is None:
                return
            yield chunk


_SIM_CALL_MAX_S = 120


class DeviceSession:
    def __init__(self, ws: WebSocket, reply_audio: ReplyAudio) -> None:
        self.ws = ws
        self._reply_audio = reply_audio
        self.device = ""
        self.per_device = False  # xác thực bằng token riêng của kính (C0); chỉ khi đó mới gọi điện/nhắn tin
        self.cue_version = 0
        self.firmware = ""  # `hello.fw` của kính, gắn vào sự kiện thống kê
        self.session_id = secrets.token_hex(6)
        # Lượt đã gửi xong lời đáp, chờ kính báo `played` (turn id -> _Turn).
        self._usage_playing: dict[str, _Turn] = {}
        self._sms_playback: tuple[str, str | None, asyncio.Future[bool]] | None = None
        self._playback_pending: dict[str, asyncio.TimerHandle] = {}
        self._phone_events: collections.deque[tuple[float, dict]] = collections.deque(maxlen=20)
        self._phone_seen: dict[tuple, float] = {}
        self._sim_call = False
        self._sim_call_timer: asyncio.TimerHandle | None = None  # mất `call_ended` không được chặn báo tin mãi
        self._app_call_timer: asyncio.TimerHandle | None = None
        self._hazard_timer: asyncio.TimerHandle | None = None
        self._nav_alert_owner: str | None = None
        self._nav_alert_epoch = 0
        self._send_lock = asyncio.Lock()
        self._turn: _Turn | None = None
        self._spoken: dict[str, list[str]] = {}  # turn id -> câu đã vào TTS, gửi kèm `reply_end`
        self._live_task: asyncio.Task | None = None
        self._live_session = None
        self._live_sock: LiveSocket | None = None
        self._shut = False
        self._replaced = False
        # Thống kê phiên kết nối (pipeline/usage_sessions.py): mã phiên, chẩn đoán từ `hello`, lý do kết thúc.
        self._usage_conn: str | None = None
        self._hello_info: dict | None = None
        self._usage_end = "closed"
        self._evloop = asyncio.get_running_loop()
        # MỘT kênh audio 0x02 có thứ tự: mỗi câu (lượt trả lời reply..reply_end, câu kết quả `result-<id>`,
        # câu của outbox nav live, cue đọc thay clip) giữ khoá này trọn câu rồi mới tới câu sau (FIFO).
        # Khung JSON (hazard/cue/end/pong...) không qua khoá: hazard vẫn tới ngay giữa hai khối audio.
        self._audio_lock = asyncio.Lock()
        self._results: collections.deque[tuple[str, str]] = collections.deque()
        self._result_task: asyncio.Task | None = None
        # Tin nhắn tới (C7): KHÔNG bị `_cancel_work` xoá (bấm nút không được làm mất tin); chỉ đọc khi kính rảnh.
        self._messages: collections.deque[tuple[str, str, str]] = collections.deque()  # (id, người gửi, nội dung)
        self._unread_task: asyncio.Task | None = None
        self._nav_suspended = False  # OCR live đã thay nav live: dựng lại nav khi OCR xong
        self._resume_task: asyncio.Task | None = None
        # Có lượt nói đang xử lý (từ lúc nhận turn_start tới khi xong). Lượt mới huỷ OCR live thì việc dựng lại cảnh báo
        # phải chờ lượt đó: nó có thể chính là "tắt cảnh báo" (nếu không, kính nói "Bật lại cảnh báo." rồi mới "Đã tắt").
        self._turn_idle = asyncio.Event()
        self._turn_idle.set()
        self._status_tasks: set[asyncio.Task] = set()  # lời báo đổi chế độ (NAV_PAUSED/NAV_RESUMED), nói ở task riêng
        self.debug = False  # hello.debug: trang demo muốn nhận khung trace/say/det/ocr/mode
        # Hàng đợi khung debug CÓ CHẶN (dùng chung _send_lock với hazard nên không được dồn): say/mode xếp hàng
        # tối đa _DEBUG_QUEUE_MAX khung, det/ocr chỉ giữ khung MỚI NHẤT mỗi loại; một task bơm gửi từng khung một.
        self._debug_q: collections.deque[dict] = collections.deque(maxlen=_DEBUG_QUEUE_MAX)
        self._debug_latest: dict[str, dict] = {}
        self._debug_pump: asyncio.Task | None = None
        self._debug_tasks: set[asyncio.Task] = set()  # trace (1 khung/lượt, gửi riêng để đi trước reply)

    # ---------- gửi ----------
    async def send_json(self, obj: dict, tee: bool = True) -> None:
        await self.send_text(json.dumps(obj, ensure_ascii=False), tee)

    async def send_text(self, text: str, tee: bool = True) -> None:
        async with self._send_lock:
            await self.ws.send_text(text)
        if tee:  # người xem (trang demo) thấy đúng khung kính vừa nhận
            observers.text(self.device, text)

    async def send_bytes(self, data: bytes, tee: bool = True) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(data)
        if tee:
            observers.binary(self.device, data)

    # ---------- khung debug (demo) ----------
    def _observed(self) -> bool:
        return observers.any(self.device)

    def _observe_debug(self, obj: dict, jpeg: bytes | None = None) -> None:
        """Bản sao khung debug cho người xem. `det`/`ocr` đi kèm đúng khung JPEG server vừa xử lý (0x04, ngay trước JSON)."""
        key = obj["t"] if obj.get("t") in _DEBUG_LATEST else None
        frames: list[bytes | str] = [json.dumps(obj, ensure_ascii=False)]
        if jpeg is not None:
            frames.insert(0, bytes([T_LIVE_FRAME]) + jpeg)
        observers.publish(self.device, frames, key)

    def emit_debug(self, obj: dict) -> None:
        """Gửi một khung debug mà KHÔNG chờ: gọi trên event loop. Không ai cần (kính không khai debug, không có
        người xem) / lỗi gửi thì bỏ qua. `obj["_jpeg"]` (khung server vừa xử lý) chỉ để người xem, không bao giờ tới kính."""
        jpeg = obj.pop(protocol.DEBUG_JPEG, None)
        if self._shut:
            return
        if self._observed():
            self._observe_debug(obj, jpeg)
        if not self.debug:
            return
        if obj.get("t") in _DEBUG_LATEST:
            self._debug_latest[obj["t"]] = obj
        else:
            self._debug_q.append(obj)
        if self._debug_pump is None or self._debug_pump.done():
            self._debug_pump = self._evloop.create_task(self._pump_debug())

    async def _pump_debug(self) -> None:
        """Gửi lần lượt từng khung debug; mỗi lúc chỉ có MỘT khung debug đang chờ khoá gửi chung với hazard."""
        while self._debug_q or self._debug_latest:
            if self._debug_q:
                obj = self._debug_q.popleft()
            else:
                obj = self._debug_latest.pop(next(iter(self._debug_latest)))
            await self._send_debug(obj)

    async def _send_debug(self, obj: dict) -> None:
        try:
            await self.send_json(obj, tee=False)  # người xem đã nhận bản sao ở `_observe_debug`
        except Exception:  # noqa: BLE001 - khung debug không bao giờ được cản kính
            pass

    def _say_hook(self, turn: str, text: str) -> None:
        """Móc của `device_ctx.announce`: gọi từ thread TTS, chuyển về event loop."""
        spoken = self._spoken.get(turn)
        if spoken is not None:
            spoken.append(text)  # append là nguyên tử, và xảy ra trước khi khối audio của câu tới loop
        self._evloop.call_soon_threadsafe(self.emit_debug, {"t": "say", "turn": turn, "text": text})

    def _mode_frame(self) -> dict:
        from handlers.action_flow import device_state

        live = sessions.active(self.device)
        state = device_state()
        call = calls.by_device(self.device)
        return {"t": "mode", "obstacle": live is not None and live.mode == "nav",
                "ocr": live is not None and live.mode == "ocr",
                "navigating": bool(state.get("navigating")), "music": bool(state.get("music_playing")),
                "call": call.state if call is not None else None}  # ringing_out|ringing_in|active|None

    def emit_mode(self) -> None:
        if not (self.debug or self._observed()) or self._shut:
            return
        try:
            self.emit_debug(self._mode_frame())
        except Exception:  # noqa: BLE001
            logger.exception("v2 session %s: dựng khung mode lỗi", self.session_id)

    async def _send_trace(self, turn: _Turn, result) -> None:
        """Khung `trace` của lượt, gửi TRƯỚC `reply`."""

        try:
            reply = result.reply
            frame = {
                "t": "trace", "turn": turn.id, "transcript": result.transcript,
                "intent": reply.intent or None, "lane": reply.lane or None, "source": result.source,
                "confidence": None if result.confidence is None else round(result.confidence, 3),
                "params": json.loads(json.dumps(reply.params, default=str)), "cues": list(reply.cues),
                "live": reply.live,
                "timings": {k: round(v, 4) for k, v in result.timings.items()},
                "pending": phone.pending_question(self.device),
            }
        except Exception:  # noqa: BLE001
            logger.exception("v2 session %s: dựng khung trace lỗi", self.session_id)
            return
        # Không chờ gửi xong: reply (đường độ trễ số 1) không được chậm vì trang demo. Task xếp vào hàng đợi khoá
        # gửi TRƯỚC reply (nhường một vòng loop để nó kịp xin khoá) nên vẫn đi trước.
        if self._observed():
            self._observe_debug(frame)  # TRƯỚC reply: reply được tee sau khi gửi xong cho kính
        if self.debug:
            task = self._evloop.create_task(self._send_debug(frame))
            self._debug_tasks.add(task)
            task.add_done_callback(self._debug_tasks.discard)
            await asyncio.sleep(0)

    def _glasses_frame(self, online: bool) -> dict:
        return {"t": "glasses", "online": online, "device": self.device, "session": self.session_id}

    def announce_to_observers(self, obs) -> None:
        """Người xem vào giữa chừng: cho biết kính đang nối + chế độ hiện tại (như vừa `hello_ok`)."""
        obs.offer((json.dumps(self._glasses_frame(True)),))
        try:
            obs.offer((json.dumps(self._mode_frame()),), key="mode")
        except Exception:  # noqa: BLE001
            logger.exception("v2 session %s: dựng khung mode cho người xem lỗi", self.session_id)

    async def error(self, code: str) -> None:
        try:
            await self.send_json({"t": "error", "code": code})
        except (WebSocketDisconnect, RuntimeError):
            pass

    # ---------- vòng đời ----------
    async def run(self) -> None:
        if not await self._hello():
            return
        old = _registry.get(self.device)
        _registry[self.device] = self
        if old is not None and old is not self:
            conversation.reset(self.device)
            await old.replace()
        self._usage_conn = usage_sessions.open_session(
            "connection", self.device, firmware=usage_sessions.firmware_version(self.firmware), info=self._hello_info)
        device_ctx.current.set(self.device)  # task con thừa kế
        device_ctx.per_device.set(self.per_device)
        device_ctx.say.set(self._say_hook)  # thread TTS (copy context) báo từng câu vào TTS; không ai nghe thì bỏ
        try:
            ok = {"t": "hello_ok", "session": self.session_id, "cue_version": cues.CUE_VERSION, "ping_s": PING_S}
            if self.debug:
                ok["debug"] = True
            await self.send_json(ok, tee=False)
            observers.text(self.device, self._glasses_frame(True))
            self.emit_mode()
            self._fetch_unread()
            contacts.prefetch(self.device)  # danh bạ AB: hotword tên người thân + tách tên/lời nhắn, không chờ
            pending = calls.by_device(self.device)
            if pending is not None and pending.session is None and pending.state != call_bridge.ENDED:
                self._attach_call(pending)  # chuỗi khẩn cấp còn chuông từ phiên trước: gắn lại đầu kính
            await self._loop()
        except WebSocketDisconnect as exc:
            logger.info("v2 session %s: đóng reason=peer_disconnect code=%s", self.session_id, exc.code)
        except RuntimeError:
            pass
        except Exception:
            self._usage_end = "error"
            raise
        finally:
            try:
                await self.shutdown("socket đóng")
            finally:  # bị huỷ giữa lúc shutdown vẫn phải rời registry (không thì kính nối lại gặp phiên ma)
                if _registry.get(self.device) is self:
                    conversation.forget_image(self.device)
                    del _registry[self.device]

    async def _hello(self) -> bool:
        try:
            msg = await asyncio.wait_for(self.ws.receive(), HELLO_TIMEOUT_S)
        except (asyncio.TimeoutError, WebSocketDisconnect, RuntimeError):
            await self._close(4400)
            return False
        if msg["type"] == "websocket.disconnect":
            return False
        hello = None
        if msg.get("text"):
            try:
                hello = json.loads(msg["text"])
            except ValueError:
                hello = None
        if not isinstance(hello, dict) or hello.get("t") != "hello":
            await self.error("bad_frame")
            await self._close(4400)
            return False
        token = hello.get("token")
        claimed = str(hello.get("device") or "")[:_MAX_DEVICE_LEN]
        auth = guard.authenticate(token if isinstance(token, str) and token else self.ws.headers, claimed or None)
        if auth is None:  # sai token, hoặc token của kính khác khai device này
            await self._close(4401)
            return False
        device = auth.device_id[:_MAX_DEVICE_LEN]
        self.device = device
        self.per_device = auth.per_device
        self.debug = hello.get("debug") is True
        try:
            self.cue_version = int(hello.get("cue_version") or 0)
        except (TypeError, ValueError):
            self.cue_version = 0
        fw = str(hello.get("fw", ""))[:40]
        self.firmware = fw if fw.replace(".", "").replace("-", "").replace("_", "").replace("+", "").isalnum() else ""
        self._hello_info = usage_sessions.device_info(hello)
        logger.info("v2 session %s: hello device=%s per_device=%s fw=%s accept=%s", self.session_id, device,
                    self.per_device, str(hello.get("fw", ""))[:32], str(hello.get("accept", ""))[:80])
        return True

    async def _close(self, code: int) -> None:
        try:
            await self.ws.close(code=code)
        except RuntimeError:
            pass

    async def replace(self) -> None:
        """Phiên mới của cùng kính: huỷ sạch việc dở của phiên này rồi đóng 4000."""
        if self._evloop.is_closed():
            return  # phiên ma: loop của nó đã đóng (chỉ có khi mỗi socket một loop, như TestClient)
        if asyncio.get_running_loop() is not self._evloop:
            # Chỉ xảy ra khi mỗi socket một event loop (TestClient); server thật dùng một loop.
            future = asyncio.run_coroutine_threadsafe(self._replace_here(), self._evloop)
            await asyncio.wrap_future(future)
            return
        await self._replace_here()

    async def _replace_here(self) -> None:
        self._replaced = True
        await self.shutdown("phiên mới thay thế")
        await self._close(4000)

    async def shutdown(self, reason: str) -> None:
        """Idempotent. Phải xong TRƯỚC khi phiên thay thế làm gì tiếp (nếu không
        begin_turn của phiên cũ sẽ huỷ nhầm lệnh chờ của phiên mới)."""
        if self._shut:
            return
        self._shut = True
        end = "replaced" if self._replaced else self._usage_end
        usage_sessions.close_session(self._usage_conn, end)
        usage_sessions.connection_ended(self.device, end)
        observers.text(self.device, self._glasses_frame(False))
        for task in [*self._debug_tasks, *self._status_tasks, self._debug_pump, self._unread_task]:
            if task is not None:
                task.cancel()
        call = calls.by_device(self.device)
        for timer in (self._app_call_timer, self._hazard_timer):
            if timer is not None:
                timer.cancel()
        await self._cancel_work(reason)
        if call is not None and call.session is self:  # kính rớt/bị thay giữa cuộc gọi
            if call.emergency and call.state == call_bridge.RINGING_OUT:
                call.detach_glasses()  # chuỗi khẩn cấp còn chuông: KHÔNG dừng (Ruling C4); phiên mới gắn lại ở `run`
            else:  # cúp, báo AB, đóng đầu app
                await call.hangup("glasses_disconnect", by="glasses")

    # ---------- báo đổi chế độ ----------
    def _announce(self, text: str) -> None:
        """Nói một câu báo ngắn qua kênh audio của phiên, ở task riêng: đường chính không chờ nó.

        Giữ `_audio_lock` trọn câu như mọi câu khác (FIFO) nên không xen vào audio đang nói; lỗi gửi chỉ ghi log.
        """
        task = asyncio.get_running_loop().create_task(self._say_status(text))
        self._status_tasks.add(task)
        task.add_done_callback(self._status_tasks.discard)
        task.add_done_callback(lambda _: self._kick_results())

    async def _say_status(self, text: str) -> None:
        try:
            async with self._audio_lock:
                async with contextlib.aclosing(speech.adpcm_stream([text])) as chunks:
                    async for chunk in chunks:
                        await self.send_bytes(protocol.audio(chunk))
        except Exception:  # noqa: BLE001 — lời báo hỏng không được làm hỏng phiên
            logger.warning("v2 session %s: không nói được lời báo %r", self.session_id, text, exc_info=True)

    @property
    def event_loop(self) -> asyncio.AbstractEventLoop:
        return self._evloop

    def drop_suspended_nav(self) -> None:
        """Người dùng nói "tắt cảnh báo" lúc nav đang bị OCR/cuộc gọi tạm dừng: đừng tự bật lại khi OCR xong."""
        self._nav_suspended = False
        self._nav_alert_owner = None
        self._nav_alert_epoch += 1

    # ---------- huỷ ----------
    def _usage_cut_playing(self) -> None:
        for waiting in self._usage_playing.values():
            usage_turn.interrupted(waiting.attempt_id)
        self._usage_playing.clear()

    def _clear_playback(self) -> None:
        for timer in self._playback_pending.values():
            timer.cancel()
        self._playback_pending.clear()

    async def _cancel_work(self, reason: str, keep_nav: bool = False, keep_results: bool = False,
                           keep_questions: bool = False) -> None:
        """Huỷ lệnh chờ làn D, lượt và live đang chạy.

        `keep_nav`: lượt mới/`cancel` của nút bấm KHÔNG được tắt cảnh báo vật cản — người
        khiếm thị hỏi gì đó giữa lúc dẫn đường vẫn phải được cảnh báo. Nav chỉ dừng khi
        nav_stop, đóng socket hoặc phiên bị thay. OCR live thì vẫn bị lượt mới huỷ.
        """
        pending_action.begin_turn(self.device, reason)  # huỷ đồng hồ trước khi chờ task dừng
        self._clear_playback()
        if not keep_questions:
            phone.clear_pending(self.device)
        tasks = []
        if not keep_results:
            self._results.clear()  # bấm nút/huỷ/ngắt: người dùng đã chuyển sang việc khác, bỏ câu kết quả chưa đọc
        if self._result_task is not None:
            self._result_task.cancel()
            tasks.append(self._result_task)
            self._result_task = None
        turn, self._turn = self._turn, None
        if turn is not None and turn.task is not None:
            turn.task.cancel()
            if turn.audit is not None and not turn.started:
                # Khung huỷ đến liền sau turn_start thì task có thể chưa vào khối finally.
                turn.audit.event("cancelled")
                self._log_marks(turn)
            tasks.append(turn.task)
        if not (keep_nav and self._live_session is not None and self._live_session.mode == "nav"):
            tasks.extend(self._stop_live())
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if not keep_questions:
            final_router.cancel_alert_choice(self.device)
        logger.info("v2 session %s: huỷ (%s)", self.session_id, reason)

    def _stop_live(self) -> list[asyncio.Task]:
        tasks = []
        if self._live_sock is not None:
            self._live_sock.feed_disconnect()
        if self._live_session is not None:
            self._live_session.closed.set()
        if self._live_task is not None:
            self._live_task.cancel()
            tasks.append(self._live_task)
        self._live_task = self._live_session = self._live_sock = None
        return tasks

    # ---------- cuộc gọi (plan 2 C5) ----------
    def _attach_call(self, call) -> None:
        """Chạy trên event loop: gắn đầu kính của `call` vào phiên này rồi báo `call_state` đầu tiên."""
        if call.session is self:
            return  # đã gắn (cuộc mới tạo lúc phiên vào + gắn lại ở `run`)
        if self._shut:
            if not call.emergency:  # khẩn cấp: để nguyên cho phiên kế tiếp gắn lại
                call.hangup_threadsafe("glasses_disconnect", by="glasses")
            return
        call.attach_glasses(self._send_call_audio, self.send_json, self._on_call_state, session=self)
        task = asyncio.get_running_loop().create_task(call.announce())
        self._debug_tasks.add(task)
        task.add_done_callback(self._debug_tasks.discard)

    async def _send_call_audio(self, adpcm_bytes: bytes) -> None:
        # Chỉ `_send_lock` từng khung (không `_audio_lock`): chờ tối đa MỘT khung đang gửi.
        await self.send_bytes(protocol.audio(adpcm_bytes))

    def _on_call_button(self, kind: str, frame: dict) -> None:
        call = calls.by_device(self.device)
        if call is None or call.session is not self:
            return  # mỗi kính một cuộc gọi: không so id (id tạm `local-…` đổi sang id AB sau `bind`)
        if kind == "call_hangup":
            task = asyncio.get_running_loop().create_task(call.hangup("glasses_hangup", by="glasses"))
        elif call.state == call_bridge.RINGING_IN:
            task = asyncio.get_running_loop().create_task(call.glasses_answer())  # AB HTTP: không chặn vòng nhận
        else:
            return
        self._debug_tasks.add(task)
        task.add_done_callback(self._debug_tasks.discard)

    async def _on_call_state(self, call) -> None:
        """Mỗi lần trạng thái cuộc gọi đổi: `active` -> dừng mọi thứ đang nói/live (tránh vật cản tạm dừng,
        bật lại khi cúp); `ended` -> bật lại tránh vật cản + đọc phần hàng đợi bị giữ; luôn phát khung `mode`."""
        if self._shut:
            return
        if call.state == call_bridge.ACTIVE:
            live = self._live_session
            if live is not None and live.mode == "nav" and not live.closed.is_set():
                self._nav_suspended = True
            self._results = collections.deque(r for r in self._results if not r[0].startswith("call-"))  # "đang gọi" đã lỗi thời
            # huỷ lượt/câu đang đọc + live; kênh 0x02 chỉ còn cuộc gọi. Hàng đợi câu/tin xếp sẵn được GIỮ, đọc sau cúp.
            await self._cancel_work("cuộc gọi", keep_results=True)
        elif call.state == call_bridge.ENDED:
            if self._nav_suspended:
                await self._resume_nav(None)
            self._kick_results()
        self.emit_mode()

    # ---------- vòng nhận ----------
    async def _loop(self) -> None:
        while True:
            try:
                async with asyncio.timeout(IDLE_TIMEOUT_S):
                    msg = await self.ws.receive()
            except asyncio.TimeoutError:
                logger.info("v2 session %s: đóng reason=idle_timeout code=1001 idle_s=%d",
                            self.session_id, IDLE_TIMEOUT_S)
                self._usage_end = "timeout"
                await self._close(1001)
                return
            if msg["type"] == "websocket.disconnect":
                logger.info("v2 session %s: đóng reason=peer_disconnect code=%s", self.session_id, msg.get("code"))
                return
            data = msg.get("bytes")
            size = len(data) if data is not None else len(msg.get("text") or "")
            if size > config.WS_MAX_FRAME_BYTES:  # uvicorn --ws-max-size đã chặn; đây là lớp thứ hai
                await self.error("too_large")
                continue
            if data is not None:
                await self._on_binary(data)
            elif msg.get("text") is not None:
                await self._on_text(msg["text"])

    async def _on_text(self, text: str) -> None:
        try:
            frame = json.loads(text)
            kind = frame["t"]
        except (ValueError, KeyError, TypeError):
            await self.error("bad_frame")
            return
        if kind == "ping":
            await self.send_json({"t": "pong"}, tee=False)
        elif kind == "turn_start":
            await self._turn_start(frame)
        elif kind == "turn_end":
            turn = self._turn
            if turn is not None and str(frame.get("turn", turn.id)) == turn.id:
                if turn.audit is not None:
                    turn.audit.event("ws_in", frame=frame)
                turn.glasses["t_release_ms"] = frame.get("t_release_ms")
                if turn.marks is not None:
                    turn.marks.mark("turn_end")
                turn.audio_q.put_nowait(None)
                observers.text(self.device, {"t": "turn_end", "turn": turn.id})
        elif kind == "cancel":
            if not self._shut:  # socket cũ đã bị thay không được huỷ lệnh chờ của phiên mới
                await self._cancel_work("kính huỷ", keep_nav=True)
                self._turn_idle.set()
                self._kick_results()
        elif kind == "played":
            marks = metrics.glasses_marks(frame)
            turn_id = str(frame.get("turn", ""))
            playback = self._sms_playback
            if playback is not None and playback[0] == turn_id and not playback[2].done():
                completed = frame.get("aborted") is not True
                if completed and playback[1] is not None:
                    messages.mark_spoken(playback[1])
                playback[2].set_result(completed)
            self._playback_finished(turn_id)
            waiting = self._usage_playing.pop(turn_id, None)
            if waiting is not None:  # `played` lặp / của lượt không đo: bỏ qua
                usage_turn.played(waiting.attempt_id, waiting.first_chunk_at,
                                  {**marks, "aborted": frame.get("aborted") is True})
            audit = waiting.audit if waiting is not None else turn_audit.find(self.device, turn_id)
            if audit is None:
                # Lượt kết quả không có attempt_id, nên kính báo đã phát qua mã request AB.
                request_id = turn_audit.result_request_id(turn_id)
                if request_id:
                    audit = turn_audit.for_request(request_id)
            if audit is not None and audit.device == self.device:
                audit.event("played", turn=turn_id, **marks, aborted=frame.get("aborted") is True)
            logger.info("v2 played: %s", {"turn": frame.get("turn"), **marks})
            # Dòng bổ sung (lượt đã ghi xong từ lâu); ghép với dòng chính theo turn id.
            metrics.record_turn({
                "device": self.device, "turn": turn_id,
                "glasses": {k: v for k, v in marks.items() if k in ("first_byte_ms", "first_audio_ms")},
            })
        elif kind in ("call_answer", "call_hangup"):
            self._on_call_button(kind, frame)
        elif kind == "hello":
            pass  # hello lặp: bỏ qua
        else:
            await self.error("bad_frame")

    async def _on_binary(self, data: bytes) -> None:
        if not data:
            await self.error("bad_frame")
            return
        kind, payload = data[0], data[1:]
        if kind == T_CALL_AUDIO:  # đường nóng của cuộc gọi: đồng bộ, không khoá, không chờ app
            call = calls.by_device(self.device)
            if call is not None and call.session is self:
                call.from_glasses(payload)
            return
        turn = self._turn
        if kind == T_LIVE_FRAME:
            # Khung live vượt trần/fps do runner bỏ (ocr_live.receive_frames); ngoài live thì bỏ ở đây.
            if self._live_sock is not None and len(payload) <= config.LIVE_MAX_FRAME_BYTES:
                self._live_sock.feed_frame(payload)
        elif kind == T_TURN_IMAGE:
            if turn is None:
                return  # lượt bị từ chối/huỷ: khung đang bay bỏ lặng lẽ, không dội lỗi
            if len(payload) > config.DEVICE_MAX_IMAGE_BYTES:
                await self.error("too_large")
            elif payload:
                image_buffer.put(self.device, turn.id, payload)
                if turn.audit is not None:
                    turn.audit.event("image", bytes=len(payload))
                    turn.audit.save("image.jpg", payload)
                if turn.marks is not None:
                    turn.marks.image(len(payload))
                observers.binary(self.device, data)  # 0x01 + JPEG: đúng ảnh kính gửi lúc bấm nút
        elif kind == T_TURN_AUDIO:
            if turn is None:
                return
            turn.audio_bytes += len(payload)
            if turn.audio_bytes > config.DEVICE_MAX_AUDIO_S * adpcm.BYTE_RATE:
                if turn.audio_bytes - len(payload) <= config.DEVICE_MAX_AUDIO_S * adpcm.BYTE_RATE:
                    await self.error("too_large")  # báo một lần, các khối sau bỏ lặng lẽ
                return
            turn.audio_q.put_nowait(payload)
            if turn.marks is not None:
                turn.marks.audio(len(payload))
        else:
            await self.error("bad_frame")

    # ---------- lượt ----------
    async def _turn_start(self, frame: dict) -> None:
        from handlers.action_flow import device_state

        if self._shut:
            return
        marks = turn_trace.Marks()  # TRƯỚC khi huỷ việc cũ: đây là lúc nhận `turn_start`
        call = calls.by_device(self.device)
        if call is not None and call.state in (call_bridge.RINGING_OUT, call_bridge.ACTIVE):
            return  # đang gọi: nút = cúp (`call_hangup`), không mở lượt lệnh (spec §6)
        self._turn_idle.clear()  # TRƯỚC khi huỷ: việc dựng lại cảnh báo do huỷ OCR sinh ra sẽ chờ lượt này
        self._usage_cut_playing()  # bấm nút giữa lúc kính còn đọc lời đáp trước
        await self._cancel_work("lượt mới", keep_nav=True, keep_questions=True)
        if self._shut:
            self._turn_idle.set()
            return
        # Sau huỷ: chỉ còn nav (OCR live đã dừng) nên `alerting` đúng nghĩa cảnh báo vật cản.
        state = {**device_state(), "alerting": self._nav_suspended or sessions.active(self.device) is not None}
        if not guard.limiters()[0].allow(self.device):
            self._turn_idle.set()
            await self.error("rate_limited")
            return
        turn = _Turn(str(frame.get("turn", "")))
        turn.audit = turn_audit.begin(self.device, turn.id, "ws", device_state=state, fw=self.firmware)
        if turn.audit is not None:
            turn.audit.event("ws_in", frame=frame)
        turn.marks = marks
        turn.glasses["t_press_ms"] = frame.get("t_press_ms")
        if self.firmware:
            turn.glasses["fw"] = self.firmware
        self._turn = turn
        observers.text(self.device, {"t": "turn_start", "turn": turn.id})
        gen = pending_action.generation(self.device)
        turn.task = asyncio.create_task(self._run_turn(turn, state, gen))

    async def _run_turn(self, turn: _Turn, state: dict, gen: int) -> None:
        turn.started = True
        sending = False
        try:
            try:
                result = await turn_v2.run(
                    self.device, turn.id, AUDIO_CONTENT_TYPE, turn.body(), state, gen=gen,
                    on_cancel=lambda: setattr(turn, "cancelled_in_run", True),
                    transport="ws", glasses=turn.glasses,
                )
                reply, released = result.reply, result.released_at
                turn.attempt_id = result.attempt_id
                turn.stt = result.transcript
                if self.debug or self._observed():
                    await self._send_trace(turn, result)
            except Exception:  # noqa: BLE001 - kính luôn phải nghe được gì đó
                logger.exception("v2 session turn %s thất bại", turn.id)
                reply, released = Reply(cues=["system_busy"]), time.monotonic()
            turn.cues = list(reply.cues)
            turn.intent = reply.intent
            sending = True
            await self._send_reply(turn, reply, released)
        except (WebSocketDisconnect, RuntimeError) as exc:
            logger.info("v2 session turn %s: socket đứt (%r)", turn.id, exc)
        except asyncio.CancelledError:
            if turn.audit is not None and not (sending or turn.cancelled_in_run):
                turn.audit.event("cancelled")
            logger.info("v2 session turn %s: bị huỷ (trong run=%s)", turn.id, turn.cancelled_in_run)
            usage_turn.interrupted(turn.attempt_id)  # bị cắt giữa lúc đang gửi lời đáp
            raise
        finally:
            self._log_marks(turn)
            # Task chưa xong ở đây: để vòng sau mới kiểm "kính rảnh" thì tin đang xếp hàng mới được đọc.
            asyncio.get_running_loop().call_soon(self._kick_results)
            if self._turn is turn:  # lượt đã bị lượt mới thay thì `_turn` không còn là nó: để lượt mới tự mở
                self._turn_idle.set()

    def _log_marks(self, turn: _Turn) -> None:
        """Một dòng mỗi lượt, kể cả lượt bị huỷ/đứt giữa chừng (mốc chưa tới ghi `-`)."""
        if turn.marks is None:
            return
        token = device_ctx.turn.set(turn.id)
        try:
            logger.info("%s", turn.marks.line(turn.id, turn.glasses, turn.stt, turn.cues))
        finally:
            device_ctx.turn.reset(token)
        server_ms = turn.marks.record()
        metrics.record_turn({"device": self.device, "turn": turn.id,
                             "t_start": round(turn.marks.start_wall, 3), "server_ms": server_ms})
        if turn.audit is not None:
            turn.audit.event("marks", server_ms=server_ms)
            turn.audit.index({"transport": "ws", "transcript": turn.stt, "intent": turn.intent,
                              "cues": turn.cues, "spoken": turn.spoken})

    async def _send_reply(self, turn: _Turn, reply: Reply, released: float) -> None:
        try:
            async with self._audio_lock:  # không xen audio với lượt/kết quả/outbox khác
                if reply.intent == "message_read" and reply.private_speech:
                    await self._send_sms_reply(turn, reply, released)
                else:
                    await self._send_reply_locked(turn, reply, released)
            if reply.live:
                await self._start_live(reply)
            self.emit_mode()  # device_state có thể đã đổi sau lượt
        except asyncio.CancelledError:
            if turn.audit is not None:
                turn.audit.event("cancelled", where="send")
            raise
        finally:
            self._spoken.pop(turn.id, None)  # bị cắt giữa câu: không giữ chữ lại
            if reply.live:
                sessions.discard(reply.live_token)  # bị huỷ trước khi nhận token live: bỏ luôn (đã claim thì no-op)

    async def _send_sms_reply(self, turn: _Turn, reply: Reply, released: float) -> None:
        """Give each SMS its own playback receipt so an interrupted SMS stays unread."""
        first = True
        try:
            async with contextlib.aclosing(_iter_in_thread(iter(reply.speech))) as lines:
                async for line in lines:
                    part = turn if first else _Turn(f"result-sms-{secrets.token_hex(8)}")
                    first = False
                    private = isinstance(line, messages.SmsUtterance)
                    piece = Reply(speech=[line], intent=reply.intent, lane=reply.lane, private_speech=private)
                    if not private:
                        await self._send_reply_locked(part, piece, released)
                        continue
                    if not await self._send_with_receipt(part, piece, released, line.key):
                        return
        except TimeoutError:
            logger.info("Kính chưa xác nhận phát xong SMS")
        except Exception:  # noqa: BLE001 - provider/TTS errors can contain the SMS
            logger.warning("Không phát được kết quả đọc SMS")

    async def _send_with_receipt(self, turn: _Turn, reply: Reply, released: float,
                                 key: str | None = None) -> bool:
        receipt = self._evloop.create_future()
        self._sms_playback = (turn.id, key, receipt)
        try:
            duration = await self._send_reply_locked(turn, reply, released)
            return bool(duration and await asyncio.wait_for(receipt, duration + config.USAGE_PLAYED_GRACE_S))
        finally:
            self._sms_playback = None

    def _track_playback(self, turn_id: str, duration: float) -> None:
        self._playback_pending[turn_id] = self._evloop.call_later(
            duration + config.USAGE_PLAYED_GRACE_S, self._playback_finished, turn_id,
        )

    def _playback_finished(self, turn_id: str) -> None:
        timer = self._playback_pending.pop(turn_id, None)
        if timer is not None:
            timer.cancel()
            self._evloop.call_soon(self._kick_results)

    async def _send_reply_locked(self, turn: _Turn, reply: Reply, released: float) -> float:
        device_ctx.turn.set(turn.id)  # móc `say` ghi đúng id lượt (cả `result-<id>`)
        request_id = turn_audit.result_request_id(turn.id) if turn.audit is None else None
        cue_ok = self.cue_version >= cues.CUE_VERSION
        has_audio = _audio_expected(reply, cue_ok)
        # `reply` đi NGAY (cue phát từ flash trong lúc TTS dựng mảnh đầu).
        frame = {
            "t": "reply", "turn": turn.id, "cues": reply.cues if cue_ok else [],
            "live": reply.live,
            "audio": {"format": "ima_adpcm;rate=16000;channels=1;block=%d" % adpcm.BLOCK_ALIGN,
                      "sample_rate": adpcm.SAMPLE_RATE, "preroll_s": config.V2_AUDIO_PREROLL_SECONDS}
            if has_audio else None,
            "stt": turn_trace.clip(turn.stt, turn_trace.STT_MAX_BYTES), "intent": reply.intent or "",
        }
        if request_id is not None:
            parent = turn_audit.for_request(request_id)
            if parent is not None and parent.device == self.device:
                turn.audit = parent
        audit = None if reply.private_speech else turn.audit
        sent = bytearray() if audit is not None else None
        say_token = device_ctx.say.set(None) if reply.private_speech else None
        spoken = self._spoken[turn.id] = []
        try:
            if not has_audio and cue_ok and reply.cues:
                self._track_playback(turn.id, 0)
            await self.send_json(frame, tee=not reply.private_speech)
            if audit is not None:
                audit.event("ws_out", frame=frame)
            if turn.marks is not None:
                turn.marks.mark("reply")
            _, body = await self._reply_audio(reply, cue_ok, RESPONSE_FORMAT, released)
            audio_bytes = 0
            if body is not None:
                first = True
                # aclosing: bị huỷ/ngắt giữa câu thì generator được đóng NGAY trong task này, không để GC
                # lên lịch `aclose()` lúc nó còn đang chạy ("asynchronous generator is already running").
                async with contextlib.aclosing(
                    _iter_in_thread(body, getattr(reply.speech, "abort", None))
                ) as chunks:
                    async for chunk in chunks:
                        await self.send_bytes(protocol.audio(chunk), tee=not reply.private_speech)
                        if sent is not None:
                            sent.extend(chunk)
                        audio_bytes += len(chunk)
                        if first:
                            first = False
                            turn.first_chunk_at = time.monotonic()
                            if turn.marks is not None:
                                turn.marks.mark("first_audio")
                            if reply.on_audio_start is not None:
                                reply.on_audio_start(0.0)  # câu đọc lại làn D: bắt đầu đếm cửa sổ huỷ
            self._spoken.pop(turn.id, None)
            duration = audio_bytes * 2 / adpcm.SAMPLE_RATE  # IMA ADPCM 4 bit mono
            if duration:
                self._track_playback(turn.id, duration)
            frame = {"t": "reply_end", "turn": turn.id,
                     "text": turn_trace.clip(" ".join(spoken), turn_trace.TEXT_MAX_BYTES)}
            await self.send_json(frame, tee=not reply.private_speech)
            if audit is not None:
                audit.event("ws_out", frame=frame)
            if turn.marks is not None:
                turn.marks.mark("reply_end")
        finally:
            if say_token is not None:
                device_ctx.say.reset(say_token)
            if audit is not None:
                turn.spoken = " ".join(spoken)
                if request_id is None:
                    audit.event("spoken", text=turn.spoken)
                    filename = "reply.wav"
                else:
                    audit.event("result_spoken", request_id=request_id, turn=turn.id, text=turn.spoken)
                    filename = f"result-{turn_audit.safe_component(request_id)}.wav"
                # Chỉ audio đã qua send_bytes mới có trong hồ sơ, kể cả khi lượt mới cắt lời.
                if sent:
                    audit.save_adpcm(filename, sent, append=request_id is not None)
        if turn.attempt_id is not None:
            usage_turn.audio_sent(turn.attempt_id, turn.first_chunk_at, duration)
            self._usage_playing[turn.id] = turn
        return duration

    # ---------- kết quả hành động do server chủ động đẩy ----------
    def _enqueue_result(self, request_id: str, text: str) -> None:
        """Chạy trên event loop (gọi từ thread nền qua `push_result`)."""
        if self._shut:
            return
        self._results.append((request_id, text))
        self._kick_results()

    def _in_call(self) -> bool:
        call = calls.by_device(self.device)
        return call is not None and call.session is self and call.state == call_bridge.ACTIVE

    def _message_idle(self) -> bool:
        """Kính rảnh để đọc tin tới: không có lượt đang chạy (từ lúc bấm nút tới hết câu trả lời), không OCR live,
        không cuộc gọi (kể cả đang chuông). Tin tới lúc bận chờ ở `_messages`, đọc ngay khi hết bận."""
        turn = self._turn
        if turn is not None and turn.task is not None and not turn.task.done():
            return False
        live = self._live_session
        if live is not None and live.mode == "ocr" and not live.closed.is_set():
            return False
        call = calls.by_device(self.device)
        return call is None or call.state == call_bridge.ENDED

    def enqueue_message(self, message_id: str, name: str, text: str) -> None:
        """Tin nhắn của người thân (callback AB hoặc `unread` lúc vào phiên). Chạy trên event loop."""
        if self._shut or messages.was_spoken(message_id) or any(m[0] == message_id for m in self._messages):
            return
        self._messages.append((message_id, name, text))
        self._kick_results()

    def _fetch_unread(self) -> None:
        """Vừa vào phiên: lấy tin chưa đọc ở AB (callback có thể đã bị bỏ sau 8 lần thử) và xếp hàng như tin tới."""
        if not self.per_device:
            return
        self._unread_task = asyncio.get_running_loop().create_task(self._load_unread())

    async def _load_unread(self) -> None:
        from services import visioncare_client

        device_ctx.current.set(self.device)  # AB suy chủ kính từ glasses_device_id; không có user chung cho cả server
        try:
            unread = await asyncio.to_thread(visioncare_client.messages_unread)
        except Exception:  # noqa: BLE001 - AB tạm lỗi: tin vẫn chưa đọc, lần vào phiên sau lấy lại
            logger.warning("v2 session %s: không lấy được tin chưa đọc", self.session_id)
            return
        for item in unread:
            if item.get("message_id") and item.get("text"):
                self.enqueue_message(str(item["message_id"]), str(item.get("from_display_name") or ""),
                                     str(item["text"]))

    def receive_phone_event(self, event: dict) -> None:
        """Queue names privately and give calls priority over messages."""
        kind = event["type"]
        if kind == "call_ended":
            if self._sim_call_timer is not None:
                self._sim_call_timer.cancel()
            self._sim_call = False
            self._phone_events = collections.deque(
                ((stamp, item) for stamp, item in self._phone_events if item["type"] != "call_incoming"),
                maxlen=self._phone_events.maxlen,
            )
            self._kick_results()
            return
        if kind == "call_incoming":
            if self._sim_call:
                return
            self._sim_call = True
            self._sim_call_timer = self._evloop.call_later(_SIM_CALL_MAX_S, self.receive_phone_event, {"type": "call_ended"})
        elif config.MSG_ANNOUNCE not in ("name", "full"):
            return
        else:
            now = time.monotonic()
            self._phone_seen = {key: stamp for key, stamp in self._phone_seen.items()
                                if now - stamp < phone_events.WINDOW_S}
            key = (kind, event.get("app"), event["sender"], event.get("number_tail"))
            if key in self._phone_seen:
                return
            self._phone_seen[key] = now
            if len(self._phone_seen) > 128:
                self._phone_seen.pop(next(iter(self._phone_seen)))
        entry = (time.monotonic(), event)
        if kind in ("call_incoming", "app_call_incoming"):
            self._phone_events.appendleft(entry)
        else:
            self._phone_events.append(entry)
        self._kick_results()

    def _announcement_ready(self) -> bool:
        now = time.monotonic()
        while self._phone_events:
            stamp, event = self._phone_events[0]
            if event["type"] not in ("call_incoming", "app_call_incoming") or now - stamp < phone_events.WINDOW_S:
                break
            self._phone_events.popleft()
        if (not self._phone_events or not self._turn_idle.is_set() or not self._message_idle()
                or self._playback_pending or self._status_tasks or self._hazard_timer is not None):
            return False
        event = self._phone_events[0][1]
        if event["type"] == "call_incoming":
            return True
        if self._sim_call:
            return False
        if event["type"] == "app_call_incoming":
            return True
        return not self._nav_suspended and self._app_call_timer is None

    def _end_app_call_window(self) -> None:
        self._app_call_timer = None
        self._kick_results()

    async def _read_announcement(self, event: dict) -> None:
        from handlers.phone import handle_message_read_sim

        kind = event["type"]
        is_message = kind in ("sms_received", "app_message_received")
        read_full = is_message and config.MSG_ANNOUNCE == "full"
        text = phone_events.announcement(event)
        if is_message and not read_full:
            text += " Nói đọc tin nhắn để nghe."
        async with self._audio_lock:
            async def say(line, key=None):
                turn = _Turn(f"result-phone-{secrets.token_hex(8)}")
                reply = Reply(speech=[line], intent="result", lane="D", private_speech=True)
                return await self._send_with_receipt(turn, reply, time.monotonic(), key)

            try:
                if not await say(text) or not read_full:
                    return
                lines = handle_message_read_sim(
                    None, "", app=event.get("app"), sender=event["sender"], number_tail=event.get("number_tail"),
                )
                async with contextlib.aclosing(_iter_in_thread(lines)) as stream:
                    async for line in stream:
                        if (self._sim_call or self._hazard_timer is not None or
                                (self._phone_events and self._phone_events[0][1]["type"] == "app_call_incoming")):
                            return
                        key = line.key if isinstance(line, messages.SmsUtterance) else None
                        if not await say(line, key):
                            return
            except TimeoutError:
                logger.info("Kính chưa xác nhận phát xong thông báo điện thoại")
            except Exception:  # noqa: BLE001 - TTS errors can contain private speech
                logger.warning("Không phát được thông báo điện thoại")

    def _kick_results(self) -> None:
        """Bắt đầu đọc hàng đợi câu kết quả/tin nhắn — trừ khi đang trong cuộc gọi (không chen vào kênh 0x02)."""
        if self._shut or self._in_call():
            return
        if not self._results and not (self._messages and self._message_idle()) and not self._announcement_ready():
            return
        if self._result_task is None or self._result_task.done():
            self._result_task = asyncio.create_task(self._drain_results())

    async def _drain_results(self) -> None:
        device_ctx.current.set(self.device)
        device_ctx.per_device.set(self.per_device)
        # Task này sinh từ thread Timer/làn D (context trống hoặc của phiên cũ): đặt lại móc `say` của phiên NÀY.
        device_ctx.say.set(self._say_hook)
        while not self._in_call():
            msg = None
            if self._results:
                request_id, text = self._results.popleft()
            elif self._announcement_ready():
                item = self._phone_events.popleft()
                event = item[1]
                if event["type"] == "app_call_incoming":
                    if self._app_call_timer is not None:
                        self._app_call_timer.cancel()
                    self._app_call_timer = self._evloop.call_later(phone_events.WINDOW_S, self._end_app_call_window)
                try:
                    await self._read_announcement(event)
                except asyncio.CancelledError:
                    if not self._shut and (event["type"] != "call_incoming" or self._sim_call):
                        self._phone_events.appendleft(item)
                    raise
                continue
            elif self._messages and self._message_idle():
                msg = self._messages.popleft()
                if not messages.mark_spoken(msg[0]):
                    continue  # đã đọc bằng "đọc tin nhắn" rồi
                request_id, text = f"msg-{msg[0]}", messages.speech(msg[1], msg[2])
            else:
                break
            try:
                await self._send_reply(_Turn(f"result-{request_id}"), Reply(speech=[text], intent="result", lane="D"),
                                       time.monotonic())  # _send_reply đã phát khung mode sau khi đọc
            except (WebSocketDisconnect, RuntimeError) as exc:
                logger.info("v2 session %s: socket đứt khi đọc kết quả (%r)", self.session_id, exc)
                return
            except asyncio.CancelledError:  # bấm nút giữa chừng: tin chưa nghe trọn thì trả về hàng đợi
                if msg is not None:
                    messages.unmark_spoken(msg[0])
                    self._messages.appendleft(msg)
                raise
            if msg is not None:
                # Đã đọc xong: báo AB đánh dấu đã đọc, ở nền (lỗi thì thôi: AB giữ chưa đọc, lần sau đọc lại).
                from handlers import phone as phone_handlers

                # `run_in_executor` KHÔNG chép contextvars: chép tay để `mark_read` mang đúng kính của phiên này
                # (AB suy chủ tin từ glasses_device_id; thiếu là rơi về VISIONCARE_DEVICE_ID mặc định -> 404).
                self._evloop.run_in_executor(None, contextvars.copy_context().run, phone_handlers.mark_read, msg[0])

    async def navigation_alert(self, state: str, navigation_id: str | None) -> str | None:
        from handlers.navigation import ALERT_ENABLED, ALERT_UNAVAILABLE
        from live import hazard

        if state == "stopped":
            if self._nav_alert_owner is not None and (not navigation_id or self._nav_alert_owner == navigation_id):
                self.drop_suspended_nav()
                usage_sessions.close_kind(self.device, "alert_mode", "user_off")
                sessions.close_device(self.device, "nav")
            elif self._nav_alert_owner is None:
                self._nav_alert_epoch += 1  # invalidate an automatic start still loading its detector
            return None
        if self._shut or not navigation_id:
            return ALERT_UNAVAILABLE
        live = sessions.active(self.device)
        if self._nav_suspended or (live is not None and live.mode == "nav"):
            if self._nav_alert_owner is not None:
                self._nav_alert_owner = navigation_id
            return None
        if self._in_call():
            return ALERT_UNAVAILABLE

        self._nav_alert_epoch += 1
        epoch = self._nav_alert_epoch
        try:
            detector = await asyncio.to_thread(hazard.detector)
        except Exception:
            logger.warning("Không nạp được bộ phát hiện vật cản")
            return ALERT_UNAVAILABLE
        if detector is None or self._shut or self._in_call() or epoch != self._nav_alert_epoch:
            return ALERT_UNAVAILABLE
        live = sessions.active(self.device)
        if live is not None and live.mode == "nav":
            return None
        pending = sessions.create(self.device, "nav")
        if not await self._start_live(Reply(live="nav", live_token=pending.token)):
            return ALERT_UNAVAILABLE
        self._nav_alert_owner = navigation_id
        return ALERT_ENABLED

    async def _start_live(self, reply: Reply) -> bool:
        was_nav = (self._live_session is not None and self._live_session.mode == "nav"
                   and not self._live_session.closed.is_set())
        old = self._stop_live()  # live mới thay live cũ (vd. nav còn chạy từ lượt trước)
        if old:
            await asyncio.gather(*old, return_exceptions=True)
        live = sessions.claim(reply.live_token or "")
        if live is None:
            logger.warning("v2 session %s: token live hết hạn", self.session_id)
            return False
        if live.mode == "nav":
            if reply.intent == "alert_on":
                self.drop_suspended_nav()
            self._nav_suspended = False
        elif was_nav:
            # OCR live thay nav live (kính chỉ có một phiên live): nav phải được dựng lại khi OCR xong,
            # nếu không cảnh báo vật cản tắt âm thầm giữa đường trong khi người dùng tin là còn bật.
            self._nav_suspended = True
            self._announce(NAV_PAUSED)  # tạo task TRƯỚC `_launch_live`: tới khoá audio trước câu đọc chữ
        self._launch_live(live)
        return True

    async def _send_live_text(self, data: str) -> None:
        if '"hazard"' in data and json.loads(data).get("t") == "hazard":
            from lanes.nav_live import HAZARD_QUIET_S

            if self._hazard_timer is not None:
                self._hazard_timer.cancel()
            self._hazard_timer = self._evloop.call_later(HAZARD_QUIET_S, self._end_hazard_window)
        await self.send_text(data)

    def _end_hazard_window(self) -> None:
        self._hazard_timer = None
        self._kick_results()

    def _launch_live(self, live) -> None:
        from lanes import nav_live, ocr_live

        sock = LiveSocket(self._send_live_text, self.send_bytes, speak_cues=self.cue_version < cues.CUE_VERSION,
                          audio_lock=self._audio_lock, debug=self.emit_debug, latest_only=live.mode == "nav")
        runner = ocr_live.run if live.mode == "ocr" else nav_live.run
        if live.mode == "nav":  # bật lại / dựng lại sau OCR live: vẫn cùng phiên chế độ cảnh báo
            usage_sessions.open_session("alert_mode", self.device)
        self._live_session, self._live_sock = live, sock
        # Chạy ở task riêng để vòng nhận (và turn_start/cancel) không bị chặn; task
        # `_run_turn` kết thúc ngay sau đây nên không tự huỷ chính live của mình.
        self._live_task = asyncio.create_task(self._run_live(runner, sock, live))
        self.emit_mode()

    async def _run_live(self, runner, sock: LiveSocket, live) -> None:
        try:
            await runner(sock, live)
        finally:
            self.emit_mode()  # live kết thúc (runner đã nhả phiên)
            asyncio.get_running_loop().call_soon(self._kick_results)  # tin nhắn xếp hàng trong lúc OCR live
            if live.mode == "ocr" and self._nav_suspended and not self._shut and not self._in_call():
                self._resume_task = asyncio.get_running_loop().create_task(self._resume_nav(live))

    async def _resume_nav(self, ended) -> None:
        """Dựng lại nav live sau OCR live (I5). Bỏ qua nếu giữa chừng đã có live khác thay vào."""
        if not self._turn_idle.is_set():  # OCR bị lượt mới huỷ: đợi lượt đó xong rồi mới quyết định (có thể là "tắt cảnh báo")
            try:
                await asyncio.wait_for(self._turn_idle.wait(), RESUME_WAIT_S)
            except asyncio.TimeoutError:
                pass
        if self._shut or not self._nav_suspended or self._in_call():
            return  # đang gọi: để `_nav_suspended` nguyên, bật lại khi cúp (`_on_call_state`)
        if self._live_session is not None and self._live_session is not ended:
            return
        self._nav_suspended = False
        live = sessions.claim(sessions.create(self.device, "nav").token)
        if live is None:
            return
        logger.info("v2 session %s: OCR live xong, dựng lại nav live (cảnh báo vật cản)", self.session_id)
        self._announce(NAV_RESUMED)
        self._launch_live(live)


async def _iter_in_thread(body, abort: Callable[[], None] | None = None):
    """Iterator đồng bộ (TTS+ADPCM) -> async iterator; thread tự đóng generator khi bị huỷ.

    Đóng generator từ thread khác khi nó đang chạy sẽ ném ValueError, nên chỉ chính
    thread đọc mới được đóng nó (trong `finally`). Thread đọc có thể đang chặn chờ
    mảnh text kế của Gemma; `abort` (= `SyncIter.abort` của `reply.speech`) huỷ bước
    đó để nó thoát ngay khi kính ngắt (<= 0,5 s) thay vì chờ Gemma.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()
    done = object()

    def worker() -> None:
        try:
            for chunk in body:
                if stop.is_set():
                    break
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        except BaseException as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            close = getattr(body, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
            loop.call_soon_threadsafe(queue.put_nowait, done)

    device_ctx.run_in_thread(worker, name="ws-reply")
    finished = False
    try:
        while True:
            item = await queue.get()
            if item is done:
                finished = True
                return
            if isinstance(item, BaseException):
                finished = True
                raise item
            yield item
    finally:
        stop.set()
        if not finished and abort is not None:
            abort()


def push_result(device: str, text: str, request_id: str = "") -> bool:
    """Đọc kết quả hành động làn D cho kính đang có phiên WS (gọi từ thread nền). False = không có phiên.

    Khung đi xuống như một lượt: `reply` (turn = `result-<request_id>`) + 0x02 + `reply_end`, xếp hàng sau
    lượt đang phát. Kính qua POST (`/v2/turn`, `/process`) không có phiên nên giữ nguyên hành vi cũ.
    """
    session = _registry.get(device)
    if session is None or session._shut or not text.strip():
        return False
    request_id = request_id or secrets.token_hex(4)
    audit = turn_audit.current()
    if audit is not None and audit.device == device:
        # Lỗi kết nối có thể được đọc khi AB chưa trả mã; nối luôn mã WS vừa sinh với lượt gốc.
        parent_id = turn_audit.result_request_id(f"result-{request_id}") or request_id
        if turn_audit.for_request(parent_id) is None:
            turn_audit.link_request(request_id, audit)
    session._evloop.call_soon_threadsafe(session._enqueue_result, request_id, text.strip())
    return True


def sessions_watched(watch: str) -> "list[DeviceSession]":
    """Phiên kính đang mở mà người xem khoá `watch` (id kính hoặc `*`) nhìn thấy."""
    return [s for d, s in _registry.items() if not s._shut and (watch == ANY_DEVICE or watch == d)]


def session_for(device: str) -> "DeviceSession | None":
    session = _registry.get(device)
    return None if session is None or session._shut else session


def _on_call_created(call) -> None:
    """`calls.create` (có thể từ thread nền): gắn cuộc gọi vào phiên WS của kính, trên event loop của phiên."""
    session = session_for(call.device)
    if session is not None:
        call.loop = session._evloop  # để hangup_threadsafe/discard từ thread nền luôn đi qua loop của phiên
        session._evloop.call_soon_threadsafe(session._attach_call, call)


calls.attach_hook = _on_call_created


async def serve(ws: WebSocket, reply_audio: ReplyAudio) -> None:
    await DeviceSession(ws, reply_audio).run()
