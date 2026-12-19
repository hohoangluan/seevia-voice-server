"""Một lượt `/v2/turn`: audio chunked -> partial -> đoán sớm/prewarm -> final -> router.

Đường chờ sau khi nhả nút chỉ còn:
    giải lại phần đuôi (0 ms nếu partial cuối đã thấy hết audio)
  + Clef cuối (0 ms nếu đã chạy trên partial trùng bản ghi cuối)
  + phần của làn (đã được prewarm / chạy song song với Clef).

VAD (Task 2b, pipeline/vad.py): khi VAD báo hết câu mà nút còn giữ thì "chốt sớm" —
giải đoạn có tiếng + intent + chạy trước làn A/D ngay lúc đó; nhả nút mà không có
tiếng mới thì dùng thẳng kết quả (bỏ final_stt + intent khỏi đường chờ). Cả lượt
không có tiếng -> `no_speech` ngay, không giải, không gọi Gemma.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import config
from handlers.chat import clock_answer
from lanes import general, phone
from pipeline import conversation, device_ctx, final_router, metrics, pending_action, stt, stt_filter, turn_audit, usage_turn, vad
from pipeline.final_router import Speculation, TurnContext
from pipeline.intent_early import Decision
from pipeline.image_buffer import image_buffer
from pipeline.intent_early import EarlyIntent, LANE, is_location_question, is_ride_request, is_scene_request, keyword_rule
from pipeline.prewarm import Prewarmer
from pipeline.reply import Reply
from pipeline.stt_stream import StreamingTranscriber
from live.session import sessions
from services import llm_usage, phone_contacts

logger = logging.getLogger("blind_assist")
_STOPPABLE_MODES = ("music_playing", "navigating", "walking_navigation", "alerting")


@dataclass
class TurnResult:
    reply: Reply
    transcript: str = ""
    released_at: float = 0.0  # mốc nhả nút (body đóng)
    timings: dict = field(default_factory=dict)
    source: str = ""  # nguồn quyết định ý định (khung debug `trace`)
    confidence: float | None = None  # None: không có bộ phân loại chấm (luật từ khoá / không tiếng)
    attempt_id: str | None = None  # lượt thống kê (pipeline/usage_turn.py); None = không đo


def _button_stop(device_state: dict, glasses: dict | None, audio_s: float) -> bool:
    """Chỉ nhả nút nhanh mới có thể là lệnh dừng hoạt động đang chạy."""
    if not any(device_state.get(key) for key in _STOPPABLE_MODES):
        return False
    press = glasses.get("t_press_ms") if glasses else None
    release = glasses.get("t_release_ms") if glasses else None
    held_ms = audio_s * 1000
    if type(press) is int and type(release) is int and 0 <= press <= release:
        held_ms = release - press
    return held_ms < config.BUTTON_STOP_MAX_MS


def _bypass(device: str, device_state: dict) -> Reply | None:
    """Nhả nút nhanh, không nói gì khi đang phát nhạc / dẫn đường / cảnh báo -> dừng.

    Chỉ áp cho lượt KHÔNG có lời (no_speech). Lượt có lời đi qua bộ phân loại như thường — nó đã biết
    `music_playing`/`navigating` — nên "tăng âm lượng" lúc đang nghe nhạc là music_volume chứ không phải
    dừng nhạc, và câu hỏi chat lúc đang dẫn đường không tắt chỉ đường. Nút bấm dừng việc đang chạy theo
    thứ tự ở dưới. Lệnh nói dừng đi đường đóng cả dẫn đường lẫn cảnh báo qua router.
    """
    from lanes.phone import speech

    if device_state.get("walking_navigation"):
        return Reply(speech=speech("nav_stop", "", {}), intent="nav_stop", lane="D")
    if device_state.get("music_playing"):
        return Reply(speech=speech("music_stop", "", {}), intent="music_stop", lane="D")
    if device_state.get("navigating"):
        return Reply(speech=speech("nav_stop", "", {}), intent="nav_stop", lane="D")
    if device_state.get("alerting"):
        # Chỉ bật "tránh vật cản" (không dẫn đường): bấm không nói = tắt cảnh báo. Trước đây ra `no_speech` và không có
        # cách tắt nhanh nào (kính thật 09/12).
        from pipeline.final_router import alert_off_now

        return alert_off_now(device)
    return None


@dataclass
class _EarlyFinal:
    """Kết quả chốt sớm trên đoạn có tiếng `key` (xem transcriber.span_key())."""
    task: asyncio.Task | None = None
    key: object = None
    text: str = ""
    decision: Decision | None = None


async def _early_final(ctx: TurnContext, transcriber: StreamingTranscriber, early: EarlyIntent,
                       ef: _EarlyFinal) -> None:
    text = await transcriber.final_async()
    key = transcriber.final_key
    ef.key, ef.text, ef.decision = key, text, None
    if not text.strip():
        return
    _speculate(ctx, early, text)
    decision = await _decide(ctx, early, text)
    if transcriber.span_key() != key:  # tiếng mới chen vào lúc đang chốt: bỏ
        ef.key = None
        _discard_speculation(ctx)
        return
    ef.decision = decision


def _discard_speculation(ctx: TurnContext) -> None:
    ctx.cancel_speculation()
    ctx.spec_answer = ctx.spec_params = None


async def _partial_loop(transcriber: StreamingTranscriber, early: EarlyIntent, stop: asyncio.Event,
                        ctx: TurnContext | None = None, ef: _EarlyFinal | None = None,
                        audit: turn_audit.Audit | None = None) -> None:
    text = ""
    loop = asyncio.get_running_loop()
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), config.STT_PARTIAL_INTERVAL_S)
            return
        except asyncio.TimeoutError:
            pass
        if transcriber.has_new_audio():
            partial = await transcriber.partial_async()
            if audit is not None and partial != text:
                audit.event("partial", text=partial)
            text = partial
        if text and not (ctx and ctx.sim_ringing and ctx.sim_ringing() and phone.ringing_intent(text)):
            early.on_partial(text)
        if (ef is not None and ctx is not None and transcriber.speech_ended
                and (ef.task is None or ef.task.done()) and ef.key != transcriber.span_key()):
            ef.task = loop.create_task(_early_final(ctx, transcriber, early, ef))


async def _decide(ctx: TurnContext, early: EarlyIntent, text: str) -> Decision:
    ringing = phone.ringing_intent(text) if ctx.sim_ringing and ctx.sim_ringing() else None
    if ringing:
        return Decision(ringing, source="sim-ringing")
    book = phone_contacts.cached(ctx.device)
    local = phone.local_contact_intent(text, book) if book is not None else None
    if local:
        return Decision(local, source="phone-book")
    if phone.has_contact_question(ctx.device) and not keyword_rule(text) and not phone.explicit_contact_intent(text):
        return Decision("chat", source="contact-reply")
    early.allow_short_reply = (
        phone.has_pending(ctx.device) or phone.is_bare_reply(text) or final_router.answers_alert_choice(ctx)
    )
    return await early.decide(text)


def _speculate(ctx: TurnContext, early: EarlyIntent, text: str) -> None:
    """Sau bản ghi cuối, trong lúc chờ Clef: chạy trước phần KHÔNG có tác dụng phụ."""
    if ((ctx.sim_ringing and ctx.sim_ringing() and phone.ringing_intent(text))
            or is_location_question(text) or is_ride_request(text) or clock_answer(text)):
        return
    # Bản ghi cuối đã đủ câu yêu cầu tả cảnh. Không dùng dự đoán cũ từ câu chưa đủ.
    guess = ("space", "read") if is_scene_request(text) else early.guess or keyword_rule(text)
    if not config.SPECULATIVE_FINAL or guess is None:
        return
    intent, mode = guess
    if intent == "find":
        return
    if (intent == "chat" and config.ASK_WEB_TOOL) or (intent == "hazard" and ctx.device_state.get("alerting")):
        return  # lượt thật mới có tool tra cứu hoặc ảnh mới nhất của phiên nav
    loop = asyncio.get_running_loop()
    if LANE.get(intent) == "A" and not (intent == "ocr" and mode == "reread"):
        entry = None
        if intent in general.VISION_INTENTS:
            entry = image_buffer.get(ctx.device, ctx.turn_id)
            if entry is None or not entry.prepared():
                return
        ctx.spec_history = final_router.answer_history(ctx, intent, text, 0.0)
        pieces = (general.answer_frame(entry, intent, text, ctx.spec_history) if entry is not None
                  else general.answer(intent, text, None, history=ctx.spec_history))
        ctx.spec_answer = Speculation((intent, text), pieces, source=entry)
    elif intent in phone.SLOT:
        ctx.spec_params = ((intent, text), loop.create_task(phone.extract(intent, text)))


async def run(
    device: str, turn_id: str, content_type: str | None, body: AsyncIterator[bytes],
    device_state: dict, gen: int | None = None, on_cancel: Callable[[], None] | None = None,
    transport: str = "post", glasses: dict | None = None,
    single_shot: bool = False, sim_ringing: Callable[[], bool] | None = None,
) -> TurnResult:
    """`glasses`: dict mốc kính (t_press_ms/t_release_ms) do phiên điền; đọc lúc ghi metrics."""
    device_ctx.turn.set(turn_id)  # mọi log của lượt (kể cả thread nền copy context) mang turn id
    # WS đã mở hồ sơ khi nhận turn_start. Mỗi request HTTP là một lượt riêng, kể cả khi thiếu mã.
    audit = turn_audit.find(device, turn_id) if transport == "ws" else None
    audit = audit or turn_audit.begin(device, turn_id, transport, device_state=device_state)
    turn_audit.bound.set(audit)  # cùng ngữ cảnh với turn id, cả lúc transport kéo audio sau run
    if audit is not None and not audit.has("image.jpg"):
        entry = image_buffer.get(device, turn_id)
        if entry is not None:
            audit.save("image.jpg", entry.jpeg)
    llm_usage.start_turn()  # sổ token: prewarm/speculation chạy trước khi lượt có attempt_id
    started = time.monotonic()
    loop = asyncio.get_running_loop()

    prewarmer = Prewarmer(device, turn_id)
    # Mỗi lượt có ORT session Silero riêng. Nạp model ở worker để nhiều
    # kính bấm cùng lúc không giữ vòng nhận WS và trì hoãn khung cảnh báo.
    segmenter = await asyncio.to_thread(vad.Segmenter) if vad.available() else None
    if transport == "ws":
        phone_contacts.prefetch(device)
    book_snapshot = phone_contacts.cached(device)
    if transport == "ws" or book_snapshot is not None:
        stt.set_user_hotwords(tuple(book_snapshot or ()))
    transcriber = StreamingTranscriber(content_type, segmenter, device_state=device_state)

    def on_guess(intent: str, mode: str, source: str) -> None:
        if audit is not None:
            audit.event("early_guess", intent=intent, mode=mode)
        prewarmer.on_guess(intent, mode, source)

    early = EarlyIntent(device_state, on_guess=on_guess)
    stop = asyncio.Event()
    ctx = TurnContext(device, turn_id, prewarmer, loop)
    # `/process` (firmware cũ): toàn bộ lượt trong một request HTTP, không mở live.
    book = conversation.ledger(device)
    ctx.context_turns = book.turns()
    ctx.single_shot = single_shot
    ctx.transport = transport
    ctx.sim_ringing = sim_ringing
    ctx.device_state = device_state or {}
    prewarmer.live_ok = not single_shot
    ctx.gen = pending_action.generation(device) if gen is None else gen
    ef = _EarlyFinal() if segmenter is not None and config.VAD_EARLY_FINAL else None
    partials = loop.create_task(_partial_loop(transcriber, early, stop, ctx, ef, audit))
    text = ""
    failure = None
    attempt_id: str | None = None
    decision: Decision | None = None

    try:
        async for chunk in body:
            transcriber.feed(chunk)
        released = time.monotonic()
        stop.set()
        await partials

        # Bấm nút 3 lần (live/sos_taps.py): không chờ STT hay bộ phân loại.
        sos = (glasses or {}).get("sos")
        if sos == "now" and ef is not None and ef.task is not None:
            ef.task.cancel()

        ring_text_ready = (
            sim_ringing is not None and sim_ringing() and ef is not None
            and ef.key == transcriber.span_key() and phone.ringing_intent(ef.text)
        )
        if ring_text_ready and ef.task is not None and not ef.task.done():
            ef.task.cancel()  # có bản STT rồi, không đợi Decision đang gọi dở
        elif ef is not None and ef.task is not None and sos != "now":
            try:
                await ef.task  # chốt sớm đang dở thì chờ nốt, rẻ hơn làm lại
            except Exception:
                logger.exception("v2 turn %s: chốt sớm lỗi, làm lại", turn_id)
                ef.key = None

        button_stop = _button_stop(device_state, glasses, transcriber.seconds)
        level = transcriber.level_dbfs()
        if audit is not None:
            audit.event("vad", span=transcriber.span_key() if segmenter is not None else None, level_dbfs=level)

        if sos == "now":
            text, decision = "", Decision("emergency_call", source="button")
            t_final = t_intent = time.monotonic()
        elif not transcriber.has_speech:
            # VAD không thấy tiếng. Im thật -> no_speech ngay; có âm (VAD bỏ sót lời méo qua loa/mic) -> giải cả đoạn,
            # chỉ nhận khi đủ tin cậy. Nhả nút nhanh để dừng thì không đoán chữ từ ồn.
            text = ""
            if config.STT_VAD_FALLBACK and segmenter is not None and not button_stop:
                text = await asyncio.to_thread(transcriber.fallback)
                # Khi giữ nút lâu trong lúc đang chạy chế độ, chỉ nhận lệnh có mẫu
                # rõ hoặc lời đáp đang chờ nếu VAD không xác nhận có tiếng nói.
                if (text and any(device_state.get(key) for key in _STOPPABLE_MODES)
                        and not (keyword_rule(text) or is_location_question(text) or clock_answer(text)
                                 or phone.has_pending(device) or phone.has_contact_question(device)
                                 or final_router.answers_alert_choice(ctx)
                                 or sim_ringing and sim_ringing() and phone.ringing_intent(text))):
                    text = ""
                if transcriber.fallback_info is not None:
                    heard, mean_lp, _ = transcriber.fallback_info
                    ok = bool(text)
                    if audit is not None:
                        audit.event("stt_fallback", text=heard, mean_log_prob=mean_lp, accepted=ok)
                    logger.info("v2 turn %s: VAD báo im, giải cả đoạn -> '%s' (log-prob TB %s) %s", turn_id, heard,
                                "-" if mean_lp is None else f"{mean_lp:.2f}", "nhận" if ok else "bỏ")
            t_final = time.monotonic()
            decision = await _decide(ctx, early, text) if text else Decision("", source="no_speech")
            t_intent = time.monotonic()
        elif ring_text_ready:
            text = ef.text
            decision = await _decide(ctx, early, text)
            t_final = t_intent = time.monotonic()
        elif ef is not None and ef.decision is not None and ef.key == transcriber.span_key() \
                and not stt_filter.is_noise(ef.text):
            text, decision = ef.text, ef.decision  # không có tiếng mới từ lúc chốt sớm
            ringing = phone.ringing_intent(text)
            if ringing and (decision.source == "sim-ringing" or ctx.sim_ringing and ctx.sim_ringing()):
                decision = await _decide(ctx, early, text)
            t_final = t_intent = time.monotonic()
            logger.info("v2 turn %s: dùng bản chốt sớm", turn_id)
        else:
            if ef is not None:
                _discard_speculation(ctx)
            text = await transcriber.final_async()
            t_final = time.monotonic()
            if stt_filter.is_noise(text):
                # "Đây"/"Đấy" bịa từ tạp âm: không cho vào bộ phân loại (từng ra music_play -> "Mở nhạc phải không?").
                logger.info("v2 turn %s: bỏ chữ STT không có nội dung '%s'", turn_id, text)
                if audit is not None:
                    audit.event("stt_filtered", text=text)
                text, decision = "", Decision("", source="no_speech")
            else:
                _speculate(ctx, early, text)
                decision = await _decide(ctx, early, text)
            t_intent = time.monotonic()

        if audit is not None:
            audit.event("stt_final", text=text)
        reply = None
        if sos == "silent" and decision.source == "no_speech":
            sos, decision = "now", Decision("emergency_call", source="button")
        elif sos == "silent":
            glasses.pop("sos", None)  # lượt này có lời: không còn là khẩn cấp
        elif sos == "cancelled" and decision.source == "no_speech":
            # Lần bấm này vừa huỷ cuộc gọi khẩn cấp: nói rõ, không dùng nó để dừng thêm việc khác.
            reply = Reply(speech=[final_router.EMERGENCY_CANCELLED], intent="chat", lane="A", counted=False)
        if reply is None and sos != "now" and button_stop and not transcriber.rejected_audio and not text.strip():
            reply = _bypass(device, device_state)
            if reply is not None:
                decision = Decision(reply.intent, source="bypass")
                logger.info("v2 turn %s: bấm nút không lời -> %s", turn_id, reply.intent)
        if audit is not None:
            audit.event("decision", intent=decision.intent, lane=decision.lane, mode=decision.ocr_mode,
                        source=decision.source, backend=decision.backend, confidence=decision.confidence,
                        needs_web=decision.needs_web, followup=decision.followup)
        attempt_id = usage_turn.begin(
            device, released, transport=transport, glasses=glasses, has_speech=transcriber.has_speech,
        )
        llm_usage.bind_attempt(attempt_id)
        ctx.capture = conversation.Capture(book, text)
        ctx.song_confidence = getattr(transcriber, "song_confidence", None)
        ctx.span_confidence = getattr(transcriber, "span_confidence", None)
        if reply is None:
            token = conversation.current_capture.set(ctx.capture)
            try:
                if sos == "now":
                    logger.info("v2 turn %s: bấm nút 3 lần -> gọi người thân khẩn cấp", turn_id)
                    reply = await final_router.emergency_by_button(ctx)
                else:
                    reply = await final_router.route(ctx, decision, text)
            finally:
                conversation.current_capture.reset(token)
        t_route = time.monotonic()
        ctx.cancel_speculation()  # phần chạy trước mà router không dùng tới
    except BaseException as exc:
        cancelled = isinstance(exc, asyncio.CancelledError)
        failure = "cancelled" if cancelled else "error"
        if audit is not None:
            audit.event(failure, **({} if cancelled else {"type": type(exc).__name__, "message": str(exc)}))
        if cancelled:
            if on_cancel is not None:
                on_cancel()  # phiên WS biết lượt này bị huỷ giữa chừng (lượt mới/cancel/ngắt)
            if ctx.capture is not None:
                ctx.capture.cancel_open_action()
        # Bị lượt mới/huỷ cắt trước khi có lời đáp, hoặc lỗi: lượt mở theo intent đã đoán rồi chốt.
        usage_turn.aborted(attempt_id, decision.intent if decision is not None else "",
                           cancelled=cancelled)
        llm_usage.bind_attempt(attempt_id)  # token đã tốn vẫn phải gửi, kể cả khi lượt hỏng trước begin
        stop.set()
        partials.cancel()
        if ef is not None and ef.task is not None:
            ef.task.cancel()
        ctx.cancel_speculation()
        prewarmer.discard()
        raise
    finally:
        early.cancel()
        transcriber.cancel_prefetch()
        if audit is not None:
            # Giữ cả phần audio đã nhận khi lượt bị cắt giữa chừng.
            audit.save_pcm16("input.wav", transcriber.pcm16(), transcriber.rate)
            if not audit.has("image.jpg"):
                entry = image_buffer.get(device, turn_id)
                if entry is not None:
                    audit.save("image.jpg", entry.jpeg)
            if failure is not None and transport != "ws":
                audit.index({"transport": transport, "transcript": text, "outcome": failure,
                             "intent": decision.intent if decision else "", "lane": decision.lane if decision else "",
                             "cues": [], "speech": None})

    prewarmer.discard(keep=reply.live_token)
    reply.intent = reply.intent or decision.intent
    ctx.capture.record(reply)
    if reply.live_token:
        sessions.tag(reply.live_token, usage_attempt=attempt_id, conversation_capture=ctx.capture)  # OCR live chốt lượt khi đọc xong
    reply.usage_attempt = attempt_id
    usage_turn.routed(attempt_id, reply)
    timings = {
        "audio_s": transcriber.seconds,
        "upload_s": released - started,
        "final_stt_s": t_final - released,
        "intent_s": t_intent - t_final,
        "route_s": t_route - t_intent,
        "release_to_reply_s": t_route - released,
    }
    if audit is not None:
        # Speech có thể là generator của LLM, chỉ luồng TTS được kéo nó.
        speech = list(reply.speech) if isinstance(reply.speech, (list, tuple)) else None
        audit.event("reply", intent=reply.intent, lane=reply.lane, cues=reply.cues, live=reply.live,
                    speech=speech, params=reply.params, outcome=reply.outcome, error_code=reply.error_code,
                    reprompt=reply.reprompt)
        audit.event("timings", **timings)
        if transport != "ws":
            audit.index({"transport": transport, "transcript": text, "intent": reply.intent,
                         "lane": reply.lane, "cues": reply.cues, "speech": speech})
    logger.info(
        "v2 turn %s | nghe='%s' -> %s/%s (%s) | mức=%s dBFS (rms, đỉnh) | audio=%.2fs upload=%.2fs final_stt=%.3fs "
        "intent=%.3fs route=%.3fs nhả->quyết=%.3fs cues=%s live=%s",
        turn_id, text, reply.intent, reply.lane, decision.source, level, timings["audio_s"],
        # upload ~ audio: body tới theo từng mảnh (đoán sớm/prewarm có tác dụng);
        # upload ~ 0 với audio dài: proxy (Cloudflare) gom đủ body mới chuyển.
        timings["upload_s"], timings["final_stt_s"], timings["intent_s"], timings["route_s"],
        timings["release_to_reply_s"], reply.cues, reply.live,
    )
    metrics.record_turn({
        "device": device, "turn": turn_id, "transport": transport, "intent": reply.intent,
        "lane": reply.lane, "source": decision.source, "confidence": decision.confidence,
        **{k: round(v, 4) for k, v in timings.items()}, "glasses": glasses,
        **({"audio_rms_dbfs": level[0], "audio_peak_dbfs": level[1]} if level else {}),
        **({"stt_dual": transcriber.dual_info()} if transcriber.dual_info() else {}),
    })
    confidence = decision.confidence if decision.backend and decision.confidence_known else None
    return TurnResult(reply, text, released, timings, decision.source, confidence, attempt_id)
