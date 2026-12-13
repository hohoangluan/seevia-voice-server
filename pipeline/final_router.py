"""Final Router (§8): intent cuối -> 4 làn A–D.

Phục vụ cả `/v2/turn` lẫn `WS /v2/session` và `/process` (firmware cũ, Task 12).
Với `/process` thì `ctx.single_shot = True`: không có WebSocket nào để mở nên làn B
đọc thẳng ảnh buffer và làn C chỉ gửi lệnh điện thoại + câu xác nhận.
"""

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from itertools import chain
from urllib.parse import quote

import config
from handlers import chat, music, read_money
from lanes import contact_names, general, ocr_live, phone
from live import text_align
from live.session import sessions
from models import search
from pipeline import conversation, device_ctx, hearfix, image_quality, intent_early, pending_action, speech, turn_audit, usage_sessions, usage_turn
from services import phone_contacts, usage, visioncare_client
from pipeline.image_buffer import image_buffer
from pipeline.intent_early import Decision
from pipeline.reply import Reply

logger = logging.getLogger("blind_assist")


class Speculation:
    """Một async generator chạy TRƯỚC khi biết có dùng nó hay không.

    Mảnh sinh ra được giữ lại; `replay()` trả lại từ đầu rồi nối tiếp phần đang
    sinh. Không dùng tới thì `cancel()` — chưa mảnh nào rời server.
    """

    def __init__(self, key: tuple, agen: AsyncIterator[str]) -> None:
        self.key = key
        self._items: list = []
        self._event = asyncio.Event()
        self._done = False
        self._error: BaseException | None = None
        self._task = asyncio.get_running_loop().create_task(self._pump(agen))

    async def _pump(self, agen: AsyncIterator[str]) -> None:
        try:
            async for item in agen:
                self._items.append(item)
                self._event.set()
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
        finally:
            self._done = True
            self._event.set()

    async def replay(self) -> AsyncIterator[str]:
        i = 0
        while True:
            if i < len(self._items):
                yield self._items[i]
                i += 1
                continue
            if self._done:
                if self._error is not None and not isinstance(self._error, asyncio.CancelledError):
                    raise self._error
                return
            self._event.clear()
            if i < len(self._items) or self._done:
                continue
            await self._event.wait()

    def cancel(self) -> None:
        self._task.cancel()


class TurnContext:
    def __init__(self, device: str, turn_id: str, prewarmer, loop) -> None:
        self.device, self.turn_id = device, turn_id
        self.prewarmer = prewarmer
        self.loop = loop
        # `/process` (firmware cũ): một lần HTTP, không WS -> làn B/C không mở live.
        self.single_shot = False
        self.transport = "ws"
        # Trạng thái kính lúc bắt đầu lượt (music_playing, navigating, alerting).
        self.device_state: dict = {}
        self.sim_ringing: Callable[[], bool] | None = None
        self.capture: conversation.Capture | None = None
        self.context_turns: tuple[conversation.Turn, ...] = ()
        self.spec_history: list[dict] = []
        self.phone_context: list[dict] = []
        # A transcript supplied by the real audio path carries title-level scores.
        self.song_confidence: Callable[[str], float | None] | None = None
        self.gen: int | None = None  # thế hệ lượt (pending_action.begin_turn)
        self.spec_answer: Speculation | None = None
        # (intent, text) -> task trích tham số chạy song song với Clef.
        self.spec_params: tuple[tuple, asyncio.Task] | None = None

    async def image(self):
        if self.single_shot:  # ảnh đi cùng request, tới rồi hoặc không bao giờ tới: khỏi chờ
            return image_buffer.get(self.device, self.turn_id)
        return await asyncio.to_thread(
            image_buffer.wait, self.device, self.turn_id, config.IMAGE_WAIT_S,
        )

    def cancel_speculation(self, keep_answer: bool = False, keep_params: bool = False) -> None:
        if self.spec_answer is not None and not keep_answer:
            self.spec_answer.cancel()
        if self.spec_params is not None and not keep_params:
            self.spec_params[1].cancel()

FILLER_SEARCHING = "Để tôi tra cứu."

# Chỉ gặp ở `/process` (firmware cũ, không có WS): bật cảnh báo vật cản liên tục
# cần kênh realtime nên nói thẳng là chưa làm được, thay vì nói "đã bật" rồi im.
NO_LIVE_MESSAGE = "Kính bản này chưa hỗ trợ cảnh báo liên tục."
# "Đúng"/"Không" đứng một mình khi không có câu hỏi nào đang chờ: không chạy lệnh nào.
NO_QUESTION_MESSAGE = "Mình chưa hỏi gì cả. Bạn cần mình giúp gì?"
RIDE_UNAVAILABLE = "Kính chưa hỗ trợ đặt xe."
CANCELLED_MESSAGE = "Đã huỷ."
KEEP_MESSAGE = "Vẫn giữ nguyên."
ALERT_CHOICE = "Bạn muốn bật hay tắt cảnh báo?"
ALERT_ALREADY_OFF = "Cảnh báo đang tắt rồi"
# Bật/tắt cảnh báo vật cản nói thành câu tên chế độ (người dùng chốt 09/12), thay cho clip flash "Đã bật cảnh báo."
# (đổi clip phải nạp lại firmware). Câu dựng sẵn qua STATIC_SPEECH nên vẫn phát ngay.
SAFE_MODE_ON = "Đã bật chế độ di chuyển an toàn."
SAFE_MODE_OFF = "Đã tắt chế độ di chuyển an toàn."
# Trả lời muộn hơn hạn chờ: nói rõ lệnh đã bỏ, đừng nói như chưa từng hỏi (kính thật 09/12).
EXPIRED_MESSAGE = "Câu hỏi trước đã hết hạn. Bạn nói lại lệnh nhé."
STATIC_SPEECH: tuple[str, ...] = (
    RIDE_UNAVAILABLE,
    NO_LIVE_MESSAGE, NO_QUESTION_MESSAGE, CANCELLED_MESSAGE, KEEP_MESSAGE, phone.ALERT_ON_QUESTION,
    ALERT_CHOICE, ALERT_ALREADY_OFF, EXPIRED_MESSAGE, SAFE_MODE_ON, SAFE_MODE_OFF,
    *phone.STOP_QUESTIONS.values(),
    *read_money.STATIC_SPEECH,
)

# Cả câu chỉ là tên chức năng đang chạy, thiếu động từ: hỏi xem có phải muốn dừng không.
_BARE_FEATURE = {
    "nav_start": ("navigating", "nav_stop", re.compile(r"(?:dẫn đường|chỉ đường)")),
    "music_play": ("music_playing", "music_stop", re.compile(r"(?:nhạc|bài hát)")),
}
_BARE_NOISE = re.compile(r"[^\w\s]|\b(?:xin|làm ơn|hãy|đi|nhé|nha|ạ|giúp tôi|cho tôi|giùm tôi)\b")
_ALERTS = {"alert_on", "alert_off"}
_NAV_FRAME_MAX_AGE_S = 1.0
_ALERT_OBJECT = r"(?:(?:vat|bat|bac) can|vat (?:chan|cam)|chuong ngai(?: vat)?)"
_ALERT_NAME = r"(?:(?:chuc nang|che do) )?canh? (?:bao|mau)"
_BARE_ALERT = re.compile(rf"(?:(?:mat|bat) )?{_ALERT_NAME}(?: {_ALERT_OBJECT})?")
_FUZZY_ALERT = re.compile(
    rf"(?P<verb>\w+) (?:lai )?{_ALERT_NAME} {_ALERT_OBJECT}(?: (?:len|di|ngay|nua|duoc khong))?"
)
# “Mất cảnh báo” có thể là lời báo trạng thái. Giữ hỏi lại nếu cụm “cảnh báo” nghe rõ.
_UNCLEAR_ALERT_ON = re.compile(r"^(?:mất|bất) (?:lại )?(?:chức năng |chế độ )?cảnh báo\b")
_ALERT_ON_SOUNDS = frozenset({"bat", "bac", "bit", "mat", "mach", "mot", "mo", "luat"})
_ALERT_OFF_SOUNDS = frozenset({"tat", "tac", "cat", "cac", "ngat", "dung", "ngung"})
_CLEAR_ALERT_OFF = frozenset({"tat", "ngat", "dung", "ngung"})
_ALERT_ON_COMMAND = r"(?:bật|mở|nhận|kích hoạt) (?:lại )?(?:chức năng |chế độ )?cảnh báo"
_ALERT_ON = re.compile(
    rf"\b(?:{_ALERT_ON_COMMAND}|theo dõi đường và báo chỗ vướng|(?:gặp |ở )?vật chắn đường thì nhắc)\b",
)
_ALERT_OFF = re.compile(
    r"\b(?:(?:tắt|tắc|tất|tát|ngắt|huỷ|hủy|dừng|ngừng|thôi) (?:chức năng |chế độ )?cảnh báo|"
    r"ngừng nhắc vật cản|(?:thôi )?đừng (?:báo|nhắc) (?:vật cản|chướng ngại|nữa))\b",
)
_ALERT_REQUEST_PREFIX = re.compile(r"^(?:(?:bạn|kính)(?: ơi)?(?: có thể)?|(?:tôi|mình) muốn|giúp (?:tôi|mình)) ")
_ALERT_NEGATION = r"\b(?:thôi )?(?:đừng|không|thôi|chớ) (?:(?:nên|được|muốn|cần|bao giờ|có cần|có) )*"
_ALERT_NEGATED_ON = re.compile(_ALERT_NEGATION + "$")
_ALERT_CONFLICT = re.compile(
    r"\b(?:bật|mở) (?:hay|hoặc|rồi|và) (?:tắt|dừng|ngừng)\b"
    r"|\b(?:tắt|dừng|ngừng) (?:hay|hoặc|rồi|và) (?:bật|mở)\b"
)
_ALERT_RETRACT_ON = re.compile(
    rf"\b(?:tắt|dừng|ngừng|ngắt)(?: lại| ngay| nữa)?$|{_ALERT_NEGATION}(?:{_ALERT_ON_COMMAND}\b|(?:bật|mở)(?: nữa)?$)"
)
_ALERT_RETRACT_OFF = re.compile(r"\b(?:bật|mở)(?: lại| lên| ngay)?$")
_STOP_WITHOUT_OBJECT = re.compile(r"(?:tắt|dừng|ngừng)(?: (?:lại|ngay))?")
# Trả lời "Bạn muốn bật hay tắt cảnh báo?": câu chỉ có hai đáp án nên nhận cả biến âm STT hay gặp
# ("Bật" -> "Mát/Mất/Một/Bịt/Luật", "Tắt" -> "Tắc/Tất"). Họ "tắt" xét trước; ngoài hai họ thì hỏi như lượt mới.
_ALERT_CHOICE_OFF = re.compile(r"(?:tắt|tắc|tất|tát|tạt|tặc|ngắt|dừng|ngừng|thôi|không|đừng)(?: (?:đi|lại|ngay|ạ|nhé|nha))?")
_ALERT_CHOICE_ON = re.compile(r"(?:bật|bậc|bạt|bặt|bất|bắt|bịt|mất|mát|mật|một|mở|luật)(?: (?:lên|đi|lại|ngay|ạ|nhé|nha))?")
# Lệnh vô hại, đảo ngược được: trả lời câu "... phải không?" bằng chính lệnh đó (nói lại "tắt cảnh báo") hoặc
# bằng động từ ("Có, tắt đi") cũng là đồng ý. Kính thật 09/12: hỏi lại "tắt cảnh báo phải không?" 4 lượt liền.
_REPEAT_CONFIRMS = _ALERTS | set(phone.STOP_QUESTIONS)
_CONFIRM_VERB = {
    "alert_off": re.compile(r"(?:(?:có|ừ|đúng|vâng|ok) )?(?:tắt|tắc|tất|tát|ngắt|dừng|ngừng)(?: \w+){0,3}"),
    "alert_on": re.compile(r"(?:(?:có|ừ|đúng|vâng|ok) )?(?:bật|mở)(?: \w+){0,3}"),
    "nav_stop": re.compile(r"(?:(?:có|ừ|đúng|vâng|ok) )?(?:dừng|tắt|ngừng)(?: \w+){0,3}"),
    "music_stop": re.compile(r"(?:(?:có|ừ|đúng|vâng|ok) )?(?:tắt|dừng|ngừng)(?: \w+){0,3}"),
}
# STT méo lời đáp "có" vẫn còn đuôi "rồi/vậy": chỉ nhận cho lệnh không liên lạc ai, không tốn tiền.
_FUZZY_CONFIRMS = _REPEAT_CONFIRMS | {"music_play", "nav_start"}
# Câu hỏi xác nhận vừa bị bỏ (lời đáp không phải có/không): bộ phân loại hay kéo câu sau về chính lệnh đó vì ngữ
# cảnh ("Đây là tờ tiền bao nhiêu" -> "Mở bài Nợ tiền bao nhiêu năm phải không?"). Chỉ giữ lệnh đó khi câu có động
# từ/danh từ của lệnh.
_EXPLICIT_COMMAND = {
    "music_play": re.compile(r"\b(?:mở|phát|bật|nghe|chơi|bài|nhạc|ca khúc)\b", re.I),
    "nav_start": re.compile(r"\b(?:chỉ đường|dẫn đường|đường (?:đến|tới|đi)|đi (?:đến|tới)|đến|tới)\b", re.I),
}
_NAV_STOP_SOUND = re.compile(r"(?:dung (?:dan|chi) duong|tin gan duong|phim ngan duong)(?: (?:lai|di|ngay))?")
_NO_MORE_MUSIC = re.compile(
    r"(?:thôi )?đừng (?:mở|mờ|phát) nhạc nữa(?: (?:đi|nhé|nha|ạ|để (?:tôi|mình) yên(?: một chút)?))?"
)
_REPEAT_OCR = re.compile(r"^(?:(?:bạn|hãy|xin)\s+)?(?:nhắc|lặp|đọc) lại\b", re.IGNORECASE)
_CONTINUE_SCENE = re.compile(r"(?:còn gì nữa(?: không)?|mô tả thêm|nói thêm)[.!?…]*", re.IGNORECASE)
_BARE_REFERENCE = re.compile(r"(?:(?!(?:đọc|nhắc|lặp|nói|phát|nghe|xem)\b)\w+ ){0,2}(?:ấy|đó)")
_OCR_INFERENCE = re.compile(
    r"^(?:(?:hãy|xin|giúp tôi) )?(?:nhân (?:đôi|ba|với|cho|\d)|cộng(?: thêm| với)?|"
    r"trừ(?: đi| bớt)?|chia (?:đôi|ba|cho)|tính|so sánh)\b"
    r"|\b(?:mấy (?:giờ|phút|ngày)|bao (?:lâu|nhiêu (?:giờ|phút|ngày))) nữa\b"
    r"|\b(?:rẻ|đắt|nhiều|ít|cao|thấp|dài|ngắn) hơn bao nhiêu\b",
    re.IGNORECASE,
)
_CHAT_REQUEST = re.compile(
    r"^\s*(?:(?:hãy|xin|làm ơn)\s+)?(?:kể (?:cho (?:tôi|mình) |giúp (?:tôi|mình) )?"
    r"(?:một (?:câu )?)?(?:chuyện|câu chuyện)|giải thích|so sánh|trò chuyện)\b", re.IGNORECASE,
)


def _dropped_stop(ctx: TurnContext, d: Decision, text: str) -> str | None:
    """Intent dừng nếu `text` là tên chức năng đang chạy mà thiếu động từ, còn không thì None."""
    rule = _BARE_FEATURE.get(d.intent)
    if rule is None or not ctx.device_state.get(rule[0]):
        return None
    words = " ".join(_BARE_NOISE.sub(" ", (text or "").lower()).split())
    return rule[1] if rule[2].fullmatch(words) else None


def answers_alert_choice(ctx: TurnContext) -> bool:
    """Lượt trước vừa hỏi "Bạn muốn bật hay tắt cảnh báo?"."""
    return bool(ctx.context_turns and ctx.context_turns[-1].status == "reprompt"
                and not ctx.context_turns[-1].cancelled
                and ctx.context_turns[-1].reply_text == ALERT_CHOICE)


def cancel_alert_choice(device: str) -> None:
    conversation.cancel_last_reprompt(device, ALERT_CHOICE)


async def _route_alert(ctx: TurnContext, d: Decision, text: str) -> Reply | None:
    lowered = text.lower()
    answered_choice = answers_alert_choice(ctx)
    words = " ".join(_BARE_NOISE.sub(" ", lowered).split())
    words = _ALERT_REQUEST_PREFIX.sub("", words)
    if answered_choice:
        answer = " ".join(re.sub(r"[^\w\s]", " ", lowered).split())
        if _ALERT_CHOICE_OFF.fullmatch(answer):
            words = "tắt cảnh báo"
        elif _ALERT_CHOICE_ON.fullmatch(answer):
            words = "bật cảnh báo"
    folded = hearfix.fold(words)
    on, off = _ALERT_ON.search(words), _ALERT_OFF.search(words)
    alerting = ctx.device_state.get("alerting")
    switch = _ALERT_CONFLICT.match(words)
    conflict = bool(switch or (on and (off or _ALERT_RETRACT_ON.search(words, on.end())))
                    or (off and _ALERT_RETRACT_OFF.search(words, off.end())))
    negation = _ALERT_NEGATED_ON.search(words[:on.start()]) if on else None
    starts_on = on is not None and on.start() == 0
    starts_off = (
        (off and off.start() == 0) or (negation and negation.start() == 0)
        or (d.intent == "alert_off" and alerting and (_STOP_WITHOUT_OBJECT.fullmatch(words) or intent_early.contextual_stop(text, ctx.device_state) == "alert_off")
            and not (ctx.device_state.get("music_playing") or ctx.device_state.get("navigating")))
    )
    # Một đối tượng cụ thể mới đủ để cứu động từ STT nghe sai. Chỉ khớp cả câu
    # mệnh lệnh để câu kể, câu hỏi và lệnh đổi chiều vẫn qua các chốt bên trên.
    fuzzy = _FUZZY_ALERT.fullmatch(folded)
    verb = fuzzy["verb"] if fuzzy else ""
    starts_on = starts_on or (verb in _ALERT_ON_SOUNDS and not _UNCLEAR_ALERT_ON.match(words))
    starts_off = starts_off or verb in (_ALERT_OFF_SOUNDS if alerting else _CLEAR_ALERT_OFF)
    unclear_off = verb in _ALERT_OFF_SOUNDS
    if not (starts_on or starts_off or switch or d.intent in _ALERTS or unclear_off or _BARE_ALERT.fullmatch(folded)):
        return None
    ctx.cancel_speculation()
    phone.clear_pending(ctx.device)
    model_start = d.go_action == "start" and d.intent == "alert_on" and not starts_off and not negation
    if (starts_on or model_start) and not conflict:
        return await _lane_c(ctx, Decision("alert_on"), text)
    if not conflict:
        if d.go_action == "stop" and d.intent == "alert_off":
            if alerting or ctx.device_state.get("navigating"):
                return await _lane_c(ctx, d, text)
            return Reply(speech=[ALERT_ALREADY_OFF], intent="alert_off", lane="C")
        # Không có động từ rõ ("Mất cảnh báo": STT hay nghe "Bật" thành "Mất") thì hỏi lại, đừng khẳng định chiều nào.
        if not alerting and (starts_off or (d.intent == "alert_off" and negation)):
            # Result callbacks can start the obstacle mode after this turn sampled device state.
            if ctx.device_state.get("navigating"):
                live = sessions.active(ctx.device)
                reply = await _lane_c(ctx, Decision("alert_off"), text)
                if live is not None and live.mode == "nav":
                    return reply
            return Reply(speech=[ALERT_ALREADY_OFF], intent="alert_off", lane="C")
        if starts_off:
            return await _lane_c(ctx, Decision("alert_off"), text)
    if alerting and d.intent != "chat" and not conflict:
        # Đang bật mà nghe mơ hồ về cảnh báo: chỉ có một việc làm được là tắt. Tắt luôn (kính phát cue "đã tắt", nói
        # "bật cảnh báo" là bật lại) thay vì hỏi "tắt phải không?" (kính thật 09/12: kẹt 4 lượt không tắt được).
        return await _lane_c(ctx, Decision("alert_off"), text)
    if alerting and d.intent != "chat":
        phone.set_pending_confirm(ctx.device, "alert_off", {})
        return Reply(speech=[phone.STOP_QUESTIONS["alert_off"]], intent="alert_off", lane="C", reprompt=["confirm"])
    if not alerting and not conflict and not unclear_off:
        # Cảnh báo đang tắt thì "… cảnh báo" mơ hồ chỉ có một nghĩa làm được: bật. Vô hại, đảo ngược được, kính bíp
        # báo đã bật — hỏi "bật hay tắt?" chỉ làm kẹt (kính thật 09/12: 3 lượt "Xuân/Vẫn cảnh báo" đều bị hỏi lại).
        return await _lane_c(ctx, Decision("alert_on"), text)
    intent = "alert_off" if unclear_off else d.intent if d.intent in _ALERTS else "alert_on"
    return Reply(speech=[ALERT_CHOICE], intent=intent, lane="C", reprompt=["clarify_alert"])


def _sync(ctx: TurnContext, agen: AsyncIterator[str]):
    return speech.sync_iter(agen, ctx.loop)


async def _fresh_nav_image(ctx: TurnContext, intent: str) -> tuple[tuple[float, bytes] | None, str | None]:
    live = sessions.active(ctx.device)
    frame = live.latest_nav_frame if live is not None and live.mode == "nav" else None
    if frame is None or time.monotonic() - frame[0] > _NAV_FRAME_MAX_AGE_S:
        return None, None
    reason = await asyncio.to_thread(image_quality.reject_reason, intent, frame[1])
    return (None, reason) if reason is not None else (frame, None)


async def _lane_a(ctx: TurnContext, d: Decision, text: str) -> Reply:
    if d.intent == "ocr":  # reread
        last = conversation.last_ocr(ctx.context_turns) or ocr_live.last_text(ctx.device)
        if not last:
            return Reply(cues=["ocr_nothing_to_reread"], intent="ocr", lane="A")
        return Reply(speech=[last], intent="ocr", lane="A")

    history = conversation.context_for(d.intent, d.followup, ctx.context_turns)
    image = None
    used_live = False
    if d.intent in general.VISION_INTENTS:
        # Câu hỏi vật cản cần góc nhìn mới nhất. Câu hỏi cảnh/chi tiết ưu tiên
        # ảnh lượt độ phân giải cao, rồi mới thử khung QVGA của phiên nav.
        nav_frame, reason = None, None
        scene = d.intent in image_quality.SCENE_INTENTS
        if d.intent == "hazard":
            nav_frame, reason = await _fresh_nav_image(ctx, d.intent)
        if nav_frame is None and (entry := await ctx.image()) is not None:
            reason = await asyncio.to_thread(image_quality.reject_reason, d.intent, entry.jpeg)
            if reason is None:
                image = await asyncio.to_thread(entry.llm_jpeg)
                if ctx.capture is not None:
                    ctx.capture.image = (entry.arrived_at, image)
        if image is None and scene and d.intent != "hazard":
            nav_frame, nav_reason = await _fresh_nav_image(ctx, d.intent)
            reason = reason or nav_reason
        used_live = nav_frame is not None
        if nav_frame is not None:
            image = nav_frame[1]
            if ctx.capture is not None:
                ctx.capture.image = nav_frame
        if image is None:
            use_prior = d.intent != "hazard" and conversation.is_followup(d.followup) and bool(history)
            if reason is not None and (scene or not use_prior):
                ctx.cancel_speculation()
                usage.signal("image_rejected", image_quality.reason_code(reason))
                return Reply(speech=[reason], intent=d.intent, lane="A", outcome="rejected_image", keeps_open=True)
            if not use_prior:
                ctx.cancel_speculation()
                return Reply(cues=["no_image"], intent=d.intent, lane="A")
            if ctx.capture is not None:
                image = ctx.capture.book.latest_image()

    if d.intent == "chat":
        # Thống kê tỷ lệ cần tra web: mẫu số = lượt chat đã tới bước quyết định này; chủ đề chỉ là nhãn.
        usage.signal("needs_web_decided")
        if d.needs_web and not config.ASK_WEB_TOOL:
            usage.signal("needs_web", intent_early.web_topic(text))
    if d.intent == "chat" and (config.ASK_WEB_TOOL or d.needs_web):
        # Câu chạy trước (speculation) sinh khi chưa có kết quả tra -> không dùng.
        if ctx.spec_answer is not None:
            ctx.spec_answer.cancel()
            ctx.spec_answer = None
        generated = (_tool_web_answer(d, text, history) if config.ASK_WEB_TOOL else _web_answer(d, text, history))
        return Reply(speech=_sync(ctx, generated), intent=d.intent, lane="A")

    spec = ctx.spec_answer
    if spec is not None and not used_live and spec.key == (d.intent, text) and ctx.spec_history == history:
        ctx.spec_answer = None
        logger.info("làn A: dùng câu trả lời đã sinh song song với Clef")
        return Reply(speech=_sync(ctx, _judged(d.intent, spec.replay())), intent=d.intent, lane="A")
    if spec is not None:
        spec.cancel()
        ctx.spec_answer = None
    generated = general.answer(d.intent, text, image, history=history)
    return Reply(speech=_sync(ctx, _judged(d.intent, generated)), intent=d.intent, lane="A")


def _judged(intent: str, agen: AsyncIterator[str]) -> AsyncIterator[str]:
    """Lời đáp làn A có ảnh: chấm câu đầu ("không thấy" -> lượt `failed`, `usage_turn.judge`), nói nguyên văn.

    Lấy mã lượt NGAY lúc route (lời đáp chạy sau, ở ngữ cảnh khác); `routed()` đã mở lượt trước khi câu đầu sinh ra.
    """
    attempt_id = usage.current_attempt.get()
    if attempt_id is None or intent not in usage_turn.JUDGED_INTENTS:
        return agen

    async def run() -> AsyncIterator[str]:
        head, judged = "", False
        async with contextlib.aclosing(agen):  # bị cắt giữa chừng: đóng luôn stream Gemma như khi không bọc
            async for piece in agen:
                if not judged:
                    head += piece
                    if "\n" in head or len(head) > 200:
                        judged = True
                        _apply_verdict(attempt_id, intent, head)
                yield piece
        if not judged and head:
            _apply_verdict(attempt_id, intent, head)

    return run()


def _apply_verdict(attempt_id: str, intent: str, head: str) -> None:
    found = usage_turn.judge(intent, head)
    if found is not None:
        usage_turn.verdict(attempt_id, found[0], found[1], keeps_open=True)


_NEEDS_PLACE = re.compile(r"\b(?:thời tiết|trời (?:có )?(?:mưa|nắng)|nhiệt độ|mưa không|nóng không|lạnh không|"
                         r"gần đây|quanh đây|gần nhất|ở đây)\b", re.I)
_PLACE_WAIT_S = 4.0


async def _tool_web_answer(d: Decision, text: str, history: list[dict]) -> AsyncIterator[str]:
    calls = []
    async with contextlib.aclosing(general.answer(d.intent, text, history=history, on_tool_calls=calls.extend)) as stream:
        async for piece in stream:
            yield piece
    if not calls:
        return
    query = ""
    for call in calls:
        try:
            function = call["function"]
            if function["name"] != "web_search":
                continue
            raw = json.loads(function["arguments"])["query"]
            if isinstance(raw, str):
                query = " ".join(raw.split())[:300]
                if query:
                    break
        except (KeyError, TypeError, ValueError):
            continue
    if not query:
        async for piece in general.answer(d.intent, text, search_failed=True, history=history):
            yield piece
        return
    usage.signal("needs_web", intent_early.web_topic(text))
    async for piece in _web_answer(d, text, history, query=query):
        yield piece


async def _web_answer(d: Decision, text: str, history: list[dict] | None = None, *,
                      query: str | None = None) -> AsyncIterator[str]:
    """Câu cần tra web: câu đệm phát NGAY, tra (trần `SEARCH_TIMEOUT_S`) chạy dưới câu đệm.

    Không khoá hoặc tra hỏng -> `search_failed`: Gemma nói thẳng là chưa tra được.
    """
    if not search.available():
        results = None
    else:
        if config.SEARCH_FILLER:
            yield FILLER_SEARCHING + "\n"
        query = query or text
        if _NEEDS_PLACE.search(query) or _NEEDS_PLACE.search(text):
            # Thời tiết/quanh đây mà chưa có vị trí: hỏi điện thoại (chạy dưới câu đệm), rồi ghép địa chỉ vào câu tra.
            # Kính thật 09/12: tra "Thời tiết hôm nay thế nào" không địa điểm -> trả lời từ chối dài 10 s.
            if not chat.place_hint():
                with contextlib.suppress(Exception):
                    # to_thread chép contextvars: refresh ghi cache đúng kính đang phục vụ.
                    await asyncio.wait_for(asyncio.to_thread(chat.refresh_location_once, _PLACE_WAIT_S),
                                           _PLACE_WAIT_S + 0.5)
            place = chat.place_hint()
            if place:
                query = f"{query} {place}"
        task = asyncio.ensure_future(search.search(query))
        try:
            results = await task
        finally:
            task.cancel()
    async for piece in general.answer(d.intent, text, None, results, search_failed=results is None, history=history):
        yield piece


async def _lane_b(ctx: TurnContext, d: Decision, text: str) -> Reply:
    if d.intent == "find":
        from lanes import find_live
        from live import find_vlm

        ctx.cancel_speculation()
        if not ctx.single_shot and ctx.transport == "ws":
            if not find_live.available():
                return Reply(speech=[find_vlm.UNAVAILABLE], intent="find", lane="B",
                             outcome="technical_error", error_code="FIND_UNAVAILABLE")
            session = ctx.prewarmer.session("ocr", {"find_text": text})
            return Reply(live="ocr", live_token=session.token, intent="find", lane="B")
        entry = await ctx.image()
        if entry is None:
            return Reply(cues=["no_image"], intent="find", lane="B")
        jpeg = await asyncio.to_thread(entry.llm_jpeg)
        if ctx.capture is not None:
            ctx.capture.image = (entry.arrived_at, jpeg)
        result = await find_vlm.locate(jpeg, text)
        if result is None:
            return Reply(speech=[find_vlm.UNAVAILABLE], intent="find", lane="B",
                         outcome="technical_error", error_code="FIND_VLM_ERROR")
        if result.box is None:
            outcome = "uncertain" if result.outside else "failed"
            return Reply(speech=[find_vlm.line(result)], intent="find", lane="B", outcome=outcome,
                         error_code="NOT_FOUND", keeps_open=True)
        return Reply(speech=[find_vlm.line(result)], intent="find", lane="B")
    if d.intent == "ocr" and conversation.is_followup(d.followup):
        last = conversation.last_ocr(ctx.context_turns)
        if last and _REPEAT_OCR.match(text.strip()):
            return Reply(speech=[last], intent="ocr", lane="B")
        if last and d.ocr_mode == "summarize":
            history = conversation.context_for("ocr", d.followup, ctx.context_turns)
            summary = general.answer("ocr", text, history=history)
            return Reply(speech=_sync(ctx, summary), intent="ocr", lane="B")
    entry = await ctx.image()
    if entry is None:
        return Reply(cues=["no_image"], intent=d.intent, lane="B")
    if d.intent == "money":
        if config.MONEY_RETRY and config.MONEY_MODE == "choice":
            return await _money(ctx, entry.jpeg)
        # Tờ tiền ít chữ, bộ dò chữ không căn khung tốt -> đọc luôn ảnh buffer UXGA.
        return Reply(speech=_sync(ctx, ocr_live.spoken(entry.jpeg, "money", ctx.device)),
                     intent="money", lane="B")

    mode = d.ocr_mode if d.ocr_mode in ("summarize", "raw", "specialized") else "read"
    if ctx.single_shot:  # không có WS để hướng dẫn căn khung: đọc thẳng ảnh đã có
        return Reply(speech=_sync(ctx, ocr_live.spoken(entry.jpeg, mode, ctx.device)),
                     intent="ocr", lane="B")
    fallback_no_text = False
    if config.OCR_ACCEPT_BUFFER:
        task = ctx.prewarmer.assess_buffer()
        plan = await task if task is not None else text_align.ReadPlan("align")
        logger.info("làn B: ảnh lượt %dpx, %d hộp chữ, dòng %.0fpx -> %s%s", plan.width, len(plan.boxes), plan.line_px,
                    plan.kind, f" {plan.size}" if plan.size else "")
        blurry = bool(plan.blur) and plan.blur < config.OCR_BLUR_RATIO and plan.kind in ("read", "capture")
        if (plan.kind == "read" and not blurry) or plan.kind == "try":
            # Dò thấy hộp chữ vẫn có thể là ảnh không có chữ đọc được (kính thật 12/12: 2 hộp nhỏ, model trả NO_TEXT rồi
            # kết thúc, không căn chữ). Đọc thử; NO_TEXT/lỗi thì rơi xuống căn khung live như nhánh "try".
            reply, fallback_no_text = await _try_read(ctx, entry.jpeg, mode)
            if reply is not None:
                reply.ocr_plan = plan
                return reply
        if plan.kind == "capture" or blurry:
            # Chữ nhỏ HOẶC ảnh mờ rõ rệt: xin ĐÚNG MỘT ảnh cỡ nhỏ nhất đủ (không stream khung, không căn khung). Không
            # cue mở đầu: `ocr_live.run` báo "Giữ yên." (clip trong flash) rồi chụp; mờ thì chờ tay yên trước khi chụp.
            session = ctx.prewarmer.session("ocr", {
                "mode": mode, "fallback_jpeg": entry.jpeg, "capture_size": plan.size or "svga",
                "capture_settle_s": config.OCR_BLUR_SETTLE_S if blurry else 0.0})
            if blurry:
                logger.info("làn B: ảnh lượt mờ (tỉ lệ %.1f < %.1f) -> chụp lại một lần", plan.blur, config.OCR_BLUR_RATIO)
            return Reply(live="ocr", live_token=session.token, intent="ocr", lane="B")
    session = ctx.prewarmer.session("ocr", {
        "mode": mode, "fallback_jpeg": entry.jpeg, "fallback_no_text": fallback_no_text,
    })
    return Reply(cues=["ocr_start"], live="ocr", live_token=session.token, intent="ocr", lane="B")


async def _try_read(ctx: TurnContext, jpeg: bytes, mode: str) -> tuple[Reply | None, bool]:
    """Bộ dò chữ không thấy hộp nào trên ảnh lượt nhưng nó bỏ sót ~6 % ảnh có chữ rõ (đo 2026-10-22): đọc thử luôn.
    Khi vào căn khung, đánh dấu ảnh đã được model xác nhận không có chữ để khỏi gửi lại cùng ảnh."""
    # Ảnh lượt tối/mờ (kính đang đi đường: camera vừa đổi độ phân giải, chưa kịp phơi sáng): câu từ chối của cổng
    # ảnh không phải chữ đọc được -> vào căn khung live để lấy khung mới.
    if await asyncio.to_thread(image_quality.lane_b_reject_reason, "ocr", jpeg) is not None:
        return None, False
    agen = ocr_live.spoken(jpeg, mode, ctx.device)
    try:
        first = await agen.__anext__()
    except StopAsyncIteration:
        return None, False
    except Exception as exc:  # noqa: BLE001 - lỗi mạng/model: để căn khung live thử lại
        logger.warning("làn B: đọc thử lỗi %r -> căn khung", exc)
        return None, False
    if first.strip() == ocr_live.NO_TEXT:
        await agen.aclose()
        return None, True

    async def whole() -> AsyncIterator[str]:
        yield first
        async for piece in agen:
            yield piece

    return Reply(speech=_sync(ctx, whole()), intent="ocr", lane="B"), False


async def _money(ctx: TurnContext, jpeg: bytes) -> Reply:
    """Đọc tiền v2: đọc chặt 1 khung (ảnh buffer UXGA, τ MONEY_MIN_PROB). Chắc -> nói mệnh giá, trễ như cũ. Không chắc ->
    nói MỘT câu hướng dẫn (read_money.hint) và, có WS, mở phiên live `money_retry` đọc lại đúng một lần từ khung mới
    (lanes/ocr_live._money_retry). Phiên mang mode "ocr" để nav live được tạm nhường chỗ rồi dựng lại như mọi OCR live.
    "Không có tiền" và lỗi mạng giữ câu cũ, không đọc lại.

    Thống kê: `money_decided` mỗi lượt có kết quả nhận diện (mẫu số tỷ lệ uncertain), `money_uncertain` khi lần đọc
    đầu dưới ngưỡng (mã câu hướng dẫn). Có đọc lại thì phiên live chốt lượt (`success` / `uncertain`)."""
    sentence, top = await ocr_live.read_money_frame(jpeg, config.MONEY_MIN_PROB)
    if top is None:  # lỗi mạng/model: không có kết quả nhận diện
        return Reply(speech=[sentence], intent="money", lane="B", outcome="technical_error", error_code="MODEL_ERROR")
    usage.signal("money_decided")
    if sentence == read_money.NO_MONEY:  # câu đã nhắc đưa tờ tiền ra trước kính: tác vụ còn mở chờ chụp lại
        return Reply(speech=[sentence], intent="money", lane="B", outcome="failed", error_code="NO_MONEY",
                     keeps_open=True)
    if sentence != read_money.UNSURE:
        return Reply(speech=[sentence], intent="money", lane="B")
    line = read_money.hint(top, await asyncio.to_thread(read_money.blur_score, jpeg))
    usage.signal("money_uncertain", read_money.HINT_CODES.get(line))
    logger.info("làn B tiền: chưa chắc (top=%s) -> %r%s", top, line, "" if not ctx.single_shot else " (không WS, không đọc lại)")
    if ctx.single_shot:  # /process: không có WS để lấy khung mới; người dùng tự bấm lại
        return Reply(speech=[line], intent="money", lane="B", outcome="uncertain", keeps_open=True)
    session = ctx.prewarmer.session("ocr", {"mode": "money_retry"})
    return Reply(speech=[line], live="ocr", live_token=session.token, intent="money", lane="B")


async def _params(ctx: TurnContext, intent: str, text: str) -> dict:
    spec = ctx.spec_params
    if not ctx.phone_context and spec is not None and spec[0] == (intent, text) and not spec[1].cancelled():
        ctx.spec_params = None
        try:
            return await spec[1]
        except Exception:  # noqa: BLE001
            pass
    if spec is not None:
        spec[1].cancel()
        ctx.spec_params = None
    token = conversation.extraction_history.set(tuple(ctx.phone_context))
    try:
        return await phone.extract(intent, text)
    finally:
        conversation.extraction_history.reset(token)


def _trusted(d: Decision) -> bool:
    """Chỉ nhãn Gemma đủ tin cậy mới được chạy hành động có tác dụng phụ.

    Clef/không rõ nguồn/luật từ khoá -> hỏi lại. `backend` lạ KHÔNG mặc định là gemma.
    """
    return d.backend == "gemma" and d.confidence_known and d.confidence >= config.ACTION_MIN_CONFIDENCE


# Lệnh chạy thẳng sau câu đọc lại + cửa sổ huỷ, không hỏi "phải không?" (người dùng chốt 08/12): nhạc (phát nhầm thì
# dừng), khẩn cấp (không được chậm), nhắn tin (đọc nguyên nội dung trước khi gửi).
_DIRECT_INTENTS = {"music_play", "emergency_call", "message_send"}
# Phát nhạc và dẫn đường có thể dừng ngay, nên chạy sau câu đọc lại theo quyết định ngày 09/12.
_HARMLESS_INTENTS = {"music_play", "nav_start"}
_STARTS_NEGATED = re.compile(r"^\s*(?:đừng|không|khỏi|thôi)\b")
_NOT_AN_EMERGENCY = re.compile(r"\b(?:đừng|không cần|khỏi|chưa cần|không phải|nếu|giả sử|khi nào)\b")


def _direct(d: Decision, text: str) -> bool:
    """Model nghe ra lệnh trong `_DIRECT_INTENTS`. Đoán từ câu nghe sai (hearfix), luật từ khoá, câu phủ định thì hỏi."""
    if d.intent not in _DIRECT_INTENTS or d.backend not in ("clef", "gemma"):
        return False
    said = " ".join(text.lower().split())
    guard = _NOT_AN_EMERGENCY if d.intent == "emergency_call" else _STARTS_NEGATED
    if d.intent != "music_play" and guard.search(said):
        return False
    return d.confidence >= config.DIRECT_ACTION_MIN_CONFIDENCE


def _ask_back(ctx: TurnContext, d: Decision, params: dict, lane: str) -> Reply:
    phone.set_pending_confirm(ctx.device, d.intent, params)
    logger.info("làn D %s: hỏi lại (backend=%r conf=%.2f)", d.intent, d.backend, d.confidence)
    return Reply(speech=[phone.ask_confirm(d.intent, params)], intent=d.intent, lane=lane, params=params,
                 reprompt=["confirm"])


def _session_deliver(device: str):
    """Đọc kết quả hành động cho kính có phiên `WS /v2/session` (khung `reply` `result-<request_id>`).

    Kính qua POST không có phiên: `push_result` trả False và hành vi giữ nguyên (không có kênh đẩy).
    """
    sent = 0

    def deliver(text: str) -> None:
        nonlocal sent
        from live import device_session  # nhập muộn: device_session nhập pipeline.turn nhập module này

        rid = device_ctx.action_request.get()
        turn_id = rid if sent == 0 or not rid else f"{rid}.{sent}"
        sent += 1
        device_session.push_result(device, text, turn_id)

    return deliver


def _fire_after_readback(ctx: TurnContext, intent: str, text: str, params: dict,
                         deliver=None) -> tuple[str, Callable[[float], None]] | None:
    """Xếp lệnh vào hàng chờ; nó chỉ đếm ngược khi audio đọc lại thật sự tới kính.

    Trả `(câu đọc lại, arm)` — `arm(extra_s)` do transport gọi ngay khi khối audio đầu tiên của câu đọc lại
    được giao cho kính (`Reply.on_audio_start`). Trước đây đồng hồ chạy từ lúc `route()` nên TTS chậm / câu
    mở đầu của `/process` / RTT ăn mất cửa sổ huỷ và lệnh nổ trước khi người dùng nghe xong. Lượt mới / kính
    ngắt trong lúc chờ sẽ huỷ (pending_action); chưa bao giờ armed thì lệnh không chạy (fail closed).

    `deliver` None (mọi hành động): câu kết quả/lỗi của điện thoại được đọc qua phiên WS
    của kính (bỏ câu xác nhận đầu vì đã đọc lại). Trước đây bị vứt: người dùng nghe "Đang gọi cho mẹ." rồi im.
    """
    line = phone.readback(intent, params)
    delay = pending_action.readback_delay(line) + config.ACTION_TTS_LEAD_S
    skip_ack = deliver is None
    if deliver is None:
        deliver = _session_deliver(ctx.device)
    audit = turn_audit.current() or turn_audit.find(ctx.device, ctx.turn_id)

    def run():
        # Timer giữ kính nhưng không thừa kế mã lượt và hồ sơ đã xếp lệnh.
        token = device_ctx.turn.set(ctx.turn_id)
        audit_token = turn_audit.bound.set(audit)
        try:
            args = (intent, text, params)
            kwargs = {"deliver": deliver, "skip_ack": skip_ack}
            if ctx.capture is None:
                phone.run_background(*args, **kwargs)
            else:
                ctx.capture.run(phone.run_background, *args, **kwargs)
        finally:
            turn_audit.bound.reset(audit_token)
            device_ctx.turn.reset(token)

    capture = ctx.capture
    action = pending_action.schedule(
        ctx.device, None, run, label=intent, gen=ctx.gen,
        on_cancel=(lambda: capture.resolve("", "cancelled")) if capture is not None else None,
    )
    if action is None:
        return None  # lượt đã bị lượt mới thay

    def arm(extra_s: float = 0.0) -> None:
        if action.arm(delay + max(0.0, extra_s)):
            logger.info("làn D %s: audio đọc lại tới kính, đếm ngược %.2fs", intent, delay + max(0.0, extra_s))

    return line, arm


def _stop_obstacle_mode(device: str) -> bool:
    usage_sessions.close_kind(device, "alert_mode", "user_off")
    closed = sessions.close_device(device, "nav")
    from live import device_session  # nhập muộn: device_session nhập pipeline

    held = device_session.session_for(device)
    if held is not None:
        held.drop_suspended_nav()  # nav đang bị OCR tạm dừng: người dùng đã tắt, đừng bật lại
    return closed


def alert_off_now(device: str) -> Reply:
    """Tắt cảnh báo vật cản khi bấm mà không nói."""
    _stop_obstacle_mode(device)
    return Reply(speech=[SAFE_MODE_OFF], intent="alert_off", lane="C")


async def _lane_c(ctx: TurnContext, d: Decision, text: str, params: dict | None = None) -> Reply:
    if ctx.single_shot and d.intent == "alert_on":
        return Reply(speech=[NO_LIVE_MESSAGE], intent=d.intent, lane="C")
    if d.intent == "alert_off":
        if ctx.device_state.get("navigating"):
            return await _lane_d(ctx, replace(d, intent="nav_stop"), text, params={})
        return alert_off_now(ctx.device)
    # Làn C chỉ còn cảnh báo vật cản; dẫn đường (nav_start/nav_stop) là hành động điện thoại ở làn D.
    session = ctx.prewarmer.session("nav")  # alert_on
    return Reply(speech=[SAFE_MODE_ON], live="nav", live_token=session.token, intent=d.intent, lane="C")


# AB tra Spotify tối đa 1,2 s; p50 đo thật 455 ms (09/12). Lỡ trần thì phải hỏi lại cả lượt (~4 s).
_SONG_MATCH_TIMEOUT_S = 1.5


def _ask_song(ctx: TurnContext) -> Reply:
    phone.set_pending(ctx.device, "music_play")
    return Reply(speech=[music.ASK_SONG], intent="music_play", lane="D", reprompt=["missing_slot"])


async def _match_song(song: str) -> str | None:
    try:
        async with asyncio.timeout(_SONG_MATCH_TIMEOUT_S):
            response = await asyncio.to_thread(
                visioncare_client.call_service_api, "api/v1/service/music/match", {"song": song}, True,
            )
    except (TimeoutError, visioncare_client.VisionCareAPIError):
        return None
    uri = (response.get("data") or {}).get("spotify_uri")
    return uri if isinstance(uri, str) and uri.startswith("spotify:track:") else None


_ASK_CONTACT_AGAIN = "Mình chưa rõ bạn muốn gọi ai, bạn nói lại tên giúp mình?"
_ASK_RECIPIENT_AGAIN = "Mình chưa rõ bạn muốn nhắn cho ai, bạn nói lại tên giúp mình?"


def _ask_contact(ctx: TurnContext, question: contact_names.Question) -> Reply:
    if question.number_tails:
        tails = " hay ".join(" ".join(tail[-3:]) for tail in question.number_tails)
        line = f"Bạn muốn chọn số đuôi {tails} của {question.params['contact_name']}?"
    elif len(question.candidates) > 1:
        verb = "gọi" if question.intent == "contact_call" else "nhắn cho"
        line = f"Bạn muốn {verb} {' hay '.join(question.candidates)}?"
    elif question.candidates:
        line = f"Ý bạn là {question.candidates[0]} phải không?"
    else:
        line = _ASK_CONTACT_AGAIN if question.intent == "contact_call" else _ASK_RECIPIENT_AGAIN
    phone.set_contact_question(ctx.device, question)
    return Reply(speech=[line], intent=question.intent, lane="D", reprompt=["contact_choice"])


async def _reply_to_contact(ctx: TurnContext, question: contact_names.Question, text: str) -> Reply:
    intent = question.intent
    if phone.is_no(text) or phone.is_cancel(text):
        return Reply(speech=["Đã huỷ."], intent=intent, lane="D", outcome="cancelled")
    book = phone_contacts.cached(ctx.device)
    params = question.params
    if book is None:
        return _ask_contact(ctx, contact_names.Question(intent, params, retry=True))
    if question.number_tails:
        tail = contact_names.number_tail(text)
        name = params["contact_name"]
        if tail in question.number_tails and tail in book.get(name, ()):
            params = {**params, "number_tail": tail}
        else:
            return _ask_contact(ctx, question)
    elif question.candidates:
        chosen = contact_names.match(text, question.candidates)
        if len(question.candidates) == 1 and phone.is_yes(text):
            chosen = question.candidates
        if len(chosen) != 1 or chosen[0] not in book:
            return _ask_contact(ctx, question)
        params = {**params, "contact_name": chosen[0]}
    else:
        explicit = phone.explicit_contact_intent(text)
        found = await phone.extract_phone_contact(intent, text, book, name_only=explicit != intent)
        params = {**params, **found, "name_retried": question.retry}
    return await _lane_d(ctx, Decision(intent, source="confirmed"), text, params)


def _resolve_phone_contact(ctx: TurnContext, intent: str, params: dict) -> Reply | None:
    name = params.get("contact_name")
    book = phone_contacts.cached(ctx.device)
    if book is not None and name in book:
        tails = book[name]
        if len(tails) < 2 or params.get("number_tail") in tails:
            return None
        choices = tuple(dict.fromkeys(tails))[:3]
        return _ask_contact(ctx, contact_names.Question(intent, params, number_tails=choices))
    candidates = tuple(name for name in params.get("candidates", ()) if book is not None and name in book)
    # Nghe rõ một tên mà danh bạ không có ai giống: báo không tìm thấy ngay. Hỏi "nói lại tên" thì câu sau (thường là
    # lệnh mới) bị nuốt làm tên (kính thật 09/12: "Không tìm thấy Cho xà lách là tối nay").
    if not candidates and (params.get("name_retried") or (book is not None and params.get("heard"))):
        heard = params.get("heard") or "người này"
        return Reply(speech=[f"Không tìm thấy {heard} trong danh bạ."], intent=intent, lane="D",
                     outcome="failed", error_code="CONTACT_NOT_FOUND")
    selection = {"phone_book": True}
    if params.get("text"):
        selection["text"] = params["text"]
    return _ask_contact(ctx, contact_names.Question(intent, selection, candidates, retry=not candidates))


async def _lane_d(ctx: TurnContext, d: Decision, text: str, params: dict | None = None) -> Reply:
    intent = d.intent
    if intent == "music_play" and music.is_generic_request(text):
        ctx.cancel_speculation()
        return _ask_song(ctx)
    if params is None:
        params = await _params(ctx, intent, text)
    known_contact = intent in phone.CONTACT_INTENTS and params.get("phone_book")
    if known_contact:
        if _STARTS_NEGATED.search(text) and d.source != "confirmed":
            return Reply(speech=["Đã huỷ."], intent=intent, lane="D", outcome="cancelled")
        question = _resolve_phone_contact(ctx, intent, params)
        if question is not None:
            return question
        params = {key: params[key] for key in ("contact_name", "text", "number_tail", "phone_book") if key in params}
        if intent == "contact_call":
            return Reply(speech=phone.speech(intent, text, params), intent=intent, lane="D",
                         params=params, awaits_action=True)
    if intent == "music_play":
        song = params.get("song")
        if not music.names_a_song(song):
            return _ask_song(ctx)
        if getattr(ctx, "song_confidence", None) is not None:
            # Không hỏi "Mở bài … phải không?" nữa (09/12): phát nhầm thì người dùng nói bài khác/dừng. Không khớp
            # Spotify thì để Android tìm; điện thoại xác nhận bài thật trước khi câu kết quả nói "đang phát".
            uri = await _match_song(song)
            params = {**params, "spotify_uri": uri or f"spotify:search:{quote(song)}"}
    slot = phone.SLOT.get(intent)
    if slot and not params.get(slot):
        phone.set_pending(ctx.device, intent)
        if intent in phone.ASK_TEXT:  # câu hỏi không có clip cue: đọc qua TTS (đã dựng sẵn)
            return Reply(speech=[phone.ASK_TEXT[intent]], intent=intent, lane="D", reprompt=["missing_slot"])
        return Reply(cues=[phone.ASK_CUE[intent]], intent=intent, lane="D", reprompt=["missing_slot"])
    if intent in phone.EXTRA_SLOT and not params.get(phone.EXTRA_SLOT[intent]):
        # Có người nhận mà chưa có lời nhắn: hỏi lời nhắn (lượt sau nói thẳng nội dung).
        selection = {key: params[key] for key in ("phone_book", "number_tail") if key in params}
        phone.set_pending_body(ctx.device, params[slot], **selection)
        return Reply(speech=[phone.body_question(params[slot])], intent=intent, lane="D", params=params,
                     reprompt=["missing_body"])
    if intent not in phone.CONFIRM_INTENTS:
        spoken = phone.speech(intent, text, params)
        if intent == "nav_stop":
            closed = _stop_obstacle_mode(ctx.device)
            if closed or ctx.device_state.get("alerting"):
                spoken = chain([SAFE_MODE_OFF], spoken)
        return Reply(speech=spoken, intent=intent, lane="D", params=params,
                     private_speech=intent == "message_read")
    harmless = intent in _HARMLESS_INTENTS and not _STARTS_NEGATED.search(text)
    if not (known_contact or harmless or _trusted(d) or _direct(d, text)):
        return _ask_back(ctx, d, params, "D")
    fired = _fire_after_readback(ctx, intent, text, params)
    if fired is None:
        return Reply(intent=intent, lane="D", outcome="cancelled", error_code="superseded")
    return Reply(speech=[fired[0]], intent=intent, lane="D", on_audio_start=fired[1], params=params,
                 awaits_action=True)


async def _dispatch(ctx: TurnContext, d: Decision, text: str) -> Reply:
    lane = d.lane
    if lane == "A":
        return await _lane_a(ctx, d, text)
    if lane == "B":
        return await _lane_b(ctx, d, text)
    if lane == "C":
        return await _lane_c(ctx, d, text)
    return await _lane_d(ctx, d, text)


async def _hearfix(ctx: TurnContext, text: str) -> Reply | None:
    """Câu rơi vào `chat` mà nghe giống một lệnh bị STT nghe sai (V2, `pipeline/hearfix.py`).

    Không bao giờ nói câu chung "Tôi chưa hiểu ý bạn": khớp mạnh thì chạy luôn (lệnh không tác dụng phụ / dừng-tắt) hoặc
    hỏi xác nhận bằng đoán tốt nhất (lệnh có tác dụng phụ); khớp yếu thì đọc lại điều nghe được kèm vài lựa chọn.
    """
    sug = hearfix.suggest(text, ctx.device_state)
    if sug is None:
        return None
    logger.info("hearfix: %s %s (%.2f)%s", sug.kind, sug.intent, sug.prob,
                f" {sug.options}" if sug.kind == "options" else "")
    ctx.cancel_speculation()
    if sug.kind == "options":
        return Reply(speech=[hearfix.options_question(text, sug.options)], intent="chat", lane="A",
                     reprompt=["hearfix"])
    if sug.kind == "act":
        d = Decision(sug.intent, source="hearfix", backend="hearfix", confidence=sug.prob)
        if sug.intent in _ALERTS:
            return await _route_alert(ctx, d, text)
        return await _dispatch(ctx, d, text)
    try:
        params = await phone.extract(sug.intent, text)
    except Exception:  # noqa: BLE001 — trích lỗi thì hỏi chung ("Bạn muốn gọi điện phải không?")
        params = {}
    if sug.intent == "music_play" and not music.names_a_song(params.get("song")):
        return _ask_song(ctx)
    phone.set_pending_confirm(ctx.device, sug.intent, params)
    return Reply(speech=[phone.ask_confirm(sug.intent, params)], intent=sug.intent, lane="D", params=params,
                 reprompt=["hearfix"])


async def route(ctx: TurnContext, d: Decision, text: str) -> Reply:
    if d.source == "no_speech":
        return Reply(cues=["no_speech"])

    ringing = phone.ringing_intent(text) if ctx.sim_ringing and ctx.sim_ringing() else None
    if ringing and device_ctx.per_device.get():
        ctx.cancel_speculation()
        return Reply(speech=phone.speech(ringing, text, {}), intent=ringing, lane="D", awaits_action=True)
    if d.intent in ("call_answer", "call_reject"):
        # The classifier cannot authorize a phone action outside an incoming SIM call.
        d = Decision("chat")

    if intent_early.is_ride_request(text):
        phone.clear_pending(ctx.device)
        ctx.cancel_speculation()
        return Reply(speech=[RIDE_UNAVAILABLE], intent="chat", lane="A")

    if d.source == "keyword-clock":
        phone.clear_pending(ctx.device)
        ctx.cancel_speculation()
        return Reply(speech=[chat.clock_answer(text)], intent="chat", lane="A")

    if intent_early.is_location_question(text):
        phone.clear_pending(ctx.device)
        ctx.cancel_speculation()
        line = await asyncio.to_thread(chat.where_am_i)
        return Reply(speech=[line], intent="chat", lane="A")

    # Câu hỏi mới không điền vào chỗ trống của một hành động đang chờ.
    if intent_early.is_feature_question(text):
        phone.clear_pending(ctx.device)
        return await _lane_a(ctx, replace(d, intent="chat", needs_web=False), text)

    if d.intent == "hazard" and d.go_action == "question":
        phone.clear_pending(ctx.device)
        return await _lane_a(ctx, d, text)

    if d.intent in ("chat", "music_play") and _NO_MORE_MUSIC.fullmatch(text.lower().strip(" .!?")):
        ctx.cancel_speculation()
        phone.clear_pending(ctx.device)
        return await _lane_d(ctx, Decision("music_stop"), text, params={})

    if d.intent == "ocr" and ctx.device_state.get("navigating"):
        words = hearfix.fold(_BARE_NOISE.sub(" ", text.lower()))
        if _NAV_STOP_SOUND.fullmatch(words):
            ctx.cancel_speculation()
            phone.clear_pending(ctx.device)
            return await _lane_d(ctx, Decision("nav_stop", source="stateful-nav-stop"), text)
    if (d.lane in ("A", "B") and conversation.is_followup(d.followup)
            and not _REPEAT_OCR.match(text.strip()) and _OCR_INFERENCE.search(text.strip())
            and conversation.last_ocr(ctx.context_turns)):
        phone.clear_pending(ctx.device)
        return await _lane_a(ctx, replace(d, intent="chat", needs_web=False), text)

    if d.lane == "D" and conversation.is_followup(d.followup):
        ctx.phone_context = conversation.context_for(d.intent, d.followup, ctx.context_turns)

    if music.is_generic_request(text) and d.intent in ("chat", "music_play"):
        ctx.cancel_speculation()
        phone.clear_pending(ctx.device)
        return _ask_song(ctx)

    contact_question = phone.take_contact_question(ctx.device)
    if contact_question is not None:
        rule = intent_early.keyword_rule(text)
        explicit = phone.explicit_contact_intent(text)
        same_retry = contact_question.retry and explicit == contact_question.intent
        is_new_command = not same_retry and (explicit or rule and Decision(*rule).lane != "A")
        if not is_new_command and not _CHAT_REQUEST.match(text):
            ctx.cancel_speculation()
            return await _reply_to_contact(ctx, contact_question, text)

    # Lời đáp có/không đứng một mình chỉ có nghĩa khi còn câu hỏi đang chờ.
    if (phone.is_bare_reply(text) and not phone.has_pending(ctx.device)
            and not answers_alert_choice(ctx)):
        ctx.cancel_speculation()
        # Không phải một lần dùng (lệnh vừa huỷ đã được đếm ở lượt của nó).
        if pending_action.take_recent_cancel(ctx.device) and phone.is_no(text):
            return Reply(speech=[CANCELLED_MESSAGE], intent="chat", lane="A", counted=False)
        expired = phone.expired_question(ctx.device)
        if expired is not None:
            phone.clear_pending(ctx.device)
            logger.info("lời đáp tới sau hạn chờ câu hỏi %s", expired)
            return Reply(speech=[EXPIRED_MESSAGE], intent=expired, lane=Decision(expired).lane, outcome="cancelled")
        logger.info("lời đáp có/không không có câu hỏi chờ")
        return Reply(speech=[NO_QUESTION_MESSAGE], intent="chat", lane="A", counted=False)

    # Lượt trước hỏi "... phải không?": câu này là có/không.
    confirm = phone.take_pending_confirm(ctx.device)
    dropped_confirm = None
    if confirm is not None:
        intent, params = confirm
        if choices := params.get("walking_options"):
            chosen = phone.walking_selection(text, choices)
            if chosen is not None:
                ctx.cancel_speculation()
                return await _lane_d(ctx, Decision(intent, source="confirmed"), text, {
                    "destination": chosen.name, "walking_choice": chosen,
                })
            if phone.is_bare_reply(text) or d.intent == intent and not _EXPLICIT_COMMAND[intent].search(text):
                ctx.cancel_speculation()
                return Reply(speech=["Chưa chọn được điểm đến."], intent=intent, lane="D", outcome="cancelled")
        answer = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
        yes = (
            phone.is_yes(text)
            or (intent in _REPEAT_CONFIRMS and (d.intent == intent or bool(
                _CONFIRM_VERB.get(intent) and _CONFIRM_VERB[intent].fullmatch(answer))))
            or (intent in _FUZZY_CONFIRMS and phone.is_fuzzy_yes(text))
        )
        if yes and not phone.is_yes(text):
            logger.info("nhận '%s' là đồng ý cho %s", text, intent)
        if yes and not choices:
            ctx.cancel_speculation()
            d = Decision(intent, source="confirmed", backend="gemma", confidence=1.0)
            if intent in _ALERTS:
                return await _lane_c(ctx, d, text)
            if intent in phone.STOP_QUESTIONS:
                return await _lane_d(ctx, d, text)
            return await _lane_d(ctx, d, text, params)
        if phone.is_no(text) or phone.is_cancel(text):
            ctx.cancel_speculation()
            if intent in phone.STOP_QUESTIONS or intent in _ALERTS:
                return Reply(speech=[KEEP_MESSAGE], intent=intent, lane=Decision(intent).lane, outcome="cancelled")
            return Reply(speech=["Đã huỷ."], intent=intent, lane="D", outcome="cancelled")
        # Câu khác: bỏ lệnh chờ, xử lý như lượt mới.
        dropped_confirm = intent
    if (dropped_confirm is not None and d.intent == dropped_confirm and dropped_confirm in _EXPLICIT_COMMAND
            and not _EXPLICIT_COMMAND[dropped_confirm].search(text)):
        logger.info("bỏ %s: câu sau câu hỏi xác nhận không có lệnh rõ -> chat", dropped_confirm)
        phone.clear_pending(ctx.device)
        d = replace(d, intent="chat", needs_web=False, source="model")

    if d.source != "keyword-chat":
        alert = await _route_alert(ctx, d, text)
        if alert is not None:
            return alert

    # Làn A gồm cả lời đáp tự do lẫn yêu cầu mới rõ nghĩa. Đừng biến lời yêu cầu thành lời nhắn/điểm đến.
    slot_reply = False
    if d.lane == "A" and not d.needs_web and phone.has_pending(ctx.device):
        rule = intent_early.keyword_rule(text)
        slot_reply = not _CHAT_REQUEST.match(text) and (rule is None or Decision(*rule).lane == "A")

    # Lượt trước hỏi "Bạn muốn nhắn gì cho mẹ?": câu này (không phải lệnh khác) là lời nhắn; vẫn đọc lại + cửa sổ huỷ.
    body_for = phone.take_pending_message(ctx.device)
    if body_for is not None:
        if phone.is_no(text):
            ctx.cancel_speculation()
            return Reply(speech=["Đã huỷ."], intent="message_send", lane="D", outcome="cancelled")
        rule = intent_early.keyword_rule(text)
        if (
            text.strip() and not d.needs_web and d.intent in ("", "chat", "message_send")
            and not _CHAT_REQUEST.match(text)
            and (rule is None or Decision(*rule).lane == "A")
        ):
            ctx.cancel_speculation()
            d = Decision("message_send", source="confirmed", backend="gemma", confidence=1.0)
            return await _lane_d(ctx, d, text, {**body_for, "text": phone._clean_text(text)})

    explicit = phone.explicit_contact_intent(text)
    if (explicit and not d.needs_web and phone_contacts.cached(ctx.device) is not None
            and d.intent in ("", "chat", explicit) and not hearfix.is_past_narrative(text)):
        return await _lane_d(ctx, Decision(explicit, source="phone-book"), text)

    if not d.intent:
        return Reply(cues=["system_busy"])

    # Lượt trước hỏi "Bạn muốn đi đâu?": câu này chính là câu trả lời.
    pending = phone.take_pending(ctx.device)
    if pending is not None and phone.is_cancel(text):
        ctx.cancel_speculation()
        return Reply(speech=[CANCELLED_MESSAGE], intent=pending[0], lane="D", outcome="cancelled")
    if pending is not None and (d.intent == pending[0] or (slot_reply and d.source != "keyword-chat")):
        intent, slot = pending
        params = await _params(ctx, intent, text) if d.intent == intent else {}
        params.setdefault(slot, phone._clean(text))
        if not params.get(slot):
            params[slot] = phone._clean(text)
        if intent == "music_play":
            d = Decision(intent, source="model", backend="gemma", confidence=1.0)
        elif intent in phone.SELF_ONLY_INTENTS:
            # Người dùng vừa trả lời đúng câu hỏi điểm đến/bài hát và sẽ nghe đọc lại + có cửa sổ huỷ: hỏi thêm
            # "... phải không?" là hai câu hỏi cho một lệnh chỉ mở ứng dụng trên máy của chính họ.
            d = Decision(intent, source="confirmed", backend="gemma", confidence=1.0)
        else:
            # Gọi/nhắn tới người khác: điền chỗ trống bằng câu nói tự do -> không tin cậy, ép hỏi xác nhận.
            d = Decision(intent, source=d.source)
        ctx.cancel_speculation(keep_params=True)
        return await _lane_d(ctx, d, text, params)

    if d.intent in ("ocr", "ask") and _BARE_REFERENCE.fullmatch(text.lower().strip(" .!?")):
        reread_without_command = d.intent == "ocr" and d.ocr_mode == "reread"
        ask_without_context = (
            d.intent == "ask" and image_buffer.get(ctx.device, ctx.turn_id) is None
            and not any(turn.intent in general.VISION_INTENTS for turn in ctx.context_turns)
        )
        if reread_without_command or ask_without_context:
            return await _lane_a(ctx, replace(d, intent="chat", needs_web=False), text)

    stop = _dropped_stop(ctx, d, text)
    if stop is not None:
        # Tên chức năng đang chạy mà thiếu động từ ("Dẫn đường", "Nhạc"): dừng luôn, không hỏi lại (09/12). Dừng nhầm
        # thì nói lại lệnh mở.
        ctx.cancel_speculation()
        logger.info("thiếu động từ khi việc đang chạy: dừng luôn %s", stop)
        return await _lane_d(ctx, Decision(stop, source="confirmed", backend="gemma", confidence=1.0), text)
    if (d.intent == "chat" and not d.needs_web and conversation.is_followup(d.followup)
            and _CONTINUE_SCENE.fullmatch(text.strip()) and ctx.capture is not None
            and ctx.capture.book.latest_image() is not None
            and conversation.context_for("ask", d.followup, ctx.context_turns)):
        d = replace(d, intent="ask")
    if (d.intent == "chat" and not d.needs_web and d.source != "keyword-chat"
            and not (d.source in ("model", "model-cache") and d.confidence_known
                     and (d.confidence >= 0.5 and hearfix.is_past_narrative(text)
                          or d.confidence >= 0.9 and hearfix.is_reported_or_long(text)))):
        fixed = await _hearfix(ctx, text)
        if fixed is not None:
            return fixed

    lane = d.lane
    ctx.cancel_speculation(keep_answer=lane == "A", keep_params=lane in ("C", "D"))
    return await _dispatch(ctx, d, text)
