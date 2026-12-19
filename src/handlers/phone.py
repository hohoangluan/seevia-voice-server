import logging
from collections.abc import Iterator

from handlers.action_flow import run_action
from handlers.result_speech import SMS_READ_FAILURE, speak_result
from live import messages, phone_events
from pipeline import device_ctx
from services import phone_contacts

logger = logging.getLogger("blind_assist")

_ASK_CONTACT = "Bạn muốn gọi cho ai?"
_CONNECTING = "Đang kết nối cuộc gọi, bạn chờ một chút."

_EMERGENCY_ACK = "Đang kích hoạt cuộc gọi khẩn cấp."
_EMERGENCY_FAILURE = "Chưa gọi khẩn cấp được. Bạn thử nói lại ngay nhé."
_EMERGENCY_PROGRESS = (
    "Đang gọi người thân khẩn cấp, bạn giữ máy.",
    "Vẫn đang kết nối cuộc gọi khẩn cấp, bạn giữ máy.",
)

MSG_NONE = "Không có tin nhắn mới."
_MSG_ASK_NAME = "Bạn muốn nhắn cho ai?"

# Lời báo khi đọc hộp thư điện thoại.
_SMS_READ_ACK = "Đang lấy tin nhắn từ điện thoại."
_SMS_READ_LIMIT = 3
SMS_MAX = 320  # giới hạn của AB cho contact/sms
SMS_TOO_LONG = f"Chưa gửi. Nói lại tên người nhận và lời nhắn tối đa {SMS_MAX} ký tự nhé."
_SIM_NOT_FOUND_GENERIC = "Không tìm thấy người này trong danh bạ."
# STT hay nghe "em iu" thành "em yêu": quy về tên có sẵn trong danh bạ demo.
_SIM_ALIASES = {"em yêu": "em iu"}

# Câu cố định của module này, để `pipeline/phrases.py` dựng sẵn audio. Riêng
# nhóm khẩn cấp thì dựng sẵn là bắt buộc chứ không phải tối ưu: đó là lúc không
# được để người dùng chờ thêm một giây nào cho việc tổng hợp giọng.
STATIC_SPEECH: tuple[str, ...] = (
    _ASK_CONTACT,
    _CONNECTING,
    _EMERGENCY_ACK,
    _EMERGENCY_FAILURE,
    *_EMERGENCY_PROGRESS,
    MSG_NONE,
    _MSG_ASK_NAME,
    SMS_TOO_LONG,
    _SMS_READ_ACK,
)


def handle_contact(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    params = params or {}
    name = params.get("contact_name")

    # Không gọi bừa: fallback "người thân" trước đây khiến một câu nghe nhầm
    # thành contact_call vẫn đi tra danh bạ với một cái tên không ai nói ra.
    if not name:
        yield _ASK_CONTACT
        return

    exact = bool(params.get("phone_book"))
    payload = {"name": name if exact else _sim_name(name)}
    if params.get("number_tail"):
        payload["number_tail"] = params["number_tail"]
    yield from run_action(
        "contact_call",
        "api/v1/service/contact/call",
        payload,
        ack=None if exact else f"Đang tìm số của {name}.",
        failure=f"Chưa gọi được cho {name}. Bạn thử lại nhé.",
        progress=(
            f"Vẫn đang tìm {name} trong danh bạ.",
            _CONNECTING,
        ),
    )


def _sim_name(name: str) -> str:
    """Đổi biệt danh STT hay nghe nhầm về tên trong danh bạ điện thoại."""
    return _SIM_ALIASES.get(" ".join(name.lower().split()), name)


def handle_message_sms(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    """Nhắn SMS qua danh bạ điện thoại (kênh SIM). Chạy sau câu đọc lại "Nhắn cho {name}: {text}." + cửa sổ huỷ.

    Lỗi (CONTACT_NOT_FOUND, MULTIPLE_CONTACTS_FOUND, SMS_PERMISSION_DENIED...) do `speak_result` nói theo mã."""
    params = params or {}
    name = (params.get("contact_name") or "").strip()
    if not params.get("phone_book"):
        name = _sim_name(name)
    text = (params.get("text") or "").strip()
    if len(text) > SMS_MAX:
        yield SMS_TOO_LONG
        return
    if not name:
        yield _MSG_ASK_NAME
        return
    if not text:
        from lanes import phone as lane  # nhập muộn: lanes.phone nhập module này

        lane.set_pending_body(device_ctx.current.get(), name)
        yield lane.body_question(name)
        return
    payload = {"name": name, "text": text}
    if params.get("number_tail"):
        payload["number_tail"] = params["number_tail"]
    for piece in run_action(
        "contact_sms",
        "api/v1/service/contact/sms",
        payload,
        ack=f"Đang nhắn cho {name}.",
        failure=f"Không gửi được tin nhắn cho {name}, vui lòng thử lại.",
        progress=(f"Vẫn đang nhắn cho {name}.",),
    ):
        yield f"Không có {name} trong danh bạ." if piece == _SIM_NOT_FOUND_GENERIC else piece


def handle_call_answer(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    yield from run_action(
        "call_answer", "api/v1/service/call/answer", {}, ack=None,
        failure="Chưa nghe máy được. Bạn thử lại nhé.",
    )


def handle_call_reject(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    yield from run_action(
        "call_reject", "api/v1/service/call/reject", {}, ack=None,
        failure="Chưa từ chối được cuộc gọi. Bạn thử lại nhé.",
    )


def handle_message_read_sim(
    image: bytes, command_text: str, params: dict | None = None,
) -> Iterator[str]:
    """`params["sources"]`: {nguồn: số tin} vừa báo (live/phone_events.py) thì chỉ đọc các tin đó. Không có thì đọc mọi tin chưa đọc."""
    sources = (params or {}).get("sources")
    try:
        yield from run_action(
            "sms_read",
            "api/v1/service/messages/sms/read",
            {},
            ack=_SMS_READ_ACK,
            failure=SMS_READ_FAILURE,
            result_timeout=20,
            render_result=lambda data: _read_sms_result(data, sources),
        )
    except Exception:  # noqa: BLE001 - lỗi provider có thể chứa nội dung tin
        logger.warning("Không lấy được kết quả đọc SMS")
        yield SMS_READ_FAILURE


def _read_sms_result(data: dict | None, sources: dict[str, int] | None = None) -> Iterator[str]:
    if data is None or data.get("request_state") != "succeeded":
        yield speak_result("sms_read", data)
        return

    result = data.get("result")
    inbox = result.get("messages") if isinstance(result, dict) else None
    if not isinstance(inbox, list) or len(inbox) > 20:
        yield SMS_READ_FAILURE
        return

    unread = {}
    device = device_ctx.current.get()
    for item in inbox:
        if not isinstance(item, dict) or not item.get("id") or any(
            not isinstance(item.get(field), str) for field in ("id", "from", "text", "received_at")
        ):
            yield SMS_READ_FAILURE
            return
        if sources and phone_events.source(item) not in sources:
            continue
        key = messages.sms_key(device, item["id"])
        unread.setdefault(key, item)

    for key in messages.spoken_sms(unread):
        del unread[key]

    if sources:
        left = dict(sources)
        for key, item in list(unread.items()):  # mới nhất trước
            name = phone_events.source(item)
            if left[name] <= 0:
                del unread[key]
            left[name] -= 1
    if not unread:
        yield MSG_NONE
        return
    selected = list(unread.items())[:_SMS_READ_LIMIT]
    for key, item in reversed(selected):
        yield messages.SmsUtterance(
            messages.speech(item["from"], item["text"], item.get("app"), item.get("title"), bool(item.get("group"))), key)
    if remaining := len(unread) - len(selected):
        yield f"Còn {remaining} tin nữa."


def handle_emergency(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    name = (params or {}).get("contact_name")

    def render(data: dict | None) -> Iterator[str]:
        result = (data or {}).get("result")
        # Điện thoại báo số đã gọi (3 số cuối). Chỉ đọc tên khi số đó đúng là của người này.
        if name and isinstance(result, dict) and result.get("contact") in (
                phone_contacts.cached(device_ctx.current.get()) or {}).get(name, ()):
            data = {**data, "result": {**result, "contact": name}}
        yield speak_result("emergency_call", data)

    # Không có số nào đi kèm: app gọi liên hệ khẩn cấp đã cài, không bao giờ quay số do câu nói đưa vào (không 115).
    yield from run_action(
        "emergency_call",
        "api/v1/service/emergency/call",
        {},
        ack=_EMERGENCY_ACK,
        failure=_EMERGENCY_FAILURE,
        progress=_EMERGENCY_PROGRESS,
        render_result=render,
    )
