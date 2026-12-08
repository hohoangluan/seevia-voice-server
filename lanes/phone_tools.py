"""Định nghĩa tham số làn D. Tool chỉ trích dữ liệu cho VH."""

NO_CONTACT = "KHÔNG_CÓ"

_FIELDS = {
    "contact_name": {
        "type": "string",
        "description": 'người cần gọi hoặc nhận tin nhắn, đúng như người dùng nói: tên hoặc từ chỉ quan hệ (vd. '
                       '"mẹ", "anh Nam", "người thân", "bác sĩ")',
    },
    "destination": {
        "type": "string",
        "description": 'tên/địa chỉ điểm đến, đúng như người dùng nói, kể cả khi chung chung (vd. "địa chỉ này", "nhà")',
    },
    "text": {
        "type": "string",
        "description": 'nội dung lời nhắn muốn gửi, đúng như người dùng nói, KHÔNG gồm phần "nhắn cho X"; '
                       'để chuỗi rỗng nếu chưa nói nội dung (vd. "nhắn tin cho mẹ")',
    },
    "song": {
        "type": "string",
        "description": 'tên bài hát, ca sĩ hoặc thể loại nhạc, đúng như người dùng nói (vd. "nhạc trữ tình")',
    },
    "confirm": {"type": "boolean", "description": "đồng ý hay huỷ chuyến xe"},
    "volume": {"type": "integer", "minimum": 0, "maximum": 100, "description": "mức âm lượng phần trăm"},
    "direction": {"type": "string", "enum": ["up", "down"], "description": "hướng chỉnh âm lượng"},
}

# Mỗi dòng chứa mô tả, các trường và các trường bắt buộc. Các thao tác dùng luật
# vẫn có hợp đồng tham số, nhưng không gửi tool lên LLM.
_TOOLS = {
    "contact_call": ("Trích người cần gọi", ("contact_name",), ("contact_name",)),
    "message_send": ("Trích người nhận và nội dung tin nhắn", ("contact_name", "text"), ("contact_name", "text")),
    "message_read": ("Đọc tin nhắn chưa đọc", (), ()),
    "emergency_call": ("Gọi người thân khẩn cấp đã cài", (), ()),
    "nav_start": ("Trích điểm đến đi bộ", ("destination",), ("destination",)),
    "nav_stop": ("Dừng dẫn đường", (), ()),
    "ride_quote": ("Trích điểm đến của chuyến xe", ("destination",), ("destination",)),
    "ride_confirm": ("Xác nhận hoặc huỷ chuyến xe", ("confirm",), ("confirm",)),
    "music_play": ("Trích nhạc muốn nghe", ("song",), ("song",)),
    "music_stop": ("Dừng nhạc", (), ()),
    "music_volume": ("Chỉnh âm lượng", ("volume", "direction"), ()),
}


def extraction_slots(intent: str) -> tuple[str, ...]:
    spec = _TOOLS.get(intent)
    return tuple(slot for slot in spec[1] if slot in {"contact_name", "text", "destination", "song"}) if spec else ()


def slot_description(slot: str) -> str:
    return _FIELDS[slot]["description"]


def json_schema(intent: str) -> dict:
    """Khung cũ của prompt JSON, dùng cùng định nghĩa trường với tool."""
    slots = extraction_slots(intent)
    return {"type": "object", "properties": {slot: {"type": _FIELDS[slot]["type"]} for slot in slots},
            "required": list(slots)}


def tool_for(intent: str, book: list[str] | None = None) -> dict:
    description, slots, required = _TOOLS[intent]
    props = {slot: dict(_FIELDS[slot]) for slot in slots}
    required = list(required)
    if "contact_name" in props:
        props["contact_heard"] = props.pop("contact_name")
        props["contact_heard"]["description"] += ". Ghi nguyên tên nghe được dù người đó không có trong danh bạ."
        props["contact"] = {
            "type": "string",
            "description": "Tên hoặc bí danh khớp người vừa nghe.",
        }
        if book:
            props["contact"]["enum"] = [*dict.fromkeys([*book, NO_CONTACT])]
            props["contact"]["description"] += f" Chọn {NO_CONTACT} khi không khớp. Không chọn người gần nhất."
            required.append("contact")
        else:
            props["contact"]["description"] += " Lặp lại tên nghe được nếu chưa có danh bạ."
        required[required.index("contact_name")] = "contact_heard"
    return {"type": "function", "function": {
        "name": intent,
        "description": description,
        "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False},
    }}
