"""Định nghĩa tham số làn D. Tool chỉ trích dữ liệu cho VH."""

from lanes.contact_names import UNKNOWN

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
    # 16/12 kính thật: "bật bài trước mặt tôi nơi này có anh của sơn tùng mt" chép nguyên văn không khớp Spotify.
    # Hai trường chuẩn hoá dưới đây chỉ dùng để tra bài; `song` vẫn là nguyên văn để dự phòng.
    "song_title": {
        "type": "string",
        "description": "tên bài hát chuẩn, đúng chính tả tiếng Việt có dấu",
    },
    "artist": {
        "type": "string",
        "description": "tên ca sĩ chuẩn",
    },
    "volume": {"type": "integer", "minimum": 0, "maximum": 100, "description": "mức âm lượng phần trăm"},
    "direction": {"type": "string", "enum": ["up", "down"], "description": "hướng chỉnh âm lượng"},
}

_TOOL_DESCRIPTIONS = {
    "destination": (
        "Chỉ chép nguyên văn cụm nơi đến trong câu, kể cả khi chỉ là một cụm chung chung. "
        "Nếu có nhiều phần, chỉ lấy cụm nơi đến cuối cùng. "
        "Bỏ phần yêu cầu chỉ đường và động từ đi, tới, đến, về ở đầu. "
        "Không tự bổ sung địa chỉ, tên địa danh hay tiền tố."
    ),
    "song": (
        "Tên bài hát, ca sĩ hoặc thể loại. Chép đúng cụm tên trong câu. "
        "Bỏ yêu cầu mở, phát, cho nghe và từ dẫn bài, bài hát, nhạc trước tên. "
        "Giữ từ nhạc nếu thuộc chính tên bài hoặc tên thể loại quen dùng."
    ),
    "song_title": (
        "Nếu nhận ra một bài hát cụ thể: tên bài viết chuẩn như trên Spotify, đúng chính tả, có dấu "
        "(vd. \"Nơi Này Có Anh\", \"Chúng Ta Của Hiện Tại\"). Bỏ từ đệm cuối câu (coi, đi, nha, giùm, với) và cụm "
        "nghe nhầm không thuộc tên bài. Không phải bài cụ thể (thể loại, \"nhạc buồn\") hoặc không chắc thì để rỗng."
    ),
    "artist": (
        "Tên ca sĩ viết chuẩn như trên Spotify (vd. \"sơn tùng em tê pê\" -> \"Sơn Tùng M-TP\") khi người dùng có nói "
        "ca sĩ. Không nói ca sĩ thì để rỗng."
    ),
}

# Mỗi dòng chứa mô tả, các trường và các trường bắt buộc. Các thao tác dùng luật
# vẫn có hợp đồng tham số, nhưng không gửi tool lên LLM.
_TOOLS = {
    "contact_call": ("Trích người cần gọi", ("contact_name",), ("contact_name",)),
    "message_send": ("Trích người nhận và nội dung tin nhắn", ("contact_name", "text"), ("contact_name", "text")),
    "call_answer": ("Nghe cuộc gọi SIM đang đổ chuông", (), ()),
    "call_reject": ("Từ chối cuộc gọi SIM đang đổ chuông", (), ()),
    "message_read": ("Đọc tin nhắn chưa đọc", (), ()),
    "emergency_call": ("Gọi người thân khẩn cấp đã cài", (), ()),
    "nav_start": ("Trích đúng cụm chỉ nơi đến trong câu, bỏ động từ chỉ đường", ("destination",), ("destination",)),
    "nav_stop": ("Dừng dẫn đường", (), ()),
    "music_play": ("Trích nhạc muốn nghe", ("song", "song_title", "artist"), ("song",)),
    "music_stop": ("Dừng nhạc", (), ()),
    "music_volume": ("Chỉnh âm lượng", ("volume", "direction"), ()),
}


def extraction_slots(intent: str) -> tuple[str, ...]:
    spec = _TOOLS.get(intent)
    return tuple(slot for slot in spec[1] if slot in {"contact_name", "text", "destination", "song"}) if spec else ()


def optional_slots(intent: str) -> tuple[str, ...]:
    """Trường tool không bắt buộc (chỉ đường tool, không vào khung JSON cũ): tên bài/ca sĩ chuẩn để tra Spotify."""
    spec = _TOOLS.get(intent)
    return tuple(slot for slot in spec[1] if slot in {"song_title", "artist"}) if spec else ()


def slot_description(slot: str) -> str:
    return _FIELDS[slot]["description"]


def json_schema(intent: str) -> dict:
    """Khung cũ của prompt JSON, dùng cùng định nghĩa trường với tool."""
    slots = extraction_slots(intent)
    return {"type": "object", "properties": {slot: {"type": _FIELDS[slot]["type"]} for slot in slots},
            "required": list(slots)}


def tool_for(intent: str, book: list[str] | None = None, *, phone_book: bool = False) -> dict:
    description, slots, required = _TOOLS[intent]
    props = {slot: dict(_FIELDS[slot]) for slot in slots}
    for slot in props.keys() & _TOOL_DESCRIPTIONS.keys():
        props[slot]["description"] = _TOOL_DESCRIPTIONS[slot]
    required = list(required)
    if "contact_name" in props:
        props["contact_heard"] = props.pop("contact_name")
        props["contact_heard"]["description"] += ". Ghi nguyên tên nghe được dù người đó không có trong danh bạ."
        props["contact"] = {
            "type": "string",
            "description": "Tên hoặc bí danh khớp người vừa nghe.",
        }
        if phone_book:
            props["contact"]["description"] = (
                f"Chép một tên hiển thị chính xác từ danh bạ nếu chắc chắn. Nếu mơ hồ hoặc không có ai, trả {UNKNOWN}."
            )
            props["candidates"] = {
                "type": "array", "maxItems": 3, "items": {"type": "string"},
                "description": "0–3 tên chính xác trong danh bạ khi contact là UNKNOWN. Không có ai thì [].",
            }
            required.extend(("contact", "candidates"))
        elif book:
            props["contact"]["enum"] = [*dict.fromkeys([*book, NO_CONTACT])]
            props["contact"]["description"] += f" Chọn {NO_CONTACT} khi không khớp. Không chọn người gần nhất."
            if intent == "contact_call":
                props["contact"]["description"] += " Nếu nhiều người chung một bí danh, chọn chính bí danh đó."
            required.append("contact")
        else:
            props["contact"]["description"] += " Lặp lại tên nghe được nếu chưa có danh bạ."
        required[required.index("contact_name")] = "contact_heard"
    return {"type": "function", "function": {
        "name": f"extract_{intent}",
        "description": description,
        "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False},
    }}
