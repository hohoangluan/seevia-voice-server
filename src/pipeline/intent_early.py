"""Early Intent (§7.2) + intent cuối (§7.3).

Đoán sớm trên partial CHỈ để prewarm. Hai tầng:
1. luật từ khoá — 0 ms, chạy trên mọi partial;
2. bộ phân loại (`pipeline/intent_classifier.py`: Gemma UIT, Clef dự phòng) trên
   partial khi partial >= 3 từ và đứng yên 300 ms; tối đa 2 lượt mỗi turn.

Intent cuối: bộ phân loại trên bản ghi cuối. Người dùng thường nói xong rồi mới
nhả nút, nên partial đứng yên cuối cùng hay TRÙNG bản ghi cuối — lúc đó dùng lại
đúng kết quả đã có (hoặc đang chạy), bỏ hẳn một lượt mạng khỏi đường chờ.
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass

import config
from handlers.chat import clock_answer
from live.find_target import is_object_request
from pipeline import intent_classifier as classifier

logger = logging.getLogger("blind_assist")

# intent -> làn (§8). `ocr` reread đi làn A, xử lý ở router.
LANE = {
    "chat": "A", "space": "A", "ask": "A", "hazard": "A",
    "ocr": "B", "money": "B", "find": "B",
    "nav_start": "D", "nav_stop": "D", "alert_on": "C", "alert_off": "C",
    "call_answer": "D", "call_reject": "D", "contact_call": "D", "emergency_call": "D", "message_send": "D", "message_read": "D",
    "music_play": "D", "music_stop": "D", "music_volume": "D",
}

# Chỉ bắt lời kể/phủ định khi dấu hiệu ngữ cảnh đứng trước hành động, không bắt trong nội dung lời nhắn.
_NON_COMMAND = (
    r"^(?:(?:hôm qua|hồi bé|sáng nay|chiều nay|tối qua) )?(?:tôi |mình |em |con )?"
    r"(?:(?:đã |vừa |từng |quên |chưa |không |chẳng |đừng )"
    r"(?:(?:muốn|định|thể|biết|cần) )?"
    r"(?:trả lời (?:tin nhắn|lời nhắn)|nhắn (?:tin|cho)|gửi (?:tin|lời nhắn)|gọi (?:điện|cho)|"
    r"đặt (?:xe|chuyến)|(?:dẫn|chỉ) đường)"
    # Nhạc/cảnh báo: chỉ câu kể quá khứ. "Đừng phát nhạc nữa" lúc đang phát là lệnh DỪNG -> để bộ phân loại quyết.
    r"|(?:đã |vừa |từng |quên |chưa )(?:bật|tắt|phát|mở|nghe) (?:nhạc|cảnh báo))"
    # Lời người nói tự kể việc sắp làm, kể cả khi mở đầu bằng tên người nghe.
    r"|^(?:\w+(?: \w+){0,2} ơi[, ]+)?(?:lát nữa|chút nữa|tí nữa|ngày mai) "
    r"(?:tôi|mình|em|con) (?:sẽ )?(?:gọi|nhắn) (?!giúp |giùm )[\w ]{1,60}[.?!]*$"
    r"|^nhạc [\w ]{1,60} (?:khác|so với)|^so sánh (?:nhạc|bài hát)"
    r"|^(?:bật|tắt|mở) (?:chức năng |chế độ )?cảnh báo(?: vật cản)? "
    r"(?:là gì|nghĩa là gì|để làm gì|hoạt động (?:ra sao|thế nào))"
)
_FIND_VISUAL = (
    r"^(?:hãy |xin |làm ơn )?tìm (?:giúp |giùm )?(?:cho )?(?:tôi |mình )?"
    r"(?:cái|chiếc|đồ vật|hình (?:tròn|vuông|tam giác|chữ nhật))"
)
_EXPLICIT_FIND = re.compile(_FIND_VISUAL + r"\b")
_NOT_VISUAL_FIND = (
    r"^(?:(?:tôi|mình|em|hãy) )?(?:đừng|khỏi|thôi|không(?: muốn| cần)?) (?:tìm|kiếm)(?! thấy)"
    r"|^(?:(?:bạn có thể|hãy|xin|làm ơn|tôi muốn) )?tìm (?:kiếm )?(?:thông tin|trên mạng|trên google)"
)

_SPEAKER = re.compile(r"\b(?:tui|tớ)\b")


def _plain(text: str) -> str:
    """Chữ thường, một khoảng trắng, "tui/tớ" thành "tôi" để mọi luật hiểu cách xưng miền Nam như nhau."""
    return _SPEAKER.sub("tôi", " ".join(text.lower().split()))


_CURRENT_LOCATION = re.compile(
    r"(?:(?:cho (?:tôi|mình|em) (?:biết|hỏi)|bạn có biết|bạn ơi|kính ơi) )?(?:(?:bây giờ|giờ|hiện tại|hiện giờ|lúc này) )?"
    r"(?:(?:(?:(?:tôi|mình|em|ta|chúng ta) )?(?:hiện )?đang|(?:tôi|mình)) (?:đứng )?ở (?:đâu|chỗ nào|khu nào|khu vực nào)(?: đây)?"
    r"|(?:đây|chỗ này|nơi này) là (?:đâu|chỗ nào|nơi nào|khu nào|khu vực nào))"
    r"(?: vậy| thế| nhỉ| ạ| rồi| nè| hả| ta| á| dậy| vầy| trời)*"
)


def is_location_question(text: str) -> bool:
    return _CURRENT_LOCATION.fullmatch(_plain(text).rstrip("?!.,…")) is not None


# Câu nhắc tới thứ đang ở quanh người hỏi: phải nhìn ảnh, dù bộ phân loại coi là trò chuyện (kính 17/12: "Cô gái trước
# mặt tôi là ai" -> chat, trả lời không nhìn ảnh).
_IN_VIEW = re.compile(
    r"\b(?:trước (?:mặt|mắt)|(?:phía trước|phía sau|bên (?:trái|phải|cạnh)|xung quanh|cạnh|trên tay) (?:của )?(?:tôi|mình|em)"
    r"|(?:tôi|mình|em) đang (?:cầm|nhìn)|trong (?:khung )?(?:ảnh|hình))\b"
)


def is_about_view(text: str) -> bool:
    return _IN_VIEW.search(_plain(text)) is not None


# Decision gộp mô tả cảnh vào ask. Chỉ tách lại khi cả câu hỏi về cảnh hiện tại.
# Khớp riêng "có gì", "trước mặt" sẽ lấy cả câu đọc biển, tìm đồ và kiểm tra lối đi.
_VIEW = r"(?:(?:phía )?trước (?:mặt|mắt)|phía trước|xung quanh|chung quanh|quanh đây)(?: tôi| mình)?"
_ROOM = r"(?:(?:căn )?phòng(?: này)?|khu vực này)"
_SCENE = rf"(?:không gian|khung cảnh|quang cảnh|cảnh vật|cảnh)(?: (?:này|hiện tại|bên ngoài|{_VIEW}))?"
_OBJECTS = r"(?:(?:những|các) )?(?:đồ vật|vật thể|đồ đạc|vật dụng|đồ dùng|mọi thứ)"
_PLEASE = r"(?: (?:giúp|giùm|cho)(?: tôi| mình)?)?"
_WHATS_HERE = r"(?:đang )?có (?:những )?(?:(?:vật|đồ|đồ đạc|cái|cảnh) )?gì"
_SCENE_REQUEST = re.compile(
    r"(?:(?:kính|bạn) ơi )?(?:bạn |kính )?(?:hãy |có thể |xin |làm ơn )?"
    rf"(?:(?:mô tả|miêu tả|tả)(?: lại)?{_PLEASE} (?:{_SCENE}|{_VIEW}|(?:toàn bộ )?{_ROOM})"
    rf"|(?:đọc tên|kể tên|liệt kê|cho biết|mô tả){_PLEASE} {_OBJECTS} (?:{_VIEW}|trong {_ROOM}|trong tầm nhìn)"
    rf"|(?:nhìn|quét|xem|soát|đọc vị|cho biết|cho tôi biết)(?: lại)?{_PLEASE} (?:xem |tổng thể )?{_SCENE}"
    rf"|(?:đọc|báo|cho biết|cho tôi biết|mô tả) (?:tình hình {_VIEW}|bố cục {_ROOM})"
    rf"|(?:(?:xem|nhìn|soát|cho biết)(?: lại)?{_PLEASE} (?:xem |coi )?)?"
    rf"(?:{_SCENE}|{_VIEW}|(?:trong )?{_ROOM}) "
    rf"(?:{_WHATS_HERE}|(?:như )?thế nào|ra sao|trống hay đông|có (?:ai|người|lối (?:ra|thoát)|cửa (?:ra|thoát hiểm)) không)"
    rf"|(?:nhìn(?: quanh)?|quét) xem (?:{_WHATS_HERE}|(?:tôi|mình) (?:đang )?(?:đứng |ngồi )?"
    r"(?:gần|cạnh|trước) (?:những |cái )?gì)"
    rf"|(?:{_WHATS_HERE}|cái gì)(?: ở)? {_VIEW})"
    rf"{_PLEASE}(?: vậy| thế| đi| xem| nhé| ạ| nhỉ| được không)*"
)


def is_scene_request(text: str) -> bool:
    words = " ".join(re.findall(r"\w+", text.casefold()))
    return bool(_SCENE_REQUEST.fullmatch(words))


_HELD_ITEM = re.compile(
    r"(?:(?:kính ơi|cho tôi hỏi) )?(?:tôi|mình|ta|em) (?:đang )?(?:cầm|nắm|giữ) "
    r"(?:cái |vật |thứ )?gì(?: thế| vậy| đấy| đây| ạ| nhỉ)*"
)
_ITEM_USE = re.compile(
    r"(?:cái|vật|thứ|chai|lọ|hộp|gói) (?:này|đó|kia) "
    r"(?:(?:có thể |có )?(?:dùng|ăn|uống) (?:được không|làm gì|để làm gì|thế nào|như thế nào)|"
    r"có (?:công dụng|tác dụng) gì)(?: thế| vậy| ạ| nhỉ)*"
)
_IMAGE_FOLLOWUP = re.compile(
    r"(?:(?:còn )?mặt (?:sau|trước|bên)(?: của (?:nó|cái này))? (?:có |nó )?(?:ghi|viết|in|có) (?:chữ )?gì|"
    r"(?:nó )?(?:dùng|uống|ăn) (?:để làm gì|làm gì|được không|như thế nào)|"
    r"nó (?:có |là )?(?:màu|vị|hãng|loại|thương hiệu) (?:gì|nào)|"
    r"(?:còn )?(?:hạn sử dụng|hạn dùng) (?:đến |tới )?(?:ngày nào|bao giờ|khi nào|ngày bao nhiêu))"
    r"(?: thế| vậy| ạ| nhỉ)*"
)


def is_held_item_question(text: str) -> bool:
    return bool(_HELD_ITEM.fullmatch(" ".join(re.findall(r"\w+", text.casefold()))))


def is_item_use_question(text: str) -> bool:
    return bool(_ITEM_USE.fullmatch(" ".join(re.findall(r"\w+", text.casefold()))))


def is_image_followup(text: str) -> bool:
    words = " ".join(re.findall(r"\w+", text.casefold()))
    return bool(_IMAGE_FOLLOWUP.fullmatch(words) or _ITEM_USE.fullmatch(words))


# Nhận câu hỏi về cách dùng kính, giữ các câu nhờ làm việc ngay như "gọi cho mẹ được không".
_FEATURE_WORDS = re.compile(
    r"\b(?:tính năng|chức năng|chế độ|cảnh báo|gọi|cấp cứu|sos|nhắn|tin nhắn|"
    r"đọc chữ|đọc sách|đọc tiền|nhận diện|chỉ đường|dẫn đường|đặt xe|nhạc|âm lượng)\b"
)
_FEATURE_HOW = re.compile(
    r"^(?:làm sao để|làm thế nào để|cách|các bước để|khi nào (?:thì )?nên)\b"
    r"|\b(?:bằng cách nào|thế nào|ra sao|để làm gì|thì sao)(?: vậy| ạ)?$"
    # "là gì" chỉ khi hỏi về tính năng: "Tin nhắn mới là gì?" là lệnh đọc tin.
    r"|\b(?:tính năng|chức năng|chế độ|cảnh báo(?: vật cản)?)\b.*\blà gì(?: vậy| ạ)?$"
)
# Hỏi khả năng của KÍNH ("Kính có đọc được tin nhắn không?"). Câu chủ ngữ người dùng ("Tôi gọi cho mẹ được
# không?") là lời nhờ lịch sự, và "Kính có tin nhắn mới không" là lệnh đọc tin: đều không thuộc đây.
_FEATURE_CAN = re.compile(
    r"^(?:(?:kính|nó|máy|thiết bị)(?: này| của tôi)? "
    r"(?:có thể|có hỗ trợ|có biết|có tính năng|có chức năng|có (?:\w+ ){1,6}?được)\b|"
    r"(?:tính năng|chức năng|chế độ)\b.+\bcó\b|"
    r"(?:(?:tôi|mình|em) )?(?:dùng|sử dụng|có thể nhờ) kính\b)"
    r".*\bkhông(?: ạ)?$"
)
_FEATURE_IF = re.compile(r"^nếu\b.+\bthì\b")
_MESSAGE_BODY = re.compile(
    r"^(?:(?:bạn có thể|bạn hãy|hãy|xin|làm ơn) )?"
    r"(?:nhắn|gửi (?:tin nhắn|lời nhắn))\b.+?\b(?:là|rằng)\b"
)


def is_feature_question(text: str) -> bool:
    words = " ".join(text.lower().split()).rstrip(" ?!.,")
    return bool(
        _FEATURE_WORDS.search(words)
        and not _MESSAGE_BODY.match(words)
        and (_FEATURE_HOW.search(words) or _FEATURE_IF.match(words) or _FEATURE_CAN.match(words))
    )


_RIDE_REQUEST = re.compile(
    r"^(?:(?:hãy|xin|làm ơn|bạn có thể|kính ơi|giúp tôi|tôi muốn|tôi cần|cần)\s+)*"
    r"(?:(?:đặt|gọi|kêu|hủy|huỷ|xác nhận đặt)\s+(?:(?:một|chiếc|cuốc|chuyến)\s+)*"
    r"(?:xe(?!\s+(?:cấp cứu|cứu thương)\b)|grab|taxi)|đặt chuyến (?:đi|tới|đến))\b",
    re.IGNORECASE,
)


def is_ride_request(text: str) -> bool:
    return bool(_RIDE_REQUEST.match(" ".join(text.split())))


# Luật từ khoá, cụ thể đứng trước chung. (regex, intent, ocr_mode)
_RULES: tuple[tuple[re.Pattern, str, str], ...] = tuple(
    (re.compile(rf"(?<!\w)(?:{pattern})(?!\w)"), intent, mode)
    for pattern, intent, mode in (
        (_NON_COMMAND, "chat", ""),
        (r"^từ chối[.!?]*$", "chat", ""),
        (r"cấp cứu|gọi xe cứu thương|khẩn cấp|cứu tôi|cứu với|sos", "emergency_call", ""),
        # STT hay nghe "tắt" thành "tắc/tất/tát" (cùng âm không dấu thanh): vẫn là tắt, không phải bật.
        (r"(?:tắt|tắc|tất|tát|ngắt|huỷ|hủy|dừng|ngừng|thôi)(?: chức năng)? cảnh báo|ngừng nhắc vật cản|"
         r"đừng (?:báo|nhắc) (?:vật cản|chướng ngại)", "alert_off", ""),
        # STT hay nghe "vật cản" thành "bất cản/vất cản/bậc cản" và làm rơi chữ "bật": vẫn là bật chế độ, không phải
        # hỏi hazard (luật `vật cản` ở dưới dẫn sang hazard). Đứng sau alert_off nên "tắt cảnh báo bất cản" vẫn là tắt.
        (r"(?:bật|mở|nhận|kích hoạt) (?:lại )?(?:chức năng |chế độ )?cảnh báo|"
         r"cảnh báo (?:vật|bất|vất|bậc) cản", "alert_on", ""),
        (r"dừng chỉ đường|tắt chỉ đường|dừng dẫn đường|tắt dẫn đường", "nav_stop", ""),
        (r"dẫn đường|chỉ đường|dẫn tôi|đưa tôi tới|đưa tôi đến|tìm đường|^(?:hãy )?đi (?:tới|đến)", "nav_start", ""),
        (r"(?:tắt|dừng|ngừng|ngưng) (?:nghe )?nhạc|ngưng hát", "music_stop", ""),
        (r"âm lượng|to lên|nhỏ lại|vặn to|vặn nhỏ|tăng tiếng|giảm tiếng", "music_volume", ""),
        (r"nghe nhạc|phát nhạc|mở nhạc|bật nhạc|bài hát|mở bài|đổi bài|^nhạc(?: đi)?[.!?]*$", "music_play", ""),
        # Tin nhắn đứng TRƯỚC "gọi cho" và "đọc" (ocr): "đọc tin nhắn" không được thành ocr, "gửi tin nhắn cho mẹ"
        # chứa "nhắn cho". `message_read` đứng trước `message_send` vì "đọc tin nhắn cho tôi" cũng chứa "nhắn cho".
        (r"^tin nhắn[.!?]*$|đọc (?:tin nhắn|lời nhắn)|(?:có|xem|nghe|kiểm tra) (?:tin nhắn|lời nhắn)|"
         r"có (?:ai|ai đó) nhắn|có nhắn gì|nhắn gì (?:không|chưa)", "message_read", ""),
        # STT hay nghe "Nhắn cho" thành "Nhanh cho": chỉ nhận ở ĐẦU câu để "gọi nhanh cho bố" vẫn là contact_call.
        (r"^nhanh cho|nhắn tin|nhắn cho|nhắn giúp|nhắn giùm|nhắn lại cho|nhắn với|gửi (?:tin nhắn|tin|lời nhắn)", "message_send", ""),
        (r"gọi cho|gọi điện|gọi điện thoại", "contact_call", ""),
        (r"đọc lại", "ocr", "reread"),
        (_NOT_VISUAL_FIND, "chat", ""),
        (_FIND_VISUAL, "find", ""),
        (r"tóm tắt", "ocr", "summarize"),
        (r"mệnh giá|tờ tiền|số tiền|bao nhiêu tiền|tiền gì|(?:đếm|đọc|xem|nhận diện) tiền|"
         r"(?:mấy|bao nhiêu) tờ(?! (?:giấy|báo|đơn|rơi))", "money", ""),
        (r"nguyên văn|y nguyên|từng chữ", "ocr", "raw"),
        (r"chuyên ngành|hợp đồng|đơn thuốc|toa thuốc|hướng dẫn sử dụng", "ocr", "specialized"),
        (r"^(?:hãy |xin |làm ơn )?đọc", "ocr", "read"),
        (r"có an toàn|vật cản|chướng ngại|có nguy hiểm không", "hazard", ""),
        # Câu hỏi một chi tiết về vật đang cầm. Đứng trước `space` vì "trên nhãn có ghi gì" chứa "có gì".
        (r"màu gì|vị gì|hãng (?:gì|nào)|loại gì|hạn (?:sử dụng|dùng)|ghi gì|viết gì|"
         r"(?:cái|thứ|vật|hộp|chai|lọ|gói) (?:này|kia|đó) là (?:gì|cái gì)", "ask", ""),
        (r"trước mặt|có gì|xung quanh|khung cảnh", "space", ""),
        (r"tìm|ở đâu rồi|để đâu", "find", ""),
    )
)


# needs_web bằng luật (Task 4d). Hai nhóm: (1) thông tin MỚI nói thẳng ra (thời tiết, giá, tin,
# tỉ số, giờ mở cửa...); (2) hỏi địa điểm kinh doanh "gần đây/ở đâu" (gold gán web vì phải tra bản
# đồ). Câu chỉ cảnh vật ngay trước mắt ("phía trước", "trước mặt") và hỏi địa danh hành chính
# ("thuộc tỉnh nào") KHÔNG phải web.
# Nhóm từ khoá theo CHỦ ĐỀ (thứ tự = ưu tiên khi một câu khớp nhiều nhóm). `_WEB_FRESH` là hợp của các nhóm nên
# `needs_web_rule` không đổi; chủ đề chỉ là nhãn cho thống kê (`web_topic`), không bao giờ ghi câu hỏi.
_WEB_TOPICS: tuple[tuple[str, str], ...] = (
    ("weather", r"thời tiết|nhiệt độ|mưa|nắng|dự báo|(?:hôm nay|tối nay|ngày mai|cuối tuần|tuần này) trời"),
    ("sports", r"tỉ số|tỷ số|kết quả (?:trận|bóng)|lịch thi đấu"),
    ("price", r"giá(?: cả)?|bao nhiêu tiền|tỉ giá|tỷ giá|giá vàng|giá xăng|xăng"),
    ("news", r"tin tức|thời sự|mới nhất"),
    ("schedule", r"lịch chiếu|giờ mở cửa|giờ đóng cửa|mấy giờ (?:mở|đóng)|còn mở|đang mở|có mở cửa|"
                 r"(?:hôm nay|tối nay|ngày mai|cuối tuần|tuần này) (?:có|diễn ra|sự kiện)"),
)
_WEB_TOPIC_RES = tuple((topic, re.compile(rf"(?<!\w)(?:{pattern})(?!\w)")) for topic, pattern in _WEB_TOPICS)
_WEB_FRESH = re.compile(r"(?<!\w)(?:" + "|".join(pattern for _, pattern in _WEB_TOPICS) + r")(?!\w)")
_WEB_PLACE = re.compile(
    r"(?<!\w)(?:quán|tiệm|quầy|chợ|kiosk|bưu điện|cây rút tiền|cây atm|atm|ngân hàng|cửa hàng|siêu thị|"
    r"nhà thuốc|hiệu thuốc|tiệm thuốc|cà phê|nhà hàng|bệnh viện|phòng khám|trạm xăng|tiệm tạp hoá|"
    r"tạp hóa|tạp hoá)(?!\w)"
)
_WEB_WHERE = re.compile(r"(?<!\w)(?:gần nhất|gần đây|quanh đây|ở đâu|chỗ nào)(?!\w)")
_WEB_NOT = re.compile(r"(?<!\w)(?:phía trước|trước mặt|bên cạnh tôi|thuộc|thành phố nào|tỉnh nào)(?!\w)")


def needs_web_rule(text: str) -> bool:
    lowered = (text or "").lower()
    if _WEB_FRESH.search(lowered):
        return True
    return bool(
        _WEB_PLACE.search(lowered) and _WEB_WHERE.search(lowered) and not _WEB_NOT.search(lowered)
    )


def web_topic(text: str) -> str:
    """Chủ đề của câu cần tra web: `news|weather|price|sports|schedule|other` (không khớp nhóm nào, kể cả hỏi địa điểm)."""
    lowered = (text or "").lower()
    return next((topic for topic, rx in _WEB_TOPIC_RES if rx.search(lowered)), "other")


_BLOCKED_BY_KEYWORD = {
    "contact_call", "emergency_call", "message_send", "music_play", "nav_start",
}


@dataclass
class Decision:
    intent: str
    ocr_mode: str = "read"
    needs_web: bool = False
    # "model" | "model-cache" | "keyword" | "fallback-chat" | "no_speech" | "keyword-blocked"
    source: str = ""
    confidence: float = 0.0
    seconds: float = 0.0
    # Bộ phân loại ra nhãn: "gemma" | "clef" | "" (không rõ / luật từ khoá).
    # Làn D chỉ chạy thẳng khi backend == "gemma".
    backend: str = ""
    # False: Gemma không trả logprobs nên `confidence` là giả định (xem ClefResult.confidence_known).
    confidence_known: bool = True
    followup: float | None = None
    go_action: str | None = None

    @property
    def lane(self) -> str:
        if self.intent == "ocr" and self.ocr_mode == "reread":
            return "A"
        return LANE.get(self.intent, "A")


def keyword_rule(text: str) -> tuple[str, str] | None:
    lowered = _SPEAKER.sub("tôi", (text or "").strip().lower())
    if is_ride_request(lowered) or is_feature_question(lowered):
        return "chat", "read"
    if is_scene_request(lowered):
        return "space", "read"
    if is_held_item_question(lowered) or is_item_use_question(lowered):
        return "ask", "read"
    for pattern, intent, mode in _RULES:
        if pattern.search(lowered):
            return intent, mode or "read"
    if is_object_request(text or ""):
        return "find", "read"
    return None


_SHORT_STOP = re.compile(r"(?:(?:tắt|ngắt|dừng|ngừng)(?: đi| lại| ngay)?|rừng đi|dừng dẫn)")
# Chỉ khi đang dẫn đường. Khớp trọn lời yêu cầu để không nhận lời kể, lời phủ định hay nội dung SMS.
_NAV_STOP = re.compile(
    r"(?:(?:hãy|xin|làm ơn) )?(?:tắt|dừng|ngừng|ngưng|thôi|huỷ|hủy) (?:hết |chế độ |chức năng )?"
    r"(?:(?:chỉ|dẫn) (?:đường|hướng)|lộ trình|(?:thông )?báo (?:hướng|đường))"
    r"(?: này| đi| ngay| lại| (?:giúp|giùm|cho) (?:tôi|mình)| nhé| ạ)*"
)
_STATE_CHANGES = {"alert_on", "alert_off", "nav_start", "nav_stop", "music_play", "music_stop", "music_volume"}


def contextual_stop(text: str, state: dict) -> str | None:
    words = " ".join(text.lower().split()).strip(" .!?…")
    if state.get("walking_navigation") or state.get("navigating"):
        if _NAV_STOP.fullmatch(words):
            return "nav_stop"
        if not state.get("music_playing") and not state.get("alerting"):
            words = re.sub(r" (?:giúp|giùm|cho) (?:tôi|mình)$", "", words)
    if not _SHORT_STOP.fullmatch(words):
        return None
    if state.get("walking_navigation"):
        return "nav_stop"
    if state.get("music_playing"):
        return "music_stop"
    if state.get("navigating"):
        return "nav_stop"
    if state.get("alerting"):
        return "alert_off"
    return None


def confident_state_change(decision: Decision) -> bool:
    return (decision.source in ("model", "model-cache") and decision.backend in ("clef", "gemma")
            and decision.confidence_known and decision.confidence >= config.ALERT_MIN_CONF)


class EarlyIntent:
    """Theo dõi partial của MỘT lượt, giữ đoán sớm và kết quả phân loại đã có."""

    def __init__(self, device_state: dict | None = None, on_guess=None) -> None:
        self.device_state = device_state or {}
        self._on_guess = on_guess  # gọi (intent, ocr_mode, source) khi đoán đổi
        self.guess: tuple[str, str] | None = None
        self._last_text = ""
        self._stable_since = 0.0
        self._classified: dict[str, asyncio.Task] = {}
        self._calls = 0
        self.allow_short_reply = False

    def _set_guess(self, intent: str, mode: str, source: str) -> None:
        if self.guess != (intent, mode):
            self.guess = (intent, mode)
            logger.info("đoán sớm (%s): %s %s", source, intent, mode)
            if self._on_guess is not None:
                self._on_guess(intent, mode, source)

    def on_partial(self, text: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if text != self._last_text:
            self._last_text, self._stable_since = text, now
            rule = keyword_rule(text)
            if rule is not None:
                self._set_guess(*rule, "keyword")
            return
        self._maybe_classify(text, now)

    def _maybe_classify(self, text: str, now: float) -> None:
        if (
            not classifier.available()
            or len(text.split()) < config.EARLY_CLASSIFY_MIN_WORDS
            or is_feature_question(text)
            or is_location_question(text)
            or clock_answer(text)
            or now - self._stable_since < config.EARLY_CLASSIFY_STABLE_S
            or text in self._classified
            or self._calls >= config.EARLY_CLASSIFY_MAX_CALLS
            or (config.EARLY_CLASSIFY_SKIP_INFLIGHT and any(not t.done() for t in self._classified.values()))
        ):
            return
        self._calls += 1
        task = asyncio.get_running_loop().create_task(classifier.classify(text, self.device_state))
        self._classified[text] = task

        def done(t: asyncio.Task) -> None:
            if t.cancelled() or t.exception() is not None:
                return
            result = t.result()
            if result is not None and result.confidence >= config.CLEF_MIN_CONFIDENCE:
                if is_scene_request(text):
                    self._set_guess("space", "read", "keyword")
                else:
                    self._set_guess(result.intent, result.ocr_mode, "model")

        task.add_done_callback(done)

    async def decide(self, text: str) -> Decision:
        """Intent cuối từ bản ghi cuối."""
        started = time.monotonic()
        if not text.strip():
            return Decision("", source="no_speech")

        if is_location_question(text):
            return Decision("chat", source="keyword-location")

        if clock_answer(text):
            return Decision("chat", source="keyword-clock")

        if stop := contextual_stop(text, self.device_state):
            return Decision(stop, source="keyword-stop")

        rule = keyword_rule(text)
        if rule is not None and rule[0] == "chat":
            return Decision("chat", needs_web=needs_web_rule(text), source="keyword-chat")

        if is_held_item_question(text) or is_item_use_question(text):
            return Decision("ask", source="keyword-image", seconds=time.monotonic() - started)

        # Câu ≤ 2 từ không khớp luật: tiếng ồn quán cà phê hay thành "Anh đi", "Đi", "Các bạn" (kính 11/12). Vẫn cho qua
        # bộ phân loại để lệnh ngắn thật ("Gọi mẹ", "Thời tiết", "Tả cảnh") chạy, nhưng KHÔNG cho đổi trạng thái
        # (bật/tắt cảnh báo, chỉ đường, nhạc) và không trò chuyện dự phòng khi bộ phân loại hỏng.
        short = rule is None and len(re.findall(r"\w+", text)) <= 2
        if short and self.allow_short_reply:
            return Decision("chat", source="context-reply")

        task = self._classified.get(text)
        source = "model-cache" if task is not None else "model"
        if task is not None and task.done() and not task.cancelled() and task.exception() is None \
                and task.result() is not None:
            result = task.result()
        else:
            result, source = await self._hedged(text, task)

        if result is not None and result.confidence >= config.CLEF_MIN_CONFIDENCE:
            if result.intent != "space" and rule and rule[0] == "space" and is_scene_request(text):
                return Decision("space", source="keyword-scene", seconds=time.monotonic() - started)
            intent, mode = result.intent, result.ocr_mode
            # Luật từ khoá chắc hơn model ở chế độ OCR ("tóm tắt", "đọc lại" nói thẳng ra).
            if result.intent == "ocr" and rule is not None and rule[0] == "ocr":
                mode = rule[1]
            # Lệnh ĐỌC nói thẳng ("đọc nguyên văn bức thư") là đọc cả văn bản, không phải hỏi một chi tiết:
            # gold dev 2026-10-21 có câu này bị Gemma gán `ask`.
            if result.intent == "ask" and rule is not None and rule[0] == "ocr":
                intent, mode = rule
            if rule is not None and rule[0] == "find" and (
                _EXPLICIT_FIND.search(text.strip().lower()) or is_object_request(text)
            ):
                intent, mode = rule
            if intent == "chat" and not result.needs_web and is_about_view(text):
                intent, mode = "ask", "read"
            decision = Decision(
                intent, mode, result.needs_web, source,
                result.confidence, time.monotonic() - started,
                backend=getattr(result, "source", "") or "",
                confidence_known=getattr(result, "confidence_known", True),
                followup=getattr(result, "followup", None),
                go_action=getattr(result, "go_action", None),
            )
            if (intent in _STATE_CHANGES and rule is not None and rule[0] not in _STATE_CHANGES
                    and not confident_state_change(decision)):
                return Decision(*rule, source="keyword")
            if short and intent in _STATE_CHANGES and not self._stops_alert(decision, text):
                return Decision("", source="no_speech")
            return decision

        if rule is not None:
            # An toàn: luật từ khoá KHÔNG BAO GIỜ được kích hoạt hành động có tác dụng
            # phụ (CONFIRM_INTENTS: gọi điện, nhạc; và nav_start). Bộ phân loại
            # hỏng thì báo bận thay vì đoán theo chữ. Ngoại lệ: music_stop, music_volume,
            # nav_stop — đảo ngược được, không liên quan bên thứ ba, người khiếm thị
            # phải tắt được âm thanh dù model hỏng.
            if rule[0] in _BLOCKED_BY_KEYWORD:
                logger.warning("chặn làn D theo từ khoá (bộ phân loại hỏng): %s", rule[0])
                return Decision("", source="keyword-blocked", seconds=time.monotonic() - started)
            return Decision(rule[0], rule[1], False, "keyword", 0.0, time.monotonic() - started)
        # Bộ phân loại hỏng/quá hạn và câu không khớp luật nào -> trò chuyện (làn A).
        # Lệch spec §7.3 (spec: cue system_busy): đo thật Clef có lượt > 1 s, và
        # trả "hệ thống bận" cho một câu chat hợp lệ tệ hơn để Gemma trả lời —
        # làn A không có tác dụng phụ, câu vô nghĩa thì Gemma tự nói chưa hiểu.
        # Làn D (gọi điện...) vẫn chỉ đi khi có nhãn chắc chắn.
        if short:
            return Decision("", source="no_speech")
        return Decision("chat", source="fallback-chat", seconds=time.monotonic() - started)

    def _stops_alert(self, decision: Decision, text: str) -> bool:
        """"Cản đi" lúc đang cảnh báo: STT mất chữ đầu của "Tắt cảnh báo vật cản đi" (kính 17/12)."""
        return (decision.intent == "alert_off" and bool(self.device_state.get("alerting"))
                and decision.confidence >= 0.9 and re.search(r"\b(?:cản|cảnh|báo)\b", text.lower()) is not None)

    async def _hedged(self, text: str, cached: asyncio.Task | None):
        """Lượt phân loại trên partial chưa xong: bắn thêm lượt mới, lấy lượt về trước."""
        fresh = asyncio.ensure_future(classifier.classify(text, self.device_state))
        tasks = {fresh: "model"}
        if cached is not None and not cached.done():
            tasks[asyncio.ensure_future(asyncio.shield(cached))] = "model-cache"
        pending = set(tasks)
        deadline = time.monotonic() + config.INTENT_DECIDE_TIMEOUT_S
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, timeout=max(0.0, deadline - time.monotonic()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                for t in done:
                    if not t.cancelled() and t.exception() is None and t.result() is not None:
                        return t.result(), tasks[t]
            return None, "model"
        finally:
            for t in pending:
                t.cancel()

    def cancel(self) -> None:
        for task in self._classified.values():
            task.cancel()
