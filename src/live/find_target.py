"""Phân tích lời nhờ tìm đồ cho cả luật ý định và camera trực tiếp."""

import re
import unicodedata

# Chỉ khớp trọn tên. Phần mô tả khác (màu, vị trí, loại...) cần được giữ cho VLM.
_CUP_LABELS = "cup, drinking glass"
NAMES = {
    "chìa khóa": "key", "chìa khoá": "key",
    "chùm chìa khóa": "keyring with keys", "chùm chìa khoá": "keyring with keys",
    "điện thoại": "cell phone", "điện thoại di động": "cell phone", "điện thoại thông minh": "cell phone",
    "điện thoại bàn": "landline phone", "smartphone": "cell phone",
    "ví": "wallet", "ví tiền": "wallet", "bóp": "wallet", "bóp tiền": "wallet",
    "chai nước": "water bottle", "chai nước suối": "water bottle",
    "chai": "bottle", "bình giữ nhiệt": "thermos flask",
    "cốc": _CUP_LABELS, "ly": _CUP_LABELS, "tách": "cup", "chén": "bowl", "bát": "bowl",
    "thìa": "spoon", "muỗng": "spoon", "nĩa": "fork", "kéo": "scissors",
    "sách": "book", "quyển sách": "book", "cuốn sách": "book",
    "bút": "pen", "bút bi": "ballpoint pen", "bút chì": "pencil",
    "đồng hồ": "clock", "đồng hồ đeo tay": "wristwatch",
    "ghế": "chair", "kính": "eyeglasses", "kính mắt": "eyeglasses", "mắt kính": "eyeglasses",
    "kính râm": "sunglasses", "kính mát": "sunglasses",
    "điều khiển": "remote control", "điều khiển từ xa": "remote control",
    "điều khiển tivi": "remote control", "điều khiển ti vi": "remote control", "remote": "remote control",
    "túi xách": "handbag", "ba lô": "backpack", "balo": "backpack", "ba-lô": "backpack",
    "ô": "umbrella", "dù": "umbrella",
    "lược": "comb", "thắt lưng": "belt", "dây nịt": "belt",
    "giày": "shoe", "đôi giày": "pair of shoes", "dép": "slipper", "đôi dép": "pair of slippers",
    "laptop": "laptop", "máy tính xách tay": "laptop", "chuột máy tính": "computer mouse",
    "tai nghe": "headphones", "tai nghe nhét tai": "earbuds", "cáp sạc": "charging cable",
}
_START = re.compile(
    r"^(?:(?:kính ơi|bạn ơi|hãy|xin|làm ơn|bạn có thể|(?:tôi|mình|em) (?:muốn|cần)|"
    r"(?:giúp|giùm|dùm|hộ) (?:tôi|mình|em)) )*"
    r"(?:tìm kiếm|tìm|kiếm|(?:báo|chỉ) chỗ(?: để)?|hướng tới)"
    r"(?: (?:giúp|giùm|dùm|hộ|cho|tôi|mình|em))*(?: |$)"
)
_HELP = re.compile(r"^(?:\w+ )?(?:giúp|giùm|dùm|hộ) (?:tôi|mình|em) (?:cái|chiếc) (.+)$")
_CLASSIFIER = re.compile(r"^(?:một )?(?:cái|chiếc|cây|quả|con)(?: |$)")
_LOCATION = re.compile(r" (?:đang )?(?:nằm |để )?(?:ở )?(?:đâu|mô|chỗ nào|hướng nào)(?: rồi)?$")
_LEFT = re.compile(r"^(?:tôi|mình|em) (?:đã )?để ")
_POSSESSIVE = re.compile(r" (?:của )?(?:tôi|mình|em)$")
_END = re.compile(r" (?:với|nhé|nha|ạ|nhỉ|vậy|đi|được không|(?:giúp|giùm|dùm|hộ) (?:tôi|mình|em))$")
_MISSING = re.compile(
    r"(?:một )?(?:món đồ|đồ vật|đồ|vật)(?: (?:gì(?: đó)?|này|kia|đó))?"
    r"|một|gì(?: đó)?|này|kia|đó|với"
)
_COLOR = re.compile(r" (?:màu )?(?:đỏ|đen|trắng|xanh(?: lá(?: cây)?| dương)?|nâu|tím|vàng|hồng|cam|xám|bạc)$")


def _phrase(command: str) -> tuple[str, bool]:
    text = unicodedata.normalize("NFC", command).casefold().replace(",", " ")
    text = " ".join(text.split()).strip(" .?!…\"“”")
    phrase, explicit = _START.subn("", text, count=1)
    while end := _END.search(phrase):
        phrase = phrase[:end.start()]
    # STT có thể làm rơi động từ đầu. Chỉ khôi phục tên đã biết khi đã vào
    # làn tìm, không dùng để đổi ý định các câu như “Đọc giúp tôi cái ...”.
    if not explicit and (help_match := _HELP.fullmatch(phrase)) and help_match[1] in NAMES:
        return help_match[1], False
    return _CLASSIFIER.sub("", phrase), bool(explicit)


def generic_request(command: str) -> bool:
    """Chỉ cho phép chọn bất kỳ khi không có chủ sở hữu hay điều kiện riêng."""
    phrase, _ = _phrase(command)
    return phrase in {"ghế", "ly", "cốc"}


def _resolve(command: str) -> tuple[str, bool]:
    phrase, explicit = _phrase(command)
    name, location = _LOCATION.subn("", phrase, count=1)
    if location:
        name = _CLASSIFIER.sub("", _LEFT.sub("", name))
    name = _POSSESSIVE.sub("", name)
    if _MISSING.fullmatch(name):
        name = ""
    return name, explicit or bool(location)


def target_name(command: str) -> str:
    return _resolve(command)[0]


def is_object_request(command: str) -> bool:
    """Chỉ hỗ trợ định tuyến nếu khớp cả ý tìm/vị trí và tên đồ cụ thể."""
    name, requested = _resolve(command)
    # Màu chỉ để nhận biết ý định. Không hạ yêu cầu cụ thể xuống nhãn chung.
    return requested and _COLOR.sub("", name) in NAMES
