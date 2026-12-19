"""Đối chiếu tên được nghe với địa điểm địa phương trước khi xếp lệnh dẫn đường."""

import re
import string
from collections.abc import Iterator

from services import poi

# Chỉ lấy đích khi câu có giới từ rõ. Không lấy một phần địa chỉ do mô hình tự rút gọn.
_DESTINATION = re.compile(
    r"^(?:(?:xin|hãy|làm ơn|giúp|giùm|tôi|mình|muốn|đi|bộ|dẫn|hướng|đưa|chỉ|tìm|đường|cho) )*"
    r"(?:đến|tới|ra|về|qua|vào|đi) (.+)$", re.I,
)
_CORRECTION = re.compile(
    r"^(?:không, *|(?:không phải|sai rồi)[ ,]+)?"
    r"(?:(?:(?:tôi|mình) muốn )?đổi (?:điểm đến )?(?:sang|thành)|ý (?:tôi|mình) là|"
    r"(?:(?:tôi|mình) muốn )?(?:(?:dẫn|đưa) (?:tôi|mình) |(?:chỉ|dẫn) đường )?(?:đi )?(?:tới|đến)) (.+)$",
    re.I,
)
_TAIL = re.compile(r"(?: (?:giúp|giùm|dùm)(?: tôi| mình)?| nhé| nha| ạ| với| đi)+$", re.I)


def _match(pattern: re.Pattern, text: str) -> str:
    matched = pattern.fullmatch(" ".join(text.split()).strip(" .!?,…"))
    return _TAIL.sub("", matched[1]).strip(" ,") if matched else ""


def spoken_destination(text: str) -> str:
    return _match(_DESTINATION, text)


def correction(text: str) -> str:
    return _match(_CORRECTION, text)


def choice_reply(text: str) -> bool:
    """Chưa chọn được điểm bằng số thì hỏi lại, không chuyển lượt chọn nhầm sang hành động khác."""
    return bool(re.fullmatch(r"(?:chọn )?(?:điểm |thứ )(?:thứ )?(?:một|nhất|hai|ba|bốn|\d+)", text))


def known_name(text: str) -> bool:
    places = poi.prepare_destination_index().get(poi.fold(text), ())
    return any(place.name.casefold() == text.casefold() for place in places)


def name_variants(key: str) -> Iterator[str]:
    """Một thay đổi trong một tiếng, giữ nguyên từ đầu. Không sửa số nhà, mã đường."""
    words = key.split()
    if len(words) < 3 or len(key) > 64 or not all(word.isalpha() for word in words):
        return
    for i, word in enumerate(words):
        if not i or len(word) < 3:
            continue
        prefix = " ".join(words[:i]) + " "
        suffix = key[len(prefix) + len(word):]
        for j in range(len(word) + 1):
            left = prefix + word[:j]
            if j < len(word):
                right = word[j + 1:] + suffix
                yield left + right
                for letter in string.ascii_lowercase:
                    yield left + letter + right
            for letter in string.ascii_lowercase:
                yield left + letter + word[j:] + suffix


def review(destination: str, text: str, confidence: float | None, *, uncertain: bool = False) -> str | None:
    """None = đọc lại như cũ. Chuỗi = phải hỏi, rỗng = cần người dùng đọc lại đích."""
    heard = spoken_destination(text)
    if heard and heard.casefold() != destination.casefold():
        destination, uncertain = heard, True
    if (not destination or len(destination) > 160
            or not re.search(r"(?<!\w)" + re.escape(destination) + r"(?!\w)", text, re.I)):
        return ""
    key = poi.fold(destination)
    if not key or destination.casefold() in {"địa chỉ này", "địa chỉ đó", "chỗ này", "chỗ đó", "ở đó", "đây", "đó"}:
        return ""
    if any(char.isdigit() for char in destination):
        return destination
    names = poi.prepare_destination_index()
    if places := names.get(key):
        if any(p.name.casefold() == destination.casefold() for p in places):
            return destination if uncertain or (confidence is not None and confidence < 0.5) else None
        if len(key.split()) < 3:
            return destination  # loại địa điểm phổ biến như "bệnh viện" có thể trùng tên sai dấu trên bản đồ
        candidates = {p.name for p in places}
    else:
        candidates = {p.name for variant in name_variants(key) for p in names.get(variant, ())}
    # Tuyệt đối không phát lệnh bằng tên gần giống. Gợi ý chỉ dùng ở câu hỏi, không chọn tọa độ.
    return candidates.pop() if len(candidates) == 1 else destination
