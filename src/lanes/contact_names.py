"""Resolve Vietnamese spoken names against an Android address book."""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from pipeline import hearfix
from services.phone_contacts import Book

UNKNOWN = "UNKNOWN"
_TITLES = frozenset("anh chi bac chu co di cau mo ong ba".split())
_DIGITS = dict(zip("khong mot hai ba bon nam sau bay tam chin".split(), "0123456789"))
_INITIAL = re.compile(r"^(gi|d|r|tr|ch|s|x|k|c(?!h))")
_SAME_INITIAL = {
    "gi": "d", "d": "d", "r": "d", "tr": "ch", "ch": "ch",
    "s": "x", "x": "x", "k": "k", "c": "k",
}


@dataclass
class Question:
    intent: str
    params: dict
    candidates: tuple[str, ...] = ()
    number_tails: tuple[str, ...] = ()
    retry: bool = False


def _plain(name: str) -> str:
    return re.sub(r"\s+oi$", "", hearfix.fold(name))


def _without_title(name: str) -> str:
    words = _plain(name).split()
    if len(words) > 1 and words[0] in _TITLES:
        words.pop(0)
    return " ".join(words)


def _sound(name: str) -> str:
    words = _without_title(name).split()
    return " ".join(
        "yeu" if word == "iu" else _INITIAL.sub(lambda m: _SAME_INITIAL[m[0]], word)
        for word in words
    )


def match(name: str, book: Book | tuple[str, ...]) -> tuple[str, ...]:
    """Return only the strongest matching tier, preserving exact contact spellings."""
    exact = tuple(candidate for candidate in book if candidate.casefold() == name.strip().casefold())
    if exact:
        return exact[:3]
    for normalize in (_plain, _without_title, _sound):
        key = normalize(name)
        if not key:
            return ()
        hits = tuple(candidate for candidate in book if normalize(candidate) == key)
        if hits:
            return hits[:3]
    return ()


def similar(heard: str, name: str) -> bool:
    """Tên nghe được có đủ giống tên danh bạ để đưa ra hỏi lại không.

    Lọc ứng viên do LLM đề xuất: kính thật 09/12 nghe đúng "xà lách" mà LLM đưa cả danh bạ ("CSKH hay Mẹ bé iu hay
    em iu?") — dễ nhắn nhầm người thật. Giống = chung một từ (bỏ xưng hô), viết tắt khớp chữ đầu, hoặc gần âm >= 0,6.
    """
    a, b = _sound(heard), _sound(name)
    if not a or not b:
        return False
    if set(a.split()) & set(b.split()):
        return True
    initials = "".join(word[0] for word in _plain(heard).split())
    if len(initials) >= 2 and initials == _plain(name).replace(" ", ""):
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.6


def prefixes(name: str, book: Book) -> tuple[str, ...]:
    """Use a partial name to form a question, never to select a recipient."""
    key = _sound(name)
    return tuple(candidate for candidate in book if key and _sound(candidate).startswith(key + " "))[:3]


def number_tail(text: str) -> str:
    words = re.sub(r"^(so )?(duoi )?", "", hearfix.fold(text)).split()
    digits = "".join(_DIGITS.get(word, word) for word in words)
    return "***" + digits if re.fullmatch(r"[0-9]{3}", digits) else ""
