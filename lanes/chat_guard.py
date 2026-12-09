"""Chặn lời tự nhận đã thi hành lệnh trước khi câu chat tới bộ đọc."""

import contextlib
import re
from collections.abc import AsyncIterator

from pipeline.speech import clean_model_stream

FALLBACK = "Bạn nói rõ lệnh bạn muốn thực hiện nhé."
_SENTENCE = re.compile(r"[.!?…](?=\s)")
_ACTOR = r"(?:tôi|mình|trợ lý|kính|thiết bị|hệ thống)"
_MARKER = r"(?:đã|vừa|đang|sẽ)"
_ACTION = (
    r"(?:bật(?! (?:cười|khóc)\b)|tắt|kích hoạt|vô hiệu hóa|"
    r"gọi(?! là\b)|quay số|nhắn|gửi (?:tin|sms|lời nhắn)|"
    r"mở (?:cảnh báo|chế độ cảnh báo)|(?:mở|phát|dừng) (?:nhạc|bài|ca khúc))"
)
_RESOURCE = r"(?:cảnh báo|cuộc gọi|tin nhắn|sms|nhạc|bài hát)"
_MODIFIER = r"(?:giúp bạn|thực hiện|thành công|vừa|tự động|bắt đầu|được)"
_VERB_HEAD = r"(?:bật|tắt|kích|vô|gọi|quay|nhắn|gửi|mở|phát|dừng)"
_COMPLETE_WORDS = re.compile(r".*\s", re.DOTALL)
_CLAIM = re.compile(
    rf"(?:^(?:(?:vâng|dạ|được rồi|rồi)\s+)?|\b{_ACTOR}\s+){_MARKER}\s+"
    rf"(?:{_MODIFIER}\s+)*{_ACTION}\b"
    rf"|\b{_RESOURCE}(?:\s+\w+){{0,5}}\s+"
    rf"{_MARKER}\s+(?:được\s+)?(?:{_ACTION}|gửi|kết nối)\b",
    re.IGNORECASE,
)
_POSSIBLE_CLAIM = re.compile(
    rf"\b(?:{_ACTOR}|trợ|thiết|hệ)$"
    rf"|\b{_MARKER}(?:\s+{_MODIFIER})*(?:\s+(?:giúp|thực|thành|tự|bắt|{_VERB_HEAD}))?$"
    rf"|(?:^|\b{_ACTOR}\s+)(?:{_ACTION}\b|{_VERB_HEAD}$)"
    rf"|\b{_RESOURCE}(?:\s+\w+){{0,5}}\s+(?:bật|tắt|gửi|kết nối)$",
    re.IGNORECASE,
)
_DONE = re.compile(
    rf"(?:^|\b{_ACTOR}\s+){_ACTION}\b.*\b(?:rồi|xong|thành công)$"
    rf"|^{_RESOURCE}(?:\s+\w+){{0,5}}\s+(?:(?:bật|tắt|gửi|kết nối)\s+)?"
    r"(?:rồi|xong|thành công|hoàn tất)$",
    re.IGNORECASE,
)


def _words(sentence: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", sentence).split())


def _claims_action(words: str) -> bool:
    return bool(_CLAIM.search(words) or _DONE.search(words))


async def safe_sentences(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Kiểm cả câu trước khi phát để nhận ra động từ bị chia qua nhiều mảnh SSE."""
    context, buffer = "", ""
    async with contextlib.aclosing(clean_model_stream(chunks)) as stream:
        async for chunk in stream:
            buffer += chunk
            while (end := _SENTENCE.search(buffer)) is not None:
                sentence, buffer = buffer[:end.end()], buffer[end.end():]
                if _claims_action(_words(context + sentence)):
                    yield " " + FALLBACK
                    return
                yield sentence
                context = ""
            complete = _COMPLETE_WORDS.match(buffer)
            if complete is not None:
                words = _words(context + complete[0])
                if _claims_action(words):
                    yield " " + FALLBACK
                    return
                if not _POSSIBLE_CLAIM.search(words):
                    yield complete[0]
                    context += complete[0]
                    buffer = buffer[complete.end():]
        if buffer:
            yield (" " + FALLBACK) if _claims_action(_words(context + buffer)) else buffer
