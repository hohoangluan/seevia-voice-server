"""Làn A — General AI (§9): Gemma (+ ảnh buffer, + web_search khi cần) -> TTS.

Thứ tự message cố định để prefix cache của vLLM ăn được: system đứng đầu, ảnh
đứng trước chữ. Lượt prewarm (`prefix_messages`) gửi đúng phần đầu đó với
`max_tokens=1`, nên lượt thật chỉ còn phải prefill phần câu lệnh.
"""

import contextlib
import logging
import re
import time
from collections.abc import AsyncIterator

import config
from handlers import ask_image, chat, describe_hazard, find_object, read_money
from lanes import chat_guard, repeat_guard
from models import llm
from pipeline.speech import clean_model_stream

logger = logging.getLogger("blind_assist")

VISION_INTENTS = frozenset({"space", "ask", "hazard", "find", "money"})

_VISION_SYSTEM = (
    "Bạn hỗ trợ người khiếm thị qua camera gắn trên kính. Câu trả lời sẽ được "
    "ĐỌC THÀNH TIẾNG: thuần văn nói tiếng Việt, không markdown, không dấu sao, "
    "không emoji. Câu đầu tiên thật ngắn và vào thẳng trọng tâm."
)

_SEARCH_BLOCK = (
    "Kết quả tra cứu Google vừa lấy (chỉ dùng những gì có ở đây cho thông tin "
    "thay đổi theo ngày; không có thì nói thẳng là chưa tra được):\n{results}\n\n"
)

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Tra Google cho thông tin mới hoặc địa điểm cụ thể: thời tiết, tin tức, giá, tỉ số, giờ mở cửa. "
            "Chỉ gọi khi cần kết quả mạng để trả lời. Khi gọi thì chỉ gửi lời gọi tool. "
            "Câu hỏi kiến thức chung, tính toán và trò chuyện trả lời trực tiếp."
        ),
        "parameters": {
            "type": "object", "properties": {"query": {"type": "string", "description": "Cụm từ tra cứu"}},
            "required": ["query"],
        },
    },
}

_CHAT_REFERENCE = re.compile(
    r"\b(?:ở đó|chỗ đó|nơi đó|thành phố đó|nước đó|người đó|chị ấy|anh ấy|"
    r"cái đó|việc đó|bài đó|câu đó|số đó|ảnh đó|vừa rồi|ban nãy|lúc nãy|còn gì nữa|kể tiếp)\b",
    re.IGNORECASE,
)


def _vision_task(intent: str, text: str) -> str:
    if intent in ("space", "ask"):
        return ask_image._PROMPT
    if intent == "hazard":
        return describe_hazard._PROMPT
    if intent == "money":
        return read_money._PROMPT
    return find_object._PROMPT.format(command_text=text)


def _chat_system(search_failed: bool = False) -> str:
    return chat._SYSTEM_PROMPT.format(
        now=chat._now_text(), search=chat._search_instruction(False, search_failed),
        location=chat._location_text(),
    )


def prefix_messages(intent: str, image: bytes | None) -> list[dict]:
    """Phần đầu prompt dùng chung giữa prewarm và lượt thật."""
    if intent in VISION_INTENTS and image is not None:
        return [{"role": "system", "content": _VISION_SYSTEM}, llm.user_message("", image)]
    return [{"role": "system", "content": _chat_system()}]


def messages(intent: str, text: str, image: bytes | None = None,
             search: list[dict] | None = None, search_failed: bool = False, *,
             history: list[dict] | None = None) -> list[dict]:
    history = history or []
    if intent in VISION_INTENTS and (image is not None or history):
        system = _VISION_SYSTEM
        task = _vision_task(intent, text)
        if history:
            if image is not None:
                system += " Chỉ dùng mô tả ảnh trước trong lịch sử để hiểu câu hỏi. Kiểm tra chi tiết trên ảnh được gửi kèm."
            else:
                system += (
                    " Dùng mô tả của ảnh gần nhất để trả lời câu hỏi tiếp. Chỉ nói điều có trong mô tả đó, "
                    "không thêm đồ vật hay chi tiết mới. Nếu mô tả thiếu chi tiết được hỏi, hãy nói rõ là chưa thấy."
                )
        user = f'{task}\n\nNgười dùng nói: "{text}"'
        if image is not None:
            user += "\nTrả lời dựa vào ảnh hiện tại. Nếu không thấy chi tiết được hỏi, hãy nói rõ."
        return [{"role": "system", "content": system}, *history, llm.user_message(user, image)]
    user = text
    if search is not None:
        results = "\n".join(f"- {r['title']}: {r['snippet']}" for r in search) or "(không có kết quả)"
        user = _SEARCH_BLOCK.format(results=results) + f'Người dùng hỏi: "{text}"'
    system = _chat_system(search_failed)
    if history:
        if not _CHAT_REFERENCE.search(text):
            pair = len(history) >= 2 and history[-2]["role"] == "user" and history[-1]["role"] == "assistant"
            history = history[-2:] if pair else history[-1:]
        system += (
            "\nNếu câu hiện tại đã rõ chủ đề, hãy trả lời theo chủ đề đó. "
            "Chỉ dùng lịch sử để hiểu câu nối tiếp. Nếu chưa rõ người dùng nhắc đến gì, hãy hỏi ngắn gọn."
        )
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]


_MARKUP = re.compile(r"[*#`_]+")
_CUT = re.compile(r"[.,;:!?…](?=\s)")


def _first_cut(text: str, max_words: int) -> int | None:
    """Vị trí cắt câu TTS đầu: dấu câu đầu tiên sau >= 2 từ, hoặc hết `max_words` từ."""
    for match in _CUT.finditer(text):
        if len(text[:match.start()].split()) >= 2:
            return match.end()
    words = list(re.finditer(r"\S+", text))
    # Từ thứ max_words chỉ chắc đã trọn khi đã có khoảng trắng theo sau nó.
    if len(words) > max_words:
        return words[max_words - 1].end()
    return None


async def short_first_sentence(chunks: AsyncIterator[str], max_words: int | None = None) -> AsyncIterator[str]:
    """Tách câu đầu (<= 8 từ) kèm "\\n" để TTS đọc ngay, phần sau đi nguyên."""
    max_words = max_words or config.FIRST_SENTENCE_MAX_WORDS
    buffer, first_done = "", False
    async for chunk in chunks:
        chunk = _MARKUP.sub("", chunk)
        if first_done:
            yield chunk
            continue
        buffer += chunk
        cut = _first_cut(buffer, max_words)
        if cut is not None:
            first_done = True
            yield buffer[:cut].strip() + "\n"
            rest = buffer[cut:].lstrip()
            if rest:
                yield rest
    if not first_done and buffer.strip():
        yield buffer.strip() + "\n"


async def _stop_on_loop(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Dừng stream khi Gemma sinh vòng lặp (lanes/repeat_guard.py); đóng stream ngay để khỏi trả tiền token thừa."""
    seen = ""
    async with contextlib.aclosing(chunks):
        async for chunk in chunks:
            start = len(seen)
            seen += chunk
            cut = repeat_guard.cut_point(seen)
            if cut is not None:
                logger.warning("làn A: Gemma lặp vòng (%d ký tự) -> dừng", len(seen))
                if cut > start:
                    yield seen[start:cut]
                return
            yield chunk


async def answer(intent: str, text: str, image: bytes | None = None,
                 search: list[dict] | None = None, search_failed: bool = False, *,
                 history: list[dict] | None = None, on_tool_calls=None) -> AsyncIterator[str]:
    started = time.monotonic()
    if intent == "chat" and not search:
        local = chat.clock_answer(text)
        if local:
            logger.info("làn A chat: trả lời giờ/ngày tại chỗ")
            yield local + "\n"
            return
    size = 0
    tools = {} if on_tool_calls is None else {
        "tools": [WEB_SEARCH_TOOL], "tool_choice": "auto", "on_tool_calls": on_tool_calls,
    }
    stream = _stop_on_loop(llm.stream_chat(
        messages(intent, text, image, search, search_failed, history=history), complete_gemini=True, **tools,
    ))
    if intent == "chat":
        stream = chat_guard.safe_sentences(stream)
    if intent == "hazard":
        # Lời trấn an có thể nằm ở mảnh đầu, còn lý do không thấy lối đi lại
        # nằm ở mảnh sau. Kiểm cả đáp án ngắn trước khi nhả audio đầu tiên.
        raw = "".join([piece async for piece in clean_model_stream(stream)])
        text = describe_hazard.checked_answer(_MARKUP.sub("", raw))
        yield text + "\n"
        logger.info("làn A %s xong %.2fs (%d ký tự)", intent, time.monotonic() - started, len(text))
        return
    async for piece in short_first_sentence(stream):
        size += len(piece)
        yield piece
    logger.info("làn A %s xong %.2fs (%d ký tự)", intent, time.monotonic() - started, size)
