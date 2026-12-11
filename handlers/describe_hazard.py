import re
import unicodedata
from collections.abc import Iterator

from models import vlm
from pipeline import image_quality, speech

# Bản cũ (tới 26/11) — giữ để bàn đo so: Gemini 3.x Flash-Lite mở đầu "không có vật cản / có thể bước tới" dù có bàn
# ngay trước mặt (2-3/4 lần, 27/11). Bản mới = bản cũ + một câu chặn mở đầu phủ định khi có vật gần (bản viết lại hẳn làm Gemma nói "phía
# trước trống" ở ảnh lớp học — bỏ); đo evaluations/bench/vh_gemini_fixes.py.
_PROMPT_V1 = (
    "Bạn đang hỗ trợ người khiếm thị (có thể mù bẩm sinh, chưa từng thấy hình "
    "ảnh) hình dung không gian phía trước để di chuyển an toàn. Miêu tả không "
    "gian trong ảnh bằng 1-2 câu tiếng Việt ngắn gọn, tập trung vào lối đi, "
    "vật cản, khoảng cách ước lượng theo hướng giờ đồng hồ hoặc trái/phải. "
    "TUYỆT ĐỐI không mô tả màu sắc hay bất cứ chi tiết thị giác nào (ánh "
    "sáng, thẩm mỹ, hình ảnh) — chỉ nói thông tin giúp di chuyển an toàn."
)
_SCOPED_CLEAR = "Trong phần lối đi tôi nhìn rõ, chưa thấy vật cản."
_PROMPT = _PROMPT_V1 + (
    " Nếu ngay phía trước, trong khoảng 3 mét, có vật người đi bộ có thể va phải (người, bàn ghế, xe, cột, cọc, bậc, "
    "hố...) thì câu đầu phải nêu vật đó và khoảng cách; không mở đầu bằng câu phủ định và không khuyên bước tới."
    " Chỉ nhận xét vắng vật cản nếu nhìn rõ mặt đường hoặc sàn của lối đi phía trước. "
    "Nếu chỉ thấy trần, đèn, tường, màn hình hoặc lối đi bị tối, nhòe hay khuất, hãy nói không nhìn rõ phía trước. "
    "Không kết luận đường thông thoáng, an toàn, hay bảo người dùng đi tiếp. "
    f"Khi nhìn rõ lối đi và không thấy vật cản, chỉ trả lời đúng câu: «{_SCOPED_CLEAR}»"
)


_CLEARANCE = re.compile(
    r"\b(?:thông thoáng|thoáng đãng|(?:lối đi|đường|phía trước) (?:đang |hoàn toàn )?trống"
    r"|(?:không|chưa)(?: \w+){0,5} (?:vật cản|chướng ngại(?: vật)?|gì cản (?:đường|lối))"
    r"|(?:có thể|cứ|hãy|an toàn để) (?:đi|bước|tiến)|đi (?:thẳng|tiếp) (?:được|an toàn)"
    r"|(?:lối đi|đường|phía trước) (?:rất )?an toàn)\b"
)


def checked_answer(text: str) -> str:
    """Rà lời trả lời đủ ngữ cảnh trước khi chuyển câu hỏi vật cản sang TTS."""
    text = speech.strip_model_tags(text).strip()
    words = " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))
    scoped = " ".join(re.findall(r"\w+", _SCOPED_CLEAR.casefold()))
    if not words or (words != scoped and _CLEARANCE.search(words)):
        return image_quality.SCENE_UNCLEAR
    return text


def handle(image: bytes, command_text: str) -> Iterator[str]:
    if reason := image_quality.reject_reason("hazard", image):
        yield reason
        return
    yield checked_answer("".join(vlm.generate_stream(_PROMPT, image=image)))
