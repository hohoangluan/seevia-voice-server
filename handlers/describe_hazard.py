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
NO_CLEARANCE = "Tôi chưa thể xác nhận an toàn. Kính có thể bỏ sót vật cản."
STATIC_SPEECH = (NO_CLEARANCE,)
PATH_INSTRUCTION = (
    " Chỉ nêu vật hoặc nguy cơ nhìn thấy rõ và vị trí của chúng. "
    "Không quyết định thay người dùng có được đi tiếp hay qua đường. "
    "Không có tiếng bíp hoặc chưa phát hiện vật cản không chứng minh đường an toàn."
)
_PROMPT = _PROMPT_V1 + (
    " Nếu ngay phía trước, trong khoảng 3 mét, có vật người đi bộ có thể va phải (người, bàn ghế, xe, cột, cọc, bậc, "
    "hố...) thì câu đầu phải nêu vật đó và khoảng cách; không mở đầu bằng câu phủ định và không khuyên bước tới."
    " Chỉ nhận xét vắng vật cản nếu nhìn rõ mặt đường hoặc sàn của lối đi phía trước. "
    "Nếu chỉ thấy trần, đèn, tường, màn hình hoặc lối đi bị tối, nhòe hay khuất, hãy nói không nhìn rõ phía trước. "
    "Không kết luận đường thông thoáng, an toàn, hay bảo người dùng đi tiếp. "
    f"Khi nhìn rõ lối đi và không thấy vật cản, chỉ trả lời đúng câu: «{_SCOPED_CLEAR}»"
)


_PLACE = r"(?:đường|lối đi|phía trước|trước mặt|lối sang đường)"
_MOVE = (r"(?:đi(?: tiếp| qua| thẳng)?|tiến(?: lên)?|bước(?: tiếp)?|qua(?: đường)?|"
         r"băng qua(?: đường)?|sang(?: đường)?|di chuyển)")
_SILENCE = r"(?:(?:không|chưa) (?:nghe |có |thấy )?(?:tiếng )?(?:bíp|bip|cảnh báo)|kính im lặng)"
_PERMISSION = re.compile(
    rf"\b(?:{_MOVE}(?: bây giờ| ngay| rồi)? (?:có )?(?:được(?! bao nhiêu| mấy)|an toàn|nguy hiểm)"
    rf"|{_PLACE}(?: \w+){{0,5}} (?:an toàn|nguy hiểm|thông thoáng|trống)"
    r"|(?:có thể|nên|được phép) (?:qua đường|sang đường|băng qua|đi tiếp|đi qua|đi thẳng|bước|tiến lên)"
    r"|(?:có thể|nên|được phép) (?:qua|sang|đi)(?: bây giờ| ngay)? (?:không|chưa|chứ)"
    r"|(?:an toàn|nguy hiểm) (?:để|khi) (?:đi|qua|sang|bước|băng)"
    r"|(?:đi tiếp|qua đường|sang đường|băng qua|bước tiếp) (?:chứ|nhé|đi|chưa|không)"
    rf"|{_SILENCE}(?: \w+){{0,5}} (?:an toàn|đi|qua|sang|nghĩa là))\b"
)
_PATH_CONTEXT = re.compile(
    rf"\b(?:{_SILENCE}|lối đi|phía trước|trước mặt|vật cản|chướng ngại|sang đường|băng qua|tả cảnh|xung quanh|"
    r"khung cảnh|ngã tư|đèn giao thông)\b"
)
_CLEARANCE = re.compile(
    rf"\b(?:thông thoáng|thoáng đãng|{_PLACE}(?: đi| này| của bạn| phía trước| bạn| đã| đang| hoàn toàn| rất)* (?:trống|thông|an toàn)"
    r"|(?:không|chưa)(?: hề| nhìn| thấy| phát hiện| có| bất cứ| bất kỳ| gì)*"
    r" (?:vật cản|chướng ngại|nguy hiểm|rủi ro|(?:cản|chắn|chặn) (?:đường|lối))"
    r"|(?<!không )(?<!chưa )an toàn"
    rf"|(?:bạn|hãy|nên|cứ|có thể|tiếp tục|yên tâm|được phép) (?:tiếp tục )?{_MOVE}"
    rf"|{_MOVE} (?:được|an toàn|bình thường|nhé|đi thôi|luôn đi|thôi)"
    r"|(?:đi|bước|tiến) (?:thẳng|tới|tiếp|lên|sang)|rẽ (?:sang )?(?:trái|phải)"
    r"|không có (?:lối (?:ra|thoát)|cửa thoát hiểm))\b"
)
# Khi người dùng hỏi có được đi, chỉ giữ một câu quan sát trọn vẹn có vật cụ thể.
# Không phát lại tuỳ ý câu chứa từ "xe", chẳng hạn "Không có xe, qua luôn đi".
_DIRECTION = r"(?:ngay )?(?:phía trước|trước mặt|bên trái|bên phải|phía trái|phía phải|trái|phải)"
_OBSERVED = re.compile(
    rf"(?:{_DIRECTION} )?(?:(?:tôi )?(?:có|thấy|nhìn thấy|phát hiện) )?"
    r"(?:(?:một|hai|\d+) (?:chiếc |cái )?)?"
    r"(?:xe(?: máy| đạp| tải| buýt| hơi)?|ô tô|người(?: đi bộ)?|bậc(?: thềm| thang)?|bàn|ghế|cột|cọc|hố|vật cản|"
    r"chướng ngại(?: vật)?|rào chắn|đèn đỏ|ổ gà)"
    r"(?: (?:đang )?(?:đứng|đỗ|tới|đến|tiến tới|đến gần|đi tới|băng qua|chắn đường|chặn lối))?"
    rf"(?: (?:ở |từ |ngay )?{_DIRECTION})?(?: cách (?:khoảng )?\d+ mét)?"
)


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def asks_clearance(question: str) -> bool:
    words = _words(question)
    return bool(_PERMISSION.search(words) or words in ("có an toàn không", "an toàn không", "an toàn chưa"))


def about_path(question: str) -> bool:
    return asks_clearance(question) or bool(_PATH_CONTEXT.search(_words(question)))


def checked_answer(text: str, *, scene: bool = False, question: str = "") -> str:
    """Rà lời trả lời đủ ngữ cảnh trước khi chuyển câu hỏi vật cản sang TTS."""
    text = speech.strip_model_tags(text).strip()
    words = _words(text)
    if asks_clearance(question):
        for sentence in re.split(r"[.!?…]+(?:\s+|$)", text):
            observation = _words(sentence)
            if _OBSERVED.fullmatch(observation):
                return f"{observation.capitalize()}. {NO_CLEARANCE}"
        return NO_CLEARANCE
    if not words or ((scene or words != _words(_SCOPED_CLEAR)) and _CLEARANCE.search(words)):
        return image_quality.SCENE_UNCLEAR
    return text


def handle(image: bytes, command_text: str) -> Iterator[str]:
    if reason := image_quality.reject_reason("hazard", image):
        yield reason
        return
    yield checked_answer("".join(vlm.generate_stream(_PROMPT, image=image)), question=command_text)
