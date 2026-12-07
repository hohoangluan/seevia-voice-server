from collections.abc import Iterator

from models import vlm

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
_PROMPT = _PROMPT_V1 + (
    " Nếu ngay phía trước, trong khoảng 3 mét, có vật người đi bộ có thể va phải (người, bàn ghế, xe, cột, cọc, bậc, "
    "hố...) thì câu đầu phải nêu vật đó và khoảng cách; không mở đầu bằng câu phủ định và không khuyên bước tới."
)


def handle(image: bytes, command_text: str) -> Iterator[str]:
    return vlm.generate_stream(_PROMPT, image=image)
