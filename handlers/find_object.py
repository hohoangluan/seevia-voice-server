from collections.abc import Iterator

from models import vlm

_PROMPT = (
    "Bạn đang hỗ trợ người khiếm thị (có thể mù bẩm sinh, chưa từng thấy hình "
    "ảnh) tìm đồ vật. Nhìn ảnh và trả lời bằng một câu tiếng Việt ngắn, cho biết "
    "vật ở bên trái, bên phải hay ở giữa khung hình. Nếu thấy vật cạnh một mốc "
    "dễ nhận biết, có thể nêu mốc đó. Một ảnh không cho biết độ sâu: tuyệt đối "
    "không ước lượng khoảng cách theo mét hoặc số bước, không chỉ đường đi. Nếu giúp "
    "nhận biết bằng tay khi chạm tới vật, có thể thêm hình dạng/kích thước "
    "cầm nắm (ví dụ: \"dẹt, hình chữ nhật\", \"tròn, to bằng nắm tay\"). "
    "Dùng màu người dùng nêu để chọn đúng đồ vật. Chỉ nói thông tin giúp "
    "định vị, ví dụ: \"Chìa khóa ở bên phải, cạnh chiếc cốc.\"\n\n"
    "TUYỆT ĐỐI không đoán bừa khi không chắc chắn — người dùng sẽ dựa vào câu "
    "trả lời để di chuyển thật, đoán sai có thể khiến họ va chạm/vấp ngã. Chỉ "
    "nói vật nằm ở đâu khi NHÌN THẤY RÕ chính vật đó; chỉ thấy một phần hoặc "
    "nghi ngờ thì nói \"có thể là ...\", không khẳng định. Không nói vật cản "
    "nào không thấy rõ trong ảnh. Nếu "
    "không thấy rõ vật cần tìm trong ảnh (mờ, thiếu sáng, quá xa, bị che "
    "khuất, hoặc không có trong ảnh), PHẢI nói thẳng: \"Tôi không thấy rõ "
    "[tên vật], bạn thử chụp lại rõ hơn nhé.\" Không tự đoán hướng. Câu lệnh của người dùng: "
    "\"{command_text}\""
)


def handle(image: bytes, command_text: str) -> Iterator[str]:
    prompt = _PROMPT.format(command_text=command_text)
    return vlm.generate_stream(prompt, image=image)
