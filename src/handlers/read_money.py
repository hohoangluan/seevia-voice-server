"""Đọc tiền mặt: model nhìn ảnh, tự đếm rồi nói thẳng số tiền.

17/12 (thử kính 05:43-06:00): ảnh lượt chụp ngay lúc bấm nên 5/14 lượt chưa có tờ tiền, còn lại nhoè. Giờ chụp loạt và
chọn ảnh bằng đúng bộ chấm nét của đọc chữ (`lanes/ocr_live.py`), gửi tối đa `MONEY_IMAGES` ảnh nét nhất trong một lượt hỏi.

17/12 (người dùng chốt sau khi thử kính): bỏ bộ chọn một nhãn cho cả ảnh, ngưỡng xác suất, câu hướng dẫn và lượt đọc
lại. Bộ cũ bắt buộc một mệnh giá duy nhất nên cầm ba tờ là trả "không rõ". Đo trên 110 ảnh một tờ + 10 ảnh không có tiền
(vnd_kaggle, Terra): cũ đúng 51, từ chối 59; prompt này đúng 71, sai 1, sai nhưng có nói "Có vẻ là" 8, từ chối 30, không
bịa tiền ở ảnh không có tiền. p50/p90 1,40/2,10 s (cũ 1,23/1,94 s).
"""

import io

from PIL import Image

import config
from models import llm
from pipeline.image_buffer import resize_jpeg

_PROMPT = (
    "Người dùng đang đưa tiền mặt Việt Nam trước kính và muốn biết có bao nhiêu tiền. Nhìn kỹ ảnh, tự đếm từng tờ rồi "
    "trả lời.\n"
    "Xét mọi tờ, kể cả tờ chỉ lộ một dải hay bị tay che một phần; mỗi mép tờ hoặc mảng màu riêng là một tờ. Đọc số in "
    "trên tờ, đếm đủ số 0, rồi đối chiếu màu: 10 nghìn vàng nâu; 20 nghìn xanh dương nhạt; 50 nghìn hồng tím; 100 nghìn "
    "xanh lá; 200 nghìn đỏ cam; 500 nghìn xanh lơ đậm; 5 nghìn xanh lam xám; 2 nghìn nâu; 1 nghìn tím xám.\n"
    "Cách nói:\n"
    "- Một tờ: nói ngay mệnh giá, ví dụ \"50 nghìn đồng.\"\n"
    "- Nhiều tờ: nói tổng trước rồi từng loại, ví dụ \"40 nghìn đồng. Hai tờ 10 nghìn, một tờ 20 nghìn.\"\n"
    "- Đọc được tờ nào thì luôn nói tờ đó kèm tổng các tờ đã đọc. Có tờ chưa chắc thì mở đầu bằng \"Có vẻ là\"; có tờ "
    "không đọc ra thì thêm \"còn một tờ chưa đọc rõ, bạn xoè rộng thêm nhé.\"\n"
    "- Chỉ khi không đọc được tờ nào mới nói chưa đọc được, kèm một cách đưa lại cho dễ đọc. Đừng đoán mệnh giá khi "
    "không thấy số lẫn màu. Không có tiền trong ảnh thì nói không thấy tiền.\n"
    "Nói số bằng \"nghìn đồng\". Không tả màu, không tả cảnh, không nói thừa."
)

_SEVERAL = (
    "\nCác ảnh kèm theo chụp liên tiếp CÙNG một xấp tiền trong khoảng hai giây. Ảnh nào rõ hơn thì tin ảnh đó, ghép những gì "
    "thấy ở các ảnh để đọc. Mỗi tờ chỉ đếm một lần, không cộng dồn giữa các ảnh. Ảnh không có tiền thì bỏ qua."
)


def messages(system: str, text: str, images: list[bytes]) -> list[dict]:
    """Một câu hỏi kèm một hoặc nhiều ảnh của cùng xấp tiền."""
    task = _PROMPT + (_SEVERAL if len(images) > 1 else "")
    content = [*(llm.image_part(image) for image in images),
               {"type": "text", "text": f'{task}\n\nNgười dùng nói: "{text}"'}]
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def prepare_frame(jpeg: bytes) -> bytes:
    """Giữ ảnh VGA trở lên ở cỡ đọc chữ. Nguồn nhỏ (QVGA trở xuống) nội suy một lần để model có thêm điểm lấy mẫu."""
    limit = config.LLM_OCR_IMAGE_MAX_SIDE
    with Image.open(io.BytesIO(jpeg)) as image:
        side = max(image.size)
        if side <= 320 and side < min(640, limit):
            scale = min(640, limit) / side
            size = tuple(max(1, round(x * scale)) for x in image.size)
            out = io.BytesIO()
            image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(out, format="JPEG", quality=95)
            return out.getvalue()
    return resize_jpeg(jpeg, limit, 90)
