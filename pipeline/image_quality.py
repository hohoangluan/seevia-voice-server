"""Cổng lọc ảnh đầu vào, chạy SAU khi đã biết intent.

Phải biết người dùng hỏi gì rồi mới quyết định được ảnh có đạt hay không: cùng
một tấm ảnh là vô dụng với "đọc chữ giùm tôi" nhưng hoàn toàn không liên quan
tới "gọi cho mẹ". Chặn trước khi biết intent thì `chat` và 9 action điều khiển
điện thoại — vốn không hề đọc ảnh — vẫn bị một tấm ảnh xấu chặn đứng.

Camera hiện dùng (1600x1200) cho sharpness thấp một cách HỆ THỐNG trên toàn bộ
ảnh chụp được, không riêng ảnh nào: đo trên 83 request thật cùng độ phân giải,
Laplacian variance native ra min=0.70 median=19.38 max=108.94. Không có ngưỡng
nào tách được "ảnh mờ" khỏi "ảnh bình thường của máy này" mà không loại nhầm
phần lớn request hợp lệ — nên ngưỡng ở đây chỉ bắt outlier cực đoan, KHÔNG đảm
bảo ảnh đủ nét để đọc đúng mọi chi tiết.

Với cổng đọc tiền, tính ở nguyên độ phân giải gốc: đo thử cho thấy resize (kể cả
Lanczos chất lượng cao) tự làm mượt đúng phần nhiễu tần số cao mà Laplacian
variance cần đo, khiến ảnh mờ thật (7.25 ở gốc) trông như bình thường (200 sau
khi resize về 640) — resize sai một bước là mất tín hiệu.

Cũng không dùng `PIL.ImageFilter.Kernel`: bộ lọc đó chạy trên ảnh 8-bit và tự
clamp giá trị trung gian về [0, 255], làm variance đo được sai lệch cả chục
lần so với convolution float64 thật (đo thử: 79.45 vs 7.25 trên cùng ảnh).
"""
import io
import logging

import cv2
import numpy as np
from PIL import Image, ImageStat

import config
from schemas import Intent

logger = logging.getLogger("blind_assist")

_TOO_DARK = "Quá tối. Bạn ra chỗ sáng hơn rồi nói lại nhé."
_TOO_BRIGHT = "Quá sáng. Bạn tránh đèn chiếu thẳng vào kính rồi nói lại nhé."
_TOO_BLURRY = "Ảnh bị mờ. Bạn giữ yên đầu rồi nói lại nhé."
_NO_IMAGE = "Chưa nhận được ảnh từ kính. Bạn nói lại nhé."
SCENE_DARK = "Tối quá, tôi không nhìn rõ phía trước."
SCENE_GLARE = "Chói quá, tôi không nhìn rõ phía trước."
SCENE_BLUR = "Mờ quá, tôi không nhìn rõ phía trước."
SCENE_UNCLEAR = "Tôi không nhìn rõ phía trước."

# Câu cố định của module này, để `pipeline/phrases.py` dựng sẵn audio.
STATIC_SPEECH = (
    _TOO_DARK, _TOO_BRIGHT, _TOO_BLURRY, _NO_IMAGE,
    SCENE_DARK, SCENE_GLARE, SCENE_BLUR, SCENE_UNCLEAR,
)
# Chỉ câu hỏi vật cản: tả cảnh/hỏi ảnh vẫn trả lời được (và tự nói mờ) trên ảnh hơi mờ; cổng mới loại oan 8/244
# ảnh dùng được, không đáng cho hai intent không liên quan an toàn.
SCENE_INTENTS = frozenset({Intent.HAZARD})

# Intent thật sự đọc ảnh. Các intent còn lại (`chat` và 9 action điều khiển điện
# thoại) vẫn nhận tham số `image` nhưng bỏ qua nó, nên chất lượng ảnh không đổi
# được một chữ nào trong câu trả lời — chặn chúng chỉ là từ chối oan.
_READS_IMAGE = frozenset({
    Intent.OCR, Intent.FIND, Intent.MONEY, Intent.SPACE, Intent.ASK, Intent.HAZARD,
})

# Chỉ `money` mới chặn thêm theo độ nét, và đây là ngưỡng phòng xa chứ không
# phải ngưỡng đo được: chưa có ca nào chứng minh ảnh mờ khiến đọc sai mệnh giá.
# Giữ lại vì đây là intent duy nhất mà câu trả lời sai đắt hơn hẳn câu "chụp
# lại" — đọc nhầm 500 nghìn thành 20 nghìn là mất tiền thật.
#
# Cổng Laplacian này dành riêng cho tiền, vì có bằng chứng ngược: ảnh bức
# tường trắng (request410, sharpness 0.92) bị cổng này từ chối bằng câu "giữ
# chắc tay" — chẩn đoán sai, ảnh nét bình thường, chỉ là chủ thể phẳng. Thả cho
# đi tiếp thì cả ba handler trả lời đúng và có ích hơn hẳn:
#   space -> "một bề mặt phẳng, có thể là bức tường trắng hoặc cánh cửa trơn màu"
#   ocr   -> "Không thấy rõ chữ trong ảnh, vui lòng chụp lại."
#   find  -> "Tôi không thấy rõ cái ly, vui lòng chụp lại gần hơn."
_NEEDS_SHARPNESS = frozenset({Intent.MONEY})


def _sharpness(arr: np.ndarray) -> float:
    """Phương sai Laplacian 3x3, convolution float64 thủ công (xem lý do ở docstring module)."""
    lap = (
        arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
        - 4 * arr[1:-1, 1:-1]
    )
    return float(lap.var())


def measure(image_bytes: bytes, *, need_sharpness: bool = True) -> tuple[float, float] | None:
    """(sharpness, brightness) đo ở độ phân giải gốc, hoặc None nếu không decode được.

    Không phải việc của gate này validate định dạng ảnh — bytes hỏng/không phải
    ảnh thì bỏ qua, để nguyên luồng cũ xử lý (đã vậy từ trước gate này tồn tại).
    """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("L")
    except Exception:  # noqa: BLE001 - bytes bất kỳ, không riêng lỗi PIL nào
        return None

    if min(img.size) < 3:
        return None
    if not need_sharpness:
        # Histogram trên cùng ảnh xám 8-bit cho đúng trung bình của toàn bộ pixel.
        return 0.0, ImageStat.Stat(img).mean[0]
    arr = np.asarray(img, dtype=np.float64)
    return _sharpness(arr), float(arr.mean())


def check(sharpness: float, brightness: float, need_sharpness: bool = True) -> str | None:
    """Câu từ chối (đọc được cho người khiếm thị) nếu ảnh là outlier cực đoan, None nếu đạt.

    `need_sharpness=False` bỏ qua riêng luật độ nét, cho các intent mà ảnh phẳng
    vẫn là một câu trả lời hợp lệ (xem `_NEEDS_SHARPNESS`).
    """
    if brightness < config.IMAGE_MIN_BRIGHTNESS:
        return _TOO_DARK
    if brightness > config.IMAGE_MAX_BRIGHTNESS:
        return _TOO_BRIGHT
    if need_sharpness and sharpness < config.IMAGE_MIN_SHARPNESS:
        return _TOO_BLURRY
    return None


def scene_reject_reason(gray: np.ndarray | None) -> str | None:
    """Cổng chung cho ảnh lượt và khung nav đã giải mã, theo luma 8-bit."""
    if gray is None or min(gray.shape) < 3:
        return SCENE_UNCLEAR
    brightness = cv2.mean(gray)[0]
    if brightness < config.IMAGE_MIN_BRIGHTNESS:
        return SCENE_DARK

    # Chuẩn hóa thang không gian về QVGA cho thước đo cảnh. Hạ nhiễu JPEG và
    # nhiễu hàng trước khi đo gradient, vì nhiễu cao tần có thể giả làm chi tiết.
    height, width = gray.shape
    if width > 320:
        gray = cv2.resize(gray, (320, max(3, round(height * 320 / width))), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().cumsum()
    low, high = np.searchsorted(hist, (0.1 * gray.size, 0.9 * gray.size))
    contrast = high - low
    shadows = hist[29] / gray.size
    clipped = 1 - hist[244] / gray.size
    if shadows > 0.8 and contrast < 38:
        return SCENE_DARK
    if clipped > 0.98 and hist[229] == 0 and brightness > config.IMAGE_MAX_BRIGHTNESS:
        return SCENE_GLARE
    if contrast < 12:
        # Tường trơn và giấy trắng vẫn tả được. Độ tương phản thấp tự nó
        # không chứng minh mất nét, kể cả khi chữ chỉ chiếm một vùng nhỏ.
        return None

    _, deviation = cv2.meanStdDev(gray)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    edges_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    sharpness = (cv2.norm(edges_x, cv2.NORM_L2SQR) + cv2.norm(edges_y, cv2.NORM_L2SQR)) / (
        gray.size * max(1.0, float(deviation[0, 0]) ** 2)
    )
    if clipped > 0.25 and shadows > 0.2 and sharpness < 0.55:
        return SCENE_GLARE
    # Tăng sàn ở ảnh thiếu sáng và ít tương phản, nơi nhiễu hàng giả nét.
    # Sàn thấp hơn cho ảnh sáng hoặc tương phản mạnh để giữ vật có mảng màu trơn.
    if sharpness < (1.35 if brightness < 115 and contrast < 110 else 0.28):
        return SCENE_BLUR
    return None


def reject_reason(intent: str, image_bytes: bytes | None) -> str | None:
    """Câu từ chối ảnh cho `intent`, hoặc None nếu request được đi tiếp.

    Gọi sau khi đã có intent. Intent không đọc ảnh thì thoát ngay, không decode
    gì — vừa khỏi từ chối oan, vừa khỏi tốn CPU: decode 1600x1200 rồi chạy
    Laplacian float64 mất khoảng 0.1s cho mỗi request, kể cả request "gọi cho
    mẹ" không hề dùng tới ảnh.
    """
    if intent not in _READS_IMAGE:
        return None

    if not image_bytes:
        # Tới đây nghĩa là người dùng vừa hỏi một câu CẦN ảnh mà không có ảnh
        # nào. Nói thẳng thay vì để handler gửi ảnh rỗng cho Gemini và nhận về
        # một câu mô tả bịa.
        logger.info("intent=%s nhưng không có ảnh", intent)
        return _NO_IMAGE

    if intent in SCENE_INTENTS:
        gray = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        reason = scene_reject_reason(gray)
        if reason:
            logger.info("ảnh cảnh intent=%s -> từ chối: %s", intent, reason)
        return reason

    need_sharpness = intent in _NEEDS_SHARPNESS
    measured = measure(image_bytes, need_sharpness=need_sharpness)
    if measured is None:
        # Không decode được: để nguyên luồng cũ xử lý, không tự ý chặn.
        return None

    sharpness, brightness = measured
    reason = check(sharpness, brightness, need_sharpness=need_sharpness)
    logger.info(
        "ảnh sharpness=%s brightness=%.1f intent=%s%s",
        f"{sharpness:.2f}" if need_sharpness else "-", brightness, intent,
        f" -> từ chối: {reason}" if reason else "",
    )
    return reason


_REASON_CODES = {
    _TOO_DARK: "dark", _TOO_BRIGHT: "bright", _TOO_BLURRY: "blurry", _NO_IMAGE: "no_image",
    SCENE_DARK: "dark", SCENE_GLARE: "bright", SCENE_BLUR: "blurry", SCENE_UNCLEAR: "unreadable",
}


def reason_code(reason: str) -> str:
    """Mã ngắn của lý do từ chối (cho thống kê, không ghi câu nói)."""
    return _REASON_CODES.get(reason, "other")


def lane_b_reject_reason(intent: str, image_bytes: bytes) -> str | None:
    """Gate ảnh tối/mờ cho làn B. Trang giấy trắng có thể sáng mà chữ vẫn rõ."""
    reason = reject_reason(intent, image_bytes)
    if reason is not None and reason_code(reason) in ("dark", "blurry"):
        return reason
    return None
