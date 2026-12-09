"""Prompt cho Gemini đọc chữ thẳng từ ảnh.

Trước đây bước đọc chữ do PaddleOCR chạy cục bộ đảm nhiệm, rồi mới đưa text
sang Gemini dịch — hai chặng, chặng đầu chạy CPU nên tốn hàng chục giây. Giờ
gộp thành một lượt gọi: Gemini vừa đọc vừa dịch, và tự xử lý được ảnh chụp
nghiêng/ngược nên không cần bước chỉnh hướng riêng.
"""
# Mốc quy ước cho trường hợp không có chữ. Không có nó thì mỗi lần Gemini chế
# một câu báo lỗi khác nhau, không tách được "ảnh không có chữ" khỏi nội dung
# đọc được thật.
NO_TEXT_SENTINEL = "KHONG_CO_CHU"

_COMMON = (
    "Bạn đang hỗ trợ người khiếm thị đọc chữ trong ảnh họ vừa chụp. Ảnh có thể "
    "bị nghiêng hoặc ngược chiều — tự xoay lại trong đầu rồi hãy đọc. "
    f"Nếu trong ảnh không có chữ nào đọc được (mờ, thiếu sáng, không có chữ), "
    f"chỉ trả về đúng một từ: {NO_TEXT_SENTINEL}\n"
    "Ngược lại, chỉ trả về nội dung cần đọc, không thêm lời giải thích, không "
    "mô tả bố cục hay màu sắc.\n"
    # Người khiếm thị không kiểm lại được điều nghe: một con số bịa còn hại hơn một chỗ bỏ sót.
    "Chỉ đọc chữ NHÌN THẤY RÕ. Không đoán, không bịa, không tự điền cho đủ. "
    "Chữ bị mờ, quá nhỏ, bị che hoặc bị cắt dở ở mép ảnh thì bỏ qua đoạn đó; riêng số "
    "(giá, số điện thoại, ngày, mã) không đọc chắc thì nói \"không đọc rõ số\" thay vì đoán. "
    "Mỗi dòng chữ chỉ đọc một lần, không lặp lại.\n\n"
)

_NORMAL = _COMMON + (
    "Đọc toàn bộ chữ trong ảnh, mỗi chữ đúng một lần. Chữ tiếng Việt thì đọc nguyên văn, không diễn đạt lại. "
    "Chữ nước ngoài (tiếng Anh, Hàn, Trung...) thì BẮT BUỘC dịch sang tiếng Việt tự nhiên và chỉ nói bản dịch, "
    "không nói bản gốc, không thêm nhãn \"Dịch:\". Ví dụ: \"OPEN 24 HOURS\" -> \"Mở cửa 24 giờ\"; "
    "\"CAUTION: WET FLOOR\" -> \"Cẩn thận, sàn ướt\"; \"Please use the stairs\" -> \"Vui lòng đi cầu thang bộ\". "
    "Riêng tên thương hiệu, nhãn hàng, tên riêng và mã số thì giữ nguyên, không dịch: "
    "\"Samsung WARRANTY 12 MONTHS\" -> \"Samsung, bảo hành 12 tháng\". "
    "Con số cứ viết bằng chữ số (máy đọc sẽ tự đọc thành lời). Không đọc lại nội dung lần hai."
)

_SPECIALIZED = _COMMON + (
    "Đọc toàn bộ chữ trong ảnh rồi dịch sang tiếng Việt, nhưng GIỮ NGUYÊN "
    "(không dịch) các thuật ngữ chuyên ngành, tên riêng, mã số, đơn vị đo. "
    "Chỉ dịch phần văn bản thông thường xung quanh."
)

_RAW = _COMMON + (
    "Đọc nguyên văn toàn bộ chữ trong ảnh, giữ đúng ngôn ngữ gốc — KHÔNG DỊCH, "
    "không diễn giải lại."
)


def build(mode: str) -> str:
    from . import Mode

    if mode == Mode.SPECIALIZED:
        return _SPECIALIZED
    if mode == Mode.RAW:
        return _RAW
    return _NORMAL
