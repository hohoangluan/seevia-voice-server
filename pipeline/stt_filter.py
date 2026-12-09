"""Lọc chữ STT bịa từ tạp âm (08/12, kính thật qua loa PC).

Zipformer luôn trả ít nhất một token kể cả trên tạp âm thuần: bản thu kính KHÔNG có lời (VAD báo im ở mọi ngưỡng)
giải cả đoạn ra "Đây" (log-prob -1,93); mô phỏng chuỗi kính (AGC bậc thang của firmware + ồn) cho 200/200 lần ra
chữ: "Không", "Và", "Ờ", "Rồi", "<"... Lượt thật "Đây" bị Clef gán music_play và server hỏi "Mở nhạc phải không?".

Không lọc thuần theo độ tin cậy: lệnh đúng "Cấp cứu" trên bàn đo có log-prob trung bình tới -4,42, thấp hơn chữ bịa.
Nên chia hai mức:
  - `is_noise`: cả câu chỉ là từ đệm (không lệnh nào chỉ gồm chúng) -> coi như không có lời, ở MỌI đường.
  - `accept_fallback`: đường dự phòng khi VAD báo im mà mức âm không im (`StreamingTranscriber.fallback`) —
    chỉ nhận khi đủ tin cậy, vì ở đây chính VAD đã nghi không có người nói.
"""

import re

import config

# Từ đệm/hư từ không bao giờ tự làm thành lệnh. KHÔNG thêm lời đáp có/không ("có", "không", "ừ", "ừm", "vâng"...),
# từ dừng ("dừng", "tắt", "thôi") hay "rồi": chúng là câu trả lời thật cho câu hỏi xác nhận.
NOISE_WORDS = frozenset({
    "đây", "đấy", "đó", "này", "nè", "kia", "và", "ờ", "ơ", "à", "a", "ạ", "ê", "hả", "hử",
    "thì", "là", "mà", "trong", "của",
    # "Em" bịa từ ồn quán (kính thật 09/12) -> "Bạn muốn nhắn tin?"; khớp gần "em iu" là nhắn nhầm người thật.
    "em",
})
_MAX_NOISE_WORDS = 2
# Với nhạc nền E2E, Silero giữ hơn 2 giây audio nhưng Zipformer chỉ ra “Ừ” (-3,05).
# Chỉ lọc điểm thấp trên một đoạn dài, để giữ lời đáp ngắn và lệnh nhiều từ.
LONG_SINGLE_WORD_S = 2.0
_LONG_SINGLE_WORD_MIN_LOGPROB = -2.5


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", (text or "").lower()).split()


def is_noise(text: str) -> bool:
    """Câu không có nội dung: rỗng sau khi bỏ ký hiệu ("<"), hoặc ≤ 2 từ và toàn từ đệm ("Đây", "Trong đó")."""
    words = _words(text)
    return not words or (len(words) <= _MAX_NOISE_WORDS and all(w in NOISE_WORDS for w in words))


def accept_fallback(text: str, mean_log_prob: float | None) -> bool:
    """Bản giải cả đoạn khi VAD không thấy tiếng: nhận khi không phải từ đệm và đủ tin cậy.

    Một từ cần tin cậy cao hơn (tạp âm thuần cho đúng một token: "Không" -2,9…-3,6); nhiều từ thì chữ bịa trên tạp
    âm mô phỏng cao nhất -2,05 ("Và tiếp tục"). Không có điểm (model/test không trả log-prob) -> không nhận.
    """
    if mean_log_prob is None or is_noise(text):
        return False
    floor = config.STT_FALLBACK_MIN_LOGPROB_1W if len(_words(text)) == 1 else config.STT_FALLBACK_MIN_LOGPROB
    return mean_log_prob >= floor


def is_weak_single_word(text: str, mean_log_prob: float | None) -> bool:
    return (mean_log_prob is not None and mean_log_prob < _LONG_SINGLE_WORD_MIN_LOGPROB
            and len(_words(text)) == 1)
