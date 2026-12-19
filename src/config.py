import os

from dotenv import load_dotenv

# `.env` ở gốc dự án là chỗ chính (mẫu: .env.example); `models/.env` giữ lại cho
# cấu hình cũ. load_dotenv không ghi đè biến đã có, nên file nạp trước thắng.
# Repository root (this file lives in <root>/src): .env, models/ (weights), certs/, assets/ and data/ sit there.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_ROOT, ".env"))
load_dotenv(os.path.join(_ROOT, "models", ".env"))


def get(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


# Model download caches (HuggingFace/torch/PaddleX) mặc định nằm ở
# %USERPROFILE% (ổ C). Trỏ về đây (trong project, ổ D) để không ăn ổ C.
_CACHE_ROOT = get("MODEL_CACHE_DIR", os.path.join(_ROOT, "models", ".cache"))
os.environ.setdefault("HF_HOME", os.path.join(_CACHE_ROOT, "huggingface"))
os.environ.setdefault("TORCH_HOME", os.path.join(_CACHE_ROOT, "torch"))
# Không đặt HF_HUB_OFFLINE ở đây: lần chạy đầu vieneu phải tải model/voices từ
# huggingface.co. Khi models/.cache/huggingface đã đủ file, đặt HF_HUB_OFFLINE=1 trong
# môi trường (hoặc .env) để vieneu khỏi gọi HEAD lên mạng mỗi lần nạp (chậm lúc khởi
# động và hỏng nếu mạng chập chờn). Đặt trước khi import vieneu, nên để ở .env/shell.

STORAGE_DIR = get("STORAGE_DIR", "./storage")

# Cách trả audio về client:
#   "mp3_stream" - nén MP3 CBR 32kbps rồi stream từng mảnh (mặc định). 1/8
#                  dung lượng PCM trần — đỡ tải WiFi/MCU, MCU cần decoder MP3.
#   "pcm_stream" - stream PCM trần theo từng mảnh, phát dần được, không cần
#                  decoder ở MCU (đẩy thẳng I2S).
#   "wav"        - tổng hợp xong cả câu rồi gửi một file WAV hoàn chỉnh.
#
# "wav" bắt người dùng chờ tổng hợp xong cả bài mới nghe được tiếng đầu — với
# câu trả lời 35s audio là chờ thêm ~14s đứng im. Quá lâu, nên mặc định là
# stream, và chống ngắt quãng bằng `AUDIO_PREROLL_SECONDS` bên dưới.
RESPONSE_FORMAT = get("RESPONSE_FORMAT", "auto")

# Số giây audio server gom sẵn trước khi gửi byte đầu về MCU.
#
# Mục đích: server luôn đi trước người nghe một quãng, nên mỗi lần MCU đọc
# socket là có sẵn dữ liệu — MCU không cần ring buffer lớn, chỉ cần đọc và đẩy
# thẳng I2S. Đệm nằm ở RAM server (rẻ) thay vì RAM ESP32 (~320 KB, đắt).
#
# Chọn 2.0s: khoảng nghỉ tệ nhất giữa 2 mảnh PCM đo được là 0.81s, phần dư dành
# cho jitter WiFi. Tốn thêm rất ít thời gian chờ vì TTS sinh nhanh gấp ~2.5 lần
# tốc độ phát — gom 2s audio chỉ mất ~0.8s.
AUDIO_PREROLL_SECONDS = float(get("AUDIO_PREROLL_SECONDS", "2.0"))
# Chế độ phát âm thanh đệm ban đầu:
#   "warm_melodic" - âm thanh đệm warm_melodic.wav nén IMA ADPCM (mặc định).
#   "chime"        - tiếng chuông Sound Effect êm tai ("Bính Boong" Earcon).
#   "voice"        - câu thoại tiếng Việt ("Đã tiếp nhận yêu cầu").
AUDIO_PREROLL_MODE = get("AUDIO_PREROLL_MODE", "warm_melodic")
# Nhịp các câu trấn an ("hệ thống đang xử lý, bạn chờ một chút") trong lúc chờ.
#
# Phân biệt hai loại câu, đừng gộp: câu BÁO TIẾN ĐỘ (đã tìm được bài X, đã mở
# ứng dụng, kết quả cuối) luôn nói ngay khi có, không chịu nhịp này; nhịp dưới
# đây chỉ điều khiển câu TRẤN AN — thứ không mang thông tin mới, chỉ để người
# dùng biết máy còn sống.
#
# Giãn cách tính từ lúc ĐẨY câu ra, mà mỗi câu đọc lên mất 2-3 giây, nên giãn
# cách 4s cũ chỉ để lại ~1s im lặng giữa hai câu: nghe thành một tràng liên tục,
# nói nhiều hơn cả nội dung thật. Nghe thử thấy đúng là dồn dập.
#
# Nên: lần đầu chờ lâu hơn (phần lớn request xong trước mốc này, không nói câu
# nào), và giãn dần ra sau mỗi câu — chờ càng lâu thì càng ít cần nhắc lại.
# Với `music_play` chờ 40s: 4 câu (mốc 4s, 13s, 26s, 40s) thay vì 10 câu.
SPEECH_FIRST_NOTICE_SECONDS = float(get("SPEECH_FIRST_NOTICE_SECONDS", "4.0"))
SPEECH_NOTICE_INTERVAL_SECONDS = float(get("SPEECH_NOTICE_INTERVAL_SECONDS", "9.0"))
SPEECH_NOTICE_BACKOFF = float(get("SPEECH_NOTICE_BACKOFF", "1.4"))
SPEECH_NOTICE_MAX_INTERVAL_SECONDS = float(get("SPEECH_NOTICE_MAX_INTERVAL_SECONDS", "18.0"))

# Nhịp nhường cuối cùng trước khi cam kết nói một câu trấn an.
#
# Audio phát tuần tự, nên câu đã đẩy vào luồng là không rút lại được: kết quả
# thật về ngay sau đó vẫn phải xếp hàng chờ đọc xong câu trấn an. Một câu trấn
# an dài khoảng 2,5 giây, nên nói hụt ngay trước lúc có kết quả là bắt người
# dùng chờ thêm chừng ấy để nghe một câu đã hết tác dụng.
#
# 0,5 giây: đủ để cứu những lần kết quả về sát mốc, và đó cũng là toàn bộ giá
# phải trả khi thật sự còn phải chờ lâu.
SPEECH_NOTICE_GRACE_SECONDS = float(get("SPEECH_NOTICE_GRACE_SECONDS", "0.5"))

# Chỗ thở chèn giữa hai câu liền nhau trong cùng một luồng audio.
#
# TTS chỉ tổng hợp trong phạm vi từng câu, nên nối thẳng lại là một tràng tiếng
# liên tục. Người khiếm thị chỉ có kênh âm thanh để theo dõi: câu chào, câu trấn
# an, câu kết quả và đoạn model viết dính liền nhau thì không nghe ra ranh giới,
# và một đoạn trả lời dài thành khó bám.
#
# 0,45 giây: đủ nghe rõ là đã sang câu khác, còn dưới quãng nghỉ tự nhiên giữa
# hai câu của người nói (~0,6s) nên không thành lê thê. Câu trả lời 5 câu dài
# thêm 1,8 giây — trả giá bằng chừng đó để nghe kịp.
SPEECH_SENTENCE_PAUSE_SECONDS = float(get("SPEECH_SENTENCE_PAUSE_SECONDS", "0.45"))

# Nối mượt giữa các câu (xem `pipeline/tts.py::_Joiner`): quãng nghỉ theo LOẠI chỗ nối thay vì
# luôn 0,45 s. Câu bị cắt giữa cụm ("... đang hiển | thị thông báo") mà nghỉ 0,45 s nghe như khựng.
#   CLAUSE  sau dấu phẩy / chấm phẩy / hai chấm
#   LINE    hết dòng không có dấu câu, dòng sau viết hoa (mục kế tiếp của biển, thực đơn)
#   SOFT    câu cắt giữa cụm
# Đặt SPEECH_SMOOTH_JOINS=0 để quay về đường cũ (luôn SENTENCE_PAUSE, không cắt lặng, không vuốt hai đầu).
SPEECH_SMOOTH_JOINS = get("SPEECH_SMOOTH_JOINS", "1") != "0"
SPEECH_CLAUSE_PAUSE_SECONDS = float(get("SPEECH_CLAUSE_PAUSE_SECONDS", "0.18"))
SPEECH_LINE_PAUSE_SECONDS = float(get("SPEECH_LINE_PAUSE_SECONDS", "0.30"))
SPEECH_SOFT_PAUSE_SECONDS = float(get("SPEECH_SOFT_PAUSE_SECONDS", "0.0"))

# Dựng sẵn audio cho các câu cố định lúc khởi động (xem `pipeline/phrases.py`).
# Đặt "0" để tắt khi chỉ cần server lên nhanh và không quan tâm độ trễ.
TTS_PRERENDER = get("TTS_PRERENDER", "1") != "0"
PHRASE_CACHE_DIR = get("PHRASE_CACHE_DIR", os.path.join(_CACHE_ROOT, "tts_phrases"))

GEMINI_API_KEY = get("GEMINI_API_KEY", "")
GEMINI_MODEL = get("GEMINI_MODEL", "gemini-2.5-flash")
# Model riêng cho lượt có tra Google. Hạn mức grounding tính riêng theo từng
# model: đo trên cùng một key, `gemini-3.1-flash-lite` và `gemini-2.0-flash`
# trả 429 khi bật `google_search`, trong khi `gemini-2.5-flash-lite` trả lời
# đúng ngày thật. Tách ra để nhánh không tra cứu vẫn dùng model nhanh nhất.
GEMINI_SEARCH_MODEL = get("GEMINI_SEARCH_MODEL", "gemini-2.5-flash-lite")

# Model riêng cho bước phân loại ý định.
#
# Bước này nằm NỐI TIẾP giữa STT và handler: người dùng chờ hết nó trước khi
# công việc thật bắt đầu, mà nó chỉ sinh ra một cái nhãn, không sinh chữ nào để
# đọc lên. Nên chọn theo độ trễ, không theo độ thông minh.
#
# Đo trên 8 câu lệnh thật, cùng prompt, cùng schema:
#   gemini-2.5-flash        trung bình 2.63s, chậm nhất 6.85s
#   gemini-2.5-flash-lite   trung bình 1.53s, chậm nhất 1.71s
#   gemini-3.1-flash-lite   trung bình 1.50s, chậm nhất 1.77s
#
# Cả ba phân loại đúng như nhau (14/14 trên bộ câu lệnh mở rộng).
#
# LƯU Ý khi đọc bảng trên: `models/.env` đang đặt `GEMINI_MODEL` =
# `gemini-3.1-flash-lite`, nên trước khi có biến này thì bước phân loại VỐN ĐÃ
# chạy trên model đó rồi — tách ra đây không nhanh thêm được giây nào. Giá trị
# của biến này là tách rời: đổi `GEMINI_MODEL` sang model to hơn cho handler sẽ
# không kéo bước phân loại chậm theo, mà đó là bước người dùng chờ trắng vì nó
# không sinh ra chữ nào để đọc lên.
GEMINI_INTENT_MODEL = get("GEMINI_INTENT_MODEL", "gemini-3.1-flash-lite")
# Số token Gemini được phép dùng để "nghĩ" trước khi trả lời. Đặt -1 để không
# đụng tới, dùng mặc định của model; 0 để tắt hẳn.
#
# CẢNH BÁO khi chỉnh: đo trên gemini-3.1-flash-lite (ảnh không gian, prompt
# describe_space), 3 lần xen kẽ mỗi bên, tắt thinking KHÔNG nhanh hơn:
#   thinking=0     median 9.03s (8.53 - 12.32)
#   thinking=1024  median 9.45s (6.53 - 9.81)
# Hai dải chồng nhau. Thời gian chờ ở bước này do mạng và tải phía Google
# quyết định (cùng lệnh gọi đó dao động 2.7s tới 12.3s trong một buổi), không
# do thinking. Đừng kết luận từ một lần đo đơn lẻ — nhiễu lớn hơn hiệu ứng.
GEMINI_THINKING_BUDGET = int(get("GEMINI_THINKING_BUDGET", "-1"))
# Trần phụ số lượt và trần chính số token ước lượng của sổ hội thoại theo kính.
CHAT_HISTORY_TURNS = int(get("CHAT_HISTORY_TURNS", "200"))
CONTEXT_MAX_TOKENS = int(get("CONTEXT_MAX_TOKENS", "30000"))
CONTEXT_FOLLOWUP_MIN = float(get("CONTEXT_FOLLOWUP_MIN", "0.5"))
# Quá ngần này giây không nói gì thì coi như cuộc trò chuyện mới, xoá lịch sử.
CHAT_HISTORY_TTL_SECONDS = float(get("CHAT_HISTORY_TTL_SECONDS", "600"))
# Ngưỡng lọc ảnh đầu vào (xem pipeline/image_quality.py để biết cách đo và vì
# sao chỉ bắt outlier cực đoan). Chỉnh qua env nếu có thêm dữ liệu thật để
# calibrate lại — ngưỡng gốc dựa trên 62 ảnh camera hiện tại, chưa nhiều.
IMAGE_MIN_SHARPNESS = float(get("IMAGE_MIN_SHARPNESS", "5"))
IMAGE_MIN_BRIGHTNESS = float(get("IMAGE_MIN_BRIGHTNESS", "30"))
IMAGE_MAX_BRIGHTNESS = float(get("IMAGE_MAX_BRIGHTNESS", "235"))
# Thư mục chứa Zipformer-vi 30M RNN-T int8 cho sherpa-onnx (encoder/decoder/
# joiner/tokens.txt). Tải từ release `asr-models` của k2-fsa/sherpa-onnx:
# sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2
STT_MODEL_DIR = get("STT_MODEL_DIR", "./models/stt")
# Số luồng CPU cho STT.
#
# Đo trên 8 câu lệnh thật (~1.1-2.0s audio mỗi câu, 5 lần/câu):
#   threads=1   median 44.9ms   chậm nhất 52.4ms
#   threads=2   median 33.5ms   chậm nhất 40.3ms
#   threads=4   median 33.5ms   chậm nhất 41.6ms
#   threads=8   median 57.1ms   chậm nhất 99.8ms
#
# Chọn 2: hết phần lợi của việc thêm luồng (4 không nhanh hơn), mà vẫn để lõi
# trống cho TTS và các lệnh gọi Gemini chạy song song trong cùng một request.
# Thêm nữa còn phản tác dụng — 8 luồng chậm hơn cả 1 luồng vì tranh nhau lõi.
STT_NUM_THREADS = int(get("STT_NUM_THREADS", "2"))

# Giải mã STT: beam search + hotword lệnh (contextual biasing của sherpa-onnx), cùng model Zipformer.
# Đo 2026-10-20 trên bàn đo câu lệnh (tools/bench_stt_cmd.py + bench_stt_report.py: 408 câu gold dev/test +
# lệnh bổ sung x 3 giọng TTS x {sạch, SNR10+ADPCM}; 2.400 clip) so với greedy cũ, mỗi lần đổi một biến:
#   cấu hình           đúng-lệnh dev-s/dev-n/test-s/test-n   intent                     WER VietMed  p90 lượt cuối
#   greedy             80,5/78,2/84,2/81,1                   87,6/83,9/87,4/87,2        14,73        ~88 ms
#   beam4 (không hw)   80,5/78,5/83,8/82,5                   87,6/83,9/87,4/87,6        14,36        ~110 ms (hoà, p=0,42)
#   hotword 2.0, 4 đường   82,1/79,7/86,3/86,3               88,0/84,8/88,0/88,2        14,36        112 ms (+24)
#   + tên người thân   84,1/82,1/88,0/88,0                   88,0/84,8/88,0/88,2        14,36        113 ms (+25)  <- chọn
# Câu bất đồng (cộng 4 ô): từ khoá lệnh +64/-4, intent +33/-16 (p=0,021), WER VietMed 17 clip tốt/7 tệ.
# Hotword điểm 1,0 yếu, 3,0 thêm 2 câu chat bị chèn lệnh, 5,0 phá WER (+1,3 điểm) và chèn 13 câu chat.
# Model khác đều thua: ChunkFormer-large (WER VietMed 17,98), Zipformer-vi 70M (16,2), Omnilingual 300M và
# Moonshine-vi (trễ ~1000 và ~400 ms). Chi tiết: .superpowers/sdd/2026-10-19-glasses-calls-messages/stt-opt-report.md
# `greedy_search` để quay lại cách cũ (hotword chỉ có tác dụng với modified_beam_search).
STT_DECODING = get("STT_DECODING", "modified_beam_search")
STT_BEAM_PATHS = int(get("STT_BEAM_PATHS", "4"))
STT_HOTWORDS_SCORE = float(get("STT_HOTWORDS_SCORE", "2.0"))
# Bật danh sách từ lệnh cố định (pipeline.stt.COMMAND_HOTWORDS), hoặc tệp riêng mỗi dòng một cụm CHỮ HOA.
STT_HOTWORDS = get("STT_HOTWORDS", "1") != "0"
STT_HOTWORDS_FILE = get("STT_HOTWORDS_FILE", "")
# Hotword theo người dùng (tên người thân từ care_links, `stt.set_user_hotwords`): tên đúng 90-92% -> 97-98%.
STT_USER_HOTWORDS = get("STT_USER_HOTWORDS", "1") != "0"

# STT hai nhánh song song (pipeline/stt_dual.py, docs/2026-10-22-stt-hai-nhanh.md): nhánh 2 nghe cùng audio, hai chuỗi
# từ được căn chỉnh, chỗ mâu thuẫn thì Gemma chọn trong các câu ghép từ CHÍNH hai phương án đó (không tự viết câu mới).
STT_DUAL = get("STT_DUAL", "0") == "1"
STT_DUAL_MODEL_DIR = get("STT_DUAL_MODEL_DIR", "./models/stt_candidates/sherpa-onnx-zipformer-vi-int8-2025-04-20")
STT_DUAL_DECODING = get("STT_DUAL_DECODING", "greedy_search")
STT_DUAL_HOTWORDS = get("STT_DUAL_HOTWORDS", "0") == "1"
STT_DUAL_NUM_THREADS = int(get("STT_DUAL_NUM_THREADS", "2"))
# Nhánh 2 cũng giải trên partial (CPU gấp đôi lúc đang nói) để bản ghi cuối không phải chờ thêm nhánh 2.
# Bản ghi cuối chỉ đợi nhánh 2 thêm tối đa ngần này ms sau khi nhánh 1 xong; trễ hơn thì dùng nhánh 1 (bỏ phiếu trắng).
STT_DUAL_B2_WAIT_MS = float(get("STT_DUAL_B2_WAIT_MS", "40"))
STT_DUAL_PARTIAL = get("STT_DUAL_PARTIAL", "1") != "0"
# llm = Gemma chấm khi mâu thuẫn; conf = bỏ phiếu theo độ tin cậy, không LLM; none = chỉ nhánh 1.
STT_ADJUDICATE = get("STT_ADJUDICATE", "llm")
# Gemma thiên vị vị trí: hỏi cả thứ tự xuôi và đảo (hai lệnh gọi song song) rồi lấy trung bình xác suất.
STT_ADJUDICATE_DEBIAS = get("STT_ADJUDICATE_DEBIAS", "1") != "0"
# Chấm trước trên partial (xem StreamingTranscriber.partial_async): bản ghi cuối trùng partial cuối thì không chờ Gemma.
STT_ADJUDICATE_PREFETCH = get("STT_ADJUDICATE_PREFETCH", "1") != "0"
# Một nhánh rớt từ ĐẦU câu thì giữ phần đầu của nhánh còn đủ (khỏi để Gemma chọn bản đã mất "Tắt"/"Dừng").
STT_ADJUDICATE_KEEP_HEAD = get("STT_ADJUDICATE_KEEP_HEAD", "1") != "0"
STT_ADJUDICATE_KEEP_STOP = get("STT_ADJUDICATE_KEEP_STOP", "1") != "0"
STT_ADJUDICATE_TIMEOUT_S = float(get("STT_ADJUDICATE_TIMEOUT_S", "0.5"))
STT_ADJUDICATE_MIN_PROB = float(get("STT_ADJUDICATE_MIN_PROB", "0.0"))
STT_ADJUDICATE_MAX_CONFLICTS = int(get("STT_ADJUDICATE_MAX_CONFLICTS", "3"))
# all = chấm mọi lượt có mâu thuẫn; command = chỉ khi mâu thuẫn chạm từ trong cụm lệnh (đỡ gọi Gemma).
STT_ADJUDICATE_SCOPE = get("STT_ADJUDICATE_SCOPE", "all")
# Bỏ phiếu độ tin cậy (lùi khi Gemma lỗi): cộng `STT_VOTE_BIAS` cho nhánh 2; phía rỗng (rớt/chèn từ) có điểm `STT_VOTE_EMPTY`.
STT_VOTE_BIAS = float(get("STT_VOTE_BIAS", "0.0"))
STT_VOTE_EMPTY = float(get("STT_VOTE_EMPTY", "-0.5"))

TTS_VOICE = get("TTS_VOICE", "Ngọc Linh")
TTS_STYLE = get("TTS_STYLE", "tu_nhien")

# VisionCare Host API configuration (app server running on localhost:8001)
VISIONCARE_HOST_URL = get("VISIONCARE_HOST_URL", "http://127.0.0.1:8001")

# ── Thống kê sử dụng (services/usage.py) ──
# Sự kiện vận hành ghi spool trên đĩa rồi gửi lô sang AB bằng token RIÊNG (scope usage:write).
# Token rỗng: vẫn ghi spool (không mất), chỉ chưa gửi.
USAGE_ENABLED = get("USAGE_ENABLED", "1") == "1"
USAGE_ENDPOINT = get("USAGE_ENDPOINT", VISIONCARE_HOST_URL.rstrip("/") + "/api/v1/usage/events")
USAGE_API_TOKEN = get("USAGE_API_TOKEN", "")
USAGE_SPOOL_DIR = get("USAGE_SPOOL_DIR", os.path.join(STORAGE_DIR, "usage"))
USAGE_BATCH = int(get("USAGE_BATCH", "500"))
# Trần byte một lô (AB từ chối thân > 2 MiB với 413): cắt lô sớm hơn khi sự kiện to.
USAGE_BATCH_BYTES = int(get("USAGE_BATCH_BYTES", str(1024 * 1024)))
# File spool cũ hơn số ngày này bị xoá dù chưa gửi (token trống / AB tắt lâu).
USAGE_SPOOL_MAX_DAYS = int(get("USAGE_SPOOL_MAX_DAYS", "14"))
USAGE_FLUSH_S = float(get("USAGE_FLUSH_S", "5"))
# Chờ AB nhận một lô tối đa chừng này giây (lô 500 dồn lại sau khi AB tắt lâu: ~2 s, lúc DB tải nặng từng 12-20 s).
USAGE_POST_TIMEOUT_S = float(get("USAGE_POST_TIMEOUT_S", "30"))
# Tác vụ chờ người dùng (chụp lại, chọn người, xác nhận) quá hạn này không có lượt mới -> bỏ cuộc.
USAGE_ABANDON_S = float(get("USAGE_ABANDON_S", "120"))
# Cửa sổ ghép lượt vào tác vụ đang mở (tài liệu nghiệp vụ: <= 60 s ghép, 61 s không).
USAGE_MERGE_WINDOW_S = float(get("USAGE_MERGE_WINDOW_S", "60"))
# Lượt WS chờ khung `played` tối đa (độ dài audio + hạn này) rồi chốt `unconfirmed`.
USAGE_PLAYED_GRACE_S = float(get("USAGE_PLAYED_GRACE_S", "10"))
# Giữ nút ngắn hơn hạn này mà không có lời -> không tính là một lượt (dashboard: bỏ nhấn < 0,3 s).
USAGE_MIN_PRESS_MS = int(get("USAGE_MIN_PRESS_MS", "300"))
# Mỗi phiên (kết nối, cảnh báo, OCR live, nhạc, dẫn đường) đang mở báo AB còn sống sau mỗi chừng này giây.
USAGE_HEARTBEAT_S = float(get("USAGE_HEARTBEAT_S", "60"))
# Lượt làn D chờ điện thoại báo kết quả tối đa (đọc lại + cửa sổ huỷ + chờ AB) trước khi chốt RESULT_TIMEOUT.
# Lưới an toàn khi lệnh không bao giờ chạy/không ai báo; đường thường do `run_action` chốt theo ngân sách của nó.
USAGE_ACTION_WAIT_S = float(get("USAGE_ACTION_WAIT_S", "180"))
VISIONCARE_CLIENT_TOKEN = get("VISIONCARE_CLIENT_TOKEN", "")
VISIONCARE_DEVICE_ID = get("VISIONCARE_DEVICE_ID", "glasses-123")
# `user_id` (public_user_id) chủ kính, gửi AB ở các lệnh gọi/nhắn/khẩn cấp (AB kiểm kính có gắn user này không).
# Các lệnh làn D cũ chỉ gửi device_id nên VH chưa từng biết user; demo ghép glasses-123 -> user-100. Rỗng = chưa cấu hình.
VISIONCARE_USER_ID = get("VISIONCARE_USER_ID", "")

# Số giây chờ kết quả thật của một action sau khi host trả `202 Accepted`.
#
# `202` chỉ nghĩa là host đã nhận lệnh, chưa nói điện thoại làm được hay không.
# Không chờ thì người khiếm thị chỉ nghe "đã gửi yêu cầu" rồi im — không biết
# cuộc gọi có đổ chuông không, nhạc có phát không.
#
# Chọn 25s: dài hơn thời gian điện thoại cần để mở app đích và người dùng bấm
# vào thông báo, nhưng vẫn ngắn hơn deadline phía host (`contact_call` 60s,
# `music_play` 45s) nên câu trả lời không bị treo tới lúc host tự `timed_out`.
VISIONCARE_RESULT_TIMEOUT_SECONDS = float(get("VISIONCARE_RESULT_TIMEOUT_SECONDS", "25"))
# Nhịp hỏi host xem action xong chưa.
#
# Đây là độ trễ giữa lúc điện thoại thật sự xong và lúc người dùng nghe được
# kết quả — nội dung có giá trị nhất trong cả lượt, nên không để nó nằm chờ một
# cái đồng hồ. Đo thật trên 6 mốc hoàn thành khác nhau:
#
#   poll=1.00s  trễ trung bình 0.66s, tối đa 0.95s   (25 lần gọi trong 25s)
#   poll=0.50s  trễ trung bình 0.33s, tối đa 0.46s   (50 lần)
#   poll=0.25s  trễ trung bình 0.21s, tối đa 0.21s   (100 lần)
#
# Chọn 0.50: nửa độ trễ so với 1.0 mà chỉ thêm 25 lần gọi tới host chạy cùng
# máy. Xuống 0.25 chỉ mua thêm 0.12s nữa mà gấp đôi số lần gọi.
VISIONCARE_RESULT_POLL_SECONDS = float(get("VISIONCARE_RESULT_POLL_SECONDS", "0.5"))

# `music_play` chờ lâu hơn: điện thoại tự cho ứng dụng nhạc tới 35s để thật sự
# ra tiếng trước khi kết luận. Chờ ít hơn ngần ấy thì server kính luôn nói
# "điện thoại chưa phản hồi" và nuốt mất lý do thật máy đã báo về. Vẫn dưới
# deadline 45s của host cho action này.
VISIONCARE_MUSIC_RESULT_TIMEOUT_SECONDS = float(
    get("VISIONCARE_MUSIC_RESULT_TIMEOUT_SECONDS", "13")
)
VISIONCARE_FAST_ACTION_SECONDS = float(get("VISIONCARE_FAST_ACTION_SECONDS", "2.0"))
# Gọi/nhắn/khẩn cấp qua SIM: điện thoại thật gửi SMS ~2,7 s (09/12), nên chờ lâu hơn trước câu "vẫn đang làm".
VISIONCARE_SIM_ACTION_SECONDS = float(get("VISIONCARE_SIM_ACTION_SECONDS", "4.0"))
VISIONCARE_CALLBACK_TOKEN = get("VISIONCARE_CALLBACK_TOKEN", "")
# Mạng được phép gọi `/internal/action-results`. Mặc định chỉ loopback (chạy cả
# hai server trên cùng máy). Chạy Docker thì backend nằm ở container khác nên
# phải liệt kê dải mạng của Docker (xem docker-compose.yml); vẫn cần bearer token.
CALLBACK_ALLOWED_NETWORKS = tuple(
    n.strip() for n in get("CALLBACK_ALLOWED_NETWORKS", "127.0.0.0/8,::1/128").split(",") if n.strip()
)

# Goong: tên quán gần người dùng khi hỏi "tôi đang ở đâu" (toạ độ được gửi tới Goong). Trống = chỉ dùng OSM tại chỗ.
GOONG_API_KEY = get("GOONG_API_KEY", "")
GOONG_TIMEOUT_S = float(get("GOONG_TIMEOUT_S", "1.0"))
CHAT_LOCATION_REFRESH_SECONDS = float(get("CHAT_LOCATION_REFRESH_SECONDS", "240.0"))
CHAT_LOCATION_MAX_FIX_AGE_SECONDS = float(get("CHAT_LOCATION_MAX_FIX_AGE_SECONDS", "600.0"))
CHAT_LOCATION_TTL_SECONDS = float(get("CHAT_LOCATION_TTL_SECONDS", "600.0"))
CHAT_ALWAYS_SEARCH = get("CHAT_ALWAYS_SEARCH", "1") != "0"



# ── Voice server v2 (docs/design/specs/2026-10-19-voice-server-architecture-design.md) ──

# Gemma 4 26B-A4B qua API tương thích OpenAI (UIT). Đường LAN <lan-host>:8899
# đã bỏ: 2026-10-19 nó nhận TCP rồi trả "Empty reply" ở mọi đường dẫn. Vẫn nhận
# danh sách nhiều URL (cách nhau dấu phẩy): khởi động đo cả hai, dùng đường nhanh
# nhất, lỗi giữa chừng thì chuyển đường kế tiếp.
LLM_BASE_URLS = tuple(
    u.strip().rstrip("/") for u in get(
        "LLM_BASE_URLS", get("AGENT_BASE_URL", "https://llm.uit.edu.vn/gemma/v1"),
    ).split(",") if u.strip()
)
LLM_API_KEY = get("LLM_API_KEY", get("AGENT_API_KEY", ""))
LLM_MODEL = get("LLM_MODEL", get("AGENT_MODEL", "gemma-4-26b"))
# llm.uit.edu.vn cần thêm cross-sign Sectigo E46 (docs/reference/LLM_PROVIDER.md).
LLM_CA_BUNDLE = get("LLM_CA_BUNDLE", os.path.join(_ROOT, "certs", "uit-ca-bundle.pem"))
# Giữ cấu hình vLLM riêng trước khi nhánh chính có thể chuyển qua Cloudflare.
# Không dùng khoá UIT cho một máy chủ khác khi thử bản tự host.
FIND_GEMMA = get("FIND_VLM_PROVIDER", "router").strip().lower() == "gemma"
FIND_GEMMA_BASE_URL = get("FIND_GEMMA_BASE_URL", LLM_BASE_URLS[0] if LLM_BASE_URLS else "").rstrip("/")
FIND_GEMMA_API_KEY = get("FIND_GEMMA_API_KEY", LLM_API_KEY if FIND_GEMMA_BASE_URL in LLM_BASE_URLS else "")
FIND_GEMMA_MODEL = get("FIND_GEMMA_MODEL", LLM_MODEL)
FIND_GEMMA_CA_BUNDLE = get("FIND_GEMMA_CA_BUNDLE", LLM_CA_BUNDLE if FIND_GEMMA_BASE_URL in LLM_BASE_URLS else "")
# 16/12 (chấm lại 420 phản hồi đã lưu sau khi bộ đọc nhận dạng danh sách gốc của Gemma): 896/280 đúng 64/88, nhầm 6/52,
# p50 388 ms; 1280/560 đúng 67/88, nhầm 7/52, p50 516 ms; 1600/1120 đúng 68/88 nhưng nhầm 9/52, p50 877 ms. Chọn 560.
# Ảnh bộ đo chỉ rộng 768-854 px rồi phóng lên: đo lại 1120 khi có khung OV3660 thật.
FIND_GEMMA_SOFT_TOKENS = {"70": 70, "140": 140, "280": 280, "560": 560, "1120": 1120}.get(
    get("FIND_GEMMA_SOFT_TOKENS", "560").strip(), 280,
)
FIND_GEMMA_IMAGE_SIDE = int(get("FIND_GEMMA_IMAGE_SIDE", "1280"))
FIND_GEMMA_WHERE = get("FIND_GEMMA_WHERE", "1") == "1"
# Bắt tay TCP tới một host chết phải hỏng NHANH để kịp chuyển đường dự phòng.
LLM_CONNECT_TIMEOUT_S = float(get("LLM_CONNECT_TIMEOUT_S", "0.5"))
LLM_TIMEOUT_S = float(get("LLM_TIMEOUT_S", "30"))
LLM_MAX_TOKENS = int(get("LLM_MAX_TOKENS", "400"))
# Nhà cung cấp nhánh chính: "vllm" (Gemma UIT, mặc định) | "cloudflare" (Workers AI, cùng model Gemma 4 26B-A4B,
# endpoint tương thích OpenAI). "cloudflare" bỏ qua LLM_BASE_URLS/LLM_API_KEY/LLM_MODEL của UIT, lấy tài khoản từ
# CLOUDFLARE_ACCOUNT_ID/CLOUDFLARE_API_TOKEN. Thử 10/12 trên CF: tool calling + json_schema chạy; `structured_outputs`
# bị lờ (không ép nhãn), logprobs có nhưng chậm (~2,5 s), không có GET /models, không có KV cache để prewarm.
LLM_PROVIDER = get("LLM_PROVIDER", "vllm").strip().lower()
_LLM_CF = LLM_PROVIDER == "cloudflare"
if _LLM_CF:
    LLM_BASE_URLS = (f"https://api.cloudflare.com/client/v4/accounts/{get('CLOUDFLARE_ACCOUNT_ID', '')}/ai/v1",)
    LLM_API_KEY = get("CLOUDFLARE_API_TOKEN", "")
    LLM_MODEL = get("LLM_CF_MODEL", "@cf/google/gemma-4-26b-a4b-it")
    LLM_CA_BUNDLE = ""
    LLM_CONNECT_TIMEOUT_S = float(get("LLM_CF_CONNECT_TIMEOUT_S", "2.0"))
# Khả năng của nhánh chính (mặc định theo nhà cung cấp, ghi đè được từng cờ).
LLM_STRUCTURED = get("LLM_STRUCTURED", "0" if _LLM_CF else "1") in ("1", "true", "yes")  # structured_outputs.choice
LLM_LOGPROBS = get("LLM_LOGPROBS", "0" if _LLM_CF else "1") in ("1", "true", "yes")
LLM_SCHEMA = get("LLM_SCHEMA", "1") in ("1", "true", "yes")  # response_format json_schema
LLM_TOOLS = get("LLM_TOOLS", "1" if _LLM_CF else "0") in ("1", "true", "yes")  # trích tham số bằng tool calling
LLM_PREWARM = get("LLM_PREWARM", "0" if _LLM_CF else "1") in ("1", "true", "yes")  # nạp KV cache (chỉ vLLM)
# GET để đo/giữ kết nối nóng; rỗng = `{base}/models` (vLLM). CF không có /models: kiểm token (không tốn lượt).
LLM_PROBE_URL = get("LLM_PROBE_URL", "https://api.cloudflare.com/client/v4/user/tokens/verify" if _LLM_CF else "")
# Nhánh LLM chính thức chạy 9router http://127.0.0.1:20128/v1 + `cx/gpt-6.1-terra` (KHÔNG logprobs/JSON enum) —
# docs/reference/LLM_PROVIDER.md "Nhánh phụ". URL trống = tắt hẳn. 17/12: bỏ Gemini qua 9router (`ag/*`, đã trả 403), dùng Terra.
LLM_ALT_BASE_URLS = tuple(u.strip().rstrip("/") for u in get("LLM_ALT_BASE_URLS", "").split(",") if u.strip())
LLM_ALT_API_KEY = get("LLM_ALT_API_KEY", "")
LLM_ALT_MODEL = get("LLM_ALT_MODEL", "cx/gpt-6.1-terra")
LLM_ALT_CONNECT_TIMEOUT_S = float(get("LLM_ALT_CONNECT_TIMEOUT_S", "2.0"))
# Tìm đồ có đường ảnh riêng. Mặc định giữ 9router.
FIND_VLM_BASE_URL = get("FIND_VLM_BASE_URL", "http://127.0.0.1:20128/v1").rstrip("/")
FIND_VLM_MODEL = get("FIND_VLM_MODEL", "cx/gpt-6.1-terra")
FIND_VLM_API_KEY = get("FIND_VLM_API_KEY", get("LLM_ALT_API_KEY", ""))
FIND_VLM_TIMEOUT_S = float(get("FIND_VLM_TIMEOUT_S", "6"))
FIND_VLM_AFTER_S = float(get("FIND_VLM_AFTER_S", "0"))  # chờ detector bấy nhiêu giây rồi mới gọi VLM (0 = gọi ngay)
FIND_VLM_RETRY_S = float(get("FIND_VLM_RETRY_S", "0"))  # nghỉ sau lượt đã xong
FIND_VLM_INFLIGHT = min(3, max(1, int(get("FIND_VLM_INFLIGHT", "2"))))
FIND_VLM_STAGGER_S = max(0.0, float(get("FIND_VLM_STAGGER_S", "0.50")))
# 2 lượt lệch 0,5 s = ~2 lượt/giây: 30 lượt cũ cạn sau ~15 s của phiên 40 s. Đo UIT 16/12 ở nhịp này 30 s: 59/59 lượt
# 200, p50 0,37 s, p90 0,52 s, không 429.
FIND_VLM_MAX_ATTEMPTS = int(get("FIND_VLM_MAX_ATTEMPTS", "90"))
FIND_VLM_HINT_GAP_S = float(get("FIND_VLM_HINT_GAP_S", "4"))  # khoảng tối thiểu giữa hai lời nhắc xoay đầu
FIND_VLM = get("FIND_VLM", "0") == "1"
FIND_CAM_SIZE = get("FIND_CAM_SIZE", "uxga").strip().lower()
FIND_CAM_FPS = int(get("FIND_CAM_FPS", "4"))
FIND_CAM_QUALITY = int(get("FIND_CAM_QUALITY", "12"))
FIND_CAM_MIN_FPS = float(get("FIND_CAM_MIN_FPS", "2.0"))
# Đường phụ có trả logprobs / tôn trọng response_format json_schema không (9router: không cả hai).
LLM_ALT_LOGPROBS = get("LLM_ALT_LOGPROBS", "0") in ("1", "true", "yes")
LLM_ALT_SCHEMA = get("LLM_ALT_SCHEMA", "0") in ("1", "true", "yes")
# Trích tham số làn D bằng tool calling (enum danh bạ + KHÔNG_CÓ + kiểm chéo tên nghe được). Đo 08/12 (102 gold + 18
# người lạ, 3.1 FL qua 9router): tool 97/102, người lạ gán nhầm 0/18, p50 787 ms; prompt JSON 98/102 nhưng gán nhầm 10/18
# ("chị Hoa Phương" -> "chị Hoa" có thật) — bật mặc định vì an toàn. 0 = prompt JSON cũ.
LLM_EXTRACT_TOOLS = get("LLM_EXTRACT_TOOLS", "1") in ("1", "true", "yes")
# `service_tier` gửi kèm nhánh phụ. 9router cx/ (GPT Luna/Terra) "priority": trích tham số ~1,6 -> ~1,1 s (đo 08/12).
# Rỗng = không gửi (AI Studio/Gemini không hiểu khoá này).
LLM_ALT_SERVICE_TIER = get("LLM_ALT_SERVICE_TIER", "").strip()
# Nhánh phụ đi thẳng AI Studio (thay 9router — đường OAuth cá nhân): `LLM_ALT_PROVIDER=aistudio` đặt URL OpenAI-compat
# của Google + model `gemini-3.1-flash-lite` (cùng model 9router `ag/`, không có ~2.000 token prompt ẩn của Antigravity,
# stream thật). Khoá: `LLM_AISTUDIO_API_KEY` (nên là project trả phí RIÊNG để không chung quota với Decision), không có thì
# AI_STUDIO_API_KEY. Đo 10/12 trên khoá gói miễn phí: chữ đầu 1,0 s câu ngắn nhưng có lượt 9–23 s và timeout -> cần gói trả phí.
LLM_ALT_PROVIDER = get("LLM_ALT_PROVIDER", "").strip().lower()
if LLM_ALT_PROVIDER == "aistudio":
    LLM_ALT_BASE_URLS = ("https://generativelanguage.googleapis.com/v1beta/openai",)
    LLM_ALT_MODEL = get("LLM_AISTUDIO_MODEL", "gemini-3.1-flash-lite")
    LLM_ALT_API_KEY = get("LLM_AISTUDIO_API_KEY", "") or get("AI_STUDIO_API_KEY", "")
    LLM_ALT_SERVICE_TIER = ""
# Ép mục đích sang nhánh phụ: "answer=alt,extract=alt" (mục đích: answer classify extract money ocr stt_pick
# prewarm other). Rỗng = mọi thứ qua Gemma.
LLM_ROUTE = get("LLM_ROUTE", "")
# Nhánh được chọn hỏng TRƯỚC chữ đầu (mọi đường lỗi, 429/5xx) → thử nhánh kia, chỉ với các mục đích dưới đây.
# classify (trần 0,8 s → Clef), money (không xác suất = luôn từ chối), stt_pick (đã có lùi `conf`) không dự phòng.
LLM_FALLBACK = get("LLM_FALLBACK", "1") not in ("0", "false", "no")
# Trần chờ chữ đầu của nhánh phụ khi còn nhánh dự phòng (0 = tắt). AI Studio gói miễn phí có lượt 9–23 s (đo 10/12, 12/12):
# quá trần thì bỏ, sang nhánh kia thay vì để kính im.
LLM_ALT_FIRST_TOKEN_S = float(get("LLM_ALT_FIRST_TOKEN_S", "0"))
LLM_FALLBACK_PURPOSES = tuple(
    p.strip() for p in get("LLM_FALLBACK_PURPOSES", "answer,ocr,extract,other").split(",") if p.strip()
)
# Cạnh dài ảnh gửi cho Gemma. Ảnh UXGA 1600px gửi nguyên là nhiều token ảnh hơn
# và upload lâu hơn mà Gemma vẫn thu về độ phân giải nội bộ của nó.
# 16/12: 896 -> 1024 để giữ trọn ảnh lượt XGA của kính OV3660 (hello_ok.turn_size). Đo Terra 6 ảnh kính thật: chữ đầu
# p50 1,12 s (896) vs 1,15 s (1024), max 1,58 vs 1,33 s — trong sai số.
LLM_IMAGE_MAX_SIDE = int(get("LLM_IMAGE_MAX_SIDE", "1024"))
# OCR cần giữ chi tiết chữ nhỏ nên ảnh chụp high-res gửi lớn hơn.
LLM_OCR_IMAGE_MAX_SIDE = int(get("LLM_OCR_IMAGE_MAX_SIDE", "1600"))
# Stream xin `usage` thật (stream_options.include_usage); 0 = không gửi, dùng ước lượng bên dưới.
LLM_STREAM_USAGE = get("LLM_STREAM_USAGE", "1") not in ("0", "false", "no")
# Ước lượng token khi phản hồi không có `usage` (lượt bị huỷ trước mảnh cuối, server không gửi usage):
# ký tự/token cho chữ tiếng Việt và token cho một ảnh. Sự kiện gắn `estimated`; hiệu chỉnh từ số thật.
LLM_EST_CHARS_PER_TOKEN = float(get("LLM_EST_CHARS_PER_TOKEN", "3.5"))  # đo Gemma 22/11: 3,2–3,9; ảnh ~265
LLM_EST_IMAGE_TOKENS = int(get("LLM_EST_IMAGE_TOKENS", "260"))
# Làn B đọc chữ: chữ số nào có xác suất token dưới ngưỡng thì nói thêm câu cảnh báo "chưa chắc" (0 = tắt).
OCR_DIGIT_HEDGE_PROB = float(get("OCR_DIGIT_HEDGE_PROB", "0.9"))
# Nhánh Gemini không có logprobs: model tự chấm độ chắc của chữ số (0-100); dưới ngưỡng này mới cảnh báo.
OCR_ALT_MIN_CONF = int(get("OCR_ALT_MIN_CONF", "90"))

# Clef (Cloudflare Workers AI) — phân loại intent cuối và trên partial.
CLOUDFLARE_API_TOKEN = get("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_ACCOUNT_ID = get("CLOUDFLARE_ACCOUNT_ID", "")
# Bảo vệ endpoint kính (Task 9): trần kích thước + rate limit qua tunnel công khai.
# Token kính nằm ở VISIONCARE_DEVICE_CLIENT_TOKEN (rỗng = mọi endpoint kính trả 503).
VISIONCARE_DEVICE_CLIENT_TOKEN = get("VISIONCARE_DEVICE_CLIENT_TOKEN", "")
# Token theo từng kính (Plan 2 / C0): đường dẫn file JSON `{"<device_id>": "<sha256 hex của token>"}`
# (git-ignored; sinh bằng `tools/device_token.py add <device_id>`). Rỗng = không có token riêng.
# Đường dẫn tương đối tính từ gốc dự án.
VISIONCARE_DEVICE_TOKENS = get("VISIONCARE_DEVICE_TOKENS", "")
# 1 (mặc định) = token dùng chung cũ vẫn được chấp nhận để không gãy kính/demo đang chạy; phiên đó
# `per_device=False` nên KHÔNG được gọi điện/nhắn tin/khẩn cấp. 0 = chỉ token riêng.
VISIONCARE_ALLOW_SHARED_DEVICE_TOKEN = get("VISIONCARE_ALLOW_SHARED_DEVICE_TOKEN", "1") == "1"
DEVICE_MAX_IMAGE_BYTES = int(get("DEVICE_MAX_IMAGE_BYTES", "2000000"))
DEVICE_MAX_AUDIO_S = float(get("DEVICE_MAX_AUDIO_S", "30"))
# Trần cả body /process (multipart ảnh+audio): ảnh + audio PCM16 16 kHz mono tối đa
# DEVICE_MAX_AUDIO_S + 64 KB dư cho biên multipart/header WAV. Kiểm TRƯỚC khi parse.
DEVICE_MAX_PROCESS_BYTES = int(get(
    "DEVICE_MAX_PROCESS_BYTES",
    str(DEVICE_MAX_IMAGE_BYTES + int(DEVICE_MAX_AUDIO_S * 32000) + 65536)))
# Trần MỘT khung WS của kính (ảnh lượt + tiêu đề). Khớp `uvicorn --ws-max-size 2100000` (mặc định 16 MB là
# bộ nhớ chưa xác thực mỗi socket); `device_session` cũng tự bỏ khung vượt trần này.
WS_MAX_FRAME_BYTES = DEVICE_MAX_IMAGE_BYTES + 65536
# 17/12 OV3660: khung QXGA q10 có thể 250-450 KB (chữ dày, nhiều chi tiết). 300 KB cũ bỏ mất khung OCR/tìm đồ lớn.
LIVE_MAX_FRAME_BYTES = int(get("LIVE_MAX_FRAME_BYTES", "700000"))
# Ảnh lượt (0x01) server xin kính mới qua `hello_ok.turn_size/turn_quality` (kính khai `hello.camera`). Kính cũ giữ SVGA.
# XGA: hỏi ảnh/tả cảnh rõ hơn SVGA mà byte vẫn nhỏ (ảnh lượt gửi song song lúc người dùng đang nói).
TURN_IMAGE_SIZE = get("TURN_IMAGE_SIZE", "xga").strip().lower()
TURN_IMAGE_QUALITY = int(get("TURN_IMAGE_QUALITY", "10"))
# 17/12: kính được gửi tới TURN_IMAGE_MAX ảnh 0x01 trong một lượt (lúc bấm, rồi trong lúc nói), server giữ ảnh tốt nhất
# (pipeline/image_buffer.py). Độ nét = phương sai Laplacian ở thang QVGA (image_quality.jpeg_sharpness). Ảnh kính thật
# 16/12: hai ảnh hỏi nhoè 18,6/21,0, ảnh tốt 150-480; VizWiz nén lại q30: ngưỡng 150 cho 83 % ảnh nét đạt, 28 % ảnh nhoè
# đạt. Ảnh mới nhất đạt TURN_IMAGE_SHARP_OK thì giữ (đúng góc nhìn lúc hỏi, không đổi sang cảnh khác chỉ vì nhiều chi
# tiết hơn); chưa đạt mới đổi sang ảnh nét hơn ít nhất TURN_IMAGE_SHARPER lần.
# Tự nhận chiều ảnh kính rồi xoay lại (pipeline/orientation.py). auto | 0 (tắt) | 90/180/270: khoá cứng số độ xoay theo
# chiều kim đồng hồ.
CAMERA_ROTATE = get("CAMERA_ROTATE", "auto").strip().lower()
ORIENT_MODEL_PATH = get("ORIENT_MODEL_PATH", os.path.join(_ROOT, "models", "orient", "orient_v2s.onnx"))
ORIENT_LIVE_EVERY_S = float(get("ORIENT_LIVE_EVERY_S", "4"))  # nhịp kiểm lại chiều khi đang live
TURN_IMAGE_MAX = max(1, int(get("TURN_IMAGE_MAX", "3")))
TURN_IMAGE_SHARP_OK = float(get("TURN_IMAGE_SHARP_OK", "150"))
TURN_IMAGE_SHARPER = float(get("TURN_IMAGE_SHARPER", "1.25"))
DEVICE_TURNS_PER_MIN = float(get("DEVICE_TURNS_PER_MIN", "30"))
DEVICE_IMAGES_PER_MIN = float(get("DEVICE_IMAGES_PER_MIN", "40"))
# Trần chống dội khung live (thiết bị lỗi gửi ồ ạt), KHÔNG phải nhịp xử lý: làn live chỉ giữ khung mới nhất (`_Mailbox`)
# nên khung dư bị đè, không xếp hàng. Trần cũ 15 = đúng fps xin kính làm rơi khung lệch nhịp WiFi (< 1/15 s). 0 = tắt.
LIVE_MAX_FPS = float(get("LIVE_MAX_FPS", "60"))
# Lưu mẫu khung live (đọc chữ / đi đường / tìm đồ) vào hồ sơ lượt để debug ảnh thật (10/12, người dùng cho phép tạm thời).
# Số khung mỗi giây (0 = tắt); ảnh nét `capture` luôn lưu. Trần số ảnh mỗi phiên để không đầy đĩa.
LIVE_AUDIT_FPS = float(get("LIVE_AUDIT_FPS", "1"))
LIVE_AUDIT_MAX_FRAMES = int(get("LIVE_AUDIT_MAX_FRAMES", "900"))
CLEF_MODEL = get("CLEF_MODEL", "clef-flash")
CLEF_MODEL_ID = get("CLEF_MODEL_ID", "@cf/cloudflare/clef-flash")
# 16/12: Decision 45 lượt kính thật p50 0,62 s, p95 0,80 s, max 0,99 s; 2/47 quá hạn 1,0 s rơi về chat. 1,5 s bắt đủ đuôi.
CLEF_TIMEOUT_S = float(get("CLEF_TIMEOUT_S", "1.5"))
# Dưới ngưỡng này nhãn Clef coi như không chắc -> dùng luật từ khoá nếu khớp.
CLEF_MIN_CONFIDENCE = float(get("CLEF_MIN_CONFIDENCE", "0.15"))
# Nơi chạy bộ phân loại kiểu Clef (cùng dạng questions/choice/noul, chỉ chấm nhãn, không sinh chữ):
# "cloudflare" = Clef trên Workers AI (free 10.000 neuron/ngày DÙNG CHUNG cả tài khoản);
# "google" = Gemini Decision 1 qua AI Studio `POST /v1beta/decisions` (đo 08/12, 149 câu gold: đúng 98,0 %,
# p50 0,56 s p90 0,72 s; free tier 200 RPM / 50.000 token/phút / 10.000 lượt/ngày; trả phí $0,10/1M token vào).
CLEF_PROVIDER = get("CLEF_PROVIDER", "cloudflare")
DECISION_MODEL = get("DECISION_MODEL", "gemini-decision-1")
DECISION_API_KEY = get("DECISION_API_KEY", "") or get("AI_STUDIO_API_KEY", "")
DECISION_URL = get("DECISION_URL", "https://generativelanguage.googleapis.com/v1beta/decisions")

# SerpAPI cho làn A. Trống key (hoặc tra hỏng) thì Gemma nói thẳng là chưa tra được.
# Model tự quyết tra mạng qua tool `web_search` (bỏ câu hỏi phụ needs_web của Decision). Đo 10/12 qua 9router
# ag/gemini-3.1-flash-lite, 12 cặp xen kẽ câu không cần tra: chữ đầu p50/p90 cũ 1.225/1.542 ms -> tool 1.240/1.389 ms;
# 0 lần gọi tra thừa; câu thời tiết tự gọi tra. 0 = cách cũ.
ASK_WEB_TOOL = get("ASK_WEB_TOOL", "1") in ("1", "true", "yes")
ASK_OPEN_PROMPT = get("ASK_OPEN_PROMPT", "1") in ("1", "true", "yes")
# Trống dùng kích thước theo câu hỏi như trước. 0 giữ nguyên JPEG của kính.
_ASK_IMAGE_SIDE = get("ASK_IMAGE_MAX_SIDE", "1600").strip()
ASK_IMAGE_MAX_SIDE = int(_ASK_IMAGE_SIDE) if _ASK_IMAGE_SIDE else None
SERPAPI_API_KEY = get("SERPAPI_API_KEY", "")
# Trần cứng: quá hạn là bỏ, không để làn A kẹt cả lượt.
SEARCH_TIMEOUT_S = float(get("SEARCH_TIMEOUT_S", "4.0"))
# Phát "Để tôi tra cứu." ngay trong lúc chờ SerpAPI (chưa đo trên bench_live: chưa có khoá).
SEARCH_FILLER = get("SEARCH_FILLER", "1") != "0"

# Image Buffer (§6): ảnh chỉ nằm trong RAM, hạn 30 s.
IMAGE_BUFFER_TTL_S = float(get("IMAGE_BUFFER_TTL_S", "30"))
# Âm thanh tới trước ảnh (kính không mở được 2 kết nối): chờ ảnh tối đa ngần này
# trước khi coi như không có ảnh.
IMAGE_WAIT_S = float(get("IMAGE_WAIT_S", "1.5"))

# Pseudo-streaming STT (§7.1): giải lại cả buffer mỗi ngần này giây.
STT_PARTIAL_INTERVAL_S = float(get("STT_PARTIAL_INTERVAL_S", "0.3"))
# Early intent (§7.2): Clef trên partial khi đủ từ và đã đứng yên ngần này giây.
EARLY_CLASSIFY_MIN_WORDS = int(get("EARLY_CLASSIFY_MIN_WORDS", "3"))
EARLY_CLASSIFY_STABLE_S = float(get("EARLY_CLASSIFY_STABLE_S", "0.3"))
EARLY_CLASSIFY_MAX_CALLS = int(get("EARLY_CLASSIFY_MAX_CALLS", "2"))
# Sau bản ghi cuối, chạy SONG SONG với Clef cuối những việc không có tác dụng
# phụ (Gemma sinh câu trả lời làn A, Gemma trích tham số làn D) theo nhãn đoán
# sớm. Clef xác nhận thì dùng luôn, khác nhãn thì huỷ. Không phát tiếng, không
# gửi lệnh điện thoại nào trước khi có nhãn cuối (§1 nguyên tắc 3).
SPECULATIVE_FINAL = get("SPECULATIVE_FINAL", "1") != "0"

# VAD Silero (pipeline/vad.py, Task 2b): cắt im lặng, chốt sớm khi hết câu, no_speech
# ngay khi cả lượt không có tiếng. Tắt: VAD_ENABLED=0.
VAD_ENABLED = get("VAD_ENABLED", "1") != "0"
BUTTON_STOP_MAX_MS = int(get("BUTTON_STOP_MAX_MS", "800"))
# Bấm nút kính 3 lần ngắn = gọi người thân khẩn cấp (live/sos_taps.py). Kính thật 17/12: giữ 89-410 ms, 3 lần trong 1,3 s.
BUTTON_SOS = get("BUTTON_SOS", "1") != "0"
BUTTON_SOS_TAP_MAX_MS = int(get("BUTTON_SOS_TAP_MAX_MS", "500"))
BUTTON_SOS_WINDOW_MS = int(get("BUTTON_SOS_WINDOW_MS", "2500"))  # từ lúc bấm lần 1 tới lúc nhả lần 3
BUTTON_SOS_RAPID_MS = int(get("BUTTON_SOS_RAPID_MS", "1500"))  # nhả -> bấm tiếp trong khoảng này là bấm dồn dập
# Khẩn cấp (nút lẫn giọng nói): "Bấm nút để huỷ" đứng cuối câu đọc lại, thêm thời gian phản ứng sau khi nghe xong.
EMERGENCY_CANCEL_EXTRA_S = float(get("EMERGENCY_CANCEL_EXTRA_S", "2.0"))
VAD_MODEL_PATH = get("VAD_MODEL_PATH", "./models/vad/silero_vad.onnx")
VAD_END_SILENCE_S = float(get("VAD_END_SILENCE_S", "0.35"))
VAD_THRESHOLD = float(get("VAD_THRESHOLD", "0.5"))
VAD_PAD_S = float(get("VAD_PAD_S", "0.2"))  # đệm cuối đoạn tiếng
# Đệm đầu bù Silero báo tiếng trễ tới ~420 ms (cắt "Tắt" của "Tắt cảnh báo"). 0,4 s: WER cmd 9,29→9,03 %, VietMed
# 15,15→14,76 %, p90 final_stt +7 ms (docs/2026-12-08-ban-giao-sua-loi-e2e.md, reports/fix-n1.md).
VAD_PRE_PAD_S = float(get("VAD_PRE_PAD_S", "0.4"))
VAD_EARLY_FINAL = get("VAD_EARLY_FINAL", "1") != "0"
# VAD báo cả lượt im mà mức âm ≥ ngưỡng dBFS (kính 08/12: "Bật cảnh báo vật cản" ra no_speech ở -27 dBFS) -> vẫn giải
# cả đoạn, nhận khi đủ tin cậy (pipeline/stt_filter.py). Im thật (< ngưỡng) vẫn no_speech ngay. Tắt: =0.
STT_VAD_FALLBACK = get("STT_VAD_FALLBACK", "1") != "0"
STT_VAD_FALLBACK_MIN_DBFS = float(get("STT_VAD_FALLBACK_MIN_DBFS", "-45"))
STT_FALLBACK_MIN_LOGPROB = float(get("STT_FALLBACK_MIN_LOGPROB", "-1.5"))      # log-prob TB token, ≥ 2 từ
STT_FALLBACK_MIN_LOGPROB_1W = float(get("STT_FALLBACK_MIN_LOGPROB_1W", "-1.0"))  # câu một từ
# Bật hồ sơ lượt trong giai đoạn demo để giữ dữ liệu tái hiện lỗi. Khi chạy thật cần tắt hoặc có hạn lưu.
TURN_AUDIT = get("TURN_AUDIT", "1") != "0"
TURN_AUDIT_DIR = get("TURN_AUDIT_DIR", os.path.join(STORAGE_DIR, "turns"))

# Đệm audio trước byte đầu cho /v2/turn. Đo 2026-10-19 (TTS GPU, RTF 0,76),
# `tools/bench_live.py` cột `starve`, 15 lượt với đệm 0: loa đói tối đa 177 ms
# (localhost). Mỗi 0,1 s đệm là ~0,08 s chờ thêm trước tiếng đầu; người dùng
# chọn 0,2 s (ưu tiên tốc độ). Đo lại cột `starve` trên đường WiFi/Cloudflare thật.
V2_AUDIO_PREROLL_SECONDS = float(get("V2_AUDIO_PREROLL_SECONDS", "0.2"))
# Biên thêm sau khi đọc lại lệnh làn D xong, trước khi thi hành (pending_action).
ACTION_READBACK_MARGIN_S = float(get("ACTION_READBACK_MARGIN_S", "0.15"))
# Từ lúc router trả lời tới lúc tiếng đọc lại thật sự ra loa (TTS câu đầu); cộng vào
# đồng hồ chờ để cửa sổ huỷ không bị TTS ăn mất.
ACTION_TTS_LEAD_S = float(get("ACTION_TTS_LEAD_S", "0.4"))
# Làn D chỉ chạy khi Gemma gán nhãn với độ tin cậy >= ngưỡng này; dưới ngưỡng thì
# hỏi lại. Đo 2026-10-19 (Task 4): 0,999 là ngưỡng nhỏ nhất cho action_fp = 0 trên gold_dev
# (ask_rate 9,1%) và gold_test (FP 0, ask 5%); 0,85 còn FP 1. Lưu ý: dev chỉ có MỘT
# FP (câu STT méo, conf 0,9987) quyết định ngưỡng — khớp một điểm, không phải biên chắc.
# Quét lại 2026-10-19 (Task 4d, dev, 5 lượt, định dạng nhãn): ở 0,998 còn FP 1 trong 2/5 lượt,
# ở 0,99-0,995 cũng 2/5 (ask_rate 2-7%); chỉ 0,999 cho FP 0 cả 5 lượt (ask 7-11%) -> giữ 0,999.
ACTION_MIN_CONFIDENCE = float(get("ACTION_MIN_CONFIDENCE", "0.999"))
# Ngưỡng chạy thẳng nhạc / khẩn cấp / nhắn tin không hỏi lại (1.01 = luôn hỏi như cũ).
DIRECT_ACTION_MIN_CONFIDENCE = float(get("DIRECT_ACTION_MIN_CONFIDENCE", "0.8"))
# Câu TTS đầu của làn A cắt ở ngần này từ để tiếng ra sớm (§9).
FIRST_SENTENCE_MAX_WORDS = int(get("FIRST_SENTENCE_MAX_WORDS", "8"))

# WebSocket realtime (§5.3).
LIVE_TOKEN_TTL_S = float(get("LIVE_TOKEN_TTL_S", "10"))
OCR_DIRECT_MIN_W = int(get("OCR_DIRECT_MIN_W", "1400"))
OCR_BURST_SIZE = get("OCR_BURST_SIZE", "qxga")
OCR_BURST_FPS = int(get("OCR_BURST_FPS", "3"))
OCR_BURST_QUALITY = int(get("OCR_BURST_QUALITY", "10"))
OCR_BURST_S = float(get("OCR_BURST_S", "2.5"))
OCR_BURST_MAX_FRAMES = max(1, int(get("OCR_BURST_MAX_FRAMES", "8")))
OCR_BURST_WAIT_S = float(get("OCR_BURST_WAIT_S", "8.0"))
# Đọc tiền dùng chung chụp loạt của đọc chữ, gửi model chừng này ảnh nét nhất. Đủ số ảnh đọc được thì dừng loạt sớm.
MONEY_IMAGES = max(1, int(get("MONEY_IMAGES", "3")))
# Phương sai Laplacian theo vùng chữ trên ảnh xám 800 px. Sàn lọc ảnh mất nét;
# ngưỡng dừng sớm cao hơn để còn cơ hội lấy được khung nét hơn trong burst.
OCR_SHARP_MIN = float(get("OCR_SHARP_MIN", "35"))
OCR_SHARP_GOOD = float(get("OCR_SHARP_GOOD", "5000"))
# Dừng loạt sớm khi hai khung đủ cỡ liên tiếp gần như trùng (sai khác trung bình ảnh xám 64x48, thang 0-255): camera đã yên.
OCR_STEADY_DIFF = float(get("OCR_STEADY_DIFF", "6"))
OCR_CUE_MIN_GAP_S = float(get("OCR_CUE_MIN_GAP_S", "1.5"))
OCR_GOOD_FRAMES = int(get("OCR_GOOD_FRAMES", "3"))
# Chiều cao dòng tối thiểu tính trên ảnh UXGA (spec OCR: ~28 px/dòng).
OCR_MIN_LINE_PX = float(get("OCR_MIN_LINE_PX", "20"))
OCR_CAPTURE_WIDTH = int(get("OCR_CAPTURE_WIDTH", "1600"))
# Chiều cao hộp dòng (bộ dò PP-OCR, pixel thật của ảnh) từ đó ảnh lượt SVGA đọc ngang UXGA; thấp hơn thì xin `capture`
# cỡ nhỏ nhất đủ. Chọn theo evaluations bench (docs/2026-10-22-toi-uu-anh-ocr.md).
OCR_READ_LINE_PX = float(get("OCR_READ_LINE_PX", "14"))
# Cỡ `capture` được chọn nhỏ nhất sao cho dòng chữ đạt chiều cao này.
OCR_TARGET_LINE_PX = float(get("OCR_TARGET_LINE_PX", "18"))
# Dưới ngưỡng này (đã tính cả UXGA) chữ nhỏ tới mức không đọc nổi: vào căn khung để bảo người dùng lại gần.
OCR_HOPELESS_LINE_PX = float(get("OCR_HOPELESS_LINE_PX", "12"))
# "auto" = PP-OCR det (ONNX, `TEXT_DET_MODEL_PATH`) nếu có file, không thì bộ dò hình thái OpenCV.
TEXT_DETECTOR = get("TEXT_DETECTOR", "auto")

# Hazard (§11). Mỗi profile chọn trọng số và bộ nhãn tương ứng.
HAZARD_MODEL_PROFILE = get("HAZARD_MODEL_PROFILE", "obstacle")  # coco = YOLO11n COCO cũ
_HAZARD_MODEL_FILES = {"coco": "yolo11n.onnx", "obstacle": "ft_11s_last_320.onnx"}
if HAZARD_MODEL_PROFILE not in _HAZARD_MODEL_FILES:
    raise ValueError("HAZARD_MODEL_PROFILE phải là coco hoặc obstacle")
HAZARD_MODEL_PATH = get(
    "HAZARD_MODEL_PATH", os.path.join(_ROOT, "models", "hazard", _HAZARD_MODEL_FILES[HAZARD_MODEL_PROFILE]),
)
HAZARD_IMGSZ = int(get("HAZARD_IMGSZ", "320"))
HAZARD_MIN_SCORE = float(get("HAZARD_MIN_SCORE", "0.35"))
HAZARD_NUM_THREADS = int(get("HAZARD_NUM_THREADS", "4"))
HAZARD_REPEAT_S = float(get("HAZARD_REPEAT_S", "2"))
HAZARD_LEVEL1_GAP_S = float(get("HAZARD_LEVEL1_GAP_S", "5"))
# Mức thấp nhất được gửi cho kính. 2 = bỏ mức 1 (vật xa/ngoài lối đi) cho đỡ ồn; 1 = gửi cả mức 1.
HAZARD_MIN_LEVEL = int(get("HAZARD_MIN_LEVEL", "2"))
# 17/12 (người dùng chốt): cảnh báo vật cản LUÔN là âm thanh tới kính (0x05 nếu kính khai urgent_audio, không thì 0x02),
# không còn khung JSON `hazard` cho kính. Đã bỏ công tắc HAZARD_OUTPUT.
# Logic hazard: "area" = luật diện tích hộp (hành vi cũ, mặc định); "predict" = ước lượng khoảng cách +
# dự đoán quỹ đạo, xếp mức theo thời gian tới hành lang (TTE). Chỉ bật bằng env.
HAZARD_LOGIC = get("HAZARD_LOGIC", "area")
# Luật area theo từng vật (mặc định từ 09/12: vật đứng yên không nhắc mãi). Đặt 0 để quay về luật area cũ.
HAZARD_AREA_V2 = get("HAZARD_AREA_V2", "1") == "1"
# Gemma UIT (đường FIND_GEMMA_*) kiểm nhãn hộp YOLO: chỉ nêu tên vật khi Gemma chắc, vật lạ là "vật cản", sàn/tường thì bỏ
# (live/hazard_label.py). Đo 17/12: HAZARD_LABEL_MIN 0,6 đủ bỏ nhãn phân vân; 560 token p50/p90 273/301 ms, 280 token sai gấp đôi.
HAZARD_LABEL = get("HAZARD_LABEL", "1" if FIND_GEMMA else "0") == "1"
HAZARD_LABEL_MIN = float(get("HAZARD_LABEL_MIN", "0.6"))
HAZARD_LABEL_EMPTY_MIN = float(get("HAZARD_LABEL_EMPTY_MIN", "0.9"))
HAZARD_LABEL_TIMEOUT_S = float(get("HAZARD_LABEL_TIMEOUT_S", "1.5"))
HAZARD_LABEL_SOFT_TOKENS = int(get("HAZARD_LABEL_SOFT_TOKENS", "560"))
HAZARD_VEHICLE_MIN_SCORE = float(get("HAZARD_VEHICLE_MIN_SCORE", "0.55"))
# Luật area: khoảng nhìn lại diện tích và thời gian xác nhận cùng mức (ms).
HAZARD_APPROACH_MS = float(get("HAZARD_APPROACH_MS", "125"))
HAZARD_CONFIRM_MS = float(get("HAZARD_CONFIRM_MS", "130"))
# VGA cho nav chỉ bật khi firmware đã phân biệt mode với size.
HAZARD_CAM_SIZE = get("HAZARD_CAM_SIZE", "qvga")
# 15 fps từ 10/12 (firmware trần LIVE_MAX_FPS=15). Bàn luật v2 (`HAZARD_BENCH_FPS`, split fps, 50 seed): 8 -> 15 fps báo
# oan ca an toàn 2 -> 0/600; mức 3 kịp ≤300 ms tổng 477 -> 473/500 (xe máy chập chờn 41 -> 44, người chập chờn 41 -> 37).
HAZARD_CAM_FPS = int(get("HAZARD_CAM_FPS", "15"))
if HAZARD_CAM_SIZE not in ("qvga", "vga") or HAZARD_CAM_FPS not in (5, 8, 10, 12, 15):
    raise ValueError("HAZARD_CAM_SIZE phải là qvga hoặc vga, HAZARD_CAM_FPS phải là 5, 8, 10, 12 hoặc 15")
# Dự báo nhiều khung cho area v2. Nhịp xin từ kính chỉ dùng khi gửi lệnh cam.
HAZARD_EARLY_WARNING = get("HAZARD_EARLY_WARNING", "adaptive")
if HAZARD_EARLY_WARNING not in ("off", "fast", "adaptive"):
    raise ValueError("HAZARD_EARLY_WARNING phải là off, fast hoặc adaptive")
# Camera danh nghĩa của kính: góc nhìn ngang và độ cao so với mặt đất.
HAZARD_CAM_HFOV_DEG = float(get("HAZARD_CAM_HFOV_DEG", "66.0"))
HAZARD_CAM_HEIGHT_M = float(get("HAZARD_CAM_HEIGHT_M", "1.6"))
# Hành lang nguy hiểm tính theo TÂM vật (khớp nhãn C1b): Z < DANGER_Z và |X| < LANE_HALF.
HAZARD_DANGER_Z_M = float(get("HAZARD_DANGER_Z_M", "2.0"))
HAZARD_LANE_HALF_M = float(get("HAZARD_LANE_HALF_M", "0.6"))
# Thời gian dự kiến chạm hành lang (TTE): dưới L3 -> mức 3, dưới L2 -> mức 2; nhìn trước tối đa HORIZON.
HAZARD_TTE_L3_S = float(get("HAZARD_TTE_L3_S", "1.5"))
HAZARD_TTE_L2_S = float(get("HAZARD_TTE_L2_S", "3.0"))
HAZARD_HORIZON_S = float(get("HAZARD_HORIZON_S", "3.0"))
# Track mới xuất hiện gần hơn mức này (m) mà đã trong hành lang thì báo ngay (urgent). 0 = tắt.
HAZARD_NEW_NEAR_M = float(get("HAZARD_NEW_NEAR_M", "3.0"))
# Số khung giữ track khi mất detection (coast) trước khi xoá.
HAZARD_COAST_FRAMES = int(get("HAZARD_COAST_FRAMES", "3"))
# Hệ số nới hành lang theo độ bất định ngang của dự đoán (0 = không nới).
HAZARD_SIGMA_K = float(get("HAZARD_SIGMA_K", "0.0"))
# Chỉ tin phần vận tốc đã chắc: v_dùng = sign(v)·max(|v| − K·σ_v, 0) khi tính TTE (track mới σ_v lớn -> chưa coi là sắp
# cắt hành lang; vật lao nhanh |v| >> σ_v vẫn báo sớm). 0 = dùng thẳng vận tốc ước lượng.
HAZARD_V_CONF_K = float(get("HAZARD_V_CONF_K", "0.0"))
# Track sống trong hệ ĐẦU (đã bù quay đầu) nhưng người dùng đi theo hướng THÂN: cộng dồn góc quay đầu (rò, hằng số thời gian
# TAU giây để khi rẽ thật hệ thân bắt kịp) rồi xét hành lang ở hệ thân, X_thân = X − Z·θ. 0 = tắt (xét theo hướng đầu).
HAZARD_YAW_TAU_S = float(get("HAZARD_YAW_TAU_S", "0.0"))
# AntiAnnoy khi predict: mức 3 cần L3_VOTE/3 khung (urgent vượt phiếu nếu BYPASS), hạ mức phải giữ DOWN_HOLD khung.
HAZARD_L3_VOTE = int(get("HAZARD_L3_VOTE", "2"))
HAZARD_NEW_BYPASS_VOTE = get("HAZARD_NEW_BYPASS_VOTE", "1")
# Nhiễu quá trình của Kalman (gia tốc trắng, m^2/s^3).
HAZARD_KF_Q = float(get("HAZARD_KF_Q", "1.0"))
HAZARD_DOWN_HOLD = int(get("HAZARD_DOWN_HOLD", "2"))
# Đuôi nhả (chỉ predict): hết dấu hiệu nguy hiểm thì kêu thêm chừng này giây rồi dừng hẳn. 0 = tắt.
HAZARD_RELEASE_S = float(get("HAZARD_RELEASE_S", "0.5"))
# Bảng lớp của detector: trống = COCO hard-code trong live/hazard.py; có giá trị = file JSON {id: [kind, nhóm]}
# (định dạng evaluations/train/classes_vh.json) cho model fine-tune (ft_11s_last).
HAZARD_CLASSES_JSON = get("HAZARD_CLASSES_JSON", "")
# Bật GET /v2/debug/stats (số request Gemma đang bay/đỉnh/tổng) cho tools/bench_load.py. Mặc định tắt:
# endpoint không tồn tại (404) khi cờ này không phải "1".
V2_DEBUG_STATS = get("V2_DEBUG_STATS", "") == "1"
# Tắt bước warm mạng/detector lúc khởi động (test đặt 0).
V2_WARM = get("V2_WARM", "1") != "0"
# Model ONNX của server (hazard, text detector): "auto" = CUDA nếu có, "cpu", "cuda".
ONNX_DEVICE = get("ONNX_DEVICE", "auto")
ONNX_GPU_ID = int(get("ONNX_GPU_ID", "0"))
TEXT_DET_MODEL_PATH = get(
    "TEXT_DET_MODEL_PATH", os.path.join(_ROOT, "models", "text_det", "ch_PP-OCRv4_det_infer.onnx")
)
# TTS: "auto" = CUDA (PyTorch) nếu có GPU, không thì ONNX/CPU. Số đo trong pipeline/tts.py.
TTS_DEVICE = get("TTS_DEVICE", "auto")
# FP16 cho LM + bộ giải mã VieNeu trên CUDA (mặc định bật từ 09/12). `dtype=auto` chọn BF16 giả lập trên 2080 Ti (Turing).
# S7b, 30 câu, so với bản cũ BF16/FP32: 1 kính chunk đầu p50/p90 158/168 → 137/155 ms, tổng 3,00/6,32 → 2,48/5,10 s;
# 6 kính chunk đầu 236/285 → 229/251 ms, tổng 3,31/7,00 → 3,08/6,14 s, RTF p90 0,949 → 1,020; WER nghe lại 5,60 → 4,78 %;
# VRAM 2108 → 1646 MiB. Lùi: TTS_LM_FP16=0 TTS_CODEC_FP16=0.
TTS_LM_FP16 = get("TTS_LM_FP16", "1") != "0"
# MOSS dùng autocast cho bộ giải mã trên CUDA, giữ lượng tử hóa ở FP32.
TTS_CODEC_FP16 = get("TTS_CODEC_FP16", "1") != "0"
# Spec §7.2: bỏ lượt Clef trên partial nếu còn lượt đang chạy. 0 = vẫn gọi (thử nghiệm độ trễ).
EARLY_CLASSIFY_SKIP_INFLIGHT = get("EARLY_CLASSIFY_SKIP_INFLIGHT", "1") != "0"
MSG_ANNOUNCE = get("MSG_ANNOUNCE", "ask").strip().lower()
NAV_AUTO_ALERT = get("NAV_AUTO_ALERT", "1") == "1"
# Chế độ cảnh báo vật cản (nav live) tự tắt sau chừng này giây nếu người dùng không tắt (12/12: 30 phút). 0 = không giới hạn.
NAV_MAX_S = float(get("NAV_MAX_S", "1800"))
NAV_PROVIDER = get("NAV_PROVIDER", "self")
WALKING_OSRM_URL = get("WALKING_OSRM_URL", "http://127.0.0.1:5010")

# Bộ phân loại intent (`pipeline/intent_classifier.py`): "auto" = Gemma rồi Clef
# dự phòng, "gemma", "clef". Số đo so sánh nằm trong module đó.
INTENT_BACKEND = get("INTENT_BACKEND", "auto")
# Định dạng đầu ra của Gemma: "choice" (nhãn ngắn, Task 4c) hoặc "json" (ba trường, bản cũ).
INTENT_FORMAT = get("INTENT_FORMAT", "choice")
# Ai quyết `ocr_mode` / `needs_web` khi INTENT_FORMAT=choice (Task 4d): "rules" = luật từ khoá
# trong `intent_early` (0 ms), "gemma" = lượt nhãn phụ (+~45 ms cho chat/ocr; quay về bản cũ).
# Đo 2026-10-19 gold_dev, xen kẽ x2: chat p50 120 -> 60 ms, ocr 125 -> 61 ms, p90 chung 128 -> 81;
# needs_web đúng 19/29 -> 28/29 (luật khớp dev, test 13 -> 14/19), ocr_mode 8/9 -> 9/9.
INTENT_AUX = get("INTENT_AUX", "rules")
INTENT_LLM_TIMEOUT_S = float(get("INTENT_LLM_TIMEOUT_S", "0.8"))
# Trần chờ intent cuối (cả lượt dự phòng); quá trần thì luật từ khoá / làn chat.
INTENT_DECIDE_TIMEOUT_S = float(get("INTENT_DECIDE_TIMEOUT_S", "1.5"))
ALERT_MIN_CONF = float(get("ALERT_MIN_CONF", "0.85"))

# ── Cứu lệnh STT nghe sai (pipeline/hearfix.py, V2) ──
# Chỉ chạy khi bộ phân loại cho `chat`. Ngưỡng xác suất của mô hình gần âm: >= STRONG chạy luôn (lệnh không tác dụng phụ /
# dừng-tắt) hoặc hỏi xác nhận (lệnh có tác dụng phụ); >= WEAK đọc lại điều nghe được kèm tối đa MAX_OPTIONS lựa chọn
# (mỗi lựa chọn có xác suất >= OPTION_MIN). Số đo và cách chọn: docs/2026-10-21-ux-khiem-thi/report-V.md.
HEARFIX_ENABLED = get("HEARFIX_ENABLED", "1") != "0"
HEARFIX_STRONG = float(get("HEARFIX_STRONG", "0.7"))
HEARFIX_WEAK = float(get("HEARFIX_WEAK", "0.55"))
HEARFIX_OPTION_MIN = float(get("HEARFIX_OPTION_MIN", "0.12"))
HEARFIX_MAX_OPTIONS = int(get("HEARFIX_MAX_OPTIONS", "3"))
# Câu dài hơn thế (số từ) là lời nói thường, không phải lệnh bị nghe sai: không can thiệp (VietMed: câu y khoa 25-30 từ).
HEARFIX_MAX_WORDS = int(get("HEARFIX_MAX_WORDS", "16"))
