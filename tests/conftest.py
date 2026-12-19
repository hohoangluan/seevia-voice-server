import os
from contextlib import contextmanager
from unittest.mock import patch

import pytest

# Cấu hình LLM của test không theo `.env` thật (12/12 bản thật đổi sang Cloudflare/AI Studio làm 6 test hỏng): ghim
# bản test đã viết theo — nhánh chính Gemma vLLM, mọi việc qua nhánh phụ, không dự phòng. Đặt TRƯỚC `import config`
# (biến môi trường thắng `.env`). Test cần cấu hình khác tự monkeypatch.
for _key, _value in (("LLM_PROVIDER", "vllm"), ("LLM_ALT_PROVIDER", ""), ("LLM_ROUTE", "*=alt"),
                     ("LLM_FALLBACK", "0"), ("LLM_ALT_FIRST_TOKEN_S", "0"),
                     ("CAMERA_ROTATE", "0")):  # ảnh test là byte giả / cảnh vẽ: không nạp model nhận chiều
    os.environ[_key] = _value

import config  # noqa: E402
from pipeline import tts  # noqa: E402

# .env thật (08/12) trỏ VISIONCARE_HOST_URL vào AB thật 18001: test không được gọi tới đó (từng GET
# /api/v1/requests/req-late lên AB thật, kể cả từ thread chờ kết quả chạy quá thời gian của test -> phải đặt cho cả
# tiến trình, không chỉ trong fixture). Cổng 9 (discard) đóng -> lỗi kết nối ngay; test cần AB tự monkeypatch.
config.VISIONCARE_HOST_URL = "http://127.0.0.1:9"


@pytest.fixture(autouse=True)
def isolated_custom_places(tmp_path, monkeypatch):
    """Địa điểm tự thêm của chủ kính (data/custom_places.tsv) không được lọt vào test."""
    from services import poi

    monkeypatch.setattr(poi, "CUSTOM_PATH", tmp_path / "no-custom-places.tsv")
    monkeypatch.setattr(config, "GOONG_API_KEY", "")  # test không được gửi toạ độ ra Goong


@pytest.fixture(autouse=True)
def isolated_phrase_cache_dir(tmp_path, monkeypatch):
    """Không test nào được ghi vào thư mục cache thật.

    Test hay thay `synthesize_stream` bằng bản giả trả vài byte. Ghi vào cache
    thật thì lần chạy server sau nạp đúng mấy byte đó và im lặng ở những câu
    đáng lẽ phát ngay — hỏng trong im lặng, không lỗi, không log. Đã dính rồi.
    """
    from live import messages

    monkeypatch.setattr(config, "PHRASE_CACHE_DIR", str(tmp_path / "tts_phrases"))
    monkeypatch.setattr(messages, "SMS_LEDGER_PATH", tmp_path / "sms-read.sqlite3")


@pytest.fixture(autouse=True)
def no_prerendered_phrases():
    """Mỗi test bắt đầu với cache câu dựng sẵn RỖNG.

    `tts._PHRASE_PCM` là biến toàn cục của tiến trình. Một test gọi
    `preload_models()` là nạp đầy nó cho mọi test chạy sau, và những test đó
    bỗng thấy `synthesize_stream` không được gọi lần nào — thất bại ở một chỗ
    chẳng liên quan gì tới thứ chúng kiểm. Đã dính đúng vậy một lần.

    Dọn cả sau khi chạy, để test nào cố ý nạp cache cũng không rò sang test kế.
    """
    tts.clear_phrases()
    yield
    tts.clear_phrases()


@pytest.fixture(autouse=True)
def legacy_joins(monkeypatch, request):
    """Test cũ giả TTS bằng vài byte (`\\x01\\x02`) và so từng byte audio: nối mượt (cắt lặng, vuốt hai đầu) sẽ đổi
    chúng. Mặc định tắt; test của chính `_Joiner` đánh dấu `@pytest.mark.smooth_joins` để bật."""
    monkeypatch.setattr(config, "SPEECH_SMOOTH_JOINS", request.node.get_closest_marker("smooth_joins") is not None)


@pytest.fixture(autouse=True)
def no_v2_network_warm(monkeypatch):
    """`with TestClient(app)` chạy startup: không để nó bắt tay tới Clef/Gemma thật."""
    monkeypatch.setattr(config, "V2_WARM", False)
    monkeypatch.setattr(config, "HAZARD_LABEL", False)  # .env thật bật: test không được gửi khung hình ra Gemma


TEST_DEVICE_TOKEN = "test-device-token"
AUTO_TOKEN = True  # test guard tắt qua fixture `no_auto_token`


@pytest.fixture(autouse=True)
def device_token(monkeypatch):
    """Token kính GIẢ cho test (không bao giờ dùng token thật) + rate limiter sạch.

    Mọi request của `TestClient` (kể cả client dựng ở cấp module, trước khi fixture
    chạy) tự mang `X-Device-Token` giả, để các test API cũ giữ nguyên assertion.
    """
    from starlette.testclient import TestClient

    from pipeline import guard

    monkeypatch.setattr(config, "VISIONCARE_DEVICE_CLIENT_TOKEN", TEST_DEVICE_TOKEN)
    # .env thật (08/12) trỏ bảng token riêng từng kính + có thể tắt token chung: test không được đọc nó.
    monkeypatch.setattr(config, "VISIONCARE_DEVICE_TOKENS", "")
    monkeypatch.setattr(config, "VISIONCARE_ALLOW_SHARED_DEVICE_TOKEN", True)
    guard.reset()
    original = TestClient.build_request

    def build_request(self, *args, **kwargs):
        request = original(self, *args, **kwargs)
        if AUTO_TOKEN and "x-device-token" not in request.headers and "authorization" not in request.headers:
            request.headers["x-device-token"] = TEST_DEVICE_TOKEN
        return request

    monkeypatch.setattr(TestClient, "build_request", build_request)
    yield
    guard.reset()


@pytest.fixture
def no_auto_token(monkeypatch):
    monkeypatch.setattr(__import__("tests.conftest", fromlist=["x"]), "AUTO_TOKEN", False)


@contextmanager
def fake_turn(speech=("xin chào",), cues=(), error=None, reply=None):
    """Thay `turn.run` bằng lượt giả: `/process` giờ chạy pipeline v2 (Task 12).

    `speech`: list các mảnh text, hoặc hàm không đối số trả generator (để mô phỏng
    mảnh text nổ giữa chừng / kéo lười). `error`: ngoại lệ ném ra từ `turn.run`.
    Trả danh sách các lần gọi (device, turn_id, content_type, body đã gom, state, kwargs).
    """
    from pipeline.reply import Reply
    from pipeline.turn import TurnResult

    calls = []

    async def run(device, turn_id, content_type, body, state, **kwargs):
        data = b"".join([chunk async for chunk in body])
        calls.append({"device": device, "turn_id": turn_id, "content_type": content_type,
                      "body": data, "state": state, **kwargs})
        if error is not None:
            raise error
        if reply is not None:
            return TurnResult(reply)
        pieces = speech() if callable(speech) else list(speech)
        return TurnResult(Reply(cues=list(cues), speech=pieces))

    with patch("pipeline.turn.run", run):
        yield calls


def pytest_configure(config):
    config.addinivalue_line("markers", "smooth_joins: bật nối mượt giữa các câu (tts._Joiner); mặc định các test tắt nó")


@pytest.fixture(autouse=True)
def isolated_usage_spool(tmp_path, monkeypatch):
    """Sự kiện thống kê không bao giờ ghi vào spool thật hay gửi tới AB thật trong test."""
    from pipeline import usage_turn
    from pipeline.usage_tasks import tracker
    from services import usage

    monkeypatch.setattr(config, "USAGE_SPOOL_DIR", str(tmp_path / "usage"))
    monkeypatch.setattr(config, "USAGE_API_TOKEN", "")
    usage.reset_for_tests()
    tracker.reset()
    usage_turn.reset_for_tests()
    yield
    usage.reset_for_tests()
    tracker.reset()
    usage_turn.reset_for_tests()


@pytest.fixture(autouse=True)
def no_alt_llm_branch(monkeypatch):
    """`.env` thật có thể bật nhánh LLM phụ (9router, `LLM_ROUTE=extract=alt`): test không được gọi mạng thật hay đổi
    kế hoạch nhánh theo `.env`. Mặc định tắt nhánh phụ; test của nhánh phụ tự bật (fixture `alt` trong test_llm_branches)."""
    from models.llm import client

    monkeypatch.setattr(client, "_alt_order", [])
    monkeypatch.setattr(config, "LLM_ROUTE", "")


@pytest.fixture(autouse=True)
def _no_real_contacts(monkeypatch):
    """Danh bạ AB (lấy lúc kính nối, lúc trích tên): test không gọi AB thật theo `.env`; test riêng tự thay."""
    from services import contacts, visioncare_client

    def offline(timeout=1.0):
        raise visioncare_client.VisionCareAPIError("test: không gọi AB thật", connection=True)

    monkeypatch.setattr(visioncare_client, "contacts", offline)
    contacts.reset()



@pytest.fixture(autouse=True)
def isolated_turn_audit(monkeypatch, tmp_path):
    """Lượt giả không ghi vào hồ sơ thật. Test audit tự bật tính năng."""
    monkeypatch.setattr(config, "TURN_AUDIT", False)
    monkeypatch.setattr(config, "TURN_AUDIT_DIR", str(tmp_path / "turns"))


@pytest.fixture
def audit_root(isolated_turn_audit, monkeypatch, tmp_path):
    from pipeline import turn_audit

    monkeypatch.setattr(config, "TURN_AUDIT", True)
    monkeypatch.setattr(config, "TURN_AUDIT_DIR", str(tmp_path))
    turn_audit.reset()
    yield tmp_path
    turn_audit.flush()
    turn_audit.reset()
