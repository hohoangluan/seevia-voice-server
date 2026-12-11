from handlers import ocr, find_object, read_money, describe_space, describe_hazard
from handlers.text_utils import has_vietnamese
from models import vlm
from pipeline import image_quality

IMG = b"fake image"


def test_has_vietnamese_true_for_vi_text():
    assert has_vietnamese("chào buổi sáng") is True


def test_has_vietnamese_false_for_plain_ascii():
    assert has_vietnamese("good morning") is False


def _stub_read_stream(captured):
    def read_stream(image, mode):
        captured["mode"] = mode
        yield "kết quả"

    return read_stream


def test_ocr_normal_mode_default(monkeypatch):
    captured = {}
    monkeypatch.setattr(ocr.ocr, "read_stream", _stub_read_stream(captured))

    speech = "".join(ocr.handle(IMG, "đọc chữ giúp tôi"))

    assert speech == "kết quả"
    assert captured["mode"] == ocr.ocr.Mode.NORMAL


def test_ocr_raw_mode_when_nguyen_van(monkeypatch):
    captured = {}
    monkeypatch.setattr(ocr.ocr, "read_stream", _stub_read_stream(captured))

    list(ocr.handle(IMG, "đọc nguyên văn giúp tôi"))

    assert captured["mode"] == ocr.ocr.Mode.RAW


def test_ocr_specialized_mode_when_chuyen_nganh(monkeypatch):
    captured = {}
    monkeypatch.setattr(ocr.ocr, "read_stream", _stub_read_stream(captured))

    list(ocr.handle(IMG, "đọc chữ chuyên ngành"))

    assert captured["mode"] == ocr.ocr.Mode.SPECIALIZED


def test_find_and_space_and_money_stream_text_pieces(monkeypatch):
    monkeypatch.setattr(
        vlm, "generate_stream", lambda prompt, image=None: iter(["kết ", "quả"])
    )
    for h in (find_object, describe_space, read_money):
        pieces = list(h.handle(IMG, "lệnh bất kỳ"))
        assert pieces == ["kết ", "quả"], f"{h.__name__} không stream từng mảnh"


def test_legacy_hazard_handler_gates_before_using_the_model(monkeypatch):
    def model(*args, **kwargs):
        raise AssertionError("Ảnh hỏng không được gửi tới VLM")

    monkeypatch.setattr(vlm, "generate_stream", model)
    assert list(describe_hazard.handle(IMG, "Có vật cản không?")) == [image_quality.SCENE_UNCLEAR]


def test_legacy_hazard_handler_checks_output_before_speaking(monkeypatch):
    monkeypatch.setattr(image_quality, "reject_reason", lambda *_: None)
    monkeypatch.setattr(vlm, "generate_stream", lambda *args, **kw: iter(["Lối đi thông ", "thoáng."]))
    assert list(describe_hazard.handle(IMG, "Có vật cản không?")) == [image_quality.SCENE_UNCLEAR]

