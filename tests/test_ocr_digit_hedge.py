"""Cảnh báo "chưa chắc" khi chữ số đọc ra có xác suất token thấp (lanes/ocr_live.read_image, 2026-10-21)."""

import asyncio
import io
import math

import pytest
from PIL import Image

import config
from lanes import ocr_live
from models import llm


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, format="JPEG")
    return buf.getvalue()


def _fake_stream(pieces: list[tuple[str, float]], seen: dict):
    async def fake(messages, max_tokens=None, on_logprobs=None, **extra):
        seen["on_logprobs"] = on_logprobs
        for text, prob in pieces:
            if on_logprobs is not None:
                on_logprobs([{"token": text, "logprob": math.log(prob)}])
            yield text
    return fake


def _read(monkeypatch, pieces, tau=0.9, mode="normal"):
    seen = {}
    monkeypatch.setattr(llm, "stream_chat", _fake_stream(pieces, seen))
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", tau)

    async def run():
        return "".join([p async for p in ocr_live.read_image(_jpeg(), mode, "test-hedge")])

    return asyncio.run(run()), seen


@pytest.mark.parametrize("digit_prob,hedged", [(0.99, False), (0.6, True)])
def test_hedge_only_when_a_digit_is_unsure(monkeypatch, digit_prob, hedged):
    text, _ = _read(monkeypatch, [("Tổng tiền là ", 0.2), ("8", digit_prob), (".20 đồng.", 0.99)])
    assert text.startswith("Tổng tiền là 8.20 đồng.")  # con số vẫn được đọc
    assert (ocr_live.DIGIT_HEDGE in text) is hedged


def test_low_prob_words_without_digits_never_hedge(monkeypatch):
    text, _ = _read(monkeypatch, [("Cửa hàng ", 0.3), ("Phúc Long, mở cửa buổi sáng.", 0.4)])
    assert ocr_live.DIGIT_HEDGE not in text


def test_hedge_off_does_not_request_logprobs(monkeypatch):
    text, seen = _read(monkeypatch, [("Số ", 0.9), ("7", 0.1), (" ạ, rất rõ ràng.", 0.9)], tau=0.0)
    assert seen["on_logprobs"] is None and ocr_live.DIGIT_HEDGE not in text


def test_hedge_not_saved_for_reread(monkeypatch):
    _read(monkeypatch, [("Mã số ", 0.9), ("12", 0.5), ("34 ở cuối trang.", 0.9)])
    assert ocr_live.DIGIT_HEDGE not in (ocr_live.last_text("test-hedge") or "")


def _fake_stream_no_logprobs(pieces: list[str]):
    """Nhánh không trả logprobs (Gemini qua 9router): on_logprobs không bao giờ được gọi."""
    async def fake(messages, max_tokens=None, on_logprobs=None, **extra):
        for text in pieces:
            yield text
    return fake


def test_digits_without_any_logprobs_are_hedged(monkeypatch):
    """Không biết độ chắc của chữ số (nhánh không logprobs) = coi như không chắc: vẫn cảnh báo."""
    monkeypatch.setattr(llm, "stream_chat", _fake_stream_no_logprobs(["Số điện thoại ", "0912 345 678 ở cuối."]))
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", 0.9)

    async def run():
        return "".join([p async for p in ocr_live.read_image(_jpeg(), "normal", "test-hedge-nolp")])

    text = asyncio.run(run())
    assert text.startswith("Số điện thoại 0912 345 678")
    assert ocr_live.DIGIT_HEDGE in text


def test_no_digits_without_logprobs_not_hedged(monkeypatch):
    monkeypatch.setattr(llm, "stream_chat", _fake_stream_no_logprobs(["Cửa hàng Phúc Long, ", "mở cửa buổi sáng."]))
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", 0.9)

    async def run():
        return "".join([p async for p in ocr_live.read_image(_jpeg(), "normal", "test-hedge-nolp2")])

    assert ocr_live.DIGIT_HEDGE not in asyncio.run(run())


# --- Gemini (nhánh không logprobs) tự chấm độ chắc: dòng cuối "[[chắc: N]]" (09/12) ---

def _read_alt(monkeypatch, pieces, device, min_conf=90):
    seen = {}

    async def fake(messages, max_tokens=None, on_logprobs=None, **extra):
        seen["alt_tail"] = extra.get("alt_tail")
        for text in pieces:
            yield text

    monkeypatch.setattr(llm, "stream_chat", fake)
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", 0.9)
    monkeypatch.setattr(config, "OCR_ALT_MIN_CONF", min_conf)

    async def run():
        return "".join([p async for p in ocr_live.read_image(_jpeg(), "normal", device)])

    return asyncio.run(run()), seen


def test_confident_self_grade_does_not_hedge_and_marker_is_not_spoken(monkeypatch):
    text, seen = _read_alt(monkeypatch, ["Cửa số 24.\n", "[[chắc: ", "97]]"], "alt-ok")
    assert text.strip() == "Cửa số 24."
    assert "[[" not in text and ocr_live.DIGIT_HEDGE not in text
    assert "[[chắc" in seen["alt_tail"]  # chỉ dặn model khi hedge bật
    assert ocr_live.last_text("alt-ok") == "Cửa số 24."


def test_low_self_grade_hedges(monkeypatch):
    text, _ = _read_alt(monkeypatch, ["Giá 45.000 đồng.\n[[chắc: 60]]"], "alt-low")
    assert text.startswith("Giá 45.000 đồng.") and ocr_live.DIGIT_HEDGE in text and "[[" not in text


def test_marker_split_across_chunks_and_lone_bracket(monkeypatch):
    text, _ = _read_alt(monkeypatch, ["Tầng [3] có ", "phòng 12.", "\n[", "[chắc: 95]", "]"], "alt-split")
    assert text.strip() == "Tầng [3] có phòng 12." and ocr_live.DIGIT_HEDGE not in text


def test_missing_marker_with_digits_still_hedges(monkeypatch):
    text, _ = _read_alt(monkeypatch, ["Số điện thoại 0912 345 678 ở cuối."], "alt-missing")
    assert ocr_live.DIGIT_HEDGE in text


def test_no_digits_no_marker_no_hedge(monkeypatch):
    text, _ = _read_alt(monkeypatch, ["Cửa hàng Phúc Long, mở cửa buổi sáng."], "alt-nodigit")
    assert ocr_live.DIGIT_HEDGE not in text


def test_hedge_off_sends_no_tail(monkeypatch):
    seen = {}

    async def fake(messages, max_tokens=None, on_logprobs=None, **extra):
        seen.update(extra)
        yield "Số 7."

    monkeypatch.setattr(llm, "stream_chat", fake)
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", 0.0)
    asyncio.run(_drain(ocr_live.read_image(_jpeg(), "normal", "alt-off")))
    assert "alt_tail" not in seen


async def _drain(agen):
    return [p async for p in agen]


def test_low_grade_hedges_even_when_model_dropped_the_digits(monkeypatch):
    """Số mờ bị bỏ khỏi lời đọc: model vẫn chấm thấp -> phải báo, không im lặng (Sol-b E2E 09/12)."""
    text, _ = _read_alt(monkeypatch, ["GIÁ BÁN\n[[chắc: 20]]"], "alt-dropped")
    assert text.startswith("GIÁ BÁN") and ocr_live.DIGIT_HEDGE in text and "[[" not in text


def test_high_grade_without_digits_does_not_hedge(monkeypatch):
    text, _ = _read_alt(monkeypatch, ["Nhà thuốc Long Châu.\n[[chắc: 100]]"], "alt-nodigit-hi")
    assert ocr_live.DIGIT_HEDGE not in text


@pytest.mark.parametrize("marker", [
    "[[chắc: 999]]", "[[chắc: -95]]", "[[chắc: 95 hoặc 40]]", "[[chắc: 100",
    "[[chắc: 100]]\n[[chắc: 10]]",
])
def test_invalid_grade_cannot_suppress_digit_warning(monkeypatch, marker):
    text, _ = _read_alt(monkeypatch, ["Tầng 7.\n", marker], "invalid-grade")
    assert text.startswith("Tầng 7.") and ocr_live.DIGIT_HEDGE in text
    assert "[[" not in text and "chắc:" not in text


def test_brackets_in_ocr_text_preserved_before_and_after_a_number(monkeypatch):
    pieces = ["Mã [", "[123]] của phòng ", "8.\n[[chắc: 97]]"]
    text, _ = _read_alt(monkeypatch, pieces, "ocr-brackets")
    assert text.strip() == "Mã [[123]] của phòng 8."
    assert ocr_live.last_text("ocr-brackets") == text.strip()


def test_partial_logprobs_do_not_suppress_digit_warning(monkeypatch):
    async def fake(messages, max_tokens=None, on_logprobs=None, **extra):
        on_logprobs([{"token": "Tầng 1", "logprob": 0.0}])
        yield "Tầng 12."

    monkeypatch.setattr(llm, "stream_chat", fake)
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", 0.9)
    text = "".join(asyncio.run(_drain(ocr_live.read_image(_jpeg(), "raw", "partial-digits"))))
    assert ocr_live.DIGIT_HEDGE in text
