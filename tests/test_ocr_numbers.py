"""Cụm số bị khuyết, lời báo độ chắc và ranh giới mảnh OCR."""

import asyncio
import io
import math

import pytest
from PIL import Image

import config
from lanes import ocr_live


def _read(monkeypatch, chunks, *, logprobs=False, spoken=False, hedge=True):
    async def fake(messages, *, on_logprobs, **kwargs):
        for piece in chunks:
            if logprobs and on_logprobs is not None:
                on_logprobs([{"token": piece, "logprob": math.log(0.999)}])
            yield piece

    monkeypatch.setattr(ocr_live.llm, "stream_chat", fake)
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", 0.9 if hedge else 0.0)
    monkeypatch.setattr(config, "OCR_ALT_MIN_CONF", 90)
    source = io.BytesIO()
    Image.new("L", (140, 80), 160).save(source, format="JPEG")

    async def run():
        reader = ocr_live.spoken if spoken else ocr_live.read_image
        return "".join([p async for p in reader(source.getvalue(), "raw", "digit-boundary")])

    return asyncio.run(run())


@pytest.mark.parametrize("pieces", [
    ["ĐT: 09**456.\n[[chắc: 99]]"],
    ["ĐT: 09", "*", "*45", "6.\n[[chắc: 99]]"],
    ["ĐT: 09", "_", "_", "456.\n[[chắc: 99]]"],
    ["ĐT: 09#", "#456.\n[[chắc: 99]]"],
    ["ĐT: 0", "9", "`", "456.\n[[chắc: 99]]"],
    ["ĐT: 09", "...", "456.\n[[chắc: 99]]"],
    ["ĐT: 09", "xx", "456.\n[[chắc: 99]]"],
])
def test_masked_phone_is_not_spoken_as_complete_number(monkeypatch, pieces):
    text = _read(monkeypatch, pieces, spoken=True)
    assert "09456" not in text
    assert "không đọc rõ số" in text
    assert "09456" not in ocr_live.last_text("digit-boundary")


@pytest.mark.parametrize("pieces", [
    ["Cửa hàng.\n[[chắc: -10]]"],
    ["Giá bán\n[[chắc: 80]]\n[[chắc: 97]]"],
    ["ĐT: ...\n[[chắc: 99]]"],
])
def test_missing_number_still_warned(monkeypatch, pieces):
    text = _read(monkeypatch, pieces)
    assert text.count(ocr_live.DIGIT_HEDGE) == 1
    assert "[[" not in text


def test_explicit_uncertainty_wins_over_logprobs(monkeypatch):
    text = _read(monkeypatch, ["Cửa hàng.\n[[chắc: 20]]"], logprobs=True)
    assert ocr_live.DIGIT_HEDGE in text


def test_hedging_off_still_prevents_joining_fragments(monkeypatch):
    text = _read(monkeypatch, ["Mã: 09", "**", "456"], spoken=True, hedge=False)
    assert text.strip() == "Mã: không đọc rõ số"
    assert ocr_live.last_text("digit-boundary") == text.strip()


def test_unfinished_number_does_not_hold_the_whole_document():
    async def source():
        yield "Thông báo đăng ký hồ sơ, mã 09"
        yield "**456"

    async def run():
        return [piece async for piece in ocr_live._safe_numbers(source())]

    assert asyncio.run(run()) == ["Thông báo đăng ký hồ sơ, mã ", "không đọc rõ số"]


@pytest.mark.parametrize("value", ["ĐT: 0912 345 678", "Giá: 18.000 đồng", "Mã: 18-05", "ĐT: liên hệ sau"])
def test_intact_fields_are_not_reformatted_or_warned(monkeypatch, value):
    result = _read(monkeypatch, [*value, "\n[[chắc: 99]]"], spoken=True)
    assert result.strip() == value
