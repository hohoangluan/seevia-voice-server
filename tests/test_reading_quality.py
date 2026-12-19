"""Regression tests for resolution, calibration, delayed capture, and OCR fallback."""

import asyncio
import io

import pytest
from PIL import Image

import config
from handlers import read_money
from lanes import general, ocr_live
from pipeline.image_buffer import Entry
from tests.test_anh_ocr import BurstRig, _plan


def jpeg(width, level=128):
    out = io.BytesIO()
    Image.new("L", (width, width * 3 // 4), level).save(out, format="JPEG")
    return out.getvalue()


@pytest.mark.parametrize(
    "intent,question,width",
    [
        ("ask", "Hạn dùng ghi ngày nào?", 1600),
        ("ask", "Đọc số trên biển giúp tôi", 1600),
        ("ask", "Áo màu gì?", 896),
        ("space", "Các biển ở đâu?", 896),
        ("hazard", "Phía trước có biển gì?", 896),
    ],
)
def test_speculative_and_final_detail_use_same_resolution(
    monkeypatch, intent, question, width
):
    monkeypatch.setattr(config, "ASK_IMAGE_MAX_SIDE", None)
    monkeypatch.setattr(config, "LLM_IMAGE_MAX_SIDE", 896)
    monkeypatch.setattr(config, "LLM_OCR_IMAGE_MAX_SIDE", 1600)
    entry = Entry(jpeg(1800))
    final = general.vision_frame(entry, intent, question)
    assert Image.open(io.BytesIO(final)).width == width

    async def answer(name, text, image, history):
        assert (name, text, image, history) == (intent, question, final, [])
        yield "Đúng."

    async def replay():
        return [
            part async for part in general.answer_frame(entry, intent, question, [])
        ]

    monkeypatch.setattr(general, "answer", answer)
    assert asyncio.run(replay()) == ["Đúng."]


def test_detail_keeps_original_jpeg_if_it_already_fits(monkeypatch):
    monkeypatch.setattr(config, "ASK_IMAGE_MAX_SIDE", None)
    monkeypatch.setattr(config, "LLM_OCR_IMAGE_MAX_SIDE", 1600)
    source = jpeg(1200)
    assert general.vision_frame(Entry(source), "ask", "TÊN NHÃN HIỆU") == source


def test_single_chunk_ocr_loop_keeps_the_useful_prefix(monkeypatch):
    async def stream(*args, **kwargs):
        yield "Bến xe trung tâm.\n" + "Khu B\n" * 9

    async def read():
        return "".join(
            [p async for p in ocr_live.read_image(jpeg(100), "raw", "single-chunk")]
        )

    monkeypatch.setattr(ocr_live.llm, "stream_chat", stream)
    text = asyncio.run(read())
    assert text.startswith("Bến xe trung tâm.")
    assert text.count("Khu B") == 1


@pytest.mark.parametrize("bad_frame", [None, b"unreadable"])
def test_stream_loss_not_reported_as_blank_document(monkeypatch, bad_frame):
    rig = BurstRig(monkeypatch)
    asyncio.run(rig.run(*(() if bad_frame is None else (bad_frame,))))
    assert rig.events[2:4] == [{"t": "end"}, ocr_live.NO_IMAGE]


def test_burst_blank_does_not_replace_good_turn_text(monkeypatch):
    turn = jpeg(800, 180)
    rig = BurstRig(monkeypatch, params={"fallback_jpeg": turn, "fallback_plan": _plan(800)})
    monkeypatch.setattr(ocr_live.text_align, "plan_jpeg", lambda _: _plan(boxes=()))
    asyncio.run(rig.run(jpeg(2048)))
    assert rig.events[2:4] == [{"t": "end"}, turn]


@pytest.mark.parametrize(
    "width,expected", [(192, 640), (320, 640), (640, 640), (1200, 1200), (1900, 1600)]
)
def test_money_frame_preserves_large_images_and_respects_limit(
    monkeypatch, width, expected
):
    monkeypatch.setattr(config, "LLM_OCR_IMAGE_MAX_SIDE", 1600)
    image = jpeg(width)
    prepared = read_money.prepare_frame(image)
    assert Image.open(io.BytesIO(prepared)).size == (expected, expected * 3 // 4)
    if expected == width:
        assert prepared == image
