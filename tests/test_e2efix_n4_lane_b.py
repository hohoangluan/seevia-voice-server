import asyncio
import io

import pytest
from PIL import Image, ImageDraw, ImageFilter

from lanes import ocr_live
from live import text_align
from models import llm
from pipeline import image_quality
from tests.test_anh_ocr import BurstRig, _plan


def _jpeg(level, width=160, *, blur=False):
    image = Image.new("L", (width, width * 3 // 4), level)
    if blur:
        ImageDraw.Draw(image).rectangle((30, 20, 130, 100), fill=180)
        image = image.filter(ImageFilter.GaussianBlur(12))
    out = io.BytesIO()
    image.save(out, format="JPEG")
    return out.getvalue()


async def _collect(jpeg, mode, device="n4-lane-b"):
    return "".join([piece async for piece in ocr_live.read_image(jpeg, mode, device)])


def test_ocr_tags_are_filtered_before_remembering_text(monkeypatch):
    async def stream(*args, **kwargs):
        yield "<USER"
        yield "REQUEST>Văn bản</USER"
        yield "REQUEST> trên cửa."

    monkeypatch.setattr(llm, "stream_chat", stream)
    device = "n4-ocr-ledger"
    assert asyncio.run(_collect(_jpeg(180), "raw", device)) == "Văn bản trên cửa."
    assert ocr_live.last_text(device) == "Văn bản trên cửa."


def test_direct_ocr_rejects_dark_frame_before_llm(monkeypatch):
    async def stream(*args, **kwargs):
        yield "Chữ do model đoán."

    monkeypatch.setattr(llm, "stream_chat", stream)
    image = _jpeg(8)
    assert asyncio.run(_collect(image, "raw")) == image_quality.reject_reason("ocr", image)


@pytest.mark.parametrize("jpeg", [b"not a jpeg", _jpeg(180)[:-20]])
def test_broken_frames_never_reach_the_ocr_model(monkeypatch, jpeg):
    def unexpected(*args, **kwargs):
        pytest.fail("Không được gửi ảnh hỏng tới model")

    monkeypatch.setattr(llm, "stream_chat", unexpected)
    monkeypatch.setattr(llm, "complete_raw", unexpected)
    reason = asyncio.run(_collect(jpeg, "raw"))
    assert image_quality.reason_code(reason) == "unreadable"


def test_ocr_can_still_read_text_on_bright_white_paper(monkeypatch):
    async def stream(*args, **kwargs):
        yield "Chữ trên giấy trắng."

    monkeypatch.setattr(llm, "stream_chat", stream)
    page = Image.new("L", (640, 480), 255)
    ImageDraw.Draw(page).text((70, 200), "CHU TREN GIAY TRANG", fill=0)
    out = io.BytesIO()
    page.save(out, format="JPEG")
    image = out.getvalue()
    assert image_quality.reason_code(image_quality.reject_reason("ocr", image)) == "bright"
    assert asyncio.run(_collect(image, "raw")) == "Chữ trên giấy trắng."


@pytest.mark.parametrize("failure", [llm.LLMError("model"), TimeoutError("mạng")])
@pytest.mark.parametrize("live", [False, True])
def test_model_failure_always_speaks_retry(monkeypatch, failure, live):
    async def fake_model(*args, **kwargs):
        if False:
            yield None
        raise failure

    monkeypatch.setattr(llm, "stream_chat", fake_model)
    image = _jpeg(180, width=2048)
    if live:
        read = ocr_live._speak_read
        rig = BurstRig(monkeypatch)
        monkeypatch.setattr(ocr_live, "_speak_read", read)
        monkeypatch.setattr(text_align, "plan_jpeg", lambda _: _plan())
        asyncio.run(rig.run(image))
        assert rig.events[2:] == [{"t": "end"}, ocr_live.READ_FAILED]
    else:
        async def read_turn():
            return [line async for line in ocr_live.spoken_turn(image, "read", "dev")]
        assert asyncio.run(read_turn()) == [ocr_live.READ_FAILED]


def test_burst_uses_good_turn_image_after_dark_full_frames(monkeypatch):
    turn, dark = _jpeg(180), _jpeg(8, width=2048)
    rig = BurstRig(monkeypatch, params={"fallback_jpeg": turn, "fallback_plan": _plan(160)})
    monkeypatch.setattr(text_align, "plan_jpeg", lambda _: _plan(reason=image_quality._TOO_DARK))
    asyncio.run(rig.run(dark))
    assert rig.events[2:4] == [{"t": "end"}, turn]


def test_detector_failure_stops_camera_and_says_retry(monkeypatch):
    rig = BurstRig(monkeypatch)

    def fail(_):
        raise text_align.TextDetectionError("detector")

    monkeypatch.setattr(text_align, "plan_jpeg", fail)
    asyncio.run(rig.run(_jpeg(180, width=2048)))
    assert rig.events[2:] == [{"t": "end"}, ocr_live.READ_FAILED]
