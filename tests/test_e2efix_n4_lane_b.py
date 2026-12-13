import asyncio
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageFilter

import config
from handlers import read_money
from lanes import ocr_live
from live import text_align
from live.session import LiveSession
from live.ws_adapter import LiveSocket
from models import llm
from pipeline import conversation, image_quality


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


def test_ranked_money_rejects_severe_blur_before_llm(monkeypatch):
    async def fake_model(*args, **kwargs):
        return "50 nghìn đồng", 1.0, [("50 nghìn đồng", 1.0)]

    monkeypatch.setattr(read_money, "choose_ranked", fake_model)
    image = _jpeg(110, blur=True)
    reason = image_quality.reject_reason("money", image)
    assert image_quality.reason_code(reason) == "blurry"
    result, _ = asyncio.run(ocr_live.read_money_frame(image, config.MONEY_MIN_PROB))
    assert result == reason


@pytest.mark.parametrize("turn_level,capture_level,wanted", [(8, 180, "capture"), (180, 8, "turn"), (8, 8, None)])
def test_ocr_one_shot_uses_a_usable_frame(monkeypatch, turn_level, capture_level, wanted):
    turn_image, capture_image = _jpeg(turn_level), _jpeg(capture_level, width=1024)
    sent, said, read = [], [], []

    async def send_text(frame):
        sent.append(json.loads(frame)["t"])

    async def send_bytes(_):
        pass

    async def fake_speak(ws, text):
        said.extend(text)

    async def fake_read(ws, session, jpeg, mode, attempt_id):
        read.append(jpeg)

    monkeypatch.setattr(ocr_live, "speak_ws", fake_speak)
    monkeypatch.setattr(ocr_live, "_speak_read", fake_read)
    monkeypatch.setattr(text_align, "plan_jpeg", lambda _: text_align.ReadPlan("read", boxes=((1, 1, 20, 20),)))
    sock = LiveSocket(send_text, send_bytes)
    sock.feed_frame(capture_image)
    session = LiveSession("tok", "n4-one-shot", "ocr", {"capture_size": "xga", "fallback_jpeg": turn_image})
    asyncio.run(ocr_live.run(sock, session))

    expected = {"capture": capture_image, "turn": turn_image}
    assert sent == ["cue", "capture", "cue", "end"]
    assert read == ([expected[wanted]] if wanted else [])
    assert said == ([] if wanted else [image_quality.reject_reason("ocr", turn_image)])



@pytest.fixture(autouse=True)
def _one_shot_ocr(monkeypatch):
    """Các ca này mô tả OCR đọc một lần rồi thoát (OCR_LIVE_PERSIST=0); chế độ bền có test riêng."""
    monkeypatch.setattr(config, "OCR_LIVE_PERSIST", False)


def test_dark_turn_and_capture_keep_the_earlier_usable_live_frame(monkeypatch):
    usable = _jpeg(180, width=640)
    frames = iter([usable, _jpeg(8, width=640), _jpeg(8, width=1024)])
    sent, read = [], []

    async def take(*_):
        return next(frames)

    async def send_text(frame):
        sent.append(json.loads(frame)["t"])

    async def silence(*_):
        pass

    async def fake_read(ws, session, jpeg, mode, attempt_id):
        read.append(jpeg)

    monkeypatch.setattr(ocr_live._Mailbox, "take", take)
    monkeypatch.setattr(ocr_live, "speak_ws", silence)
    monkeypatch.setattr(ocr_live, "_speak_read", fake_read)
    monkeypatch.setattr(text_align, "detector", lambda: SimpleNamespace(detect=lambda _: [(1, 1, 30, 30)]))
    monkeypatch.setattr(text_align.Aligner, "step_gray", lambda *_: None)
    session = LiveSession("tok", "n4-recover", "ocr", {"fallback_jpeg": _jpeg(8)})
    asyncio.run(ocr_live.run(LiveSocket(send_text, silence), session))
    assert read == [usable]
    assert sent == ["cam", "end"]


def _run_after_dark_turn(monkeypatch, frames, boxes):
    """Ảnh lượt tối, rồi camera gửi `frames` = [(giây chờ, jpeg)]; đồng hồ giả. Trả (ảnh đã đọc, câu đã nói)."""
    now, read, said, queue = [100.0], [], [], list(frames)

    async def take(box, timeout):
        if not queue:
            now[0] += timeout
            return None
        wait, jpeg = queue.pop(0)
        now[0] += wait
        box.taken_at = box.taken_stream_since = now[0]
        return jpeg

    async def silence(*_):
        pass

    async def fake_speak(ws, text):
        said.extend(text)

    async def fake_read(ws, session, jpeg, mode, attempt_id):
        read.append(jpeg)

    # Chỉ đổi đồng hồ của làn đọc chữ; asyncio vẫn dùng đồng hồ thật.
    monkeypatch.setattr(ocr_live, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(ocr_live._Mailbox, "take", take)
    monkeypatch.setattr(ocr_live, "speak_ws", fake_speak)
    monkeypatch.setattr(ocr_live, "_speak_read", fake_read)
    monkeypatch.setattr(text_align, "detector", lambda: SimpleNamespace(detect=lambda gray: boxes(gray)))
    monkeypatch.setattr(text_align.Aligner, "step_gray", lambda *_: None)
    session = LiveSession("tok", "n4-dark-turn", "ocr", {"fallback_jpeg": _jpeg(8)})
    asyncio.run(ocr_live.run(LiveSocket(silence, silence), session))
    return read, said


def test_dark_turn_waits_for_the_camera_to_expose_again(monkeypatch):
    """Đo trên kính 11/12: sau khi đổi độ phân giải, khung còn tối tới ~4 s."""
    dark, bright = _jpeg(8, width=640), _jpeg(180, width=640)
    frames = [(1.0, dark), (1.0, dark), (1.0, dark), (1.0, bright)]
    read, _ = _run_after_dark_turn(monkeypatch, frames, lambda gray: [(1, 1, 30, 30)] if gray.mean() > 100 else [])
    assert read == [bright]


def test_dark_turn_then_bright_frames_without_text_does_not_say_too_dark(monkeypatch):
    bright = _jpeg(180, width=640)
    read, said = _run_after_dark_turn(monkeypatch, [(1.0, bright)] * 20, lambda gray: [])
    assert read == []
    assert ocr_live.NO_TEXT in said
    assert image_quality.reject_reason("ocr", _jpeg(8)) not in said


@pytest.mark.parametrize("failure", [llm.LLMError("model"), TimeoutError("mạng")])
@pytest.mark.parametrize("one_shot", [False, True])
def test_ocr_live_model_failure_says_retry_and_sends_end(monkeypatch, failure, one_shot):
    events = []

    async def send_text(frame):
        events.append(json.loads(frame)["t"])

    async def send_bytes(_):
        pass

    async def fake_model(*args, **kwargs):
        if False:
            yield None
        raise failure

    async def fake_speak(ws, text):
        events.extend(await asyncio.to_thread(list, text))

    monkeypatch.setattr(llm, "stream_chat", fake_model)
    monkeypatch.setattr(ocr_live, "speak_ws", fake_speak)
    monkeypatch.setattr(config, "OCR_ALIGN_TIMEOUT_S", 0)
    monkeypatch.setattr(config, "OCR_CAPTURE_WAIT_S", 0)
    opts = {"fallback_jpeg": _jpeg(180)}
    if one_shot:
        opts["capture_size"] = "uxga"
    sock = LiveSocket(send_text, send_bytes)
    asyncio.run(ocr_live.run(sock, LiveSession("tok", "n4-ocr-fail", "ocr", opts)))
    assert events[-2:] == ["Chưa đọc được, bạn thử lại nhé.", "end"]
    assert events.count("end") == 1


def test_money_choice_prompt_distinguishes_empty_and_uncertain():
    request = read_money.choice_messages(_jpeg(180))[-1]["content"]
    text = " ".join(item["text"] for item in request if item["type"] == "text")
    assert 'chọn "không có tiền"' in text
    assert 'chọn "không rõ"' in text


def test_money_no_money_has_separate_confidence_and_keeps_denom_threshold():
    assert config.MONEY_MIN_PROB == 0.999
    assert read_money.say("không có tiền", 0.9, config.MONEY_MIN_PROB) == read_money.NO_MONEY
    assert read_money.say("không có tiền", 0.1, config.MONEY_MIN_PROB) == read_money.UNSURE
    assert read_money.say("50 nghìn đồng", 0.9989, config.MONEY_MIN_PROB) == read_money.UNSURE
