"""Luồng OCR một lần, chọn ảnh theo độ nét vùng chữ và đọc ảnh lượt đạt chuẩn."""

import asyncio
import io
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

import config
from lanes import ocr_live, repeat_guard
from live import camera_caps, protocol, text_align
from live.session import LiveSession
from live.ws_adapter import LiveSocket
from pipeline import final_router
from pipeline.intent_early import Decision


def _box(h, w=200, x=100, y=100):
    return (x, y, x + w, y + h)


# ── plan_read ────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("line,kind,size", [
    (30, "read", ""),      # chữ lớn: ảnh lượt SVGA đủ
    (14, "read", ""),      # đúng ngưỡng
    (12, "capture", "sxga"),   # x1,6 -> 19 >= 18, XGA (x1,28) chưa đủ
    (15 * 0.8, "capture", "sxga"),
    (10, "capture", "uxga"),   # cần x2
    (8, "capture", "uxga"),    # chưa tới 18 nhưng UXGA-scaled 16 >= 12: vẫn xin UXGA
    (5, "align", ""),          # UXGA-scaled 10 < 12: chữ quá nhỏ, bảo người dùng lại gần
])
def test_plan_read_picks_smallest_sufficient_size(line, kind, size):
    plan = text_align.plan_read([_box(line)], 800, 600, 800)
    assert (plan.kind, plan.size) == (kind, size)


def test_plan_read_without_boxes_tries_reading_first():
    assert text_align.plan_read([], 800, 600, 800).kind == "try"


def test_plan_read_uses_real_pixels_of_turn_image():
    """Lỗi cũ (Q1): dòng 14 px trên ảnh 800 px bị nhân 1600/800 = 2 -> 28 và coi là đạt. Giờ hệ số 1."""
    assert text_align.plan_read([_box(14)], 800, 600, 800).kind == "read"
    assert text_align.plan_read([_box(10)], 800, 600, 800).kind == "capture"
    # ảnh lượt rộng 1600 giải mã về 800 (hệ số 2): hộp 7 px trên ảnh xám = 14 px thật
    assert text_align.plan_read([_box(7)], 800, 600, 1600).kind == "read"


def test_plan_read_ignores_flat_noise_boxes():
    noise = [(0, 0, 3, 3)] * 5 + [(0, 0, 40, 12)] * 5
    assert text_align.line_height(noise, 800, 800) == 12.0
    assert text_align.line_height([(0, 0, 2, 2)], 800, 800) == 0.0


def test_line_height_falls_back_to_all_boxes_for_vertical_text():
    """Toàn hộp cao hơn rộng (chữ dựng đứng / chữ rời): vẫn có số đo, không bị coi là chữ nhỏ vô vọng."""
    boxes = [(0, 0, 20, 60), (30, 0, 50, 60), (60, 0, 80, 60)]
    assert text_align.line_height(boxes, 800, 800) == 60.0


def test_plan_read_never_asks_smaller_or_equal_size_than_turn_image():
    # ảnh lượt đã XGA: không xin lại XGA, chỉ xin lớn hơn
    plan = text_align.plan_read([_box(10)], 1024, 768, 1024)
    assert plan.kind == "capture" and plan.size in ("sxga", "uxga")


def test_text_region_in_native_pixels():
    plan = text_align.plan_read([(100, 100, 300, 130)], 400, 300, 800)  # ảnh xám nửa cỡ: toạ độ gấp đôi
    assert plan.box is not None and plan.box[0] < 200 and plan.box[2] > 600


# ── repeat_guard ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("text", [
    "te\n" + "Coca-Cola\n" * 5,
    "Bibo\nsnack\n" * 4,
    "x\n" + "...\n" * 6,
    "Địa chỉ: K2 - K3 - K4 - K5 - K6 - K7 - K8 - K9",
])
def test_repeat_guard_detects_loops(text):
    at = repeat_guard.cut_point(text)
    assert at is not None and at < len(text)


@pytest.mark.parametrize("text", [
    "Công ty A\nCông ty B\nSĐT 0909 123 456\nĐịa chỉ 12 Lê Lợi",
    "Phòng 101, 102 và 103 nằm ở tầng 1",
    "0969.694.922 0969.694.838 0969.281.808 0969.696.960",
    "Hello world this is\nHello world this is\nbye bye bye bye",
    "Giá 10\nGiá 20\nGiá 30\nGiá 40\nGiá 50\nGiá 60\nGiá 70",
    "Nước suối\nNước suối\nNước suối",   # ba dòng giống nhau còn hợp lệ (nhãn lặp trên kệ)
])
def test_repeat_guard_leaves_normal_text(text):
    assert repeat_guard.cut_point(text) is None


def test_read_image_stops_runaway_stream(monkeypatch):
    sent = []

    async def stream(messages, **kw):
        for i in range(200):
            sent.append(i)
            yield "Coca-Cola\n"

    monkeypatch.setattr(ocr_live.llm, "stream_chat", stream)
    monkeypatch.setattr(config, "OCR_DIGIT_HEDGE_PROB", 0.0)

    async def go():
        return [p async for p in ocr_live.read_image(_jpeg(100, 100), "raw", "dev-loop")]

    pieces = asyncio.run(go())
    assert len(sent) < 10, "stream phải bị dừng sớm, không chạy tới trần token"
    assert "".join(pieces).count("Coca-Cola") <= 4


def _jpeg(w, h, color=(200, 200, 200)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), color).save(out, format="JPEG")
    return out.getvalue()


def _plan(width=2048, score=900, *, boxes=((80, 100, 500, 160),), reason=None):
    return text_align.ReadPlan("burst", width=width, score=score, boxes=boxes,
                               gray_size=(800, 600), reason=reason)


class BurstRig:
    def __init__(self, monkeypatch, *, params=None, new_camera=True, camera=None):
        self.events = []
        self.debug = []
        self.cam = asyncio.Event()
        self.session = LiveSession("tok", "test-ocr-burst", "ocr", params or {})

        async def send_text(s):
            frame = json.loads(s)
            self.events.append(frame)
            if frame["t"] == "cam":
                self.cam.set()

        async def send_bytes(_):
            pass

        async def speak(ws, text):
            self.events.extend(await asyncio.to_thread(list, text))

        async def read(ws, session, image, mode, attempt_id):
            self.events.append(image)

        monkeypatch.setattr(ocr_live, "speak_ws", speak)
        monkeypatch.setattr(ocr_live, "_speak_read", read)
        monkeypatch.setattr(config, "OCR_BURST_S", 0.1)
        monkeypatch.setattr(config, "OCR_BURST_WAIT_S", 0.2)
        caps = camera_caps.parse({"camera": {"sensor": "ov3660", "max": "qxga"}}) if new_camera else camera_caps.DEFAULT
        if camera is not None:
            caps = camera_caps.parse({"camera": camera})
        self.ws = LiveSocket(send_text, send_bytes, debug=self.debug.append, camera=caps)

    async def run(self, *frames):
        job = asyncio.create_task(ocr_live.run(self.ws, self.session))
        await asyncio.wait_for(self.cam.wait(), 1)
        for jpeg in frames:
            self.ws.feed_frame(jpeg)
        await asyncio.wait_for(job, 2)


@pytest.mark.parametrize("new_camera,camera,width,size", [
    (True, None, 2048, "qxga"),
    (False, None, 1600, "uxga"),
    # Kính XIAO 16/12: OV2640 nén phần mềm, frame buffer tới SVGA -> xin đúng SVGA, ảnh 800 px là đủ cỡ (không chờ oan).
    (True, {"sensor": "ov2640", "max": "svga"}, 800, "svga"),
])
def test_burst_keeps_sharpest_full_frame_and_ends_before_read(monkeypatch, new_camera, camera, width, size):
    rig = BurstRig(monkeypatch, new_camera=new_camera, camera=camera)
    sharp, blur, blank = [_jpeg(width, 18, (shade,) * 3) for shade in (153, 154, 155)]
    too_small = _jpeg(int(width * 0.9) - 1, 18)
    plans = {sharp: _plan(width, 3400), blur: _plan(width, 700), blank: _plan(width, 9000, boxes=())}
    monkeypatch.setattr(text_align, "plan_jpeg", plans.__getitem__)
    asyncio.run(rig.run(blur, sharp, too_small, blank))
    assert rig.events == [{"t": "cue", "id": "hold_still"},
                          {"t": "cam", "size": size, "fps": 3, "quality": 10, "mode": "ocr"},
                          {"t": "end"}, sharp, ocr_live.EXIT_READ]
    assert rig.debug[0]["phase"] == "captured"
    assert rig.debug[0]["score"] == 3400 and rig.debug[0][protocol.DEBUG_JPEG] == sharp


def test_good_frame_ends_early_without_scoring_remaining_frames(monkeypatch):
    rig = BurstRig(monkeypatch)
    bad, good, later = [_jpeg(2048, 18, (shade,) * 3) for shade in (140, 141, 142)]
    plans = {bad: _plan(score=600), good: _plan(score=config.OCR_SHARP_GOOD)}
    # Any call with the third frame would raise KeyError.
    monkeypatch.setattr(text_align, "plan_jpeg", plans.__getitem__)
    asyncio.run(rig.run(bad, good, later))
    assert rig.events[2:4] == [{"t": "end"}, good]


def test_steady_camera_stops_burst_before_absolute_threshold(monkeypatch):
    """Ảnh chữ thật nét chỉ được vài trăm điểm: hai khung liên tiếp gần như trùng nhau thì dừng, không chờ hết 2,5 s."""
    rig = BurstRig(monkeypatch)  # BurstRig rút trần thời gian; đặt lại dài để chứng minh dừng nhờ camera yên
    monkeypatch.setattr(config, "OCR_BURST_S", 5.0)
    monkeypatch.setattr(config, "OCR_BURST_WAIT_S", 5.0)
    first, second, later = [_jpeg(2048, 18, (shade,) * 3) for shade in (120, 121, 122)]
    plans = {first: _plan(score=300), second: _plan(score=320)}
    # Khung thứ ba mà bị chấm thì KeyError: phải dừng sau khung thứ hai.
    monkeypatch.setattr(text_align, "plan_jpeg", plans.__getitem__)
    asyncio.run(rig.run(first, second, later))
    assert rig.events[2:4] == [{"t": "end"}, second]


def test_moving_camera_keeps_collecting_frames(monkeypatch):
    monkeypatch.setattr(config, "OCR_BURST_MAX_FRAMES", 3)
    rig = BurstRig(monkeypatch)
    frames = [_jpeg(2048, 18, (shade,) * 3) for shade in (30, 200, 90)]
    plans = dict(zip(frames, (_plan(score=300), _plan(score=320), _plan(score=900))))
    monkeypatch.setattr(text_align, "plan_jpeg", plans.__getitem__)
    asyncio.run(rig.run(*frames))
    assert rig.events[2:4] == [{"t": "end"}, frames[2]]


def test_burst_frame_limit_stops_after_first_two_frames(monkeypatch):
    monkeypatch.setattr(config, "OCR_BURST_MAX_FRAMES", 2)
    rig = BurstRig(monkeypatch)
    first, second, extra = [_jpeg(2048, 18, (shade,) * 3) for shade in (147, 148, 149)]
    plans = {first: _plan(score=800), second: _plan(score=1200)}
    monkeypatch.setattr(text_align, "plan_jpeg", plans.__getitem__)
    asyncio.run(rig.run(first, second, extra))
    assert rig.events[2:4] == [{"t": "end"}, second]


@pytest.mark.parametrize("expected", [ocr_live.NO_IMAGE, ocr_live.NO_TEXT, ocr_live.BLURRY])
def test_burst_ends_then_speaks_failure(monkeypatch, expected):
    rig = BurstRig(monkeypatch)
    frame = _jpeg(2048, 18)
    plan = _plan(boxes=()) if expected == ocr_live.NO_TEXT else _plan(score=0)
    monkeypatch.setattr(text_align, "plan_jpeg", lambda _: plan)
    asyncio.run(rig.run(*(() if expected == ocr_live.NO_IMAGE else (frame,))))
    assert rig.events[2:] == [{"t": "end"}, expected, ocr_live.EXIT_READ]


def test_too_small_frames_use_good_turn_image_on_timeout(monkeypatch):
    turn_image = _jpeg(800, 600)
    rig = BurstRig(monkeypatch, params={"fallback_jpeg": turn_image, "fallback_plan": _plan(800)})
    asyncio.run(rig.run(_jpeg(640, 480)))
    assert rig.events[2:4] == [{"t": "end"}, turn_image]


@pytest.mark.parametrize("width,score,has_text,dark,direct", [
    (1399, 900, True, False, False),
    (1400, 900, True, False, True),
    (1600, 0, True, False, False),
    (1600, 0, False, False, False),
    (1600, 900, True, True, False),
])
def test_router_only_reads_turn_directly_when_large_and_usable(monkeypatch, width, score, has_text, dark, direct):
    jpeg = _jpeg(width, 80)
    plan = _plan(width, score, boxes=((10, 10, 200, 50),) if has_text else (),
                 reason=ocr_live.image_quality._TOO_DARK if dark else None)

    async def image():
        return SimpleNamespace(jpeg=jpeg)

    ctx = SimpleNamespace(image=image, single_shot=False, device="ocr", loop=None,
                          prewarmer=SimpleNamespace(assess_buffer=lambda: None,
                              session=lambda mode, params: LiveSession("token", "ocr", mode, params)))
    monkeypatch.setattr(text_align, "plan_jpeg", lambda _: plan)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, pieces: pieces)
    reply = asyncio.run(final_router._lane_b(ctx, Decision("ocr"), "đọc chữ"))
    assert not reply.cues
    if direct:
        assert reply.live is None and reply.ocr_plan is plan
        asyncio.run(reply.speech.aclose())
    else:
        assert reply.live == "ocr" and reply.live_token == "token"


def test_selector_finds_sharpest_frame_in_at_least_95_percent_of_motion_bursts(monkeypatch):
    monkeypatch.setattr(text_align, "detector", text_align.MorphDetector)
    rng = np.random.default_rng(1660)
    correct = 0
    for i in range(24):
        image = np.full((1536, 2048), 207 + i % 5 * 7, np.uint8)
        for line in range(4):
            cv2.putText(image, f"LICH HEN {i:02d}/12 - MA SO {12800+i+line}", (70 + i * 14, 280 + 90 * line),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5 + i % 3 * 0.28, 18 + i, 3 + i % 2, cv2.LINE_AA)
        kinds = rng.permutation([0, 5, 9, 15, 23])
        best, best_score = None, -1.0
        for blur in kinds:
            motion = np.ones((1, int(blur)), np.float32) / blur if blur else None
            frame = image if motion is None else cv2.filter2D(image, -1, motion)
            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 10])[1].tobytes()
            plan = text_align.plan_jpeg(jpeg)
            if plan.boxes and plan.score > best_score:
                best, best_score = blur, plan.score
            if plan.boxes and plan.score >= config.OCR_SHARP_GOOD:
                break
        correct += best == 0
    assert correct / 24 >= 0.95, f"{correct}/24 sharpest frames selected"
