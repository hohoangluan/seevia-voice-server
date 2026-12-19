"""Đọc tiền dùng chung chụp loạt và bộ chọn ảnh nét của đọc chữ, gửi nhiều ảnh trong một câu hỏi."""
import asyncio
from types import SimpleNamespace

import pytest

import config
from handlers import read_money
from lanes import general, ocr_live
from pipeline import final_router
from pipeline.final_router import Decision
from tests.test_anh_ocr import BurstRig, _jpeg, _plan


@pytest.fixture
def money(monkeypatch):
    rig = BurstRig(monkeypatch)
    asked = []

    async def count(text, images):
        asked.append((text, images))
        yield "20 nghìn đồng.\n"

    monkeypatch.setattr(general, "count_money", count)
    monkeypatch.setattr(read_money, "prepare_frame", lambda jpeg: jpeg)
    rig.session.params.update(mode="money", money_text="Tôi đang cầm bao nhiêu tiền")
    return rig, asked


def test_money_sends_the_sharpest_frames_in_capture_order(money, monkeypatch):
    rig, asked = money
    frames = [_jpeg(2048, 18, (c, c, c)) for c in (90, 110, 130, 150, 170)]
    scores = dict(zip(frames, (3, 20, 0, 11, 23)))
    monkeypatch.setattr(ocr_live.text_align, "plan_jpeg", lambda jpeg: _plan(score=scores[jpeg]))
    monkeypatch.setattr(config, "OCR_BURST_MAX_FRAMES", 5)
    asyncio.run(rig.run(*frames))
    assert asked == [("Tôi đang cầm bao nhiêu tiền", [frames[1], frames[3], frames[4]])]
    assert ocr_live.EXIT_READ not in rig.events


def test_money_stops_early_once_enough_frames_are_readable(money, monkeypatch):
    rig, asked = money
    frames = [_jpeg(2048, 18, (c, c, c)) for c in (90, 110, 130, 150)]
    monkeypatch.setattr(ocr_live.text_align, "plan_jpeg", lambda _: _plan(score=config.OCR_SHARP_MIN + 1))
    asyncio.run(rig.run(*frames))
    assert asked[0][1] == frames[:config.MONEY_IMAGES]


def test_router_opens_the_camera_for_money_and_keeps_single_shot_path(monkeypatch):
    opened = []

    class Prewarmer:
        def session(self, mode, params):
            opened.append((mode, params))
            return SimpleNamespace(token="tok")

    async def image():
        return SimpleNamespace(jpeg=b"turn")

    ctx = SimpleNamespace(device="k1", transport="ws", single_shot=False, image=image, prewarmer=Prewarmer(),
                          cancel_speculation=lambda: None, context_turns=())
    reply = asyncio.run(final_router._lane_b(ctx, Decision("money"), "bao nhiêu tiền"))
    assert (reply.live, reply.live_token, reply.intent) == ("ocr", "tok", "money")
    assert opened == [("ocr", {"mode": "money", "money_text": "bao nhiêu tiền", "fallback_jpeg": b"turn"})]


def test_several_images_are_declared_as_one_stack_of_notes():
    one = read_money.messages("hệ thống", "bao nhiêu", [b"a"])[1]["content"]
    three = read_money.messages("hệ thống", "bao nhiêu", [b"a", b"b", b"c"])[1]["content"]
    assert [p["type"] for p in three] == ["image_url"] * 3 + ["text"]
    assert "không cộng dồn" in three[-1]["text"] and "không cộng dồn" not in one[-1]["text"]
