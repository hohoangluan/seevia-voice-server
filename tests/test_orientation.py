"""Ảnh kính lộn ngược hoặc nằm ngang được xoay lại, và chiều đã quen không bị một ảnh khó làm đổi."""

import asyncio
import io

import cv2
import numpy as np
import pytest
from PIL import Image

import config
from live.ws_adapter import LiveSocket
from pipeline import orientation


def _jpeg(size=(64, 48)):
    """Nửa trên trắng, nửa dưới đen."""
    image = Image.new("L", size, 0)
    image.paste(255, (0, 0, size[0], size[1] // 2))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=95)
    return out.getvalue()


def _bright_side(jpeg):
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    sides = {"trên": gray[:h // 4], "dưới": gray[-h // 4:], "trái": gray[:, :w // 4], "phải": gray[:, -w // 4:]}
    return max(sides, key=lambda name: sides[name].mean())


@pytest.fixture
def seen(monkeypatch):
    """Thay model bằng xác suất đặt sẵn cho 4 chiều."""
    monkeypatch.setattr(config, "CAMERA_ROTATE", "auto")
    state = {"probs": [.97, .01, .01, .01]}
    monkeypatch.setattr(orientation, "estimate", lambda image: np.array(state["probs"], dtype=float))
    return state


@pytest.mark.parametrize("quarter,side", [(0, "trên"), (1, "phải"), (2, "dưới"), (3, "trái")])
def test_turn_photo_is_rotated_upright(seen, quarter, side):
    probs = [.01] * 4
    probs[quarter] = .97
    seen["probs"] = probs
    jpeg, degrees = orientation.Upright().turn_image(_jpeg())
    assert degrees == quarter * 90 and _bright_side(jpeg) == side


def test_one_odd_photo_does_not_flip_a_known_camera(seen):
    upright = orientation.Upright()
    seen["probs"] = [.01, .01, .97, .01]
    for _ in range(6):
        assert upright.turn_image(_jpeg())[1] == 180
    seen["probs"] = [.5, .05, .4, .05]  # cảnh khó: model lưỡng lự
    assert upright.turn_image(_jpeg())[1] == 180


def test_fixed_rotation_never_asks_the_model(monkeypatch):
    monkeypatch.setattr(config, "CAMERA_ROTATE", "180")
    monkeypatch.setattr(orientation, "estimate", lambda _: pytest.fail("đã khoá chiều"))
    jpeg, degrees = orientation.Upright().turn_image(_jpeg())
    assert degrees == 180 and _bright_side(jpeg) == "dưới"


def test_live_frames_are_rotated_before_the_runner_sees_them():
    async def run():
        async def send(_):
            pass

        ws = LiveSocket(send, send, upright=lambda jpeg: jpeg[::-1])
        ws.feed_frame(b"abc")
        return (await ws.receive())["bytes"]

    assert asyncio.run(run()).endswith(b"cba")
