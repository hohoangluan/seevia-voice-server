"""17/12: nhiều ảnh 0x01 trong một lượt -> giữ ảnh mới nhất nếu đủ nét, không thì ảnh nét hơn hẳn."""
import cv2
import numpy as np
import pytest

import config
from pipeline import image_quality
from pipeline.image_buffer import ImageBuffer

DEV, TURN = "kinh-anh", "t1"


def _jpeg(blur: int = 0, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((768, 1024), np.uint8)
    for _ in range(60):  # cảnh nhiều cạnh: chữ nhật và đường kẻ
        x, y = rng.integers(0, 1000), rng.integers(0, 740)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 80, int(y) + 40), int(rng.integers(60, 255)), 2)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


@pytest.fixture
def scores(monkeypatch):
    table: dict[bytes, float] = {}
    monkeypatch.setattr(image_quality, "jpeg_sharpness", lambda jpeg: table[jpeg])
    monkeypatch.setattr(config, "TURN_IMAGE_SHARP_OK", 150)
    monkeypatch.setattr(config, "TURN_IMAGE_SHARPER", 1.25)
    return table


def _turn(scores, *values):
    buf = ImageBuffer()
    for i, value in enumerate(values):
        jpeg = f"anh-{i}".encode()
        scores[jpeg] = value
        buf.put(DEV, TURN, jpeg)
    return buf


def test_blurred_image_scores_lower():
    assert image_quality.jpeg_sharpness(_jpeg(blur=4)) < image_quality.jpeg_sharpness(_jpeg()) / 2
    assert image_quality.jpeg_sharpness(b"khong-phai-jpeg") == -1.0


def test_single_image_is_returned_without_scoring(scores):
    buf = ImageBuffer()
    entry = buf.put(DEV, TURN, b"mot-anh")  # không có trong bảng: chấm là KeyError
    assert buf.get(DEV, TURN) is entry


def test_sharp_latest_image_is_kept(scores):
    assert _turn(scores, 400, 200).get(DEV, TURN).jpeg == b"anh-1"


def test_blurry_latest_image_falls_back_to_much_sharper_one(scores):
    assert _turn(scores, 300, 40, 30).get(DEV, TURN).jpeg == b"anh-0"


def test_slightly_sharper_older_image_does_not_replace_latest(scores):
    assert _turn(scores, 45, 40).get(DEV, TURN).jpeg == b"anh-1"


def test_keeps_only_newest_images(scores, monkeypatch):
    monkeypatch.setattr(config, "TURN_IMAGE_MAX", 2)
    buf = _turn(scores, 400, 60, 20)
    assert buf.count(DEV, TURN) == 2 and buf.get(DEV, TURN).jpeg == b"anh-1"


def test_new_image_invalidates_cached_choice(scores):
    buf = _turn(scores, 300, 30)
    assert buf.get(DEV, TURN).jpeg == b"anh-0"
    scores[b"anh-moi"] = 200
    buf.put(DEV, TURN, b"anh-moi")
    assert buf.get(DEV, TURN).jpeg == b"anh-moi"


def test_real_scores_pick_the_sharp_frame():
    buf = ImageBuffer()
    sharp, blurry = _jpeg(seed=1), _jpeg(blur=5, seed=1)
    buf.put(DEV, TURN, sharp)
    buf.put(DEV, TURN, blurry)
    assert buf.get(DEV, TURN).jpeg == sharp
