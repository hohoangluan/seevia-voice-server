"""Lệnh tiếng Việt cho tìm đồ, không gọi dịch vụ nhận dạng hay dò vật thật."""

import asyncio
import unicodedata

import pytest

from lanes import find_live
from live.find_target import generic_request, is_object_request, target_name
from models.clef import ClefResult
from pipeline import intent_early


@pytest.mark.parametrize(("text", "label"), [
    ("Kiếm hộ em chiếc điện thoại di động với ạ", "cell phone"),
    ("Tôi muốn tìm mắt kính", "eyeglasses"),
    ("Bạn có thể tìm chùm chìa khoá giúp tôi được không?", "keyring with keys"),
    ("Làm ơn tìm dùm mình cái bóp tiền với ạ.", "wallet"),
    ("Cái điều khiển ti vi của tôi đâu rồi?", "remote control"),
    ("Kính ơi, tìm cái remote", "remote control"),
    ("Tôi để cái ví ở đâu rồi nhỉ?", "wallet"),
    ("Chìa khóa của tôi đang ở đâu rồi?", "key"),
    ("Kiếm giúp mình cái balo với", "backpack"),
    ("Chiếc ba lô của em nằm ở đâu?", "backpack"),
    ("Tìm kiếm cây dù", "umbrella"),
    ("Tìm một cây bút chì", "pencil"),
    ("Máy tính xách tay của tôi ở chỗ nào?", "laptop"),
    ("Tìm cái tai nghe nhét tai", "earbuds"),
    ("Tìm cái cáp sạc", "charging cable"),
    ("Tìm giúp tôi chuột máy tính", "computer mouse"),
    ("Tìm cuốn sách", "book"),
    ("Cái lược nằm hướng nào?", "comb"),
    ("Tìm ví tiền ở mô?", "wallet"),
    ("Hướng tới cái thắt lưng", "belt"),
    ("Báo chỗ để đôi giày", "pair of shoes"),
    ("Chai nước suối để ở đâu?", "water bottle"),
])
def test_direct_find_needs_no_translation(monkeypatch, text, label):
    async def unexpected(*args, **kwargs):
        pytest.fail("Tên đã biết không cần dịch qua LLM.")

    monkeypatch.setattr(find_live.llm, "complete", unexpected)
    for command in (text, unicodedata.normalize("NFD", text.upper())):
        assert intent_early.keyword_rule(command) == ("find", "read")
        assert asyncio.run(find_live.target_prompt(command)) == label


@pytest.mark.parametrize("text", ["Tìm cái này", "Tìm giúp tôi một chiếc", "Kiếm giúp mình với ạ",
                                  "Tìm đồ", "Tìm một món đồ", "Tìm vật gì đó", "Tìm vật đó"])
def test_missing_target_asks_again(text):
    assert target_name(text) == ""
    assert not generic_request(text)
    assert asyncio.run(find_live.target_prompt(text)) is None


@pytest.mark.parametrize("text", ["Kiếm cho em một chiếc ghế nha", "Tìm giúp mình một cái cốc với ạ"])
def test_any_object_is_sufficient(text):
    assert generic_request(text)
    assert is_object_request(text)


@pytest.mark.parametrize(("text", "description"), [
    ("Kiếm cho em một cái ghế màu xanh lá cây với ạ", "ghế màu xanh lá cây"),
    ("Tìm hộ tôi cái cốc trên bàn nhé", "cốc trên bàn"),
    ("Cái ly của mẹ ở đâu?", "ly của mẹ"),
    ("Tìm con chuột", "chuột"),
    ("Tìm chiếc điện thoại màu hồng", "điện thoại màu hồng"),
    ("Tìm cái cốc và chiếc ly", "cốc và chiếc ly"),
])
def test_qualifiers_never_disappear_into_general_label(text, description):
    assert target_name(text) == description
    assert description not in find_live._NAMES
    assert not generic_request(text)


@pytest.mark.parametrize("text", [
    "Tôi muốn tìm chiếc ghế của tôi", "Chiếc cốc của em ở đâu?", "Cái ly ở đâu?",
])
def test_no_arbitrary_choice_for_owned_or_misplaced_items(text):
    assert is_object_request(text)
    assert not generic_request(text)


@pytest.mark.parametrize("text", [
    "Điện thoại", "Tìm đường đến bệnh viện", "Gọi điện thoại cho tôi", "Tôi đang ở đâu?",
    "Kiếm tiền thế nào?", "Tìm bài hát", "Đọc giúp tôi cái ví", "Nhắn cho mẹ tìm giúp cái ví",
    "Tìm thông tin về điện thoại", "Tìm kiếm trên mạng về cái ghế", "Đừng tìm hộ tôi cái ghế",
    "Không tìm cái ví nữa", "Bạn có thể tìm kiếm thông tin về chìa khóa không?",
    "Hướng tới bệnh viện", "Báo chỗ để xe", "Tôi đang đi hướng nào?",
])
def test_not_a_camera_request(text):
    assert not is_object_request(text)
    assert intent_early.keyword_rule(text) != ("find", "read")


@pytest.mark.parametrize("classifier_intent", [None, "chat", "ask"])
@pytest.mark.parametrize("text", ["Kiếm ly nhé", "Chìa khóa của mình ở đâu?", "Kiếm cái ly màu xanh"])
def test_final_intent_for_concrete_visual_requests(monkeypatch, classifier_intent, text):
    async def classify(*args):
        return ClefResult(classifier_intent, 0.99, source="gemma") if classifier_intent else None

    monkeypatch.setattr(intent_early.classifier, "classify", classify)
    result = asyncio.run(intent_early.EarlyIntent().decide(text))
    assert result.intent == "find"
