"""Sửa tham số làn D sau khi LLM trích (08/12): từ đệm dính vào tên/lời nhắn + ranh giới tên theo danh bạ AB.

Ca lấy từ lỗi thật của Gemini 3.1 Flash-Lite trên 102 câu gold (docs/2026-12-08-ban-giao.md).
"""

import asyncio

import pytest

from lanes import phone
from services import contacts

BOOK = ["Mẹ", "má", "Em Mai", "Chị Hoa", "Út", "Cậu", "Tâm", "Long"]


@pytest.mark.parametrize("got, want", [
    ({"contact_name": "số tâm"}, {"contact_name": "tâm"}),
    ({"contact_name": "số của long"}, {"contact_name": "long"}),
    ({"contact_name": "số điện thoại của long"}, {"contact_name": "long"}),
    ({"contact_name": "số"}, {"contact_name": "số"}),  # chỉ còn "số": giữ, để AB/hỏi lại xử lý
])
def test_strip_number_prefix_from_name(got, want):
    assert phone.repair("contact_call", got, None) == want


@pytest.mark.parametrize("body, want", [
    ("lời nhắn nhé", None),
    ("tin nhắn", None),
    ("nhé", None),
    ("mai em trả sách nhé", "mai em trả sách nhé"),
])
def test_filler_only_message_becomes_empty(body, want):
    out = phone.repair("message_send", {"contact_name": "em út", "text": body}, None)
    assert out.get("text") == want


@pytest.mark.parametrize("got, want", [
    # tên LLM cắt ngắn: "em" + "mai ..." -> "em mai" có trong danh bạ
    ({"contact_name": "em", "text": "mai nhớ mang chìa khóa nhé"},
     {"contact_name": "em mai", "text": "nhớ mang chìa khóa nhé"}),
    # tên LLM kéo dài: "chị hoa mai" không có, "chị hoa" có -> "mai" về lời nhắn
    ({"contact_name": "chị hoa mai", "text": "em trả sách nhé"},
     {"contact_name": "chị hoa", "text": "mai em trả sách nhé"}),
    ({"contact_name": "út anh", "text": "về trễ nghen"}, {"contact_name": "út", "text": "anh về trễ nghen"}),
    ({"contact_name": "cậu cháu", "text": "chờ ngoài ngõ"}, {"contact_name": "cậu", "text": "cháu chờ ngoài ngõ"}),
    # đã đúng thì giữ nguyên; khớp bỏ dấu như AB
    ({"contact_name": "mẹ", "text": "con về muộn"}, {"contact_name": "mẹ", "text": "con về muộn"}),
    ({"contact_name": "chi hoa mai", "text": "em tra sach"}, {"contact_name": "chi hoa", "text": "mai em tra sach"}),
    # không ai khớp -> giữ nguyên (AB báo không tìm thấy / hỏi lại như cũ)
    ({"contact_name": "bác sĩ", "text": "tôi đau đầu"}, {"contact_name": "bác sĩ", "text": "tôi đau đầu"}),
])
def test_message_name_boundary_follows_contacts(got, want):
    assert phone.repair("message_send", got, BOOK) == want


def test_borrowing_from_text_needs_exact_accents():
    # "vợ tối" bỏ dấu = "vợ tôi" (có trong danh bạ) nhưng "tối" là lời nhắn: không được mượn khi sai dấu.
    got = {"contact_name": "vợ", "text": "tối anh đón con"}
    assert phone.repair("message_send", dict(got), ["vợ", "vợ tôi"]) == got
    assert phone.repair("message_send", {"contact_name": "vợ", "text": "tôi nhớ em"}, ["vợ", "vợ tôi"]) == {
        "contact_name": "vợ tôi", "text": "nhớ em"}


@pytest.mark.parametrize("name, want", [
    ("dì à nhầm cho cậu", "cậu"),
    ("mẹ à không chị", "chị"),
    ("mẹ ờ quên cho bố", "bố"),
])
def test_self_correction_keeps_last_name(name, want):
    assert phone.repair("contact_call", {"contact_name": name}, None) == {"contact_name": want}


def test_call_name_shrinks_to_contact_and_drops_tail():
    assert phone.repair("contact_call", {"contact_name": "út anh"}, BOOK) == {"contact_name": "út"}
    assert phone.repair("contact_call", {"contact_name": "em"}, BOOK) == {"contact_name": "em"}  # không có lời nhắn để mượn


def test_no_contacts_keeps_llm_boundary():
    got = {"contact_name": "chị hoa mai", "text": "em trả sách nhé"}
    assert phone.repair("message_send", dict(got), None) == got
    assert phone.repair("message_send", dict(got), []) == got


def test_other_intents_untouched():
    assert phone.repair("music_play", {"song": "nhạc cách mạng"}, BOOK) == {"song": "nhạc cách mạng"}


def test_contacts_cache_and_failure(monkeypatch):
    calls = []

    def fake(timeout=1.0):
        calls.append(1)
        return [{"display_name": "Mẹ", "aliases": ["má"]}]

    monkeypatch.setattr(contacts.config, "VISIONCARE_HOST_URL", "http://ab.test")
    monkeypatch.setattr(contacts, "_set_hotwords", lambda names: None)
    monkeypatch.setattr(contacts.visioncare_client, "contacts", fake)
    contacts.reset()
    assert asyncio.run(contacts.names("g1")) == ["Mẹ", "má"]
    assert asyncio.run(contacts.names("g1")) == ["Mẹ", "má"]
    assert len(calls) == 1  # lần hai lấy từ cache

    def boom(timeout=1.0):
        raise RuntimeError("AB chưa có endpoint")

    monkeypatch.setattr(contacts.visioncare_client, "contacts", boom)
    contacts.reset()
    assert asyncio.run(contacts.names("g2")) is None  # lỗi: không sửa theo danh bạ, không chặn lượt
