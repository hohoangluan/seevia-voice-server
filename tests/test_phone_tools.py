"""Hợp đồng tool làn D, kể cả hành động hiện dùng luật cục bộ."""

import pytest

from lanes import phone, phone_tools


@pytest.mark.parametrize("intent", phone.HANDLERS)
def test_tool_schema_covers_phone_actions(intent):
    tool = phone_tools.tool_for(intent)
    assert tool["type"] == "function"
    fn = tool["function"]
    assert fn["name"] == intent
    schema = fn["parameters"]
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    assert set(schema["required"]) <= props.keys()
    assert all(p["type"] in {"string", "boolean", "integer"} for p in props.values())
    if intent == "emergency_call":
        assert props == {}


@pytest.mark.parametrize("intent", ["contact_call", "message_send"])
def test_contact_enum_only_with_cached_book(intent):
    tool = phone_tools.tool_for(intent, ["Chị Hoa", "chị Ba", "chị Ba"])
    props = tool["function"]["parameters"]["properties"]
    assert props["contact"]["enum"] == ["Chị Hoa", "chị Ba", "KHÔNG_CÓ"]
    assert props["contact_heard"]["type"] == "string"
    assert {"contact", "contact_heard"} <= set(tool["function"]["parameters"]["required"])
    assert "enum" not in phone_tools.tool_for(intent, [])["function"]["parameters"]["properties"]["contact"]


def test_other_tools_skip_contact_book():
    assert phone_tools.tool_for("nav_start", ["Chị Hoa"]) == phone_tools.tool_for("nav_start")
    assert phone_tools.extraction_slots("message_send") == ("contact_name", "text")
    assert phone_tools.extraction_slots("music_volume") == ()
