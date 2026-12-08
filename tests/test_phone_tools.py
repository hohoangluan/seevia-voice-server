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


@pytest.mark.parametrize("tool_enabled, tool_reply, expected, calls", [
    (True, {"destination": "Chợ Rẫy"}, {"destination": "Chợ Rẫy"}, ["tool"]),
    (True, None, {"destination": "nhà"}, ["tool", "json"]),
    (True, {"destination": ["Chợ Rẫy"]}, {"destination": "nhà"}, ["tool", "json"]),
    (False, None, {"destination": "nhà"}, ["json"]),
])
def test_extract_tools_and_json_fallback(monkeypatch, tool_enabled, tool_reply, expected, calls):
    import asyncio

    seen = []

    async def complete_tool(messages, tool):
        seen.append("tool")
        assert tool["function"]["name"] == "nav_start"
        return tool_reply

    async def generate_json(prompt, schema):
        seen.append("json")
        assert schema["required"] == ["destination"]
        return {"destination": "nhà"}

    monkeypatch.setattr(phone.config, "LLM_EXTRACT_TOOLS", tool_enabled)
    monkeypatch.setattr(phone.llm, "complete_tool", complete_tool)
    monkeypatch.setattr(phone.llm, "generate_json", generate_json)
    assert asyncio.run(phone.extract("nav_start", "chỉ đường đi bộ về nhà")) == expected
    assert seen == calls


@pytest.mark.parametrize("book", [None, ["Chị Hoa"]])
def test_extract_uses_only_instant_book_for_tool(monkeypatch, book):
    import asyncio

    async def run():
        waiting = asyncio.Event()

        async def refresh():
            await waiting.wait()

        async def complete_tool(messages, tool):
            props = tool["function"]["parameters"]["properties"]
            assert props["contact"].get("enum") == (["Chị Hoa", "KHÔNG_CÓ"] if book else None)
            return {"contact": "Chị Hoa", "contact_heard": "chị Hoa"}

        monkeypatch.setattr(phone.config, "LLM_EXTRACT_TOOLS", True)
        monkeypatch.setattr(phone.contacts, "cached_names", lambda: book)
        monkeypatch.setattr(phone.contacts, "names", refresh)
        monkeypatch.setattr(phone.llm, "complete_tool", complete_tool)
        assert await asyncio.wait_for(phone.extract("contact_call", "gọi chị Hoa"), 0.1) == {"contact_name": "chị Hoa"}

    asyncio.run(run())
