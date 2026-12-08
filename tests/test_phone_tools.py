"""Hợp đồng tool làn D, kể cả hành động hiện dùng luật cục bộ."""

import pytest

from lanes import phone, phone_tools


@pytest.mark.parametrize("intent", phone.HANDLERS)
def test_tool_schema_covers_phone_actions(intent):
    tool = phone_tools.tool_for(intent)
    assert tool["type"] == "function"
    fn = tool["function"]
    assert fn["name"] == f"extract_{intent}"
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
        assert tool["function"]["name"] == "extract_nav_start"
        assert messages[0]["role"] == "system" and "extract_nav_start" in messages[0]["content"]
        assert messages[1] == phone.llm.user_message('"chỉ đường đi bộ về nhà"')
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


@pytest.mark.parametrize("said, heard, contact, want", [
    ("gọi út anh", "út anh", "anh Tâm", {}),
    ("gọi út anh", "út anh", "út", {}),
    ("gọi chị hoa", "chị hoa", "Chị Hoa", {"contact_name": "chị hoa"}),
    ("gọi chi hoa", "chi hoa", "Chị Hoa", {"contact_name": "chi hoa"}),
    ("gọi bà ngoại", "bà ngoại", "KHÔNG_CÓ", {phone.UNKNOWN_CONTACT: "bà ngoại"}),  # làn D nói "Danh bạ chưa có…"
    ("gọi bà ngoại", "mẹ", "mẹ", {}),
    ("gọi chị Ba", "chị Ba", "Chị Hoa", {"contact_name": "chị Ba"}),
    ("gọi chú Sơn", "chú Sơn", "chú Xơn", {}),
    ("gọi số của chị Hoa", "số của chị Hoa", "Chị Hoa", {"contact_name": "chị Hoa"}),
    ("gọi thuỷ", "thuỷ", "thủy", {}),
])
def test_contact_tool_checks_heard_and_book(monkeypatch, said, heard, contact, want):
    import asyncio

    groups = [("Chị Hoa", "chị Ba"), ("út",), ("anh Tâm",), ("mẹ",), ("chú Sơn",), ("chú Xơn",), ("thủy",), ("thụy",)]

    async def tool(messages, spec):
        return {"contact": contact, "contact_heard": heard}

    monkeypatch.setattr(phone.config, "LLM_EXTRACT_TOOLS", True)
    monkeypatch.setattr(phone.contacts, "cached_names", lambda: [n for group in groups for n in group])
    monkeypatch.setattr(phone.contacts, "cached_groups", lambda: groups, raising=False)
    monkeypatch.setattr(phone.llm, "complete_tool", tool)
    assert asyncio.run(phone.extract("contact_call", said)) == want


def test_unverified_contact_reprompts_before_scheduling(monkeypatch):
    import asyncio

    from pipeline import final_router
    from pipeline.intent_early import Decision

    async def tool(messages, spec):
        return {"contact": "Anh Tâm", "contact_heard": "út anh"}

    monkeypatch.setattr(phone.config, "LLM_EXTRACT_TOOLS", True)
    monkeypatch.setattr(phone.contacts, "cached_names", lambda: ["Anh Tâm"])
    monkeypatch.setattr(phone.llm, "complete_tool", tool)
    monkeypatch.setattr(final_router, "_call_blocker", lambda ctx: None)

    async def run():
        ctx = final_router.TurnContext("kinh-thu-tool", "t", None, asyncio.get_running_loop())
        decision = Decision("contact_call", backend="gemma", confidence=1.0, confidence_known=True)
        return await final_router._lane_d(ctx, decision, "gọi út anh")

    result = asyncio.run(run())
    assert result.cues == ["ask_contact_name"]
    assert result.reprompt == ["missing_slot"]
    assert not result.awaits_action
    assert phone.take_pending("kinh-thu-tool") == ("contact_call", "contact_name")


@pytest.mark.parametrize("intent, slot, hint", [
    ("ride_quote", "destination", "Bỏ điểm đón"),
    ("music_play", "song", "từ dẫn bài"),
])
def test_tool_field_guidance_keeps_legacy_prompt(intent, slot, hint):
    field = phone_tools.tool_for(intent)["function"]["parameters"]["properties"][slot]
    assert hint in field["description"]
    assert hint not in phone_tools.slot_description(slot)


@pytest.mark.parametrize("history, heard, contact, want", [
    # "gọi lại người đó" sau lượt đã gọi chị Hoa: tên lấy từ lịch sử, có căn cứ -> chạy.
    ([{"role": "assistant", "content": "contact_call: gọi chị Hoa → đã gọi chị Hoa"}], "chị Hoa", "Chị Hoa",
     {"contact_name": "chị Hoa"}),
    # Không có lịch sử: tên LLM tự bịa không có căn cứ -> hỏi lại.
    ([], "chị Hoa", "Chị Hoa", {}),
])
def test_contact_tool_resolves_reference_from_history(monkeypatch, history, heard, contact, want):
    import asyncio

    from pipeline import conversation

    groups = [("Chị Hoa",), ("anh Tâm",)]
    seen: list[str] = []

    async def tool(messages, spec):
        seen.append(messages[0]["content"])
        return {"contact": contact, "contact_heard": heard}

    monkeypatch.setattr(phone.config, "LLM_EXTRACT_TOOLS", True)
    monkeypatch.setattr(phone.contacts, "cached_names", lambda: [n for g in groups for n in g])
    monkeypatch.setattr(phone.contacts, "cached_groups", lambda: groups, raising=False)
    monkeypatch.setattr(phone.llm, "complete_tool", tool)
    token = conversation.extraction_history.set(tuple(history))
    try:
        assert asyncio.run(phone.extract("contact_call", "gọi lại người đó")) == want
    finally:
        conversation.extraction_history.reset(token)
    assert ("Lịch sử" in seen[0]) == bool(history)
