"""Nhánh LLM phụ (Gemini qua 9router/AI Studio): chọn theo mục đích (LLM_ROUTE) + dự phòng khi Gemma hỏng."""

import asyncio
import json

import httpx
import pytest

from models.llm import client
from services import usage

GEMMA = "https://llm.uit.edu.vn/gemma/v1"
ALT = "http://localhost:20128/v1"
ALT_MODEL = "ag/gemini-3.5-flash-lite"
CF_MODEL = "@cf/google/gemma-4-26b-a4b-it"


@pytest.fixture(autouse=True)
def vllm_primary(monkeypatch):
    """Nhánh chính mặc định là Gemma vLLM (`.env` thật có thể đặt LLM_PROVIDER=cloudflare)."""
    for key, val in (("LLM_STRUCTURED", True), ("LLM_LOGPROBS", True), ("LLM_SCHEMA", True), ("LLM_TOOLS", False),
                     ("LLM_PREWARM", True), ("LLM_PROBE_URL", ""), ("LLM_MODEL", "gemma-4-26b")):
        monkeypatch.setattr(client.config, key, val)


@pytest.fixture
def cf(monkeypatch):
    """Nhánh chính = Gemma 4 trên Cloudflare Workers AI."""
    for key, val in (("LLM_STRUCTURED", False), ("LLM_LOGPROBS", False), ("LLM_TOOLS", True), ("LLM_PREWARM", False),
                     ("LLM_MODEL", CF_MODEL)):
        monkeypatch.setattr(client.config, key, val)


@pytest.fixture
def calls(monkeypatch):
    got: list[dict] = []
    monkeypatch.setattr(usage, "emit", lambda etype, **f: got.append({"type": etype, **f}) or "e")
    return got


@pytest.fixture
def alt(monkeypatch):
    """Bật nhánh phụ (mặc định route rỗng, dự phòng bật)."""
    monkeypatch.setattr(client, "_alt_order", [ALT])
    monkeypatch.setattr(client.config, "LLM_ALT_MODEL", ALT_MODEL)
    monkeypatch.setattr(client.config, "LLM_ROUTE", "")
    monkeypatch.setattr(client.config, "LLM_FALLBACK", True)
    monkeypatch.setattr(client.config, "LLM_FALLBACK_PURPOSES", ("answer", "ocr", "extract", "other"))
    monkeypatch.setattr(client.config, "LLM_ALT_LOGPROBS", False)
    monkeypatch.setattr(client.config, "LLM_ALT_SCHEMA", False)


def _mock(monkeypatch, handler):
    """Một handler cho cả hai nhánh; phân biệt theo host của request."""
    fake = type("F", (), {"get": lambda self: httpx.AsyncClient(transport=httpx.MockTransport(handler))})()
    monkeypatch.setattr(client, "_client", fake)
    monkeypatch.setattr(client, "_alt_client", fake)
    monkeypatch.setattr(client, "_order", [GEMMA])


def _sse(*objs) -> bytes:
    return b"".join(b"data: " + json.dumps(o).encode() + b"\n\n" for o in objs) + b"data: [DONE]\n\n"


def _is_alt(req) -> bool:
    return req.url.host == "localhost"


def _names(plan) -> list[str]:
    return [b.name for b in plan]


@pytest.mark.parametrize("complete", [False, True])
def test_first_answer_output_records_only_one_timing_event(monkeypatch, alt, complete):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt")
    events = []
    monkeypatch.setattr(client.turn_audit, "event_current", lambda kind, **data: events.append((kind, data)))

    def handler(req):
        if complete:
            return httpx.Response(200, json={"choices": [{"message": {"content": "Xin chào."}}]})
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"content": "Xin "}}]},
            {"choices": [{"delta": {"content": "chào."}}]},
        ))

    _mock(monkeypatch, handler)

    async def collect():
        return "".join([chunk async for chunk in client.stream_chat(
            [client.user_message("chào")], complete_gemini=complete,
        )]).strip()

    assert asyncio.run(collect()) == "Xin chào."
    assert events == [("llm_first_output", {"streaming": not complete})]


# ---- Task 1: kế hoạch, body, complete_raw, generate_choice ----------------------------------

def test_alt_off_keeps_gemma_only(monkeypatch):
    monkeypatch.setattr(client, "_alt_order", [])
    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt")
    assert _names(client._plan("answer")) == ["primary"]
    assert _names(client._plan("ocr")) == ["primary"]


def test_plan_route_and_fallback(monkeypatch, alt):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt, money=bogus")
    assert _names(client._plan("answer")) == ["alt", "primary"]
    assert _names(client._plan("classify")) == ["primary"]   # ngoài LLM_FALLBACK_PURPOSES
    assert _names(client._plan("money")) == ["primary"]      # giá trị route lạ bị bỏ qua
    assert _names(client._plan("ocr")) == ["primary", "alt"]
    monkeypatch.setattr(client.config, "LLM_FALLBACK", False)
    assert _names(client._plan("ocr")) == ["primary"]
    assert _names(client._plan("answer")) == ["alt"]


def test_alt_body_drops_vllm_keys(monkeypatch, alt):
    _, branch = client._branches()
    extra = {"logprobs": True, "top_logprobs": 1, "structured_outputs": {"choice": ["a"]},
             "response_format": {"type": "json_schema"}}
    body = client._body_for(branch, [client.user_message("hi")], 10, False, **extra)
    assert body["model"] == ALT_MODEL
    for key in ("chat_template_kwargs", "structured_outputs", "logprobs", "top_logprobs", "response_format"):
        assert key not in body
    monkeypatch.setattr(client.config, "LLM_ALT_LOGPROBS", True)
    monkeypatch.setattr(client.config, "LLM_ALT_SCHEMA", True)
    body = client._body_for(branch, [client.user_message("hi")], 10, True, **extra)
    assert body["logprobs"] is True and body["top_logprobs"] == 1
    assert body["response_format"] == {"type": "json_schema"}
    assert "structured_outputs" not in body
    assert body["stream_options"] == {"include_usage": True}


def test_alt_body_service_tier(monkeypatch, alt):
    """`LLM_ALT_SERVICE_TIER` chỉ vào body nhánh phụ (9router cx/ priority: ~1,6 -> ~1,1 s); rỗng = không gửi."""
    primary, branch = client._branches()
    msgs = [client.user_message("hi")]
    monkeypatch.setattr(client.config, "LLM_ALT_SERVICE_TIER", "priority")
    assert client._body_for(branch, msgs, 10, False)["service_tier"] == "priority"
    assert "service_tier" not in client._body_for(primary, msgs, 10, False)
    monkeypatch.setattr(client.config, "LLM_ALT_SERVICE_TIER", "")
    assert "service_tier" not in client._body_for(branch, msgs, 10, False)


def test_primary_body_unchanged(alt):
    primary, _ = client._branches()
    msgs = [client.user_message("hi")]
    assert client._body_for(primary, msgs, 10, False, logprobs=True) == client._body(msgs, 10, False, logprobs=True)


def test_complete_falls_back_on_429(monkeypatch, alt, calls):
    seen = []

    def handler(req):
        seen.append(req.url.host)
        if not _is_alt(req):
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "xin chào"}}],
                                         "usage": {"prompt_tokens": 2010, "completion_tokens": 3}})

    _mock(monkeypatch, handler)
    assert asyncio.run(client.complete([client.user_message("chào")], max_tokens=5)) == "xin chào"
    assert seen == ["llm.uit.edu.vn", "localhost"]
    assert [(c["provider"], c["status"]) for c in calls] == [("uit", "error"), ("9router", "ok")]
    assert calls[1]["model"] == ALT_MODEL
    assert calls[0]["model"] == client.config.LLM_MODEL


def test_classify_429_not_rerouted(monkeypatch, alt, calls):
    seen = []

    def handler(req):
        seen.append(req.url.host)
        return httpx.Response(429)

    _mock(monkeypatch, handler)
    with pytest.raises(client.LLMError):
        asyncio.run(client.generate_choice("phân loại", ["ocr", "chat"]))
    assert seen == ["llm.uit.edu.vn"]


def test_choice_on_alt_normalizes(monkeypatch, alt, calls):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "classify=alt")
    reply = {"text": '"OCR."'}

    def handler(req):
        assert _is_alt(req)
        assert "structured_outputs" not in json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply["text"]}}]})

    _mock(monkeypatch, handler)
    assert asyncio.run(client.generate_choice("phân loại", ["ocr", "chat"])) == ("ocr", None)
    reply["text"] = "xin chào"
    with pytest.raises(client.LLMError):
        asyncio.run(client.generate_choice("phân loại", ["ocr", "chat"]))


def test_normalize_label():
    assert client._normalize_label(" 'Money' ", ["money", "ocr"]) == "money"
    assert client._normalize_label("ocr hoặc money", ["money", "ocr"]) is None
    assert client._normalize_label("music/play", ["music/play", "music"]) == "music/play"
    # Chỉ khớp nguyên văn: câu có nhãn bên trong (kể cả phủ định) không được đoán thành nhãn đó
    assert client._normalize_label("no web", ["web", "no_web"]) == "no_web"
    assert client._normalize_label("no-web.", ["web", "no_web"]) == "no_web"
    assert client._normalize_label("không phải ocr", ["money", "ocr"]) is None
    assert client._normalize_label("nhãn: ocr", ["money", "ocr"]) is None


# ---- Task 2: stream_chat ---------------------------------------------------------------------

def _collect(**kw):
    async def main():
        return "".join([p async for p in client.stream_chat([client.user_message("chào")], **kw)])
    return asyncio.run(main())


def _chunk(text):
    return {"choices": [{"delta": {"content": text}}]}


def test_stream_falls_back_before_first_chunk(monkeypatch, alt, calls):
    def handler(req):
        if not _is_alt(req):
            return httpx.Response(503)
        return httpx.Response(200, content=_sse(_chunk("từ Gemini"),
                                                 {"choices": [], "usage": {"prompt_tokens": 2010, "completion_tokens": 4}}),
                              headers={"content-type": "text/event-stream"})

    _mock(monkeypatch, handler)
    assert _collect() == "từ Gemini"
    assert [(c["provider"], c["status"]) for c in calls] == [("uit", "error"), ("9router", "ok")]
    assert calls[1]["model"] == ALT_MODEL
    assert calls[1]["in_tokens"] == 2010


def test_stream_no_fallback_after_first_chunk(monkeypatch, alt, calls):
    seen = []

    class ABroken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: " + json.dumps(_chunk("nửa câu ")).encode() + b"\n\n"
            raise httpx.ReadError("đứt")

    def handler(req):
        seen.append(req.url.host)
        return httpx.Response(200, stream=ABroken(), headers={"content-type": "text/event-stream"})

    _mock(monkeypatch, handler)
    got = []

    async def main():
        async for p in client.stream_chat([client.user_message("chào")]):
            got.append(p)

    with pytest.raises(client.LLMError):
        asyncio.run(main())
    assert got == ["nửa câu "]
    assert seen == ["llm.uit.edu.vn"]


def test_stream_route_answer_alt(monkeypatch, alt, calls):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt")
    seen = []

    def handler(req):
        seen.append(req.url.host)
        body = json.loads(req.content)
        assert "chat_template_kwargs" not in body
        assert body["model"] == ALT_MODEL
        return httpx.Response(200, content=_sse(_chunk("ok")), headers={"content-type": "text/event-stream"})

    _mock(monkeypatch, handler)
    assert _collect() == "ok"
    assert seen == ["localhost"]


def test_lane_a_reads_complete_answer_when_gemini_sse_drops_words(monkeypatch, alt):
    from lanes import general
    from pipeline import tts

    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt")
    # 9router, lượt a135625-everest-follow (09/12). Chỉ giữ các trường SSE cần để phát lại.
    recorded = _sse(
        {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
        _chunk("Độ"),
        _chunk(" mét."),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 2744, "completion_tokens": 22, "total_tokens": 2766}},
    )

    def handler(req):
        if json.loads(req.content)["stream"]:
            return httpx.Response(200, content=recorded, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{
            "message": {"content": "Đỉnh Everest cao tám nghìn tám trăm bốn mươi tám mét."},
            "finish_reason": "stop",
        }]})

    _mock(monkeypatch, handler)

    async def collect():
        history = [{"role": "assistant", "content": "Everest là đỉnh núi cao nhất thế giới."}]
        return [piece async for piece in general.answer("chat", "Cao bao nhiêu mét?", history=history)]

    sentences = tts._sentences(asyncio.run(collect()))
    assert " ".join(sentences) == "Đỉnh Everest cao tám nghìn tám trăm bốn mươi tám mét."


def test_stream_both_fail(monkeypatch, alt, calls):
    _mock(monkeypatch, lambda req: httpx.Response(503))
    with pytest.raises(client.LLMError) as info:
        _collect()
    assert "primary" in str(info.value)
    assert "alt" in str(info.value)
    assert [c["status"] for c in calls] == ["error", "error"]


def test_stream_cancel_closes_branch_immediately(monkeypatch, alt, calls):
    """Speculation sai làn bỏ stream: nhánh con đóng NGAY (httpx đóng, llm_call `cancelled` ghi trước khi aclose trả về)."""
    def handler(req):
        return httpx.Response(200, content=_sse(*[_chunk("chữ ")] * 5), headers={"content-type": "text/event-stream"})

    _mock(monkeypatch, handler)

    async def main():
        stream = client.stream_chat([client.user_message("chào")])
        await stream.__anext__()
        await stream.aclose()
        return [c["status"] for c in calls]

    assert asyncio.run(main()) == ["cancelled"]


# ---- Task 3: prewarm -------------------------------------------------------------------------

def test_prewarm_skips_alt_route(monkeypatch, alt, calls):
    seen = []

    def handler(req):
        seen.append(req.url.host)
        return httpx.Response(200, json={"choices": [{"message": {"content": "o"}}]})

    _mock(monkeypatch, handler)
    asyncio.run(client.prewarm([client.user_message("ok")]))
    assert seen == ["llm.uit.edu.vn"]
    monkeypatch.setattr(client.config, "LLM_ROUTE", "prewarm=alt")
    seen.clear()
    asyncio.run(client.prewarm([client.user_message("ok")]))
    assert seen == []


def test_prewarm_never_falls_back_to_alt(monkeypatch, alt, calls):
    monkeypatch.setattr(client.config, "LLM_FALLBACK_PURPOSES", ("answer", "prewarm"))
    seen = []

    def handler(req):
        seen.append(req.url.host)
        return httpx.Response(503)

    _mock(monkeypatch, handler)
    asyncio.run(client.prewarm([client.user_message("ok")]))
    assert seen == ["llm.uit.edu.vn"]


def test_money_routes_to_alt_without_logprobs(monkeypatch, alt):
    """Từ 27/11 đọc tiền trên nhánh phụ dùng độ chắc tự chấm (read_money.ALT_TAIL), không cần logprobs."""
    monkeypatch.setattr(client.config, "LLM_ROUTE", "money=alt")
    assert _names(client._plan("money")) == ["alt"]
    monkeypatch.setattr(client.config, "LLM_ALT_LOGPROBS", True)
    assert _names(client._plan("money")) == ["alt"]


def test_alt_choice_becomes_instruction(alt):
    """Nhánh phụ không ép tập nhãn: tập nhãn thành câu dặn ở cuối tin user, đủ token cho nhãn dài."""
    _, branch = client._branches()
    body = client._body_for(branch, [client.user_message("Phân loại. Trả nhãn.")], 8, False,
                            structured_outputs={"choice": ["ocr", "message_send"]})
    text = body["messages"][-1]["content"]
    assert text.startswith("Phân loại. Trả nhãn.\nChỉ trả đúng tên MỘT nhãn trong: ocr, message_send.")
    assert body["max_tokens"] == client._ALT_TAIL_MIN_TOKENS
    img = client.user_message("Đọc tiền.", b"\xff\xd8jpeg")
    body = client._body_for(branch, [img], 12, False, alt_tail=" | ĐUÔI", structured_outputs={"choice": ["a"]})
    parts = body["messages"][-1]["content"]
    assert parts[0]["type"] == "image_url" and parts[-1]["text"] == "Đọc tiền. | ĐUÔI"
    assert img["content"][-1]["text"] == "Đọc tiền."  # không sửa message gốc


def test_primary_ignores_alt_tail(alt):
    primary, _ = client._branches()
    msgs = [client.user_message("hi")]
    body = client._body_for(primary, msgs, 10, False, alt_tail=" | x", structured_outputs={"choice": ["a"]})
    assert body == client._body(msgs, 10, False, structured_outputs={"choice": ["a"]})
    assert "alt_tail" not in body


# ---- 08/12: bỏ Gemma — LLM_ROUTE=*=alt cho mọi mục đích ---------------------------------------

def test_wildcard_routes_every_purpose_to_alt(monkeypatch, alt):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=alt")
    monkeypatch.setattr(client.config, "LLM_FALLBACK", False)
    for purpose in ("answer", "ocr", "money", "extract", "classify", "stt_pick", "other"):
        assert _names(client._plan(purpose)) == ["alt"], purpose
    # Khoá riêng vẫn thắng khoá chung.
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=alt, ocr=primary")
    assert _names(client._plan("ocr")) == ["primary"]
    assert _names(client._plan("answer")) == ["alt"]


def test_wildcard_alt_skips_prewarm(monkeypatch, alt, calls):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=alt")
    seen = []
    _mock(monkeypatch, lambda req: seen.append(req.url.host) or httpx.Response(200, json={"choices": [{}]}))
    asyncio.run(client.prewarm([client.user_message("ok")]))
    assert seen == []


def test_gemma_off_warm_probes_alt_only(monkeypatch, alt):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=alt")
    monkeypatch.setattr(client.config, "LLM_FALLBACK", False)
    assert client.gemma_off()
    seen = []

    def handler(req):
        seen.append((req.url.host, req.url.path))
        return httpx.Response(200, json={"data": []})

    _mock(monkeypatch, handler)
    monkeypatch.setattr(client, "_ping_task", object())  # không tạo task giữ ấm trong test
    asyncio.run(client.warm())
    assert seen and all(host == "localhost" for host, _ in seen)


def test_gemma_on_when_fallback_or_partial_route(monkeypatch, alt):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=alt")
    monkeypatch.setattr(client.config, "LLM_FALLBACK", True)
    assert not client.gemma_off()
    monkeypatch.setattr(client.config, "LLM_FALLBACK", False)
    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt")
    assert not client.gemma_off()


def test_complete_tool_forces_one_alt_function(monkeypatch, alt, calls):
    from lanes.phone_tools import tool_for

    monkeypatch.setattr(client.config, "LLM_ROUTE", "extract=alt")
    tool = tool_for("nav_start")

    def handler(req):
        assert _is_alt(req)
        body = json.loads(req.content)
        assert body["stream"] is False
        assert body["tools"] == [tool]
        assert body["tool_choice"] == {"type": "function", "function": {"name": "extract_nav_start"}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{
            "type": "function",
            "function": {"name": "extract_nav_start", "arguments": '{"destination":"Chợ Rẫy"}'},
        }]}}]})

    _mock(monkeypatch, handler)
    assert asyncio.run(client.complete_tool([client.user_message("chỉ đường")], tool)) == {"destination": "Chợ Rẫy"}
    assert [(c["provider"], c["purpose"]) for c in calls] == [("9router", "extract")]


@pytest.mark.parametrize("status, choices", [
    (400, []),
    (200, []),
    (200, [{"message": {"content": "không có tool"}}]),
    (200, [{"message": {"tool_calls": [{"function": {"name": "music_play", "arguments": "{}"}}]}}]),
    (200, [{"message": {"tool_calls": [{"function": {"name": "extract_nav_start", "arguments": "{..."}}]}}]),
    (200, [{"message": {"tool_calls": [{"function": {"name": "extract_nav_start", "arguments": "[]"}}]}}]),
])
def test_complete_tool_unusable_reply_returns_none(monkeypatch, alt, calls, status, choices):
    from lanes.phone_tools import tool_for

    monkeypatch.setattr(client.config, "LLM_ROUTE", "extract=alt")
    seen = []

    def handler(req):
        seen.append(req.url.host)
        return httpx.Response(status, json={"choices": choices})

    _mock(monkeypatch, handler)
    assert asyncio.run(client.complete_tool([client.user_message("chỉ đường")], tool_for("nav_start"))) is None
    assert seen == ["localhost"]


def test_complete_tool_skips_primary_route(monkeypatch, alt):
    from lanes.phone_tools import tool_for

    def handler(req):
        pytest.fail("Không gửi tool sang primary hoặc alt dự phòng")

    _mock(monkeypatch, handler)
    assert asyncio.run(client.complete_tool([client.user_message("chỉ đường")], tool_for("nav_start"))) is None


# ---- Nhánh chính trên Cloudflare (LLM_PROVIDER=cloudflare) -----------------------------------

def test_cf_body_keeps_thinking_off_drops_vllm_choice(cf, alt):
    primary, _ = client._branches()
    extra = {"logprobs": True, "top_logprobs": 1, "structured_outputs": {"choice": ["ocr", "chat"]},
             "response_format": {"type": "json_schema"}}
    body = client._body_for(primary, [client.user_message("hi")], 4, False, alt_tail="ĐỘ CHẮC", **extra)
    assert body["model"] == CF_MODEL
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    for key in ("structured_outputs", "logprobs", "top_logprobs"):
        assert key not in body
    assert body["response_format"] == {"type": "json_schema"}
    text = body["messages"][-1]["content"]
    assert text.endswith(client._ALT_CHOICE_TAIL.format(labels="ocr, chat")) and "ĐỘ CHẮC" not in text
    assert body["max_tokens"] == client._ALT_TAIL_MIN_TOKENS


def test_cf_choice_normalizes_without_prob(monkeypatch, cf, alt):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=primary")

    def handler(req):
        assert not _is_alt(req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Chat."}}]})

    _mock(monkeypatch, handler)
    assert asyncio.run(client.generate_choice("phân loại", ["ocr", "chat"])) == ("chat", None)


def test_cf_complete_tool_uses_primary(monkeypatch, cf, alt, calls):
    from lanes.phone_tools import tool_for

    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=primary,ocr=alt,money=alt")
    monkeypatch.setattr(client, "_order", ["https://api.cloudflare.com/client/v4/accounts/x/ai/v1"])
    tool = tool_for("nav_start")

    def handler(req):
        assert req.url.host == "api.cloudflare.com"
        body = json.loads(req.content)
        assert body["tools"] == [tool] and body["chat_template_kwargs"] == {"enable_thinking": False}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{
            "type": "function", "function": {"name": "extract_nav_start", "arguments": '{"destination":"Chợ Rẫy"}'},
        }]}}]})

    fake = type("F", (), {"get": lambda self: httpx.AsyncClient(transport=httpx.MockTransport(handler))})()
    monkeypatch.setattr(client, "_client", fake)
    assert asyncio.run(client.complete_tool([client.user_message("chỉ đường")], tool)) == {"destination": "Chợ Rẫy"}
    assert [(c["provider"], c["purpose"]) for c in calls] == [("cloudflare", "extract")]


def test_cf_route_keeps_ocr_money_on_alt(monkeypatch, cf, alt):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=primary,ocr=alt,money=alt")
    assert _names(client._plan("answer")) == ["primary", "alt"]
    assert _names(client._plan("extract")) == ["primary", "alt"]
    assert _names(client._plan("stt_pick")) == ["primary"]
    assert _names(client._plan("ocr")) == ["alt", "primary"]
    assert _names(client._plan("money")) == ["alt"]
    assert not client.gemma_off()


def test_cf_prewarm_skipped(monkeypatch, cf, alt, calls):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=primary")
    _mock(monkeypatch, lambda req: pytest.fail("CF không có KV cache: không prewarm"))
    asyncio.run(client.prewarm([client.user_message("ok")]))
    assert calls == []


def test_cf_config_preset():
    import os
    import subprocess
    import sys

    env = {**os.environ, "LLM_PROVIDER": "cloudflare", "CLOUDFLARE_ACCOUNT_ID": "acc123",
           "CLOUDFLARE_API_TOKEN": "tok", "LLM_BASE_URLS": "https://llm.uit.edu.vn/gemma/v1", "LLM_MODEL": "gemma-4-26b"}
    for key in ("LLM_STRUCTURED", "LLM_LOGPROBS", "LLM_TOOLS", "LLM_PREWARM", "LLM_PROBE_URL", "LLM_CF_MODEL"):
        env.pop(key, None)
    out = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0, 'src'); import config as c; print(c.LLM_BASE_URLS[0], c.LLM_MODEL, c.LLM_API_KEY == 'tok', "
         "c.LLM_STRUCTURED, c.LLM_LOGPROBS, c.LLM_TOOLS, c.LLM_PREWARM, bool(c.LLM_PROBE_URL))"],
        env=env, capture_output=True, text=True, check=True, cwd=os.path.dirname(os.path.dirname(__file__)),
    ).stdout.split()
    assert out == ["https://api.cloudflare.com/client/v4/accounts/acc123/ai/v1", CF_MODEL, "True",
                   "False", "False", "True", "False", "True"]


def test_aistudio_alt_preset():
    import os
    import subprocess
    import sys

    env = {**os.environ, "LLM_ALT_PROVIDER": "aistudio", "LLM_AISTUDIO_API_KEY": "k1",
           "LLM_ALT_BASE_URLS": "http://localhost:20128/v1", "LLM_ALT_MODEL": "ag/gemini-3.1-flash-lite"}
    env.pop("LLM_AISTUDIO_MODEL", None)
    out = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0, 'src'); import config as c; print(c.LLM_ALT_BASE_URLS[0], c.LLM_ALT_MODEL, c.LLM_ALT_API_KEY == 'k1')"],
        env=env, capture_output=True, text=True, check=True, cwd=os.path.dirname(os.path.dirname(__file__)),
    ).stdout.split()
    assert out == ["https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.1-flash-lite", "True"]


def test_answer_tool_on_9router_gemini_full_response(monkeypatch, alt):
    from lanes import general
    from models import search
    from pipeline.final_router import _tool_web_answer
    from pipeline.intent_early import Decision

    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt")
    monkeypatch.setattr(client.config, "LLM_ALT_MODEL", "ag/gemini-3.1-flash-lite")
    monkeypatch.setattr(client.config, "LLM_FALLBACK", False)
    monkeypatch.setattr(client.config, "SEARCH_FILLER", False)
    monkeypatch.setattr(search, "available", lambda: True)
    requests, queries = [], []

    async def fake_search(query):
        queries.append(query)
        return [{"title": "Kết quả", "snippet": "Bảo tàng mở đến 17 giờ."}]

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert _is_alt(request) and body["stream"] is False
        if "tools" not in body:
            assert "Bảo tàng mở đến 17 giờ" in body["messages"][-1]["content"]
            message = {"content": "Bảo tàng mở đến mười bảy giờ."}
        elif "bảo tàng" in body["messages"][-1]["content"].lower():
            assert body["tools"] == [general.WEB_SEARCH_TOOL] and body["tool_choice"] == "auto"
            message = {"content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {
                "name": "web_search", "arguments": '{"query":"giờ mở cửa bảo tàng"}',
            }}]}
        else:
            message = {"content": "Hai cộng hai bằng bốn."}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    _mock(monkeypatch, handler)
    monkeypatch.setattr(search, "search", fake_search)

    async def answer(text):
        return "".join([p async for p in _tool_web_answer(Decision("chat"), text, [])])

    assert "bằng bốn" in asyncio.run(answer("Hai cộng hai bằng bao nhiêu?"))
    assert queries == [] and len(requests) == 1
    assert "mười bảy giờ" in asyncio.run(answer("Hôm nay bảo tàng mở tới mấy giờ?"))
    assert queries == ["giờ mở cửa bảo tàng"] and len(requests) == 3


def test_stream_chat_assembles_tool_fragments(monkeypatch, alt):
    from lanes.general import WEB_SEARCH_TOOL

    monkeypatch.setattr(client.config, "LLM_ROUTE", "answer=alt")

    def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                "name": "web_search", "arguments": '{"query":',
            }}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                "arguments": '"giá vàng"}',
            }}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ))

    _mock(monkeypatch, handler)
    tools = []

    async def run():
        return [p async for p in client.stream_chat([client.user_message("Giá vàng?")],
                                                     on_tool_calls=tools.extend, tools=[WEB_SEARCH_TOOL])]

    assert asyncio.run(run()) == []
    assert tools == [{"function": {"name": "web_search", "arguments": '{"query":"giá vàng"}'}}]


def _slow_alt_handler(seen):
    async def handler(req):
        seen.append(req.url.host)
        if _is_alt(req):
            await asyncio.sleep(1.0)  # AI Studio gói miễn phí: có lượt chờ 9–23 s
        body = json.loads(req.content)
        if body.get("stream"):
            return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "dự phòng"}}]}))
        return httpx.Response(200, json={"choices": [{"message": {"content": "dự phòng"}}]})
    return handler


@pytest.mark.parametrize("streaming", [True, False])
def test_slow_alt_first_token_falls_back(monkeypatch, alt, calls, streaming):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=alt")
    monkeypatch.setattr(client.config, "LLM_ALT_FIRST_TOKEN_S", 0.2)
    seen = []
    _mock(monkeypatch, _slow_alt_handler(seen))

    async def run():
        if streaming:
            return "".join([piece async for piece in client.stream_chat([client.user_message("chào")])])
        return await client.complete([client.user_message("chào")], max_tokens=5)

    assert asyncio.run(run()) == "dự phòng"
    assert seen == ["localhost", "llm.uit.edu.vn"]


def test_first_token_deadline_off_waits_for_alt(monkeypatch, alt, calls):
    monkeypatch.setattr(client.config, "LLM_ROUTE", "*=alt")
    monkeypatch.setattr(client.config, "LLM_ALT_FIRST_TOKEN_S", 0)
    seen = []
    _mock(monkeypatch, _slow_alt_handler(seen))
    assert asyncio.run(client.complete([client.user_message("chào")], max_tokens=5)) == "dự phòng"
    assert seen == ["localhost"]
