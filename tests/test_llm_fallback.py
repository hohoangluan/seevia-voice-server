"""Đường dự phòng của stream_chat khi Gemma lỗi (429/5xx): chỉ cho câu trả lời, không cho đường cần logprobs."""

import asyncio
import json

import httpx
import pytest

import config
from models.llm import client as llm

GEMMA = "https://gemma.test/v1"
FALLBACK = "http://fallback.test/v1"


def _sse(*pieces: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}" for p in pieces]
    return ("\n\n".join([*lines, "data: [DONE]"]) + "\n\n").encode()


@pytest.fixture
def wire(monkeypatch):
    seen: list[httpx.Request] = []
    state = {"gemma": 429, "fallback": 200}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if str(req.url).startswith(GEMMA):
            if state["gemma"] != 200:
                return httpx.Response(state["gemma"], text="too many")
            return httpx.Response(200, content=_sse("Gemma ", "nói"))
        if state["fallback"] != 200:
            return httpx.Response(state["fallback"], text="bad")
        return httpx.Response(200, content=_sse("Dự ", "phòng"))

    monkeypatch.setattr(llm._client, "get", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(llm, "_order", [GEMMA])
    monkeypatch.setattr(config, "LLM_FALLBACK_BASE_URL", FALLBACK)
    monkeypatch.setattr(config, "LLM_FALLBACK_API_KEY", "fb-key")
    monkeypatch.setattr(config, "LLM_FALLBACK_MODEL", "cx/gpt-6.1-sol")
    monkeypatch.setattr(config, "LLM_FALLBACK_REASONING", "low")
    return seen, state


def _run(**kw) -> str:
    async def go():
        return "".join([p async for p in llm.stream_chat([{"role": "user", "content": "hi"}], **kw)])

    return asyncio.run(go())


def test_gemma_429_falls_back_with_minimal_body(wire):
    seen, _ = wire
    assert _run() == "Dự phòng"
    req = seen[-1]
    assert str(req.url) == f"{FALLBACK}/chat/completions"
    assert req.headers["authorization"] == "Bearer fb-key"
    body = json.loads(req.content)
    assert body["model"] == "cx/gpt-6.1-sol" and body["reasoning_effort"] == "low" and body["stream"] is True
    assert "chat_template_kwargs" not in body and "temperature" not in body


def test_gemma_ok_never_touches_fallback(wire):
    seen, state = wire
    state["gemma"] = 200
    assert _run() == "Gemma nói"
    assert all(not str(r.url).startswith(FALLBACK) for r in seen)


def test_logprobs_path_does_not_fall_back(wire):
    seen, _ = wire
    with pytest.raises(llm.LLMError):
        _run(on_logprobs=lambda items: None)
    assert all(not str(r.url).startswith(FALLBACK) for r in seen)


def test_fallback_disabled_raises(wire, monkeypatch):
    monkeypatch.setattr(config, "LLM_FALLBACK_BASE_URL", "")
    with pytest.raises(llm.LLMError, match="Không gọi được Gemma"):
        _run()


def test_fallback_failure_raises_llm_error(wire):
    _, state = wire
    state["fallback"] = 401
    with pytest.raises(llm.LLMError, match="dự phòng"):
        _run()
