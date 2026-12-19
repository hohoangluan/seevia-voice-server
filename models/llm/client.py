"""Gemma 4 26B-A4B (vLLM, API tương thích OpenAI) — thay Gemini cho voice server v2.

Gọi thẳng bằng httpx thay vì SDK `openai`: cần kiểm soát hai thứ SDK giấu đi —
pool kết nối nóng (`models/net.py`) và việc chuyển đường LAN <-> UIT ngay khi một
đường chết, không chờ hết timeout mặc định 10 phút của SDK.

Thinking luôn tắt (`enable_thinking: False`): phần suy nghĩ nằm trong `content`
trước câu trả lời, tức là người dùng phải chờ nó sinh xong mới nghe được chữ đầu.
"""

import asyncio
import base64
import contextlib
import json
import logging
import math
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

import config
from models import net
from pipeline import turn_audit
from services import llm_usage

logger = logging.getLogger("blind_assist")


class LLMError(Exception):
    """Mọi đường tới Gemma đều hỏng, hoặc response không dùng được."""


_client = net.LoopClient(lambda: net.async_client(
    connect_timeout=config.LLM_CONNECT_TIMEOUT_S,
    timeout=config.LLM_TIMEOUT_S,
    ca_bundle=config.LLM_CA_BUNDLE,
))
# Thứ tự đường thử. `warm()` xếp lại theo độ trễ đo được; lỗi thì đẩy xuống cuối.
_order: list[str] = list(config.LLM_BASE_URLS)
_ping_task: asyncio.Task | None = None
_alt_ping_task: asyncio.Task | None = None

# Nhánh phụ (Gemini): client + đường riêng, không chung pool/CA với Gemma. `_alt_order` rỗng = tắt.
_alt_client = net.LoopClient(lambda: net.async_client(
    connect_timeout=config.LLM_ALT_CONNECT_TIMEOUT_S, timeout=config.LLM_TIMEOUT_S,
))
_alt_order: list[str] = list(config.LLM_ALT_BASE_URLS)
_find_gemma_client = net.LoopClient(lambda: net.async_client(
    connect_timeout=config.LLM_CONNECT_TIMEOUT_S, timeout=config.FIND_VLM_TIMEOUT_S,
    ca_bundle=config.FIND_GEMMA_CA_BUNDLE,
))


# Đếm request Gemma đang bay (Task 16): bench tải cần biết đỉnh đồng thời và tổng mỗi lượt.
# `per_device` khoá theo `device_ctx.current` nên hai kính không lẫn số; đọc qua `stats()`.
_inflight = 0
_max_inflight = 0
_total = 0
_per_device: dict[str, int] = {}


@contextlib.contextmanager
def _track():
    global _inflight, _max_inflight, _total
    from pipeline import device_ctx

    _inflight += 1
    _total += 1
    _max_inflight = max(_max_inflight, _inflight)
    dev = device_ctx.current.get()
    _per_device[dev] = _per_device.get(dev, 0) + 1
    try:
        yield
    finally:
        _inflight -= 1


@contextlib.asynccontextmanager
async def _track_async():
    with _track():
        yield


def stats() -> dict:
    return {"inflight": _inflight, "max_inflight": _max_inflight, "total": _total,
            "per_device": dict(_per_device)}


def reset_stats() -> None:
    global _max_inflight, _total
    _max_inflight, _total = _inflight, 0
    _per_device.clear()


def _headers() -> dict:
    return {"Authorization": f"Bearer {config.LLM_API_KEY}"} if config.LLM_API_KEY else {}


def image_part(jpeg: bytes) -> dict:
    data = base64.b64encode(jpeg).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def user_message(text: str, image: bytes | None = None) -> dict:
    if image is None:
        return {"role": "user", "content": text}
    # Ảnh trước chữ: phần đầu prompt (system + ảnh) giống hệt giữa lượt prewarm
    # và lượt thật, nên prefix cache của vLLM ăn được trọn phần ảnh.
    return {"role": "user", "content": [image_part(image), {"type": "text", "text": text}]}


def _body(messages: list[dict], max_tokens: int, stream: bool, **extra) -> dict:
    return {
        "model": config.LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": extra.pop("temperature", 0.3),
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
        # Stream: xin `usage` ở mảnh cuối (vLLM/OpenAI chỉ gửi khi có cờ này) để đo token thật thay ước lượng.
        **({"stream_options": {"include_usage": True}} if stream and config.LLM_STREAM_USAGE else {}),
        **extra,
    }


def _demote(base: str) -> None:
    if base in _order and len(_order) > 1:
        _order.remove(base)
        _order.append(base)
        logger.warning("Gemma %s lỗi, chuyển sang %s", base, _order[0])


_RETRYABLE = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.RemoteProtocolError)

# ---- Nhánh: Gemma (primary) + nhánh phụ (alt, Gemini) -----------------------------------------
_VLLM_ONLY = ("chat_template_kwargs", "structured_outputs")


@dataclass(frozen=True)
class _Branch:
    """Một nhánh model. `primary` dùng đúng `_order`/`_client`/`_body` của Gemma; `alt` đọc `LLM_ALT_*`."""

    name: str  # "primary" | "alt"

    @property
    def is_alt(self) -> bool:
        return self.name == "alt"

    @property
    def order(self) -> list[str]:
        return _alt_order if self.is_alt else _order

    @property
    def model(self) -> str:
        return config.LLM_ALT_MODEL if self.is_alt else config.LLM_MODEL

    @property
    def logprobs(self) -> bool:
        return config.LLM_ALT_LOGPROBS if self.is_alt else config.LLM_LOGPROBS

    @property
    def structured(self) -> bool:
        """Ép tập nhãn bằng `structured_outputs` của vLLM (Gemma UIT; Cloudflare lờ khoá này)."""
        return not self.is_alt and config.LLM_STRUCTURED

    @property
    def schema(self) -> bool:
        return config.LLM_ALT_SCHEMA if self.is_alt else config.LLM_SCHEMA

    @property
    def tools(self) -> bool:
        """Trích tham số bằng tool calling: nhánh phụ luôn có; nhánh chính khi `LLM_TOOLS` (Cloudflare)."""
        return self.is_alt or config.LLM_TOOLS

    def get_client(self) -> httpx.AsyncClient:
        return (_alt_client if self.is_alt else _client).get()

    def headers(self) -> dict:
        if not self.is_alt:
            return _headers()
        return {"Authorization": f"Bearer {config.LLM_ALT_API_KEY}"} if config.LLM_ALT_API_KEY else {}

    def demote(self, base: str) -> None:
        if not self.is_alt:
            _demote(base)
        elif base in _alt_order and len(_alt_order) > 1:
            _alt_order.remove(base)
            _alt_order.append(base)


_PRIMARY, _ALT = _Branch("primary"), _Branch("alt")


class _FindBranch(_Branch):
    @property
    def structured(self) -> bool:
        # Dùng tên model riêng kể cả khi máy chủ chính hỗ trợ structured_outputs.
        return False

    @property
    def order(self) -> list[str]:
        return [config.FIND_VLM_BASE_URL if self.is_alt else config.FIND_GEMMA_BASE_URL]

    @property
    def model(self) -> str:
        return config.FIND_VLM_MODEL if self.is_alt else config.FIND_GEMMA_MODEL

    def get_client(self) -> httpx.AsyncClient:
        return super().get_client() if self.is_alt else _find_gemma_client.get()

    def headers(self) -> dict:
        key = config.FIND_VLM_API_KEY if self.is_alt else config.FIND_GEMMA_API_KEY
        return {"Authorization": f"Bearer {key}"} if key else {}

    def demote(self, base: str) -> None:
        pass  # Chỉ có một URL, độc lập với thứ tự của nhánh alt chung.


async def complete_find(messages: list[dict]) -> str:
    branch = _FindBranch("primary" if config.FIND_GEMMA else "alt")
    extra = {"temperature": 0.0}
    if config.FIND_GEMMA:
        extra["mm_processor_kwargs"] = {"max_soft_tokens": config.FIND_GEMMA_SOFT_TOKENS}
    choice = await _complete_once(branch, messages, 120, "find", llm_usage.current_ledger(), extra)
    return choice["message"].get("content") or ""


class _LabelBranch(_FindBranch):
    """Gemma UIT của tìm đồ, dùng để chọn một nhãn (vLLM ép tập nhãn và trả xác suất)."""

    @property
    def structured(self) -> bool:
        return True


async def classify_box(prompt: str, jpeg: bytes, choices: list[str]) -> tuple[str, float]:
    """Chọn một nhãn cho ảnh: (nhãn, xác suất cả nhãn; không có logprobs thì 0)."""
    choice = await _complete_once(_LabelBranch("primary"), [user_message(prompt, jpeg)], 12, "hazard_label", None, {
        "model": config.FIND_GEMMA_MODEL, "temperature": 0.0, "logprobs": True, "top_logprobs": 1,
        "structured_outputs": {"choice": choices},
        "mm_processor_kwargs": {"max_soft_tokens": config.HAZARD_LABEL_SOFT_TOKENS},
    })
    label = (choice["message"].get("content") or "").strip()
    if label not in choices:
        raise LLMError(f"Nhãn ngoài danh sách: {label[:40]!r}")
    scores = [item["logprob"] for item in (choice.get("logprobs") or {}).get("content") or ()]
    return label, math.exp(sum(scores)) if scores else 0.0


def _branches() -> tuple[_Branch, _Branch | None]:
    return _PRIMARY, (_ALT if _alt_order else None)


def _routes() -> dict[str, str]:
    out = {}
    for item in config.LLM_ROUTE.split(","):
        key, _, val = item.partition("=")
        if key.strip() and val.strip() in ("alt", "primary"):
            out[key.strip()] = val.strip()
    return out


def _route(purpose: str) -> str | None:
    """Nhánh khai cho mục đích: khoá riêng (`ocr=primary`) thắng khoá chung `*=alt` (mọi mục đích)."""
    routes = _routes()
    return routes.get(purpose) or routes.get("*")


def gemma_off() -> bool:
    """Bỏ hẳn Gemma (08/12): `LLM_ROUTE=*=alt`, không khoá riêng nào về primary, tắt dự phòng — khi đó không warm,
    không ping, không prewarm Gemma (giữ code để lùi bằng cấu hình)."""
    routes = _routes()
    return (_branches()[1] is not None and routes.get("*") == "alt" and "primary" not in routes.values()
            and not config.LLM_FALLBACK)


def _plan(purpose: str) -> list[_Branch]:
    """Nhánh theo `LLM_ROUTE` (mặc định Gemma), rồi nhánh kia nếu được dự phòng cho mục đích này."""
    primary, alt = _branches()
    if alt is None or purpose == "prewarm":  # prewarm = nạp KV cache của vLLM: chỉ có nghĩa với Gemma
        return [primary]
    to_alt = _route(purpose) == "alt"
    first, other = (alt, primary) if to_alt else (primary, alt)
    if config.LLM_FALLBACK and purpose in config.LLM_FALLBACK_PURPOSES:
        return [first, other]
    return [first]


def _first_token_deadline(branch: _Branch, index: int, plan: list[_Branch]) -> float:
    """Trần chờ chữ đầu: chỉ cho nhánh phụ khi còn nhánh sau để chuyển sang."""
    if branch.is_alt and index + 1 < len(plan):
        return config.LLM_ALT_FIRST_TOKEN_S
    return 0.0


# Nhánh phụ không ép được tập nhãn: dặn bằng lời. Đo 26-27/11 (gold_test 149 câu): gửi y Gemma ("Trả nhãn.", 8 token)
# Gemini 3.x Flash-Lite chỉ đúng 31-32 % (mở đầu "Dựa vào…", "```json", "<label>"), GPT 3 %; dặn dưới đây: 96-97 %.
_ALT_CHOICE_TAIL = "\nChỉ trả đúng tên MỘT nhãn trong: {labels}. Không giải thích, không JSON, không dấu nháy."
_ALT_TAIL_MIN_TOKENS = 24


def _with_tail(messages: list[dict], tail: str) -> list[dict]:
    """Bản sao `messages` với `tail` nối vào cuối phần chữ của tin user cuối (ảnh giữ nguyên chỗ)."""
    out = list(messages)
    for i in range(len(out) - 1, -1, -1):
        msg = out[i]
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            out[i] = {**msg, "content": content + tail}
        elif isinstance(content, list):
            parts = list(content)
            for j in range(len(parts) - 1, -1, -1):
                if parts[j].get("type") == "text":
                    parts[j] = {**parts[j], "text": parts[j].get("text", "") + tail}
                    break
            else:
                parts.append({"type": "text", "text": tail.lstrip()})
            out[i] = {**msg, "content": parts}
        return out
    return out + [{"role": "user", "content": tail.lstrip()}]


def _body_for(branch: _Branch, messages: list[dict], max_tokens: int, stream: bool, alt_tail: str | None = None,
              **extra) -> dict:
    """Body cho nhánh. Gemma vLLM: `_body` nguyên vẹn (`alt_tail` bỏ qua). Nhánh không ép được nhãn (nhánh phụ,
    Gemma Cloudflare): tập nhãn của `structured_outputs.choice` thành câu dặn; bỏ logprobs/schema khi đường không
    hỗ trợ. Nhánh phụ còn bỏ mọi khoá chỉ vLLM hiểu và dùng `alt_tail` riêng của nơi gọi (vd. đọc tiền kèm độ chắc).
    Cloudflare giữ `chat_template_kwargs` (thiếu nó Gemma 4 nghĩ hết ~300 token trước chữ đầu)."""
    if branch.structured:
        return _body(messages, max_tokens, stream, **extra)
    choices = (extra.get("structured_outputs") or {}).get("choice")
    own_tail = alt_tail if branch.is_alt else None
    tail = own_tail if own_tail is not None else (
        _ALT_CHOICE_TAIL.format(labels=", ".join(choices)) if choices else None)
    if tail:
        messages = _with_tail(messages, tail)
        max_tokens = max(max_tokens, _ALT_TAIL_MIN_TOKENS)
    body = _body(messages, max_tokens, stream, **extra)
    body["model"] = branch.model
    body.pop("structured_outputs", None)
    if branch.is_alt:
        for key in _VLLM_ONLY:
            body.pop(key, None)
    if not branch.logprobs:
        body.pop("logprobs", None)
        body.pop("top_logprobs", None)
    if not branch.schema:
        body.pop("response_format", None)
    if branch.is_alt and config.LLM_ALT_SERVICE_TIER:
        body["service_tier"] = config.LLM_ALT_SERVICE_TIER
    return body


def _normalize_label(text: str, choices: list[str]) -> str | None:
    """Nhãn từ chữ trơn (nhánh không ép được tập nhãn): bỏ nháy/dấu câu ở hai đầu, hoa thường, khoảng trắng và
    gạch nối thành `_`, rồi CHỈ nhận khớp nguyên văn. Câu chứa nhãn ("không phải ocr") → None, không đoán."""
    def key(s: str) -> str:
        return re.sub(r"[\s\-]+", "_", s.strip().strip("\"'`.,;:!?*").strip().lower())

    lookup = {key(c): c for c in choices}
    return lookup.get(key(text))


def stream_chat(
    messages: list[dict], max_tokens: int | None = None, on_logprobs=None, *,
    complete_gemini: bool = False, on_tool_calls=None, **extra,
) -> AsyncIterator[str]:
    """Sinh text theo mảnh (SSE). Chuyển đường chỉ khi CHƯA nhận được mảnh nào.

    `on_logprobs(items)`: nhận `logprobs.content` của từng mảnh (bật logprobs trong request) — dùng
    để biết model chắc đến đâu ở các chữ số vừa đọc (lanes/ocr_live.py).
    `on_tool_calls(calls)`: nhận lời gọi tool đã ghép xong khi model chọn gọi tool.
    """
    # Hàm thường bọc generator: mục đích + sổ token lấy LÚC GỌI (speculation tạo stream trong lượt, chỗ
    # gọi bọc `with llm_usage.purpose(...)` quanh dòng tạo), không phải lúc mảnh đầu được đọc.
    return _stream_chat(messages, max_tokens, on_logprobs, llm_usage.current_purpose("answer"),
                        llm_usage.current_ledger(), extra, complete_gemini=complete_gemini,
                        on_tool_calls=on_tool_calls)


async def _stream_chat(
    messages: list[dict], max_tokens: int | None, on_logprobs, purpose: str, ledger, extra: dict,
    *, complete_gemini: bool = False, on_tool_calls=None,
) -> AsyncIterator[str]:
    """Stream theo `_plan(mục đích)`: nhánh hỏng TRƯỚC chữ đầu thì thử nhánh kia; đã ra chữ rồi mà đứt thì lỗi."""
    if on_logprobs is not None:
        extra = {**extra, "logprobs": True, "top_logprobs": 1}
    plan = _plan(purpose)
    failures: list[str] = []
    for i, branch in enumerate(plan):
        produced = [False]
        branch_extra = extra
        if on_tool_calls is not None and not branch.tools:
            branch_extra = {key: value for key, value in extra.items() if key not in ("tools", "tool_choice")}
        # aclosing: lượt bị cắt (aclose ở ngoài) đóng nhánh con NGAY — httpx đóng, llm_call `cancelled` ghi liền.
        try:
            # 9router AG/Gemini có thể rơi mảnh SSE dù báo finish_reason=stop.
            # Làn A cần câu đầy đủ để đọc, nên dùng phản hồi nguyên khối trên đường này.
            if complete_gemini and branch.is_alt and branch.model.startswith("ag/gemini-"):
                choice = await _complete_once(branch, messages, max_tokens, purpose, ledger, branch_extra)
                message = choice["message"]
                if on_tool_calls is not None and message.get("tool_calls"):
                    on_tool_calls(message["tool_calls"])
                    return
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise LLMError(f"{branch.model} trả lời rỗng")
                if purpose == "answer":
                    turn_audit.event_current("llm_first_output", streaming=False)
                yield content.rstrip() + "\n"
                return
            deadline = _first_token_deadline(branch, i, plan)
            async with contextlib.aclosing(_stream_once(branch, messages, max_tokens, on_logprobs, purpose, ledger,
                                                        branch_extra, produced, on_tool_calls)) as stream:
                if deadline:
                    try:
                        async with asyncio.timeout(deadline):
                            first = await anext(stream)
                    except StopAsyncIteration:
                        return
                    except TimeoutError:
                        raise LLMError(f"chưa có chữ đầu sau {deadline:g}s") from None
                    yield first
                async for delta in stream:
                    yield delta
            return
        except LLMError as exc:
            if produced[0]:
                raise
            failures.append(f"{branch.name}: {exc}")
            if i + 1 < len(plan):
                logger.warning("LLM %s lỗi (%s), chuyển sang %s", branch.name, exc, plan[i + 1].name)
    raise LLMError("; ".join(failures) if len(failures) > 1 else failures[0].split(": ", 1)[1])


async def _stream_once(
    branch: _Branch, messages: list[dict], max_tokens: int | None, on_logprobs, purpose: str, ledger,
    extra: dict, produced: list[bool], on_tool_calls=None,
) -> AsyncIterator[str]:
    """Một nhánh: chuyển đường trong nhánh chỉ khi CHƯA ra mảnh nào; ghi một `llm_call`."""
    body = _body_for(branch, messages, max_tokens or config.LLM_MAX_TOKENS, True, **extra)
    prompt_chars, images = llm_usage.prompt_shape(messages)
    t0 = time.monotonic()
    order = list(branch.order)
    out_chars, tokens, status, used = 0, None, "error", (order[0] if order else "")
    try:
        last_exc: Exception | None = None
        for base in order:
            used = base
            started = time.monotonic()
            tools = {}
            try:
                async with _track_async(), branch.get_client().stream(
                    "POST", f"{base}/chat/completions", json=body, headers=branch.headers(),
                ) as resp:
                    if resp.status_code >= 500 or resp.status_code == 429:
                        raise LLMError(f"HTTP {resp.status_code}")
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            continue
                        if isinstance(obj, dict) and obj.get("usage"):  # mảnh cuối (stream_options.include_usage)
                            tokens = llm_usage.normalize_openai(obj["usage"]) or tokens
                        try:
                            choice = obj["choices"][0]
                            message = choice.get("delta", {})
                            delta = message.get("content")
                        except (KeyError, IndexError, TypeError, AttributeError):
                            continue
                        if on_tool_calls is not None:
                            for part in message.get("tool_calls") or ():
                                key = part.get("index", 0)
                                function = part.get("function") or {}
                                call = tools.setdefault(key, {"name": "", "arguments": ""})
                                call["name"] += function.get("name") or ""
                                call["arguments"] += function.get("arguments") or ""
                        if on_logprobs is not None and (choice.get("logprobs") or {}).get("content"):
                            on_logprobs(choice["logprobs"]["content"])
                        if delta:
                            if not produced[0]:
                                logger.info("LLM %s token đầu %.2fs (%s)", branch.model, time.monotonic() - started,
                                            base)
                                if purpose == "answer":
                                    turn_audit.event_current("llm_first_output", streaming=True)
                            produced[0] = True
                            out_chars += len(delta)
                            yield delta
                if tools:
                    on_tool_calls([{"function": function} for function in tools.values()])
                status = "ok"
                return
            except asyncio.CancelledError:
                raise
            except (LLMError, httpx.HTTPError) as exc:
                if produced[0]:
                    raise LLMError(f"{branch.model} đứt giữa chừng: {exc!r}") from exc
                last_exc = exc
                branch.demote(base)
        raise LLMError(f"Không gọi được {branch.model}: {last_exc!r}")
    except (asyncio.CancelledError, GeneratorExit):
        status = "cancelled"  # speculation đoán sai làn / lượt bị cắt: token vẫn tốn
        raise
    finally:
        llm_usage.record(
            provider=llm_usage.provider_of(used), model=branch.model, purpose=purpose, status=status,
            tokens=tokens, prompt_chars=prompt_chars, images=images, output_chars=out_chars,
            latency_ms=(time.monotonic() - t0) * 1000, ledger=ledger,
        )


async def complete_raw(messages: list[dict], max_tokens: int | None = None, **extra) -> dict:
    """Như `complete` nhưng trả nguyên `choices[0]` (có `logprobs` nếu yêu cầu và nhánh hỗ trợ)."""
    choice, branch = await _complete_with_branch(messages, max_tokens, **extra)
    if branch.is_alt:
        return {**choice, "_branch": branch.name}
    return choice if branch.structured else {**choice, "_unstructured": True}


async def _complete_with_branch(messages: list[dict], max_tokens: int | None = None, **extra) -> tuple[dict, _Branch]:
    """Gọi theo `_plan(mục đích)`; mỗi nhánh thử ghi một `llm_call`. Trả (choice, nhánh đã trả lời)."""
    purpose, ledger = llm_usage.current_purpose("other"), llm_usage.current_ledger()
    plan = _plan(purpose)
    failures: list[str] = []
    for i, branch in enumerate(plan):
        try:
            deadline = _first_token_deadline(branch, i, plan)
            if not deadline:
                return await _complete_once(branch, messages, max_tokens, purpose, ledger, extra), branch
            try:
                async with asyncio.timeout(deadline):
                    return await _complete_once(branch, messages, max_tokens, purpose, ledger, extra), branch
            except TimeoutError:
                raise LLMError(f"chưa trả lời sau {deadline:g}s") from None
        except LLMError as exc:
            failures.append(f"{branch.name}: {exc}")
            if i + 1 < len(plan):
                logger.warning("LLM %s lỗi (%s), chuyển sang %s", branch.name, exc, plan[i + 1].name)
    raise LLMError("; ".join(failures) if len(failures) > 1 else failures[0].split(": ", 1)[1])


async def _complete_once(branch: _Branch, messages: list[dict], max_tokens: int | None, purpose: str, ledger,
                         extra: dict) -> dict:
    body = _body_for(branch, messages, max_tokens or config.LLM_MAX_TOKENS, False, **extra)
    prompt_chars, images = llm_usage.prompt_shape(messages)
    t0 = time.monotonic()
    order = list(branch.order)
    tokens, status, used, out_chars = None, "error", (order[0] if order else ""), 0
    try:
        last_exc: Exception | None = None
        for base in order:
            used = base
            try:
                with _track():
                    resp = await branch.get_client().post(
                        f"{base}/chat/completions", json=body, headers=branch.headers(),
                    )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise LLMError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                tokens = llm_usage.normalize_openai(data.get("usage"))
                message = choice["message"]
                out_chars = len(message.get("content") or "") + sum(
                    len(call["function"]["arguments"])
                    for call in message.get("tool_calls") or ()
                    if isinstance(call["function"]["arguments"], str)
                )
                status = "ok"
                return choice
            except asyncio.CancelledError:
                raise
            except (LLMError, httpx.HTTPError, IndexError, KeyError, TypeError, AttributeError, ValueError) as exc:
                last_exc = exc
                if isinstance(exc, (LLMError, *_RETRYABLE)):
                    branch.demote(base)
        raise LLMError(f"Không gọi được {branch.model}: {last_exc!r}")
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    finally:
        llm_usage.record(
            provider=llm_usage.provider_of(used), model=branch.model, purpose=purpose, status=status,
            tokens=tokens, prompt_chars=prompt_chars, images=images, output_chars=out_chars,
            latency_ms=(time.monotonic() - t0) * 1000, ledger=ledger,
        )


async def complete(messages: list[dict], max_tokens: int | None = None, **extra) -> str:
    choice = await complete_raw(messages, max_tokens, **extra)
    return choice["message"]["content"] or ""


async def complete_tool(messages: list[dict], tool: dict, max_tokens: int = 120) -> dict | None:
    """Ép nhánh alt trích tham số qua một tool. Trả None để caller lùi về prompt JSON."""
    purpose = llm_usage.current_purpose("extract")
    branch = _plan(purpose)[0]
    if not branch.tools:
        return None
    name = tool["function"]["name"]
    extra = {
        "tools": [tool],
        "tool_choice": {"type": "function", "function": {"name": name}},
        "temperature": 0.0,
    }
    try:
        choice = await _complete_once(branch, messages, max_tokens, purpose, llm_usage.current_ledger(), extra)
        calls = choice["message"]["tool_calls"]
        if len(calls) != 1 or calls[0]["function"]["name"] != name:
            return None
        args = json.loads(calls[0]["function"]["arguments"])
    except (LLMError, IndexError, KeyError, TypeError, ValueError):
        return None
    return args if isinstance(args, dict) else None


def value_prob(choice: dict, key: str) -> float | None:
    """Xác suất của giá trị chuỗi trường `key` = tích exp(logprob) các token phủ lên
    đoạn giá trị đó (ghép theo offset ký tự, vì tokenizer cắt "music_play" thành
    "music" + "_" + "play"). `None` khi server không trả logprobs hoặc không dò
    được vị trí giá trị."""
    items = (choice.get("logprobs") or {}).get("content")
    if not items:
        return None
    content = choice["message"].get("content") or ""
    m = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % re.escape(key), content)
    if not m or m.start(1) == m.end(1):
        return None
    lo, hi = m.span(1)
    pos, total, hit = 0, 0.0, False
    for it in items:
        end = pos + len(it.get("token", ""))
        if pos < hi and end > lo:
            lp = it.get("logprob")
            if lp is None:
                return None
            total += lp
            hit = True
        pos = end
    return math.exp(total) if hit else None


def prefix_prob(choice: dict, upto: int) -> float | None:
    """Xác suất của `upto` ký tự đầu của câu trả lời = tích exp(logprob) các token phủ lên
    đoạn đó (token nằm vắt qua ranh giới được tính). Dùng cho nhãn ghép "intent/mode":
    độ tin cậy của intent không bị chia nhỏ bởi phần mode đứng sau."""
    items = (choice.get("logprobs") or {}).get("content")
    if not items or upto <= 0:
        return None
    pos, total, hit = 0, 0.0, False
    for it in items:
        if pos >= upto:
            break
        lp = it.get("logprob")
        if lp is None:
            return None
        total += lp
        hit = True
        pos += len(it.get("token", ""))
    return math.exp(total) if hit else None


async def generate_choice(prompt: str, choices: list[str], max_tokens: int = 8, sep: str = "/") -> tuple[str, float | None]:
    """Chọn MỘT chuỗi trong `choices` bằng `structured_outputs: {choice}` của vLLM.

    Trả (chuỗi, xác suất phần trước `sep` đầu tiên — tức nhãn chính, hoặc None khi không có
    logprobs). Đo 2026-10-19 trên llm.uit.edu.vn: chỉ khoá `structured_outputs` MỚI ép đúng tập
    chọn; `guided_choice` và `extra_body` bị server lờ đi (trả "Hello!" cho tập {alpha,beta}).
    Sinh ~4 token thay vì ~24 của JSON ba trường, nên nhanh hơn nhiều (decode ~8 ms/token).
    """
    with llm_usage.purpose(llm_usage.current_purpose("classify")):
        choice = await complete_raw(
            [user_message(prompt)], max_tokens=max_tokens, temperature=0.0,
            logprobs=True, top_logprobs=1, structured_outputs={"choice": choices},
        )
    text = (choice["message"].get("content") or "").strip()
    if choice.get("_branch") == "alt" or choice.get("_unstructured"):
        # Nhánh không ép tập nhãn (nhánh phụ, Gemma Cloudflare): chuẩn hoá chữ trơn, không có xác suất.
        label = _normalize_label(text, choices)
        if label is None:
            model = config.LLM_ALT_MODEL if choice.get("_branch") == "alt" else config.LLM_MODEL
            raise LLMError(f"{model} không trả đúng nhãn: {text[:80]!r}")
        return label, None
    if text not in choices:
        raise LLMError(f"Gemma không trả đúng nhãn: {text[:80]!r}")
    return text, prefix_prob(choice, text.index(sep) if sep in text else len(text))


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


async def generate_json(
    prompt: str, schema: dict, max_tokens: int = 120, logprobs: bool = False,
) -> dict:
    """Trích JSON theo schema (structured output của vLLM).

    `logprobs=True`: thêm khoá `_label_prob` = xác suất giá trị trường `intent`
    (hoặc None). Kiểm 2026-10-19: llm.uit.edu.vn TRẢ `logprobs.content[]` kèm
    structured output (json_schema) khi gửi `logprobs: true, top_logprobs: 1`.
    """
    extra = {"logprobs": True, "top_logprobs": 1} if logprobs else {}
    with llm_usage.purpose(llm_usage.current_purpose("extract")):
        choice = await complete_raw(
            [user_message(prompt)], max_tokens=max_tokens, temperature=0.0,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "params", "schema": schema},
            }, **extra,
        )
    text = choice["message"].get("content") or ""
    match = _JSON_BLOCK.search(text)
    if not match:
        raise LLMError(f"Gemma không trả JSON: {text[:200]!r}")
    try:
        out = json.loads(match.group(0))
    except ValueError as exc:
        raise LLMError(f"JSON hỏng: {text[:200]!r}") from exc
    if logprobs:
        out["_label_prob"] = value_prob(choice, "intent")
    return out


async def prewarm(messages: list[dict]) -> None:
    """Nạp prefix vào KV cache của vLLM (`max_tokens=1`), bỏ qua mọi lỗi. Mục đích prewarm ép sang nhánh phụ
    (`LLM_ROUTE=prewarm=alt`) thì bỏ hẳn: Gemini không có KV cache để nạp, gọi chỉ tốn token."""
    if _route("prewarm") == "alt" and _branches()[1] is not None:
        return
    if not config.LLM_PREWARM:  # Cloudflare: không có KV cache để nạp, gọi chỉ tốn lượt
        return
    try:
        with llm_usage.purpose("prewarm"):
            await complete(messages, max_tokens=1)
    except Exception as exc:  # noqa: BLE001
        logger.debug("prewarm Gemma lỗi: %r", exc)


async def _probe(base: str) -> float:
    started = time.monotonic()
    resp = await _client.get().get(config.LLM_PROBE_URL or f"{base}/models", headers=_headers(), timeout=2.0)
    resp.raise_for_status()
    return time.monotonic() - started


async def _ping() -> None:
    await _probe(_order[0])


async def _probe_alt(base: str) -> float:
    started = time.monotonic()
    resp = await _alt_client.get().get(f"{base}/models", headers=_ALT.headers(), timeout=3.0)
    resp.raise_for_status()
    return time.monotonic() - started


async def _ping_alt() -> None:
    await _probe_alt(_alt_order[0])


async def warm() -> None:
    """Đo mọi đường, xếp đường nhanh nhất lên đầu, giữ kết nối nóng. Bỏ Gemma (`gemma_off`) -> chỉ nhánh phụ."""
    global _ping_task, _alt_ping_task
    uses_alt = _branches()[1] is not None and "alt" in _routes().values()
    if uses_alt:
        for base in list(_alt_order):
            try:
                logger.info("LLM phụ %s (%s): %.0f ms", base, config.LLM_ALT_MODEL, await _probe_alt(base) * 1000)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM phụ %s lỗi %r", base, exc)
    if gemma_off():
        if _ping_task is None:
            _ping_task = asyncio.get_running_loop().create_task(net.keep_warm("llm-alt", _ping_alt))
        return
    if uses_alt and _alt_ping_task is None:
        # Nhánh phụ chạy việc chính, nhánh chính chỉ dự phòng (12/12: AI Studio + Cloudflare): giữ nóng cả hai.
        _alt_ping_task = asyncio.get_running_loop().create_task(net.keep_warm("llm-alt", _ping_alt))
    bases = list(_order)
    results = await asyncio.gather(*(_probe(b) for b in bases), return_exceptions=True)
    timed = sorted((r, b) for r, b in zip(results, bases) if isinstance(r, float))
    dead = [b for r, b in zip(results, bases) if not isinstance(r, float)]
    _order[:] = [b for _, b in timed] + dead
    for r, b in zip(results, bases):
        logger.info("Gemma %s: %s", b, f"{r * 1000:.0f} ms" if isinstance(r, float) else f"lỗi {r!r}")
    if not timed:
        logger.warning("Không đường nào tới Gemma sống")
        return
    await prewarm([user_message("ok")])
    if _ping_task is None:
        _ping_task = asyncio.get_running_loop().create_task(net.keep_warm("gemma", _ping))


async def close() -> None:
    global _ping_task, _alt_ping_task
    for task in (_ping_task, _alt_ping_task):
        if task is not None:
            task.cancel()
    _ping_task = _alt_ping_task = None
    await _client.aclose()
    await _find_gemma_client.aclose()
