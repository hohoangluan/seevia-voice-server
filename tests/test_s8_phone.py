import asyncio
from unittest.mock import AsyncMock

import pytest

from lanes import phone
from pipeline import device_ctx, final_router
from pipeline.intent_early import Decision


BOOK = {name: ("***123",) for name in (
    "em iu", "Mẹ", "Nam", "Tuấn Anh", "Tuấn Khang", "Chị Hoa Phương", "Bác Mạnh Trường",
)}
BOOK["Nam"] = ("***123", "***456")


@pytest.mark.parametrize(("said", "name"), [
    ("gọi em yêu", "em iu"),
    ("gọi hoa phương", "Chị Hoa Phương"),
    ("gọi mạnh trường", "Bác Mạnh Trường"),
    ("gọi em yêu ơi", "em iu"),
])
def test_clear_call_uses_exact_phone_name(monkeypatch, said, name):
    from services import phone_contacts

    monkeypatch.setattr(phone_contacts, "cached", lambda device=None: BOOK)
    call = AsyncMock(side_effect=AssertionError("clear matches must use the local path"))
    monkeypatch.setattr(phone, "_tool_args", call)

    async def check():
        ctx = final_router.TurnContext("s8-test", "1", None, asyncio.get_running_loop())
        reply = await final_router.route(ctx, Decision("contact_call"), said)
        assert reply.params["contact_name"] == name
        assert not reply.reprompt

    token = device_ctx.current.set("s8-test")
    try:
        asyncio.run(check())
    finally:
        device_ctx.current.reset(token)


@pytest.mark.parametrize(("said", "expected"), [
    ("nghe máy", "call_answer"), ("ừ nghe", "call_answer"), ("không nghe", "call_reject"),
    ("bận", "call_reject"), ("nghe nhạc", None), ("nghe tin nhắn", None),
])
def test_ringing_keywords_are_whole_utterances(said, expected):
    assert phone.ringing_intent(said) == expected


@pytest.fixture
def route_phone(monkeypatch):
    from services import phone_contacts

    sent = []
    monkeypatch.setattr(phone_contacts, "cached", lambda device=None: BOOK)
    monkeypatch.setattr(phone, "speech", lambda intent, text, params: sent.append((intent, params)) or ["x"])
    phone.clear_pending("s8-dialogue")

    async def route(text, intent="chat", *, ringing=False, authenticated=True):
        with device_ctx.use("s8-dialogue", per_device=authenticated):
            ctx = final_router.TurnContext("s8-dialogue", text, None, asyncio.get_running_loop())
            ctx.sim_ringing = lambda: ringing
            return await final_router.route(ctx, Decision(intent), text)

    yield route, sent
    phone.clear_pending("s8-dialogue")


def test_ambiguous_sms_retains_content_and_exact_recipient(route_phone, monkeypatch):
    route, sent = route_phone
    prepared = []

    def readback(ctx, intent, text, params):
        prepared.append((intent, params))
        return phone.readback(intent, params), lambda _: None

    monkeypatch.setattr(final_router, "_fire_after_readback", readback)

    async def check():
        first = await route("nhắn cho Tuấn là mai về", "message_send")
        assert list(first.speech) == ["Bạn muốn nhắn cho Tuấn Anh hay Tuấn Khang?"]
        assert not sent and not prepared
        result = await route("Tuấn Khang")
        assert prepared == [("message_send", {
            "contact_name": "Tuấn Khang", "text": "mai về", "phone_book": True,
        })]
        assert "Tuấn Khang" in list(result.speech)[0]
        assert result.on_audio_start and not sent

    asyncio.run(check())


def test_same_name_requires_masked_number_tail(route_phone):
    route, sent = route_phone

    async def check():
        question = await route("gọi Nam", "contact_call")
        assert "1 2 3 hay 4 5 6" in list(question.speech)[0]
        assert not sent
        await route("đuôi bốn năm sáu")
        assert sent == [("contact_call", {
            "contact_name": "Nam", "number_tail": "***456", "phone_book": True,
        })]

    asyncio.run(check())


@pytest.mark.parametrize("chosen", ["UNKNOWN", "Tên bịa"])
@pytest.mark.parametrize("retry", ["em iu", "Lan"])
def test_unknown_or_hallucinated_name_says_not_found(route_phone, monkeypatch, chosen, retry):
    route, sent = route_phone

    async def tool(messages, tool):
        args = tool["function"]["parameters"]
        assert "enum" not in args["properties"]["contact"]
        assert args["properties"]["candidates"]["maxItems"] == 3
        assert all(name in messages[0]["content"] for name in BOOK)
        return {"contact": chosen, "contact_heard": "Lan", "candidates": []}

    monkeypatch.setattr(phone.llm, "complete_tool", tool)

    async def check():
        # Nghe rõ tên mà danh bạ không có: báo ngay, không hỏi "nói lại tên" (câu sau từng bị nuốt làm tên, 09/12).
        answer = await route("gọi Lan", "contact_call")
        assert list(answer.speech) == ["Không tìm thấy Lan trong danh bạ."]
        assert sent == []
        if retry == "em iu":
            await route(f"gọi {retry}", "contact_call")
            assert sent == [("contact_call", {"contact_name": "em iu", "phone_book": True})]

    asyncio.run(check())


@pytest.mark.parametrize("answer", ["đúng", "em iu", "không"])
def test_unknown_candidates_confirm_exact_name_or_cancel(route_phone, monkeypatch, answer):
    route, sent = route_phone

    async def tool(messages, tool):
        return {"contact": "UNKNOWN", "contact_heard": "em ưu", "candidates": ["em iu", "tên bịa"]}

    monkeypatch.setattr(phone.llm, "complete_tool", tool)

    async def check():
        question = await route("gọi em ưu", "contact_call")
        assert list(question.speech) == ["Ý bạn là em iu phải không?"]
        assert not sent
        result = await route(answer)
        if answer == "không":
            assert result.outcome == "cancelled" and not sent
        else:
            assert sent[0][1]["contact_name"] == "em iu"

    asyncio.run(check())


def test_shared_token_and_non_ringing_cannot_control_sim(route_phone, monkeypatch):
    route, sent = route_phone

    async def normal(ctx, decision, text):
        return final_router.Reply(intent=decision.intent, lane="A", speech=["luồng thường"])

    monkeypatch.setattr(final_router, "_lane_a", normal)

    async def check():
        assert (await route("nghe máy")).lane == "A"
        assert (await route("nghe máy", ringing=True, authenticated=False)).lane == "A"
        assert (await route("nghe tin nhắn", ringing=True)).lane == "A"
        assert sent == []
        assert (await route("nghe máy", ringing=True)).intent == "call_answer"
        assert (await route("từ chối", ringing=True)).intent == "call_reject"
        assert sent == [("call_answer", {}), ("call_reject", {})]

    asyncio.run(check())


def test_refresh_is_nonblocking_and_validates_hash_per_glasses(monkeypatch):
    from services import phone_contacts

    server = {
        "a": {"hash": "h1", "contacts": [{"name": "em iu", "number_tails": ["***111"]}]},
        "b": {"hash": "h2", "contacts": [{"name": "Mẹ", "number_tails": ["***222"]}]},
    }
    seen = []

    def fetch(device, known_hash):
        seen.append((device, known_hash))
        data = server[device]
        return {**data, "contacts": None} if data["hash"] == known_hash else data

    monkeypatch.setattr(phone_contacts.visioncare_client, "phone_contacts", fetch)

    async def check():
        for device in ("a", "b"):
            with device_ctx.use(device, per_device=True):
                phone_contacts.prefetch(device, hello=True)
                assert phone_contacts.cached(device) is None
                await phone_contacts._refreshing[device]
        with device_ctx.use("a", per_device=False):
            assert phone_contacts.cached("a") is None
        with device_ctx.use("a", per_device=True):
            assert phone_contacts.cached("a") == {"em iu": ("***111",)}
            assert phone_contacts.cached("b") is None
            phone_contacts.prefetch("a")
            await phone_contacts._refreshing["a"]
            assert seen[-1] == ("a", "h1")
            assert phone_contacts.cached("a") == {"em iu": ("***111",)}
            server["a"] = {"hash": "h3", "contacts": [{"name": "Nam", "number_tails": ["***222"]}]}
            phone_contacts._books["a"].expires = 0
            phone_contacts.prefetch("a")
            await phone_contacts._refreshing["a"]
            assert phone_contacts.cached("a") == {"Nam": ("***222",)}
        with device_ctx.use("b", per_device=True):
            assert phone_contacts.cached("b") == {"Mẹ": ("***222",)}

    asyncio.run(check())



def test_contact_added_on_phone_is_known_in_the_next_turn(monkeypatch):
    """Kính thật 17/12: thêm Ngọc Hương lúc 06:00:28, nhắn lúc 06:00:37 vẫn "Không tìm thấy ngọc hương"."""
    from services import phone_contacts

    server = {"hash": "h1", "contacts": [{"name": "em iu", "number_tails": ["***111"]}]}
    down = []

    def fetch(device, known_hash):
        if down:
            raise phone_contacts.visioncare_client.VisionCareAPIError("AB tắt")
        return {**server, "contacts": None} if server["hash"] == known_hash else dict(server)

    monkeypatch.setattr(phone_contacts.visioncare_client, "phone_contacts", fetch)

    async def turn_start():
        phone_contacts.prefetch("moi-them")
        assert "moi-them" in phone_contacts._refreshing
        await phone_contacts._refreshing["moi-them"]

    async def check():
        with device_ctx.use("moi-them", per_device=True):
            phone_contacts.prefetch("moi-them", hello=True)
            await phone_contacts._refreshing["moi-them"]
            server.update(hash="h2", contacts=[*server["contacts"], {"name": "Ngọc Hương", "number_tails": ["***222"]}])
            await turn_start()
            assert "Ngọc Hương" in phone_contacts.cached("moi-them")
            down.append(True)  # AB chớp tắt: giữ danh bạ đang có
            await turn_start()
            assert "Ngọc Hương" in phone_contacts.cached("moi-them")
            # Nối lại (có thể đã đổi ghép đôi) mà AB lỗi: không dùng lại danh bạ cũ, và chưa hỏi dồn dập.
            phone_contacts.prefetch("moi-them", hello=True)
            await phone_contacts._refreshing["moi-them"]
            assert phone_contacts.cached("moi-them") is None
            phone_contacts.prefetch("moi-them")
            assert "moi-them" not in phone_contacts._refreshing

    asyncio.run(check())


def test_sms_verb_misheard_as_nang_does_not_route_to_call(monkeypatch):
    from pipeline import turn
    from services import phone_contacts

    monkeypatch.setattr(phone_contacts, "cached", lambda device: BOOK)
    early = AsyncMock()
    early.decide.return_value = Decision("contact_call")

    async def check():
        with device_ctx.use("s8-sms-stt", per_device=True):
            ctx = final_router.TurnContext("s8-sms-stt", "1", None, asyncio.get_running_loop())
            decision = await turn._decide(ctx, early, "Nàng cho tuấn")
            assert decision.intent == "message_send"
            reply = await final_router.route(ctx, decision, "Nàng cho tuấn")
            assert list(reply.speech) == ["Bạn muốn nhắn cho Tuấn Anh hay Tuấn Khang?"]
            assert not early.decide.await_count
            phone.clear_pending(ctx.device)

    asyncio.run(check())



def test_music_command_does_not_fill_pending_contact_name(route_phone, monkeypatch):
    route, sent = route_phone
    monkeypatch.setattr(phone.llm, "complete_tool", AsyncMock(return_value={
        "contact_heard": "Lan", "contact": "UNKNOWN", "candidates": [],
    }))

    async def check():
        await route("gọi Lan", "contact_call")
        reply = await route("nghề nhạc")
        assert reply.intent == "music_play"
        assert list(reply.speech) == ["Bạn muốn nghe bài gì?"]
        assert not sent

    asyncio.run(check())
