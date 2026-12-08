import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

import config
from models.search import client
from pipeline import conversation, speech
from pipeline.reply import Reply


async def _pieces(*chunks):
    for chunk in chunks:
        yield chunk


def test_stream_tags_are_removed_before_speech_and_ledger():
    device = "n4-stream-tags"

    async def run():
        reply = Reply(intent="chat", lane="A", speech=speech.sync_iter(
            _pieces("Có <USER", "REQUEST>chữ", "</USER", "REQUEST> và 2 <", " 3, <abc>, <AB> và <"),
            asyncio.get_running_loop(),
        ))
        book = conversation.ledger(device)
        conversation.Capture(book, "Có gì?").record(reply)
        spoken = await asyncio.to_thread(lambda: "".join(reply.speech))
        return spoken, book.turns()[-1].reply_text

    expected = "Có chữ và 2 < 3, <abc>, <AB> và <"
    assert asyncio.run(run()) == (expected, expected)


def test_live_fixed_text_and_split_tags_are_filtered_before_tts(monkeypatch):
    heard = []

    def synthesize(chunks):
        heard.extend(chunks)
        yield b"audio"

    monkeypatch.setattr(speech.tts, "synthesize_text_stream", synthesize)
    monkeypatch.setattr(speech.tts, "encode_adpcm", iter)

    async def run():
        return [chunk async for chunk in speech.adpcm_stream(
            ["Tiền <", "SOME_TAG>rõ</SOME_", "TAG>. Hai < ba."]
        )]

    assert asyncio.run(run()) == [b"audio"]
    assert "".join(heard) == "Tiền rõ. Hai < ba."


@pytest.mark.parametrize("query", [
    "Bây giờ ở thành phố New York bên Mỹ là mấy giờ?",
    "Hiện tại mấy giờ ở New York?",
])
def test_new_york_clock_uses_iana_time_without_network(monkeypatch, query):
    def unexpected_network():
        pytest.fail("Giờ New York xác định được tại chỗ")

    monkeypatch.setattr(config, "SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr(client._client, "get", unexpected_network)
    before = datetime.now(ZoneInfo("America/New_York"))
    rows = asyncio.run(client.search(query))
    after = datetime.now(ZoneInfo("America/New_York"))
    assert rows and "New York" in rows[0]["title"]
    assert any(f"{now.hour} giờ {now.minute} phút" in rows[0]["snippet"] for now in (before, after))


def test_web_timeout_keeps_existing_unavailable_response(monkeypatch):
    class SlowClient:
        async def get(self, url, *, params):
            await asyncio.sleep(10)

    monkeypatch.setattr(config, "SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr(config, "SEARCH_TIMEOUT_S", 0.01)
    monkeypatch.setattr(client._client, "get", SlowClient)
    assert asyncio.run(client.search("Sáng mai ở New York mấy giờ mở cửa?")) is None
