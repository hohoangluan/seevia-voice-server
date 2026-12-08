import time

import config
from pipeline import conversation, device_ctx


def _turn(text, *, age=0):
    return conversation.Turn(time.monotonic() - age, "chat", "A", text, "đáp")


def test_ttl_uses_last_turn(monkeypatch):
    monkeypatch.setattr(config, "CHAT_HISTORY_TTL_SECONDS", 30)
    ledger = conversation.ledger("ctx-ttl")
    ledger.append(_turn("cũ", age=40))
    assert ledger.turns() == ()
    ledger = conversation.ledger("ctx-ttl")
    ledger.append(_turn("đầu", age=20))
    ledger.append(_turn("cuối"))
    assert [turn.user_text for turn in ledger.turns()] == ["đầu", "cuối"]


def test_token_and_turn_caps(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_MAX_TOKENS", _turn("x" * 99).tokens * 2)
    ledger = conversation.ledger("ctx-cap")
    for char in "abc":
        ledger.append(_turn(char * 99))
    assert [turn.user_text[0] for turn in ledger.turns()] == ["b", "c"]
    monkeypatch.setattr(config, "CHAT_HISTORY_TURNS", 1)
    ledger.append(_turn("d"))
    assert [turn.user_text for turn in ledger.turns()] == ["d"]


def test_device_scopes_and_retired_ledger():
    with device_ctx.use("ctx-a"):
        first = conversation.ledger()
        first.append(_turn("kính A"))
    with device_ctx.use("ctx-b"):
        assert conversation.ledger().turns() == ()
        conversation.ledger().append(_turn("kính B"))
    conversation.reset("ctx-a")
    first.append(_turn("callback từ phiên cũ"))
    assert first.turns() == ()
    assert conversation.ledger("ctx-a").turns() == ()
    assert [turn.user_text for turn in conversation.ledger("ctx-b").turns()] == ["kính B"]
