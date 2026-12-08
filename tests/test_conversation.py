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


def test_record_all_lanes_and_callback_to_original_turn():
    from pipeline.reply import Reply

    ledger = conversation.ledger("ctx-record")
    for intent, lane, say in (
        ("space", "A", "Ghế ở bên trái."),
        ("ocr", "B", "Cửa mở từ tám giờ."),
        ("money", "B", "Hai mươi nghìn đồng."),
        ("alert_off", "C", ""),
        ("nav_start", "D", "Đang tìm đường."),
        ("music_play", "D", "Đang tìm bài."),
    ):
        capture = conversation.Capture(ledger, "câu thử")
        capture.record(Reply(
            speech=[say] if say else [], intent=intent, lane=lane,
            params={"destination": "Điểm thử", "image": b"test"} if intent == "nav_start" else
                   {"song": "Mưa thử"} if intent == "music_play" else {},
            awaits_action=lane == "D",
        ))
        if intent == "nav_start":
            nav_capture = capture
    nav_capture.resolve("Đã tìm thấy đường.", "success")
    nav_capture.resolve("Hết thời gian chờ.", "RESULT_TIMEOUT", provisional=True)
    turns = {item.intent: item for item in ledger.turns()}
    assert turns["space"].result == "Ghế ở bên trái."
    assert turns["ocr"].result == "Cửa mở từ tám giờ."
    assert turns["money"].result == "Hai mươi nghìn đồng."
    assert turns["alert_off"].result == "success"
    assert "Điểm thử" in turns["nav_start"].result
    assert "Đã tìm thấy đường." in turns["nav_start"].result
    assert "image" not in turns["nav_start"].result
    assert "Mưa thử" in turns["music_play"].result
    assert "pending" in turns["music_play"].result


def test_live_and_interrupted_stream():
    from pipeline.reply import Reply

    def interrupted():
        yield "Phần đầu"
        raise RuntimeError

    ledger = conversation.ledger("ctx-live")
    broken = Reply(speech=interrupted(), intent="space", lane="A")
    conversation.Capture(ledger, "bị ngắt").record(broken)
    assert next(iter(broken.speech)) == "Phần đầu"
    assert ledger.turns() == ()
    live = Reply(live="ocr", intent="ocr", lane="B")
    capture = conversation.Capture(ledger, "đọc giúp")
    capture.record(live)
    capture.resolve("Chữ đọc từ ảnh mới.", "success", spoken=True)
    assert ledger.turns()[-1].result == ledger.turns()[-1].reply_text == "Chữ đọc từ ảnh mới."



def test_cancelled_pending_action_updates_result():
    from pipeline import pending_action
    from pipeline.reply import Reply

    device = "ctx-cancel-action"
    book = conversation.ledger(device)
    turn = conversation.Capture(book, "Mở nhạc")
    turn.record(Reply(speech=["Đang mở bài thử."], intent="music_play", lane="D", awaits_action=True))
    pending_action.schedule(
        device, None, lambda: None, label="music_play",
        on_cancel=lambda: turn.resolve("", "cancelled"),
    )
    assert pending_action.cancel(device, "lượt mới")
    assert book.turns()[-1].status == "cancelled"
