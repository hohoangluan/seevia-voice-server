"""Thống kê các chức năng còn lại (Task 13): tiền (`money_decided`/`money_uncertain`), chat
(`needs_web_decided` + `needs_web:<chủ đề>`), tìm đồ/mô tả/hỏi ảnh ("không thấy" -> failed), nhạc, phủ intent, riêng tư.
"""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

import config
import schemas
from lanes import general
from pipeline import final_router, image_quality, intent_early, usage_turn
from pipeline.intent_early import Decision
from pipeline.reply import Reply
from pipeline.usage_tasks import tracker
from services import usage
from tests.test_reading_quality import jpeg as _jpeg

DEV = "dev-money"


@pytest.fixture
def events(monkeypatch):
    out: list[dict] = []
    real_emit = usage.emit

    def capture(etype, **fields):
        out.append({"type": etype, **{k: v for k, v in fields.items() if v is not None}})
        return real_emit(etype, **fields)

    monkeypatch.setattr(usage, "emit", capture)
    monkeypatch.setattr(final_router, "_sync", lambda ctx, agen: agen)  # SyncIter cần loop của lượt thật
    tracker.reset()
    usage_turn.reset_for_tests()
    yield out
    tracker.reset()
    usage_turn.reset_for_tests()


def _of(events, etype, **match):
    return [e for e in events if e["type"] == etype and all(e.get(k) == v for k, v in match.items())]


def _signals(events, attempt_id):
    return sorted((s["signal"], s.get("reason_code") or "") for s in _of(events, "attempt_signal", attempt_id=attempt_id))


class _Warmer:
    def session(self, mode, params=None):
        return SimpleNamespace(token="tok-f")


def _ctx(single_shot=True):
    async def image():
        jpeg = _jpeg(800)
        return SimpleNamespace(jpeg=jpeg, llm_jpeg=lambda: jpeg)

    ctx = final_router.TurnContext(DEV, "usage-feature", _Warmer(), None)
    ctx.single_shot = single_shot
    ctx.image = image
    return ctx


def _turn(route, consume=True):
    """Một lượt: giữ chỗ -> route (cùng ngữ cảnh, như pipeline/turn.py) -> mở -> đọc hết lời đáp -> kính báo played."""
    attempt = usage_turn.begin(DEV, time.monotonic(), transport="ws")
    reply = asyncio.run(route())
    usage_turn.routed(attempt, reply)
    if consume:
        asyncio.run(_drain(reply.speech))
        usage_turn.played(attempt, None, {})
    return attempt, reply


async def _drain(speech):
    if hasattr(speech, "__aiter__"):
        return [piece async for piece in speech]
    return list(speech)


def _money(monkeypatch, answer):
    async def generated(intent, text, image, **_):
        assert intent == "money"
        yield answer

    monkeypatch.setattr(general, "answer", generated)
    return lambda: final_router._lane_b(_ctx(), Decision("money"), "đọc tiền")


def _finished(events, attempt_id):
    (fin,) = _of(events, "attempt_finished", attempt_id=attempt_id)
    return fin


# ── tiền ─────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("answer,status,signals", [
    ("40 nghìn đồng. Hai tờ 10 nghìn, một tờ 20 nghìn.", "success", [("money_decided", "")]),
    ("Chưa đọc được tờ nào, bạn đưa lại gần hơn nhé.", "failed", [("money_decided", ""), ("money_uncertain", "UNREADABLE")]),
    ("Không thấy tiền.", "failed", [("money_decided", ""), ("money_uncertain", "UNREADABLE")]),
])
def test_money_answer_is_judged_without_recording_the_amount(monkeypatch, events, answer, status, signals):
    attempt, reply = _turn(_money(monkeypatch, answer))
    assert reply.live is None
    assert _finished(events, attempt)["status"] == status
    assert _signals(events, attempt) == signals
    dumped = json.dumps(events, ensure_ascii=False)
    assert "nghìn" not in dumped and "tờ" not in dumped


def test_unreadable_money_photo_never_reaches_the_model(monkeypatch, events):
    monkeypatch.setattr(general, "answer", lambda *a, **k: pytest.fail("Ảnh hỏng không được gửi tới model"))
    ctx = _ctx()

    async def image():
        return SimpleNamespace(jpeg=b"bad jpeg")

    ctx.image = image
    attempt, _ = _turn(lambda: final_router._lane_b(ctx, Decision("money"), "đọc tiền"))
    assert _finished(events, attempt)["status"] == "rejected_image"


# ── chat ─────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,topic", [
    ("thời tiết hôm nay thế nào", "weather"),
    ("ngày mai trời có mưa không", "weather"),
    ("giá vàng hôm nay bao nhiêu", "price"),
    ("tỷ giá đô la", "price"),
    ("có tin tức gì mới không", "news"),
    ("đọc tin thời sự", "news"),
    ("tỉ số trận tối qua", "sports"),
    ("lịch thi đấu của việt nam", "sports"),
    ("lịch chiếu phim tối nay", "schedule"),
    ("siêu thị mấy giờ mở cửa", "schedule"),
    ("nhà thuốc gần đây ở đâu", "other"),
    ("kể chuyện cười đi", "other"),
])
def test_web_topic(text, topic):
    assert intent_early.web_topic(text) == topic


def test_chat_needs_web_rate_inputs(monkeypatch, events):
    monkeypatch.setattr(config, "ASK_WEB_TOOL", False)  # canh đường tra mạng cũ (needs_web)
    async def fake_answer(intent, text, image=None, search=None, search_failed=False, *, history=None):
        yield "Trả lời.\n"

    monkeypatch.setattr(general, "answer", fake_answer)
    monkeypatch.setattr(final_router.search, "available", lambda: False)
    ctx = _ctx()
    web, _ = _turn(lambda: final_router._lane_a(ctx, Decision("chat", needs_web=True), "thời tiết hôm nay thế nào"))
    plain, _ = _turn(lambda: final_router._lane_a(ctx, Decision("chat"), "kể chuyện cười đi"))
    assert _signals(events, web) == [("needs_web", "weather"), ("needs_web_decided", "")]
    assert _signals(events, plain) == [("needs_web_decided", "")]
    assert _finished(events, web)["status"] == _finished(events, plain)["status"] == "success"
    assert "thời tiết" not in json.dumps(events, ensure_ascii=False)


# ── mô tả / hỏi ảnh / hỏi vật cản ──────────────────────────────────────────────────

@pytest.mark.parametrize("intent,first,status,code", [
    ("ask", "Không đọc được ngày, chữ bị mờ.", "failed", "UNREADABLE"),
    ("ask", "Không thấy ai trước mặt bạn.", "success", None),  # một câu trả lời thật, không phải ảnh hỏng
    ("space", "Tôi không nhìn rõ, ảnh quá tối.", "failed", "UNREADABLE"),
    ("hazard", "Không thấy vật cản phía trước, đường thông.", "success", None),
    ("hazard", "Không nhìn rõ phía trước, ảnh bị mờ.", "failed", "UNREADABLE"),
])
def test_unreadable_image_is_failed(monkeypatch, events, intent, first, status, code):
    async def fake_answer(intent_, text, image=None, search=None, search_failed=False, *, history=None):
        yield first + "\n"
        yield "Câu sau."

    monkeypatch.setattr(general, "answer", fake_answer)
    monkeypatch.setattr(image_quality, "reject_reason", lambda intent_, jpeg: None)
    ctx = _ctx()
    attempt, _ = _turn(lambda: final_router._lane_a(ctx, Decision(intent), "câu lệnh"))
    fin = _finished(events, attempt)
    assert (fin["status"], fin.get("error_code")) == (status, code)
    # Không thấy -> câu đã gợi ý chụp lại: tác vụ còn mở để lượt sau ghép vào.
    assert (_of(events, "task_finished") == []) == (status == "failed")


def test_judge_only_reads_first_sentence():
    assert usage_turn.judge("ask", "Có chìa khoá bên trái. Không nhìn rõ cái ví.") is None
    assert usage_turn.judge("chat", "Không thấy.") is None  # chat không chấm


# ── nhạc / phủ intent ────────────────────────────────────────────────────────────────────────

def test_music_song_not_found_error_code(events):
    attempt = usage_turn.begin(DEV, time.monotonic(), transport="ws")
    usage_turn.routed(attempt, Reply(intent="music_play", lane="D", awaits_action=True))
    usage_turn.played(attempt, None, {})
    usage_turn.phone_result(attempt, {"request_state": "failed", "error": {"code": "SONG_NOT_FOUND"}})
    (start,) = _of(events, "attempt_started", attempt_id=attempt)
    assert start["feature"] == "music"
    fin = _finished(events, attempt)
    assert (fin["status"], fin["error_code"]) == ("failed", "SONG_NOT_FOUND")
    assert ("reprompt", "missing_slot") in _signals(events, attempt)


def test_every_intent_maps_to_feature_or_none():
    intents = {v for k, v in vars(schemas.Intent).items() if k.isupper()} | set(intent_early.LANE)
    for intent in intents:
        assert (usage_turn.feature_for(intent) is None) == (intent in usage_turn.NOT_MEASURED), intent
    assert set(usage_turn.NOT_MEASURED) <= intents
    assert usage_turn.INDEPENDENT == {"emergency_call"}
    assert config.USAGE_MERGE_WINDOW_S == 60
