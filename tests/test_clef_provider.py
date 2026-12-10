"""Bộ phân loại kiểu Clef chạy được trên Cloudflare (Clef) hoặc Google (Gemini Decision 1) — cùng questions."""

import json

import config
from models.clef import client


def test_cloudflare_payload_and_answers(monkeypatch):
    monkeypatch.setattr(config, "CLEF_PROVIDER", "cloudflare")
    monkeypatch.setattr(config, "CLOUDFLARE_ACCOUNT_ID", "acc")
    monkeypatch.setattr(config, "CLOUDFLARE_API_TOKEN", "tok")
    body = client._payload("gọi cho mẹ", {"music_playing": True})
    assert body["model"] == config.CLEF_MODEL
    assert body["state"]["bối_cảnh_thiết_bị"]["đang_phát_nhạc"] is True
    assert "/ai/run/" in client._url() and client._headers() == {"Authorization": "Bearer tok"}
    assert client._answers({"result": {"answers": {"intent": 1}}}) == {"intent": 1}


def test_google_decision_payload_and_answers(monkeypatch):
    monkeypatch.setattr(config, "CLEF_PROVIDER", "google")
    monkeypatch.setattr(config, "DECISION_API_KEY", "gk")
    assert client.available()
    body = client._payload("gọi cho mẹ", {"navigating": True})
    assert body["model"] == config.DECISION_MODEL and "state" not in body
    state = json.loads(body["input"])  # Decision nhận chữ: gửi JSON của đúng state Clef
    assert state["câu_lệnh_của_người_khiếm_thị"] == "gọi cho mẹ"
    assert state["bối_cảnh_thiết_bị"]["đang_chỉ_đường"] is True
    assert body["questions"]["intent"]["criteria"] == client.LABELS
    assert client._url() == config.DECISION_URL and client._headers() == {"x-goog-api-key": "gk"}
    assert client._answers({"answers": {"intent": 2}}) == {"intent": 2}


def test_google_without_key_not_available(monkeypatch):
    monkeypatch.setattr(config, "CLEF_PROVIDER", "google")
    monkeypatch.setattr(config, "DECISION_API_KEY", "")
    assert not client.available()


def test_recent_and_followup_for_both_providers(monkeypatch):
    from pipeline import conversation

    recent = [
        conversation.Turn(0, "money", "B", "x", "bỏ lượt này"),
        conversation.Turn(1, "ocr", "B", "đọc văn bản", "", "Biển thử với dòng dài " * 100),
        conversation.Turn(2, "space", "A", "tả cảnh", "Có ghế ở trái.\nCó bàn ở phải."),
    ]
    for provider in ("cloudflare", "google"):
        monkeypatch.setattr(config, "CLEF_PROVIDER", provider)
        payload = client._payload("còn cái bên trái?", {}, recent)
        state = json.loads(payload["input"]) if provider == "google" else payload["state"]
        summary = state["lượt_trước"]
        assert len(summary) == 2 and summary[-1].startswith("space:")
        assert "\n" not in "".join(summary)
        assert len(json.dumps(summary, ensure_ascii=False)) <= 900
        assert payload["questions"]["followup"]["type"] == "noul"


def test_missing_or_invalid_followup_preserves_intent(monkeypatch):
    import asyncio

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"answers": {
                "intent": {"choice": "ask", "confidence": 0.9},
                **extra,
            }}

    class Client:
        async def post(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(config, "CLEF_PROVIDER", "google")
    monkeypatch.setattr(config, "DECISION_API_KEY", "test")
    monkeypatch.setattr(client, "_get_client", Client)
    for extra, expected in (
        ({}, None),
        ({"followup": {"noul": "sai"}}, None),
        ({"followup": {"noul": float("nan")}}, None),
        ({"followup": {"noul": 0}}, 0.0),
        ({"followup": {"noul": 0.85}}, 0.85),
    ):
        result = asyncio.run(client.classify("hỏi thử"))
        assert result.intent == "chat"
        assert result.followup == expected


def test_grouped_answers_reach_existing_intents(monkeypatch):
    monkeypatch.setattr(config, "ASK_WEB_TOOL", False)
    assert set(client.LABELS) == {"ask", "read", "go", "contact", "music", "find"}
    cases = [
        ("ask", {"needs_image": {"noul": 1}}, {}, "ask", "read"),
        ("read", {"ocr_mode": {"choice": "money"}}, {}, "money", "read"),
        ("read", {"ocr_mode": {"choice": "reread"}}, {}, "ocr", "reread"),
        ("go", {"go_action": {"choice": "question"}}, {}, "hazard", "read"),
        ("go", {"go_action": {"choice": "start"}, "has_destination": {"noul": 1}}, {}, "nav_start", "read"),
        ("go", {"go_action": {"choice": "start"}, "has_destination": {"noul": 0}}, {}, "alert_on", "read"),
        ("go", {"go_action": {"choice": "stop"}}, {"navigating": True}, "nav_stop", "read"),
        ("go", {"go_action": {"choice": "stop"}}, {"alerting": True}, "alert_off", "read"),
        ("contact", {"contact_action": {"choice": "message_send", "confidence": 0.8}}, {}, "message_send", "read"),
        ("contact", {}, {}, "chat", "read"),
        ("music", {"music_action": {"choice": "volume", "confidence": 0.7}}, {}, "music_volume", "read"),
        ("find", {}, {}, "find", "read"),
    ]
    for root, aux, device, intent, mode in cases:
        answers = {"intent": {"choice": root, "confidence": 0.95}, **aux}
        result = client.decode(answers, device)
        assert (result.intent, result.ocr_mode) == (intent, mode)
        if root in ("contact", "music") and aux:
            assert result.confidence == next(iter(aux.values()))["confidence"]


def test_web_question_only_in_decision_in_legacy_mode(monkeypatch):
    answers = {"intent": {"choice": "ask", "confidence": 0.9}, "needs_web": {"noul": 1}}
    for enabled in (False, True):
        monkeypatch.setattr(config, "ASK_WEB_TOOL", enabled)
        assert ("needs_web" in client._questions()) is not enabled
        assert client.decode(answers).needs_web is not enabled
