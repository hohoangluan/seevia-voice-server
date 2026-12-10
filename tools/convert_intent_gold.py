"""Chuyển gold_dev/gold_test sang sáu nhãn. Chạy: python -m tools.convert_intent_gold."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "intent"


def convert(row: dict) -> dict:
    if "intent" in row:
        return row
    row = {**row, "device": dict(row["device"])}
    original = row["label"]
    intent = original
    row["device"].pop("ride_quote_pending", None)
    if original in ("ride_quote", "ride_confirm"):
        intent = "chat"
        row.update(params={}, needs_web=False, legacy_intent=original)
    row["intent"] = intent
    if intent in ("chat", "ask", "space"):
        row.update(label="ask", needs_image=intent != "chat")
    elif intent in ("ocr", "money"):
        row.update(label="read", ocr_mode="money" if intent == "money" else row["ocr_mode"])
    elif intent in ("nav_start", "alert_on", "nav_stop", "alert_off", "hazard"):
        action = {
            "nav_start": "start", "alert_on": "start", "nav_stop": "stop",
            "alert_off": "stop", "hazard": "question",
        }[intent]
        row.update(label="go", go_action=action)
        if action == "start":
            row["has_destination"] = intent == "nav_start"
    elif intent in ("contact_call", "message_send", "message_read", "emergency_call"):
        action = {"contact_call": "call", "emergency_call": "emergency"}.get(intent, intent)
        row.update(label="contact", contact_action=action)
    elif intent.startswith("music_"):
        row.update(label="music", music_action=intent.removeprefix("music_"))
    elif intent != "find":
        raise ValueError(f"Nhãn gold chưa có ánh xạ: {intent}")
    return row


def main() -> None:
    for split in ("dev", "test"):
        path = DATA / f"gold_{split}.jsonl"
        rows = [convert(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


if __name__ == "__main__":
    main()
