"""Đo Decision tuần tự, chỉ xuất số liệu. Chạy: python -m tools.eval_decision."""

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from models.clef import client


def percentiles(values: list[float]) -> dict:
    values = sorted(values)
    return {
        f"p{p}_ms": round(values[max(0, (len(values) * p + 99) // 100 - 1)] * 1000, 1)
        if values else None
        for p in (50, 90)
    }


class DecisionMeter:
    def __init__(self, limit: int, rpm: int = 36):
        self.limit = limit
        self.interval = 60 / rpm
        self.next_at = 0.0
        self.calls = 0
        self.stopped = False
        self.errors = Counter()
        self.times: list[float] = []

    async def ask(self, payload: dict) -> dict | None:
        if self.stopped or self.calls >= self.limit:
            return None
        await asyncio.sleep(max(0.0, self.next_at - time.monotonic()))
        start = time.monotonic()
        self.next_at = start + self.interval
        self.calls += 1
        try:
            response = await client._get_client().post(
                client._url(), json=payload, headers=client._headers(),
            )
            self.times.append(time.monotonic() - start)
            if response.status_code >= 400:
                self.errors[str(response.status_code)] += 1
                self.stopped = response.status_code in (401, 403, 429)
                return None
            return client._answers(response.json())
        except Exception as exc:
            self.errors[type(exc).__name__] += 1
            return None

    def stats(self) -> dict:
        return {"requests": self.calls, "errors": dict(self.errors), **percentiles(self.times)}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require_google() -> None:
    if not client._google() or not client.available():
        raise SystemExit("Thiếu cấu hình Gemini Decision 1.")


async def main(args: argparse.Namespace) -> None:
    require_google()
    rows = read_jsonl(args.gold)
    meter = DecisionMeter(min(149, len(rows)), args.rpm)
    correct = answered = 0
    try:
        for row in rows:
            if meter.stopped or meter.calls >= meter.limit:
                break
            if args.with_context:
                from pipeline.conversation import Turn

                recent = (
                    Turn(0, "ocr", "B", "Đọc bảng giờ", "Thứ ba phòng họp mở từ chín giờ."),
                    Turn(1, "space", "A", "Tả căn phòng", "Bên phải có chiếc ghế xanh."),
                )
                payload = client._payload(row["text"], row["device"], recent)
            else:
                payload = client._payload(row["text"], row["device"])
            answers = await meter.ask(payload)
            intent = (answers or {}).get("intent", {})
            answered += bool(intent.get("choice"))
            correct += intent.get("choice") == row["label"]
    finally:
        await client.close()
    print(json.dumps({"total": len(rows), "answered": answered, "correct": correct, **meter.stats()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("data/intent/gold_test.jsonl"))
    parser.add_argument("--with-context", action="store_true")
    parser.add_argument("--rpm", type=int, choices=range(1, 41), default=36, metavar="1–40")
    asyncio.run(main(parser.parse_args()))
