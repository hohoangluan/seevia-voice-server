"""Đo Decision tuần tự, chỉ xuất số liệu. Chạy: python -m tools.eval_decision."""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import ModuleType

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
        self.last_seconds = None
        try:
            response = await client._get_client().post(
                client._url(), json=payload, headers=client._headers(),
            )
            if response.status_code >= 400:
                self.errors[str(response.status_code)] += 1
                self.stopped = response.status_code in (401, 403, 429)
                return None
            answers = client._answers(response.json())
            self.last_seconds = time.monotonic() - start
            self.times.append(self.last_seconds)
            return answers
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


BASELINE = "bc4b70998e73df4c06f1d90ada4f54c0dd19d767"
ROOT = Path(__file__).resolve().parents[1]
AUX = ("needs_image", "ocr_mode", "go_action", "has_destination", "contact_action", "music_action")


def git_file(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT, text=True)


def baseline_client(ref: str) -> ModuleType:
    """Dùng nguyên prompt và schema của commit gốc, cùng config và đường HTTP hiện tại."""
    module = ModuleType("seevia_decision_baseline")
    sys.modules[module.__name__] = module
    exec(compile(git_file(ref, "models/clef/client.py"), "baseline:models/clef/client.py", "exec"), module.__dict__)
    return module


def canonical(intent: str) -> str:
    return {"space": "ask", "ride_confirm": "chat", "ride_quote": "chat"}.get(intent, intent)


def score(samples: list[dict], version: str) -> dict:
    confusion = Counter()
    root_confusion = Counter()
    aux = {key: Counter() for key in AUX}
    variants: dict[str, Counter] = {}
    exact = equivalent = root_correct = 0
    for sample in samples:
        row, prediction = sample["gold"], sample[version]
        gold = row["intent"]
        intent = prediction["intent"]
        exact += intent == gold
        equivalent += canonical(intent) == canonical(gold)
        confusion[gold, intent] += 1
        variant = variants.setdefault(row["variant"], Counter())
        variant.update(total=1, exact=int(intent == gold), equivalent=int(canonical(intent) == canonical(gold)))
        if version == "new":
            root = prediction["root"]
            root_correct += root == row["label"]
            root_confusion[row["label"], root] += 1
            for key in AUX:
                if key in row and (key != "ocr_mode" or row["label"] == "read"):
                    aux[key].update(total=1, correct=int(prediction["aux"].get(key) == row[key]))
    result = {
        "paired": len(samples), "intent_exact": exact, "intent_equivalent": equivalent,
        "variants": variants,
        "intent_confusion": {f"{gold} → {pred}": n for (gold, pred), n in sorted(confusion.items())},
        **percentiles([sample[version]["seconds"] for sample in samples]),
    }
    if version == "new":
        result.update(root_correct=root_correct, aux=aux, root_confusion={
            f"{gold} → {pred}": n for (gold, pred), n in sorted(root_confusion.items())
        })
    else:
        result["intent_legacy_exact"] = sum(
            s[version]["intent"] == s["gold"].get("legacy_intent", s["gold"]["intent"]) for s in samples
        )
    return result


def new_prediction(answers: dict, device: dict) -> dict:
    result = client.decode(answers, device)
    aux = {}
    for key in AUX:
        answer = answers.get(key) or {}
        if key in ("needs_image", "has_destination"):
            value = client._noul(answer)
            aux[key] = None if value is None else value >= 0.5
        else:
            aux[key] = answer.get("choice")
    return {"intent": result.intent if result is not None else "", "aux": aux,
            "root": (answers.get("intent") or {}).get("choice", "")}


async def main(args: argparse.Namespace) -> None:
    require_google()
    rows = read_jsonl(args.gold)
    baseline = baseline_client(args.baseline_ref)
    reference = {
        row["id"]: row for row in map(json.loads, git_file(args.baseline_ref, f"data/intent/{args.gold.name}").splitlines())
    }
    meter = DecisionMeter(2 * len(rows), args.rpm)
    attempts, errors = Counter(), Counter()
    samples = []
    recent = ()
    if args.with_context:
        from pipeline.conversation import Turn

        recent = (
            Turn(0, "ocr", "B", "Đọc bảng giờ", "Thứ ba phòng họp mở từ chín giờ."),
            Turn(1, "space", "A", "Tả căn phòng", "Bên phải có chiếc ghế xanh."),
        )
    try:
        for index, row in enumerate(rows):
            old = reference[row["id"]]
            if row["text"] != old["text"]:
                raise ValueError(f"Câu gold khác baseline: {row['id']}")
            pair = {"gold": row}
            order = ("old", "new") if index % 2 == 0 else ("new", "old")
            for version in order:
                module, device = (baseline, old["device"]) if version == "old" else (client, row["device"])
                attempts[version] += 1
                answers = await meter.ask(module._payload(row["text"], device, recent))
                if answers is None:
                    errors[version] += 1
                    if meter.stopped:
                        break
                    continue
                prediction = ({"intent": (answers.get("intent") or {}).get("choice", "")}
                              if version == "old" else new_prediction(answers, device))
                pair[version] = {**prediction, "seconds": meter.last_seconds}
            if "old" in pair and "new" in pair:
                samples.append(pair)
            if meter.stopped:
                break
    finally:
        await client.close()
    print(json.dumps({
        "gold": str(args.gold), "baseline_ref": args.baseline_ref, "total": len(rows), "rpm": args.rpm,
        "stopped": meter.stopped, "requests": meter.calls, "http_errors": dict(meter.errors),
        "attempts": attempts, "errors": errors, "old": score(samples, "old"), "new": score(samples, "new"),
        "rows": [{"id": p["gold"]["id"], "old": p["old"], "new": p["new"]} for p in samples],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("data/intent/gold_test.jsonl"))
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--with-context", action="store_true")
    parser.add_argument("--rpm", type=int, choices=range(1, 21), default=20, metavar="1–20")
    asyncio.run(main(parser.parse_args()))
