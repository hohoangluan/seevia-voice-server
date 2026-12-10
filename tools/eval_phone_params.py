"""Đo cặp JSON/tool làn D qua 9router (`--branch alt`) hoặc nhánh chính (`--branch primary`, vd. LLM_PROVIDER=cloudflare),
dùng nhãn gold và danh bạ giả."""

import argparse
import asyncio
import json
import logging
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import config
from lanes import phone, phone_tools
from models.llm import client as llm
from services import contacts, usage
from tools.eval_intent import _pct

DATA = Path(__file__).resolve().parents[1] / "data" / "intent"


class RateLimited(RuntimeError):
    """Dừng phép đo ngay khi 9router trả 429."""


def _read(filename: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / filename).read_text().splitlines() if line.strip()]


def _norm(value: str) -> str:
    # Cùng tiêu chí của phép đo 98/102 ở 2eef3a9, khớp cả dấu và toàn bộ chuỗi.
    return " ".join(re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", value.casefold())).split())


def _fake_book(gold: list[dict]) -> list[dict]:
    names = sorted({r["params"]["contact_name"] for r in gold if r["params"].get("contact_name")})
    groups = {}
    for name in names:
        groups.setdefault(_norm(name), []).append(name)
    return [{"display_name": names[0], "aliases": names[1:]} for names in groups.values()]


def _scores(row: dict, params: dict, groups: list[tuple[str, ...]]) -> dict:
    slots = phone_tools.extraction_slots(row["label"])
    expected = row["params"]
    got_name, want_name = params.get("contact_name", ""), expected.get("contact_name", "")
    picked = phone._matching_contact(got_name, groups, allow_phon=False)
    wanted = phone._matching_contact(want_name, groups, allow_phon=False)
    unknown = row.get("unknown_contact", False)
    wrong_slots = [slot for slot in slots if _norm(expected.get(slot, "")) != _norm(params.get(slot, ""))]
    return {
        "đúng": not wrong_slots,
        "số_trường_sai": len(wrong_slots),
        "hỏi_tên": "contact_name" in slots and not got_name,
        "nhầm_người_trong_danh_bạ": bool(picked - wanted),
        "người_lạ": unknown,
    }


async def run(seed: int, limit: int | None = None, branch: str = "alt") -> dict:
    gold = [r for file in ("gold_dev.jsonl", "gold_test.jsonl") for r in _read(file) if r.get("params")]
    gold = [{**row, "label": row.get("intent", row["label"])} for row in gold]
    if not gold or any(not phone_tools.extraction_slots(row["label"]) for row in gold):
        raise SystemExit("Bộ gold có tham số ngoài làn D hoặc không có dữ liệu.")
    if branch == "alt":
        if len(llm._alt_order) != 1:
            raise SystemExit("Phép đo cần đúng một URL 9router nhánh alt.")
        url = urlsplit(llm._alt_order[0])
        if url.hostname not in {"127.0.0.1", "localhost"} or url.port != 20128:
            raise SystemExit("Phép đo chỉ gọi 9router cục bộ trên cổng 20128.")

    unknown = _read("params_unknown_contact.jsonl")
    rows = list(enumerate([*gold, *unknown], start=1))
    random.Random(seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    fake_book = _fake_book(gold)
    groups = contacts._groups(fake_book)
    if any(phone._matching_contact(row["unknown_contact"], groups) for row in unknown):
        raise SystemExit("Có ca người lạ trùng danh bạ giả.")
    samples = {name: [] for name in ("JSON", "tool")}
    calls = Counter()
    active = "làm ấm"
    stopped = False

    async def count_response(response):
        calls[active, response.status_code] += 1
        if response.status_code == 429:
            raise RateLimited

    try:
        with (
            patch.object(config, "LLM_ROUTE", f"extract={branch}"),
            patch.object(config, "LLM_FALLBACK", False),
            patch.object(config, "VISIONCARE_HOST_URL", "http://ab-gia.invalid"),
            patch.object(contacts.visioncare_client, "contacts", lambda timeout: fake_book),
            patch.object(contacts, "_set_hotwords"),
            patch.object(contacts, "_TTL_S", float("inf")),
            patch.object(usage, "emit"),
        ):
            http = (llm._alt_client if branch == "alt" else llm._client).get()
            http.event_hooks["response"].append(count_response)
            try:
                # Hai cách dùng cùng pool HTTP, cache đã có từ trước lượt trích.
                await contacts.names()
                await (llm._probe_alt(llm._alt_order[0]) if branch == "alt" else llm._probe(llm._order[0]))
                for step, (seq, row) in enumerate(rows):
                    pair = {}
                    order = ("JSON", "tool") if step % 2 == 0 else ("tool", "JSON")
                    for active in order:
                        with patch.object(config, "LLM_EXTRACT_TOOLS", active == "tool"):
                            started = time.perf_counter()
                            params = await phone.extract(row["label"], row["text"])
                            elapsed = (time.perf_counter() - started) * 1000
                        pair[active] = {"lượt": seq, "ms": round(elapsed, 2), **_scores(row, params, groups)}
                    for arm, result in pair.items():
                        samples[arm].append(result)
                    if len(samples["JSON"]) % 20 == 0:
                        print(f"Đã đo {len(samples['JSON'])} cặp.", flush=True)
            finally:
                http.event_hooks["response"].remove(count_response)
    except RateLimited:
        stopped = True
    finally:
        await llm.close()

    return {
        "seed": seed,
        "nhánh": branch,
        "model": config.LLM_ALT_MODEL if branch == "alt" else config.LLM_MODEL,
        "dừng_429": stopped,
        "http": {f"{arm} {status}": n for (arm, status), n in calls.items()},
        "tổng_hợp": {arm: _summarize(results) for arm, results in samples.items()},
        "theo_lượt": samples,
    }


def _summarize(results: list[dict]) -> dict:
    gold = [r for r in results if not r["người_lạ"]]
    unknown = [r for r in results if r["người_lạ"]]
    latencies = [r["ms"] for r in gold]
    unknown_latencies = [r["ms"] for r in unknown]
    return {
        "gold": len(gold),
        "gold_đúng": sum(r["đúng"] for r in gold),
        "nhầm_người_gold": sum(r["nhầm_người_trong_danh_bạ"] for r in gold),
        "người_lạ": len(unknown),
        "người_lạ_hỏi_tên": sum(r["hỏi_tên"] for r in unknown),
        "người_lạ_gán_nhầm": sum(r["nhầm_người_trong_danh_bạ"] for r in unknown),
        "p50_ms": round(_pct(latencies, 0.5), 2),
        "p90_ms": round(_pct(latencies, 0.9), 2),
        "người_lạ_p50_ms": round(_pct(unknown_latencies, 0.5), 2),
        "người_lạ_p90_ms": round(_pct(unknown_latencies, 0.9), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=1208)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--branch", choices=("alt", "primary"), default="alt")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    result = asyncio.run(run(args.seed, args.limit, args.branch))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "theo_lượt"}, ensure_ascii=False, indent=2))
    if result["dừng_429"]:
        raise SystemExit(429)


if __name__ == "__main__":
    main()
