"""Chấm lượt cuối trên chuỗi hội thoại tổng hợp, ghi số lượng và độ trễ."""

import argparse
import asyncio
import json
import logging
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import config
from handlers import chat
from lanes import general, ocr_live, phone
from models import clef, llm
from models.clef import client
from pipeline import device_ctx, final_router, intent_early
from services import contacts
from tools.eval_decision import DecisionMeter, read_jsonl, require_google


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


async def evaluate(row: dict, answers: dict, baseline: bool, turns) -> dict:
    decision = answers["intent"]
    label = decision["choice"]
    mode = (answers.get("ocr_mode") or {}).get("choice", "read")
    rule = intent_early.keyword_rule(row["query"])
    if label in ("ask", "ocr") and rule and rule[0] == "ocr":
        label, mode = rule
    result = intent_early.Decision(label, mode, backend="clef", confidence=decision.get("confidence", 0))

    ctx = final_router.TurnContext(device_ctx.current.get(), row["id"], None, asyncio.get_running_loop())
    ctx.single_shot = True
    if baseline:
        for entry in row["turns"]:
            if entry["intent"] == "chat":
                chat.history().append((entry["user"], entry["reply"], time.monotonic()))
            elif entry["intent"] == "ocr":
                ocr_live._remember(ctx.device, entry["result"])
    else:
        from pipeline import conversation

        ctx.context_turns = turns
        result.followup = client._followup(answers.get("followup"))
        if result.lane == "D" and conversation.is_followup(result.followup):
            ctx.phone_context = conversation.context_for(result.intent, result.followup, turns)

    generated = ""
    prompt_touched_history = False
    avoided = [normalized(item) for item in row["avoid"]]
    original = general.llm.stream_chat

    def observe(messages, *args, **kwargs):
        nonlocal prompt_touched_history
        prompt = normalized(json.dumps(messages, ensure_ascii=False))
        prompt_touched_history |= any(mark in prompt for mark in avoided)
        return original(messages, *args, **kwargs)

    general.llm.stream_chat = observe
    try:
        if label in ("contact_call", "message_send"):
            params = await final_router._params(ctx, label, row["query"])
            if label == row["intent"]:
                generated = params.get("contact_name", "")
                if label == "message_send" and not params.get("text"):
                    generated = ""
        elif result.lane in ("A", "B"):
            reply = await final_router.route(ctx, result, row["query"])
            generated = "".join(await asyncio.to_thread(list, reply.speech))
    finally:
        general.llm.stream_chat = original

    generated = normalized(generated)
    expected = [normalized(item) for item in row["expected_any"] if item]
    return {
        "decided": True,
        "followup_correct": (
            not baseline and result.followup is not None
            and (result.followup >= config.CONTEXT_FOLLOWUP_MIN) == row["followup"]
        ),
        "intent_correct": label == row["intent"],
        "answer_correct": bool(expected) and any(item in generated for item in expected),
        "has_answer_target": bool(expected),
        "has_answer": bool(generated),
        "clean_switch": not prompt_touched_history and all(mark not in generated for mark in avoided),
        "prompt_with_history": prompt_touched_history,
    }


async def run(args) -> None:
    require_google()
    rows = read_jsonl(args.gold)
    meter = DecisionMeter(len(rows), args.rpm)
    groups = defaultdict(Counter)
    model_errors = Counter()

    async def no_contacts():
        return []

    contacts.names = no_contacts  # Đo lệnh mô phỏng đến bước trích tên, không gọi AB/danh bạ.
    try:
        for row in rows:
            stats = groups[row["group"]]
            stats["total"] += 1
            if meter.stopped:
                continue
            turns = ()
            if not args.baseline:
                from pipeline import conversation

                turns = tuple(
                    conversation.Turn(time.monotonic(), entry["intent"], intent_early.LANE[entry["intent"]],
                                      entry["user"], entry["reply"], entry["result"])
                    for entry in row["turns"]
                )
            payload = (
                client._payload(row["query"], None) if args.baseline
                else client._payload(row["query"], None, turns)
            )
            answers = await meter.ask(payload)
            if answers is None:
                continue
            try:
                with device_ctx.use(row["id"]):
                    scores = await evaluate(row, answers, args.baseline, turns)
            except Exception as exc:
                model_errors[type(exc).__name__] += 1
                continue
            stats.update({key: int(value) for key, value in scores.items()})
    finally:
        await clef.close()
        await llm.close()
    print(json.dumps({
        "baseline": args.baseline, "groups": groups, "model_errors": model_errors, **meter.stats(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--gold", type=Path, default=Path("data/context/followup_gold.jsonl"))
    parser.add_argument("--rpm", type=int, choices=range(1, 41), default=36, metavar="1–40")
    logging.disable(logging.CRITICAL)
    asyncio.run(run(parser.parse_args()))
