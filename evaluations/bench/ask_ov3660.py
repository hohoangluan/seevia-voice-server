"""Paired evaluation of Ask and Space using the production prompts and speech stream."""
import argparse
import asyncio
import contextvars
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from bench import common

# The tracked bench directory and the shared datasets can live in different trees.
shared = Path(common.VH_DIR).parent / "evaluations"
if not Path(common.DATAS).is_dir():
    common.DATAS = str(shared / "datas")
    common.RESULTS = str(shared / "results")

from bench import llm_common as scores, ocr_vitextvqa as vitext, vqa_vizwiz as vizwiz  # noqa: E402

import config  # noqa: E402
from lanes import general  # noqa: E402
from models import llm  # noqa: E402
from models.llm import client  # noqa: E402
from pipeline import image_quality  # noqa: E402
from pipeline import conversation, final_router  # noqa: E402
from pipeline.image_buffer import Entry, resize_jpeg  # noqa: E402

TERRA = "cx/gpt-6.1-terra"
OUT = Path(common.RESULTS) / "ov3660_2026-12-16" / "ask"


@dataclass(frozen=True)
class Profile:
    model: str = TERRA
    side: int | None = None
    open_prompt: bool = True
    effort: str = "low"
    gemma: bool = False


PROFILES = {
    "before": Profile(open_prompt=False, effort=""),
    "terra-base": Profile(effort=""),
    "terra-1024": Profile(side=1024),
    "terra-1600": Profile(side=1600),
    "terra-1600-default": Profile(side=1600, effort=""),
    "terra-full": Profile(side=0),
    "sol62-1600": Profile("cx/gpt-6.2-sol", 1600),
    "sol61-1600": Profile("cx/gpt-6.1-sol", 1600),
    "astra-1600": Profile("cx/gpt-6.2-astra", 1600),
    "gemma-1600": Profile(config.FIND_GEMMA_MODEL, 1600, gemma=True),
}

_active = contextvars.ContextVar("ask_bench_profile")
_first_delta = contextvars.ContextVar("ask_bench_first_delta")


class RouterBranch(client._Branch):
    def __init__(self, model):
        super().__init__("alt")
        self._model = model

    @property
    def model(self):
        return self._model


async def bench_stream(messages, max_tokens=None, **kwargs):
    profile = _active.get()
    branch = client._FindBranch("primary") if profile.gemma else RouterBranch(profile.model)
    extra = {"mm_processor_kwargs": {"max_soft_tokens": 1120}} if profile.gemma else {}
    if profile.effort and not profile.gemma:
        extra["reasoning_effort"] = profile.effort
    async for delta in client._stream_once(branch, messages, max_tokens, None, "answer", None, extra, [False]):
        stamp = _first_delta.get()
        if not stamp:
            stamp.append(time.perf_counter())
        yield delta


class JudgeCache:
    def __init__(self):
        self.rows = {}
        self.active = contextvars.ContextVar("ask_bench_judge_key")

    def get(self, _):
        return self.rows.get(self.active.get())

    def put(self, _, row):
        self.rows[self.active.get()] = row


async def gemma_judge(prompt, schema, max_tokens=120):
    choice = await client._complete_once(
        client._FindBranch("primary"), [llm.user_message(prompt)], max_tokens, "ask_bench_judge", None,
        {"temperature": 0.0},
    )
    content = choice["message"].get("content") or ""
    match = re.search(r"\{.*\}", content, re.S)
    if match is None:
        raise ValueError("Missing judge JSON")
    verdict = json.loads(match[0])
    if not isinstance(verdict.get("refused"), bool) or not isinstance(verdict.get("matches"), list):
        raise ValueError("Invalid judge JSON")
    return verdict


class Pace:
    def __init__(self, interval):
        self.interval = interval
        self.lock = asyncio.Lock()
        self.release_at = 0.0

    async def wait(self):
        async with self.lock:
            while (wait := self.release_at - time.monotonic()) > 0:
                await asyncio.sleep(wait)
            self.release_at = time.monotonic() + self.interval

    def cooldown(self, seconds):
        self.release_at = max(self.release_at, time.monotonic() + seconds)
        self.interval = min(4.0, self.interval * 1.18)


def read(path):
    return json.loads(Path(path).read_text())


def question_set(split, neptune=None):
    base = Path(vizwiz.VZ)
    items = read(base / "vqa" / "val.json")
    test = common.sample(items, 300, seed=0)
    test_ids = {row["image"] for row in test}
    dev = common.sample([row for row in items if row["image"] not in test_ids], 100, seed=1)
    selected = test if split == "test" else dev
    translations = read(Path(common.RESULTS) / "vqa_vizwiz" /
                        ("questions_vi_dev.json" if split == "dev" else "questions_vi.json"))
    for row in selected:
        q = translations.get(row["image"])
        if not q:
            raise ValueError(f"Missing cached translation: {row['image']}")
        yield ("vizwiz", row["image"], q, base / "val" / row["image"], row)

    rows = vitext.load_questions()
    # Holdout includes the 24 historical examples for a direct before/after, plus 24 from the remainder.
    first = {}
    for row in rows:
        first.setdefault(row["filename"], row)
    historical = list(first.values())[:24]
    fresh = common.sample(list(first.values())[24:], 48, seed=37)
    for row in (fresh[:24] if split == "dev" else historical + fresh[24:]):
        yield ("vitext", row["filename"], row["question"], Path(vitext.DIR) / "images" / row["filename"], row)

    products = OUT / "products.json"
    if products.exists():
        for row in read(products):
            if row["split"] == split:
                yield ("product", row["image"], row["question"], base / "val" / row["image"], row)
    if split == "test" and (OUT / "scenes.json").exists():
        for row in read(OUT / "scenes.json"):
            image = row["image"]
            folder = base / "val" if image.startswith("VizWiz") else Path(common.RESULTS) / "pov_2026-12-15/find/val"
            yield ("scene", image, "Tả không gian trước mặt tôi.", folder / image, {**row, "intent": "space"})
    if split == "test" and neptune is not None:
        yield ("neptune", "calofic-front", "Tôi đang cầm gì thế?", neptune,
               {"expected": {"type": ["chai dầu ăn", "chai dầu thực vật"], "brand": ["neptune"], "variant": ["light"]}})


def jpeg_for(raw, profile, intent, question):
    if profile.side is None:
        return general.vision_frame(Entry(raw), intent, question, use_override=False)
    return resize_jpeg(raw, profile.side, 90) if profile.side else raw


async def respond(raw, profile, intent, question, history=None, *, prior_image=False):
    active = _active.set(profile)
    first = _first_delta.set([])
    try:
        started = time.perf_counter()
        if raw is not None:
            image = await asyncio.to_thread(jpeg_for, raw, profile, intent, question)
        else:
            image = None
        gate = await asyncio.to_thread(image_quality.reject_reason, intent, raw) if raw else None
        if gate:
            elapsed = (time.perf_counter() - started) * 1000
            return {"text": gate, "ttft_ms": elapsed, "total_ms": elapsed, "delta_ms": None, "gate": True}
        result = await scores.timed_stream(
            lambda: general.answer(intent, question, image, history=history, open_prompt=profile.open_prompt,
                                   prior_image=prior_image), retries=0,
        )
        if "error" in result:
            # Keep transport categories without copying endpoint or credential details.
            message = result["error"]
            http_status = re.search(r"(?:HTTP |status code ')([45]\d\d)\b", message)
            result["error"] = f"HTTP {http_status[1]}" if http_status else message.split("(")[0]
        elif not result["text"]:
            result["error"] = "empty"
        result["delta_ms"] = (_first_delta.get()[0] - started) * 1000 if _first_delta.get() else None
        return result
    finally:
        _first_delta.reset(first)
        _active.reset(active)


def rubric(answer, row):
    """Gold aliases refer to visible products, scenes, or directly judgeable follow-ups."""
    normalized = scores.strip_punct(answer)
    return {
        name: any(f" {scores.strip_punct(alias)} " in f" {normalized} " for alias in aliases)
        for name, aliases in row["expected"].items()
    }


async def run_followup(label, item, request):
    profile = PROFILES[label]
    raw = scores.to_jpeg((Path(vizwiz.VZ) / "val" / item["image"]).read_bytes())
    ctx = final_router.TurnContext("ask-bench", item["image"], None, asyncio.get_running_loop())
    rows = []
    for index, turn in enumerate(item["turns"]):
        question = turn["question"]
        history = (
            final_router.answer_history(ctx, "ask", question, 0.99)
            if profile.open_prompt else conversation.context_for("ask", 0.99, ctx.context_turns)
        )
        view = turn.get("view", "new")
        result = await request(label, raw if view != "none" else None, "ask", question, history,
                               prior_image=view == "previous" and profile.open_prompt)
        rows.append({"profile": label, "set": "followup", "id": f"{item['image']}:{index}",
                     "question": question, "history": history, **result, **rubric(result["text"], turn)})
        ctx.context_turns += (conversation.Turn(time.monotonic(), "ask", "A", question, result["text"]),)
    return rows


async def run(args):
    global OUT
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    # Fix the answer route and use the existing VizWiz rubric on one judge for every profile.
    config.LLM_ALT_BASE_URLS = ("http://127.0.0.1:20128/v1",)
    config.LLM_ALT_MODEL = TERRA
    config.LLM_ALT_SERVICE_TIER = "priority"
    config.LLM_ROUTE = "*=alt"
    config.LLM_FALLBACK = False
    client._alt_order[:] = config.LLM_ALT_BASE_URLS
    llm.stream_chat = bench_stream
    llm.generate_json = gemma_judge
    router = asyncio.Semaphore(args.parallel)
    gemma = asyncio.Semaphore(args.gemma_parallel)
    jcache = JudgeCache()

    out = OUT / (args.name or args.split + ".jsonl")
    previous = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    finished = {(row["profile"], row["set"], row["id"]) for row in previous
                if not args.retry or not (row.get("error") or row.get("judge_error"))}
    items = list(question_set(args.split, args.neptune))
    if args.sets:
        items = [item for item in items if item[0] in args.sets]
    if args.limit:
        items = items[:args.limit]
    jobs = [(label, item) for item in items for label in args.profiles if (label, *item[:2]) not in finished]
    random.Random(0).shuffle(jobs)
    saved_answers = {}
    if args.answers:
        for line in args.answers.read_text().splitlines():
            row = json.loads(line)
            saved_answers[row["profile"], row["set"], row["id"]] = row
        jobs = [(label, item) for label, item in jobs if (label, *item[:2]) in saved_answers]
    pace = {PROFILES[label].model: Pace(args.interval) for label in args.profiles if not PROFILES[label].gemma}

    async def request(label, raw, intent, question, history=None, *, prior_image=False):
        profile = PROFILES[label]
        retries = []
        for attempt in range(3):
            if not profile.gemma:
                await pace[profile.model].wait()
            async with gemma if profile.gemma else router:
                result = await respond(raw, profile, intent, question, history, prior_image=prior_image)
            if result.get("error") not in ("HTTP 503", "HTTP 429") or attempt == 2:
                return {**result, "provider_retries": retries}
            retries.append(result["error"])
            if not profile.gemma:
                pace[profile.model].cooldown(args.cooldown)
            await asyncio.sleep(args.cooldown)

    with out.open("a", encoding="utf8", buffering=1) as stream:
        done = 0

        async def evaluate(label, item):
            nonlocal done
            dataset, key, question, path, gold = item
            if args.answers:
                row = dict(saved_answers[label, dataset, key])
            else:
                intent = gold.get("intent", "ask")
                raw = scores.to_jpeg(path.read_bytes(), quality=90)
                result = await request(label, raw, intent, question)
                row = {"profile": label, "set": dataset, "id": key, "question": question, **result}
            if not args.raw_only and "error" not in row:
                if dataset == "vizwiz":
                    row.pop("judge_error", None)
                    jcache.active.set((key, row["text"]))
                    async with gemma:
                        verdict = await vizwiz.judge(gold, question, row["text"], jcache)
                    row["answerable"] = bool(gold["answerable"])
                    row["gold"] = [x["answer"] for x in gold["answers"]]
                    row["refused"] = verdict["refused"]
                    if verdict["refused"] is not None:
                        row["acc"], row["matches"] = vizwiz.vqa_acc(gold, verdict)
                    else:
                        row["judge_error"] = True
                elif dataset == "vitext":
                    row.update(vitext.score(row["text"], gold["answers"]), gold=gold["answers"])
                else:
                    row.update(rubric(row["text"], gold), gold=gold["expected"])
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"{args.split} {done}/{len(jobs)}", flush=True)

        try:
            if args.sets == ["followup"]:
                cases = read(OUT / "followup.json")
                groups = await asyncio.gather(*(run_followup(label, item, request)
                                                for item in cases for label in args.profiles))
                for rows in groups:
                    for row in rows:
                        if (row["profile"], row["set"], row["id"]) not in finished:
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            else:
                await asyncio.gather(*(evaluate(*job) for job in jobs))
        finally:
            await llm.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("profiles", nargs="+", choices=PROFILES)
    parser.add_argument("--sets", nargs="+", choices=["vizwiz", "vitext", "product", "followup", "scene", "neptune"])
    parser.add_argument("--neptune", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--gemma-parallel", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--interval", type=float, default=3.5, help="Minimum seconds between 9router calls per model")
    parser.add_argument("--cooldown", type=float, default=30)
    parser.add_argument("--retry", action="store_true")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--raw-only", action="store_true", help="Write answer responses and defer scoring")
    replay.add_argument("--answers", type=Path, help="Score saved responses without calling the answer model")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
