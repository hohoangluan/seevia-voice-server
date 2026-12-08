"""Đo mảnh chữ đầu và khối tiếng đầu của hội thoại tổng hợp."""

import argparse
import asyncio
import json
import logging
import random
import time

from tools.eval_decision import percentiles


async def ttft(samples: int) -> None:
    from lanes import general
    from models import llm
    from pipeline.conversation import Turn, context_for, estimate_tokens

    sizes = (0, 1000, 5000, 15000, 30000)
    results = {size: [] for size in sizes}
    errors = {size: 0 for size in sizes}
    actual = {size: [] for size in sizes}
    rng = random.Random(20261208)
    topics = ("màu sắc", "đường đi", "giờ mở cửa", "tủ sách", "cây ăn quả", "một bản nhạc")
    try:
        for _ in range(samples):
            for size in rng.sample(sizes, len(sizes)):
                turns = []
                remaining = size
                while remaining > 0:
                    user = f"Hãy nhắc lại ghi chú số {rng.randrange(10000000)}."
                    piece = " ".join(
                        f"Ghi chú số {rng.randrange(10000000)} nói về {rng.choice(topics)}."
                        for _ in range(32)
                    )
                    overhead = estimate_tokens(user) + estimate_tokens("chat") + 8
                    reply = piece[:max(0, remaining - overhead) * 3]
                    if not reply:
                        break
                    turns.append(Turn(0, "chat", "A", user, reply))
                    remaining -= turns[-1].tokens
                history = context_for("chat", 1.0, turns)
                messages = general.messages("chat", "Nhóm ghi chú vừa nói về những chủ đề nào?", history=history)
                started = time.monotonic()
                stream = llm.stream_chat(messages, max_tokens=32)
                try:
                    await anext(stream)
                    results[size].append(time.monotonic() - started)
                    actual[size].append(size - remaining)
                except Exception:
                    errors[size] += 1
                finally:
                    await stream.aclose()
    finally:
        await llm.close()
    print(json.dumps({
        size: {"samples": len(times), "errors": errors[size], **percentiles(times),
               "history_est_tokens_min": min(actual[size], default=None)}
        for size, times in results.items()
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8, choices=range(1, 21))
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    asyncio.run(ttft(args.samples))
