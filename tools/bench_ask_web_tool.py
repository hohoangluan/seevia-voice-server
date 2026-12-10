"""Đo chữ đầu qua làn A trên một bản 9router thử riêng. Chạy: python -m tools.bench_ask_web_tool."""

import asyncio
import json
import time
from unittest.mock import patch
from urllib.parse import urlsplit

import config
from models import llm, search
from models.llm import client
from pipeline import final_router
from pipeline.intent_early import Decision
from tools.eval_decision import percentiles

QUESTIONS = (
    "Vì sao trời có cầu vồng?",
    "Mười bảy nhân với ba bằng bao nhiêu?",
    "Kể mình nghe một câu chuyện ngắn.",
    "Nói lời chúc mừng sinh nhật cho bạn mình.",
    "Nước đá tan vì sao?",
    "Giải thích quang hợp theo cách dễ hiểu.",
    "Tôi nên gấp áo sơ mi thế nào?",
    "Hai phần ba cộng một phần sáu bằng bao nhiêu?",
    "Gợi ý một bài tập thở khi căng thẳng.",
    "Sự khác nhau giữa sông và suối là gì?",
    "Có mẹo nào để nhớ tên người mới gặp không?",
    "Kể một câu đùa ngắn về con mèo.",
)
PROTECTED_PORTS = {18888, 18001, 18443, 18080, 20128}


async def _sample(text: str, with_tool: bool) -> tuple[float | None, str]:
    ctx = final_router.TurnContext("bench-ask-web", "bench", None, asyncio.get_running_loop())
    started = time.perf_counter()
    with patch.object(config, "ASK_WEB_TOOL", with_tool):
        reply = await final_router._lane_a(ctx, Decision("chat"), text)
        first = None
        chunks = []
        for chunk in await asyncio.to_thread(_timed_speech, reply.speech, started):
            elapsed, piece = chunk
            if first is None and piece.strip():
                first = elapsed
            chunks.append(piece)
    return first, "".join(chunks)


def _timed_speech(spoken, started: float) -> list:
    return [(time.perf_counter() - started, piece) for piece in spoken]


async def main() -> None:
    branch = client._plan("answer")[0]
    if not branch.is_alt or branch.model != "ag/gemini-3.1-flash-lite" or not branch.order:
        print(json.dumps({"status": "blocked", "reason": "Cần nhánh answer=alt với ag/gemini-3.1-flash-lite."}))
        return
    if any(urlsplit(url).port in PROTECTED_PORTS for url in branch.order):
        print(json.dumps({"status": "blocked", "reason": "Cần 9router thử riêng. URL hiện dùng cổng bảo lưu."},
                         ensure_ascii=False))
        return

    searched = []

    async def fake_search(query):
        searched.append(query)
        return [{"title": "Bản tin mô phỏng", "snippet": "Hà Nội có mưa, 23 độ."}]

    result = {"model": branch.model, "status": "ok", "pairs": 0}
    measurements = {"legacy": [], "tool": []}
    try:
        with (patch.object(config, "LLM_FALLBACK", False),
              patch.object(search, "available", lambda: True),
              patch.object(search, "search", fake_search)):
            await _sample("Thời tiết Hà Nội hôm nay thế nào?", True)
            result["auto_tool_called"] = bool(searched)
            searched.clear()
            for index, question in enumerate(QUESTIONS):
                order = ("legacy", "tool") if index % 2 == 0 else ("tool", "legacy")
                pair = {}
                for arm in order:
                    moment, _ = await _sample(question, arm == "tool")
                    if moment is None:
                        raise RuntimeError("Câu trả lời rỗng.")
                    pair[arm] = moment
                for arm, moment in pair.items():
                    measurements[arm].append(moment)
                result["pairs"] += 1
            result["unnecessary_tool_calls"] = len(searched)
    except Exception as exc:
        result.update(status="error", error=type(exc).__name__)
    finally:
        await llm.close()
    result.update({arm: percentiles(samples) for arm, samples in measurements.items()})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
