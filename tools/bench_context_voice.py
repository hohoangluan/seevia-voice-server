"""Đo nhả nút đến khối ADPCM đầu qua VH thử trên 18890, dùng GPU 0."""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import secrets
import time
from collections import Counter
from pathlib import Path

import uvicorn
import uvloop
import websockets


def _settings() -> str:
    token = secrets.token_urlsafe(24)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0", ONNX_DEVICE="cuda", TTS_DEVICE="cuda", HF_HUB_OFFLINE="1",
        V2_WARM="0", EARLY_CLASSIFY_MAX_CALLS="0", VAD_EARLY_FINAL="0", STT_DUAL="0",
        VISIONCARE_HOST_URL="http://127.0.0.1:1", USAGE_ENABLED="0", SERPAPI_API_KEY="",
        VISIONCARE_DEVICE_ID="bench-conversation",
        STORAGE_DIR=str(Path("storage").resolve()), XDG_CACHE_HOME=str(Path("storage/cache").resolve()),
        VISIONCARE_DEVICE_TOKENS="", VISIONCARE_ALLOW_SHARED_DEVICE_TOKEN="1",
        VISIONCARE_DEVICE_CLIENT_TOKEN=token,
        CLEF_PROVIDER="google", INTENT_BACKEND="clef", PHRASE_CACHE_DIR=str(Path("storage/phrases").resolve()),
    )
    return token


def _audio(manifest: Path, limit: int) -> list[bytes]:
    from pipeline import adpcm, intent_early
    from tools.eval_decision import read_jsonl

    chosen = []
    seen = set()
    for row in read_jsonl(manifest):
        text = row["text"].strip().lower()
        if (row["cond"] != "clean" or row["label"] != "chat" or text in seen
                or intent_early.needs_web_rule(text) or intent_early.keyword_rule(text)):
            continue
        samples, hz, channels = adpcm.decode_wav((manifest.parent / row["wav"]).read_bytes())
        if hz != adpcm.SAMPLE_RATE or channels != 1:
            continue
        chosen.append(adpcm.encode_blocks(samples.tobytes()))
        seen.add(text)
        if len(chosen) == limit:
            break
    return chosen


async def _turn(token: str, seq: int, encoded: bytes, baseline: bool) -> tuple[str, float | None]:
    from lanes import ocr_live
    from pipeline import cues

    device = f"bench-conversation-{seq}"
    prior = "Bảng dành cho hành lang số tám."
    if baseline:
        ocr_live._remember(device, prior)
    else:
        from pipeline import conversation

        conversation.ledger(device).append(
            conversation.Turn(time.monotonic(), "ocr", "B", "Đọc bảng", prior, prior),
        )

    async with websockets.connect("ws://127.0.0.1:18890/v2/session") as ws:
        await ws.send(json.dumps({
            "t": "hello", "device": device, "token": token, "debug": True,
            "fw": "bench-context", "cue_version": cues.CUE_VERSION,
            "accept": "audio/wav;codec=ima_adpcm",
        }))
        if json.loads(await ws.recv())["t"] != "hello_ok":
            return "hello_error", None
        await ws.send('{"t":"turn_start","turn":"a6"}')
        for i in range(0, len(encoded), 1024):
            await ws.send(b"\x03" + encoded[i:i + 1024])
        released = time.monotonic()
        await ws.send('{"t":"turn_end","turn":"a6"}')
        first = None
        intent = "missing_trace"
        async for packet in ws:
            if isinstance(packet, bytes):
                if packet[:1] == b"\x02" and first is None:
                    first = time.monotonic() - released
                continue
            frame = json.loads(packet)
            if frame.get("turn") != "a6":
                continue
            if frame["t"] == "trace":
                intent = frame.get("intent") or "no_intent"
            elif frame["t"] == "reply_end":
                return intent, first
    return "socket_ended", None


async def voice(args, token: str) -> dict:
    import app  # Nạp .env, model và routing như ứng dụng chạy trên kính.
    from models.clef import client
    from tools.eval_decision import percentiles, require_google

    require_google()
    clips = _audio(args.manifest, args.samples)
    if len(clips) < args.samples:
        return {"error": "not_enough_chat_audio", "samples": len(clips), "requests": 0}

    errors = Counter()
    counts = Counter()
    first_ms_by_clip = {}
    scored_followups = {}
    original = client._get_client
    next_request = 0.0

    class CountedClient:
        async def post(self, *args, **kwargs):
            nonlocal next_request
            if errors["429"] or counts["requests"] >= len(clips):
                raise RuntimeError("Đã dừng đo Decision")
            await asyncio.sleep(max(0, next_request - time.monotonic()))
            next_request = time.monotonic() + 60 / 36
            counts["requests"] += 1
            response = await original().post(*args, **kwargs)
            if response.status_code >= 400:
                errors[str(response.status_code)] += 1
            elif not args.baseline:
                answers = client._answers(response.json())
                scored_followups[counts["requests"]] = client._followup(answers.get("followup"))
            return response

    client._get_client = CountedClient
    server = uvicorn.Server(uvicorn.Config(
        app.app, host="127.0.0.1", port=18890, loop="uvloop", http="httptools",
        ws_max_size=2_100_000, log_level="critical", access_log=False,
    ))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started and not task.done():
            await asyncio.sleep(0.1)
        if task.done():
            return {"error": "startup_failed", "requests": 0}
        for index, clip in enumerate(clips):
            if errors["429"]:
                break
            # Đợi trước khi phát mẫu kế tiếp để giới hạn tốc độ không lọt vào số đo.
            await asyncio.sleep(max(0, next_request - time.monotonic()))
            try:
                label, first = await asyncio.wait_for(_turn(token, index, clip, args.baseline), 30)
            except Exception as exc:
                errors[type(exc).__name__] += 1
                continue
            counts[label] += 1
            followup = scored_followups.get(counts["requests"])
            if followup is not None and followup >= app.config.CONTEXT_FOLLOWUP_MIN:
                counts["followup_positive"] += 1
            elif label == "chat" and first is not None and not errors["429"]:
                first_ms_by_clip[index] = first
            elif first is None:
                counts["no_audio"] += 1
    finally:
        server.should_exit = True
        await asyncio.gather(task, return_exceptions=True)
        client._get_client = original
    return {
        "audio_inputs": len(clips), "measured_chat": len(first_ms_by_clip),
        "first_ms_by_clip": {index: round(seconds * 1000, 1) for index, seconds in first_ms_by_clip.items()},
        "errors": dict(errors), **counts, **percentiles(list(first_ms_by_clip.values())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12, choices=range(1, 21))
    parser.add_argument("--baseline", action="store_true")
    logging.disable(logging.CRITICAL)
    token = _settings()
    try:
        args = parser.parse_args()
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            receipt = asyncio.run(voice(args, token), loop_factory=uvloop.new_event_loop)
    except (Exception, SystemExit) as exc:
        receipt = {"error": type(exc).__name__}
    print(json.dumps(receipt))
