"""Bàn đo trực tiếp /v2/session. Chạy từ gốc VH bằng python -m tools.load_test."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import re
import subprocess
import time
from pathlib import Path

import websockets
from dotenv import dotenv_values
from PIL import Image

from tools.load_profile import FRAME_TAG, MAGIC

BLOCK_S = 505 / 16000
AUDIO_CHUNK = 4 * 256
FLOWS = ("chat", "ocr", "image")
URL = "ws://127.0.0.1:18893/v2/session"
RATE_LIMIT = re.compile(r"HTTP (?:status |Error )?429\b|\b429 Too Many Requests", re.I)


def quantiles(values) -> dict:
    samples = sorted(x for x in values if x is not None)

    def percentile(q):
        pos = (len(samples) - 1) * q
        index = int(pos)
        return round(samples[index] + (samples[min(index + 1, len(samples) - 1)] - samples[index]) * (pos - index), 1)

    return {"n": len(samples), "p50": percentile(.5), "p90": percentile(.9)} if samples else {"n": 0}


def jpeg(path: Path, size: tuple[int, int]) -> bytes:
    with Image.open(path) as image:
        buf = io.BytesIO()
        image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(buf, "JPEG", quality=85)
        return buf.getvalue()


def fixtures(root: Path) -> dict:
    runs = root / "evaluations/results/e2e_2026-12-09/runs"
    c = runs / "sol-e2e-c/c-1209-recheck/audio"
    b = runs / "sol-e2e-b"
    inputs = b / "run-recheck/inputs"
    road = root / "evaluations/datas/obstacle_dataset/test/img-test"
    indoor = Path(__file__).with_name("assets") / "hazard_level2.jpg"
    assets = {
        "chat": (c / "kể_cho_tôi_một_câu_chuyện_cười_ngắn.adpcm").read_bytes(),
        "ocr": (b / "audio-in/ocr.adpcm").read_bytes(),
        "image": (c / "phía_trước_có_gì_nguy_hiểm_không.adpcm").read_bytes(),
        "align": [(inputs / f"live-uxga-{i}.jpg").read_bytes() for i in range(5)],
        "capture": {p.stem.rsplit("-", 1)[1]: p.read_bytes() for p in inputs.glob("live-uxga-capture-*.jpg")},
        "scene": jpeg(indoor, (1600, 1200)),
        "ocr_turn": (inputs / "blank.jpg").read_bytes(),
        "roads": [(jpeg(road / f"{stem}.jpg", (320, 240)), True)
                  for stem in ("0000551", "000000344935", "000000486164")] + [
                      (jpeg(indoor, (320, 240)), False),
                      (jpeg(road / "000000165609.jpg", (320, 240)), False),
                  ],
    }
    for name in FLOWS:
        if len(assets[name]) % 256 or not assets[name]:
            raise ValueError(f"ADPCM sai kích cỡ: {name}")
    return assets


class Glass:
    def __init__(self, number: int, run: str, assets: dict, emit):
        self.device = f"s3-load-{run}-{number}"
        self.assets = assets
        self.emit = emit
        self.t0 = time.monotonic()
        self.frame_seq = 0
        self.turn_number = 0
        self.cam = None
        self.caption = None
        self.capture_task = None
        self.active = None
        self.stop = False
        self.nav_ready = asyncio.Event()

    async def send_json(self, kind, **fields):
        await self.ws.send(json.dumps({"t": kind, **fields}))

    async def send_jpeg(self, image, safe):
        self.frame_seq += 1
        seq, now = self.frame_seq, time.monotonic_ns()
        await self.ws.send(b"\x04" + image + FRAME_TAG.pack(MAGIC, seq, now, safe))
        self.emit("frame", device=self.device, seq=seq, ns=now, safe=safe, mode=self.cam)

    async def camera(self):
        started = target = time.monotonic()
        while not self.stop:
            await asyncio.sleep(max(0, target - time.monotonic()))
            now = time.monotonic()
            interval = 1 / 8 if self.cam == "nav" else 1 / 5
            # Khi client bị giành CPU, bỏ nhịp đã lỡ, không đẩy bù cả đợt.
            target += interval
            if target <= now:
                target = now + interval
            if self.cam == "nav":
                phase = (now - started) % 12
                index = (int(phase) % 3 if phase < 4 or 7 <= phase < 9 else 3 if phase < 7 else 4)
                await self.send_jpeg(*self.assets["roads"][index])
            elif self.cam == "ocr" and self.caption is None:
                elapsed = now - self.cam_started
                await self.send_jpeg(self.assets["align"][min(4, int(elapsed / .6))], True)

    async def capture(self, size):
        await asyncio.sleep(.35)  # mô phỏng độ trễ camera E2E
        image = self.assets["capture"].get(size)
        if image is not None:
            self.emit("capture_upload", device=self.device, turn=self.active["turn"] if self.active else None, size=size)
            await self.send_jpeg(image, True)

    async def ping(self):
        while not self.stop:
            await asyncio.sleep(25)
            await self.send_json("ping")

    async def receive(self):
        async for msg in self.ws:
            now = time.monotonic_ns()
            row = self.active
            if isinstance(msg, bytes):
                if msg[:1] == b"\x02" and row and row.get("release_ns") is not None:
                    if row["flow"] != "ocr" or row.get("capture_ns"):
                        row.setdefault("first_ns", now)
                continue
            data = json.loads(msg)
            kind = data.get("t")
            if kind == "cam":
                self.cam = "nav" if data["size"] == "qvga" else "ocr"
                self.cam_started = time.monotonic()
                self.caption = None
                if self.cam == "nav":
                    self.nav_ready.set()
                elif row:
                    row.setdefault("cam_ns", now)
            elif kind == "capture":
                self.caption = data["size"]
                if row:
                    row["capture_ns"] = now
                self.capture_task = asyncio.create_task(self.capture(self.caption))
            elif kind == "end":
                if row and row["flow"] == "ocr" and self.cam == "ocr":
                    self.done.set()
                self.cam = None
                self.caption = None
            elif kind == "reply" and row and data.get("turn") == row["turn"]:
                row.update(intent=data.get("intent"), live=data.get("live"), reply_ns=now)
            elif kind == "reply_end" and row and data.get("turn") == row["turn"]:
                row["reply_end_ns"] = now
                if row["flow"] in ("chat", "image") or (row["flow"] == "ocr" and not row.get("live")):
                    self.done.set()
            elif kind == "trace" and row and data.get("turn") == row["turn"]:
                row["trace"] = {k: data.get(k) for k in ("lane", "intent", "timings")}
            elif kind == "ocr" and data.get("capture") and row:
                row["server_capture_ms"] = data["capture_ms"]
            elif kind == "say" and row:
                self.emit("say", device=self.device, turn=row["turn"], source_turn=data.get("turn"), ns=now)
            if kind in {"cam", "capture", "cue", "end", "hazard", "error", "pong"}:
                self.emit(kind, device=self.device, ns=now, **{k: v for k, v in data.items() if k != "t"})

    async def turn(self, flow):
        self.turn_number += 1
        turn = f"{self.device}-{self.turn_number}"
        self.done = asyncio.Event()
        row = self.active = {"device": self.device, "flow": flow, "turn": turn}
        start = time.monotonic()
        try:
            await self.send_json("turn_start", turn=turn, t_press_ms=round((start - self.t0) * 1000))
            if flow == "image":
                await self.ws.send(b"\x01" + self.assets["scene"])
            elif flow == "ocr":
                await self.ws.send(b"\x01" + self.assets["ocr_turn"])
            audio = self.assets[flow]
            for offset in range(0, len(audio), AUDIO_CHUNK):
                end = min(len(audio), offset + AUDIO_CHUNK)
                await asyncio.sleep(max(0, start + end / 256 * BLOCK_S - time.monotonic()))
                await self.ws.send(b"\x03" + audio[offset:end])
            row["release_ns"] = time.monotonic_ns()
            await self.send_json("turn_end", turn=turn, t_release_ms=round((time.monotonic() - self.t0) * 1000))
            await asyncio.wait_for(self.done.wait(), 50)
        except (TimeoutError, websockets.ConnectionClosed) as exc:
            row["error"] = type(exc).__name__
            if isinstance(exc, TimeoutError):
                with contextlib.suppress(websockets.ConnectionClosed):
                    await self.send_json("cancel")
        finally:
            row["first_ms"] = delta(row, "first_ns", "release_ns")
            row["capture_first_ms"] = delta(row, "first_ns", "capture_ns")
            row["cam_capture_ms"] = delta(row, "capture_ns", "cam_ns")
            self.emit("turn", **row)
            self.active = None
        return row

    @contextlib.asynccontextmanager
    async def connect(self, token):
        async with websockets.connect(URL, max_size=2100000, ping_interval=None) as ws:
            self.ws = ws
            await self.send_json("hello", token=token, device=self.device, cue_version=2,
                                 fw="s3-load", accept="ima_adpcm", debug=True)
            hello = json.loads(await asyncio.wait_for(ws.recv(), 10))
            if hello.get("t") != "hello_ok":
                raise RuntimeError("VH không gửi hello_ok")
            tasks = [asyncio.create_task(fn()) for fn in (self.receive, self.camera, self.ping)]
            try:
                yield self
            finally:
                self.stop = True
                if self.capture_task is not None:
                    tasks.append(self.capture_task)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


def delta(row, end, start):
    if row.get(end) is not None and row.get(start) is not None:
        return (row[end] - row[start]) / 1e6
    return None


async def run(args):
    assets = fixtures(args.workspace)
    token = os.environ.get("VISIONCARE_DEVICE_CLIENT_TOKEN") or dotenv_values(".env").get("VISIONCARE_DEVICE_CLIENT_TOKEN")
    if not token:
        raise SystemExit("Thiếu token kiểm VH")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "uptime.txt").write_text(subprocess.check_output(["uptime"], text=True))
    rows = []
    epoch = {"monotonic_ns": time.monotonic_ns(), "unix_ns": time.time_ns()}
    (args.out / "clock.json").write_text(json.dumps(epoch))
    with (args.out / "wire.jsonl").open("w", buffering=1) as output, args.server_log.open() as server_log:
        server_log.seek(0, io.SEEK_END)

        def emit(event, **fields):
            output.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")

        async with contextlib.AsyncExitStack() as stack:
            glasses = [await stack.enter_async_context(Glass(i, f"{args.out.name}-{epoch['monotonic_ns'] // 10**9}", assets, emit).connect(token))
                       for i in range(args.glasses)]
            # Mỗi đợt N=6 có 6 lệnh đồng thời, cách đợt kế tiếp >= 61 s.
            # N=1 cách mỗi lệnh >= 9 s. Dùng cùng lịch cho mọi lần chạy cùng N.
            cadence = 61 if args.glasses == 6 else 9
            waves = 3 * args.repeats if args.glasses == 1 else args.repeats
            await asyncio.wait_for(asyncio.gather(*(g.nav_ready.wait() for g in glasses)), 10)
            epoch = time.monotonic() - cadence + 4
            for wave in range(waves):
                await asyncio.sleep(max(0, epoch + cadence - time.monotonic()))
                if RATE_LIMIT.search(server_log.read()):
                    emit("cooldown", seconds=60)
                    await asyncio.sleep(60)
                epoch = time.monotonic()
                rows += await asyncio.gather(*(g.turn(FLOWS[(idx + wave) % len(FLOWS)]) for idx, g in enumerate(glasses)))
            await asyncio.sleep(1)
    report = {f: {"turns": len(group), "missing_audio": sum(r["first_ms"] is None for r in group),
                  **{k: quantiles(r[k] for r in group) for k in ("first_ms", "capture_first_ms", "cam_capture_ms")}}
              for f in FLOWS if (group := [r for r in rows if r["flow"] == f])}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd().parent)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--glasses", type=int, choices=(1, 6), required=True)
    parser.add_argument("--repeats", type=int, default=2, help="số lượt mỗi loại với N=1, số đợt trộn ba loại với N=6")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
