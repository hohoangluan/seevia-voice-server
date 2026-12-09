"""Chạy VH thử có đo các chặng cho tools.load_test (cùng máy, cổng 18893)."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Khung JPEG chỉ trong bàn đo, nối metadata sau EOI. Đồng hồ monotonic dùng
# chung giữa hai tiến trình Linux trên cùng máy, không đưa metadata vào detector.
FRAME_TAG = struct.Struct("!4sIQB")
MAGIC = b"S3LD"


def unpack_frame(jpeg: bytes) -> tuple[int, int, bool] | None:
    if len(jpeg) >= FRAME_TAG.size:
        magic, seq, sent_ns, safe = FRAME_TAG.unpack_from(jpeg, len(jpeg) - FRAME_TAG.size)
        if magic == MAGIC:
            return seq, sent_ns, bool(safe)
    return None


def main() -> None:
    import uvicorn

    # app phải import onnxruntime trước sherpa_onnx.
    import app
    from lanes import nav_live
    from live import device_session, session
    from pipeline import device_ctx, metrics, stt_stream, tts, vad
    from pipeline.reply import Reply

    output = Path(os.environ["LOAD_PROFILE"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    server_tag = os.environ.get("LOAD_SERVER_TAG", "s3")
    slow_debug = os.environ.get("LOAD_SLOW_CALLBACKS") == "1"
    received = {}
    active = {}

    def record(stage: str, **fields) -> None:
        device = fields.pop("device", None) or device_ctx.current.get()
        if device.startswith("s3-load-") or stage == "loop":
            metrics.record_turn({"profile": server_tag, "stage": stage, "device": device,
                                 "turn": device_ctx.turn.get(), **fields})

    original_loop = device_session.DeviceSession._loop

    async def receive_loop(self):
        # Chỉ ở server đo thử: khởi động nav sau hello đã xác thực, nhằm cô lập
        # đo detector khỏi lỗi nhận dạng câu bật cảnh báo đã có từ E2E.
        if self.device.startswith("s3-load-"):
            pending = session.sessions.create(self.device, "nav")
            await self._start_live(Reply(live="nav", live_token=pending.token))
        await original_loop(self)

    original_feed = stt_stream.StreamingTranscriber.feed

    def feed(self, chunk):
        start, cpu = time.monotonic_ns(), time.thread_time_ns()
        original_feed(self, chunk)
        record("stt_feed", ms=(time.monotonic_ns() - start) / 1e6, cpu_ms=(time.thread_time_ns() - cpu) / 1e6)

    original_segmenter = vad.Segmenter

    def segmenter(*args, **kwargs):
        start = time.monotonic_ns()
        instance = original_segmenter(*args, **kwargs)
        record("vad_init", ms=(time.monotonic_ns() - start) / 1e6)
        return instance

    original_binary = device_session.DeviceSession._on_binary

    async def binary(self, data):
        if self.device.startswith("s3-load-") and data[:1] == b"\x04":
            if tag := unpack_frame(data):
                seq, sent_ns, safe = tag
                now = time.monotonic_ns()
                received[self.device, seq % 64] = seq, now
                record("live_receive", device=self.device, seq=seq, safe=safe, now_ns=now,
                       ms=(now - sent_ns) / 1e6)
                data = data[:-FRAME_TAG.size]
                # Giữ metadata cho nav process_frame, còn detector vẫn nhận JPEG nguyên.
                if self._live_session is not None and self._live_session.mode == "nav":
                    data += FRAME_TAG.pack(MAGIC, seq, sent_ns, safe)
        await original_binary(self, data)

    original_frame = nav_live.process_frame

    def frame(det, tracker, jpeg, *args):
        tag = unpack_frame(jpeg)
        if tag is None:
            return original_frame(det, tracker, jpeg, *args)
        seq, sent_ns, safe = tag
        device = device_ctx.current.get()
        arrival = received.get((device, seq % 64))
        started = time.monotonic_ns()
        result = original_frame(det, tracker, jpeg[:-FRAME_TAG.size], *args)
        done = time.monotonic_ns()
        active[device] = seq, sent_ns, done, safe
        record("nav_process", seq=seq, safe=safe, ms=(done - started) / 1e6,
               level=result[0].level, wait_ms=(started - arrival[1]) / 1e6 if arrival and arrival[0] == seq else None)
        return result

    original_send = device_session.DeviceSession.send_text

    async def send(self, body, *args, **kwargs):
        started = time.monotonic_ns()
        await original_send(self, body, *args, **kwargs)
        if (self.device.startswith("s3-load-") and '"hazard"' in body
                and json.loads(body).get("t") == "hazard" and self.device in active):
            seq, sent_ns, done, safe = active[self.device]
            now = time.monotonic_ns()
            record("hazard_ws_send", device=self.device, seq=seq, safe=safe, now_ns=now, ms=(now - sent_ns) / 1e6,
                   since_infer_ms=(now - done) / 1e6, send_ms=(now - started) / 1e6)

    original_submit = ThreadPoolExecutor.submit

    def submit(self, fn, /, *args, **kwargs):
        # asyncio.to_thread và các pool riêng đều chép context qua Context.run.
        if not device_ctx.current.get().startswith("s3-load-"):
            return original_submit(self, fn, *args, **kwargs)
        work_args = fn.args if isinstance(fn, functools.partial) else args
        name = getattr(work_args[0], "__qualname__", None) if work_args else None
        if name is None:
            return original_submit(self, fn, *args, **kwargs)
        queued = time.monotonic_ns()
        device, turn = device_ctx.current.get(), device_ctx.turn.get()

        def work():
            start = time.monotonic_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                record("executor", device=device, job_turn=turn, job=name,
                       pool=self._thread_name_prefix, wait_ms=(start - queued) / 1e6,
                       ms=(time.monotonic_ns() - start) / 1e6)

        return original_submit(self, work)

    original_tts = tts.synthesize_stream

    def synthesize(text):
        start = time.monotonic_ns()
        first = None
        try:
            for chunk in original_tts(text):
                if first is None:
                    first = time.monotonic_ns()
                    record("tts_first", ms=(first - start) / 1e6)
                yield chunk
        finally:
            record("tts_stream", ms=(time.monotonic_ns() - start) / 1e6)

    async def watch_loop():
        loop = asyncio.get_running_loop()
        target = loop.time() + .1
        while True:
            await asyncio.sleep(max(0, target - loop.time()))
            now = loop.time()
            record("loop", ms=max(0, now - target) * 1000)
            target = now + .1

    @app.app.on_event("startup")
    async def profile_loop():
        loop = asyncio.get_running_loop()
        if slow_debug:
            loop.set_debug(True)
            loop.slow_callback_duration = .05
            logging.getLogger("asyncio").setLevel(logging.WARNING)
        app.app.state.load_loop = asyncio.create_task(watch_loop())

    @app.app.on_event("shutdown")
    async def profile_stop():
        app.app.state.load_loop.cancel()
        metrics.flush()

    def path():
        return str(output)

    # Dùng chung writer bất đồng bộ của VH. File xen dòng turns.jsonl và chặng đo.
    metrics.path = path
    device_session.DeviceSession._loop = receive_loop
    device_session.DeviceSession._on_binary = binary
    stt_stream.StreamingTranscriber.feed = feed
    vad.Segmenter = segmenter
    device_session.DeviceSession.send_text = send
    nav_live.process_frame = frame
    ThreadPoolExecutor.submit = submit
    tts.synthesize_stream = synthesize
    # Python 3.12 + uvloop tại bàn đo có lỗi khi lấy stack ở chế độ debug.
    uvicorn.run(app.app, host="127.0.0.1", port=18893, loop="asyncio" if slow_debug else "uvloop",
                http="httptools", ws_max_size=2100000)


if __name__ == "__main__":
    main()
