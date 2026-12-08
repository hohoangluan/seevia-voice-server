"""Đo đệm VAD trên StreamingTranscriber, không gọi intent, mạng hoặc làn tác vụ.

    python -m tools.bench_stt_vadpath --cache ../stt-bench-cache --e2e DIR --out FILE
    python -m tools.bench_stt_vadpath --cache ../stt-bench-cache --e2e DIR --out FILE --realtime 80

Mặc định phát từng khung theo đồng hồ audio, giải partial đầu và chốt sớm để
đo WER. Mỗi lượt giải của nhánh đơn độc lập nên có thể bỏ các partial lặp.
`--realtime N` giữ đầy đủ vòng partial để đo final_stt trên N clip cmd/VietMed
phân tầng và các câu E2E ở tốc độ thật.
"""

import argparse
import asyncio
import json
import random
import tempfile
import time
import wave
from collections import defaultdict
from pathlib import Path

import config
from pipeline import adpcm, stt, vad
from pipeline.stt_stream import StreamingTranscriber
from tools.bench_stt_cmd import load_manifest
from tools.bench_stt_report import contains, keys_of, norm_words

SEED = 20261208
MODES = ("pad20", "pad30", "pad40", "pad50", "segment20", "segment30")
E2E_TEXTS = (
    "Tắt cảnh báo", "Tắt cảnh báo vật cản", "Bật cảnh báo vật cản",
    "Thủ đô của Nhật Bản là gì", "Hôm nay thứ mấy", "Đây là tờ bao nhiêu",
    "Đừng bật cảnh báo vật cản", "Đây là tờ tiền bao nhiêu",
)
KEYWORDS = ("tắt", "dừng", "huỷ", "hủy", "thủ đô", "hôm nay")


class _SherpaStart:
    """Chỉ dùng để đo thử mốc của segment đang mở, đúng lúc Silero báo tiếng."""

    def __init__(self):
        self._detector = vad._make_detector()
        self.start = None

    def accept_waveform(self, samples):
        self._detector.accept_waveform(samples)

    def is_speech_detected(self):
        detected = self._detector.is_speech_detected()
        if detected and self.start is None:
            self.start = self._detector.current_segment.start
        return detected

    def empty(self):
        return self._detector.empty()

    def pop(self):
        self._detector.pop()


class _SegmentStart(vad.Segmenter):
    def __init__(self, pre_pad_s):
        self.sherpa = _SherpaStart()
        super().__init__(self.sherpa, pad_s=0.2, pre_pad_s=pre_pad_s)

    def span(self):
        span = super().span()
        if span is None or self.sherpa.start is None or self.sherpa.start < 0:
            return span
        return max(0, self.sherpa.start - self._pre_pad), span[1]


def _segmenter(mode):
    pre_pad = int(mode[-2:]) / 100
    return (_SegmentStart(pre_pad) if mode.startswith("segment")
            else vad.Segmenter(pad_s=0.2, pre_pad_s=pre_pad))


def _read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, vad.RATE), path
        return wav.readframes(wav.getnframes())


def _chunks(row):
    path = row["path"]
    if row["set"] == "e2e":
        if path.suffix == ".wav" and "lead_s" in row:
            # Cùng WAV, lặng đầu/cuối và bộ mã hoá với fixture() của E2E intent.
            lead = bytes(round(row["lead_s"] * vad.RATE) * 2)
            tail = bytes(round(row["tail_s"] * vad.RATE) * 2)
            audio = adpcm.encode_blocks(lead + _read_pcm(path) + tail)
        elif path.suffix == ".wav":
            audio = path.read_bytes()
            return _pcm_chunks(audio)
        else:
            audio = path.read_bytes()
        step = 2 * adpcm.BLOCK_ALIGN
        return [(audio[i:i + step], len(audio[i:i + step]) / adpcm.BYTE_RATE)
                for i in range(0, len(audio), step)]
    return _pcm_chunks(path.read_bytes())


def _pcm_chunks(audio):
    # Các WAV PCM 16 kHz trong cache có header 44 byte. Header không chiếm thời gian phát.
    assert audio[:4] == b"RIFF" and audio[36:40] == b"data"
    pcm, step = audio[44:], vad.RATE // 10 * 2
    return [(pcm[i:i + step] if i else audio[:44] + pcm[:step], len(pcm[i:i + step]) / (vad.RATE * 2))
            for i in range(0, len(pcm), step)]


def _e2e_rows(cache, e2e):
    for text in E2E_TEXTS:
        src = e2e / "tts-cache" / (text.lower().replace(" ", "_") + ".adpcm")
        yield {"id": src.stem, "set": "e2e", "split": "vieneu", "text": text, "path": src}

    intent = e2e / "runs" / "sol-e2e-intent"
    for line in (intent / "run1-result.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"].startswith("int-offpad-"):
            wavs = sorted(intent.rglob(row["id"] + "*.wav"))
            sample = {"id": row["id"], "set": "e2e", "split": "offpad", "text": row["text"]}
            if wavs:
                yield {**sample, "path": wavs[0]}
            else:
                tails = (2.5, 0, 2.5, 0.5)
                yield {**sample, "path": cache / row["fixture"], "lead_s": row["lead_s"],
                       "tail_s": tails[int(row["id"][-1])]}


def _sample(rows, count, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row.get("cond")].append(row)
    if not groups or count >= len(rows):
        return rows
    quotas = [count * len(group) / len(rows) for group in groups.values()]
    counts = [int(quota) for quota in quotas]
    remainders = sorted(range(len(quotas)), key=lambda i: quotas[i] - counts[i], reverse=True)
    for i in remainders[:count - sum(counts)]:
        counts[i] += 1
    return [row for group, n in zip(groups.values(), counts) for row in rng.sample(group, n)]


def _replay(tr, chunks):
    elapsed, tick, partial_count = 0.0, config.STT_PARTIAL_INTERVAL_S, 0
    for data, duration in chunks:
        tr.feed(data)
        elapsed += duration
        if elapsed + 1e-9 >= tick:
            tick += config.STT_PARTIAL_INTERVAL_S
            if not partial_count and tr.has_new_audio():
                tr.partial()
                partial_count += 1
            if config.VAD_EARLY_FINAL and tr.speech_ended and tr.span_key() != tr.final_key:
                tr.final()
    return tr.final(), None, partial_count, None


async def _realtime(tr, chunks):
    stop = asyncio.Event()
    early = None
    early_key = None
    partial_count = 0

    async def finish_early():
        nonlocal early_key
        text = await tr.final_async()
        key = tr.final_key
        early_key = key if text and tr.span_key() == key else None
        return text

    async def partials():
        nonlocal early, partial_count
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), config.STT_PARTIAL_INTERVAL_S)
                return
            except TimeoutError:
                pass
            if tr.has_new_audio():
                await tr.partial_async()
                partial_count += 1
            if (config.VAD_EARLY_FINAL and tr.speech_ended and (early is None or early.done())
                    and early_key != tr.span_key()):
                early = asyncio.create_task(finish_early())

    task = asyncio.create_task(partials())
    when = time.perf_counter()
    for data, duration in chunks:
        tr.feed(data)
        when += duration
        await asyncio.sleep(max(0, when - time.perf_counter()))
    released = time.perf_counter()
    stop.set()
    await task
    text = await early if early is not None else ""
    early_hit = early_key is not None and early_key == tr.span_key()
    if tr.has_speech and not early_hit:
        text = await tr.final_async()
    return text, (time.perf_counter() - released) * 1000, partial_count, early_hit


def _errors(ref, hyp):
    """Levenshtein, ưu tiên ít chèn trước từ tham chiếu đầu tiên nếu đồng hạng."""
    prev = [(j, j) for j in range(len(hyp) + 1)]
    for i, word in enumerate(ref, 1):
        cur = [(i, 0)]
        for j, heard in enumerate(hyp, 1):
            sub, head_sub = prev[j - 1]
            delete, head_delete = prev[j]
            insert, head_insert = cur[j - 1]
            cur.append(min((sub + (word != heard), head_sub),
                           (delete + 1, head_delete), (insert + 1, head_insert)))
        prev = cur
    return prev[-1]


async def _run(args, rows, output):
    stt._load_asr()
    warm = _chunks(rows[0])
    for mode in args.modes:
        _replay(StreamingTranscriber("audio/wav", _segmenter(mode), dual=False), warm)
    started = time.monotonic()
    for i, row in enumerate(rows):
        chunks = _chunks(row)
        offset = i % len(args.modes)
        modes = args.modes[offset:] + args.modes[:offset]
        reference = norm_words(row["text"])
        keys = keys_of(row) if row["set"] == "cmd" else []
        keys += [key for key in KEYWORDS if contains(row["text"], key) and key not in keys]
        for mode in modes:
            seg = _segmenter(mode)
            tr = StreamingTranscriber("audio/wav", seg, dual=False)
            text, ms, partial_count, early_hit = (
                await _realtime(tr, chunks) if args.realtime else _replay(tr, chunks)
            )
            errors, head = _errors(reference, norm_words(text))
            record = {k: row[k] for k in ("id", "set", "split", "cond", "text", "lead_s", "tail_s") if k in row}
            record.update(mode=mode, hypothesis=text, errors=errors, ref_words=len(reference),
                          head_insertions=head, keywords={key: contains(text, key) for key in keys},
                          first_speech=seg.first_speech, span=seg.span(),
                          final_stt_ms=round(ms, 3) if ms is not None else None, partials=partial_count,
                          source=str(row["path"]))
            if early_hit is not None:
                record["early_final_hit"] = early_hit
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
        if i < 12 or (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"{i + 1}/{len(rows)} clip ({time.monotonic() - started:.1f} s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--e2e", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cmd", type=int, default=2400, help="Số clip lệnh cho lượt đo WER")
    parser.add_argument("--cmd-complement", type=int, default=0,
                        help="Chỉ đo clip lệnh ngoài mẫu --cmd N đã chạy với cùng seed")
    parser.add_argument("--e2e-only", action="store_true")
    parser.add_argument("--realtime", type=int, default=0, help="Số clip cmd/VietMed để đo độ trễ ở tốc độ 1×")
    parser.add_argument("--shard", type=int, default=0, help="Chỉ số phần, bắt đầu từ 0")
    parser.add_argument("--shards", type=int, default=1, help="Số phần để chia lượt đo WER")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or (args.realtime and args.shards != 1):
        parser.error("Dùng 0 <= shard < shards. Đo tốc độ thật chỉ chạy một phần.")
    if args.cmd_complement and (args.e2e_only or args.realtime):
        parser.error("--cmd-complement chỉ dùng cho lượt đo WER clip lệnh.")
    if min(args.cmd, args.cmd_complement, args.realtime) < 0:
        parser.error("Số clip cần đo phải không âm.")

    rng = random.Random(SEED)
    rows = []
    if not args.e2e_only:
        manifest = load_manifest(args.cache)
        cmd = [row for row in manifest if row["set"] == "cmd"]
        vietmed = [row for row in manifest if row["set"] == "vietmed"]
        if args.cmd_complement:
            done = {row["id"] for row in _sample(cmd, args.cmd_complement, rng)}
            rows = [row for row in cmd if row["id"] not in done]
        elif args.realtime:
            # Chủ động lấy thêm giọng thật để p90 không chỉ phản ánh clip lệnh ngắn.
            n_vietmed = min(len(vietmed), args.realtime // 4)
            rows = _sample(cmd, args.realtime - n_vietmed, rng) + _sample(vietmed, n_vietmed, rng)
        else:
            rows = _sample(cmd, args.cmd, rng) + vietmed
        rows = [{**row, "path": args.cache / row["wav"]} for row in rows]
        rng.shuffle(rows)
    e2e_rows = list(_e2e_rows(args.cache, args.e2e)) if args.shard == 0 and not args.cmd_complement else []
    rows = e2e_rows + rows[args.shard::args.shards]
    if not rows:
        parser.error("Không có clip trong phần đã chọn.")
    with tempfile.TemporaryDirectory(prefix="seevia-vadbench-") as cache, args.out.open(
        "x", encoding="utf-8", buffering=1
    ) as output:
        config._CACHE_ROOT = cache
        asyncio.run(_run(args, rows, output))


if __name__ == "__main__":
    main()
