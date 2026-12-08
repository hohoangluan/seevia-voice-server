"""Tra hồ sơ theo mã lượt và chạy lại audio qua VAD/STT hiện tại."""
from __future__ import annotations

import argparse
import json
import re
import wave
from collections import deque
from pathlib import Path

import config
from pipeline.turn_audit import safe_component

_LABELS = {
    "start": "Bắt đầu",
    "ws_in": "Kính gửi",
    "image": "Ảnh vào",
    "partial": "Chữ tạm",
    "early_guess": "Đoán sớm",
    "vad": "Đoạn có tiếng",
    "stt_final": "Chữ cuối",
    "stt_fallback": "Giải lại cả đoạn",
    "stt_filtered": "Chữ bị lọc",
    "decision": "Quyết định",
    "reply": "Lời đáp",
    "ws_out": "Server gửi",
    "spoken": "Câu đã đọc",
    "timings": "Thời gian xử lý",
    "marks": "Mốc server",
    "cancelled": "Bị huỷ",
    "error": "Lỗi lượt",
    "ab_request": "Gửi AB",
    "ab_response": "AB phản hồi",
    "ab_error": "Lỗi AB",
    "ab_callback": "AB báo kết quả",
    "result_spoken": "Đọc kết quả",
    "played": "Kính báo đã phát",
}


def _name_pattern(value: str) -> str:
    if value in ("", ".", ".."):
        return r"anon-[0-9a-f]{6}"
    return re.escape(safe_component(value))


def find_dirs(root: Path, turn: str, device: str | None = None) -> list[Path]:
    pattern = re.compile(rf"{_name_pattern(turn)}-(\d{{6}})(?:-(\d+))?")
    device_pattern = re.compile(_name_pattern(device)) if device is not None else None
    found = []
    for path in root.glob("*/*/*"):
        match = pattern.fullmatch(path.name)
        if match is None or (device_pattern is not None and not device_pattern.fullmatch(path.parent.name)):
            continue
        if path.is_dir():
            found.append((path.parent.parent.name, match[1], int(match[2] or 1), path))
    return [path for _, _, _, path in sorted(found, reverse=True)]


def _read_rows(path: Path):
    try:
        fh = path.open(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return
    with fh:
        for line in fh:
            try:
                row = json.loads(line)
            except ValueError:
                # Có thể đang đọc đúng lúc thread ghi dòng cuối hoặc sau lần ghi bị ngắt.
                continue
            if isinstance(row, dict):
                yield row


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False)


def render(d: Path) -> str:
    events = sorted(_read_rows(d / "events.jsonl"), key=lambda row: row.get("t_ms", 0))
    lines = [f"Hồ sơ {d}"]
    for row in events:
        ms = row.pop("t_ms", 0)
        kind = row.pop("kind", "")
        label = _LABELS.get(kind, kind)
        lines.append(f"{ms:>6} ms  {label}  {_json(row)}")

    lines.append("\nTệp trong hồ sơ")
    lines.extend(f"  {path}" for path in sorted(d.iterdir()) if path.is_file())
    log = d / "log.txt"
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as fh:
            lines.append("\n40 dòng log cuối")
            lines.extend(line.rstrip("\n") for line in deque(fh, maxlen=40))
    return "\n".join(lines)


def list_last(root: Path, n: int, device: str | None = None) -> list[dict]:
    rows = (row for row in _read_rows(root / "index.jsonl") if device is None or row.get("device") == device)
    return list(reversed(deque(rows, maxlen=max(n, 0))))


def replay(d: Path) -> dict:
    import numpy as np

    from pipeline import stt, stt_filter, vad

    with wave.open(str(d / "input.wav"), "rb") as fh:
        if fh.getsampwidth() != 2 or fh.getnchannels() != 1:
            raise ValueError("input.wav phải là PCM16 mono")
        rate = fh.getframerate()
        pcm = fh.readframes(fh.getnframes())
    samples = stt._resample(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0, rate)
    segmenter = vad.Segmenter()
    segmenter.feed(samples)
    span = segmenter.span()
    audio = samples if span is None else samples[span[0]:span[1]]
    raw, mean_log_prob = stt.decode_scored(audio)
    text = stt._normalize(raw)
    return {
        "vad_span": span, "text": text, "mean_log_prob": mean_log_prob,
        "noise": stt_filter.is_noise(text),
        "fallback_ok": stt_filter.accept_fallback(text, mean_log_prob) if span is None else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("turn", nargs="?", metavar="lượt")
    target.add_argument("--last", type=int, metavar="N", help="liệt kê N lượt hoàn tất mới nhất")
    parser.add_argument("--root", type=Path, default=Path(config.TURN_AUDIT_DIR), metavar="DIR")
    parser.add_argument("--device", metavar="D", help="lọc theo mã kính")
    parser.add_argument("--replay", action="store_true", help="chạy lại VAD/STT trên audio đã lưu")
    args = parser.parse_args(argv)

    if args.last is not None:
        if args.last < 0 or args.replay:
            parser.error("--last cần N ≥ 0 và dùng riêng với --replay")
        for row in list_last(args.root, args.last, args.device):
            print(_json(row))
        return 0

    dirs = find_dirs(args.root, args.turn, args.device)
    if not dirs:
        print(f"Không thấy lượt {args.turn!r} trong {args.root}")
        return 1
    for d in dirs:
        print(render(d))
        if args.replay:
            try:
                result = replay(d)
            except Exception as exc:  # noqa: BLE001 - báo lỗi đọc WAV hoặc nạp model ở CLI.
                print(f"Không chạy lại được audio ở {d}: {exc}")
                return 1
            print(f"VAD/STT hiện tại  {_json(result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
