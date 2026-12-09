"""Ghép wire.jsonl của một lần đo với turns.jsonl từ tools.load_profile."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from tools.load_test import FLOWS, quantiles

EXPECTED = {"chat": ("A", "chat"), "image": ("A", "hazard"), "ocr": ("B", "ocr")}


def rows(path):
    with path.open() as fh:
        return [json.loads(line) for line in fh]


def stages(records, *keys) -> dict:
    return {key: quantiles(row.get(key) for row in records) for key in keys}


def summarize(wire_path: Path, profile_path: Path) -> dict:
    wire = rows(wire_path)
    clock = json.loads(wire_path.with_name("clock.json").read_text())
    to_unix = clock["unix_ns"] - clock["monotonic_ns"]
    end_ns = max(r.get("ns", r.get("release_ns", clock["monotonic_ns"])) for r in wire)
    devices = {r["device"] for r in wire if "device" in r}
    profile = [r for r in rows(profile_path)
               if r.get("device") in devices or (
                   r.get("stage") == "loop" and clock["unix_ns"] <= r["ts"] * 1e9 <= end_ns + to_unix)]
    by_stage = collections.defaultdict(list)
    for row in profile:
        by_stage[row.get("stage")].append(row)

    nav = [r for r in wire if r["event"] == "frame" and r["mode"] == "nav"]
    nav_keys = {(r["device"], r["seq"]) for r in nav}
    received = [r for r in by_stage["live_receive"] if (r["device"], r["seq"]) in nav_keys]
    processed, hazard = by_stage["nav_process"], by_stage["hazard_ws_send"]
    sent_by_device = collections.defaultdict(list)
    for r in hazard:
        sent_by_device[r["device"]].append(r)
    recv_by_device = collections.defaultdict(list)
    for row in wire:
        if row["event"] == "hazard":
            recv_by_device[row["device"]].append(row)

    alert_rows = []
    for device, sent in sent_by_device.items():
        for source, client in zip(sent, recv_by_device[device]):
            alert_rows.append({**source, "received_ms": source["ms"] + (client["ns"] - source["now_ns"]) / 1e6})

    flows = {}
    for flow in FLOWS:
        turns = [r for r in wire if r["event"] == "turn" and r["flow"] == flow]
        correct = [r for r in turns if (r.get("trace", {}).get("lane"), r.get("intent")) == EXPECTED[flow]
                   and (flow != "ocr" or r.get("capture_ns"))]
        # Hỏi một ảnh vẫn qua cùng gate và resize khi Decision chấm space/ask.
        measured = [r for r in turns if r.get("trace", {}).get("lane") == "A"
                    and r.get("intent") in {"hazard", "space", "ask"}] if flow == "image" else correct
        traces = [{k: v * 1000 for k, v in (r["trace"].get("timings") or {}).items()} for r in measured]
        ids = {r["turn"] for r in measured}
        flows[flow] = {
            "turns": len(turns), "correct_path": len(correct), "same_pipeline": len(measured),
            "errors": sum("error" in r for r in turns),
            **stages(measured, "first_ms", "server_capture_ms", "cam_capture_ms", "capture_first_ms"),
            **stages(traces, "final_stt_s", "intent_s", "route_s", "release_to_reply_s"),
            "tts_first": quantiles(r["ms"] for r in by_stage["tts_first"] if r.get("turn") in ids),
        }

    jobs = collections.defaultdict(list)
    for row in by_stage["executor"]:
        jobs[f'{row["pool"]}/{row["job"]}'].append(row)
    return {
        "devices": len(devices),
        "nav": {
            "sent_frames": len(nav), "received_frames": len(received), "processed_frames": len(processed),
            "safe_processed": sum(r["safe"] for r in processed), "safe_alerts": sum(r["safe"] for r in hazard),
            "frame_to_receive": quantiles(r["ms"] for r in received),
            "receive_to_worker": quantiles(r["wait_ms"] for r in processed),
            "process": quantiles(r["ms"] for r in processed),
            "frame_to_hazard_send": quantiles(r["ms"] for r in hazard),
            "hazard_send_call": quantiles(r["send_ms"] for r in hazard),
            "frame_to_hazard_client": quantiles(r["received_ms"] for r in alert_rows),
        },
        "loop_lag": quantiles(r["ms"] for r in by_stage["loop"]),
        "vad_init": quantiles(r["ms"] for r in by_stage["vad_init"]),
        "stt_feed": stages(by_stage["stt_feed"], "ms", "cpu_ms"),
        "flows": flows,
        "jobs": {name: stages(items, "wait_ms", "ms") for name, items in sorted(jobs.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wire", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.wire, args.profile), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
