"""Đo detector tìm đồ trên COCO val2017 đã có trên máy, có cả truy vấn vắng vật."""

import argparse
import collections
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(str(Path(__file__).resolve().parents[1])) + "/src")  # code lives in src/
from live.find_detector import Box, Detector, unambiguous_box

LABELS = ("bottle", "cup", "bowl", "spoon", "fork", "chair", "book", "clock", "cell phone", "scissors")
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
HYBRID_CONFIDENCE = 0.45


def cases(annotations, image_dir, per_class):
    coco = json.loads(annotations.read_text())
    files = {path.name: path for path in image_dir.glob("*.jpg")}
    images = {row["id"]: row for row in coco["images"] if row["file_name"] in files}
    labels = {row["name"]: row["id"] for row in coco["categories"]}
    by_image = collections.defaultdict(list)
    for row in coco["annotations"]:
        if row["image_id"] in images:
            by_image[row["image_id"]].append(row)
    rng = random.Random(20261210)
    for label in LABELS:
        present, absent = [], []
        for image_id in sorted(images):
            row = images[image_id]
            objects = by_image[image_id]
            matches = [obj for obj in objects if obj["category_id"] == labels[label]]
            if matches:
                boxes = [obj["bbox"] for obj in matches if not obj["iscrowd"]]
                if boxes:
                    present.append((row, boxes))
            elif any(obj["category_id"] in labels.values() for obj in objects):
                absent.append((row, []))
        count = min(per_class, len(present), len(absent))
        if not count:
            raise ValueError(f"Thiếu ảnh dương/âm cho {label}")
        for row, boxes in rng.sample(present, count) + rng.sample(absent, count):
            yield label, files[row["file_name"]], boxes


def camera_frame(path, boxes, size):
    with Image.open(path) as image:
        w, h = image.size
        # Giữ tỉ lệ vật, đệm hai mép để mọi hộp COCO vẫn nằm trên ảnh 4:3.
        image = ImageOps.pad(image.convert("RGB"), size)
    scale = min(size[0] / w, size[1] / h)
    pad_x, pad_y = (size[0] - w * scale) / 2, (size[1] - h * scale) / 2
    truth = [Box((x * scale + pad_x) / size[0], (y * scale + pad_y) / size[1],
                 ((x + bw) * scale + pad_x) / size[0], ((y + bh) * scale + pad_y) / size[1])
             for x, y, bw, bh in boxes]
    buffer = io.BytesIO()
    # Firmware q12–15 dùng thang ngược, PIL lấy 85 làm xấp xỉ.
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue(), truth


def classify(top, truth):
    if top is None:
        return "miss" if truth else "correct_rejection"
    if not truth:
        return "false_positive"
    return "correct" if any(top.iou(box) >= 0.5 for box in truth) else "wrong_box"


def main():
    import numpy as np
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--text-weights", type=Path, help="MobileCLIP cho YOLOE, bỏ trống để đo YOLO-World")
    parser.add_argument("--grounding-dir", type=Path, help="Đo thêm tìm lại bằng Grounding DINO khi YOLOE không thấy")
    parser.add_argument("--camera-width", type=int, choices=(320, 640), default=640)
    parser.add_argument("--inference-size", type=int, default=640)
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    size = (args.camera_width, args.camera_width * 3 // 4)
    rows = [(label, path.name, *camera_frame(path, boxes, size))
            for label, path, boxes in cases(args.annotations, args.images, args.per_class)]
    started = time.perf_counter()
    detector = Detector(args.weights, args.text_weights, size=args.inference_size)
    detector.detect(rows[0][2], rows[0][0], THRESHOLDS[0])
    cold_ms = (time.perf_counter() - started) * 1000
    grounder, ground_ms, hybrid, primary = None, [], collections.Counter(), collections.Counter()
    if args.grounding_dir is not None:
        from live.find_grounding import Grounder

        grounder = Grounder(args.grounding_dir)
        grounder.detect(rows[0][2], rows[0][0])
    results = []
    for label, name, jpeg, truth in rows:
        detector.set_target(label)
        started = time.perf_counter()
        found = detector.detect(jpeg, label, THRESHOLDS[0])
        elapsed = (time.perf_counter() - started) * 1000
        top = max(found, key=lambda box: box.score, default=None)
        row = {"label": label, "image": name, "present": bool(truth), "ms": elapsed,
               "score": top.score if top else 0.0,
               "iou": max((top.iou(box) for box in truth), default=0.0) if top else 0.0}
        if grounder is not None:
            accepted = [box for box in found if box.score >= HYBRID_CONFIDENCE]
            best = unambiguous_box(accepted)
            primary[classify(best, truth)] += 1
            if not accepted:
                started = time.perf_counter()
                best = unambiguous_box(grounder.detect(jpeg, label))
                ground_ms.append((time.perf_counter() - started) * 1000)
            row["hybrid"] = classify(best, truth)
            hybrid[row["hybrid"]] += 1
        results.append(row)
    stats = {}
    for threshold in THRESHOLDS:
        counts = collections.Counter()
        for row in results:
            if row["score"] < threshold:
                counts["miss" if row["present"] else "correct_rejection"] += 1
            elif row["iou"] >= 0.5:
                counts["correct"] += 1
            else:
                counts["wrong_box" if row["present"] else "false_positive"] += 1
        stats[str(threshold)] = dict(counts)
    p50, p90 = np.percentile([row["ms"] for row in results], [50, 90])
    gpu_rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    gpu_mib = next((int(line.split(",")[1]) for line in gpu_rows if line.split(",")[0] == str(os.getpid())), None)
    summary = {"weights": args.weights.name, "gpu": torch.cuda.get_device_name(), "size": size,
               "inference_size": args.inference_size, "cold_ms": cold_ms, "p50_ms": p50, "p90_ms": p90,
               "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
               "process_sample_mib": gpu_mib, "count": len(results), "thresholds": stats}
    if ground_ms:
        g50, g90 = np.percentile(ground_ms, [50, 90])
        summary["grounding"] = {"calls": len(ground_ms), "p50_ms": g50, "p90_ms": g90,
                                "primary": dict(primary), "hybrid": dict(hybrid)}
    args.output.write_text(json.dumps({**summary, "frames": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
