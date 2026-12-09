"""Đo paired vật cản v2. Dùng bàn đo/dữ liệu ngoài worktree qua PYTHONPATH.

PYTHONPATH=<evaluations>:<vh-vat-can> SEEVIA_VH_DIR=<vh-vat-can> \
    python <vh-vat-can>/evaluations/bench/hazard_v2.py --out <dir> indoor
"""

import argparse
import asyncio
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from bench import common

common.setup()

import config
from bench import hazard_detect as hd
from bench import hazard_models as hm
from lanes import nav_live
from live import hazard, protocol

VEHICLES = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}
INDOOR_CAPTION = re.compile(
    r"\b(kitchen|restaurant|cafeteria|cafe|caf[eé]|diner|bakery|supermarket|grocery store|shop|food court)s?\b",
    re.IGNORECASE,
)
INDOOR_ANCHORS = {"oven", "microwave", "refrigerator", "sink", "toaster", "dining table", "chair", "bench", "cup"}

PRESETS = {
    "qvga": (320, 240, 15),
    "vga": (640, 480, 12),
}


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def indoor_data(out):
    instances = json.loads((out / "instances_val2017.json").read_text())
    captions = json.loads((out / "captions_val2017.json").read_text())
    categories = {c["id"]: c["name"] for c in instances["categories"]}
    seen = defaultdict(set)
    for annotation in instances["annotations"]:
        seen[annotation["image_id"]].add(categories[annotation["category_id"]])
    indoor = defaultdict(list)
    for annotation in captions["annotations"]:
        image_id = annotation["image_id"]
        if INDOOR_CAPTION.search(annotation["caption"]):
            indoor[image_id].append(annotation["caption"])
    selected = [
        {"id": i["id"], "file_name": i["file_name"], "labels": sorted(seen[i["id"]]), "captions": indoor[i["id"]]}
        for i in sorted(instances["images"], key=lambda row: row["id"])
        if i["id"] in indoor and seen[i["id"]] & INDOOR_ANCHORS and not seen[i["id"]] & VEHICLES
    ]
    image_dir = out / "coco_indoor"
    image_dir.mkdir(exist_ok=True)

    def fetch(row):
        name = row["file_name"]
        path = image_dir / name
        if not path.exists():
            url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{name}"
            with urllib.request.urlopen(url, timeout=30) as response:
                path.write_bytes(response.read())
        assert cv2.imread(str(path)) is not None, path

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, selected))
    write_json(out / "indoor_manifest.json", selected)
    print(f"COCO val trong nhà, không nhãn xe: {len(selected)} ảnh")


def encode(bgr, size):
    w, h, quality = PRESETS[size]
    small = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Không mã hóa được JPG")
    return buf.tobytes()


def prepare_capture(out):
    """Tạo JPEG một lần, mọi model dùng đúng cùng byte đầu vào."""
    cv2.setNumThreads(1)
    dirs = {size: out / "capture" / size for size in PRESETS}
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    def save(name):
        bgr = cv2.imread(os.path.join(hd.IMG_DIR, name))
        for size, folder in dirs.items():
            path = folder / name
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(encode(bgr, size))
                tmp.replace(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save, hd.list_images(None)))


def obstacle_jpeg(out, size, name):
    path = out / "capture" / size / name
    if path.exists():
        return path.read_bytes()
    return encode(cv2.imread(os.path.join(hd.IMG_DIR, name)), size)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def pipeline(area_v2):
    config.HAZARD_LOGIC, config.HAZARD_AREA_V2 = "area", area_v2
    clock = Clock()
    return hazard.make_tracker(), hazard.make_anti(clock), clock


def replay(detections, area_v2, fps, seconds=30):
    tracker, anti, clock = pipeline(area_v2)
    alerts = []
    for k in range(seconds * fps):
        clock.t = k / fps
        hz = anti.decide(tracker.assess(detections, clock.t))
        if hz is not None and hz.level >= 2:
            alerts.append([clock.t, hz.level, hz.kind])
    return alerts


def calibrate(out):
    """Chọn sàn điểm xe trên VAL. Giữ các lớp khác ở ngưỡng vận hành."""
    kinds = {"car", "motorbike", "bicycle", "truck", "bus", "tricycle"}
    grids = (0.35, 0.55, 0.60, 0.65, 0.70)
    results = {}
    for tag in ("coco_n", "ft_11s_last", "ft_26s_last", "ft_11m_last"):
        path = sorted((Path(common.RESULTS) / "hazard_models" / tag / "val").glob("*_detect.json"))[-1]
        rows = hm.per_sample(str(path))
        results[tag] = {}
        for threshold in grids:
            hits = n_gt = tp = n_dets = 0
            for im in rows:
                if im["group"] == "coco":
                    continue
                truth = [g for g in im["gt"] if g["cls"] in kinds and g["in_lane"] and not g["difficult"]]
                dets = []
                for kind, score, box in map(hd.parse_det, im["dets_any"]["glass"]):
                    x0, y0, x1, y1 = box
                    if kind in kinds and score >= threshold and (
                        hd.LANE_X[0] <= (x0 + x1) / 2 <= hd.LANE_X[1]
                        and (x1 - x0) * (y1 - y0) >= hd.LANE_AREA
                    ):
                        dets.append((kind, box))
                iou = hd.iou_matrix(
                    np.array([g["box"] for g in truth]).reshape(-1, 4),
                    np.array([b for _, b in dets]).reshape(-1, 4),
                )
                same = np.array([[g["cls"] == k for k, _ in dets] for g in truth], dtype=bool).reshape(iou.shape)
                correct = (iou >= hd.IOU) & same
                hits += int(correct.any(axis=1).sum())
                n_gt += len(truth)
                tp += int(correct.any(axis=0).sum())
                n_dets += len(dets)
            results[tag][threshold] = {
                "hits": hits, "gt": n_gt, "precision": tp / n_dets, "tp": tp, "detections": n_dets,
            }
    selected = min(
        t for t in grids[1:]
        if all(series[t]["precision"] > series[0.35]["precision"] for series in results.values())
    )
    write_json(out / "vehicle_validation.json", {"selected": selected, "models": results})


def measure_indoor(detector, out, size, fps, real_dir):
    manifest = json.loads((out / "indoor_manifest.json").read_text())
    groups = {"coco": [(out / "coco_indoor" / row["file_name"], str(row["id"])) for row in manifest]}
    if real_dir:
        groups["real"] = [(p, p.parent.name) for p in sorted(real_dir.glob("*/image.jpg"))]
    result = {}
    for group, files in groups.items():
        rows = {False: [], True: []}
        for path, key in files:
            bgr = cv2.imread(str(path))
            jpeg = encode(bgr, size) if group == "coco" else path.read_bytes()
            detections = detector.detect(nav_live._decode(jpeg))
            for v2 in rows:
                rows[v2].append({"id": key, "alerts": replay(detections, v2, fps)})
        result[group] = {}
        for v2, clips in rows.items():
            sent = sum(len(r["alerts"]) for r in clips)
            n = len(clips) * 30 * fps
            result[group]["v2" if v2 else "legacy"] = {
                "clips": len(clips), "frames": n, "alerts": sent,
                "alerts_per_frame": sent / n if n else None,
                "clips_with_alert": sum(bool(r["alerts"]) for r in clips),
                "max_repeats_after_first": max((max(0, len(r["alerts"]) - 1) for r in clips), default=0),
                "level3": sum(level == 3 for r in clips for _, level, _ in r["alerts"]),
                "per_clip": clips,
            }
    return result


def measure_obstacles(detector, out, size, fps, area_v2, limit):
    names = hd.list_images(limit)
    tracker, anti, clock = pipeline(area_v2)
    rows, detect_ms, total_ms, sizes = [], [], [], []
    for index, name in enumerate(names):
        ann = hd.parse_ann(os.path.join(hd.ANN_DIR, Path(name).stem + ".xml"))
        jpeg = obstacle_jpeg(out, size, name)
        sizes.append(len(jpeg))
        clock.t = index / fps
        begin = time.perf_counter()
        frame = nav_live._decode(jpeg)
        before_detect = time.perf_counter()
        dets = detector.detect(frame)
        detect_ms.append((time.perf_counter() - before_detect) * 1000)
        alert = anti.decide(tracker.assess(dets, clock.t))
        if alert:
            protocol.hazard(alert.level, alert.dir, alert.kind)
        total_ms.append((time.perf_counter() - begin) * 1000)
        kept = [
            hd.fmt_det(d) for d in dets
            if not area_v2 or d.group != "vehicle" or d.score >= config.HAZARD_VEHICLE_MIN_SCORE
        ]
        rows.append({"name": name, "group": hd.group_of(name), "gt": ann["gt"], "dets_any": {"glass": kept}})
        if (index + 1) % 400 == 0:
            print(size, f"{index + 1}/{len(names)}", flush=True)
    return {
        "non_coco": hm.lane_pr(rows, config.HAZARD_MIN_SCORE),
        "all": hm.lane_pr(rows, config.HAZARD_MIN_SCORE, group="all"),
        "detect": common.latency_summary(detect_ms),
        "total": common.latency_summary(total_ms),
        "jpeg_bytes": int(np.mean(sizes)),
    }


async def paced(detector, out, size, fps, count, area_v2):
    """Một kính phát JPEG theo nhịp thật, đo đến quyết định/JSON trong server."""
    tracker, anti, clock = pipeline(area_v2)
    jpegs = [obstacle_jpeg(out, size, name) for name in hd.list_images(count)]
    elapsed = []
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as pool:
        start = loop.time()
        for k, jpeg in enumerate(jpegs):
            await asyncio.sleep(max(0, start + k / fps - loop.time()))
            begin = loop.time()
            clock.t = begin
            hz, _, _ = await loop.run_in_executor(pool, nav_live.process_frame, detector, tracker, jpeg, begin)
            alert = anti.decide(hz)
            if alert:
                protocol.hazard(alert.level, alert.dir, alert.kind)
            elapsed.append((loop.time() - begin) * 1000)
    return common.latency_summary(elapsed)


def load_detector(path, imgsz, class_map, profile):
    if class_map:
        hazard._CLASSES = hazard._load_classes(class_map)
    if profile:
        config.HAZARD_MODEL_PROFILE = profile
        config.HAZARD_MODEL_PATH = str(path)
        config.HAZARD_IMGSZ = imgsz
        detector = hazard.detector()
    else:
        detector = hazard.OnnxYolo(str(path), imgsz)
    if detector.provider != "CUDAExecutionProvider":
        raise RuntimeError(f"Yêu cầu CUDA, nhận {detector.provider}")
    for _ in range(12):
        detector.detect(np.zeros((240, 320, 3), np.uint8))
    return detector


def model(out, args):
    config.HAZARD_MIN_SCORE = 0.35
    config.HAZARD_VEHICLE_MIN_SCORE = 0.55
    detector = load_detector(args.weights, args.imgsz, args.class_map, args.profile)
    results = {}
    for size in args.sizes:
        results[size] = {}
        if not args.skip_obstacle:
            results[size]["obstacle"] = measure_obstacles(detector, out, size, args.fps, not args.legacy, args.limit)
            print(size, results[size]["obstacle"], flush=True)
        if args.paced:
            results[size]["paced"] = asyncio.run(paced(detector, out, size, args.fps, args.paced, not args.legacy))
        if not args.skip_indoor:
            results[size]["indoor"] = measure_indoor(detector, out, size, args.fps, args.real_dir)
        meta = common.run_meta({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
        write_json(out / f"{args.tag}.json", {"meta": meta, "provider": detector.provider, "sizes": results})


def logic(out, args):
    from bench import hazard_logic as hl
    from bench import hazard_scenarios as hs

    class LivePipeline:
        def __init__(self, v2):
            self.tracker, self.anti, self.clock = pipeline(v2)

        def frame(self, k, detections, t, ego):
            self.clock.t = t
            hz = self.tracker.assess(detections, t)
            sent = self.anti.decide(hz)
            return sent or hz, sent is not None

    scenarios = hs.generate_all(args.seeds, split=args.split)
    by_policy = {}
    for v2 in (False, True):
        records = [hl.simulate(scn, lambda: LivePipeline(v2)) for scn in scenarios]
        by_kind = {}
        for kind in sorted({r["type"] for r in records}):
            selected = [r for r in records if r["type"] == kind]
            deadline_ms = []
            for row in selected:
                danger = row["t_danger_frame"]
                if danger is not None:
                    level3 = next((k for k, level in row["beeps"] if level == 3), None)
                    deadline_ms.append(round((row["times"][level3] - row["times"][danger]) * 1000, 2)
                                       if level3 is not None else None)
            by_kind[kind] = {
                "n": len(selected), "alerts": sum(len(r["beeps"]) for r in selected),
                "timely_l3": sum(ms is not None and ms <= 300 for ms in deadline_ms),
                "max_l3_delay_ms": max((ms for ms in deadline_ms if ms is not None), default=None),
                "l3_delay_ms_by_seed": deadline_ms,
            }
        safe = [r for r in records if not r["positive"]]
        by_kind["_summary"] = {
            "safe_scenarios": len(safe),
            "safe_alerts": sum(len(r["beeps"]) for r in safe),
            "safe_minutes": sum(r["minutes"] for r in safe),
            "elapsed_ms": common.latency_summary([us / 1000 for row in records for us in row["_us"]]),
        }
        by_policy["v2" if v2 else "legacy"] = by_kind
    for kind, group in [("bench", "static"), ("car", "vehicle")]:
        d = hazard.Detection(kind, group, 0.9, (0.25, 0.1, 0.75, 0.85))
        for v2 in (False, True):
            print(kind, v2, replay([d], v2, hs.FPS))
    write_json(out / f"logic_{args.split}_{hs.FPS}fps.json", by_policy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    commands = ap.add_subparsers(dest="command", required=True)
    commands.add_parser("indoor")
    commands.add_parser("capture")
    commands.add_parser("calibrate")
    infer = commands.add_parser("model")
    infer.add_argument("--tag", required=True)
    infer.add_argument("--weights", type=Path, required=True)
    infer.add_argument("--class-map", type=Path)
    infer.add_argument("--profile", choices=["obstacle"])
    infer.add_argument("--imgsz", type=int, default=320)
    infer.add_argument("--sizes", nargs="+", choices=PRESETS, default=list(PRESETS))
    infer.add_argument("--fps", type=int, default=8)
    infer.add_argument("--legacy", action="store_true")
    infer.add_argument("--limit", type=int)
    infer.add_argument("--skip-indoor", action="store_true")
    infer.add_argument("--skip-obstacle", action="store_true")
    infer.add_argument("--real-dir", type=Path)
    infer.add_argument("--paced", type=int, default=0)
    simulation = commands.add_parser("logic")
    simulation.add_argument("--seeds", type=int, default=50)
    simulation.add_argument("--split", default="fps")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "indoor":
        indoor_data(args.out)
    elif args.command == "capture":
        prepare_capture(args.out)
    elif args.command == "calibrate":
        calibrate(args.out)
    elif args.command == "logic":
        logic(args.out, args)
    else:
        model(args.out, args)


if __name__ == "__main__":
    main()
