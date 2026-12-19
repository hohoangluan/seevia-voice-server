#!/usr/bin/env python3
"""Thêm một địa điểm vào data/custom_places.tsv (VH tự đọc lại, không cần restart).

    python tools/add_poi.py "Hoan Tea" "10.9850424, 106.8416003"
    python tools/add_poi.py "Hoan Tea" "https://www.google.com/maps/place/.../@10.98504,106.84160,17z/..."
    python tools/add_poi.py --list
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(str(Path(__file__).resolve().parents[1])) + "/src")  # code lives in src/
from services.poi import CUSTOM_PATH

_PAIR = r"(-?\d{1,3}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)"
_PATTERNS = (  # link Google Maps: ưu tiên toạ độ của chính điểm (!3d!4d), rồi tới tâm bản đồ (@)
    re.compile(r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)"),
    re.compile(r"@" + _PAIR),
    re.compile(r"^\s*" + _PAIR + r"\s*$"),  # chữ nhấn giữ trên Google Maps: "10.985, 106.841"
)


def parse_coords(text):
    for pattern in _PATTERNS:
        if match := pattern.search(text):
            lat, lng = float(match.group(1)), float(match.group(2))
            if 8 <= lat <= 24 and 102 <= lng <= 110:  # trong Việt Nam; chặn nhầm thứ tự lng,lat
                return lat, lng
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?")
    parser.add_argument("where", nargs="?", help='"lat, lng" hoặc link Google Maps dài')
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--file", type=Path, default=CUSTOM_PATH)
    args = parser.parse_args()
    if args.list:
        print(args.file.read_text(encoding="utf-8") if args.file.exists() else "(chưa có địa điểm nào)")
        return 0
    if not args.name or not args.where:
        parser.error("cần tên và toạ độ")
    coords = parse_coords(args.where)
    if coords is None:
        print("Không đọc được toạ độ trong Việt Nam. Dán dạng 10.9850, 106.8416 hoặc link maps dài (không phải "
              "link rút gọn maps.app.goo.gl).", file=sys.stderr)
        return 1
    args.file.parent.mkdir(parents=True, exist_ok=True)
    with args.file.open("a", encoding="utf-8") as f:
        f.write(f"{args.name.strip()}\t{coords[0]:.7f}\t{coords[1]:.7f}\n")
    print(f"Đã thêm: {args.name.strip()} ({coords[0]:.7f}, {coords[1]:.7f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
