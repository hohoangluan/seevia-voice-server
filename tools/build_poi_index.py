#!/usr/bin/env python3
"""Build a local named-POI index from a read-only OpenStreetMap extract."""

import argparse
import contextlib
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import osmium

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(str(Path(__file__).resolve().parents[1])) + "/src")  # code lives in src/
from services.poi import INDEX_PATH, create_schema, insert_places

SOURCE = Path("/data/work/luanhh/local/tripguardian/osrm-data/vietnam-latest.osm.pbf")
RECOGNISABLE = {
    "marketplace", "school", "university", "college", "hospital", "clinic", "bus_station",
    "cafe", "restaurant", "fast_food", "pharmacy", "station", "halt", "bus_stop",
}


def landmark(tags):
    name = (tags.get("name:vi") or tags.get("name") or "").strip()
    if not name:
        return None
    kinds = {tags.get(key) for key in ("amenity", "highway", "railway", "public_transport")}
    if kinds & RECOGNISABLE or tags.get("shop") not in (None, "no", "vacant"):
        return name, 0
    poi_tags = (
        "amenity", "tourism", "leisure", "historic", "office", "healthcare", "craft",
        "building", "man_made", "natural", "aeroway", "sport",
    )
    if any(tags.get(key) for key in poi_tags) or tags.get("place") == "square":
        return name, 1
    return None


class Places(osmium.SimpleHandler):
    def __init__(self, db):
        super().__init__()
        self.db = db
        self.batch = []
        self.count = 0

    def add(self, place, lat, lng):
        name, priority = place
        self.batch.append((name, lat, lng, priority))
        if len(self.batch) >= 5000:
            self.flush()

    def flush(self):
        insert_places(self.db, self.batch)
        self.count += len(self.batch)
        self.batch.clear()

    def node(self, node):
        place = landmark(node.tags)
        if place and node.location.valid():
            self.add(place, node.location.lat, node.location.lon)

    def center(self, place, nodes):
        points = [(node.lat, node.lon) for node in nodes if node.location.valid()]
        if points:
            # Closed rings repeat the first node. Use the centre of the bounding box.
            lats, lngs = zip(*points)
            self.add(place, (min(lats) + max(lats)) / 2, (min(lngs) + max(lngs)) / 2)

    def way(self, way):
        if place := landmark(way.tags):
            self.center(place, way.nodes)

    def area(self, area):
        if not area.from_way() and (place := landmark(area.tags)):
            for ring in area.outer_rings():
                self.center(place, ring)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=INDEX_PATH)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("source and output must be different")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".poi-", suffix=".sqlite", dir=args.output.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with contextlib.closing(sqlite3.connect(temp)) as db, db:
            create_schema(db)
            places = Places(db)
            places.apply_file(str(args.source), locations=True, idx="sparse_mem_array")
            places.flush()
            db.execute("ANALYZE")
        temp.chmod(0o644)
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{places.count:,} POIs → {args.output}")


if __name__ == "__main__":
    main()
