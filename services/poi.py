"""Read-only lookup of nearby named OpenStreetMap places."""

import contextlib
import math
import sqlite3
from pathlib import Path

INDEX_PATH = Path(__file__).resolve().parents[1] / "models/poi/vietnam.sqlite"
_RADIUS_M = 100
_PREFERENCE_M = 15
_EARTH_RADIUS_M = 6_371_008.8


def create_schema(db):
    db.executescript("""
        CREATE TABLE places (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, lat REAL NOT NULL, lng REAL NOT NULL,
            priority INTEGER NOT NULL
        );
        CREATE VIRTUAL TABLE place_bounds USING rtree(id, min_lat, max_lat, min_lng, max_lng);
        CREATE TRIGGER index_place AFTER INSERT ON places BEGIN
            INSERT INTO place_bounds VALUES (new.id, new.lat, new.lat, new.lng, new.lng);
        END;
    """)


def insert_places(db, places):
    db.executemany("INSERT INTO places (name, lat, lng, priority) VALUES (?, ?, ?, ?)", places)


def _distance(lat, lng, place_lat, place_lng):
    d_lat = math.radians(place_lat - lat)
    d_lng = math.radians(place_lng - lng)
    a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(lat)) * math.cos(math.radians(place_lat)) * math.sin(d_lng / 2) ** 2
    return 2 * _EARTH_RADIUS_M * math.asin(math.sqrt(min(1, a)))


def nearby_name(lat, lng, index=INDEX_PATH):
    """Choose a recognisable landmark within 15 m of the nearest candidate."""
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return None
    lat_delta = math.degrees(_RADIUS_M / _EARTH_RADIUS_M)
    lng_delta = lat_delta / max(0.001, math.cos(math.radians(lat)))
    try:
        with contextlib.closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute("""
                SELECT p.name, p.lat, p.lng, p.priority
                FROM place_bounds b JOIN places p ON p.id = b.id
                WHERE b.min_lat <= ? AND b.max_lat >= ? AND b.min_lng <= ? AND b.max_lng >= ?
            """, (lat + lat_delta, lat - lat_delta, lng + lng_delta, lng - lng_delta)).fetchall()
    except sqlite3.Error:
        return None
    candidates = []
    for name, place_lat, place_lng, priority in rows:
        distance = _distance(lat, lng, place_lat, place_lng)
        if distance <= _RADIUS_M:
            candidates.append((distance, priority, name))
    if not candidates:
        return None
    near = min(candidates)[0] + _PREFERENCE_M
    return min((priority, distance, name) for distance, priority, name in candidates if distance <= near)[2]
