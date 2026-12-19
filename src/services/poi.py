"""Read-only lookup of nearby named OpenStreetMap places."""

import contextlib
import math
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pipeline.hearfix import fold

INDEX_PATH = Path(__file__).resolve().parents[2] / "models/poi/vietnam.sqlite"
CUSTOM_PATH = Path(__file__).resolve().parents[2] / "data/custom_places.tsv"
_RADIUS_M = 100
NEAREST_RADIUS_M = 300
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


@lru_cache(maxsize=4)
def _custom(path: Path, mtime_ns: int, size: int) -> tuple[tuple[str, float, float], ...]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            name, lat, lng = line.split("\t")[:3]
            rows.append((name.strip(), float(lat), float(lng)))
        except ValueError:
            continue  # dòng hỏng thì bỏ, không làm hỏng cả lượt hỏi vị trí
    return tuple(rows)


def custom_places(path: Path | None = None) -> tuple[tuple[str, float, float], ...]:
    """Places the owner added by hand (name<TAB>lat<TAB>lng). Re-read whenever the file changes."""
    path = CUSTOM_PATH if path is None else path
    try:
        stat = path.stat()
        return _custom(path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return ()


def nearest_place(lat, lng, index=INDEX_PATH, radius_m=NEAREST_RADIUS_M, custom=None):
    """Nearest named place within `radius_m`, as (name, metres). A shop/cafe beats a plot of land
    only when it is no more than 15 m further away. None when nothing is in range."""
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return None
    lat_delta = math.degrees(radius_m / _EARTH_RADIUS_M)
    lng_delta = lat_delta / max(0.001, math.cos(math.radians(lat)))
    try:
        with contextlib.closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute("""
                SELECT p.name, p.lat, p.lng, p.priority
                FROM place_bounds b JOIN places p ON p.id = b.id
                WHERE b.min_lat <= ? AND b.max_lat >= ? AND b.min_lng <= ? AND b.max_lng >= ?
            """, (lat + lat_delta, lat - lat_delta, lng + lng_delta, lng - lng_delta)).fetchall()
    except sqlite3.Error:
        rows = []
    rows = [*rows, *((n, a, b, 0) for n, a, b in custom_places(custom))]
    candidates = []
    for name, place_lat, place_lng, priority in rows:
        distance = _distance(lat, lng, place_lat, place_lng)
        if distance <= radius_m:
            candidates.append((distance, priority, name))
    if not candidates:
        return None
    near = min(candidates)[0] + _PREFERENCE_M
    _, distance, name = min((priority, distance, name) for distance, priority, name in candidates
                            if distance <= near)
    return name, distance


def nearby_name(lat, lng, index=INDEX_PATH):
    """Landmark within 100 m (kept for callers that want the tight radius)."""
    found = nearest_place(lat, lng, index, _RADIUS_M)
    return found[0] if found else None


@dataclass(frozen=True)
class Place:
    name: str
    lat: float
    lng: float


@lru_cache(maxsize=2)
def _names(index: Path, mtime_ns: int, custom: tuple = ()) -> dict[str, list[Place]]:
    """Build a folded name index from the existing read-only OSM database."""
    names: dict[str, list[Place]] = {}
    with contextlib.closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as db:
        for name, lat, lng in db.execute("SELECT name, lat, lng FROM places"):
            key = fold(name)
            if key:
                names.setdefault(key, []).append(Place(name, lat, lng))
    for name, lat, lng in custom:
        if key := fold(name):
            names.setdefault(key, []).append(Place(name, lat, lng))
    return names


def prepare_destination_index(index: Path = INDEX_PATH) -> dict[str, list[Place]]:
    try:
        extra = custom_places()
        return _names(index, index.stat().st_mtime_ns, extra)
    except (OSError, sqlite3.Error):
        return {}


def find_destination(query: str, lat: float, lng: float, index: Path = INDEX_PATH) -> tuple[Place, ...]:
    """Return the closest distinct places with the best matching Vietnamese name."""
    key = fold(query)
    if not key:
        return ()
    names = prepare_destination_index(index)
    matches = names.get(key)
    if not matches and len(key) >= 4:
        word_group = f" {key} "
        matches = [place for name, places in names.items() if word_group in f" {name} " for place in places]
    return closest(matches or (), lat, lng)


def closest(matches, lat: float, lng: float) -> tuple[Place, ...]:
    """The nearest match, plus a second one only when it is a different place at a similar distance."""
    if not matches:
        return ()
    ranked = sorted((_distance(lat, lng, p.lat, p.lng), p.name, p.lat, p.lng) for p in matches)
    distance, *best = ranked[0]
    nearest = Place(*best)
    for other_distance, *candidate in ranked[1:]:
        if other_distance > distance * 1.5 + 200:
            break
        other = Place(*candidate)
        if (_distance(nearest.lat, nearest.lng, other.lat, other.lng) >= 160
                or fold(nearest.name) != fold(other.name)):
            return nearest, other
    return (nearest,)
