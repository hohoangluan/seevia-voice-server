import sqlite3

from services import poi
from services.walking_route import Guidance, Route


def _step(coords, kind, modifier="straight", name=""):
    return {"geometry": {"coordinates": coords}, "name": name,
            "maneuver": {"type": kind, "modifier": modifier}}


def test_guidance_speaks_approach_turn_and_arrival_once_in_order():
    start = (106.7, 10.77)
    first = (106.701, 10.77)
    second = (106.701, 10.769)
    end = (106.702, 10.769)
    route = Route.from_osrm({"routes": [{"legs": [{"steps": [
        _step([start, first], "depart"),
        _step([first, second], "turn", "right", "Lê Lợi"),
        _step([second, end], "turn", "left", "Pasteur"),
        _step([end], "arrive"),
    ]}]}]})
    nav = Guidance(route)
    samples = [(10.77, 106.7008), (10.77, 106.7009), (10.77, 106.701),
               (10.7692, 106.701), (10.769, 106.701), (10.769, 106.702)]
    lines = [line for position in samples if (line := nav.update(position)[1])]
    assert lines == [
        "Khoảng 20 mét nữa rẽ phải vào Lê Lợi.", "Rẽ phải vào Lê Lợi tại đây.",
        "Khoảng 20 mét nữa rẽ trái vào Pasteur.", "Rẽ trái vào Pasteur tại đây.",
        "Đã tới nơi.",
    ]


def test_offroute_does_not_advance_progress_or_claim_arrival():
    route = Route.from_osrm({"routes": [{"legs": [{"steps": [
        _step([(106.7, 10.77), (106.701, 10.77)], "depart"),
    ]}]}]})
    nav = Guidance(route)
    assert nav.update((10.7703, 106.701)) == ("off_route", None)
    assert nav.progress == 0


def test_destination_folds_accents_ranks_distance_and_deduplicates(tmp_path):
    index = tmp_path / "poi.sqlite"
    with sqlite3.connect(index) as db:
        poi.create_schema(db)
        poi.insert_places(db, [
            ("Chợ Bến Thành", 10.7726, 106.6980, 0), ("Chợ Bến Thành", 10.7726, 106.6992, 0),
            ("Chợ Bến Thành", 12.21, 109.19, 0), ("Ga Bến Thành", 10.7701, 106.6966, 0),
        ])
    (place,) = poi.find_destination("CHO BEN THANH", 10.7769, 106.7009, index)
    assert place.name == "Chợ Bến Thành"
    assert place.lng == 106.6992
    assert poi.find_destination("nơi không có thật", 10.7769, 106.7009, index) == ()


def test_start_outside_the_mapped_walkway_waits_for_entry_without_rerouting():
    route = Route.from_osrm({"routes": [{"legs": [{"steps": [
        _step([(106.7, 10.77), (106.701, 10.77)], "depart"),
    ]}]}]})
    origin = (10.7704, 106.7)
    nav = Guidance(route, origin)
    assert nav.update(origin) == ("joining", None)
    assert nav.update((10.7706, 106.7)) == ("off_route", None)
    assert nav.update(route.points[0]) == ("on_route", None)
    assert nav.update(origin) == ("off_route", None)
