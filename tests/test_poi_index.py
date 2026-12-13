"""Look up a named Vietnamese landmark using only a local index."""

import sqlite3

from handlers import chat
from services import poi


def test_poi_radius_recognizability_and_missing_index(tmp_path):
    index = tmp_path / "poi.sqlite"
    with sqlite3.connect(index) as db:
        poi.create_schema(db)
        poi.insert_places(db, [
            ("Tên lô đất", 10.8, 106.7, 1),
            ("Chợ Thử", 10.80005, 106.7, 0),
            ("Chợ Ngoài Bán Kính", 10.80091, 106.7, 0),
        ])

    assert poi.nearby_name(10.8, 106.7, index) == "Chợ Thử"
    assert poi.nearby_name(10.80045, 106.70085, index) is None
    assert poi.nearby_name(10.8, 106.7, tmp_path / "missing.sqlite") is None
    assert not (tmp_path / "missing.sqlite").exists()


def test_where_am_i_speaks_landmark_and_falls_back_to_existing_address(monkeypatch):
    monkeypatch.setattr(chat.visioncare_client, "get_device_location",
                        lambda: {"lat": 10.8, "lng": 106.7, "address": "12 Nguyễn Huệ"})
    assert chat.refresh_location_once()
    monkeypatch.setattr(poi, "nearest_place", lambda *_: ("Chợ Thử", 12.0))
    assert list(chat.handle(None, "Tôi đang ở đâu?")) == ["Bạn đang ở gần Chợ Thử, 12 Nguyễn Huệ."]
    monkeypatch.setattr(poi, "nearest_place", lambda *_: ("Hoan Tea", 104.0))
    assert list(chat.handle(None, "Tôi đang ở đâu?")) == [
        "Bạn đang ở 12 Nguyễn Huệ, gần Hoan Tea khoảng 100 mét."]
    monkeypatch.setattr(poi, "nearest_place", lambda *_: None)
    assert list(chat.handle(None, "Tôi đang ở đâu?")) == ["Bạn đang ở 12 Nguyễn Huệ."]


def test_where_am_i_refetches_an_old_fix_and_says_so_when_it_cannot(monkeypatch):
    import time

    chat.reset_location_cache()
    old = ("x", time.monotonic() - 120, 10.0, 106.0, "Đường Cũ")
    chat._LOCATION_CACHE[chat.device_ctx.current.get()] = old
    monkeypatch.setattr(chat.poi, "nearest_place", lambda lat, lng: None)
    monkeypatch.setattr(chat, "refresh_location_once", lambda: False)
    assert chat.where_am_i() == "Lần định vị trước, bạn ở Đường Cũ."
    chat.reset_location_cache()


def test_nearest_place_returns_closest_within_wider_radius(tmp_path):
    index = tmp_path / "poi.sqlite"
    with sqlite3.connect(index) as db:
        poi.create_schema(db)
        poi.insert_places(db, [
            ("Giấy Xa", 10.8, 106.70250, 1),       # ~270 m
            ("Hoan Tea", 10.8, 106.70100, 0),      # ~110 m
            ("Quá Xa", 10.8, 106.70500, 0),        # ~550 m
        ])

    name, meters = poi.nearest_place(10.8, 106.7, index)
    assert name == "Hoan Tea" and 100 < meters < 120
    assert poi.nearest_place(10.8, 106.7, index, radius_m=50) is None
    assert poi.nearest_place(10.8, 106.7, tmp_path / "missing.sqlite") is None


def test_custom_places_are_found_and_reread_on_change(tmp_path):
    custom = tmp_path / "custom.tsv"
    custom.write_text("# ghi chú\nHoan Tea\t10.8000500\t106.7000000\nhỏng dòng\n", encoding="utf-8")
    missing = tmp_path / "missing.sqlite"

    name, meters = poi.nearest_place(10.8, 106.7, missing, custom=custom)
    assert name == "Hoan Tea" and meters < 10
    assert poi.nearest_place(10.8, 106.7, missing, custom=tmp_path / "none.tsv") is None

    custom.write_text("Trà Sữa Mới\t10.8000000\t106.7000000\n", encoding="utf-8")
    assert poi.nearest_place(10.8, 106.7, missing, custom=custom)[0] == "Trà Sữa Mới"


def test_add_poi_tool_reads_google_maps_text_and_links():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("add_poi", Path(__file__).parents[1] / "tools/add_poi.py")
    add_poi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(add_poi)

    assert add_poi.parse_coords("10.9850424, 106.8416003") == (10.9850424, 106.8416003)
    url = "https://www.google.com/maps/place/Hoan+Tea/@10.9851,106.8417,17z/data=!3d10.98504!4d106.84160"
    assert add_poi.parse_coords(url) == (10.98504, 106.8416)  # toạ độ điểm thắng tâm bản đồ
    assert add_poi.parse_coords("106.8416, 10.9850") is None    # nhầm thứ tự
    assert add_poi.parse_coords("https://maps.app.goo.gl/abc") is None
