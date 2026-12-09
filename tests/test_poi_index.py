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
    monkeypatch.setattr(poi, "nearby_name", lambda *_: "Chợ Thử")
    assert list(chat.handle(None, "Tôi đang ở đâu?")) == ["Bạn đang ở gần Chợ Thử, 12 Nguyễn Huệ."]
    monkeypatch.setattr(poi, "nearby_name", lambda *_: None)
    assert list(chat.handle(None, "Tôi đang ở đâu?")) == ["Bạn đang ở 12 Nguyễn Huệ."]


def test_where_am_i_refetches_an_old_fix_and_says_so_when_it_cannot(monkeypatch):
    import time

    chat.reset_location_cache()
    old = ("x", time.monotonic() - 120, 10.0, 106.0, "Đường Cũ")
    chat._LOCATION_CACHE[chat.device_ctx.current.get()] = old
    monkeypatch.setattr(chat.poi, "nearby_name", lambda lat, lng: None)
    monkeypatch.setattr(chat, "refresh_location_once", lambda: False)
    assert chat.where_am_i() == "Lần định vị trước, bạn ở Đường Cũ."
    chat.reset_location_cache()
