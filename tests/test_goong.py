"""Câu "tôi đang ở đâu": địa điểm có tên riêng gần nhất từ Goong, lỗi thì rơi về OSM."""

import pytest

from handlers import chat
from services import goong, poi

_RESULTS = [
    {"name": "55 Đường Đồng Khởi", "types": ["street_address"],
     "formatted_address": "55 Đường Đồng Khởi, Tân Triều, Đồng Nai",
     "geometry": {"location": {"lat": 10.80001, "lng": 106.7}}},
    {"name": "BKDOOR", "types": ["political", "sublocality"], "formatted_address": "BKDOOR, Tân Triều",
     "geometry": {"location": {"lat": 10.80002, "lng": 106.7}}},
    {"name": "QUÁN PHỞ ĐOÀN", "types": ["establishment", "point_of_interest"],
     "formatted_address": "QUÁN PHỞ ĐOÀN, Lô A8 Khu Phố 11, Tân Triều, Đồng Nai",
     "geometry": {"location": {"lat": 10.80005, "lng": 106.7}}},
]


class _Reply:
    def __init__(self, results):
        self.results = results

    def raise_for_status(self):
        pass

    def json(self):
        return {"status": "OK", "results": self.results}


def _serve(monkeypatch, results, key="k"):
    monkeypatch.setattr(goong.config, "GOONG_API_KEY", key)
    monkeypatch.setattr(goong._session, "get", lambda *a, **kw: _Reply(results))


def test_first_proper_name_skips_streets_and_areas(monkeypatch):
    _serve(monkeypatch, _RESULTS)
    assert goong.nearby_place(10.8, 106.7) == ("Quán Phở Đoàn", "Lô A8 Khu Phố 11, Tân Triều, Đồng Nai")


def test_nothing_usable_returns_none(monkeypatch):
    _serve(monkeypatch, _RESULTS[:2])
    assert goong.nearby_place(10.8, 106.7) is None
    _serve(monkeypatch, [{**_RESULTS[2], "geometry": {"location": {"lat": 10.81, "lng": 106.7}}}])  # ~1,1 km
    assert goong.nearby_place(10.8, 106.7) is None
    _serve(monkeypatch, _RESULTS, key="")
    assert goong.nearby_place(10.8, 106.7) is None


def test_error_returns_none_and_never_logs_the_key(monkeypatch, caplog):
    monkeypatch.setattr(goong.config, "GOONG_API_KEY", "bi-mat-123")

    def fail(*args, **kwargs):
        raise goong.requests.ConnectionError("https://rsapi.goong.io/v2/geocode?api_key=bi-mat-123")

    monkeypatch.setattr(goong._session, "get", fail)
    assert goong.nearby_place(10.8, 106.7) is None
    assert "bi-mat-123" not in caplog.text


def test_where_am_i_prefers_goong_and_falls_back(monkeypatch):
    monkeypatch.setattr(chat.visioncare_client, "get_device_location",
                        lambda: {"lat": 10.8, "lng": 106.7, "address": "Tân Triều, Đồng Nai, Việt Nam"})
    chat.reset_location_cache()
    assert chat.refresh_location_once()
    monkeypatch.setattr(goong, "nearby_place", lambda *_: ("Quán Phở Đoàn", "Lô A8, Tân Triều, Đồng Nai"))
    assert chat.where_am_i() == "Bạn đang ở gần Quán Phở Đoàn, Lô A8, Tân Triều, Đồng Nai."
    monkeypatch.setattr(goong, "nearby_place", lambda *_: None)
    monkeypatch.setattr(poi, "nearest_place", lambda *_: None)
    assert chat.where_am_i() == "Bạn đang ở Tân Triều, Đồng Nai, Việt Nam."
    chat.reset_location_cache()


def _fake_places(monkeypatch, places):
    """places: (tên, địa chỉ, mét, lat, lng). AutoComplete trả hết, Detail trả theo place_id."""
    calls = []

    class Reply(_Reply):
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def get(url, params, **kwargs):
        calls.append(url)
        if url.endswith("autocomplete"):
            return Reply({"predictions": [
                {"place_id": str(i), "distance_meters": m,
                 "structured_formatting": {"main_text": name, "secondary_text": address}}
                for i, (name, address, m, _, _) in enumerate(places)]})
        name, _, _, lat, lng = places[int(params["place_id"])]
        return Reply({"result": {"name": name, "geometry": {"location": {"lat": lat, "lng": lng}}}})

    monkeypatch.setattr(goong.config, "GOONG_API_KEY", "k")
    monkeypatch.setattr(goong._session, "get", get)
    monkeypatch.setattr(poi, "find_destination", lambda *_: ())
    return calls


def test_destination_prefers_name_match_over_nearer_unrelated_results(monkeypatch):
    _fake_places(monkeypatch, [
        ("Hoàng My Milk Tea", "Đồng Nai", 5, 10.80001, 106.7),
        ("Hoan Coffee&Tea", "Lô A8, Đồng Nai", 900, 10.808, 106.7),
    ])
    assert goong.find_destination("Hoan Tea", 10.8, 106.7) == (poi.Place("Hoan Coffee&Tea", 10.808, 106.7),)


def test_destination_exact_name_beats_the_street_of_the_same_name(monkeypatch):
    _fake_places(monkeypatch, [
        ("Dường Chợ Bà Thức", "Đồng Nai", 70, 10.8006, 106.7),
        ("Chợ Bà Thức", "Đồng Nai", 230, 10.802, 106.7),
    ])
    assert [p.name for p in goong.find_destination("chợ Bà Thức", 10.8, 106.7)] == ["Chợ Bà Thức"]


def test_destination_merges_nearer_osm_place(monkeypatch):
    _fake_places(monkeypatch, [("Bách hóa Xanh", "Đồng Nai", 8600, 10.877, 106.7)])
    monkeypatch.setattr(poi, "find_destination", lambda *_: (poi.Place("Bách Hóa XANH", 10.805, 106.7),))
    assert goong.find_destination("bách hóa xanh", 10.8, 106.7) == (poi.Place("Bách Hóa XANH", 10.805, 106.7),)


def test_destination_without_key_or_on_error_uses_osm(monkeypatch):
    osm = (poi.Place("Chợ OSM", 10.801, 106.7),)
    monkeypatch.setattr(poi, "find_destination", lambda *_: osm)
    assert goong.find_destination("chợ", 10.8, 106.7) == osm
    monkeypatch.setattr(goong.config, "GOONG_API_KEY", "k")

    def fail(*args, **kwargs):
        raise goong.requests.Timeout()

    monkeypatch.setattr(goong._session, "get", fail)
    assert goong.find_destination("chợ", 10.8, 106.7) == osm


@pytest.mark.parametrize("detail", [
    {"name": "Chợ Cũ", "geometry": {"location": {"lat": 10.8, "lng": 106.7}}},
    {"name": "Chợ Mới", "geometry": {"location": {"lat": 0, "lng": 0}}},
    {"name": "Chợ Mới", "geometry": {"location": {"lat": 91, "lng": 106.7}}},
    {"name": "Chợ Mới", "geometry": {"location": {"lat": 10.8, "lng": float("nan")}}},
    {"name": "Chợ Mới", "geometry": {"location": {"lat": "10.8", "lng": None}}},
])
def test_direct_lookup_rejects_mismatched_or_unusable_detail(monkeypatch, detail):
    _fake_places(monkeypatch, [("Chợ Mới", "Phường A", 30, 10.8, 106.7)])
    get = goong._get
    monkeypatch.setattr(goong, "_get", lambda url, **kw:
                        {"result": detail} if url.endswith("detail") else get(url, **kw))
    assert goong.find_destination("chợ mới", 10.8, 106.7) == ()


def test_malformed_provider_response_still_allows_osm(monkeypatch):
    osm = (poi.Place("Chợ Mới", 10.8, 106.7),)
    monkeypatch.setattr(poi, "find_destination", lambda *_: osm)
    monkeypatch.setattr(goong.config, "GOONG_API_KEY", "k")
    monkeypatch.setattr(goong, "_get", lambda *a, **kw: [])
    assert goong.find_destination("chợ mới", 10.8, 106.7) == osm
    assert goong.nearby_place(10.8, 106.7) is None


def test_nearby_skips_invalid_location_before_valid_one(monkeypatch):
    bad = {**_RESULTS[2], "name": "Sai", "geometry": {"location": {"lat": float("nan"), "lng": 106.7}}}
    _serve(monkeypatch, [bad, _RESULTS[2]])
    assert goong.nearby_place(10.8, 106.7)[0] == "Quán Phở Đoàn"
