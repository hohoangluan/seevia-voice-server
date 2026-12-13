"""Goong: địa điểm có tên riêng gần toạ độ và tìm điểm đến (dữ liệu quán nhỏ ở VN đầy đủ hơn OSM)."""

import logging

import requests

import config
from pipeline.hearfix import fold
from services import poi
from services.poi import NEAREST_RADIUS_M, _distance

logger = logging.getLogger(__name__)

_URL = "https://rsapi.goong.io/v2/geocode"
_PLACE_URL = "https://rsapi.goong.io/v2/place/"
_NEAR_KM = 3
_DETAILS = 3  # số điểm gần nhất cần lấy toạ độ
# Chỉ những loại này là "tên riêng": số nhà/tên đường là `street_address`/`route`, khu vực là `political`.
_NAMED = {"establishment", "point_of_interest"}
_session = requests.Session()  # giữ kết nối TLS giữa các lượt hỏi


def _get(url: str, **params):
    reply = _session.get(url, params={**params, "api_key": config.GOONG_API_KEY}, timeout=config.GOONG_TIMEOUT_S)
    reply.raise_for_status()
    return reply.json()


def _warn(exc) -> None:
    # Chỉ ghi tên lỗi và mã HTTP: thông điệp của requests chứa cả URL có api_key.
    status = getattr(getattr(exc, "response", None), "status_code", "")
    logger.warning("Goong không tra được địa điểm: %s %s", type(exc).__name__, status)


def _match_rank(query: str, name: str, address: str) -> int | None:
    """0 đúng tên, 1 tên chứa đủ các từ, 2 tên + địa chỉ chứa đủ các từ, None không liên quan."""
    words = set(query.split())
    if fold(name) == query:
        return 0
    if words <= set(fold(name).split()):
        return 1
    if words <= set(fold(f"{name} {address}").split()):
        return 2
    return None


def _search(query: str, lat: float, lng: float) -> list[poi.Place]:
    """Các điểm khớp tên nhất từ AutoComplete, gần trước. Ném lỗi mạng cho nơi gọi."""
    key, here = fold(query), f"{lat},{lng}"
    found: dict[str, tuple[int, float]] = {}
    # Có `radius` thì ra chỗ gần, không có thì ra chỗ đúng tên ở xa: cần cả hai.
    for extra in ({"radius": _NEAR_KM}, {}):
        body = _get(_PLACE_URL + "autocomplete", input=query, location=here, origin=here, limit=10, **extra)
        for item in body.get("predictions") or []:
            text = item.get("structured_formatting") or {}
            rank = _match_rank(key, text.get("main_text") or "", text.get("secondary_text") or "")
            if rank is not None:
                metres = item.get("distance_meters")
                found[item["place_id"]] = (rank, float("inf") if metres is None else metres)
    if not found:
        return []
    best = min(rank for rank, _ in found.values())
    places = []
    for place_id in sorted((i for i in found if found[i][0] == best), key=lambda i: found[i][1])[:_DETAILS]:
        result = _get(_PLACE_URL + "detail", place_id=place_id)["result"]
        point = result["geometry"]["location"]
        places.append(poi.Place(result["name"], point["lat"], point["lng"]))
    return places


def find_destination(query: str, lat: float, lng: float) -> tuple[poi.Place, ...]:
    """Điểm đến đi bộ: gộp Goong với OSM tại chỗ rồi lấy chỗ gần nhất (tối đa hai để hỏi lại)."""
    local = poi.find_destination(query, lat, lng)
    if not config.GOONG_API_KEY or not fold(query):
        return local
    try:
        remote = _search(query, lat, lng)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        _warn(exc)
        return local
    return poi.closest([*remote, *local], lat, lng)


def nearby_place(lat, lng) -> tuple[str, str] | None:
    """(tên, địa chỉ) của kết quả có tên riêng đầu tiên. None khi không có key, lỗi mạng hoặc không có gì gần."""
    if not config.GOONG_API_KEY:
        return None
    try:
        for result in _get(_URL, latlng=f"{lat},{lng}", limit=8).get("results") or []:
            name = (result.get("name") or "").strip()
            if not name or not _NAMED.intersection(result.get("types") or ()):
                continue
            point = result["geometry"]["location"]
            if _distance(lat, lng, point["lat"], point["lng"]) > NEAREST_RADIUS_M:
                continue
            address = (result.get("formatted_address") or "").removeprefix(name).strip(" ,")
            if name.isupper() and " " in name:  # "QUÁN PHỞ ĐOÀN": chữ hoa hết dễ bị TTS đánh vần
                name = name.title()
            return name, address
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        _warn(exc)
    return None
