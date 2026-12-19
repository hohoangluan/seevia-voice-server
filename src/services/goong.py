"""Goong: địa điểm có tên riêng gần toạ độ và tìm điểm đến (dữ liệu quán nhỏ ở VN đầy đủ hơn OSM)."""

import logging
import re

import requests

import config
from pipeline.hearfix import fold
from pipeline.navigation_confirmation import name_variants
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
_LOOKUP_ERRORS = (requests.RequestException, ValueError, KeyError, TypeError, AttributeError, OverflowError)


def _get(url: str, **params):
    reply = _session.get(url, params={**params, "api_key": config.GOONG_API_KEY}, timeout=config.GOONG_TIMEOUT_S)
    reply.raise_for_status()
    return reply.json()


def _warn(exc) -> None:
    # Chỉ ghi tên lỗi và mã HTTP: thông điệp của requests chứa cả URL có api_key.
    status = getattr(getattr(exc, "response", None), "status_code", "")
    logger.warning("Goong không tra được địa điểm: %s %s", type(exc).__name__, status)


def _coordinates(result: dict) -> tuple[float, float] | None:
    try:
        point = result["geometry"]["location"]
        if isinstance(point["lat"], bool) or isinstance(point["lng"], bool):
            return None
        lat, lng = float(point["lat"]), float(point["lng"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if -90 <= lat <= 90 and -180 <= lng <= 180 and (lat, lng) != (0, 0):
        return lat, lng
    return None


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
    found: dict[str, tuple[int, float, str]] = {}
    # Có `radius` thì ra chỗ gần, không có thì ra chỗ đúng tên ở xa: cần cả hai.
    for extra in ({"radius": _NEAR_KM}, {}):
        body = _get(_PLACE_URL + "autocomplete", input=query, location=here, origin=here, limit=10, **extra)
        for item in body.get("predictions") or []:
            text = item.get("structured_formatting") or {}
            name, address = text.get("main_text") or "", text.get("secondary_text") or ""
            rank = _match_rank(key, name, address)
            if rank is not None and _number_match(query, f"{name} {address}"):
                metres = item.get("distance_meters")
                found[item["place_id"]] = (rank, float("inf") if metres is None else float(metres), name)
    if not found:
        return []
    best = min(rank for rank, _, _ in found.values())
    places = []
    for place_id in sorted(found, key=lambda i: found[i][:2])[:_DETAILS]:
        rank, _, name = found[place_id]
        if rank != best:
            break
        result = _get(_PLACE_URL + "detail", place_id=place_id)["result"]
        point = _coordinates(result)
        title = " ".join(result["name"].split())
        address = result.get("formatted_address") or ""
        if (point and title and fold(title) == fold(name)
                and _match_rank(key, title, address) is not None
                and _number_match(query, f"{title} {address}")):
            places.append(poi.Place(title, *point))
    return places


def _number_match(query: str, text: str) -> bool:
    # 24/3 không phải 24 hay 24/30. Không cho gom các chữ số rời nhau từ nhiều phần của địa chỉ.
    pattern = r"\d+(?:[/-]\d+)*[a-z]?"
    return set(re.findall(pattern, query.casefold())) <= set(re.findall(pattern, text.casefold()))


def _spoken_address(address: str, compound) -> str:
    # Goong có thể chỉ trả đơn vị hành chính. Không gán địa chỉ của một cổng cho cả khu chợ.
    if isinstance(compound, dict):
        areas = {fold(value) for value in compound.values() if isinstance(value, str) and value.strip()}
        parts = {fold(part) for part in address.split(",") if part.strip()}
        if parts and parts <= areas:
            return f"khu vực {address}"
    return f"địa chỉ {address}"


def confirmation_choices(query: str, origin: tuple[float, float] | None) -> tuple[tuple[poi.Place, str], ...]:
    """Tối đa hai cặp địa điểm và lời mô tả địa chỉ để hỏi trước khi dẫn đường."""
    key = fold(query)
    if not config.GOONG_API_KEY or not key:
        return ()
    near = {}
    if origin is not None:
        here = f"{origin[0]},{origin[1]}"
        near = {"location": here, "origin": here}
    try:
        body = _get(_PLACE_URL + "autocomplete", input=query, limit=10, **near)
        ranked = {}
        variants = set(name_variants(key))
        size = len(key.split())
        for item in body.get("predictions") or []:
            fields = item.get("structured_formatting") or {}
            name = fields.get("main_text") or ""
            address = fields.get("secondary_text") or ""
            rank = _match_rank(key, name, address)
            # Tên sai một ký tự chỉ được đề xuất bằng lời, tuyệt đối không dùng trong _search.
            if rank is None and " ".join(fold(name).split()[:size]) in variants:
                rank = 3
            if rank is None or not _number_match(query, f"{name} {address}"):
                continue
            metres = item.get("distance_meters")
            ranked[item["place_id"]] = (rank, float(metres) if metres is not None else float("inf"), name)
        if not ranked:
            return ()
        choices = []
        first_address = ""
        best = min(rank for rank, _, _ in ranked.values())
        for place_id in sorted(ranked, key=lambda p: ranked[p][:2])[:2]:
            rank, _, name = ranked[place_id]
            if rank != best:
                break
            result = _get(_PLACE_URL + "detail", place_id=place_id)["result"]
            point = _coordinates(result)
            if point is None:
                continue
            lat, lng = point
            title = " ".join(result["name"].split())
            address = " ".join((result.get("formatted_address") or "").split())
            if address.casefold().startswith(title.casefold() + ","):
                address = address[len(title) + 1:].strip()
            if (not title or not address or fold(title) != fold(name)
                    or not _number_match(query, f"{title} {address}")
                    or (rank != 3 and _match_rank(key, title, address) is None)):
                continue
            place = poi.Place(title, lat, lng)
            if choices and fold(choices[0][0].name) == fold(title):
                other = choices[0][0]
                if _distance(lat, lng, other.lat, other.lng) < 30:
                    continue
                if fold(address) == fold(first_address):
                    return ()  # hai tọa độ chưa phân biệt được bằng lời
            if not choices:
                first_address = address
            choices.append((place, _spoken_address(address, result.get("compound"))))
        return tuple(choices)
    except _LOOKUP_ERRORS as exc:
        _warn(exc)
        return ()


def find_destination(query: str, lat: float, lng: float) -> tuple[poi.Place, ...]:
    """Điểm đến đi bộ: gộp Goong với OSM tại chỗ rồi lấy chỗ gần nhất (tối đa hai để hỏi lại)."""
    local = poi.find_destination(query, lat, lng)
    if not config.GOONG_API_KEY or not fold(query):
        return local
    try:
        remote = _search(query, lat, lng)
    except _LOOKUP_ERRORS as exc:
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
            point = _coordinates(result)
            if point is None or _distance(lat, lng, *point) > NEAREST_RADIUS_M:
                continue
            address = (result.get("formatted_address") or "").removeprefix(name).strip(" ,")
            if name.isupper() and " " in name:  # "QUÁN PHỞ ĐOÀN": chữ hoa hết dễ bị TTS đánh vần
                name = name.title()
            return name, address
    except _LOOKUP_ERRORS as exc:
        _warn(exc)
    return None
