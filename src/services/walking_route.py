"""OSRM foot routes and turn-by-turn progress on their step geometry."""

import math
from dataclasses import dataclass

import httpx

import config
from services.poi import _distance

Point = tuple[float, float]  # (lat, lng)
OFF_ROUTE_M = 25
ARRIVAL_M = 15
APPROACH_M = 30
TURN_M = 8
_METRES_PER_DEGREE = 111_195


def distance(a: Point, b: Point) -> float:
    return _distance(*a, *b)


def _point(coordinates) -> Point:
    lng, lat = coordinates
    lat, lng = float(lat), float(lng)
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        raise ValueError("Invalid route coordinates")
    return lat, lng


def _street(name: str) -> str:
    return " ".join(name.split())[:75]


def instruction(step: dict) -> str | None:
    maneuver = step["maneuver"]
    kind = maneuver["type"]
    modifier = maneuver.get("modifier", "straight")
    street = _street(step.get("name") or "")
    direction = {
        "left": "rẽ trái", "slight left": "chếch trái", "sharp left": "rẽ gấp trái",
        "right": "rẽ phải", "slight right": "chếch phải", "sharp right": "rẽ gấp phải",
        "straight": "đi thẳng", "uturn": "quay đầu",
    }.get(modifier, "đi tiếp")
    if kind in {"depart", "arrive", "notification"} or (kind == "continue" and modifier == "straight"):
        return None
    if kind in {"roundabout", "rotary", "roundabout turn"}:
        exit_number = maneuver.get("exit")
        direction = f"vào vòng xuyến, ra lối số {exit_number}" if exit_number else "đi vào vòng xuyến"
    elif kind in {"exit roundabout", "exit rotary"}:
        direction = "ra khỏi vòng xuyến"
    elif kind == "fork" and modifier in {"slight left", "slight right"}:
        direction = "đi theo nhánh trái" if modifier == "slight left" else "đi theo nhánh phải"
    elif kind == "new name" and modifier == "straight":
        return None
    return direction + (f" vào {street}" if street else "")


@dataclass(frozen=True)
class Turn:
    at: float
    words: str


@dataclass(frozen=True)
class Route:
    points: tuple[Point, ...]
    offsets: tuple[float, ...]
    turns: tuple[Turn, ...]

    @classmethod
    def from_osrm(cls, payload: dict) -> "Route":
        points: list[Point] = []
        offsets: list[float] = []
        turns = []
        for leg in payload["routes"][0]["legs"]:
            for step in leg["steps"]:
                geometry = tuple(map(_point, step["geometry"]["coordinates"]))
                if not geometry:
                    continue
                if not points:
                    points.append(geometry[0])
                    offsets.append(0.0)
                words = instruction(step)
                if words:
                    turns.append(Turn(offsets[-1] + distance(points[-1], geometry[0]), words))
                for point in geometry:
                    if point != points[-1]:
                        offsets.append(offsets[-1] + distance(points[-1], point))
                        points.append(point)
        if not points:
            raise ValueError("OSRM route lacks step geometry")
        return cls(tuple(points), tuple(offsets), tuple(turns))

    def match(self, point: Point, progress: float) -> tuple[float, float]:
        """Project GPS onto nearby segments, using progress to resolve crossing paths."""
        scale = _METRES_PER_DEGREE * math.cos(math.radians(point[0]))
        if len(self.points) == 1:
            return distance(point, self.points[0]), 0
        best = (math.inf, math.inf, progress)
        for a, b, start, end in zip(self.points, self.points[1:], self.offsets, self.offsets[1:]):
            if end < progress - 20:
                continue
            ax, ay = (a[1] - point[1]) * scale, (a[0] - point[0]) * _METRES_PER_DEGREE
            bx, by = (b[1] - a[1]) * scale, (b[0] - a[0]) * _METRES_PER_DEGREE
            length_sq = bx * bx + by * by
            fraction = min(1.0, max(0.0, -(ax * bx + ay * by) / length_sq)) if length_sq else 0.0
            error = math.hypot(ax + fraction * bx, ay + fraction * by)
            along = start + fraction * (end - start)
            # Prefer the first traversal of an intersection or overlapping segment.
            score = error + min(abs(along - progress) * 0.025, 20)
            best = min(best, (score, error, along))
        return best[1], best[2]


class RouteUnavailable(Exception):
    """OSRM could not produce a usable pedestrian route."""


async def get_route(client: httpx.AsyncClient, origin: Point, target: Point) -> Route:
    coordinates = ";".join(f"{lng:.7f},{lat:.7f}" for lat, lng in (origin, target))
    url = f"{config.WALKING_OSRM_URL.rstrip('/')}/route/v1/foot/{coordinates}"
    try:
        response = await client.get(url, params={
            "steps": "true", "geometries": "geojson", "overview": "false",
            "radiuses": "75;75", "generate_hints": "false",
        })
        response.raise_for_status()
        return Route.from_osrm(response.json())
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise RouteUnavailable from exc


class Guidance:
    """Remember which instructions were given and advance monotonically along a route."""

    def __init__(self, route: Route, origin: Point | None = None) -> None:
        self.route = route
        offset = distance(origin, route.points[0]) if origin is not None else 0.0
        self.entry_distance = offset if offset > OFF_ROUTE_M else 0.0
        self.progress = 0.0
        self.next_turn = 0
        self.warned = False
        self.waiting_for_accuracy = False

    def next_instruction(self) -> tuple[str, int]:
        if self.next_turn < len(self.route.turns):
            turn = self.route.turns[self.next_turn]
            return turn.words, round(max(0, turn.at - self.progress))
        return "Đến cuối lộ trình đi bộ", round(max(0, self.route.offsets[-1] - self.progress))

    def update(self, point: Point, *, accuracy_m: float = 0) -> tuple[str, str | None]:
        error, along = self.route.match(point, self.progress)
        if error > OFF_ROUTE_M:
            self.waiting_for_accuracy = False
            if self.entry_distance and distance(point, self.route.points[0]) <= self.entry_distance + 5:
                return "joining", None
            return "off_route", None
        self.entry_distance = 0.0
        # Không chuyển bước rẽ chỉ vì một vị trí sai số lớn nhảy qua ngã rẽ.
        # Khi có vị trí tốt hơn, vẫn còn cả bước rẽ lẫn tiến độ để xét lại.
        if accuracy_m > TURN_M:
            next_at = (self.route.turns[self.next_turn].at if self.next_turn < len(self.route.turns)
                       else self.route.offsets[-1])
            if next_at - along <= max(ARRIVAL_M, accuracy_m):
                if not self.waiting_for_accuracy:
                    self.waiting_for_accuracy = True
                    return "on_route", "Vị trí GPS chưa đủ chính xác. Tôi đang kiểm tra lại."
                return "on_route", None
        self.waiting_for_accuracy = False
        self.progress = max(self.progress, along)
        if (self.route.offsets[-1] - self.progress < ARRIVAL_M
                and distance(point, self.route.points[-1]) < ARRIVAL_M):
            return "arrived", "Đã tới nơi."
        while self.next_turn < len(self.route.turns):
            turn = self.route.turns[self.next_turn]
            remaining = turn.at - self.progress
            if remaining > TURN_M:
                if remaining <= APPROACH_M and not self.warned:
                    self.warned = True
                    return "on_route", f"Khoảng {max(10, round(remaining / 5) * 5)} mét nữa {turn.words}."
                break
            self.next_turn += 1
            self.warned = False
            if remaining >= -TURN_M:
                return "on_route", f"{turn.words[0].upper() + turn.words[1:]} tại đây."
        return "on_route", None
