"""One self-hosted walking journey, owned by the authenticated glasses socket."""

import asyncio
import logging
import time
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from live.session import OutboxLine, sessions
from pipeline import usage_sessions
from services import goong, poi, visioncare_client, walking_route
from services.action_callbacks import action_callbacks

if TYPE_CHECKING:
    from live.device_session import DeviceSession

OFF_ROUTE = "Bạn đang đi lệch, đang tìm đường mới."
LOCATING = "Đang chờ vị trí từ điện thoại."
WAIT_FOR_GPS = "Chưa nhận được vị trí chính xác từ điện thoại."
GPS_LOST = "Đã mất vị trí điện thoại. Dẫn đường đã dừng."
NO_ROUTE = "Chưa tìm được đường đi bộ tới điểm đến."
ARRIVED = "Theo GPS, bạn đã ở gần điểm đến. Chưa xác định được lối vào."
GPS_UNCERTAIN = "GPS vẫn chưa đủ chính xác. Đã dừng dẫn đường. Bạn có thể yêu cầu lại."
STOPPED = "Đã dừng dẫn đường."
_LOCATION_ERRORS = {
    "CURRENT_LOCATION_UNAVAILABLE": "Điện thoại chưa lấy được vị trí.",
    "LOCATION_PERMISSION_DENIED": "Ứng dụng chưa được cấp quyền vị trí.",
    "GLASSES_DEVICE_NOT_LINKED": "Kính chưa ghép với tài khoản.",
    "DELIVERY_FAILED": "Chưa liên lạc được với ứng dụng trên điện thoại.",
    "COMMAND_EXPIRED": "Điện thoại nhận yêu cầu vị trí quá muộn.",
}
STATIC_SPEECH = (OFF_ROUTE, LOCATING, WAIT_FOR_GPS, GPS_LOST, GPS_UNCERTAIN, NO_ROUTE, ARRIVED, STOPPED,
                 *_LOCATION_ERRORS.values())
_LOCATION_NOTICE_S = 10
_FIRST_FIX_TIMEOUT_S = 22
_MAX_ACCURACY_M = 20
_PRECISION_WAIT_S = 20
logger = logging.getLogger("blind_assist")


class LocationFix(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    device_id: str = Field(min_length=1, max_length=128)
    navigation_id: UUID
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(ge=0)
    captured_at: AwareDatetime


def _arrival(fix: LocationFix, target: walking_route.Point) -> tuple[str, str]:
    """OSRM có thể kết thúc trên đường cách địa điểm người dùng chọn tới 75 m."""
    gap = walking_route.distance((fix.lat, fix.lng), target)
    if gap <= walking_route.ARRIVAL_M:
        return "arrived", ARRIVED
    metres = round(gap / 5) * 5
    return "unavailable", (f"Đã hết lộ trình đi bộ. Điểm đến còn cách khoảng {metres} mét. "
                           "Chưa xác định được lối vào.")


def _endpoint_notice(route: walking_route.Route, target: walking_route.Point) -> str | None:
    gap = walking_route.distance(route.points[-1], target)
    if gap > walking_route.OFF_ROUTE_M:
        return (f"Lộ trình dừng cách đích khoảng {round(gap / 5) * 5} mét. "
                "Nếu biết tên cổng, bạn có thể yêu cầu dẫn tới cổng đó.")
    return None


class WalkingNavigation:
    def __init__(self, owner: "DeviceSession", navigation_id: UUID, query: str,
                 chosen: poi.Place | None) -> None:
        self.owner = owner
        self.id = navigation_id
        self.query = query
        self.place = chosen
        self.status = "locating"
        self.active = True
        self.guidance: walking_route.Guidance | None = None
        self._inbox: asyncio.Queue[LocationFix] = asyncio.Queue(maxsize=1)
        self._last_fix: datetime | None = None
        self._cue_epoch = 0
        self._usage_id: str | None = None
        self.task = asyncio.create_task(self._run())

    def debug(self) -> dict:
        instruction, metres = self.guidance.next_instruction() if self.guidance else (None, None)
        return {
            "status": self.status, "destination": self.place.name if self.place else self.query,
            "next_instruction": instruction, "distance_m": metres,
        }

    def accept(self, fix: LocationFix) -> bool:
        if not self.active or fix.navigation_id != self.id:
            return False
        age = (datetime.now(fix.captured_at.tzinfo) - fix.captured_at).total_seconds()
        if (fix.accuracy_m <= _MAX_ACCURACY_M and -5 <= age <= 12
                and (self._last_fix is None or fix.captured_at > self._last_fix)):
            self._last_fix = fix.captured_at
            if self._inbox.full():
                self._inbox.get_nowait()
            self._inbox.put_nowait(fix)
        return True

    async def stop(self) -> None:
        self.active = False
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    def _status(self, status: str) -> None:
        self.status = status
        self.owner.emit_mode()

    def _say(self, text: str, *, done: asyncio.Event | None = None, expires: bool = False,
             locating: bool = False) -> bool:
        epoch = self._cue_epoch

        def current() -> bool:
            return (self.owner.walking is self and epoch == self._cue_epoch
                    and (not locating or self.active and self._last_fix is None))

        line = OutboxLine(text, current, time.monotonic() + 10 if expires else None, done)
        live = sessions.active(self.owner.device)
        if live is not None and live.mode == "nav":
            live.outbox.put(line)
            return True
        self.owner._enqueue_result(f"{self.id}.{epoch}.{time.monotonic_ns()}", text, valid=line.valid)
        return False

    async def _finish(self, status: str, text: str) -> None:
        self.active = False
        self.guidance = None
        self._cue_epoch += 1
        self._status(status)
        done = asyncio.Event()
        if self._say(text, done=done):
            try:
                await asyncio.wait_for(done.wait(), timeout=25)
            except TimeoutError:
                self._cue_epoch += 1  # bỏ bản còn xếp hàng live trước khi đọc lại
                self.owner._enqueue_result(f"{self.id}.final", text, valid=lambda: self.owner.walking is self)

    async def _first_fix(self) -> LocationFix | None:
        loop = asyncio.get_running_loop()
        failed = loop.create_future()

        def terminal(result: dict) -> None:
            def notify() -> None:
                if not failed.done() and result.get("request_state") in {"failed", "timed_out"}:
                    code = (result.get("error") or {}).get("code")
                    failed.set_result(_LOCATION_ERRORS.get(code, WAIT_FOR_GPS))
            loop.call_soon_threadsafe(notify)

        async def announce_wait() -> None:
            await asyncio.sleep(_LOCATION_NOTICE_S)
            if self._last_fix is None and not failed.done():
                self._say(LOCATING, expires=True, locating=True)

        request_id = str(self.id)
        action_callbacks.register(request_id, "navigation_start", terminal)
        notice = asyncio.create_task(announce_wait())
        first = asyncio.create_task(self._inbox.get())
        try:
            try:
                async with asyncio.timeout(_FIRST_FIX_TIMEOUT_S):
                    await asyncio.to_thread(visioncare_client.call_service_api, "api/v1/service/navigation/start", {
                        "request_id": request_id, "provider": "self", "destination": {"address": self.query},
                    })
                    await asyncio.wait((first, failed), return_when=asyncio.FIRST_COMPLETED)
            except TimeoutError:
                pass
            if failed.done():
                await self._finish("unavailable", failed.result())
                return None
            if first.done():
                return first.result()
            await self._finish("unavailable", WAIT_FOR_GPS)
            return None
        finally:
            failed.cancel()
            first.cancel()
            notice.cancel()
            await asyncio.gather(first, notice, return_exceptions=True)

    async def _destination(self, origin: walking_route.Point) -> poi.Place | None:
        if self.place is not None:
            return self.place
        matches = await asyncio.to_thread(goong.find_destination, self.query, *origin)
        if not matches:
            await self._finish("unavailable", f"Không tìm thấy {self.query} trên bản đồ.")
            return None
        if len(matches) > 1:
            from lanes import phone

            def describe(place: poi.Place) -> str:
                metres = walking_route.distance(origin, (place.lat, place.lng))
                if metres >= 1000:
                    length = f"{metres / 1000:.1f} ki lô mét".replace(".", " phẩy ")
                else:
                    length = f"{round(metres / 10) * 10} mét"
                return f"{place.name}, cách khoảng {length}"

            first, second = matches
            question = f"Điểm một, {describe(first)}. Điểm hai, {describe(second)}. Bạn chọn điểm nào?"
            phone.set_pending_confirm(self.owner.device, "nav_start", {
                "walking_options": matches, "walking_question": question,
            })
            await self._finish("clarifying", question)
            return None
        return matches[0]

    async def _follow(self, client: httpx.AsyncClient, fix: LocationFix) -> None:
        target = self.place.lat, self.place.lng
        origin = fix.lat, fix.lng
        self.guidance = walking_route.Guidance(await walking_route.get_route(client, origin, target), origin)
        self._usage_id = usage_sessions.open_session("navigation", self.owner.device)
        self._status("guiding")
        alert = await self.owner.navigation_alert("navigating", str(self.id))
        if alert:
            self._say(alert)
        self._say(f"Bắt đầu dẫn đường tới {self.place.name}.")
        if notice := _endpoint_notice(self.guidance.route, target):
            self._say(notice, expires=True)
        if self.guidance.entry_distance:
            metres = round(self.guidance.entry_distance / 5) * 5
            self._say(f"Điểm vào đường đi bộ cách khoảng {metres} mét.")
        off_route = False
        failed_routes = 0
        uncertain_since = None
        while self.active:
            if not self.owner._nav_suspended:
                point = (fix.lat, fix.lng)
                was_waiting = self.guidance.waiting_for_accuracy
                status, line = self.guidance.update(point, accuracy_m=fix.accuracy_m)
                if self.guidance.waiting_for_accuracy:
                    if uncertain_since is None:
                        self._cue_epoch += 1  # bỏ lời nhắc rẽ xếp hàng khi chưa biết vị trí
                        uncertain_since = fix.captured_at
                    elif (fix.captured_at - uncertain_since).total_seconds() >= _PRECISION_WAIT_S:
                        await self._finish("unavailable", GPS_UNCERTAIN)
                        return
                else:
                    if was_waiting:
                        self._cue_epoch += 1
                    uncertain_since = None
                if status == "arrived":
                    outcome, message = _arrival(fix, target)
                    remaining = self.guidance.route.offsets[-1] - self.guidance.progress
                    if outcome == "arrived" or remaining <= 5:
                        await self._finish(outcome, message)
                        return
                    # Còn vài mét tới cuối vạch trên bản đồ, GPS chưa ở gần đích.
                    # Chờ vị trí kế tiếp thay vì đọc câu đến nơi từ Guidance.
                    status, line = "on_route", None
                if status == "joining":
                    self._status("joining")
                elif status == "off_route":
                    if not off_route:
                        self._cue_epoch += 1
                        off_route = True
                        self._say(OFF_ROUTE)
                    self._status("rerouting")
                    try:
                        route = await walking_route.get_route(client, point, target)
                        if walking_route.distance(point, route.points[0]) > walking_route.OFF_ROUTE_M:
                            raise walking_route.RouteUnavailable
                    except walking_route.RouteUnavailable:
                        failed_routes += 1
                        if failed_routes >= 3:
                            raise
                    else:
                        failed_routes = 0
                        self.guidance = walking_route.Guidance(route)
                        self._status("guiding")
                        if notice := _endpoint_notice(route, target):
                            self._say(notice, expires=True)
                else:
                    failed_routes = 0
                    off_route = False
                    if self.status != "guiding":
                        self._status("guiding")
                    if line:
                        self._say(line, expires=True)
                    self.owner.emit_mode()
            try:
                fix = await asyncio.wait_for(self._inbox.get(), timeout=15)
            except TimeoutError:
                await self._finish("unavailable", GPS_LOST)
                return

    async def _run(self) -> None:
        try:
            fix = await self._first_fix()
            if fix is None:
                return
            self.place = await self._destination((fix.lat, fix.lng))
            if self.place is None:
                return
            async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
                await self._follow(client, fix)
        except visioncare_client.VisionCareAPIError as exc:
            reason = _LOCATION_ERRORS.get(visioncare_client.error_code(exc), _LOCATION_ERRORS["DELIVERY_FAILED"])
            await self._finish("unavailable", reason)
        except walking_route.RouteUnavailable:
            await self._finish("unavailable", NO_ROUTE)
        except Exception:
            logger.exception("Lỗi phiên dẫn đường khi xử lý GPS")
            await self._finish("unavailable", NO_ROUTE)
        finally:
            self.active = False
            if self.status not in {"arrived", "unavailable", "clarifying"}:
                self.status = "stopped"
            reason = {"arrived": "done", "unavailable": "error"}.get(self.status, "user_off")
            usage_sessions.close_session(self._usage_id, reason)
            await self.owner.navigation_alert("stopped", str(self.id))
            self.owner.emit_mode()
