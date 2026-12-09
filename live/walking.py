"""One self-hosted walking journey, owned by the authenticated glasses socket."""

import asyncio
import logging
import time
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

import config
from live.session import OutboxLine, sessions
from pipeline import usage_sessions
from services import poi, visioncare_client, walking_route
from services.action_callbacks import action_callbacks

if TYPE_CHECKING:
    from live.device_session import DeviceSession

OFF_ROUTE = "Bạn đang đi lệch, đang tìm đường mới."
WAIT_FOR_GPS = "Chưa nhận được vị trí chính xác từ điện thoại."
GPS_LOST = "Đã mất vị trí điện thoại. Dẫn đường đã dừng."
NO_ROUTE = "Chưa tìm được đường đi bộ tới điểm đến."
ARRIVED = "Đã tới nơi."
STOPPED = "Đã dừng dẫn đường."
STATIC_SPEECH = (OFF_ROUTE, WAIT_FOR_GPS, GPS_LOST, NO_ROUTE, ARRIVED, STOPPED)
_MAX_ACCURACY_M = 20
logger = logging.getLogger("blind_assist")


class LocationFix(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    device_id: str = Field(min_length=1, max_length=128)
    navigation_id: UUID
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(ge=0)
    captured_at: AwareDatetime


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

    def _say(self, text: str, *, done: asyncio.Event | None = None, expires: bool = False) -> bool:
        live = sessions.active(self.owner.device)
        if live is not None and live.mode == "nav":
            epoch = self._cue_epoch
            live.outbox.put(OutboxLine(
                text, lambda: self.owner.walking is self and epoch == self._cue_epoch,
                time.monotonic() + 10 if expires else None, done,
            ))
            return True
        self.owner._enqueue_result(f"{self.id}.{self._cue_epoch}.{time.monotonic_ns()}", text)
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
                self.owner._enqueue_result(f"{self.id}.final", text)

    async def _first_fix(self) -> LocationFix | None:
        from handlers.result_speech import error_speech

        loop = asyncio.get_running_loop()
        failed = loop.create_future()

        def terminal(result: dict) -> None:
            def notify() -> None:
                if not failed.done() and result.get("request_state") in {"failed", "timed_out"}:
                    code = (result.get("error") or {}).get("code")
                    failed.set_result(error_speech(code) if code in {
                        "CURRENT_LOCATION_UNAVAILABLE", "LOCATION_PERMISSION_DENIED",
                        "GLASSES_DEVICE_NOT_LINKED", "DELIVERY_FAILED", "COMMAND_EXPIRED",
                    } else WAIT_FOR_GPS)
            loop.call_soon_threadsafe(notify)

        request_id = str(self.id)
        action_callbacks.register(request_id, "navigation_start", terminal)
        await asyncio.to_thread(visioncare_client.call_service_api, "api/v1/service/navigation/start", {
            "request_id": request_id, "provider": "self", "destination": {"address": self.query},
        })
        first = asyncio.create_task(self._inbox.get())
        try:
            await asyncio.wait((first, failed), timeout=22, return_when=asyncio.FIRST_COMPLETED)
            if failed.done():
                await self._finish("unavailable", failed.result() or WAIT_FOR_GPS)
                return None
            if first.done():
                return first.result()
            await self._finish("unavailable", WAIT_FOR_GPS)
            return None
        finally:
            failed.cancel()
            first.cancel()

    async def _destination(self, origin: walking_route.Point) -> poi.Place | None:
        if self.place is not None:
            return self.place
        matches = await asyncio.to_thread(poi.find_destination, self.query, *origin)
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
        if self.guidance.entry_distance:
            metres = round(self.guidance.entry_distance / 5) * 5
            self._say(f"Điểm vào đường đi bộ cách khoảng {metres} mét.")
        off_route = False
        failed_routes = 0
        while self.active:
            if not self.owner._nav_suspended:
                point = (fix.lat, fix.lng)
                status, line = self.guidance.update(point)
                if status == "arrived":
                    await self._finish("arrived", ARRIVED)
                    return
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
        except visioncare_client.VisionCareAPIError:
            await self._finish("unavailable", "Chưa kết nối được với điện thoại để lấy vị trí.")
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
