import asyncio
from collections.abc import Iterator
from concurrent.futures import CancelledError, Future

import config
from handlers.action_flow import recall, run_action
from handlers.result_speech import speak_result
from pipeline import device_ctx
from live.walking import STATIC_SPEECH as WALKING_SPEECH, STOPPED

_ASK_DESTINATION = "Bạn muốn đi đâu? Hãy nói tên địa điểm."

# Địa chỉ nằm ở câu kết quả phía sau — đó mới là địa chỉ điện thoại thật sự nhận,
# nên nhắc ở đây nữa chỉ làm câu nói dài gấp đôi.
_START_ACK = "Đang gửi chỉ đường về điện thoại."
_STILL_SENDING = "Đang gửi chỉ đường về điện thoại, bạn chờ một chút."

_NOTHING_TO_STOP = "Không có chỉ đường nào đang chạy."
_STOP_ACK = "Đang dừng chỉ đường."
_STOP_FAILURE = "Chưa dừng được chỉ đường. Bạn thử lại nhé."
_STOP_PROGRESS = ("Vẫn đang dừng chỉ đường, bạn chờ một chút.",)

# Câu cố định của module này, để `pipeline/phrases.py` dựng sẵn audio.
ALERT_ENABLED = "Đã bật chế độ di chuyển an toàn."
ALERT_UNAVAILABLE = "Chưa bật được chế độ di chuyển an toàn."

STATIC_SPEECH: tuple[str, ...] = (
    ALERT_ENABLED,
    ALERT_UNAVAILABLE,
    _ASK_DESTINATION,
    _START_ACK,
    _STILL_SENDING,
    _NOTHING_TO_STOP,
    _STOP_ACK,
    _STOP_FAILURE,
    *_STOP_PROGRESS,
    *WALKING_SPEECH,
)



def _alert_result(operation: str):
    """Reconcile the obstacle mode once, even if the spoken action was interrupted."""
    if not config.NAV_AUTO_ALERT:
        return {}
    status: Future[Future | None] = Future()

    def on_terminal(data: dict) -> None:
        from live.device_session import session_for

        result = data.get("result") or {}
        wanted = "navigating" if operation == "navigation_start" else "stopped"
        if data.get("request_state") != "succeeded" or result.get("navigation_state") != wanted:
            status.set_result(None)
            return
        session = session_for(device_ctx.current.get())
        if session is None:
            status.set_result(None)
            return
        task = asyncio.run_coroutine_threadsafe(
            session.navigation_alert(wanted, result.get("navigation_id")), session.event_loop,
        )
        status.set_result(task)

    def render(data: dict | None) -> Iterator[str]:
        yield speak_result(operation, data)
        result = (data or {}).get("result") or {}
        wanted = "navigating" if operation == "navigation_start" else "stopped"
        if not data or data.get("request_state") != "succeeded" or result.get("navigation_state") != wanted:
            return
        task = None
        try:
            task = status.result(timeout=5)
            line = ALERT_UNAVAILABLE if task is None else task.result(timeout=5)
        except (TimeoutError, RuntimeError, CancelledError):
            if task is not None:
                task.cancel()
            line = ALERT_UNAVAILABLE
        if line and operation == "navigation_start":
            yield line

    return {"on_terminal": on_terminal, "render_result": render}

def handle_start(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    params = params or {}
    destination = params.get("destination")

    # Không bịa điểm đến. Trước đây thiếu `destination` thì rơi về chuỗi
    # "điểm đến yêu cầu" và vẫn gửi lệnh, nên một câu bị nghe nhầm thành
    # nav_start làm điện thoại bắt đầu dẫn đường tới một nơi không ai nhắc tới.
    if not destination:
        yield _ASK_DESTINATION
        return

    if config.NAV_PROVIDER != "google":
        from live.device_session import session_for

        session = session_for(device_ctx.current.get())
        if session is None or not session.per_device:
            yield "Cần kết nối kính bằng mã riêng để dẫn đường."
            return
        task = asyncio.run_coroutine_threadsafe(
            session.start_walking(destination[:160], params.get("walking_choice")), session.event_loop)
        try:
            started = task.result(timeout=5)
        except (TimeoutError, CancelledError):
            task.cancel()
            started = False
        if not started:
            yield "Chưa bắt đầu được dẫn đường."
        return

    yield from run_action(
        "navigation_start",
        "api/v1/service/navigation/start",
        {"destination": {"address": destination}},
        ack=_START_ACK,
        failure=f"Chưa chỉ đường được tới {destination}. Bạn thử lại nhé.",
        progress=(
            f"Vẫn đang tìm đường tới {destination}.",
            _STILL_SENDING,
        ),
        **_alert_result("navigation_start"),
    )


def handle_stop(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    params = params or {}
    if config.NAV_PROVIDER != "google":
        from live.device_session import session_for

        session = session_for(device_ctx.current.get())
        if session is None:
            yield _NOTHING_TO_STOP
            return
        task = asyncio.run_coroutine_threadsafe(session.stop_walking(), session.event_loop)
        try:
            yield STOPPED if task.result(timeout=5) else _NOTHING_TO_STOP
        except (TimeoutError, CancelledError):
            task.cancel()
            yield _STOP_FAILURE
        return

    nav_id = params.get("navigation_id") or recall("navigation_id")

    if not nav_id:
        from handlers.action_flow import mark_inactive
        mark_inactive("navigating")
        yield _NOTHING_TO_STOP
        return

    yield from run_action(
        "navigation_stop",
        "api/v1/service/navigation/stop",
        {"navigation_id": nav_id},
        ack=_STOP_ACK,
        failure=_STOP_FAILURE,
        progress=_STOP_PROGRESS,
        **_alert_result("navigation_stop"),
    )
