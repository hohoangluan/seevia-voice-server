"""Metadata-only announcements forwarded by the Android backend."""

import collections
import re
import time

SMS = "SMS"
WINDOW_S = 30
# Tin tới lúc kính mất kết nối ngắn: giữ lại, đọc khi kính nối lại. Không giữ cuộc gọi (đã qua thì báo là sai).
MISSED_S = 300
# Tin dồn dập của cùng một cuộc trò chuyện: gộp vào lần báo sau, không ngắt lời người dùng từng tin.
NOTICE_GAP_S = 20
MESSAGES = ("sms_received", "app_message_received")
_missed: dict[str, collections.deque[tuple[float, dict]]] = {}


def keep_missed(event):
    if event["type"] in MESSAGES:
        _missed.setdefault(event["device_id"], collections.deque(maxlen=20)).append((time.monotonic(), event))


def take_missed(device):
    now = time.monotonic()
    return [event for stamp, event in _missed.pop(device, ()) if now - stamp < MISSED_S]



def _name(value):
    return (isinstance(value, str) and 0 < len(value.strip()) <= 160
            and sum(char.isdecimal() for char in value) < 5)


def valid(event):
    if not isinstance(event, dict) or not isinstance(event.get("device_id"), str) or not event["device_id"]:
        return False
    kind = event.get("type")
    fields = set(event) - {"type", "device_id"}
    if kind == "call_ended":
        return not fields
    if kind == "call_incoming":
        caller = event.get("caller")
        return (fields == {"caller"} and isinstance(caller, dict)
                and caller.keys() <= {"name", "number_tail", "contact_id", "duplicate_name"}
                and ("name" not in caller or _name(caller["name"]))
                and ("number_tail" not in caller or _tail(caller["number_tail"])))
    if kind == "sms_received":
        # Số lạ ("số đuôi 768") và tên thương hiệu ("Viettel") không kèm đuôi số riêng.
        return (fields in ({"sender"}, {"sender", "number_tail"}) and _name(event["sender"])
                and ("number_tail" not in event or _tail(event["number_tail"])))
    return (kind in ("app_message_received", "app_call_incoming") and fields == {"app", "sender"}
            and _name(event["app"]) and _name(event["sender"]))


def _tail(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]{3,4}", value) is not None


def source(event):
    """Nguồn tin để đếm và để lọc lúc đọc: tên ứng dụng, hoặc SMS."""
    return event.get("app") or SMS


def message_notice(counts, ask=True):
    """"Bạn có 2 thông báo mới từ Zalo. Bạn có muốn nghe đọc không?" `counts`: nguồn -> số tin chưa đọc vừa tới."""
    parts = []
    for name, count in counts.items():
        if name == SMS:
            parts.append(f"{count} tin nhắn SMS mới" if count > 1 or len(counts) > 1 else "tin nhắn SMS mới")
        else:
            parts.append(f"{count} thông báo mới từ {name}")
    question = "Bạn có muốn nghe đọc không?" if ask else "Nói đọc tin nhắn để nghe."
    return f"Bạn có {', '.join(parts)}. {question}"


def call_notice(event):
    if event["type"] == "app_call_incoming":
        return f"{event['sender']} đang gọi qua {event['app']}."
    caller = event["caller"]
    name = caller.get("name")
    if not name and caller.get("number_tail"):
        name = f"Số lạ đuôi {caller['number_tail']}"
    return (f"{name} đang gọi tới điện thoại." if name else "Có cuộc gọi tới điện thoại.") + " Nói nghe máy để nghe."
