"""Metadata-only announcements forwarded by the Android backend."""

import re

APPS = {"Zalo", "Messenger", "Telegram", "WhatsApp", "Viber", "Grab"}
WINDOW_S = 30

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
        return fields == {"sender", "number_tail"} and _name(event["sender"]) and _tail(event["number_tail"])
    return (kind in ("app_message_received", "app_call_incoming") and fields == {"app", "sender"}
            and isinstance(event["app"], str) and event["app"] in APPS and _name(event["sender"]))


def _tail(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]{3,4}", value) is not None


def announcement(event):
    kind = event["type"]
    if kind == "call_incoming":
        caller = event["caller"]
        name = caller.get("name")
        if not name and caller.get("number_tail"):
            name = f"Số lạ đuôi {caller['number_tail']}"
        line = f"{name} đang gọi tới điện thoại." if name else "Có cuộc gọi tới điện thoại."
        return line + " Nói nghe máy để nghe."
    sender, app = event["sender"], event.get("app")
    if kind == "app_call_incoming":
        return f"{sender} đang gọi qua {app}."
    if app == "Grab":
        return "Grab có thông báo mới."
    if app:
        return f"{sender} vừa nhắn tin cho bạn trên {app}."
    return f"{sender} vừa nhắn tin cho bạn."
