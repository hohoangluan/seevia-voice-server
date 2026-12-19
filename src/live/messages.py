"""Sổ phát xong SMS và thông báo ứng dụng đọc từ điện thoại."""

import json
import re
import sqlite3
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import config


_NUMBER = re.compile(r"\+?[0-9]{3,15}")


def sender_name(sender: str) -> str:
    """Tên danh bạ hoặc tên thương hiệu đọc nguyên. Số lạ đọc từng chữ số, đầu số Việt Nam đọc bắt đầu bằng 0."""
    digits = re.sub(r"[ ().-]", "", sender or "")
    if not _NUMBER.fullmatch(digits):
        return sender or "Người gửi không rõ"
    digits = re.sub(r"^\+84", "0", digits).lstrip("+")
    head = len(digits) % 3 or 3
    groups = [digits[:head], *(digits[i:i + 3] for i in range(head, len(digits), 3))]
    if len(digits) == 10:
        groups = [digits[:4], digits[4:7], digits[7:]]
    return "Số " + ", ".join(" ".join(group) for group in groups)


def speech(sender: str, text: str, app: str | None = None, title: str | None = None, group: bool = False) -> str:
    """Câu đọc một tin (người dùng chốt 17/12): "em iu vừa nhắn tin với nội dung: ..."."""
    if app and sender == app:  # thông báo của chính ứng dụng, không có người nhắn
        return f"{app}: {title}. {text}" if title and title != app else f"{app}: {text}"
    where = f"trong nhóm {app}" if app and group else f"trên {app}" if app else "tin"
    return f"{sender_name(sender)} vừa nhắn {where} với nội dung: {text}"


class SmsUtterance(str):
    """An SMS line carrying the key to acknowledge after playback."""

    def __new__(cls, text: str, key: str):
        line = super().__new__(cls, text)
        line.key = key
        return line


SMS_LEDGER_PATH = Path(config.STORAGE_DIR) / "sms-read.sqlite3"
# The phone only returns 48 hours of messages. Leave room for clock skew and delayed updates.
_SMS_RETENTION_S = 7 * 24 * 60 * 60


def sms_key(device: str, message_id: str) -> str:
    return "sms:" + json.dumps((device, message_id), separators=(",", ":"))


def _sms_db():
    SMS_LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(SMS_LEDGER_PATH)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS spoken_sms (key TEXT PRIMARY KEY, played_at REAL NOT NULL)")
    except BaseException:
        db.close()
        raise
    return db


def spoken_sms(keys) -> set[str]:
    """Fetch receipts for a batch of inbox ids without storing message contents."""
    by_digest = {sha256(key.encode()).hexdigest(): key for key in keys}
    if not by_digest:
        return set()
    placeholders = ", ".join("?" for _ in by_digest)
    with closing(_sms_db()) as db:
        hits = db.execute(
            f"SELECT key FROM spoken_sms WHERE key IN ({placeholders})",
            tuple(by_digest),
        ).fetchall()
    return {by_digest[digest] for (digest,) in hits}


def _commit_sms(key: str) -> bool:
    digest = sha256(key.encode()).hexdigest()
    now = time.time()
    with closing(_sms_db()) as db, db:
        db.execute("DELETE FROM spoken_sms WHERE played_at < ?", (now - _SMS_RETENTION_S,))
        return db.execute("INSERT OR IGNORE INTO spoken_sms VALUES (?, ?)", (digest, now)).rowcount == 1


def mark_spoken(key: str) -> bool:
    """Ghi biên nhận sau khi kính báo đã phát xong; True nếu ghi lần đầu."""
    return _commit_sms(key)


def was_spoken(key: str) -> bool:
    return bool(spoken_sms((key,)))
