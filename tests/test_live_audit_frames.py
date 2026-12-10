"""Lưu mẫu khung live vào hồ sơ lượt (debug ảnh thật, 10/12)."""

from lanes import ocr_live
from live.session import LiveSession


class _FakeAudit:
    def __init__(self):
        self.saved: list[str] = []

    def save(self, name, data):
        self.saved.append(name)


def _keep(monkeypatch, mode="nav", params=None, fps=1.0, cap=900):
    monkeypatch.setattr(ocr_live.config, "LIVE_AUDIT_FPS", fps)
    monkeypatch.setattr(ocr_live.config, "LIVE_AUDIT_MAX_FRAMES", cap)
    audit = _FakeAudit()
    monkeypatch.setattr(ocr_live.turn_audit, "current", lambda: audit)
    keep = ocr_live._LiveAudit(LiveSession("tok", "glasses-x", mode, params or {}))
    return keep, audit


def test_samples_one_frame_per_second(monkeypatch):
    keep, audit = _keep(monkeypatch)
    t0 = keep.t0
    for k in range(30):  # 15 fps trong 2 giây
        keep.offer(b"jpg", t0 + k / 15, capture=False)
    assert len(audit.saved) == 2
    assert all(name.startswith("live-nav-") and name.endswith(".jpg") for name in audit.saved)


def test_capture_always_saved_and_labelled(monkeypatch):
    keep, audit = _keep(monkeypatch, mode="ocr")
    t0 = keep.t0
    keep.offer(b"a", t0, capture=False)
    keep.offer(b"b", t0 + 0.1, capture=True)
    assert len(audit.saved) == 2 and audit.saved[1].endswith("-capture.jpg")
    assert audit.saved[0].startswith("live-ocr-")


def test_find_kind_and_cap(monkeypatch):
    keep, audit = _keep(monkeypatch, mode="ocr", params={"find_text": "tìm cái cốc"}, cap=3)
    for k in range(10):
        keep.offer(b"x", keep.t0 + k, capture=False)
    assert len(audit.saved) == 3 and all(name.startswith("live-find-") for name in audit.saved)


def test_disabled_saves_nothing(monkeypatch):
    keep, audit = _keep(monkeypatch, fps=0)
    keep.offer(b"x", keep.t0, capture=True)
    assert audit.saved == []
