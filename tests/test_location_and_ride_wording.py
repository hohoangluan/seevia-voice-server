"""Hỏi mình đang ở đâu không bị đoán thành lệnh; huỷ báo giá không khẳng định đã huỷ chuyến trong Grab."""
import pytest

from handlers import result_speech
from pipeline import hearfix


@pytest.mark.parametrize("text", ["Tôi đang ở đâu", "mình đang ở chỗ nào vậy", "Đây là đâu"])
def test_where_am_i_is_never_turned_into_a_command(monkeypatch, text):
    monkeypatch.setattr(hearfix, "model", lambda: pytest.fail("không được đoán lệnh"))
    assert hearfix.suggest(text) is None


def test_cancelled_quote_tells_the_truth_about_grab():
    assert "Grab" in result_speech._RIDE_CANCELLED
    assert not result_speech._RIDE_CANCELLED.startswith("Đã hủy chuyến xe")
