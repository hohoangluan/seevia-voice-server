"""Hỏi mình đang ở đâu không bị đoán thành lệnh."""
import pytest

from pipeline import hearfix


@pytest.mark.parametrize("text", ["Tôi đang ở đâu", "mình đang ở chỗ nào vậy", "Đây là đâu"])
def test_where_am_i_is_never_turned_into_a_command(monkeypatch, text):
    monkeypatch.setattr(hearfix, "model", lambda: pytest.fail("không được đoán lệnh"))
    assert hearfix.suggest(text) is None
