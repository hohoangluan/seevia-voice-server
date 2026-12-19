"""Tra Spotify bằng tên bài/ca sĩ chuẩn trước câu nguyên văn (16/12 kính thật: "trước mặt tôi nơi này có anh…")."""

import asyncio

from lanes import phone, phone_tools
from pipeline import final_router


def test_queries_prefer_canonical_title_and_artist():
    assert final_router._song_queries("trước mặt tôi nơi này có anh của sơn tùng mt", "Nơi Này Có Anh",
                                      "Sơn Tùng M-TP") == [
        "Nơi Này Có Anh của Sơn Tùng M-TP", "Nơi Này Có Anh", "trước mặt tôi nơi này có anh của sơn tùng mt"]
    assert final_router._song_queries("hãy trao cho anh", "Hãy Trao Cho Anh", None) == ["Hãy Trao Cho Anh"]
    assert final_router._song_queries("nhạc trữ tình", None, None) == ["nhạc trữ tình"]


def test_match_best_takes_highest_priority_hit(monkeypatch):
    hits = {"Nơi Này Có Anh": "spotify:track:title", "câu gốc": "spotify:track:raw"}

    async def match(query):
        return hits.get(query)

    monkeypatch.setattr(final_router, "_match_song", match)
    assert asyncio.run(final_router._match_best("câu gốc", "Nơi Này Có Anh", "Sơn Tùng M-TP")) == (
        "Nơi Này Có Anh", "spotify:track:title")
    hits.clear()
    assert asyncio.run(final_router._match_best("câu gốc", "Nơi Này Có Anh", "Sơn Tùng M-TP")) == (
        "Nơi Này Có Anh của Sơn Tùng M-TP", None)


def test_music_tool_has_optional_canonical_fields():
    params = phone_tools.tool_for("music_play")["function"]["parameters"]
    assert {"song", "song_title", "artist"} <= set(params["properties"])
    assert params["required"] == ["song"]
    assert phone_tools.json_schema("music_play")["required"] == ["song"]
    assert phone._extracted_values("music_play", {"song": "lạc trôi của sơn tùng", "song_title": "Lạc Trôi",
                                                  "artist": " Sơn  Tùng M-TP "}) == {
        "song": "lạc trôi của sơn tùng", "song_title": "Lạc Trôi", "artist": "Sơn Tùng M-TP"}
