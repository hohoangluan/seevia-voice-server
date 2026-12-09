"""Kết quả SerpAPI tới ngay sau 2,5s vẫn còn dùng được."""

import asyncio
from types import SimpleNamespace

from models.search import client


def test_weather_has_headroom_for_measured_tail(monkeypatch):
    async def get(*args, **kwargs):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            "organic_results": [{"title": "Thời tiết Hà Nội", "snippet": "Có mây"}],
        })

    async def observed_deadline(request, timeout):
        response = await request
        if timeout < 2.7:  # độ trễ thật đã thấy khi gọi SerpAPI
            raise TimeoutError
        return response

    monkeypatch.setattr(client, "available", lambda: True)
    monkeypatch.setattr(client._client, "get", lambda: SimpleNamespace(get=get))
    monkeypatch.setattr(client.asyncio, "wait_for", observed_deadline)
    rows = asyncio.run(client.search("Thời tiết Hà Nội hôm nay"))
    assert rows == [{"title": "Thời tiết Hà Nội", "snippet": "Có mây"}]
