"""Định vị có kiểm tra JSON và fallback VLM không chặn camera."""

import asyncio
from types import SimpleNamespace

import pytest

import config
from lanes import find_live, general
from live import find_vlm
from live.find_detector import Box
from models import clef
from models.llm import client as llm_client
from pipeline import final_router, prewarm, turn
from pipeline.intent_early import Decision
from tests.test_v2_api import _post_image, _process, _scene, _turn, world  # noqa: F401


@pytest.mark.parametrize(("payload", "line"), [
    ('{"box":[0.05,0.2,0.3,0.5],"outside":null}', "Lệch trái."),
    ('{"box":[0.65,0.2,0.9,0.5]}', "Lệch phải."),
    ('[0.35,0.2,0.65,0.5]', "Ở giữa phía trước."),
    ('{"box":null,"outside":"up"}', "Ngẩng đầu lên một chút."),
    ("null", find_vlm.NOT_SEEN),
])
def test_location_lines(payload, line):
    fenced = "```json\n" + payload + "\n```"
    assert find_vlm.line(find_vlm.parse(fenced)) == line


@pytest.mark.parametrize("payload", [
    "some words", "{}", '{"box":null,"outside":"east"}', '{"box":null,"outside":[]}',
    '{"box":[0.1,0.1,0.9,0.9],"outside":"left"}', "[0.7,0.2,0.3,0.9]",
    "[0.1,0.2,0.3,1.9]", "[false,0.2,0.3,0.9]", "[NaN,0.2,0.3,0.9]",
    '["0.1",0.2,0.3,0.9]', "[0.1,0.2,0.3]", "[0.1,0.2,0.1,0.9]",
])
def test_invalid_coordinates_are_never_read_as_directions(payload):
    with pytest.raises(ValueError):
        find_vlm.parse(payload)


def test_request_uses_find_route_image_and_original_description(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", False)
    monkeypatch.setattr(config, "FIND_VLM_MODEL", "ag/gemini-3.1-flash-lite")
    monkeypatch.setattr(config, "FIND_VLM_BASE_URL", "http://find.test/v1")
    monkeypatch.setattr(config, "FIND_VLM_API_KEY", "test-token")
    monkeypatch.setattr(config, "LLM_ROUTE", "*=primary")
    called = []

    async def complete(branch, messages, max_tokens, purpose, ledger, extra):
        called.append(purpose)
        assert "mm_processor_kwargs" not in extra
        assert branch.model == config.FIND_VLM_MODEL and branch.order == ["http://find.test/v1"]
        assert branch.headers() == {"Authorization": "Bearer test-token"}
        assert messages[0]["content"][0]["image_url"]["url"].endswith("YWJj")
        assert "ví màu nâu" in messages[0]["content"][1]["text"]
        return {"message": {"content": '{"box":null,"outside":"left"}'}}

    monkeypatch.setattr(llm_client, "_complete_once", complete)
    assert asyncio.run(find_vlm.locate(b"abc", "Tìm ví màu nâu")).outside == "left"
    assert called == ["find"]


def test_locate_times_out_and_closes_request(monkeypatch):
    monkeypatch.setattr(config, "FIND_GEMMA", False)
    cancelled = []

    async def slow(messages):
        try:
            await asyncio.Future()
        finally:
            cancelled.append(True)

    monkeypatch.setattr(find_vlm, "complete_find", slow)
    monkeypatch.setattr(config, "FIND_VLM_TIMEOUT_S", 0.02)
    assert asyncio.run(find_vlm.locate(b"abc", "thẻ xe")) is None
    assert cancelled == [True]


@pytest.mark.parametrize("endpoint", ["process", "v2"])
def test_http_find_locates_once_without_general_llm_or_live(world, monkeypatch, endpoint):  # noqa: F811 (fixture)
    rec, labels, calls = world
    rec.text = "TÌM CÁI CỐC"
    labels["tìm cái cốc"] = clef.ClefResult("find", 0.98)
    requested = []

    async def locate(image, text):
        requested.append((image, text))
        return find_vlm.Location(Box(0.65, 0.3, 0.8, 0.6))

    monkeypatch.setattr(find_vlm, "locate", locate)
    monkeypatch.setattr(find_live, "available", lambda: True)
    still = _scene()
    if endpoint == "process":
        response = _process(image=still)
    else:
        _post_image("find-only-http", still)
        response = _turn("find-only-http")
    assert response.status_code == 200 and "x-live" not in response.headers
    assert response.content[:4] == b"RIFF"
    assert len(requested) == 1 and requested[0][0].startswith(b"\xff\xd8")
    assert requested[0][1].lower() == "tìm cái cốc"
    assert calls["llm"] == []


@pytest.mark.parametrize(("result", "outcome", "line"), [
    (None, "technical_error", find_vlm.UNAVAILABLE),
    (find_vlm.Location(), "failed", find_vlm.NOT_SEEN),
    (find_vlm.Location(outside="down"), "uncertain", find_vlm.OUTSIDE["down"]),
])
def test_http_find_reports_absence_outside_and_service_error(monkeypatch, result, outcome, line):
    async def locate(*args):
        return result

    async def image():
        return SimpleNamespace(llm_jpeg=lambda: b"jpg")

    monkeypatch.setattr(find_vlm, "locate", locate)
    ctx = final_router.TurnContext("find-test", "turn", None, None)
    ctx.image, ctx.single_shot = image, True
    reply = asyncio.run(final_router._lane_b(ctx, Decision("find"), "Tìm thẻ xe"))
    assert reply.outcome == outcome and reply.speech == [line]


def test_find_without_image_returns_cue(monkeypatch):
    async def fake_image():
        return None

    ctx = final_router.TurnContext("find-test", "turn", None, None)
    ctx.single_shot, ctx.image = True, fake_image
    reply = asyncio.run(final_router._lane_b(ctx, Decision("find"), "Tìm thẻ xe"))
    assert reply.cues == ["no_image"] and reply.live is None


def test_find_skips_prewarm_and_speculation():
    assert "find" not in general.VISION_INTENTS
    warmer = prewarm.Prewarmer("find", "turn")
    warmer.on_guess("find", "", "keyword")
    assert warmer._tasks == [] and warmer.live == {}
    ctx = final_router.TurnContext("find", "turn", warmer, None)
    turn._speculate(ctx, SimpleNamespace(guess=("find", "")), "Tìm cái cốc")
    assert ctx.spec_answer is None and ctx.spec_params is None


@pytest.mark.parametrize("where", ["<script>chào</script>", "trên bàn 1", "cách hai mét", "a b c d e f g", "a" * 41])
def test_gemma_discards_unusable_where_without_losing_detected_box(where):
    import json

    loc = find_vlm.parse_gemma(json.dumps({"box_2d": [100, 200, 400, 600], "where": where}))
    assert loc.box == Box(0.2, 0.1, 0.6, 0.4)
    assert loc.where is None
