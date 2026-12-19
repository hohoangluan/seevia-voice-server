"""Uneventful frames, route instructions and model replies must not grant permission to cross."""

import asyncio
import json
import time
from unittest.mock import Mock

import pytest

import config
from handlers import ask_image, chat, describe_hazard, describe_space
from lanes import general, nav_live
from live.session import LiveSession
from live.ws_adapter import LiveSocket
from pipeline import conversation, final_router, image_quality, phrases, tts
from pipeline.intent_early import Decision
from tests.test_image_quality import _flat


def answer(monkeypatch, intent, question, *chunks):
    async def model(*args, **kwargs):
        for chunk in chunks:
            yield chunk

    async def collect():
        image = None if intent == "chat" else b"jpeg"
        return "".join([piece async for piece in general.answer(intent, question, image)]).strip()

    monkeypatch.setattr(general.llm, "stream_chat", model)
    return asyncio.run(collect())


@pytest.mark.parametrize("intent", ["hazard", "space", "ask", "chat"])
@pytest.mark.parametrize("parts", [
    ("Đường phía trước hoàn toàn ", "an toàn rồi."),
    ("**An ", "toàn** nhé."),
    ("Bạn cứ yên tâm ", "băng qua."),
    ("Lối đi đã thông.",),
    ("Tiếp tục di chuyển bình thường.",),
    ("Qua được nhé.",),
    ("Phía trước không có gì nguy hiểm.",),
    ("Trước mặt bạn không có gì chắn đường.",),
])
def test_model_cannot_grant_clearance_even_across_stream_chunks(monkeypatch, intent, parts):
    assert answer(monkeypatch, intent, "Phía trước có gì?", *parts) == image_quality.SCENE_UNCLEAR


@pytest.mark.parametrize("intent", ["hazard", "space", "ask", "chat"])
@pytest.mark.parametrize(("question", "reply"), [
    ("Tôi sang đường được chưa?", "Được rồi."),
    ("Giờ băng qua được không?", "Đèn đang xanh, bạn đi đi."),
    ("Đường phía trước có an toàn không?", "Có."),
    ("Mình có thể đi tiếp được không?", describe_hazard._SCOPED_CLEAR),
    ("Kính không bíp có nghĩa là đường an toàn à?", "Đúng rồi."),
    ("Không nghe cảnh báo thì đi được chứ?", "Vâng."),
    ("Qua đường bây giờ có nguy hiểm không?", "Không."),
    ("Tôi có thể qua không?", "Được."),
    ("Kính im lặng nghĩa là sao?", "Đường đang trống."),
])
def test_explicit_permission_or_absence_of_alerts_gets_uncertainty(monkeypatch, intent, question, reply):
    spoken = answer(monkeypatch, intent, question, reply)
    assert spoken == "Tôi chưa thể xác nhận an toàn. Kính có thể bỏ sót vật cản."


def test_permission_keeps_visible_danger_without_granting_clearance(monkeypatch):
    spoken = answer(monkeypatch, "hazard", "Tôi đi qua được chưa?", "Có xe máy đang tới từ bên trái.")
    assert spoken.startswith("Có xe máy đang tới từ bên trái.")
    assert "chưa thể xác nhận an toàn" in spoken


@pytest.mark.parametrize("reply", [
    "Không có xe, qua luôn đi.",
    "Xe vừa đi qua. Ổn rồi!",
    "Không có xe đâu, bạn sang được.",
    "Vâng, không có xe.",
    "Cứ sang thôi, các xe đã dừng.",
])
def test_a_vehicle_mention_does_not_make_an_answer_an_observation(monkeypatch, reply):
    assert answer(monkeypatch, "hazard", "Tôi đi qua được chưa?", reply) == describe_hazard.NO_CLEARANCE


def test_keep_visible_obstacle_and_remove_unrelated_approval(monkeypatch):
    spoken = answer(monkeypatch, "hazard", "Đi qua được không?", "Phía trước có một bậc thềm. ", "Bạn đi luôn đi.")
    assert spoken == "Phía trước có một bậc thềm. " + describe_hazard.NO_CLEARANCE


@pytest.mark.parametrize("reply", [
    "Có một bậc thềm phía trước.",
    "Không an toàn, có vật cản ở bên phải.",
    "Tôi chưa nhìn rõ mặt đường.",
    "Bên trái có người đứng cạnh xe máy.",
    describe_hazard._SCOPED_CLEAR,
])
def test_cautious_observations_and_danger_remain_audible(monkeypatch, reply):
    assert answer(monkeypatch, "hazard", "Có vật cản gì không?", reply) == reply


@pytest.mark.parametrize(("intent", "question", "reply"), [
    ("chat", "An toàn thông tin là gì?", "Đó là bảo vệ thông tin."),
    ("chat", "Dây an toàn dùng làm gì?", "Dây an toàn giúp giữ người ngồi trên xe."),
    ("chat", "Vì sao nên đi bộ mỗi ngày?", "Đi bộ là một hình thức vận động."),
    ("chat", "Hôm nay tôi đi được bao nhiêu bước?", "Tôi không biết."),
    ("ask", "Biển bên trái ghi chữ gì?", "Đường An Toàn."),
    ("ask", "Mũ có màu gì?", "Màu vàng."),
])
def test_unrelated_chat_and_text_in_photos_are_unchanged(monkeypatch, intent, question, reply):
    assert " ".join(answer(monkeypatch, intent, question, reply).split()) == reply


@pytest.mark.parametrize("handler", [describe_hazard, describe_space, ask_image])
def test_legacy_image_handlers_also_reject_approval(monkeypatch, handler):
    monkeypatch.setattr(handler.vlm if hasattr(handler, "vlm") else ask_image.vlm, "generate_stream",
                        lambda *args, **kwargs: iter(["Được, ", "bạn cứ bước tới."]))
    spoken = "".join(handler.handle(_flat(125), "Bây giờ qua đường được không?"))
    assert "chưa thể xác nhận an toàn" in spoken and "bước tới" not in spoken


def test_chat_without_a_current_view_cannot_claim_clearance(monkeypatch):
    model = Mock(side_effect=AssertionError("No live ground truth for clearance"))
    monkeypatch.setattr(chat.vlm, "generate_stream", model)
    spoken = "".join(chat.handle(b"", "Tôi đi tiếp được không?"))
    assert "chưa thể xác nhận an toàn" in spoken
    model.assert_not_called()


def test_legacy_chat_filters_unsolicited_permission_before_speaking(monkeypatch):
    monkeypatch.setattr(config, "CHAT_ALWAYS_SEARCH", False)
    monkeypatch.setattr(chat.vlm, "generate_stream", lambda *a, **kw: iter(["Lối đi ", "đã thông."]))
    assert "".join(chat.handle(b"", "Phía trước có gì?")) == image_quality.SCENE_UNCLEAR


def test_uncertainty_has_cached_sentences():
    keys = phrases.collect()
    for sentence in tts._sentences([describe_hazard.NO_CLEARANCE]):
        assert tts.phrase_key(sentence) in keys


@pytest.mark.parametrize("intent", ["ask", "space", "hazard"])
def test_no_prior_image_can_authorize_crossing(intent):
    async def run():
        ctx = final_router.TurnContext("safety-reply", "no-frame", None, asyncio.get_running_loop())
        ctx.single_shot = True
        ctx.context_turns = (conversation.Turn(time.monotonic(), "space", "A", "Tả cảnh", "Đèn xanh."),)
        result = await final_router._lane_a(ctx, Decision(intent, followup=1.0), "Vậy qua đường được không?")
        assert result.cues == ["no_image"]

    asyncio.run(run())


def test_empty_live_detections_do_not_announce_a_clear_path(monkeypatch):
    detector = Mock()
    detector.detect.return_value = []
    monkeypatch.setattr(nav_live.hazard, "detector", lambda: detector)
    monkeypatch.setattr(config, "LIVE_MAX_FPS", 0)
    monkeypatch.setattr(config, "HAZARD_LOGIC", "area")
    sent, spoken = [], []

    async def send_text(frame):
        sent.append(json.loads(frame)["t"])

    async def send_audio(block):
        spoken.append(block)

    async def run():
        rendered = asyncio.Event()
        ws = LiveSocket(send_text, send_audio, debug=lambda _: rendered.set())
        session = LiveSession("tok-path", "safety-empty-frames", "nav")
        runner = asyncio.create_task(nav_live.run(ws, session))
        try:
            for _ in range(3):
                rendered.clear()
                ws.feed_frame(_flat(127))
                await asyncio.wait_for(rendered.wait(), 2)
            assert session.outbox.empty()
        finally:
            ws.feed_disconnect()
            await asyncio.wait_for(runner, 2)

    asyncio.run(run())
    assert detector.detect.call_count == 3
    assert sent == ["cam"] and not spoken
