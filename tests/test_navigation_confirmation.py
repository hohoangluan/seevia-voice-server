"""Chỉ lệnh đã xác nhận mới được qua cửa sổ đọc lại khi địa danh có thể sai."""
import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

import config
from lanes import phone
from pipeline import final_router, navigation_confirmation as nav
from pipeline.intent_early import Decision, contextual_stop
from services import goong, poi


@pytest.fixture
def ctx(monkeypatch):
    monkeypatch.setattr(config, "GOONG_API_KEY", "")
    monkeypatch.setattr(config, "NAV_PROVIDER", "self")
    device = "nav-confirmation-test"
    phone.clear_pending(device)
    context = final_router.TurnContext(device, "nav", None, None)
    context.span_confidence = lambda _: 0.97
    names = ["Chợ Bến Thành", "Chợ Đồng Xuân", "Công viên Bình An"]
    index = {poi.fold(name): [poi.Place(name, 0, 0)] for name in names}
    monkeypatch.setattr(poi, "prepare_destination_index", lambda: index)
    monkeypatch.setattr(final_router, "_fire_after_readback", Mock(return_value=("Đang đọc lại.", Mock())))
    monkeypatch.setattr(phone, "speech", Mock(side_effect=AssertionError("unexpected control")))
    monkeypatch.setattr(phone, "extract", AsyncMock(side_effect=AssertionError("unexpected model")))
    yield context
    phone.clear_pending(device)


def start(ctx, dest, text=None, score=0.99):
    decision = Decision("nav_start", source="model", confidence=score, backend="gemma")
    return asyncio.run(final_router._lane_d(ctx, decision, text or "Dẫn tôi tới " + dest, {"destination": dest}))


def reply(ctx, text, guess="nav_start"):
    return asyncio.run(final_router.route(ctx, Decision(guess, source="model", confidence=0.99), text))


def test_one_edit_requires_yes_even_for_confident_audio(ctx):
    question = start(ctx, "chợ biến thành")
    assert question.reprompt == ["confirm"]
    assert list(question.speech) == ["Chỉ đường tới Chợ Bến Thành phải không?"]
    assert not question.awaits_action
    final_router._fire_after_readback.assert_not_called()
    confirmed = reply(ctx, "Đúng rồi", "nav_stop")
    assert confirmed.awaits_action and confirmed.params == {"destination": "Chợ Bến Thành"}
    final_router._fire_after_readback.assert_called_once()
    assert not phone.has_pending(ctx.device)


@pytest.mark.parametrize("text", [
    "Đổi điểm đến sang Chợ Đồng Xuân", "Ý tôi là Chợ Đồng Xuân", "Không, đến Chợ Đồng Xuân", "Chợ Đồng Xuân",
])
def test_new_place_replaces_proposal_without_starting(ctx, text):
    start(ctx, "chợ biến thành")
    question = reply(ctx, text)
    assert question.reprompt == ["confirm"]
    assert question.params["destination"].lower() == "chợ đồng xuân"
    final_router._fire_after_readback.assert_not_called()
    assert reply(ctx, "Vâng").params["destination"].lower() == "chợ đồng xuân"


@pytest.mark.parametrize("text", ["Thôi", "Hủy đi", "Không", "Đừng đến chợ Bến Thành", "Không đến chợ Bến Thành", "Năm rồi", "Gọi đi"])
def test_refusal_or_fuzzy_agreement_never_starts(ctx, text):
    start(ctx, "chợ biến thành")
    assert reply(ctx, text, "nav_stop").outcome == "cancelled"
    assert not phone.has_pending(ctx.device)
    final_router._fire_after_readback.assert_not_called()


def test_exact_confident_transcript_preserves_direct_readback(ctx):
    assert start(ctx, "chợ Bến Thành").awaits_action
    final_router._fire_after_readback.assert_called_once()


def test_low_word_or_intent_confidence_forces_confirmation(ctx):
    assert start(ctx, "chợ Bến Thành", score=0.1).reprompt == ["confirm"]
    ctx.span_confidence = lambda _: 0.2
    assert start(ctx, "chợ Bến Thành").reprompt == ["confirm"]
    final_router._fire_after_readback.assert_not_called()


def test_missing_destination_followup_is_not_approval(ctx):
    phone.set_pending(ctx.device, "nav_start")
    question = reply(ctx, "Chợ biến thành", "chat")
    assert question.reprompt == ["confirm"]
    assert question.params["destination"] == "Chợ Bến Thành"
    final_router._fire_after_readback.assert_not_called()


@pytest.mark.parametrize("text,expected", [
    ("Đưa tôi đến 24/3 Đường An", "24/3 Đường An"),
    ("Dẫn tôi tới chợ Đồng Xuân", "chợ Đồng Xuân"),
    ("Chỉ đường tới công viên Bình An", "công viên Bình An"),
])
def test_extraction_cannot_change_a_spoken_destination(ctx, text, expected):
    question = start(ctx, "chợ Bến Thành", text=text)
    assert question.params == {"destination": expected}
    assert question.reprompt == ["confirm"]
    final_router._fire_after_readback.assert_not_called()


def test_missing_place_never_uses_unspoken_destination(ctx):
    question = start(ctx, "chợ Bến Thành", text="Dẫn đường")
    assert question.cues == ["ask_destination"]
    assert question.reprompt == ["missing_slot"]
    final_router._fire_after_readback.assert_not_called()


def test_ambiguous_and_numbered_names_are_never_corrected(ctx):
    poi.prepare_destination_index()["cho bien thanhx"] = [poi.Place("Chợ Biển Thanhx", 0, 0)]
    poi.prepare_destination_index()["benh vien"] = [poi.Place("bệnh viên", 0, 0)]
    for dest in ("chợ biến thành", "bệnh viện", "Phố 123", "chợ 2 biến thành", "chợ mới", "chợ xóm nhỏ"):
        assert nav.review(dest, dest, 0.9) == dest


@pytest.mark.parametrize("text", ["Dừng hết chỉ đường", "Ngừng lộ trình này", "Tắt báo hướng đi", "Ngưng dẫn đường"])
def test_only_active_navigation_accepts_full_stop(text):
    assert contextual_stop(text, {}) is None
    assert contextual_stop(text, {"navigating": True, "music_playing": True}) == "nav_stop"
    for prefix in ("Đừng ", "Hôm qua tôi ", "Nhắn cho mẹ là "):
        assert contextual_stop(prefix + text, {"walking_navigation": True}) is None


def use_goong(monkeypatch, places, *, compound=None):
    monkeypatch.setattr(config, "GOONG_API_KEY", "unit-test")
    calls = []

    def request(url, **params):
        calls.append((url, params))
        if url.endswith("autocomplete"):
            return {"predictions": [
                {"place_id": str(i), "structured_formatting": {"main_text": name, "secondary_text": address},
                 "distance_meters": distance}
                for i, (name, address, distance, _, _) in enumerate(places)
            ]}
        name, address, _, lat, lng = places[int(params["place_id"])]
        return {"result": {"name": name, "formatted_address": f"{name}, {address}", "compound": compound,
                           "geometry": {"location": {"lat": lat, "lng": lng}}}}

    monkeypatch.setattr(goong, "_get", request)
    return calls


def test_confirmed_coordinates_stay_in_action_only(ctx, monkeypatch):
    calls = use_goong(monkeypatch, [
        ("Cổng Chợ Bến Thành", "Đường B", 20, 10.7, 106.7),
        ("Chợ Bến Thành", "Phường A, Thành phố B", 300, 10.71, 106.72),
    ])
    question = start(ctx, "chợ biến thành")
    assert list(question.speech) == ["Chỉ đường tới Chợ Bến Thành, địa chỉ Phường A, Thành phố B, đúng không?"]
    assert question.params == {"destination": "Chợ Bến Thành"}
    assert calls[0][1]["input"] == "Chợ Bến Thành"
    assert "origin" not in calls[0][1]
    assert reply(ctx, "Điểm một", "chat").reprompt == ["confirm"]
    final_router._fire_after_readback.assert_not_called()
    confirmed = reply(ctx, "Đúng rồi")
    assert confirmed.params == {"destination": "Chợ Bến Thành"}
    assert final_router._fire_after_readback.call_args.args[3] == {
        "destination": "Chợ Bến Thành", "walking_choice": poi.Place("Chợ Bến Thành", 10.71, 106.72),
    }
    assert len(calls) == 2


def test_exact_name_in_goong_needs_confirmation_and_does_not_invent_a_gate(ctx, monkeypatch):
    calls = use_goong(monkeypatch, [
        ("Chợ Bến Thành", "Bến Thành, Hồ Chí Minh", 300, 10.71, 106.72),
    ], compound={"commune": "Bến Thành", "province": "Hồ Chí Minh"})
    question = start(ctx, "Chợ Bến Thành")
    assert list(question.speech) == ["Chỉ đường tới Chợ Bến Thành, khu vực Bến Thành, Hồ Chí Minh, đúng không?"]
    assert question.reprompt == ["confirm"]
    final_router._fire_after_readback.assert_not_called()
    assert reply(ctx, "Không").outcome == "cancelled"
    final_router._fire_after_readback.assert_not_called()
    assert len(calls) == 2


def test_named_entrance_reads_street_address_and_waits_for_yes(ctx, monkeypatch):
    name = "Cửa Đông Chợ Bến Thành"
    calls = use_goong(monkeypatch, [
        (name, "13 Phan Bội Châu, Bến Thành, Hồ Chí Minh", 180, 10.7, 106.7),
    ], compound={"commune": "Bến Thành", "province": "Hồ Chí Minh"})
    question = start(ctx, name)
    assert list(question.speech) == [
        "Chỉ đường tới Cửa Đông Chợ Bến Thành, địa chỉ 13 Phan Bội Châu, Bến Thành, Hồ Chí Minh, đúng không?"
    ]
    final_router._fire_after_readback.assert_not_called()
    assert reply(ctx, "Đúng").awaits_action
    assert final_router._fire_after_readback.call_args.args[3]["walking_choice"] == poi.Place(name, 10.7, 106.7)
    assert len(calls) == 2


def test_two_addresses_need_a_specific_choice(ctx, monkeypatch):
    calls = use_goong(monkeypatch, [
        ("Bưu điện Trung tâm", "Quận B", 3200, 10.71, 106.72),
        ("Bưu điện Trung tâm", "Quận A", 10, 10.7, 106.7),
    ])
    question = start(ctx, "bưu điện trung tâm")
    spoken = list(question.speech)[0]
    assert spoken.count("địa chỉ") == 2
    assert spoken.index("Quận A") < spoken.index("Quận B")
    for ambiguous in ["Có", "Bưu điện Trung tâm", "Điểm ba"]:
        assert reply(ctx, ambiguous, "chat").reprompt == ["confirm"]
        final_router._fire_after_readback.assert_not_called()
    assert reply(ctx, "Chọn điểm thứ hai", "chat").awaits_action
    assert final_router._fire_after_readback.call_args.args[3]["walking_choice"] == poi.Place(
        "Bưu điện Trung tâm", 10.71, 106.72,
    )
    assert len(calls) == 3


def test_changing_place_discards_previous_coordinates(ctx, monkeypatch):
    use_goong(monkeypatch, [("Chợ Bến Thành", "Phường A", 100, 10.71, 106.72)])
    start(ctx, "chợ biến thành")
    use_goong(monkeypatch, [("Chợ Đồng Xuân", "Phường B", 300, 21.03, 105.84)])
    assert "Phường B" in list(reply(ctx, "Tôi muốn đổi sang Chợ Đồng Xuân").speech)[0]
    final_router._fire_after_readback.assert_not_called()
    assert reply(ctx, "Đúng").awaits_action
    assert final_router._fire_after_readback.call_args.args[3]["walking_choice"].name == "Chợ Đồng Xuân"


@pytest.mark.parametrize("error", [goong.requests.Timeout, goong.requests.ConnectionError, ValueError, KeyError])
def test_provider_failure_preserves_local_question_and_cancellation(ctx, monkeypatch, caplog, error):
    monkeypatch.setattr(config, "GOONG_API_KEY", "unit-test-secret")
    monkeypatch.setattr(goong, "_get", Mock(side_effect=error("unit-test-secret")))
    assert list(start(ctx, "chợ biến thành").speech) == ["Chỉ đường tới Chợ Bến Thành phải không?"]
    assert "unit-test-secret" not in caplog.text
    assert reply(ctx, "Hủy").outcome == "cancelled"
    final_router._fire_after_readback.assert_not_called()


@pytest.mark.parametrize("name,lat,lng", [
    ("Số 3/24 Đường An", 10.71, 106.72), ("Số 24/3 Đường An", 96.7, 106.7),
    ("Số 24/3 Đường An", 0, 0), ("Số 24/3 Đường An", float("nan"), 100),
])
def test_wrong_address_or_invalid_point_not_offered(ctx, monkeypatch, name, lat, lng):
    use_goong(monkeypatch, [(name, "Phường A", 100, lat, lng)])
    assert goong.confirmation_choices("Số 24/3 Đường An", None) == ()


def test_no_key_or_external_maps_never_look_up_before_confirm(ctx, monkeypatch):
    monkeypatch.setattr(goong, "_get", Mock(side_effect=AssertionError("unexpected request")))
    assert start(ctx, "chợ biến thành").reprompt == ["confirm"]
    monkeypatch.setattr(config, "GOONG_API_KEY", "unit-test")
    monkeypatch.setattr(config, "NAV_PROVIDER", "google")
    assert start(ctx, "chợ biến thành").reprompt == ["confirm"]


def test_provider_near_matches_are_only_used_for_questions(ctx, monkeypatch):
    use_goong(monkeypatch, [
        ("Bưu điện Trung tâm Thành phố", "Phường A", 100, 10.71, 106.72),
        ("Bưu điện Trung tâm Quận B", "Phường B", 200, 10.72, 106.73),
    ])
    question = start(ctx, "bưu điểm trung tâm")
    assert "Bưu điện Trung tâm Thành phố" in list(question.speech)[0]
    final_router._fire_after_readback.assert_not_called()
    assert goong._search("bưu điểm trung tâm", 10.7, 106.7) == []
    assert reply(ctx, "Hủy").outcome == "cancelled"


def test_recent_origin_is_used_only_for_the_current_device(ctx, monkeypatch):
    from pipeline import device_ctx

    calls = use_goong(monkeypatch, [("Chợ Bến Thành", "Phường A", 100, 10.71, 106.72)])
    monkeypatch.setattr(final_router.chat, "cached_coordinates", lambda: (10.7, 106.7))
    with device_ctx.use(ctx.device):
        start(ctx, "chợ biến thành")
    assert calls[0][1]["origin"] == "10.7,106.7"
    with device_ctx.use("another-device"):
        start(ctx, "chợ biến thành")
    assert "origin" not in calls[2][1]
