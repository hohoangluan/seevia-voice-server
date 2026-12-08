"""Bàn đo giữ tiêu chí 98/102 và đếm riêng việc gán nhầm người."""

from tools import eval_phone_params as bench


def test_misses_and_outside_contacts_are_scored_separately():
    groups = [("Chị Hoa", "chị Ba"), ("Anh Tâm",)]
    gold = {"label": "message_send", "params": {"contact_name": "chị Hoa", "text": "giữ cửa nhé"}}
    unknown = {"label": "contact_call", "params": {}, "unknown_contact": "chị Hoa Mi"}

    def sample(row, params, ms):
        return {"ms": ms, **bench._scores(row, params, groups)}

    scores = bench._summarize([
        sample(gold, {"contact_name": "chị Hoa", "text": "giữ cửa"}, 300),
        sample(gold, {"contact_name": "Anh Tâm", "text": "giữ cửa nhé"}, 600),
        sample(unknown, {}, 1200),
        sample(unknown, {"contact_name": "chị Ba"}, 1500),
    ])
    assert scores["gold_đúng"] == 0
    assert scores["nhầm_người_gold"] == 1
    assert scores["người_lạ_hỏi_tên"] == 1
    assert scores["người_lạ_gán_nhầm"] == 1
    assert scores["p50_ms"] == 300
    assert scores["p90_ms"] == 600
    assert scores["người_lạ_p50_ms"] == 1200
    assert scores["người_lạ_p90_ms"] == 1500
