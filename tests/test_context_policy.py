from pipeline import conversation


def test_context_policy_across_groups_and_provider_failure():
    chat = conversation.Turn(1, "chat", "A", "xin chào", "chào bạn")
    ocr = conversation.Turn(2, "ocr", "B", "đọc biển", "cửa thoát hiểm", "lối thoát hiểm")
    assert conversation.context_for("chat", 0.0, [chat, ocr]) == []
    assert conversation.context_for("space", None, [ocr]) == []
    assert conversation.context_for("chat", None, [chat, ocr])[-1]["content"] == "chào bạn"
    assert "lối thoát hiểm" in conversation.context_for("chat", 0.5, [chat, ocr])[-1]["content"]
    assert conversation.context_for("ocr", 0.0, [ocr])
    assert conversation.context_for("chat", 0.0, [ocr, chat])[0]["content"] == "xin chào"


def test_vision_history_precedes_current_image(monkeypatch):
    from lanes import general
    from models import llm

    monkeypatch.setattr(llm, "user_message", lambda text, image: {
        "role": "user", "content": text if image is None else [text, image],
    })
    history = [{"role": "assistant", "content": "Có ghế ở bên trái."}]
    messages = general.messages("ask", "Cái bên trái là gì?", b"anh", history=history)
    assert messages[1] == history[0]
    assert messages[-1]["content"][-1] == b"anh"
    without_image = general.messages("ask", "Cái bên trái là gì?", history=history)
    assert without_image[1] == history[0]
    assert isinstance(without_image[-1]["content"], str)


def test_extract_context_uses_prior_recipient_but_new_message(monkeypatch):
    import asyncio
    from models import llm
    from pipeline import final_router

    seen = []

    async def generate(prompt, schema):
        seen.append(prompt)
        return {"contact_name": "Chị Hoa", "text": "tôi về muộn"}

    monkeypatch.setattr(llm, "generate_json", generate)

    async def run():
        ctx = final_router.TurnContext("ctx-d", "test", None, asyncio.get_running_loop())
        ctx.phone_context = [
            {"role": "assistant", "content": "Đã gọi cho Chị Hoa."},
        ]
        return await final_router._params(ctx, "message_send", "Nhắn thêm cho chị ấy là tôi về muộn")

    assert asyncio.run(run()) == {"contact_name": "Chị Hoa", "text": "tôi về muộn"}
    assert "Đã gọi cho Chị Hoa." in seen[0] and "tôi về muộn" in seen[0]
    assert "cụm chung chung vẫn trích nguyên văn" not in seen[0]
    assert seen[0].index("Đã gọi cho Chị Hoa.") < seen[0].index("Nhắn thêm cho chị ấy")



def test_ocr_reread_reuses_previous_result_without_camera():
    import asyncio

    from pipeline import final_router
    from pipeline.intent_early import Decision

    async def run():
        ctx = final_router.TurnContext("ctx-ocr", "reread", None, asyncio.get_running_loop())
        ctx.context_turns = (
            conversation.Turn(0, "ocr", "B", "Đọc bảng", "Đã đọc.", "Giờ mở cửa là tám giờ."),
            conversation.Turn(1, "ocr", "B", "Đọc trang khác", "Không thấy chữ", "NO_TEXT", "NO_TEXT"),
        )

        async def forbid_camera():
            raise AssertionError("Lượt đọc lại không cần mở camera")

        ctx.image = forbid_camera
        return await final_router.route(ctx, Decision("ocr", "reread", followup=0.99), "Đọc lại giúp tôi.")

    reply = asyncio.run(run())
    assert list(reply.speech) == ["Giờ mở cửa là tám giờ."]
    assert reply.live is None



def test_ocr_reminder_with_raw_mode_reuses_previous_text():
    import asyncio

    from pipeline import final_router
    from pipeline.intent_early import Decision

    async def run():
        ctx = final_router.TurnContext("ctx-ocr", "nhac-lai", None, asyncio.get_running_loop())
        ctx.context_turns = (
            conversation.Turn(0, "ocr", "B", "Đọc bảng", "Đã đọc.", "Xin giữ yên lặng."),
        )
        return await final_router.route(
            ctx, Decision("ocr", "raw", followup=0.99), "Nhắc lại nguyên văn câu đó cho tôi.",
        )

    assert list(asyncio.run(run()).speech) == ["Xin giữ yên lặng."]
