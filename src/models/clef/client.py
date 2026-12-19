"""Gemini Decision hoặc Clef: sáu nhãn gốc và câu hỏi phụ trong một request."""

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

import config
from models import net
from pipeline import conversation

logger = logging.getLogger("blind_assist")

# Nhãn nội bộ cho đường Gemma dự phòng.
INTERNAL_LABELS: dict[str, str] = {
    "chat": "hỏi đáp, trò chuyện, hỏi giờ, thời tiết, tin tức, hỏi mình đang ở đâu, "
            "hỏi một nơi nào đó Ở ĐÂU/chỗ nào (chỉ hỏi vị trí, không nhờ dẫn), "
            "câu hỏi về tính năng của kính: kính có làm được gì, cách dùng hoặc điều gì xảy ra nếu dùng, "
            "kể cả khi câu nhắc đúng tên một hành động; tính toán/suy luận từ kết quả vừa đọc, "
            "nói chuyện về việc gọi/nhắn cho ai đó mà không ra lệnh, hoặc câu không thuộc nhóm nào khác",
    "space": "hỏi phía trước/xung quanh CÓ GÌ, tả khung cảnh",
    "hazard": "hỏi/kiểm tra MỘT LẦN phía trước có AN TOÀN không, có vật cản/chướng ngại vật không "
              "(không phải bật chế độ cảnh báo liên tục)",
    "ocr": "đọc chữ, đọc sách/giấy tờ/nhãn, tóm tắt nội dung văn bản, đọc lại nội dung vừa đọc",
    "money": "hỏi mệnh giá tờ tiền đang cầm",
    "find": "tìm một đồ vật cụ thể trong tầm tay",
    "nav_start": "nhờ dẫn đường / chỉ đường đi bộ tới một địa điểm CỤ THỂ (phải có điểm đến; "
                 "chỉ hỏi 'X ở đâu' thì là chat)",
    "nav_stop": "dừng chỉ đường",
    "alert_on": "yêu cầu bật chế độ cảnh báo vật cản liên tục ngay; hỏi cách cảnh báo hoặc nếu bật thì sao là chat",
    "alert_off": "yêu cầu tắt hoặc đừng bật cảnh báo vật cản",
    "contact_call": "gọi điện cho một người trong danh bạ",
    "message_send": "nhắn tin / gửi lời nhắn cho người thân (ra lệnh nhắn ngay; kể chuyện đã nhắn thì là chat)",
    "message_read": "yêu cầu đọc/nghe tin nhắn mới, hoặc hỏi có ai nhắn gì không. "
                    "'Kính có đọc được tin nhắn không?' hỏi khả năng của kính, là chat",
    "emergency_call": "gọi cấp cứu, khẩn cấp, SOS, cứu tôi",
    "music_play": "phát nhạc, mở bài hát, nghe nhạc",
    "music_stop": "tắt nhạc, dừng nhạc",
    "music_volume": "tăng/giảm/chỉnh âm lượng",
    "ask": "hỏi MỘT điều cụ thể về vật đang cầm hoặc thứ camera đang thấy: cái này là gì, màu gì, vị gì, "
           "hãng nào, hạn dùng ngày nào, trên đó ghi gì, màn hình đang báo gì "
           "(hỏi một vật NẰM Ở ĐÂU, hướng nào là find)",
}

LABELS = {
    "ask": "hỏi đáp, trò chuyện, hỏi về thứ camera thấy hoặc tả cảnh. Hỏi kính làm được gì/cách dùng "
           "hoặc chỉ hỏi ‘X ở đâu’ mà không nhờ dẫn: ask. Yêu cầu đặt xe và câu ngoài các nhóm khác cũng là ask.",
    "read": "nhờ đọc chữ, đọc lại, tóm tắt văn bản hoặc hỏi mệnh giá tờ tiền đang cầm. "
            "Hỏi một chi tiết nhận diện như màu của nhãn là ask.",
    "go": "bắt đầu/dừng dẫn đường đi bộ hoặc cảnh báo vật cản liên tục, hoặc hỏi đường trước mặt có đi được không.",
    "contact": "ra lệnh gọi điện, gửi/đọc tin nhắn hoặc kêu cứu ngay. ‘Nhắn cho mẹ là con về muộn’ "
               "là contact, ‘Hôm qua tôi nhắn cho mẹ’ và ‘Kính có nhắn được không?’ là ask.",
    "music": "phát/dừng nhạc, chỉnh âm lượng. Chỉ hỏi về một bài hát hoặc ca sĩ là ask.",
    "find": "tìm vị trí đồ vật ở ngay quanh người đeo, ví dụ ‘Tìm giúp cái thẻ xe’. "
            "Hỏi về một địa điểm bên ngoài như ‘Siêu thị ở đâu’ là ask.",
}

_GO_ACTIONS = {
    "start": "nhờ dẫn đường đi bộ hoặc bật cảnh báo liên tục ngay, ví dụ ‘Dẫn tôi tới bưu điện’ "
             "hay ‘Bật cảnh báo vật cản’.",
    "stop": "dừng chỉ đường hay tắt cảnh báo, ví dụ ‘Thôi đừng báo chướng ngại nữa’.",
    "question": "hỏi một lần về lối ngay trước mặt, ví dụ ‘Đi thẳng được không?’ hoặc ‘Có vật cản không?’",
}
_CONTACT_ACTIONS = {
    "call": "gọi điện cho một người, ví dụ ‘Gọi cho mẹ được không?’",
    "message_send": "gửi lời nhắn ngay. Nội dung tin có thể là câu hỏi, ví dụ ‘Nhắn mẹ là mẹ ăn chưa?’",
    "message_read": "nghe tin mới hoặc kiểm tra có ai nhắn gì, ví dụ ‘Mẹ có nhắn gì không?’",
    "emergency": "kêu cứu hoặc yêu cầu gọi khẩn cấp ngay, ví dụ ‘Cứu tôi’, ‘Gọi SOS’.",
}
_MUSIC_ACTIONS = {
    "play": "mở nhạc hay một bài hát, ví dụ ‘Mở bài Hạ trắng’.",
    "stop": "dừng hay tắt nhạc, ví dụ ‘Thôi đừng phát nữa’.",
    "volume": "tăng/giảm/chỉnh âm lượng, ví dụ ‘Nghe nhỏ quá’ hay ‘Cho âm lượng 50 phần trăm’.",
}
_CONTACT_INTENTS = {
    "call": "contact_call", "message_send": "message_send",
    "message_read": "message_read", "emergency": "emergency_call",
}

_OCR_MODES = {
    "read": "đọc to nguyên văn chữ, ví dụ ‘Đọc giúp tôi trang sách này’.",
    "money": "nhận dạng mệnh giá tờ tiền đang cầm, ví dụ ‘Tờ này bao nhiêu tiền?’.",
    "summarize": "tóm tắt nội dung văn bản",
    "reread": "đọc lại nội dung vừa đọc lần trước, không cần chụp mới",
    "raw": "đọc nguyên văn, giữ ngôn ngữ gốc, không dịch",
    "specialized": "đọc văn bản chuyên ngành (hợp đồng, toa thuốc, hướng dẫn sử dụng), giữ nguyên thuật ngữ",
}


@dataclass
class ClefResult:
    intent: str
    confidence: float
    ocr_mode: str = "read"
    needs_web: bool = False
    seconds: float = 0.0
    source: str = "clef"  # "gemma" | "clef"
    # False: không đo được xác suất nhãn (Gemma không trả logprobs). `confidence` khi đó chỉ để định tuyến
    # làn; cổng làn D (`final_router._trusted`) coi như CHƯA đủ tin cậy -> hỏi lại.
    confidence_known: bool = True
    followup: float | None = None
    go_action: str | None = None


_client = net.LoopClient(
    lambda: net.async_client(connect_timeout=config.CLEF_TIMEOUT_S, timeout=5.0)
)
_ping_task: asyncio.Task | None = None


def _google() -> bool:
    return config.CLEF_PROVIDER == "google"


def available() -> bool:
    if _google():
        return bool(config.DECISION_API_KEY)
    return bool(config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID)


def _url() -> str:
    if _google():
        return config.DECISION_URL
    return (
        f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}"
        f"/ai/run/{config.CLEF_MODEL_ID}"
    )


def _headers() -> dict:
    if _google():
        return {"x-goog-api-key": config.DECISION_API_KEY}
    return {"Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}"}


def _payload(text: str, device: dict | None, recent: Sequence[conversation.Turn] = ()) -> dict:
    """Clef (Cloudflare) nhận `state` là object; Gemini Decision nhận `input` là chữ -> gửi JSON của cùng state."""
    state = _state(text, device, recent)
    if _google():
        return {"model": config.DECISION_MODEL, "input": json.dumps(state, ensure_ascii=False),
                "questions": _questions()}
    return {"model": config.CLEF_MODEL, "state": state, "questions": _questions()}


def _answers(body: dict) -> dict:
    """Cloudflare bọc trong `result`; Google trả `answers` ở gốc."""
    return body["answers"] if _google() else body["result"]["answers"]


def _get_client():
    return _client.get()


def _state(text: str, device: dict | None, recent: Sequence[conversation.Turn] = ()) -> dict:
    device = device or {}
    state = {
        "câu_lệnh_của_người_khiếm_thị": text,
        "bối_cảnh_thiết_bị": {
            "đang_phát_nhạc": bool(device.get("music_playing")),
            "đang_chỉ_đường": bool(device.get("navigating")),
            "đang_bật_cảnh_báo_vật_cản": bool(device.get("alerting")),
        },
    }

    # Lệnh đã huỷ không còn là ngữ cảnh: để vào thì "Con sẽ về muộn" sau khi huỷ nhắn tin vẫn thành message_send.
    recent = [turn for turn in recent if not turn.cancelled]
    if recent:
        lines = []
        # Mỗi dòng tối đa 220 ký tự; kể cả JSON escape vẫn xấp xỉ dưới 300 token.
        for turn in recent[-2:]:
            user = " ".join(turn.user_text.split())[:75]
            reply = " ".join((turn.result or turn.reply_text).split())
            lines.append(f"{turn.intent}: {user} → {reply}"[:220])
        state["lượt_trước"] = lines
    return state


def _questions() -> dict:
    questions = {
        "intent": {
            "type": "choice",
            "instructions": (
                "Người khiếm thị đeo kính hỗ trợ vừa nói câu này. Họ muốn hỏi đáp hay nhờ làm một việc? "
                "Hỏi cách dùng, khả năng hay tình huống giả định về kính: ask. Lời nhờ lịch sự "
                "làm một việc ngay vẫn là lệnh, ví dụ ‘Gọi cho mẹ được không?’ là contact. "
                "Câu tắt/dừng trống không dựa vào bối cảnh thiết bị: nếu đang phát nhạc thì music, "
                "nếu đang chỉ đường hoặc cảnh báo thì go. Yêu cầu chở bằng xe/Grab là ask."
            ),
            "criteria": LABELS,
        },
        "needs_image": {
            "type": "noul",
            "instructions": "Với ask, có cần nhìn ảnh camera hiện tại hoặc ảnh vừa hỏi không? Có với "
                            "‘Xung quanh có gì?’, ‘Cái này màu gì?’, ‘Còn bên trái?’. Không với câu chat, "
                            "hỏi địa điểm từ xa, hỏi chức năng kính hoặc suy luận từ chữ đã đọc.",
        },
        "ocr_mode": {
            "type": "choice",
            "instructions": "Với read, muốn đọc kiểu nào, hay đang hỏi mệnh giá tiền?",
            "criteria": _OCR_MODES,
        },
        "go_action": {"type": "choice", "instructions": "Với go, muốn làm gì?", "criteria": _GO_ACTIONS},
        "has_destination": {
            "type": "noul",
            "instructions": "Với go start, có yêu cầu đi tới một điểm đến cụ thể hoặc điểm đã nhắc như "
                            "‘Dẫn tôi tới đó’ không? ‘Đi tới chợ’ có; ‘Bật cảnh báo để đi bộ’ và "
                            "‘Bật chế độ di chuyển an toàn’ không.",
        },
        "contact_action": {
            "type": "choice", "instructions": "Với contact, muốn liên lạc theo cách nào?",
            "criteria": _CONTACT_ACTIONS,
        },
        "music_action": {
            "type": "choice", "instructions": "Với music, muốn làm gì?", "criteria": _MUSIC_ACTIONS,
        },
        "followup": {
            "type": "noul",
            "instructions": (
                "Có phải câu hiện tại dựa vào nội dung của lượt trước để hiểu đúng hoặc trả lời đúng? "
                "Có nếu trỏ tới thứ/người/kết quả vừa nhắc (cái đó, người ấy, đọc lại, bên trái thì sao), "
                "tính toán từ kết quả vừa đọc, nói tiếp, sửa hoặc yêu cầu làm lại việc vừa rồi. "
                "Không nếu câu đã đủ nghĩa và chỉ tình cờ cùng chủ đề, hoặc chuyển sang việc mới. "
                "Chỉ xét câu hiện tại và các lượt được liệt kê, không có lượt trước thì trả không."
            ),
        },
    }
    if not config.ASK_WEB_TOOL:
        questions["needs_web"] = {
            "type": "noul",
            "instructions": "Trả lời câu hỏi chữ này có cần tra thông tin MỚI trên mạng không "
                            "(thời tiết, tin tức, giá cả, tỉ số, giờ mở cửa, sự kiện)?",
        }
    return questions


def _noul(answer: object) -> float | None:
    if not isinstance(answer, dict):
        return None
    try:
        score = float(answer.get("noul"))
    except (ValueError, TypeError):
        return None
    return score if 0 <= score <= 1 else None


def _choice(answers: dict, key: str) -> dict:
    answer = answers.get(key)
    return answer if isinstance(answer, dict) else {}


def decode(answers: dict, device: dict | None = None, seconds: float = 0.0) -> ClefResult | None:
    root = _choice(answers, "intent")
    label = root.get("choice")
    if label not in LABELS:
        return None
    confidence = float(root.get("confidence", 0.0))
    intent, mode = "chat", "read"
    go_action = None
    if label == "ask" and (_noul(answers.get("needs_image")) or 0.0) >= 0.5:
        intent = "ask"
    elif label == "read":
        pick = _choice(answers, "ocr_mode").get("choice")
        intent, mode = ("money", "read") if pick == "money" else ("ocr", pick if pick in _OCR_MODES else "read")
    elif label == "go":
        action = _choice(answers, "go_action").get("choice")
        go_action = action if action in _GO_ACTIONS else None
        if action == "start":
            has_destination = (_noul(answers.get("has_destination")) or 0.0) >= 0.5
            intent = "nav_start" if has_destination else "alert_on"
        elif action == "stop":
            intent = "nav_stop" if (device or {}).get("navigating") else "alert_off"
        elif action == "question":
            intent = "hazard"
    elif label in ("contact", "music"):
        key = f"{label}_action"
        action = _choice(answers, key)
        pick = action.get("choice")
        if label == "contact":
            intent = _CONTACT_INTENTS.get(pick, "chat")
        elif pick in _MUSIC_ACTIONS:
            intent = f"music_{pick}"
        confidence = min(confidence, float(action.get("confidence", 0.0)))
    elif label == "find":
        intent = "find"
    return ClefResult(
        intent=intent,
        confidence=confidence,
        ocr_mode=mode,
        needs_web=(intent == "chat" and not config.ASK_WEB_TOOL
                   and (_noul(answers.get("needs_web")) or 0.0) >= 0.5),
        seconds=seconds,
        followup=_noul(answers.get("followup")),
        go_action=go_action,
    )


def _label() -> str:
    """Tên trong log: `CLEF_PROVIDER=google` là Gemini Decision (AI Studio), không phải Clef Cloudflare."""
    return "Decision" if config.CLEF_PROVIDER == "google" else "Clef"


async def classify(text: str, device: dict | None = None) -> ClefResult | None:
    """Gọi Clef. `None` khi thiếu key, lỗi, hoặc quá `CLEF_TIMEOUT_S`."""
    if not available() or not text.strip():
        return None
    started = time.monotonic()
    payload = _payload(text, device, conversation.ledger().turns())
    try:
        resp = await asyncio.wait_for(
            _get_client().post(_url(), json=payload, headers=_headers()),
            timeout=config.CLEF_TIMEOUT_S,
        )
        resp.raise_for_status()
        result = decode(_answers(resp.json()), device, time.monotonic() - started)
    except asyncio.CancelledError:
        raise
    except httpx.HTTPStatusError as exc:
        logger.warning("%s HTTP %d sau %.2fs", _label(), exc.response.status_code, time.monotonic() - started)
        return None
    except Exception as exc:  # noqa: BLE001 - Clef lỗi thì router tự xử
        logger.warning("%s lỗi %s sau %.2fs", _label(), type(exc).__name__, time.monotonic() - started)
        return None
    if result is None:
        return None
    logger.info(
        "%s -> %s (conf=%.2f mode=%s web=%s followup=%s) %.2fs", _label(),
        result.intent, result.confidence, result.ocr_mode, result.needs_web, result.followup, result.seconds,
    )
    return result


async def _ping() -> None:
    # Lời gọi giữ kết nối nóng KHÔNG được tốn lượt phân loại: Google đọc thông tin model, Cloudflare kiểm token.
    url = (config.DECISION_URL.rsplit("/decisions", 1)[0] + f"/models/{config.DECISION_MODEL}" if _google()
           else "https://api.cloudflare.com/client/v4/user/tokens/verify")
    await _get_client().get(url, headers=_headers())


async def warm() -> None:
    """Bắt tay TLS trước và giữ kết nối nóng (lượt Clef đầu khỏi gánh ~0,2 s)."""
    global _ping_task
    if not available():
        logger.warning("Thiếu key bộ phân loại (%s): intent chỉ còn luật từ khoá",
                       "AI_STUDIO_API_KEY/DECISION_API_KEY" if _google() else "CLOUDFLARE_API_TOKEN/ACCOUNT_ID")
        return
    await classify("xin chào")
    if _ping_task is None:
        _ping_task = asyncio.get_running_loop().create_task(net.keep_warm("clef", _ping))


async def close() -> None:
    global _ping_task
    if _ping_task is not None:
        _ping_task.cancel()
        _ping_task = None
    await _client.aclose()
