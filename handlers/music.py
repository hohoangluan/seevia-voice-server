import re
from collections.abc import Iterator

import config
from handlers.action_flow import run_action

from pipeline.hearfix import fold

ASK_SONG = "Bạn muốn nghe bài gì?"
_GENERIC_SONG_WORDS = frozenset(map(fold, (
    "nhạc", "bài hát", "bài nhạc", "bài", "một bài", "một bài hát",
    "nhạc đi", "bật nhạc", "mở nhạc", "nghe nhạc", "phát nhạc",
    "bài khác", "bài hát khác", "bài tiếp", "bài tiếp theo", "đổi bài", "đổi bài khác", "chuyển bài",
    "nhạc hay", "bài gì cũng được", "gì cũng được", "bất kỳ", "bất kỳ bài nào",
    "nào đó", "gì đó", "bài nào", "bài nào đó", "bài gì đó", "bài bất kỳ",
    "một bài nào đó", "một bài gì đó", "một bài bất kỳ", "bài hát nào đó", "bài hát gì đó",
    "mưa bay nào đó",  # STT nhầm câu “mở bài nào đó” trong E2E.
)))
_PLAY_PREFIX = re.compile(r"^(?:hãy\s+)?(?:mở|bật|phát|nghe)\s+", re.IGNORECASE)

# Không mặc định "tăng": người khiếm thị không nhìn được thanh âm lượng, một
# tiếng to đột ngột không ai yêu cầu là thứ họ không kịp trở tay.
_ASK_VOLUME = "Bạn muốn tăng hay giảm âm lượng?"

# Câu chờ không được khẳng định điều điện thoại chưa báo (vd. "đã mở ứng dụng").
_PLAY_PROGRESS = ("Mình vẫn đang chờ điện thoại phát nhạc.",)

_STOP_ACK = "Đang dừng nhạc."
_STOP_FAILURE = "Chưa dừng được nhạc. Bạn thử lại nhé."
_STOP_PROGRESS = ("Vẫn đang dừng nhạc, bạn chờ một chút.",)

_VOLUME_ACK = "Đang chỉnh âm lượng."
_VOLUME_FAILURE = "Chưa chỉnh được âm lượng. Bạn thử lại nhé."
_VOLUME_PROGRESS = ("Vẫn đang chỉnh âm lượng, bạn chờ một chút.",)

# Câu cố định của module này, để `pipeline/phrases.py` dựng sẵn audio. Câu ack
# của `music_play` có tên bài nên không dựng sẵn được cả câu — chỉ nửa sau là cố
# định, và `_sentences()` cắt ở dấu chấm nên đúng nửa đó vẫn trúng cache.
STATIC_SPEECH: tuple[str, ...] = (
    ASK_SONG,
    _ASK_VOLUME,
    *_PLAY_PROGRESS,
    _STOP_ACK,
    _STOP_FAILURE,
    *_STOP_PROGRESS,
    _VOLUME_ACK,
    _VOLUME_FAILURE,
    *_VOLUME_PROGRESS,
)


def names_a_song(song: str | None) -> bool:
    """A generic music request has no title suitable for playback."""
    cleaned = (song or "").strip().strip(".,!?")
    cleaned = re.sub(r"\s+(?:đi|lên|nhé|nha|với|đi nào|cho tôi|giúp tôi)$", "", cleaned, flags=re.IGNORECASE)
    if not cleaned:
        return False
    return fold(cleaned) not in _GENERIC_SONG_WORDS and fold(_PLAY_PREFIX.sub("", cleaned)) not in _GENERIC_SONG_WORDS


def is_generic_request(text: str) -> bool:
    cleaned = text.strip().strip(".,!?")
    return bool(_PLAY_PREFIX.match(cleaned) and not names_a_song(cleaned)
                or fold(cleaned) == "mua bay nao do")


def handle_play(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    params = params or {}
    volume = params.get("volume")
    song = (params.get("song") or "").strip()
    if not names_a_song(song):
        yield ASK_SONG
        return

    payload = {"song": song}
    if params.get("spotify_uri"):
        payload["spotify_uri"] = params["spotify_uri"]
    if volume is not None and isinstance(volume, int) and 0 <= volume <= 100:
        payload["volume"] = volume

    yield from run_action(
        "music_play",
        "api/v1/service/music/play",
        payload,
        ack=f"Đang mở nhạc, tìm bài {song}.",
        failure=f"Chưa phát được bài {song}. Bạn thử lại nhé.",
        result_timeout=config.VISIONCARE_MUSIC_RESULT_TIMEOUT_SECONDS,
        progress=_PLAY_PROGRESS,
    )


def handle_stop(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    yield from run_action(
        "music_stop",
        "api/v1/service/music/stop",
        {},
        ack=_STOP_ACK,
        failure=_STOP_FAILURE,
        progress=_STOP_PROGRESS,
    )


def handle_volume(image: bytes, command_text: str, params: dict | None = None) -> Iterator[str]:
    params = params or {}
    direction = params.get("direction")
    level = params.get("volume")

    payload = {}
    if direction in ("up", "down"):
        payload["direction"] = direction
    elif isinstance(level, int) and 0 <= level <= 100:
        payload["level"] = level
    else:
        # Trước đây mặc định "up". Nghe không rõ mà tự tăng là bắt người khiếm
        # thị hứng một tiếng to họ không yêu cầu, và họ không nhìn được thanh âm
        # lượng để chỉnh lại. Hỏi một câu rẻ hơn nhiều.
        yield _ASK_VOLUME
        return

    yield from run_action(
        "music_volume",
        "api/v1/service/music/volume",
        payload,
        ack=_VOLUME_ACK,
        failure=_VOLUME_FAILURE,
        progress=_VOLUME_PROGRESS,
    )
