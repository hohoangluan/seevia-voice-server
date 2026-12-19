"""Nối text sinh bất đồng bộ (Gemma, httpx async) với TTS chạy trong thread.

`tts.synthesize_text_stream` đọc text trong thread nền của nó, còn Gemma stream
trên event loop. `sync_iter` cho thread đó kéo từng mảnh từ loop; `adpcm_stream`
làm chiều ngược lại cho WebSocket: TTS + nén ADPCM ở thread, khối ra loop.
"""

import asyncio
import concurrent.futures
import contextlib
import re
import threading
from collections.abc import AsyncIterator, Iterable, Iterator

from pipeline import device_ctx, tts
from pipeline.reply import ProgressNotice

_DONE = object()
_MODEL_TAG = re.compile(r"</?[A-Z_]{3,}>")
_TAG_PREFIX = re.compile(r"</?[A-Z_]*\Z")


def strip_model_tags(text: str) -> str:
    return _MODEL_TAG.sub("", text)


class _TagFilter:
    """Giữ phần cuối có thể là đầu thẻ cho đến khi thấy đủ ký tự."""

    def __init__(self) -> None:
        self.pending = ""

    def feed(self, chunk: str) -> str:
        text = self.pending + chunk
        self.pending = ""
        if "<" not in text:
            return text
        prefix = _TAG_PREFIX.search(text)
        if prefix is not None:
            self.pending = prefix[0]
            text = text[:prefix.start()]
        return strip_model_tags(text)

    def finish(self) -> str:
        tail, self.pending = self.pending, ""
        return tail


async def clean_model_stream(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Lọc trước khi dùng văn bản model làm kết quả hội thoại."""
    tags = _TagFilter()
    async with contextlib.aclosing(chunks):
        async for chunk in chunks:
            if text := tags.feed(chunk):
                yield text
    if tail := tags.finish():
        yield tail


def _clean_speech(chunks: Iterable[str]) -> Iterator[str]:
    tags = _TagFilter()
    for chunk in chunks:
        if text := tags.feed(chunk):
            yield text
    if tail := tags.finish():
        yield tail


class SyncIter:
    """Async generator -> iterator đồng bộ, dùng được từ thread KHÁC loop.

    Có thêm `abort()` (gọi từ bất kỳ thread nào): kính ngắt kết nối khi Gemma đang
    nghĩ giữa chừng thì thread TTS đang chặn trong `.result()` chờ mảnh text kế —
    không ai đóng generator được cho tới khi mảnh đó tới. `abort` huỷ luôn bước
    `__anext__` đang bay (=> `llm.stream_chat` nhận CancelledError, httpx đóng
    stream) và làm iterator kết thúc êm, nên TTS dừng ngay thay vì chờ Gemma.
    """

    def __init__(self, agen: AsyncIterator[str], loop: asyncio.AbstractEventLoop) -> None:
        self._agen = clean_model_stream(agen)
        self._loop = loop
        self._task: asyncio.Task | None = None
        self._aborted = threading.Event()
        self._finished = False
        self.first_notice: tuple[float, str] | None = None
        self._waiting: concurrent.futures.Future | None = None

    def __iter__(self) -> "SyncIter":
        return self

    async def _step(self) -> str:
        self._task = asyncio.current_task()
        try:
            return await self._agen.__anext__()
        finally:
            self._task = None

    def __next__(self) -> str:
        if self._aborted.is_set() or self._finished:
            raise StopIteration
        try:
            # Nếu câu báo đã phát, đọc tiếp đúng future đang chờ. Không anext() song song trên cùng stream.
            step = self._waiting or asyncio.run_coroutine_threadsafe(self._step(), self._loop)
            if self.first_notice is not None:
                delay, notice = self.first_notice
                self.first_notice = None
                self._waiting = step
                concurrent.futures.wait([step], timeout=delay)
                if not step.done() and not self._aborted.is_set():
                    return ProgressNotice(notice + "\n")
            self._waiting = None
            chunk = step.result()
            # Xuống dòng của model chỉ là gợi ý ngắt câu, không phải lệnh (xem `tts.SOFT_BREAK`).
            # Dấu "\n" thật chỉ do handler đặt, nên không đi qua đường này.
            return chunk.replace("\n", tts.SOFT_BREAK) if "\n" in chunk else chunk
        except StopAsyncIteration:
            self._finished = True
            raise StopIteration from None
        except concurrent.futures.CancelledError:
            # Bước bị `abort` huỷ giữa chừng.
            self._finished = True
            raise StopIteration from None

    async def _shutdown(self, cancel_step: bool) -> None:
        task = self._task
        if cancel_step and task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        try:
            await self._agen.aclose()
        except RuntimeError:  # đang chạy dở trên task khác: task kia sẽ tự đóng
            pass

    def _schedule_shutdown(self, cancel_step: bool) -> None:
        if not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._shutdown(cancel_step), self._loop)

    def abort(self) -> None:
        if not self._aborted.is_set():
            self._aborted.set()
            self._schedule_shutdown(cancel_step=True)

    def close(self) -> None:
        # Người đọc bỏ dở (kính ngắt kết nối): đóng luôn stream Gemma.
        if not self._aborted.is_set():
            self._aborted.set()
            self._schedule_shutdown(cancel_step=self._waiting is not None)


def sync_iter(agen: AsyncIterator[str], loop: asyncio.AbstractEventLoop) -> SyncIter:
    return SyncIter(agen, loop)


async def adpcm_stream(text: Iterable[str]) -> AsyncIterator[bytes]:
    """Text (iterable đồng bộ) -> khối ADPCM 256 byte, TTS chạy ở thread."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def worker() -> None:
        try:
            for chunk in tts.encode_adpcm(tts.synthesize_text_stream(_clean_speech(text))):
                if stop.is_set():
                    break
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        except BaseException as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _DONE)

    device_ctx.run_in_thread(worker, name="ws-tts")
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
