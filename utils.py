from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from typing import TypeVar

T = TypeVar("T")
_DONE = object()


async def merge_async_iters(*iters: AsyncIterator[T]) -> AsyncIterator[T]:
    """Yield items from several async iterators as soon as any produces one.

    Each source runs in its own task feeding a shared queue. Exceptions are
    re-raised in the consumer; when the consumer stops early (or is cancelled)
    all producer tasks are cancelled so nothing leaks.
    """
    queue: asyncio.Queue = asyncio.Queue()

    async def pump(it: AsyncIterator[T]) -> None:
        try:
            async for item in it:
                await queue.put(item)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # forward to the consumer
            await queue.put(exc)
        finally:
            await queue.put(_DONE)

    tasks = [asyncio.create_task(pump(it)) for it in iters]
    remaining = len(tasks)
    try:
        while remaining:
            item = await queue.get()
            if item is _DONE:
                remaining -= 1
            elif isinstance(item, BaseException):
                raise item
            else:
                yield item
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def iter_queue(queue: asyncio.Queue, sentinel: object = None) -> AsyncIterator:
    while (item := await queue.get()) is not sentinel:
        yield item


class PhraseChunker:
    """Group streamed LLM tokens into speakable phrases for TTS.

    Why not forward every token? TTS prosody needs context – single words sound
    choppy. Why not wait for the full answer? That would add the whole LLM
    generation time to the latency. Phrases are the compromise: we flush at
    sentence ends and – once a phrase is long enough – at commas. The *first*
    phrase uses a lower threshold so audio starts as early as possible.

    Punctuation only counts when followed by whitespace, so "3.5 Mio" or
    "z.B." in the middle of a stream are not split prematurely.
    """

    _SENTENCE_END = re.compile(r"[.!?…;:](?=\s)")
    _CLAUSE_END = re.compile(r"[,–—](?=\s)")
    _MARKDOWN = re.compile(r"[*_#`>|]+")

    def __init__(self, first_min_chars: int = 12, clause_min_chars: int = 50):
        self.buffer = ""
        self.first_min_chars = first_min_chars
        self.clause_min_chars = clause_min_chars
        self.emitted_any = False

    def push(self, text: str) -> list[str]:
        self.buffer += text
        phrases = []
        while (cut := self._find_cut()) is not None:
            phrase, self.buffer = self.buffer[:cut], self.buffer[cut:]
            if cleaned := self._clean(phrase):
                phrases.append(cleaned)
                self.emitted_any = True
        return phrases

    def flush(self) -> list[str]:
        phrase, self.buffer = self.buffer, ""
        cleaned = self._clean(phrase)
        return [cleaned] if cleaned else []

    def _find_cut(self) -> int | None:
        min_len = self.first_min_chars if not self.emitted_any else 1
        for m in self._SENTENCE_END.finditer(self.buffer):
            if m.end() >= min_len:
                return m.end()
        clause_min = self.first_min_chars if not self.emitted_any else self.clause_min_chars
        for m in self._CLAUSE_END.finditer(self.buffer):
            if m.end() >= clause_min:
                return m.end()
        return None

    def _clean(self, phrase: str) -> str:
        # The prompt forbids markdown, but LLMs slip – never let TTS read "*".
        return re.sub(r"\s+", " ", self._MARKDOWN.sub("", phrase)).strip()
