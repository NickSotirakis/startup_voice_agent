"""Offline fakes for STT, TTS and the LLM so the whole pipeline can be tested
without API keys or network."""

from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

from events import SttOutputEvent


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use(name, args, id="t1"):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=args)


def reply(*blocks, stop_reason=None):
    if stop_reason is None:
        stop_reason = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class _FakeStream:
    def __init__(self, response, delay):
        self.response, self.delay = response, delay

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def __aiter__(self):
        for block in self.response.content:
            if block.type == "text":
                snapshot = ""
                for i, w in enumerate(block.text.split(" ")):
                    await asyncio.sleep(self.delay)
                    piece = w + (" " if i < len(block.text.split(" ")) - 1 else "")
                    snapshot += piece
                    yield SimpleNamespace(type="text", text=piece, snapshot=snapshot)
            else:
                yield SimpleNamespace(type="content_block_start", content_block=block)

    async def get_final_message(self):
        return self.response


def check_system_positions(messages):
    """The API rules the real endpoint enforces (400 otherwise): a mid-conversation
    system message must follow a user message and be followed by an assistant
    message or end the array. (Server-tool continuations are not modelled here.)"""
    for i, m in enumerate(messages):
        if m["role"] != "system":
            continue
        if i == 0 or messages[i - 1]["role"] != "user":
            raise AssertionError(f"messages.{i}: system message must follow a user message")
        if i + 1 < len(messages) and messages[i + 1]["role"] != "assistant":
            raise AssertionError(f"messages.{i}: system message must precede an assistant message or end the array")


class FakeClaude:
    """Mimics the parts of AsyncAnthropic the app uses: beta.messages.stream /
    parse / create. Records every request for assertions."""

    def __init__(self, script=(), parsed=None, delay=0.0):
        self.script = list(script)
        self.parsed = parsed or {}
        self.delay = delay
        self.stream_calls: list[dict] = []
        self.parse_calls: list[dict] = []
        self.create_calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(
            stream=self._stream, parse=self._parse, create=self._create))

    def _stream(self, **kw):
        check_system_positions(kw["messages"])
        self.stream_calls.append({**kw, "messages": copy.copy(kw["messages"])})
        item = self.script.pop(0)
        if isinstance(item, Exception):      # an API failure for this request
            raise item
        return _FakeStream(item, self.delay)

    async def _parse(self, **kw):
        self.parse_calls.append(kw)
        value = self.parsed.get(kw["output_format"].__name__)
        return SimpleNamespace(parsed_output=value, stop_reason="end_turn")

    async def _create(self, **kw):
        self.create_calls.append(kw)
        if kw.get("max_tokens") == 0:      # cache pre-warm: prefill only, no content
            return SimpleNamespace(content=[], stop_reason="max_tokens")
        return self.script.pop(0)


class FakeSTT:
    """Emits a scripted transcript after every N audio chunks."""

    def __init__(self, transcripts: list[str], chunks_per_turn: int = 2):
        self.transcripts = list(transcripts)
        self.chunks_per_turn = chunks_per_turn
        self.received = 0
        self.queue: asyncio.Queue = asyncio.Queue()

    async def connect(self):
        pass

    async def send_audio(self, chunk: bytes):
        self.received += 1
        if self.received % self.chunks_per_turn == 0 and self.transcripts:
            await self.queue.put(SttOutputEvent(transcript=self.transcripts.pop(0)))

    async def force_endpoint(self):
        # Push-to-talk release: the scripted turn ends now, whatever was received.
        if self.transcripts:
            await self.queue.put(SttOutputEvent(transcript=self.transcripts.pop(0)))

    async def receive_events(self):
        while (ev := await self.queue.get()) is not None:
            yield ev

    async def close(self):
        await self.queue.put(None)


class FakeTTS:
    """Returns one audio chunk per phrase plus 'done' when a context ends."""

    def __init__(self):
        self.sent: list[tuple[str, str]] = []
        self.cancelled: list[str] = []
        self.queue: asyncio.Queue = asyncio.Queue()

    async def send_text(self, context_id, text):
        self.sent.append((context_id, text))
        await self.queue.put(("chunk", context_id, text.encode()))

    async def end_context(self, context_id):
        await self.queue.put(("done", context_id, None))

    async def cancel(self, context_id):
        self.cancelled.append(context_id)

    async def receive_events(self):
        while (item := await self.queue.get()) is not None:
            yield item

    async def close(self):
        await self.queue.put(None)


class FakeResearcher:
    enabled = True

    def __init__(self, delay: float = 0.0):
        self.queries: list[tuple[str, str]] = []
        self.delay = delay

    async def search(self, query: str, kind: str = "background"):
        from research import ResearchResult, Source
        await asyncio.sleep(self.delay)
        self.queries.append((query, kind))
        return ResearchResult(query=query, summary=f"Treffer zu {query}: Wettbewerber ist Foo GmbH.",
                              sources=[Source(title="example.com", url="https://example.com")], kind=kind)
