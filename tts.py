from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator

from cartesia_tts import CartesiaTTS
from events import (
    AgentChunkEvent,
    AgentTurnEndEvent,
    AgentTurnStartEvent,
    ErrorEvent,
    InterruptEvent,
    TtsChunkEvent,
    TtsDoneEvent,
    VoiceAgentEvent,
)
from utils import PhraseChunker, merge_async_iters

log = logging.getLogger(__name__)
TTS_FAILED = "Sprachausgabe gestört – die Antwort steht im Transkript."
# Cartesia closes a context ~5 s after its last input and silently drops text
# sent to it later (measured). A turn that pauses longer – the profile tool
# call after the summary, a web search – continues in a new context.
CONTEXT_IDLE_S = 3.0


async def tts_stream(
    event_stream: AsyncIterator[VoiceAgentEvent],
    tts: CartesiaTTS,
    session_id: str = "s",
) -> AsyncGenerator[VoiceAgentEvent, None]:
    """
    Transform stream: Voice Events → Voice Events (+ audio)

    Merges two concurrent streams (as in the starter):
    1. process_upstream(): passes events through and sends agent text to Cartesia
    2. tts.receive_events(): yields audio chunks from Cartesia

    Additions:
    - Tokens are grouped into phrases (PhraseChunker) before synthesis.
    - One Cartesia *context* per agent turn (a new one after a long pause, see
      CONTEXT_IDLE_S); InterruptEvent cancels the turn's contexts and all
      audio still in flight for that turn is dropped here.
    """
    active: dict[str, int] = {}          # context_id → turn_id (only non-cancelled turns)
    chunkers: dict[int, PhraseChunker] = {}
    current: dict[int, str] = {}         # turn_id → context receiving its text now
    last_sent: dict[int, float] = {}

    def ctx(turn_id: int) -> str:
        return current[turn_id]

    async def send(turn_id: int, phrase: str) -> None:
        now = time.monotonic()
        if turn_id in last_sent and now - last_sent[turn_id] > CONTEXT_IDLE_S:
            # The old context has expired or soon will; it still delivers its own audio.
            # (Cartesia allows only letters, digits, "_" and "-" in context ids)
            current[turn_id] = f"{session_id}-{turn_id}-{round(now * 1000)}"
            active[current[turn_id]] = turn_id
        last_sent[turn_id] = now
        await tts.send_text(ctx(turn_id), phrase)

    async def process_upstream() -> AsyncIterator[VoiceAgentEvent]:
        try:
            async for event in event_stream:
                yield event
                try:
                    if isinstance(event, AgentTurnStartEvent):
                        current[event.turn_id] = f"{session_id}-{event.turn_id}"
                        active[ctx(event.turn_id)] = event.turn_id
                        chunkers[event.turn_id] = PhraseChunker()
                    elif isinstance(event, AgentChunkEvent) and event.turn_id in chunkers:
                        for phrase in chunkers[event.turn_id].push(event.text):
                            await send(event.turn_id, phrase)
                    elif isinstance(event, AgentTurnEndEvent) and not event.interrupted:
                        chunker = chunkers.pop(event.turn_id, None)
                        if chunker:
                            for phrase in chunker.flush():
                                await send(event.turn_id, phrase)
                            if chunker.emitted_any or event.text:
                                await tts.end_context(ctx(event.turn_id))
                        last_sent.pop(event.turn_id, None)
                    elif isinstance(event, InterruptEvent):
                        chunkers.pop(event.turn_id, None)
                        last_sent.pop(event.turn_id, None)
                        for context_id in [c for c, t in active.items() if t == event.turn_id]:
                            del active[context_id]
                            await tts.cancel(context_id)
                except Exception:
                    # The conversation goes on: the answer is still in the transcript.
                    log.exception("tts send failed")
                    yield ErrorEvent(source="tts", message=TTS_FAILED)
        finally:
            await tts.close()

    async def audio_events() -> AsyncIterator[VoiceAgentEvent]:
        async for kind, context_id, payload in tts.receive_events():
            turn_id = active.get(context_id)
            if turn_id is None:
                continue                    # cancelled turn → drop late audio
            if kind == "chunk" and isinstance(payload, bytes):
                yield TtsChunkEvent(turn_id=turn_id, audio=payload)
            elif kind == "done":
                active.pop(context_id, None)
                if current.get(turn_id) == context_id:   # not an earlier, expired context of the turn
                    yield TtsDoneEvent(turn_id=turn_id)
            elif kind == "error":
                log.warning("Cartesia error (%s): %s", context_id, payload)
                yield ErrorEvent(source="tts", message=TTS_FAILED)

    try:
        async for event in merge_async_iters(process_upstream(), audio_events()):
            yield event
    finally:
        with contextlib.suppress(Exception):
            await tts.close()
