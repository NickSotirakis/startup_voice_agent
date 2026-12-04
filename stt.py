from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Protocol

from config import Env
from events import ClientControlEvent, SttOutputEvent, SttPartialEvent, VoiceAgentEvent
from utils import iter_queue, merge_async_iters

# Push-to-talk: after the release, how long to wait for the service's final
# transcript of the last piece before falling back to its latest partial.
RELEASE_TIMEOUT_S = 1.5
# Without a pending partial, a final may still be on its way (words spoken just
# before the release, not yet seen as a partial). It arrives within ~70 ms.
RELEASE_GRACE_S = 0.3


class SpeechToText(Protocol):
    """What ``stt_stream`` needs from a streaming STT client (AssemblyAI or Deepgram)."""

    async def connect(self) -> None: ...
    async def send_audio(self, chunk: bytes) -> None: ...
    async def force_endpoint(self) -> None: ...
    def receive_events(self) -> AsyncIterator[VoiceAgentEvent]: ...
    async def close(self) -> None: ...


def make_stt(language: str = "de") -> SpeechToText:
    """The client chosen with ``STT_PROVIDER``. Looked up on the module at call
    time, so tests can replace the class."""
    if Env.stt_provider == "deepgram":
        import deepgram_stt
        return deepgram_stt.DeepgramSTT(sample_rate=16000, language=language)
    import assemblyai_stt
    return assemblyai_stt.AssemblyAISTT(sample_rate=16000)


class _Released:
    """Internal marker: the push-to-talk button was released."""


class _ReleaseTimeout:
    """Internal marker: no final transcript arrived in time after the release."""


async def stt_stream(
    input_stream: AsyncIterator[bytes | VoiceAgentEvent],
    stt: SpeechToText | None = None,
    push_to_talk: bool = False,
) -> AsyncIterator[VoiceAgentEvent]:
    """
    Transform stream: Audio (bytes) + control events → Voice Events

    Producer-consumer as in the starter:
    - Producer: pumps audio chunks to the STT service. Non-audio items (client
      control events such as "interrupt") are passed through to the next
      stage – this keeps a single, ordered event stream end to end.
    - Consumer: yields transcription events from the STT service as they arrive.

    Fixes vs. the starter: missing imports (contextlib, AsyncIterator), and the
    STT client is injectable so the stage can be tested without the network.

    Push-to-talk: only the release ends the founder's turn. The service's turn
    detection keeps running while the button is held, so the pieces it finalizes while the
    button is held are collected and sent on as one turn after the release.
    """
    stt = stt or make_stt()
    await stt.connect()
    passthrough: asyncio.Queue = asyncio.Queue()

    async def send_audio():
        try:
            async for item in input_stream:
                if isinstance(item, (bytes, bytearray)):
                    await stt.send_audio(bytes(item))
                elif isinstance(item, ClientControlEvent) and item.action == "end_turn":
                    # Same loop as the audio, so it reaches the service after the last frame.
                    await stt.force_endpoint()
                    if push_to_talk:
                        await passthrough.put(_Released())
                else:
                    await passthrough.put(item)
        finally:
            await passthrough.put(None)
            # Ends the session → the service closes the stream → receive loop ends.
            await stt.close()

    send_task = asyncio.create_task(send_audio())
    held: list[str] = []          # push-to-talk: finished pieces of the current turn
    partial = ""                  # text of the piece the service has not finalized yet
    releasing = False             # released, waiting for the final of the last piece
    timer: asyncio.Task | None = None

    def flush() -> SttOutputEvent | None:
        nonlocal partial, releasing
        if timer:
            timer.cancel()
        text = " ".join(held + ([partial] if partial else [])).strip()
        held.clear()
        partial, releasing = "", False
        return SttOutputEvent(transcript=text) if text else None

    async def release_timeout(delay: float):
        await asyncio.sleep(delay)
        await passthrough.put(_ReleaseTimeout())

    try:
        async for event in merge_async_iters(stt.receive_events(), iter_queue(passthrough)):
            if not push_to_talk:
                yield event
            elif isinstance(event, SttOutputEvent) and not event.typed:
                held.append(event.transcript)
                partial = ""
                if releasing and (out := flush()):     # the final of the last piece
                    yield out
            elif isinstance(event, SttPartialEvent):
                partial = event.transcript
                yield SttPartialEvent(transcript=" ".join(held + [partial]))   # the whole answer so far
            elif isinstance(event, _Released):
                # Wait for the forced final: longer if a piece is known to be open.
                if timer:
                    timer.cancel()
                releasing = True
                timer = asyncio.create_task(release_timeout(RELEASE_TIMEOUT_S if partial else RELEASE_GRACE_S))
            elif isinstance(event, _ReleaseTimeout):
                if releasing and (out := flush()):     # no (further) final: use what is there
                    yield out
            else:
                yield event
    finally:
        if timer:
            timer.cancel()
        send_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await send_task
        await stt.close()
