"""Minimal AssemblyAI Universal-Streaming (v3) client.

Why AssemblyAI streaming: its turn detection is semantic + acoustic (it
predicts "the speaker is done" instead of only waiting for a fixed silence),
which is the single biggest lever on perceived latency in a voice agent. The
multilingual model covers German and English, matching the language setting.

Why a hand-written client instead of the SDK: the protocol is three message
types over one websocket; owning it keeps the dependency surface small and
makes the async integration (no SDK threads) straightforward.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from urllib.parse import urlencode

import websockets

from config import Env
from events import ErrorEvent, SttOutputEvent, SttPartialEvent, VoiceAgentEvent

log = logging.getLogger(__name__)
URL = "wss://streaming.assemblyai.com/v3/ws"


class AssemblyAISTT:
    def __init__(self, sample_rate: int = 16000, api_key: str | None = None):
        self.sample_rate = sample_rate
        self.api_key = api_key or Env.assemblyai_api_key
        self._ws: websockets.ClientConnection | None = None
        self._connected = asyncio.Event()
        self._closing = False

    async def connect(self) -> None:
        params = {
            "sample_rate": self.sample_rate,
            "encoding": "pcm_s16le",
            "format_turns": "true",
            "speech_model": Env.stt_speech_model,
            # Turn detection tuning: silence before the (semantic) end-of-turn
            # check runs, and the hard upper bound of silence.
            "min_turn_silence": Env.stt_min_silence_ms,
            "max_turn_silence": Env.stt_max_silence_ms,
        }
        self._ws = await websockets.connect(
            f"{URL}?{urlencode(params)}",
            additional_headers={"Authorization": self.api_key},
            max_size=None,
        )
        self._connected.set()

    async def send_audio(self, chunk: bytes) -> None:
        await self._connected.wait()
        if self._closing or self._ws is None:
            return
        with contextlib.suppress(websockets.ConnectionClosed):
            await self._ws.send(chunk)

    async def force_endpoint(self) -> None:
        """End the current turn now instead of waiting for silence (push-to-talk
        release). AssemblyAI then sends the final ``Turn`` right away."""
        await self._connected.wait()
        if self._closing or self._ws is None:
            return
        with contextlib.suppress(websockets.ConnectionClosed):
            await self._ws.send(json.dumps({"type": "ForceEndpoint"}))

    async def receive_events(self) -> AsyncIterator[VoiceAgentEvent]:
        if self._ws is None:
            await self.connect()
        ws = self._ws
        assert ws is not None
        finalized_turns: set[int] = set()
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "Turn":
                    text = (msg.get("transcript") or "").strip()
                    order = msg.get("turn_order", -1)
                    if msg.get("end_of_turn"):
                        # With format_turns the same turn may arrive twice
                        # (raw, then formatted). Act on the first one – waiting
                        # for formatting would cost latency for punctuation the
                        # LLM does not need.
                        if text and order not in finalized_turns:
                            finalized_turns.add(order)
                            yield SttOutputEvent(transcript=text)
                    elif text:
                        yield SttPartialEvent(transcript=text)
                elif mtype == "Termination":
                    break
                elif "error" in msg:
                    log.warning("AssemblyAI error: %s", msg)
                    yield ErrorEvent(source="stt", message="Spracherkennung meldet einen Fehler.", recoverable=True)
                    return
        except websockets.ConnectionClosed as exc:
            if not self._closing:
                # Without STT the founder can no longer be heard: let the
                # browser reconnect and resume instead of a silent session.
                log.warning("AssemblyAI connection closed: %s", exc)
                yield ErrorEvent(source="stt", message="Verbindung zur Spracherkennung unterbrochen.", recoverable=True)

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._ws is None:
            return
        with contextlib.suppress(Exception):
            await self._ws.send(json.dumps({"type": "Terminate"}))
        # Give the server a moment to send "Termination", then hard-close.
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._ws.wait_closed(), timeout=2)
        with contextlib.suppress(Exception):
            await self._ws.close()
