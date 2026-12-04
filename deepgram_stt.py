"""Minimal Deepgram Flux client – the alternative to AssemblyAI (``STT_PROVIDER=deepgram``).

Why Flux and not Nova-3: Flux is Deepgram's conversational model with built-in
end-of-turn detection (like AssemblyAI's), so a turn ends when the speaker is
done, not after a fixed silence. ``flux-general-multi`` covers German and
English; the conversation language is passed as ``language_hint``.

Same interface as ``AssemblyAISTT`` (connect / send_audio / force_endpoint /
receive_events / close), so ``stt_stream`` and push-to-talk work unchanged.
Protocol (``/v2/listen``): ``TurnInfo`` messages with an ``event`` of
StartOfTurn / Update / EagerEndOfTurn / TurnResumed / EndOfTurn.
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
URL = "wss://api.deepgram.com/v2/listen"


class DeepgramSTT:
    def __init__(self, sample_rate: int = 16000, language: str = "de", api_key: str | None = None):
        self.sample_rate = sample_rate
        self.language = language
        self.api_key = api_key or Env.deepgram_api_key
        self._ws: websockets.ClientConnection | None = None
        self._connected = asyncio.Event()
        self._closing = False

    async def connect(self) -> None:
        params: dict[str, str | int | float] = {
            "model": Env.deepgram_model,
            "encoding": "linear16",
            "sample_rate": self.sample_rate,
            # Turn detection tuning: confidence needed to end a turn, and the
            # silence after which the turn ends anyway.
            "eot_threshold": Env.deepgram_eot_threshold,
            "eot_timeout_ms": Env.deepgram_eot_timeout_ms,
        }
        if Env.deepgram_model.endswith("-multi"):   # other models reject language_hint (400)
            params["language_hint"] = self.language
        self._ws = await websockets.connect(
            f"{URL}?{urlencode(params)}",
            additional_headers={"Authorization": f"Token {self.api_key}"},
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
        """End the current turn now (push-to-talk release). Flux answers with an
        ``EndOfTurn`` (trigger "manual"); without an active turn only a warning."""
        await self._connected.wait()
        if self._closing or self._ws is None:
            return
        with contextlib.suppress(websockets.ConnectionClosed):
            await self._ws.send(json.dumps({"type": "ForceEndTurn"}))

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
                if mtype == "TurnInfo":
                    text = (msg.get("transcript") or "").strip()
                    index = msg.get("turn_index", -1)
                    if msg.get("event") == "EndOfTurn":
                        if text and index not in finalized_turns:
                            finalized_turns.add(index)
                            yield SttOutputEvent(transcript=text)
                    elif text:
                        yield SttPartialEvent(transcript=text)
                elif mtype == "Error":
                    log.warning("Deepgram error: %s", msg)
                    yield ErrorEvent(source="stt", message="Spracherkennung meldet einen Fehler.", recoverable=True)
                    return
                elif mtype == "Warning":
                    log.info("Deepgram warning: %s", msg)    # e.g. ForceEndTurn without an active turn
        except websockets.ConnectionClosed as exc:
            if not self._closing:
                log.warning("Deepgram connection closed: %s", exc)
                yield ErrorEvent(source="stt", message="Verbindung zur Spracherkennung unterbrochen.", recoverable=True)

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._ws is None:
            return
        with contextlib.suppress(Exception):
            await self._ws.send(json.dumps({"type": "CloseStream"}))
        # The server decodes what it has, then closes the connection itself.
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._ws.wait_closed(), timeout=2)
        with contextlib.suppress(Exception):
            await self._ws.close()
