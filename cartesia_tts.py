"""Minimal Cartesia Sonic websocket client.

Why Cartesia Sonic: ~100 ms time-to-first-audio and very natural German and
English voices; it is built for exactly this real-time use case. Why the
websocket API instead of HTTP: one persistent connection per conversation (no
TLS handshake per sentence) and *contexts* – every agent turn is one context,
so phrases streamed into it keep continuous prosody, and a barge-in can cancel
exactly that turn.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncIterator

import websockets

from config import Env

log = logging.getLogger(__name__)
URL = "wss://api.cartesia.ai/tts/websocket"


class CartesiaTTS:
    def __init__(self, voice_id: str, language: str = "de", api_key: str | None = None):
        self.voice_id = voice_id
        self.language = language
        self.api_key = api_key or Env.cartesia_api_key
        self._ws: websockets.ClientConnection | None = None
        self._lock = asyncio.Lock()
        self._closed = False
        self._reconnected = asyncio.Event()

    async def _ensure_ws(self):
        async with self._lock:
            if self._ws is None:
                self._ws = await websockets.connect(
                    URL,
                    additional_headers={"X-API-Key": self.api_key, "Cartesia-Version": Env.tts_version},
                    max_size=None,
                )
                self._reconnected.set()
            return self._ws

    def _base(self, context_id: str) -> dict:
        return {
            "model_id": Env.tts_model,
            "voice": {"id": self.voice_id},
            "language": self.language,
            "context_id": context_id,
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": Env.tts_sample_rate},
        }

    async def _send(self, payload: dict) -> None:
        for attempt in range(2):
            ws = await self._ensure_ws()
            try:
                await ws.send(json.dumps(payload))
                return
            except websockets.ConnectionClosed:
                # Idle connections get closed by the server – reconnect once.
                self._ws = None
                if attempt:
                    raise

    async def send_text(self, context_id: str, text: str) -> None:
        # Continuations are concatenated verbatim, hence the trailing space.
        await self._send({**self._base(context_id), "transcript": text + " ", "continue": True,
                          "max_buffer_delay_ms": Env.tts_max_buffer_delay_ms})

    async def end_context(self, context_id: str) -> None:
        await self._send({**self._base(context_id), "transcript": "", "continue": False})

    async def cancel(self, context_id: str) -> None:
        with contextlib.suppress(Exception):
            await self._send({"context_id": context_id, "cancel": True})

    async def receive_events(self) -> AsyncIterator[tuple[str, str, bytes | str | None]]:
        """Yield (kind, context_id, payload) with kind in chunk/done/error."""
        while not self._closed:
            ws = await self._ensure_ws()
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    ctx = msg.get("context_id", "")
                    mtype = msg.get("type")
                    if mtype == "chunk" and msg.get("data"):
                        yield "chunk", ctx, base64.b64decode(msg["data"])
                    # Errors carry "done": true as well, so check them first.
                    elif mtype == "error" or msg.get("error"):
                        yield "error", ctx, str(msg.get("message") or msg.get("title") or msg.get("error") or msg)
                    elif mtype == "done" or msg.get("done"):
                        yield "done", ctx, None
            except websockets.ConnectionClosed:
                pass
            if self._ws is ws:
                self._ws = None
                self._reconnected.clear()
            if self._closed:
                return
            # Reconnect lazily: wait until the next send re-opens the socket.
            if self._ws is None:
                await self._reconnected.wait()

    async def close(self) -> None:
        self._closed = True
        self._reconnected.set()
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
