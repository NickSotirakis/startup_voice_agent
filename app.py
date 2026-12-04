"""FastAPI server: static UI, REST API for settings/history, websocket for voice.

The pipeline is plain async-generator composition
  ``tts_stream(agent_stream(stt_stream(input)))``.
The websocket carries both directions of a small protocol: binary frames for
  audio, JSON text frames for control/transcript/state events.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import struct
import time
from pathlib import Path

import httpx
import websockets
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

import report
from config import AgentSettings, Env, load_settings, save_settings
from events import AgentChunkEvent, AgentTurnStartEvent, ClientControlEvent, ErrorEvent, SttOutputEvent, TtsChunkEvent
from schemas import StartupProfile
from storage import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

# WebSocket close code telling the browser to reconnect and resume (see ErrorEvent.recoverable).
CLOSE_RECONNECT = 4001
# Conversations with a session in progress → set once that session has been
# finalized. A resume (e.g. the automatic reconnect) waits for it, so the old
# session's final save cannot overwrite the new session's state.
SESSIONS: dict[str, asyncio.Event] = {}
RESUME_WAIT_S = 60

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Startup-Erstgespräch")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def revalidate_frontend(request, call_next):
    # Without Cache-Control, browsers cache the page, CSS and JS heuristically
    # and can keep showing an old UI after an update. "no-cache" makes them ask
    # every time; unchanged files still come back as a cheap 304 (ETag).
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
store = Store()


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


# --- settings & history ---------------------------------------------------

@app.get("/api/settings")
async def get_settings():
    return {"settings": load_settings().model_dump(), "missing_keys": Env.missing_keys()}


@app.put("/api/settings")
async def put_settings(settings: AgentSettings):
    save_settings(settings)
    return settings.model_dump()


@app.get("/api/voices")
async def list_voices(language: str = "de"):
    """Proxy Cartesia's voice catalogue so the UI can offer a dropdown
    (the API key never reaches the browser)."""
    if not Env.cartesia_api_key:
        return []
    headers = {"X-API-Key": Env.cartesia_api_key, "Cartesia-Version": Env.tts_version}
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            r = await client.get("https://api.cartesia.ai/voices", headers=headers,
                                 params={"language": language, "limit": 100})
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"Cartesia: {exc}") from exc
    data = r.json()
    voices = data.get("data", data) if isinstance(data, dict) else data
    return [{"id": v["id"], "name": v.get("name", v["id"]), "description": v.get("description", "")}
            for v in voices if str(v.get("language", language)).startswith(language)]


@app.get("/api/conversations")
async def conversations(q: str = ""):
    return store.list_conversations(q)


@app.get("/api/conversations/{cid}")
async def conversation(cid: str):
    if not (conv := store.get_conversation(cid)):
        raise HTTPException(404)
    return conv


@app.delete("/api/conversations/{cid}")
async def delete_conversation(cid: str):
    store.delete_conversation(cid)
    return {"ok": True}


def _conversation_or_404(cid: str) -> dict:
    if not (conv := store.get_conversation(cid)):
        raise HTTPException(404, "Gespräch nicht gefunden.")
    return conv


@app.put("/api/conversations/{cid}/profile")
async def edit_profile(cid: str, profile: StartupProfile):
    """Corrected result (e.g. speech recognition errors), marked as edited."""
    _conversation_or_404(cid)
    store.save_profile(cid, profile.model_dump(), source="edited")
    return {"ok": True}


class NameEdit(BaseModel):
    name: str = Field(min_length=1, max_length=120)


@app.put("/api/conversations/{cid}/name")
async def rename(cid: str, edit: NameEdit):
    """Corrected startup name; also used when the conversation is resumed."""
    name = edit.name.strip()
    if not name:
        raise HTTPException(400, "Bitte einen Namen eingeben.")
    if not store.set_startup_name(cid, name):
        raise HTTPException(404, "Gespräch nicht gefunden.")
    return {"ok": True}


class MessageEdit(BaseModel):
    content: str = Field(min_length=1, max_length=5000)


@app.put("/api/conversations/{cid}/messages/{mid}")
async def edit_message(cid: str, mid: int, edit: MessageEdit):
    if not store.edit_message(cid, mid, edit.content.strip()):
        raise HTTPException(404, "Gründer-Beitrag nicht gefunden.")
    return {"ok": True}


@app.get("/report/{cid}")
async def report_page(cid: str):
    """Printable report; the browser's print dialog saves it as PDF."""
    return HTMLResponse(report.to_html(_conversation_or_404(cid)))


# --- voice websocket ------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    # Imported lazily so the REST API / UI work even before keys are set up.
    from agent import VoiceAgent
    from cartesia_tts import CartesiaTTS
    from stt import make_stt, stt_stream
    from tts import tts_stream

    await websocket.accept()
    if missing := Env.missing_keys():
        await websocket.send_json({"type": "error", "source": "config",
                                   "message": f"Fehlende API-Keys: {', '.join(missing)}"})
        await websocket.close()
        return
    # ?resume=<id> continues a stored conversation. It keeps the settings it
    # was started with: the question catalogue, tone and limits must stay the
    # same for the dossier and the transcript to make sense.
    resume = None
    if rid := websocket.query_params.get("resume"):
        resume = store.get_conversation(rid)
        if resume is None:
            await websocket.send_json({"type": "error", "source": "config", "message": "Gespräch nicht gefunden."})
            await websocket.close()
            return
        try:
            voice_id = resume["settings"].get("voice_id") or load_settings().voice_id
            settings = AgentSettings.model_validate({**resume["settings"], "voice_id": voice_id})
        except ValidationError:
            settings = load_settings()      # stored with an older settings schema
    else:
        settings = load_settings()
    if not settings.voice_id:
        await websocket.send_json({"type": "error", "source": "config",
                                   "message": "Bitte in den Einstellungen eine Stimme wählen."})
        await websocket.close()
        return

    if resume and (previous := SESSIONS.get(resume["id"])):
        # Typically the automatic reconnect: the dropped session is still
        # saving its final state. Continue only once that is done.
        try:
            await asyncio.wait_for(previous.wait(), timeout=RESUME_WAIT_S)
        except TimeoutError:
            await websocket.send_json({"type": "error", "source": "config",
                                       "message": "Dieses Gespräch läuft noch in einem anderen Fenster."})
            await websocket.close()
            return
        resume = store.get_conversation(resume["id"])   # reload: includes the final save

    cid = resume["id"] if resume else store.create_conversation(settings.model_dump())
    SESSIONS[cid] = finished = asyncio.Event()
    agent = VoiceAgent(settings, store, cid, resume=resume,
                       reconnect=resume is not None and websocket.query_params.get("reconnect") == "1")
    send_lock = asyncio.Lock()

    async def send_json(payload: dict):
        async with send_lock:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))

    # Input mode of this browser, so the current setting even when resuming.
    push_to_talk = load_settings().push_to_talk
    await send_json({"type": "session_started", "conversation_id": cid, "sample_rate": Env.tts_sample_rate,
                     "agent_name": settings.agent_name, "barge_in": settings.barge_in,
                     "push_to_talk": push_to_talk,
                     "resumed": resume is not None})

    async def client_stream():
        """Browser → pipeline: audio frames and control messages."""
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes"):
                yield msg["bytes"]
            elif msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "interrupt":
                    yield ClientControlEvent(action="interrupt")
                elif data.get("type") == "end_turn":
                    yield ClientControlEvent(action="end_turn")   # push-to-talk released
                elif data.get("type") == "text" and (text := str(data.get("text", "")).strip()):
                    # Typed instead of spoken (no microphone, or STT trouble):
                    # enters the pipeline exactly like a finished spoken turn.
                    yield SttOutputEvent(transcript=text[:2000], typed=True)
                elif data.get("type") == "stop":
                    return

    pipeline = tts_stream(
        agent.agent_stream(stt_stream(client_stream(), make_stt(settings.language), push_to_talk=push_to_talk)),
        CartesiaTTS(voice_id=settings.voice_id, language=settings.language),
        session_id=cid,
    )

    # Latency instrumentation: end of user turn → first agent token / first audio.
    turn_end_at: float | None = None
    pending: dict[int, dict] = {}
    close_code = 1000
    try:
        async for event in pipeline:
            if isinstance(event, SttOutputEvent):
                turn_end_at = time.monotonic()
            elif isinstance(event, AgentTurnStartEvent) and event.turn_id > 0 and turn_end_at:
                pending[event.turn_id] = {"start": turn_end_at}
            elif isinstance(event, AgentChunkEvent) and event.turn_id in pending:
                started = pending[event.turn_id]["start"]
                pending[event.turn_id].setdefault("llm_ms", round((time.monotonic() - started) * 1000))

            if isinstance(event, TtsChunkEvent):
                if (m := pending.pop(event.turn_id, None)) is not None:
                    audio_ms = round((time.monotonic() - m["start"]) * 1000)
                    store.add_metric(cid, {"turn": event.turn_id, "llm_ms": m.get("llm_ms"), "audio_ms": audio_ms})
                    await send_json({"type": "metrics", "turn_id": event.turn_id, "llm_first_token_ms": m.get("llm_ms"),
                                     "first_audio_ms": audio_ms})
                # 4-byte turn id header lets the browser drop audio of a turn it already interrupted.
                async with send_lock:
                    await websocket.send_bytes(struct.pack("<I", event.turn_id) + event.audio)
            elif (payload := event.to_client()) is not None:
                await send_json(payload)
                if isinstance(event, ErrorEvent):
                    log.warning("pipeline error (%s): %s", event.source, event.message)
                    if event.recoverable:
                        close_code = CLOSE_RECONNECT
                        break
    except WebSocketDisconnect:
        log.info("client disconnected (%s)", cid)
    except (TimeoutError, OSError, websockets.WebSocketException) as exc:
        # A speech service could not be reached or dropped: worth a reconnect.
        log.warning("speech service connection failed (%s): %r", cid, exc)
        close_code = CLOSE_RECONNECT
        with contextlib.suppress(Exception):
            await send_json({"type": "error", "source": "server", "recoverable": True,
                             "message": "Verbindung zu einem Sprachdienst unterbrochen."})
    except Exception:
        log.exception("pipeline crashed (%s)", cid)
        close_code = 1011
        with contextlib.suppress(Exception):
            await send_json({"type": "error", "source": "server", "message": "Interner Fehler – Gespräch beendet."})
    finally:
        with contextlib.suppress(Exception):
            await pipeline.aclose()           # closes STT/TTS sockets and stops the agent
        try:
            profile = await agent.finalize()
        finally:
            SESSIONS.pop(cid, None)
            finished.set()
        with contextlib.suppress(Exception):
            await send_json({"type": "session_ended", "conversation_id": cid,
                             "reconnect": close_code == CLOSE_RECONNECT, "profile": profile,
                             "profile_source": agent.profile_source, "dossier": agent.dossier.model_dump()})
            await websocket.close(code=close_code)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
