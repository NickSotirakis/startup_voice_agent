"""The FastAPI app end to end: WebSocket session and REST endpoints, with fake
speech services and a fake Claude (no network, no keys)."""

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

import agent as agent_module
import app as app_module
import assemblyai_stt
import cartesia_tts
import llm
from config import AgentSettings, Env
from events import ErrorEvent
from schemas import Dossier, StartupProfile
from storage import Store
from tests.fakes import FakeClaude, FakeSTT, FakeTTS, reply, text_block
from tests.test_pipeline import PROFILE


class FailingSTT(FakeSTT):
    """The STT connection drops right after the first audio frame."""

    def __init__(self, transcripts):
        super().__init__(transcripts)
        self.got_audio = asyncio.Event()

    async def send_audio(self, chunk):
        await super().send_audio(chunk)
        self.got_audio.set()

    async def receive_events(self):
        await self.got_audio.wait()
        yield ErrorEvent(source="stt", message="Verbindung zur Spracherkennung unterbrochen.", recoverable=True)


@pytest.fixture
def env(tmp_path, monkeypatch):
    store = Store(tmp_path / "t.db")
    settings = AgentSettings(voice_id="v")
    claude = FakeClaude(script=[reply(text_block("Danke. Wie groß ist das Team?"))] * 3,
                        parsed={"Dossier": Dossier(), "StartupProfile": StartupProfile(**PROFILE)})
    monkeypatch.setattr(app_module, "store", store)
    monkeypatch.setattr(app_module, "load_settings", lambda: settings)
    monkeypatch.setattr(Env, "missing_keys", classmethod(lambda cls: []))
    monkeypatch.setattr(agent_module, "make_client", lambda: claude)
    monkeypatch.setattr(llm, "make_client", lambda: claude)
    monkeypatch.setattr(Env, "stt_provider", "assemblyai")    # the fake replaces this client, whatever .env says
    monkeypatch.setattr(assemblyai_stt, "AssemblyAISTT", lambda **kw: FakeSTT([]))
    monkeypatch.setattr(cartesia_tts, "CartesiaTTS", lambda **kw: FakeTTS())
    return store, settings, claude, monkeypatch


def receive_until(ws, type_):
    """Next JSON message of the given type; skips audio frames and others."""
    seen = []
    while True:
        msg = ws.receive()
        if msg["type"] == "websocket.close":
            raise AssertionError(f"closed ({msg.get('code')}) before {type_!r}; saw {seen}")
        if msg.get("text"):
            data = app_module.json.loads(msg["text"])
            seen.append(data["type"])
            if data["type"] == type_:
                return data


def test_ws_typed_answer_gets_spoken_reply_and_latency_is_stored(env):
    store, *_ = env
    with TestClient(app_module.app) as client, client.websocket_connect("/ws") as ws:
        cid = receive_until(ws, "session_started")["conversation_id"]
        ws.send_json({"type": "text", "text": "Wir sind Acme."})
        assert receive_until(ws, "stt_output") == {"type": "stt_output", "text": "Wir sind Acme.", "typed": True}
        receive_until(ws, "metrics")
        ws.send_json({"type": "stop"})
        assert receive_until(ws, "session_ended")["reconnect"] is False
    conv = store.get_conversation(cid)
    user = [m for m in conv["messages"] if m["role"] == "user"]
    assert user[0]["meta"] == {"typed": True}
    assert conv["metrics"] and conv["metrics"][0]["turn"] == 1 and conv["ended_at"]


def test_ws_push_to_talk_release_ends_the_turn_at_once(env):
    _store, settings, _claude, monkeypatch = env
    ptt = settings.model_copy(update={"push_to_talk": True})
    monkeypatch.setattr(app_module, "load_settings", lambda: ptt)
    stt = FakeSTT(["Wir sind Acme."], chunks_per_turn=1000)   # never ends a turn on its own
    monkeypatch.setattr(assemblyai_stt, "AssemblyAISTT", lambda **kw: stt)
    with TestClient(app_module.app) as client, client.websocket_connect("/ws") as ws:
        assert receive_until(ws, "session_started")["push_to_talk"] is True
        ws.send_bytes(b"\x00\x00" * 800)
        ws.send_json({"type": "end_turn"})                           # button released
        assert receive_until(ws, "stt_output")["text"] == "Wir sind Acme."
        assert stt.received == 1                                      # the frame arrived before the endpoint
        ws.send_json({"type": "stop"})
        receive_until(ws, "session_ended")


def test_ws_lost_stt_connection_asks_browser_to_reconnect(env):
    _store, _settings, _claude, monkeypatch = env
    monkeypatch.setattr(assemblyai_stt, "AssemblyAISTT", lambda **kw: FailingSTT([]))
    with TestClient(app_module.app) as client, client.websocket_connect("/ws") as ws:
        receive_until(ws, "session_started")
        ws.send_bytes(b"\x00\x00" * 800)
        err = receive_until(ws, "error")
        assert err["recoverable"] and err["source"] == "stt"
        assert receive_until(ws, "session_ended")["reconnect"] is True
        closing = ws.receive()
        while closing["type"] != "websocket.close":
            closing = ws.receive()
        assert closing["code"] == app_module.CLOSE_RECONNECT


def test_ws_resume_waits_while_the_conversation_is_still_open(env):
    store, settings, *_ = env
    cid = store.create_conversation(settings.model_dump())
    env[3].setattr(app_module, "RESUME_WAIT_S", 0.1)
    app_module.SESSIONS[cid] = asyncio.Event()          # an earlier session that never finishes
    try:
        with TestClient(app_module.app) as client, client.websocket_connect(f"/ws?resume={cid}") as ws:
            assert "anderen Fenster" in receive_until(ws, "error")["message"]
    finally:
        app_module.SESSIONS.pop(cid, None)


def test_rest_edit_and_report(env):
    store, settings, _claude, _monkeypatch = env
    cid = store.create_conversation(settings.model_dump())
    store.add_message(cid, "user", "Wir bauen eine Buchhaltungsgrafe.")
    store.add_message(cid, "agent", "Wie groß ist das Team?", {"turn": 1})
    store.save_profile(cid, PROFILE, source="auto_extraction")
    mid, agent_mid = (m["id"] for m in store.get_conversation(cid)["messages"])
    with TestClient(app_module.app) as client:
        edited = client.put(f"/api/conversations/{cid}/messages/{mid}", json={"content": "Buchhaltungssoftware."})
        assert edited.status_code == 200
        assert client.put(f"/api/conversations/{cid}/messages/{mid + 99}", json={"content": "x"}).status_code == 404
        assert client.put(f"/api/conversations/{cid}/messages/{agent_mid}", json={"content": "x"}).status_code == 404
        assert client.put(f"/api/conversations/{cid}/profile", json={**PROFILE, "team": "3 Gründer"}).status_code == 200
        conv = store.get_conversation(cid)
        assert conv["profile"]["team"] == "3 Gründer" and conv["profile_source"] == "edited"


        page = client.get(f"/report/{cid}")
        assert page.status_code == 200 and "Drucken / als PDF speichern" in page.text
        assert "Buchhaltungssoftware." in page.text
        assert client.get(f"/api/conversations/{cid}/report.md").status_code == 404           # no Markdown export
        assert client.get("/report/nope").status_code == 404
        assert client.put(f"/api/conversations/{cid}/name", json={"name": "  Buchwerk  "}).status_code == 200
        assert client.get("/api/conversations").json()[0]["startup_name"] == "Buchwerk"
        assert "<h1>Buchwerk</h1>" in client.get(f"/report/{cid}").text
        assert client.put(f"/api/conversations/{cid}/name", json={"name": "   "}).status_code == 400
        assert client.put("/api/conversations/nope/name", json={"name": "X"}).status_code == 404
        assert client.get("/api/conversations?q=buchhaltungssoftware").json()[0]["id"] == cid


def test_settings_roundtrip_validation_and_corrupt_file(env, tmp_path):
    import config
    monkeypatch = env[3]
    monkeypatch.setattr(config, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(app_module, "load_settings", config.load_settings)
    with TestClient(app_module.app) as client:
        assert client.get("/api/settings").json()["settings"]["agent_name"] == AgentSettings().agent_name
        new = {**AgentSettings().model_dump(), "agent_name": "Mia", "push_to_talk": True, "voice_id": "v"}
        assert client.put("/api/settings", json=new).status_code == 200
        assert client.get("/api/settings").json()["settings"]["agent_name"] == "Mia"
        assert client.put("/api/settings", json={**new, "max_follow_ups": 9}).status_code == 422   # 0–3 only
        assert client.put("/api/settings", json={**new, "language": "fr"}).status_code == 422
    (tmp_path / "settings.json").write_text("{not json")
    assert config.load_settings() == AgentSettings()                    # corrupt file → defaults, no crash


def test_voices_proxy_filters_language_and_hides_the_key(env):
    monkeypatch = env[3]
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.params["language"] == "xx":
            return httpx.Response(500)
        return httpx.Response(200, json={"data": [{"id": "1", "name": "Clemens", "language": "de"},
                                                  {"id": "2", "name": "Ann", "language": "en"}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(app_module.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(Env, "cartesia_api_key", "secret")
    with TestClient(app_module.app) as client:
        voices = client.get("/api/voices?language=de").json()
        assert voices == [{"id": "1", "name": "Clemens", "description": ""}]
        assert seen[0].headers["X-API-Key"] == "secret" and "secret" not in str(voices)
        assert client.get("/api/voices?language=xx").status_code == 502
        monkeypatch.setattr(Env, "cartesia_api_key", "")
        assert client.get("/api/voices").json() == []                   # no key: empty list, no request


def test_conversation_fetch_and_delete(env):
    store, settings, *_ = env
    cid = store.create_conversation(settings.model_dump())
    with TestClient(app_module.app) as client:
        assert client.get(f"/api/conversations/{cid}").json()["id"] == cid
        assert client.delete(f"/api/conversations/{cid}").status_code == 200
        assert client.get(f"/api/conversations/{cid}").status_code == 404
        assert client.get("/static/app.js").headers["Cache-Control"] == "no-cache"   # browsers revalidate the UI


@pytest.mark.parametrize(("setup", "url", "expected"), [
    ("missing_keys", "/ws", "Fehlende API-Keys"),
    ("no_voice", "/ws", "Stimme"),
    (None, "/ws?resume=nope", "nicht gefunden"),
])
def test_ws_refuses_to_start_with_a_clear_message(env, setup, url, expected):
    monkeypatch = env[3]
    if setup == "missing_keys":
        monkeypatch.setattr(Env, "missing_keys", classmethod(lambda cls: ["CARTESIA_API_KEY"]))
    if setup == "no_voice":
        monkeypatch.setattr(app_module, "load_settings", lambda: AgentSettings(voice_id=""))
    with TestClient(app_module.app) as client, client.websocket_connect(url) as ws:
        assert expected in receive_until(ws, "error")["message"]


def test_missing_keys(monkeypatch):
    for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Env, "anthropic_api_key", "")
    monkeypatch.setattr(Env, "stt_provider", "assemblyai")
    monkeypatch.setattr(Env, "assemblyai_api_key", "a")
    monkeypatch.setattr(Env, "cartesia_api_key", "")
    assert Env.missing_keys() == ["ANTHROPIC_API_KEY", "CARTESIA_API_KEY"]
    monkeypatch.setenv("ANTHROPIC_PROFILE", "default")                 # `ant auth login` profile counts
    assert Env.missing_keys() == ["CARTESIA_API_KEY"]
    monkeypatch.setattr(Env, "stt_provider", "deepgram")               # only the chosen STT service's key
    monkeypatch.setattr(Env, "deepgram_api_key", "")
    assert Env.missing_keys() == ["DEEPGRAM_API_KEY", "CARTESIA_API_KEY"]
