"""The network clients without the network: AssemblyAI and Cartesia protocol
handling against a fake websocket, the LLM helpers, and web research against
a scripted Claude."""

import base64
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import anthropic
import httpx2
import pytest
import websockets

import assemblyai_stt
import cartesia_tts
import deepgram_stt
from assemblyai_stt import AssemblyAISTT
from cartesia_tts import CartesiaTTS
from config import Env
from deepgram_stt import DeepgramSTT
from events import ErrorEvent
from llm import FALLBACK_BETA, friendly_llm_error, request_kwargs, text_of
from research import ResearchResult, WebResearcher, sources_from_content


class FakeWS:
    """A websocket that replays ``incoming`` (dicts are sent as JSON) and
    records what the client sends. ``fail_send`` makes the first send fail."""

    def __init__(self, incoming=(), drop=False, fail_send=False):
        self.incoming = [json.dumps(m) if isinstance(m, dict) else m for m in incoming]
        self.drop, self.fail_send = drop, fail_send
        self.sent: list = []
        self.closed = False

    def __aiter__(self):
        return self._messages()

    async def _messages(self):
        for raw in self.incoming:
            yield raw
        if self.drop:
            raise websockets.ConnectionClosed(None, None)

    async def send(self, data):
        if self.fail_send:
            self.fail_send = False
            raise websockets.ConnectionClosed(None, None)
        self.sent.append(data)

    async def wait_closed(self):
        pass

    async def close(self):
        self.closed = True


def said(events):
    """(kind, text) of STT events – they also carry a timestamp."""
    return [(type(e).__name__, e.transcript) for e in events]


def turn(text, order, end=False):
    return {"type": "Turn", "transcript": text, "turn_order": order, "end_of_turn": end}


# --- AssemblyAI ---------------------------------------------------------------

def connected_stt(ws) -> AssemblyAISTT:
    stt = AssemblyAISTT(api_key="k")
    stt._ws = ws
    stt._connected.set()
    return stt


async def test_assemblyai_connect_sends_turn_detection_settings(monkeypatch):
    seen = {}

    async def connect(url, **kw):
        seen["url"], seen["kw"] = url, kw
        return FakeWS()

    monkeypatch.setattr(assemblyai_stt.websockets, "connect", connect)
    await AssemblyAISTT(sample_rate=16000, api_key="secret").connect()
    params = parse_qs(urlparse(seen["url"]).query)
    assert params["sample_rate"] == ["16000"] and params["encoding"] == ["pcm_s16le"]
    assert params["min_turn_silence"] == [str(Env.stt_min_silence_ms)]
    assert params["max_turn_silence"] == [str(Env.stt_max_silence_ms)]
    assert seen["kw"]["additional_headers"] == {"Authorization": "secret"}   # key in a header, not the URL


async def test_assemblyai_turns_partials_and_duplicates():
    ws = FakeWS([turn("Wir", 0), turn("Wir sind Acme", 0),
                 turn("wir sind acme", 0, end=True), turn("Wir sind Acme.", 0, end=True),  # raw, then formatted
                 turn("", 1, end=True),                                                    # silence-only turn
                 {"type": "Termination"}, turn("nach dem Ende", 2, end=True)])
    events = [e async for e in connected_stt(ws).receive_events()]
    assert said(events) == [("SttPartialEvent", "Wir"), ("SttPartialEvent", "Wir sind Acme"),
                            ("SttOutputEvent", "wir sind acme")]


@pytest.mark.parametrize("ws", [FakeWS([{"error": "bad audio"}]), FakeWS([turn("Hal", 0)], drop=True)],
                         ids=["error message", "connection dropped"])
async def test_assemblyai_failure_asks_for_a_reconnect(ws):
    events = [e async for e in connected_stt(ws).receive_events()]
    assert isinstance(events[-1], ErrorEvent) and events[-1].recoverable and events[-1].source == "stt"


async def test_assemblyai_close_is_quiet_and_final():
    ws = FakeWS([turn("Hal", 0)], drop=True)
    stt = connected_stt(ws)
    await stt.send_audio(b"\x01\x02")
    await stt.force_endpoint()
    await stt.close()
    await stt.close()                                    # idempotent
    await stt.send_audio(b"\x03\x04")                    # ignored after close
    assert ws.sent == [b"\x01\x02", '{"type": "ForceEndpoint"}', '{"type": "Terminate"}'] and ws.closed
    assert said([e async for e in stt.receive_events()]) == [("SttPartialEvent", "Hal")]  # own close: no error


# --- Deepgram Flux ------------------------------------------------------------

def flux(event, text, index=0):
    return {"type": "TurnInfo", "event": event, "transcript": text, "turn_index": index}


async def test_deepgram_connect_params(monkeypatch):
    seen = {}

    async def connect(url, **kw):
        seen["url"], seen["kw"] = url, kw
        return FakeWS()

    monkeypatch.setattr(deepgram_stt.websockets, "connect", connect)
    await DeepgramSTT(language="de", api_key="secret").connect()
    params = parse_qs(urlparse(seen["url"]).query)
    assert seen["url"].startswith("wss://api.deepgram.com/v2/listen?")
    assert params["model"] == [Env.deepgram_model] and params["language_hint"] == ["de"]
    assert params["encoding"] == ["linear16"] and params["sample_rate"] == ["16000"]
    assert params["eot_threshold"] == [str(Env.deepgram_eot_threshold)]
    assert seen["kw"]["additional_headers"] == {"Authorization": "Token secret"}

    monkeypatch.setattr(Env, "deepgram_model", "flux-general-en")    # rejects language_hint
    await DeepgramSTT(language="en", api_key="k").connect()
    assert "language_hint" not in parse_qs(urlparse(seen["url"]).query)


async def test_deepgram_turns_partials_and_duplicates():
    ws = FakeWS([{"type": "Connected"}, flux("Update", ""), flux("StartOfTurn", "Wir"),
                 flux("Update", "Wir sind Acme"), flux("EagerEndOfTurn", "Wir sind Acme."),
                 flux("EndOfTurn", "Wir sind Acme."), flux("EndOfTurn", "Wir sind Acme."),     # duplicate
                 {"type": "Warning", "code": "FORCE_END_TURN_NO_ACTIVE_TURN"},
                 flux("EndOfTurn", "", 1), flux("EndOfTurn", "Zwei Gründer.", 2)])
    stt = DeepgramSTT(api_key="k")
    stt._ws = ws
    events = [e async for e in stt.receive_events()]
    assert said(events) == [("SttPartialEvent", "Wir"), ("SttPartialEvent", "Wir sind Acme"),
                            ("SttPartialEvent", "Wir sind Acme."), ("SttOutputEvent", "Wir sind Acme."),
                            ("SttOutputEvent", "Zwei Gründer.")]


@pytest.mark.parametrize("ws", [FakeWS([{"type": "Error", "code": "BAD"}]), FakeWS([flux("Update", "Hal")], drop=True)],
                         ids=["error message", "connection dropped"])
async def test_deepgram_failure_asks_for_a_reconnect(ws):
    stt = DeepgramSTT(api_key="k")
    stt._ws = ws
    events = [e async for e in stt.receive_events()]
    assert isinstance(events[-1], ErrorEvent) and events[-1].recoverable and events[-1].source == "stt"


async def test_deepgram_force_end_turn_and_close():
    ws = FakeWS()
    stt = DeepgramSTT(api_key="k")
    stt._ws = ws
    stt._connected.set()
    await stt.send_audio(b"\x01\x02")
    await stt.force_endpoint()
    await stt.close()
    await stt.close()
    await stt.send_audio(b"\x03\x04")
    assert ws.sent == [b"\x01\x02", '{"type": "ForceEndTurn"}', '{"type": "CloseStream"}'] and ws.closed


def test_make_stt_follows_the_provider(monkeypatch):
    from stt import make_stt
    monkeypatch.setattr(Env, "stt_provider", "deepgram")
    client = make_stt("en")
    assert isinstance(client, DeepgramSTT) and client.language == "en"
    monkeypatch.setattr(Env, "stt_provider", "assemblyai")
    assert isinstance(make_stt(), AssemblyAISTT)


# --- Cartesia -----------------------------------------------------------------

async def test_cartesia_messages(monkeypatch):
    ws = FakeWS()

    async def connect(url, **kw):
        assert kw["additional_headers"]["X-API-Key"] == "k"
        return ws

    monkeypatch.setattr(cartesia_tts.websockets, "connect", connect)
    tts = CartesiaTTS(voice_id="v1", language="de", api_key="k")
    await tts.send_text("s-1", "Hallo.")
    await tts.end_context("s-1")
    await tts.cancel("s-1")
    first, end, cancel = (json.loads(m) for m in ws.sent)
    assert first["transcript"] == "Hallo. " and first["continue"] is True    # continuations are concatenated
    assert first["max_buffer_delay_ms"] == Env.tts_max_buffer_delay_ms
    assert first["voice"] == {"id": "v1"} and first["language"] == "de" and first["context_id"] == "s-1"
    assert first["output_format"] == {"container": "raw", "encoding": "pcm_s16le", "sample_rate": Env.tts_sample_rate}
    assert end["transcript"] == "" and end["continue"] is False
    assert cancel == {"context_id": "s-1", "cancel": True}


async def test_cartesia_reconnects_once_when_the_idle_socket_was_closed(monkeypatch):
    sockets = [FakeWS(fail_send=True), FakeWS()]

    async def connect(url, **kw):
        return sockets.pop(0) if sockets else pytest.fail("connected more than twice")

    second = sockets[1]
    monkeypatch.setattr(cartesia_tts.websockets, "connect", connect)
    await CartesiaTTS(voice_id="v", api_key="k").send_text("s-1", "Hallo.")
    assert len(second.sent) == 1


async def test_cartesia_events():
    audio = b"\x00\x01" * 4
    tts = CartesiaTTS(voice_id="v", api_key="k")
    tts._ws = FakeWS([{"type": "chunk", "context_id": "a", "data": base64.b64encode(audio).decode()},
                      {"type": "flush_done", "context_id": "a", "done": False},
                      {"type": "done", "context_id": "a", "done": True}])
    events = tts.receive_events()
    assert await events.__anext__() == ("chunk", "a", audio)
    assert await events.__anext__() == ("done", "a", None)        # flush_done is not "done"
    await events.aclose()
    await tts.close()
    assert tts._ws.closed


# --- LLM helpers ----------------------------------------------------------------

# Anthropic's SDK builds its errors from httpx2 (its own HTTP library).
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(("exc", "expected"), [
    (anthropic.RateLimitError("busy", response=httpx2.Response(429, request=REQUEST), body=None), "ausgelastet"),
    (anthropic.APIConnectionError(request=REQUEST), "Keine Verbindung"),
    (anthropic.InternalServerError("x", response=httpx2.Response(500, request=REQUEST), body=None), "(500)"),
    (ValueError("boom"), "konnte nicht erzeugt werden"),
])
def test_friendly_llm_error(exc, expected):
    message = friendly_llm_error(exc)
    assert expected in message and "boom" not in message           # no raw exception text for the user


def test_request_kwargs_and_text_of():
    kw = request_kwargs("claude-sonnet-5-5", "low")
    assert kw["output_config"] == {"effort": "low"} and kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["cache_control"] == {"type": "ephemeral"} and kw["max_tokens"] > 0
    blocks = [SimpleNamespace(type="thinking", thinking="…"), SimpleNamespace(type="text", text=" Hallo "),
              SimpleNamespace(type="tool_use"), SimpleNamespace(type="text", text="Welt ")]
    assert text_of(blocks) == "Hallo Welt"


# --- web research ---------------------------------------------------------------

def search_blocks(query, *urls, error=False):
    results = (SimpleNamespace(error_code="max_uses_exceeded") if error
               else [SimpleNamespace(url=u, title=f"Titel {u[-1]}") for u in urls])
    return [SimpleNamespace(type="server_tool_use", name="web_search", input={"query": query}),
            SimpleNamespace(type="web_search_tool_result", content=results)]


class ScriptedClaude:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


def test_sources_from_content_dedupes_and_skips_errors():
    blocks = (search_blocks("acme", "https://a.de/1", "https://a.de/2") + search_blocks("acme gmbh", "https://a.de/1")
              + search_blocks("acme news", error=True))
    queries, sources = sources_from_content(blocks)
    assert queries == ["acme", "acme gmbh", "acme news"]
    assert [s.url for s in sources] == ["https://a.de/1", "https://a.de/2"]


async def test_research_continues_after_pause_turn():
    client = ScriptedClaude(
        SimpleNamespace(content=search_blocks("acme", "https://a.de/1"), stop_reason="pause_turn"),
        SimpleNamespace(content=[*search_blocks("acme", "https://a.de/2"),
                                 SimpleNamespace(type="text", text="Acme ...")], stop_reason="end_turn"))
    result = await WebResearcher(client, enabled=True).search("Acme Startup")
    assert isinstance(result, ResearchResult) and result.summary == "Acme ..."
    assert [s.url for s in result.sources] == ["https://a.de/1", "https://a.de/2"]     # from both steps
    assert client.calls[1]["messages"][-1]["role"] == "assistant"                       # continued, not restarted


async def test_research_without_text_or_when_declined():
    empty = ScriptedClaude(SimpleNamespace(content=[], stop_reason="end_turn"))
    assert (await WebResearcher(empty, enabled=True).search("x")).summary == "Keine relevanten Treffer gefunden."
    declined = ScriptedClaude(SimpleNamespace(content=[], stop_reason="refusal"))
    with pytest.raises(RuntimeError, match="declined"):
        await WebResearcher(declined, enabled=True).search("x")
    assert not WebResearcher(None).enabled                                             # no client, no research
