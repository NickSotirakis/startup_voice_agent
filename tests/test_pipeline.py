import asyncio
import itertools
from types import SimpleNamespace

import pytest

from agent import INTERRUPTED_MARK, SAVE_PROFILE_TOOL, VoiceAgent
from config import AgentSettings, Env
from events import (
    AgentChunkEvent,
    AgentTurnEndEvent,
    ClientControlEvent,
    InterruptEvent,
    ProfileSavedEvent,
    ResearchEvent,
    SttOutputEvent,
    SttPartialEvent,
    TtsChunkEvent,
)
from prompts import format_dossier
from research import sources_from_content
from schemas import Dossier, StartupProfile, TopicState
from storage import Store
from stt import stt_stream
from tests.fakes import FakeClaude, FakeResearcher, FakeSTT, FakeTTS, reply, text_block, tool_use
from tracker import Tracker, merge_dossier
from tts import tts_stream
from utils import PhraseChunker

PROFILE = StartupProfile(
    startup_name="Acme", sector="B2B SaaS", stage="Seed", team="2 Gründer", product="KI für Steuer",
    traction="20 Kunden", market="DACH KMU", competition="Datev", funding_need="2 Mio",
    planned_round="Seed, Q1", next_step="Pitch Deck senden", summary="Kurz.", open_questions=[],
).model_dump()


def make_agent(tmp_path, client, researcher=None, **settings):
    store = Store(tmp_path / "t.db")
    cid = store.create_conversation({})
    s = AgentSettings(voice_id="v", **settings)
    agent = VoiceAgent(s, store, cid, client=client, tracker=Tracker(s, client),
                       researcher=researcher or FakeResearcher())
    return agent, store, cid


async def audio_source(n: int, gap: float = 0.01, extra: list | None = None):
    for i in range(n):
        await asyncio.sleep(gap)
        yield b"\x00\x00" * 800
        if extra and i in dict(extra):
            yield dict(extra)[i]


async def run(agent, stt, tts, src):
    return [e async for e in tts_stream(agent.agent_stream(stt_stream(src, stt)), tts, agent.cid)]


# --- unit tests ---------------------------------------------------------------

def test_chunker_splits_on_sentences_not_decimals():
    c = PhraseChunker()
    out = []
    for tok in ["Wir haben ", "3.5 Mio ", "Umsatz. ", "Und *Wachstum*", "!"]:
        out += c.push(tok)
    out += c.flush()
    assert out == ["Wir haben 3.5 Mio Umsatz.", "Und Wachstum!"]


def test_dossier_progress_is_monotonic():
    old = Dossier(topics=[TopicState(topic_id="team", status="geklärt", follow_ups=1, notes="2 Gründer")])
    new = Dossier(topics=[TopicState(topic_id="team", status="vage", follow_ups=0)])
    merged = merge_dossier(old, new)
    assert merged.topics[0].status == "geklärt"
    assert merged.topics[0].follow_ups == 1
    assert merged.topics[0].notes == "2 Gründer"


def test_prompt_stops_follow_ups_after_limit():
    s = AgentSettings()
    d = Dossier(topics=[TopicState(topic_id="traction", status="vage", follow_ups=1)])
    text = format_dossier(s, d)
    assert "NICHT erneut fragen" in text
    assert "nächste Thema: Team" in text


def test_profile_tool_schema_is_strict():
    schema = SAVE_PROFILE_TOOL["input_schema"]
    assert SAVE_PROFILE_TOOL["strict"] is True
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(StartupProfile.model_fields)


def test_web_search_sources_are_parsed_and_errors_skipped():
    content = [
        SimpleNamespace(type="server_tool_use", name="web_search", input={"query": "Acme GmbH"}),
        SimpleNamespace(type="web_search_tool_result", content=[
            SimpleNamespace(url="https://a.de", title="a.de"),
            SimpleNamespace(url="https://a.de", title="a.de"),          # duplicate
            SimpleNamespace(url="https://b.com", title=None)]),
        SimpleNamespace(type="web_search_tool_result", content=SimpleNamespace(error_code="max_uses_exceeded")),
    ]
    queries, sources = sources_from_content(content)
    assert queries == ["Acme GmbH"]
    assert [s.url for s in sources] == ["https://a.de", "https://b.com"]
    assert sources[1].title == "https://b.com"


# --- pipeline tests -------------------------------------------------------------

def calls_prompt(client) -> str:
    return client.stream_calls[0]["system"][-1]["text"]


async def test_full_conversation_with_tool_call(tmp_path):
    client = FakeClaude(script=[
        reply(text_block("Spannend. Wie groß ist Ihr Team?")),
        reply(text_block("Danke, ich fasse zusammen: Acme, Seed, zwei Millionen."),
              tool_use("save_startup_profile", PROFILE)),
        reply(text_block("Darf nicht aufgerufen werden.")),
    ], parsed={"Dossier": Dossier(startup_name="Acme")})
    agent, store, cid = make_agent(tmp_path, client)
    stt, tts = FakeSTT(["Wir sind Acme.", "Zwei Gründer, wir suchen zwei Millionen."]), FakeTTS()

    events = await run(agent, stt, tts, audio_source(8, gap=0.05))

    assert any(isinstance(e, ProfileSavedEvent) for e in events)
    assert store.get_profile(cid)["startup_name"] == "Acme"
    assert {e.turn_id for e in events if isinstance(e, TtsChunkEvent)} == {0, 1, 2}  # greeting + 2 turns spoken
    roles = [m["role"] for m in store.get_conversation(cid)["messages"]]
    assert roles == ["agent", "user", "agent", "user", "agent"]          # no tool notice in the chat
    # when the tool call starts, a space releases the summary's last sentence held by the chunker,
    # and the fixed farewell is spoken right away – while the profile is still being written
    space = next(i for i, e in enumerate(events) if isinstance(e, AgentChunkEvent) and e.turn_id == 2 and e.text == " ")
    bye = next(i for i, e in enumerate(events) if isinstance(e, AgentChunkEvent) and e.text == agent.farewell + " ")
    assert space < bye < next(i for i, e in enumerate(events) if isinstance(e, ProfileSavedEvent))
    assert PhraseChunker().push("Seed, zwei Millionen. ") == ["Seed, zwei Millionen."]
    assert store.get_conversation(cid)["messages"][-1]["content"] == (
        "Danke, ich fasse zusammen: Acme, Seed, zwei Millionen. " + agent.farewell)
    assert not any(isinstance(e, AgentChunkEvent) and "aufgerufen" in e.text for e in events)   # no 2nd model call
    assert agent.farewell in calls_prompt(client)                       # the model knows not to say goodbye itself

    calls = client.stream_calls
    # frozen system prompt + fixed tool list on every request (preserved thinking, caching)
    assert all(c["system"] == calls[0]["system"] and c["tools"] == calls[0]["tools"] for c in calls)
    assert calls[0]["system"][-1]["cache_control"] == {"type": "ephemeral"}     # fixed cache entry for the prefix
    # the cache was pre-warmed with exactly that prefix (and no output)
    warm = client.create_calls[0]
    assert warm["max_tokens"] == 0 and warm["system"] == calls[0]["system"] and warm["tools"] == calls[0]["tools"]
    # history is append-only: each request extends the previous one
    for prev, cur in itertools.pairwise(calls):
        assert cur["messages"][:len(prev["messages"])] == prev["messages"]
    # the interview state arrives as a mid-conversation system message after the user turn
    first = calls[0]["messages"]
    assert first[0]["role"] == "user" and first[1]["role"] == "system" and "Gesprächsstand" in first[1]["content"]
    # the history answers the tool_use and ends with the farewell as the assistant's reply
    assert len(calls) == 2
    assert agent.messages[-2]["content"][0]["tool_use_id"] == "t1"
    assert agent.messages[-1] == {"role": "assistant", "content": agent.farewell}
    assert calls[0]["output_config"]["effort"] == Env.llm_effort and calls[0]["fallbacks"] == "default"


async def test_barge_in_cancels_turn_and_keeps_partial_in_history(tmp_path):
    client = FakeClaude(script=[reply(text_block(" ".join(["wort"] * 40) + "."))], delay=0.02,
                        parsed={"Dossier": Dossier()})
    agent, _store, cid = make_agent(tmp_path, client)
    stt, tts = FakeSTT(["Hallo."], chunks_per_turn=1), FakeTTS()
    src = audio_source(30, gap=0.01, extra=[(10, ClientControlEvent(action="interrupt"))])

    events = await run(agent, stt, tts, src)

    assert any(isinstance(e, InterruptEvent) and e.turn_id == 1 for e in events)
    end = next(e for e in events if isinstance(e, AgentTurnEndEvent) and e.turn_id == 1)
    assert end.interrupted and 0 < len(end.text.split()) < 40
    assert agent.messages[-1] == {"role": "assistant", "content": end.text + INTERRUPTED_MARK}
    assert agent.messages[0]["role"] == "user"
    assert f"{cid}-1" in tts.cancelled


async def test_background_research_and_agent_web_search(tmp_path):
    search_blocks = [
        text_block("Moment, ich schaue kurz nach."),
        SimpleNamespace(type="server_tool_use", name="web_search", input={"query": "Foo GmbH"}),
        SimpleNamespace(type="web_search_tool_result", content=[SimpleNamespace(url="https://foo.de", title="Foo")]),
        text_block("Foo GmbH ist ein Wettbewerber. Was unterscheidet Sie?"),
    ]
    client = FakeClaude(script=[reply(text_block("Spannend. Wer ist im Team?")), reply(*search_blocks)],
                        parsed={"Dossier": Dossier(startup_name="Acme", sector="Fintech")})
    researcher = FakeResearcher()
    agent, store, cid = make_agent(tmp_path, client, researcher)
    stt = FakeSTT(["Wir sind Acme, ein Fintech.", "Unser Wettbewerber ist Foo GmbH."], chunks_per_turn=3)
    tts = FakeTTS()

    events = await run(agent, stt, tts, audio_source(10, gap=0.05))

    assert researcher.queries == [("Acme Startup Fintech", "background")]   # once, after the name was known
    done = [e for e in events if isinstance(e, ResearchEvent) and e.status == "done"]
    assert {e.result["kind"] for e in done} == {"background", "agent"}
    assert any(s["url"] == "https://foo.de" for e in done for s in e.result["sources"])
    # the background result reached Claude in the state message of the next turn
    second = client.stream_calls[1]["messages"]
    assert second[-1]["role"] == "system" and "Wettbewerber ist Foo GmbH" in second[-1]["content"]
    assert len(store.get_conversation(cid)["research"]) == 2
    # the bridging sentence was spoken, and both text blocks were joined with a space
    assert any("schaue kurz nach." in t for _, t in tts.sent)
    turn2 = next(e for e in events if isinstance(e, AgentTurnEndEvent) and e.turn_id == 2)
    assert "nach. Foo GmbH" in turn2.text


async def test_finalize_extracts_profile_when_agent_did_not_save(tmp_path):
    client = FakeClaude(script=[reply(text_block("Wie groß ist das Team?"))],
                        parsed={"Dossier": Dossier(), "StartupProfile": StartupProfile(**PROFILE)})
    agent, store, cid = make_agent(tmp_path, client)
    await run(agent, FakeSTT(["Wir sind Acme."]), FakeTTS(), audio_source(4, gap=0.05))
    profile = await agent.finalize()
    assert profile["startup_name"] == "Acme" and agent.profile_source == "auto_extraction"
    assert store.get_conversation(cid)["ended_at"]


def test_example_startups_match_schema():
    import json
    from pathlib import Path
    data = json.loads((Path(__file__).parent.parent / "examples" / "startups.json").read_text())
    topics = {t.id for t in AgentSettings().question_catalog}
    for s in data["startups"]:
        StartupProfile(**s["expected_profile"])
        assert set(s["answers"]) == topics, s["id"]


async def test_rapid_user_messages_keep_system_messages_valid(tmp_path):
    # Three founder messages in a row, each superseding the previous answer
    # before Claude said anything, then one answer that completes.
    client = FakeClaude(script=[reply(text_block("Antwort eins.")), reply(text_block("Antwort zwei.")),
                                reply(text_block("Antwort drei.")), reply(text_block("Wie groß ist das Team?"))],
                        delay=0.3, parsed={"Dossier": Dossier(startup_name="Acme")})
    agent, _store, _cid = make_agent(tmp_path, client)
    stt = FakeSTT(["Wir sind Acme.", "Ein Fintech.", "Aus Berlin.", "Zu dritt."], chunks_per_turn=1)
    src = audio_source(4, gap=0.05)

    async def then_wait():
        async for chunk in src:
            yield chunk
        await asyncio.sleep(1.0)        # let the last answer finish

    await run(agent, stt, FakeTTS(), then_wait())

    assert len(client.stream_calls) == 4   # every request passed the system-position check
    users = [m["content"] for m in client.stream_calls[-1]["messages"] if m["role"] == "user"]
    assert users == ["Wir sind Acme.", "Ein Fintech.", "Aus Berlin.", "Zu dritt."]
    assert agent.messages[-1]["role"] == "assistant"


async def test_finalize_stores_full_final_state(tmp_path):
    # The session ends before the tracker saw the last turn: finalize brings the
    # dossier up to date and extracts the result, and the history shows both.
    client = FakeClaude(parsed={"Dossier": Dossier(startup_name="Acme", topics=[
        TopicState(topic_id="team", status="geklärt", notes="2 Gründer")]),
        "StartupProfile": StartupProfile(**PROFILE)})
    agent, store, cid = make_agent(tmp_path, client)
    agent._record("user", "Wir sind Acme, zwei Gründer.")
    await agent.finalize()

    conv = store.get_conversation(cid)
    assert conv["dossier"]["topics"][0]["status"] == "geklärt"
    assert conv["profile"]["startup_name"] == "Acme" and conv["profile_source"] == "auto_extraction"
    assert conv["ended_at"]
    listed = store.list_conversations()[0]
    assert listed["topics_done"] == 1 and listed["has_profile"]


async def test_resume_continues_stored_conversation(tmp_path):
    # Session 1: one exchange, then the founder stops.
    client = FakeClaude(script=[reply(text_block("Wie groß ist Ihr Team?"))], parsed={
        "Dossier": Dossier(startup_name="Acme", topics=[TopicState(topic_id="product", status="geklärt")]),
        "StartupProfile": StartupProfile(**PROFILE)})
    agent, store, cid = make_agent(tmp_path, client)
    await run(agent, FakeSTT(["Wir sind Acme, KI für Steuern."]), FakeTTS(), audio_source(4, gap=0.05))
    await agent.finalize()
    # Corrected by hand in the history (misheard name): result and status follow at once.
    assert store.set_startup_name(cid, "Akme Tax") and not store.set_startup_name("nope", "x")
    conv = store.get_conversation(cid)
    assert conv["profile"]["startup_name"] == conv["dossier"]["startup_name"] == "Akme Tax"

    # Session 2: resume. Claude opens without a user message, then the talk goes on.
    client2 = FakeClaude(script=[reply(text_block("Schön, dass Sie wieder da sind. Wie groß ist Ihr Team?")),
                                 reply(text_block("Danke. Wie viel Umsatz machen Sie?"))],
                         parsed={"Dossier": Dossier(startup_name="Acme"), "StartupProfile": StartupProfile(**PROFILE)})
    conv = store.get_conversation(cid)
    s = AgentSettings(**conv["settings"])
    agent2 = VoiceAgent(s, store, cid, client=client2, tracker=Tracker(s, client2), researcher=FakeResearcher(),
                        resume=conv)
    assert store.get_conversation(cid)["ended_at"] is None          # reopened while it runs
    tts = FakeTTS()
    events = await run(agent2, FakeSTT(["Wir sind zu zweit."]), tts, audio_source(6, gap=0.05))
    await agent2.finalize()

    first = client2.stream_calls[0]["messages"]
    # greeting skipped; the stored history ends with the agent, so a user event marker precedes the system note
    assert [m["role"] for m in first] == ["user", "assistant", "user", "system"]
    assert first[0]["content"] == "Wir sind Acme, KI für Steuern."
    assert "fortgesetzt" in first[-1]["content"] and "Gesprächsstand" in first[-1]["content"]
    # no scripted greeting; turn numbers continue after session 1 (greeting 0, answer 1)
    assert {e.turn_id for e in events if isinstance(e, TtsChunkEvent)} == {2, 3}
    assert agent2.dossier.topics[0].status == "geklärt"             # dossier restored, still monotonic

    conv = store.get_conversation(cid)
    assert [m["role"] for m in conv["messages"]] == ["agent", "user", "agent", "note", "agent", "user", "agent"]
    assert conv["ended_at"] and conv["profile_source"] == "auto_extraction"
    assert store.list_conversations()[0]["n_messages"] == 6
    # tracker and extraction still heard "Acme" in the transcript; the correction wins
    assert conv["dossier"]["startup_name"] == conv["profile"]["startup_name"] == "Akme Tax"
    assert store.list_conversations()[0]["startup_name"] == "Akme Tax"


def test_dossier_keeps_topics_missing_from_update():
    old = Dossier(topics=[TopicState(topic_id="team", status="geklärt", notes="2 Gründer")])
    merged = merge_dossier(old, Dossier(topics=[TopicState(topic_id="product", status="vage")]))
    assert {t.topic_id: t.status for t in merged.topics} == {"product": "vage", "team": "geklärt"}


def test_placeholder_name_is_listed_as_unnamed(tmp_path):
    store = Store(tmp_path / "t.db")
    cid = store.create_conversation({})
    store.save_profile(cid, {**PROFILE, "startup_name": "Nicht besprochen"}, source="auto_extraction")
    assert store.list_conversations()[0]["startup_name"] is None
    store.save_dossier(cid, Dossier(startup_name="Acme").model_dump())   # fall back to the dossier's name
    assert store.list_conversations()[0]["startup_name"] == "Acme"


# --- latency, editing, search, report ----------------------------------------------

def test_metrics_edits_and_search(tmp_path):
    store = Store(tmp_path / "t.db")
    cid = store.create_conversation(AgentSettings().model_dump())
    store.add_message(cid, "user", "Wir bauen eine Buchhaltungsgrafe für Handwerker.")
    store.add_message(cid, "agent", "Wie groß ist das Team?", {"turn": 1})
    store.add_metric(cid, {"turn": 1, "llm_ms": 800, "audio_ms": 1100})
    store.add_metric(cid, {"turn": 2, "llm_ms": 900, "audio_ms": 1300})
    store.save_profile(cid, {**PROFILE, "sector": "Fintech"}, source="agent")
    conv = store.get_conversation(cid)
    assert [m["audio_ms"] for m in conv["metrics"]] == [1100, 1300]

    mid = conv["messages"][0]["id"]
    assert store.edit_message(cid, mid, "Wir bauen eine Buchhaltungssoftware für Handwerker.")
    assert store.edit_message(cid, mid, "Wir bauen Buchhaltungssoftware fürs Handwerk.")
    meta = store.get_conversation(cid)["messages"][0]["meta"]
    # the first version is kept
    assert meta["edited"] and meta["original"] == "Wir bauen eine Buchhaltungsgrafe für Handwerker."
    assert not store.edit_message(cid, 9999, "x")
    agent_mid = store.get_conversation(cid)["messages"][1]["id"]
    assert not store.edit_message(cid, agent_mid, "Etwas anderes.")             # the agent's words stay as said
    assert store.get_conversation(cid)["messages"][1]["content"] == "Wie groß ist das Team?"

    assert len(store.list_conversations("HANDWERK")) == 1        # case-insensitive, transcript
    assert len(store.list_conversations("datev")) == 1           # result (competition field)
    assert len(store.list_conversations("FÜRS")) == 1            # non-ASCII case folding
    assert store.list_conversations("Quantencomputer") == []
    assert store.list_conversations()[0]["sector"] == "Fintech"


def test_report_html(tmp_path):
    import report
    store = Store(tmp_path / "t.db")
    cid = store.create_conversation(AgentSettings().model_dump())
    store.add_message(cid, "agent", "Hallo!", {"turn": 0})
    store.add_message(cid, "user", "<script>alert(1)</script> Wir sind Acme.")
    store.save_profile(cid, PROFILE, source="agent")
    dossier = Dossier(topics=[TopicState(topic_id="team", status="geklärt", notes="2 Gründer")])
    store.save_dossier(cid, dossier.model_dump())
    store.save_research(cid, [{"query": "Acme", "summary": "Nichts.", "kind": "background",
                               "sources": [{"title": "ok", "url": "https://acme.de"},
                                           {"title": "bad", "url": "javascript:alert(1)"}]}])
    store.add_metric(cid, {"turn": 1, "llm_ms": 700, "audio_ms": 1000})
    store.end_conversation(cid)
    conv = store.get_conversation(cid)

    page = report.to_html(conv)
    for part in ("<h1>Acme</h1>", "<h2>Ergebnis</h2>", "<dt>Team</dt><dd>2 Gründer</dd>",
                 "Team (geklärt)", "Median 1000 ms", "<b>Gründer</b>"):
        assert part in page, part
    assert "<script>alert" not in page and "&lt;script&gt;" in page      # transcript is escaped
    assert "javascript:" not in page                                      # only http(s) links
    assert 'href="https://acme.de"' in page


async def test_typed_answer_enters_pipeline_like_speech(tmp_path):
    from events import SttOutputEvent
    client = FakeClaude(script=[reply(text_block("Danke. Wie groß ist das Team?"))], parsed={"Dossier": Dossier()})
    agent, store, cid = make_agent(tmp_path, client)
    src = audio_source(4, gap=0.05, extra=[(0, SttOutputEvent(transcript="Wir sind Acme.", typed=True))])
    events = await run(agent, FakeSTT([]), FakeTTS(), src)
    assert any(isinstance(e, AgentTurnEndEvent) and e.turn_id == 1 and e.text for e in events)
    user = [m for m in store.get_conversation(cid)["messages"] if m["role"] == "user"]
    assert user[0]["content"] == "Wir sind Acme." and user[0]["meta"] == {"typed": True}
    assert client.stream_calls[0]["messages"][0]["content"] == "Wir sind Acme."


async def test_automatic_reconnect_resumes_with_its_own_note(tmp_path):
    from agent import RECONNECT_MARK
    client = FakeClaude(script=[reply(text_block("Wie groß ist das Team?"))], parsed={"Dossier": Dossier()})
    agent, store, cid = make_agent(tmp_path, client)
    await run(agent, FakeSTT(["Wir sind Acme."]), FakeTTS(), audio_source(4, gap=0.05))

    client2 = FakeClaude(script=[reply(text_block("Die Verbindung war kurz weg. Wie groß ist das Team?"))],
                         parsed={"Dossier": Dossier()})
    conv = store.get_conversation(cid)
    s = AgentSettings(**conv["settings"])
    agent2 = VoiceAgent(s, store, cid, client=client2, tracker=Tracker(s, client2), researcher=FakeResearcher(),
                        resume=conv, reconnect=True)
    await run(agent2, FakeSTT([]), FakeTTS(), audio_source(3, gap=0.05))
    first = client2.stream_calls[0]["messages"]
    assert first[-2]["content"] == RECONNECT_MARK and "Verbindung war kurz unterbrochen" in first[-1]["content"]
    notes = [m["content"] for m in store.get_conversation(cid)["messages"] if m["role"] == "note"]
    assert notes == ["Verbindung wiederhergestellt"]


async def test_tts_turn_continues_in_a_new_context_after_a_pause(monkeypatch):
    # Cartesia drops text sent to a context that was idle for ~5 s (e.g. while
    # the profile tool call is generated), so a long pause opens a new context.
    import tts as tts_module
    from events import AgentChunkEvent, AgentTurnEndEvent, AgentTurnStartEvent, InterruptEvent, TtsDoneEvent
    monkeypatch.setattr(tts_module, "CONTEXT_IDLE_S", 0.05)

    async def turn(interrupt: bool):
        yield AgentTurnStartEvent(turn_id=1)
        yield AgentChunkEvent(turn_id=1, text="Das ist alles soweit klar. ")
        await asyncio.sleep(0.1)                                    # the tool call
        yield AgentChunkEvent(turn_id=1, text="Vielen Dank für das Gespräch. ")
        await asyncio.sleep(0.02)
        if interrupt:
            yield InterruptEvent(turn_id=1)
        yield AgentTurnEndEvent(turn_id=1, text="…", interrupted=interrupt)

    fake = FakeTTS()
    events = [e async for e in tts_module.tts_stream(turn(False), fake, "s")]
    (first, _), (second, _) = fake.sent
    assert first == "s-1" and second.startswith("s-1-")             # a fresh context for the goodbye
    assert [e.audio for e in events if isinstance(e, TtsChunkEvent)] == [b"Das ist alles soweit klar.",
                                                                        b"Vielen Dank f\xc3\xbcr das Gespr\xc3\xa4ch."]
    assert sum(isinstance(e, TtsDoneEvent) for e in events) == 1

    fake = FakeTTS()
    [e async for e in tts_module.tts_stream(turn(True), fake, "s")]
    assert set(fake.cancelled) == {c for c, _ in fake.sent} and len(fake.cancelled) == 2   # barge-in stops both


async def test_cartesia_error_is_not_mistaken_for_done():
    # Cartesia marks errors "done": true as well; they must surface as errors.
    import json as _json

    from cartesia_tts import CartesiaTTS

    class FakeWS:
        async def __aiter__(self):
            yield _json.dumps({"type": "error", "context_id": "s-1", "done": True, "title": "context_id is invalid"})

    tts = CartesiaTTS(voice_id="v", api_key="k")
    tts._ws = FakeWS()
    events = tts.receive_events()
    assert await events.__anext__() == ("error", "s-1", "context_id is invalid")
    await events.aclose()


class ScriptedSTT(FakeSTT):
    """STT whose events the test pushes itself; ForceEndpoint answers with ``on_force``."""

    def __init__(self, on_force=None):
        super().__init__([])
        self.on_force = on_force

    async def send_audio(self, chunk):
        self.received += 1

    async def force_endpoint(self):
        if self.on_force:
            await self.queue.put(self.on_force)


async def _ptt_run(stt, script, push_to_talk=True):
    """Feed audio/controls; ``script`` items are (delay, event to emit from the STT or a client item)."""
    from stt import stt_stream

    async def source():
        for delay, item in script:
            await asyncio.sleep(delay)
            if isinstance(item, (SttOutputEvent, SttPartialEvent)):
                await stt.queue.put(item)
            else:
                yield item
        await asyncio.sleep(0.15)

    return [e async for e in stt_stream(source(), stt, push_to_talk=push_to_talk)]


async def test_push_to_talk_turn_ends_only_on_release(monkeypatch):
    import stt as stt_module
    monkeypatch.setattr(stt_module, "RELEASE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(stt_module, "RELEASE_GRACE_S", 0.05)
    release = ClientControlEvent(action="end_turn")
    held = [(0, b"\x00\x00"), (0.01, SttPartialEvent("Wir sind")), (0.01, SttOutputEvent("Wir sind Acme.")),
            (0.05, SttPartialEvent("Wir suchen"))]                     # a pause: AssemblyAI ended a piece

    # Pause while held: no turn yet; on release the forced final completes it → one turn.
    events = await _ptt_run(ScriptedSTT(on_force=SttOutputEvent("Wir suchen Geld.")), held + [(0.01, release)])
    assert [e.transcript for e in events if isinstance(e, SttOutputEvent)] == ["Wir sind Acme. Wir suchen Geld."]
    assert [e.transcript for e in events if isinstance(e, SttPartialEvent)][-1] == "Wir sind Acme. Wir suchen"

    # No final after the release (e.g. lost): the latest partial is used after the timeout.
    events = await _ptt_run(ScriptedSTT(), held + [(0.01, release)])
    assert [e.transcript for e in events if isinstance(e, SttOutputEvent)] == ["Wir sind Acme. Wir suchen"]

    # Words said just before the release, never seen as a partial: their final arrives after the
    # release and still belongs to this turn, not the next one.
    late = [(0, b"\x00\x00"), (0.01, SttOutputEvent("Hallo.")), (0.01, release)]
    events = await _ptt_run(ScriptedSTT(on_force=SttOutputEvent("Kurz noch.")), late)
    assert [e.transcript for e in events if isinstance(e, SttOutputEvent)] == ["Hallo. Kurz noch."]

    # Without push-to-talk every piece AssemblyAI finalizes is a turn, as before.
    events = await _ptt_run(ScriptedSTT(), held, push_to_talk=False)
    assert [e.transcript for e in events if isinstance(e, SttOutputEvent)] == ["Wir sind Acme."]


@pytest.mark.parametrize("failure", ["refusal", "api_error"])
async def test_failed_turn_keeps_the_conversation_going(tmp_path, failure):
    import anthropic
    import httpx2

    from events import ErrorEvent
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    bad = (reply(stop_reason="refusal") if failure == "refusal"
           else anthropic.RateLimitError("busy", response=httpx2.Response(429, request=request), body=None))
    client = FakeClaude(script=[bad, reply(text_block("Wie groß ist Ihr Team?"))], parsed={"Dossier": Dossier()})
    agent, _store, _cid = make_agent(tmp_path, client)
    events = await run(agent, FakeSTT(["Wir sind Acme.", "Hallo?"]), FakeTTS(), audio_source(6, gap=0.08))

    errors = [e.message for e in events if isinstance(e, ErrorEvent)]
    if failure == "refusal":
        assert errors == ["Anfrage vom Modell abgelehnt."]
    else:
        assert len(errors) == 1 and "ausgelastet" in errors[0]
    # the next turn works, with a valid history (no dangling system/assistant message from the failed one)
    second = client.stream_calls[1]["messages"]
    assert [m["role"] for m in second if m["role"] != "system"] == ["user", "user"]
    assert agent.messages[-1] == {"role": "assistant", "content": [text_block("Wie groß ist Ihr Team?")]}


async def test_pause_turn_continues_the_same_answer(tmp_path):
    # The server-side search loop hit its limit: the answer continues in a second request.
    client = FakeClaude(script=[reply(text_block("Ich schaue kurz nach."), stop_reason="pause_turn"),
                                reply(text_block("Foo ist ein Wettbewerber aus Berlin."))],
                        parsed={"Dossier": Dossier()})
    agent, store, cid = make_agent(tmp_path, client)
    await run(agent, FakeSTT(["Unser Wettbewerber ist Foo."]), FakeTTS(), audio_source(4, gap=0.05))
    assert len(client.stream_calls) == 2
    assert client.stream_calls[1]["messages"][-1]["role"] == "assistant"          # continued, not restarted
    said = store.get_conversation(cid)["messages"][-1]["content"]
    assert said == "Ich schaue kurz nach. Foo ist ein Wettbewerber aus Berlin."
