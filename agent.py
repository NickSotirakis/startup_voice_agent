"""Agent stage: STT events in → agent text events out (Claude via the Anthropic SDK).

Design and why:

* **Append-only history.** Claude Opus 5.5 binds its thinking blocks to the
  exact prefix (system prompt, tools, earlier messages) they were produced
  with. So: the system prompt is frozen, the tool list is fixed from the first
  request, assistant content is appended verbatim (incl. thinking blocks), and
  the live interview state is *appended* as a mid-conversation ``system``
  message instead of being edited into the system prompt. A side effect: every
  turn re-reads the previous ones from the prompt cache → lower TTFT.
* **Barge-in keeps the half-spoken answer.** On cancel, the text produced so
  far is appended as an assistant message marked "[vom Gründer unterbrochen]",
  otherwise the agent "forgets" what it said and repeats itself.
* **Tools:** ``save_startup_profile`` (client tool, strict schema, validated
  with Pydantic before it runs) and Claude's server-side ``web_search``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import ValidationError

from config import AgentSettings, Env
from events import (
    AgentChunkEvent,
    AgentTurnEndEvent,
    AgentTurnStartEvent,
    ClientControlEvent,
    DossierEvent,
    ErrorEvent,
    InterruptEvent,
    ProfileSavedEvent,
    ResearchEvent,
    SttOutputEvent,
    VoiceAgentEvent,
)
from llm import cached_system, friendly_llm_error, make_client, request_kwargs
from prompts import farewell, greeting, resume_note, state_message, system_prompt
from research import WEB_SEARCH_TOOL, ResearchResult, WebResearcher, sources_from_content
from schemas import NOT_DISCUSSED, Dossier, StartupProfile
from storage import Store
from tracker import Tracker
from utils import iter_queue, merge_async_iters

log = logging.getLogger(__name__)
INTERRUPTED_MARK = " [vom Gründer unterbrochen]"
RESUME_MARK = "[Gespräch nach einer Pause fortgesetzt]"
RECONNECT_MARK = "[Verbindung kurz unterbrochen, jetzt wieder da]"
MAX_STEPS = 5          # model calls per turn (tool round trips + pause_turn continuations)
MAX_JSON_RETRIES = 2


def strict_schema(model) -> dict:
    """Pydantic schema → strict tool schema (every field required, no extras)."""
    schema = model.model_json_schema()
    props = {k: {kk: vv for kk, vv in v.items() if kk not in ("title", "default")}
             for k, v in schema["properties"].items()}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


SAVE_PROFILE_TOOL: Any = {
    "name": "save_startup_profile",
    "description": "Speichert das strukturierte Ergebnis des Erstgesprächs. Erst am Ende aufrufen, wenn alle "
                   f"Themen geklärt sind oder der Gründer beenden möchte. Fehlendes als '{NOT_DISCUSSED}' angeben.",
    "input_schema": strict_schema(StartupProfile),
    "strict": True,
    # Stream the (long) tool input as it is generated; we validate it ourselves.
    "eager_input_streaming": True,
}


class VoiceAgent:
    def __init__(self, settings: AgentSettings, store: Store, conversation_id: str,
                 client: AsyncAnthropic | None = None, researcher: WebResearcher | None = None,
                 tracker: Tracker | None = None, resume: dict | None = None,
                 reconnect: bool = False):
        self.settings = settings
        self.store = store
        self.cid = conversation_id
        self.client = client or make_client()
        self.tracker = tracker or Tracker(settings, self.client)
        self.researcher = researcher or WebResearcher(self.client, settings.language)
        self.search_enabled = settings.web_research and self.researcher.enabled

        # Fixed for the whole conversation (see "append-only history" above).
        self.system = cached_system(system_prompt(settings, self.search_enabled))
        self.tools: list[Any] = [SAVE_PROFILE_TOOL] + ([WEB_SEARCH_TOOL] if self.search_enabled else [])
        self.kwargs = request_kwargs(Env.llm_model, Env.llm_effort)

        self.messages: list[Any] = []                # what Claude sees – append-only (SDK message dicts)
        self.turns: list[tuple[str, str]] = []       # plain transcript for tracker / extraction / UI
        self.dossier = Dossier()
        self.research: list[dict] = []
        self.profile: dict | None = None
        self.profile_source: str | None = None       # "agent" (tool call) | "auto_extraction"
        self._last_state: str | None = None

        self._out: asyncio.Queue = asyncio.Queue()
        self._turn_id = 0
        self._turn_task: asyncio.Task | None = None
        self._tracker_task: asyncio.Task | None = None
        self._tracker_dirty = False
        self._dossier_turns = 0                       # transcript length the dossier reflects
        self._researched_names: set[str] = set()
        self._research_tasks: set[asyncio.Task] = set()
        self._search_announced = False
        self.name_override: str | None = None           # startup name corrected by hand in the history
        self.farewell = farewell(settings)
        self._farewell_turn: int | None = None        # turn in which the farewell was spoken
        self._resumed = False
        self._reconnect = reconnect                   # resumed automatically after a dropped connection
        self._prewarm_task: asyncio.Task | None = None
        self._user_turns_at_start = 0                 # finalize only re-extracts if this session added turns
        self._profile_saved_this_session = False
        if resume:
            self._restore(resume)

    def _restore(self, conv: dict) -> None:
        """Continue a stored conversation (``Store.get_conversation``).

        Claude gets the earlier transcript back as plain user/assistant text.
        Thinking blocks and tool calls of the earlier session are not stored,
        so they are not replayed – a history without them is valid, and the
        facts they produced (dossier, saved result) come back via the state
        message. The tracker and research resume from the stored state."""
        self._resumed = True
        # Turn numbers continue where the last session stopped, so they stay
        # unique per conversation (TTS contexts and stored latencies use them).
        # (Conversations stored before turn numbers existed: one per agent message.)
        turns = [(m.get("meta") or {}).get("turn") for m in conv["messages"] if m["role"] == "agent"]
        known_turns = [t for t in turns if t is not None]
        self._turn_id = max(known_turns) if known_turns else max(len(turns) - 1, 0)
        for m in conv["messages"]:
            if m["role"] not in ("user", "agent"):
                continue                                # tool / note entries are UI-only
            text = m["content"] + (INTERRUPTED_MARK if (m.get("meta") or {}).get("interrupted") else "")
            self.turns.append((m["role"], m["content"]))
            role = "user" if m["role"] == "user" else "assistant"
            if not self.messages and role == "assistant":
                continue                                # the greeting is part of the system prompt
            if self.messages and role == "assistant" and self.messages[-1]["role"] == "assistant":
                self.messages[-1]["content"] += " " + text
            else:
                self.messages.append({"role": role, "content": text})
        if conv.get("dossier"):
            self.dossier = Dossier.model_validate(conv["dossier"])
        self._dossier_turns = len(self.turns)
        self.research = list(conv.get("research") or [])
        if self.research and self.dossier.startup_name:
            self._researched_names.add(self.dossier.startup_name.lower())
        self.profile, self.profile_source = conv.get("profile"), conv.get("profile_source")
        self.name_override = conv.get("startup_name")
        self._user_turns_at_start = sum(role == "user" for role, _ in self.turns)
        self.store.reopen_conversation(self.cid)

    # --- pipeline stage ----------------------------------------------------

    async def agent_stream(self, event_stream: AsyncIterator[VoiceAgentEvent]) -> AsyncIterator[VoiceAgentEvent]:
        """Transform stream: voice events → voice events (+ agent turns).

        Passes all upstream events through and merges in the events produced
        by the (cancellable) turn tasks via an internal queue.
        """

        async def upstream() -> AsyncIterator[VoiceAgentEvent]:
            try:
                if self._resumed:
                    self.store.add_message(self.cid, "note", "Verbindung wiederhergestellt" if self._reconnect
                                           else "Gespräch fortgesetzt")
                    self._start_turn(None)               # Claude welcomes back and asks the next open question
                else:
                    # Warm Claude's cache while the greeting plays, so the
                    # first real answer does not pay the cold prefill.
                    self._prewarm_task = asyncio.create_task(self.prewarm())
                    await self._speak_greeting()
                async for event in event_stream:
                    yield event
                    if isinstance(event, SttOutputEvent):
                        await self._cancel_turn()        # a new user turn supersedes a running answer
                        self._record("user", event.transcript, {"typed": True} if event.typed else None)
                        self._start_turn(event.transcript)
                        self._schedule_tracker()
                    elif isinstance(event, ClientControlEvent) and event.action == "interrupt":
                        # Barge-in. If the text is already fully generated, TTS
                        # may still be synthesising it – tell TTS to cancel too.
                        if not await self._cancel_turn():
                            await self._out.put(InterruptEvent(turn_id=self._turn_id))
                await self._cancel_turn()                # "stop" pressed: stop talking immediately
            finally:
                for task in (self._tracker_task, self._prewarm_task):
                    if task:
                        task.cancel()
                for task in list(self._research_tasks):
                    task.cancel()
                await self._out.put(None)

        async for event in merge_async_iters(upstream(), iter_queue(self._out)):
            yield event

    async def _speak_greeting(self) -> None:
        # Spoken without an LLM call → the conversation starts instantly. It is
        # part of the (frozen) system prompt, so Claude knows it was said.
        text = greeting(self.settings)
        self._record("agent", text, {"turn": 0})
        for ev in (AgentTurnStartEvent(turn_id=0), AgentChunkEvent(turn_id=0, text=text),
                   AgentTurnEndEvent(turn_id=0, text=text)):
            await self._out.put(ev)

    async def prewarm(self) -> None:
        """Write the tools + system prefix to Claude's cache before the first
        turn. ``max_tokens: 0`` runs only the prefill and returns at once (no
        output billed); same model, effort, tools and system as real turns,
        otherwise the entry would not match. Best effort: a failure only
        means the first answer is a little slower."""
        try:
            await self.client.beta.messages.create(
                **{**self.kwargs, "max_tokens": 0}, system=self.system, tools=self.tools,
                messages=[{"role": "user", "content": "warmup"}])
        except Exception as exc:
            log.info("cache pre-warm failed: %s", exc)

    def _record(self, role: str, text: str, meta: dict | None = None) -> None:
        self.turns.append((role, text))
        self.store.add_message(self.cid, role, text, meta)

    def _start_turn(self, user_text: str | None) -> None:
        self._turn_id += 1
        self._turn_task = asyncio.create_task(self._run_turn(self._turn_id, user_text))

    async def _cancel_turn(self) -> bool:
        task = self._turn_task
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            return True
        return False

    def _turn_input(self, user_text: str | None) -> list[dict]:
        """The user's message, followed by the interview state if it changed.
        Without a user message this is the opening turn of a resumed
        conversation: the state always goes in, with a resume note. A system
        message must follow a user message, and the stored history may end with
        the agent, so a bracketed event marker stands in for the user turn."""
        if user_text is None:
            state = state_message(self.settings, self.dossier, self.research)
            self._last_state = state
            mark = RECONNECT_MARK if self._reconnect else RESUME_MARK
            return [{"role": "user", "content": mark},
                    {"role": "system", "content": resume_note(self.settings, self.profile, mark, self._reconnect)
                                                  + "\n\n" + state}]
        msgs: list[dict] = [{"role": "user", "content": user_text}]
        state = state_message(self.settings, self.dossier, self.research)
        if state != self._last_state:
            msgs.append({"role": "system", "content": state})
            self._last_state = state
        return msgs

    def _unanswered(self, base: list[dict]) -> list[dict]:
        """History for a turn that ended without an assistant message
        (superseded by the next user message before Claude spoke, API error,
        refusal). A mid-conversation system message must be followed by an
        assistant message, so this turn's state message is dropped and re-sent
        with the next turn. Nothing of the dropped request is kept, so the
        prefix earlier thinking blocks depend on stays unchanged."""
        if base[-1]["role"] == "system":
            self._last_state = None
            return base[:-1]
        return base

    async def _run_turn(self, turn_id: int, user_text: str | None) -> None:
        out = self._out
        await out.put(AgentTurnStartEvent(turn_id=turn_id))
        base = self.messages + self._turn_input(user_text)
        convo = list(base)            # grows with assistant/tool messages during this turn
        spoken: list[str] = []
        try:
            json_retries = 0
            for _ in range(MAX_STEPS):
                try:
                    response = await self._stream_step(turn_id, convo, spoken)
                except ValueError:
                    # Tool-input JSON the SDK could not parse (eager input
                    # streaming). No tool_use id to answer → re-issue the step.
                    json_retries += 1
                    if json_retries > MAX_JSON_RETRIES:
                        raise
                    continue

                if response.stop_reason == "refusal":
                    # The whole fallback chain declined. Don't append the
                    # refused turn; say something neutral and move on.
                    await out.put(ErrorEvent(source="llm", message="Anfrage vom Modell abgelehnt."))
                    break
                convo.append({"role": "assistant", "content": response.content})
                await self._harvest_web_search(response.content)

                if response.stop_reason == "pause_turn":       # server tool loop limit → continue
                    continue
                tool_uses = [b for b in response.content if b.type == "tool_use"]
                if not tool_uses:
                    break
                if response.stop_reason == "max_tokens":        # truncated tool input: never run it
                    raise RuntimeError("tool input truncated (max_tokens)")
                convo.append({"role": "user", "content": [await self._run_tool(turn_id, b) for b in tool_uses]})
                if self._farewell_turn == turn_id:
                    # The fixed farewell was already spoken while the profile was
                    # written: record it as the answer, no further model call.
                    convo.append({"role": "assistant", "content": self.farewell})
                    break

            self.messages = self._unanswered(convo)   # a refusal leaves no assistant message
            full = "".join(spoken).strip()
            if full:
                self._record("agent", full, {"turn": turn_id})
            await out.put(AgentTurnEndEvent(turn_id=turn_id, text=full))

        except asyncio.CancelledError:
            # Keep the history valid and append-only: the user turn plus what
            # was said so far. Incomplete tool steps of this turn are dropped.
            partial = "".join(spoken).strip()
            self.messages = (base + [{"role": "assistant", "content": partial + INTERRUPTED_MARK}] if partial
                             else self._unanswered(base))
            if partial:
                self._record("agent", partial, {"interrupted": True, "turn": turn_id})
            await out.put(InterruptEvent(turn_id=turn_id))
            await out.put(AgentTurnEndEvent(turn_id=turn_id, text=partial, interrupted=True))
            raise
        except Exception as exc:  # API failure: keep the conversation alive
            log.exception("agent turn failed")
            self.messages = self._unanswered(base)
            await out.put(ErrorEvent(source="llm", message=friendly_llm_error(exc)))
            await out.put(AgentTurnEndEvent(turn_id=turn_id, text="".join(spoken)))

    async def _stream_step(self, turn_id: int, convo: list[Any], spoken: list[str]):
        """One model call; text deltas go straight to TTS as they arrive."""
        self._search_announced = False
        async with self.client.beta.messages.stream(
            **self.kwargs, system=self.system, tools=self.tools, messages=convo,
        ) as stream:
            async for event in stream:
                if event.type == "text" and event.text:
                    # A space between steps (text before and after a tool call).
                    text = (" " if spoken and not spoken[-1].endswith(" ") and not event.text.startswith(" ")
                            and event.snapshot == event.text else "") + event.text
                    spoken.append(text)
                    await self._out.put(AgentChunkEvent(turn_id=turn_id, text=text))
                elif event.type == "content_block_start" and (
                        block_type := getattr(event.content_block, "type", "")) in ("tool_use", "server_tool_use"):
                    if spoken and not spoken[-1].endswith(" "):
                        # The tool input (or search) takes seconds; the chunker
                        # holds a sentence until whitespace follows it, so
                        # release the last one now instead of after the tool.
                        spoken.append(" ")
                        await self._out.put(AgentChunkEvent(turn_id=turn_id, text=" "))
                    if (block_type == "tool_use" and getattr(event.content_block, "name", "") == "save_startup_profile"
                            and self._farewell_turn != turn_id):
                        # Say goodbye now: Claude needs several seconds for the
                        # profile, which would otherwise be silence.
                        self._farewell_turn = turn_id
                        # (trailing space: the chunker releases a sentence only once whitespace follows)
                        spoken.append(self.farewell + " ")
                        await self._out.put(AgentChunkEvent(turn_id=turn_id, text=self.farewell + " "))
                    if (block_type == "server_tool_use" and not self._search_announced
                            and getattr(event.content_block, "name", "") == "web_search"):
                        self._search_announced = True
                        await self._out.put(ResearchEvent(status="running", query="Websuche im Gespräch…"))
            return await stream.get_final_message()

    def _with_name(self, profile: dict) -> dict:
        return {**profile, "startup_name": self.name_override} if self.name_override else profile

    async def _run_tool(self, turn_id: int, block) -> dict:
        if block.name != "save_startup_profile":
            return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": f"Unbekanntes Tool: {block.name}"}
        try:
            # Eager input streaming disables server-side validation → validate here.
            profile = self._with_name(StartupProfile.model_validate(block.input).model_dump())
        except ValidationError as exc:
            return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": json.dumps({"INVALID_INPUT": str(exc)[:500]})}
        self.profile, self.profile_source = profile, "agent"
        self._profile_saved_this_session = True
        self.store.save_profile(self.cid, profile, source="agent")
        await self._out.put(ProfileSavedEvent(profile=profile, source="agent"))
        # Shown as the result in the UI, not as a chat message.
        return {"type": "tool_result", "tool_use_id": block.id, "content": "Profil gespeichert."}

    # --- web research ----------------------------------------------------------

    async def _harvest_web_search(self, content) -> None:
        """Show searches the agent ran itself (server tool) in the UI/history."""
        queries, sources = sources_from_content(content)
        if not queries and not sources:
            if self._search_announced:   # search started but returned nothing usable
                await self._out.put(ResearchEvent(status="error", query="Websuche im Gespräch"))
            return
        query = ", ".join(queries) or "Websuche"
        data = ResearchResult(query=query, summary="", sources=sources[:6], kind="agent").model_dump()
        self.research.append(data)
        self.store.save_research(self.cid, self.research)
        await self._out.put(ResearchEvent(status="done", query=query, result=data))
        self.store.add_message(self.cid, "tool", f"web_search: {query}", {"name": "web_search"})

    def _maybe_start_background_research(self) -> None:
        """Called after each tracker update: research the startup once its name is known."""
        name = (self.dossier.startup_name or "").strip()
        if not (self.search_enabled and name) or name.lower() in self._researched_names:
            return
        self._researched_names.add(name.lower())
        query = " ".join(filter(None, [name, "Startup", self.dossier.sector]))
        task = asyncio.create_task(self._run_background_research(query))
        self._research_tasks.add(task)
        task.add_done_callback(self._research_tasks.discard)

    async def _run_background_research(self, query: str) -> None:
        await self._out.put(ResearchEvent(status="running", query=query))
        try:
            result = await self.researcher.search(query, kind="background")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("web research failed")
            await self._out.put(ResearchEvent(status="error", query=query, result={"error": str(exc)}))
            return
        data = result.model_dump()
        self.research.append(data)            # goes into the next "Gesprächsstand" message
        self.store.save_research(self.cid, self.research)
        await self._out.put(ResearchEvent(status="done", query=query, result=data))

    # --- tracker -------------------------------------------------------------

    def _schedule_tracker(self) -> None:
        # Coalescing: at most one tracker call in flight; if turns arrive while
        # it runs, exactly one more run follows with the latest transcript.
        self._tracker_dirty = True
        if self._tracker_task is None or self._tracker_task.done():
            self._tracker_task = asyncio.create_task(self._tracker_loop())

    async def _update_dossier(self) -> None:
        turns = list(self.turns)
        self.dossier = await self.tracker.update(turns, self.dossier)
        if self.name_override:      # corrected by hand; the transcript may still have it misheard
            self.dossier.startup_name = self.name_override
        self._dossier_turns = len(turns)
        self.store.save_dossier(self.cid, self.dossier.model_dump())

    async def _tracker_loop(self) -> None:
        while self._tracker_dirty:
            self._tracker_dirty = False
            try:
                await self._update_dossier()
                await self._out.put(DossierEvent(dossier=self.dossier.model_dump()))
                self._maybe_start_background_research()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("tracker update failed")  # non-critical: agent still has full history

    # --- end of conversation ---------------------------------------------------

    async def finalize(self) -> dict | None:
        """Store the complete final state of the conversation in the history:

        * the dossier, brought up to date with the last turns (the running
          tracker is cancelled when the session ends and lags one turn behind);
        * a structured result: if the agent did not save a profile (founder
          pressed stop early), it is extracted from the transcript.

        Both calls run concurrently, so ending a session waits for one LLM call."""
        if not any(role == "user" for role, _ in self.turns):
            self.store.end_conversation(self.cid)
            return self.profile

        async def final_dossier():
            if self._dossier_turns < len(self.turns):
                await self._update_dossier()

        async def final_profile():
            # Extract unless the agent saved a result in this session. A resumed
            # conversation with new turns gets a fresh one (the old result is stale).
            new_turns = sum(role == "user" for role, _ in self.turns) > self._user_turns_at_start
            if not self._profile_saved_this_session and (self.profile is None or new_turns):
                profile = self._with_name((await self.tracker.extract_profile(self.turns)).model_dump())
                self.profile, self.profile_source = profile, "auto_extraction"
                self.store.save_profile(self.cid, profile, source="auto_extraction")

        results = await asyncio.gather(final_dossier(), final_profile(), return_exceptions=True)
        for name, result in zip(("dossier update", "profile extraction"), results, strict=True):
            if isinstance(result, Exception):
                log.error("final %s failed: %s", name, result)
        self.store.end_conversation(self.cid)
        return self.profile
