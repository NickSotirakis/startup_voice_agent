"""Background interview tracker ("roter Faden").

After every user turn a second, structured-output LLM call updates a
``Dossier``: per topic of the question catalogue whether it is open, vague or
settled, and how often the agent already followed up.

Why a separate call instead of letting the agent call a "note this" tool each
turn? A tool call forces an extra model round trip *before* the agent can
speak – roughly doubling latency. The tracker runs concurrently with the
spoken answer, so it costs zero perceived latency. The price: its result is
one turn behind, which is fine because the agent also sees the full message
history; the dossier is a reliable summary on top, not the only memory.
"""

from __future__ import annotations

import logging

from anthropic import AsyncAnthropic

from config import AgentSettings, Env
from llm import request_kwargs
from prompts import extraction_prompt, tracker_prompt
from schemas import Dossier, StartupProfile

log = logging.getLogger(__name__)
STATUS_RANK = {"offen": 0, "vage": 1, "geklärt": 2}


def format_transcript(turns: list[tuple[str, str]]) -> str:
    names = {"user": "GRÜNDER", "agent": "AGENT"}
    return "\n".join(f"{names.get(role, role.upper())}: {text}" for role, text in turns)


def merge_dossier(old: Dossier, new: Dossier) -> Dossier:
    """Make progress monotonic: an LLM re-labelling a settled topic as "vague"
    (or forgetting a follow-up) would make the agent ask the same thing again –
    exactly what the challenge forbids."""
    old_topics = {t.topic_id: t for t in old.topics}
    for t in new.topics:
        prev = old_topics.get(t.topic_id)
        if prev is None:
            continue
        if STATUS_RANK[prev.status] > STATUS_RANK[t.status]:
            t.status = prev.status
        t.follow_ups = max(t.follow_ups, prev.follow_ups)
        if not t.notes:
            t.notes = prev.notes
    # A topic the new update left out keeps its previous state.
    new_ids = {t.topic_id for t in new.topics}
    new.topics += [t for t in old.topics if t.topic_id not in new_ids]
    new.startup_name = new.startup_name or old.startup_name
    new.sector = new.sector or old.sector
    new.stage = new.stage or old.stage
    return new


class Tracker:
    """Structured outputs (``messages.parse`` + Pydantic) instead of a forced
    tool call: Claude Opus 5.5 rejects forced ``tool_choice``, and structured
    outputs guarantee schema-valid JSON anyway."""

    def __init__(self, settings: AgentSettings, client: AsyncAnthropic,
                 model: str | None = None, effort: str | None = None):
        self.settings = settings
        self.client = client
        self.kwargs = request_kwargs(model or Env.tracker_model, effort or Env.tracker_effort)

    async def _parse(self, prompt: str, schema):
        response = await self.client.beta.messages.parse(
            **self.kwargs, messages=[{"role": "user", "content": prompt}], output_format=schema)
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output

    async def update(self, turns: list[tuple[str, str]], previous: Dossier) -> Dossier:
        result = await self._parse(tracker_prompt(self.settings, format_transcript(turns), previous), Dossier)
        known = {t.id for t in self.settings.question_catalog}
        result.topics = [t for t in result.topics if t.topic_id in known]
        return merge_dossier(previous, result)

    async def extract_profile(self, turns: list[tuple[str, str]]) -> StartupProfile:
        return await self._parse(extraction_prompt(format_transcript(turns)), StartupProfile)
