"""Web research on the startup (bonus: "Websuche zum genannten Startup").

Built on Claude's **server-side** web search tool (``web_search_20260209``):
Anthropic runs the search and Claude reads the results in the same API call,
so there is no extra search API or key. It must be enabled for the
organisation in the Claude Console.

Two ways in:

* **Background research** (this module) – as soon as the tracker knows the
  startup's name, one search runs *concurrently* with the conversation. The
  result is added to the next "Gesprächsstand" message, so the agent can ask
  sharper questions at zero added latency.
* **In-conversation** – the agent has the same ``web_search`` tool and can
  check a specific claim mid-call; the prompt asks for a short bridging
  sentence first, which is already being spoken while the search runs.
  ``sources_from_content`` harvests those results for the UI.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field

from config import Env
from llm import request_kwargs, text_of

log = logging.getLogger(__name__)

WEB_SEARCH_TOOL: Any = {"type": "web_search_20260209", "name": "web_search", "max_uses": 3}
MAX_PAUSES = 3  # bound on pause_turn continuations (server tool iteration limit)


class Source(BaseModel):
    title: str
    url: str


class ResearchResult(BaseModel):
    query: str
    summary: str
    sources: list[Source] = Field(default_factory=list)
    kind: str = "background"          # background | agent
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def sources_from_content(content) -> tuple[list[str], list[Source]]:
    """Queries and result sources of all web searches in a response."""
    queries, sources, seen = [], [], set()
    for block in content:
        btype = getattr(block, "type", None)
        if btype == "server_tool_use" and getattr(block, "name", None) == "web_search":
            if q := (block.input or {}).get("query"):
                queries.append(str(q))
        elif btype == "web_search_tool_result":
            results = block.content
            if not isinstance(results, list):   # an error arrives as an object, not a list
                log.warning("web search error: %s", getattr(results, "error_code", results))
                continue
            for r in results:
                url = getattr(r, "url", None)
                if url and url not in seen:
                    seen.add(url)
                    sources.append(Source(title=getattr(r, "title", None) or url, url=url))
    return queries, sources


def _research_prompt(query: str, language: str) -> str:
    lang = "Deutsch" if language == "de" else "Englisch"
    return (f"Recherchiere im Web: {query}\n"
            f"Fasse in höchstens 5 knappen Sätzen auf {lang} zusammen: was das Unternehmen macht, Gründer, "
            "Finanzierung/Investoren, Traktion, Wettbewerber, aktuelle News. Nur belegte Fakten. "
            "Wenn unklar ist, ob die Treffer wirklich dieses Startup betreffen, sag das ausdrücklich. "
            "Wenn nichts gefunden wird, antworte genau: Keine relevanten Treffer gefunden.")


class WebResearcher:
    def __init__(self, client: AsyncAnthropic | None, language: str = "de", enabled: bool | None = None):
        self.client = client
        self.language = language
        self.enabled = (Env.web_search_enabled if enabled is None else enabled) and client is not None
        self.kwargs = request_kwargs(Env.tracker_model, Env.tracker_effort)

    async def search(self, query: str, kind: str = "background") -> ResearchResult:
        assert self.client is not None, "search() needs a client (see self.enabled)"
        messages: list[Any] = [{"role": "user", "content": _research_prompt(query, self.language)}]
        for _ in range(MAX_PAUSES + 1):
            response = await self.client.beta.messages.create(**self.kwargs, tools=[WEB_SEARCH_TOOL], messages=messages)
            if response.stop_reason != "pause_turn":
                break
            # The server-side search loop hit its iteration limit: append and continue.
            messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            raise RuntimeError("research request declined")
        _, sources = sources_from_content([b for m in messages[1:] for b in m["content"]] + list(response.content))
        return ResearchResult(query=query, summary=text_of(response.content) or "Keine relevanten Treffer gefunden.",
                              sources=sources[:6], kind=kind)
