"""Shared Claude request settings.

Why the Anthropic SDK directly instead of LangChain: the agent loop here is
small (stream → maybe run a tool → stream again), and owning it gives direct
control over the things that matter for a voice agent on Claude Opus 5.5:
effort (= latency), prompt caching, an append-only history (required by
"preserved thinking"), refusal fallbacks, and server-side web search.
"""

from __future__ import annotations

from typing import Any

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaTextBlockParam

from config import Env

# Server-side fallback: if a safety classifier declines a request, the API
# retries it on the model Anthropic recommends for that category inside the
# same call – a false positive does not turn into a silent agent.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def make_client() -> AsyncAnthropic:
    # max_retries: the SDK retries 429/5xx/connection errors with backoff.
    return AsyncAnthropic(api_key=Env.anthropic_api_key or None, max_retries=2)


def request_kwargs(model: str, effort: str, max_tokens: int = 16000) -> dict[str, Any]:
    """Parameters common to every call.

    * Thinking is always on for Claude Opus 5.5 and cannot be disabled;
      ``effort`` is the latency lever. ``low`` keeps time-to-first-token short.
    * ``max_tokens`` must leave room for thinking as well as the reply.
    * ``cache_control`` (top level) caches the longest stable prefix
      automatically – the history is append-only, so each turn re-reads the
      previous turns from cache: cheaper and a lower time-to-first-token.
    """
    return {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": {"effort": effort},
        "cache_control": {"type": "ephemeral"},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }


def cached_system(text: str) -> list[BetaTextBlockParam]:
    """System prompt with an explicit cache breakpoint. Together with the
    top-level automatic breakpoint (conversation tail) this gives the static
    prefix – tools + system – a fixed cache entry: it can be pre-warmed before
    the first turn and survives whatever happens later in ``messages``."""
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def friendly_llm_error(exc: Exception) -> str:
    """A message the user can act on instead of a raw API error."""
    if isinstance(exc, anthropic.RateLimitError):
        return "Claude ist gerade ausgelastet – bitte die letzte Antwort kurz wiederholen."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Keine Verbindung zu Claude – bitte die letzte Antwort wiederholen."
    if isinstance(exc, anthropic.APIStatusError):
        return f"Claude hat die Anfrage abgelehnt ({exc.status_code}) – bitte die letzte Antwort wiederholen."
    return "Die Antwort konnte nicht erzeugt werden – bitte die letzte Antwort wiederholen."


def text_of(content) -> str:
    """Join the text blocks of a response (thinking/tool blocks are skipped)."""
    return "".join(b.text for b in content if getattr(b, "type", None) == "text").strip()
