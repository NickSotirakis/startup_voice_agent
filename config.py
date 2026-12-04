"""Configuration.

Two layers on purpose:

* ``Env`` – deployment secrets and infrastructure knobs (API keys, model ids,
  STT provider and turn-detection tuning). Read once from the environment / ``.env``.
* ``AgentSettings`` – what an operator wants to change between conversations
  (agent name, tone, language, voice, question catalogue, ...). Editable in the
  UI, persisted as JSON, and snapshotted into every conversation record so the
  history shows *which* settings produced a given interview.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE = DATA_DIR / "settings.json"


class Env:
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "")
    assemblyai_api_key = os.getenv("ASSEMBLYAI_API_KEY", "")
    deepgram_api_key = os.getenv("DEEPGRAM_API_KEY", "")
    cartesia_api_key = os.getenv("CARTESIA_API_KEY", "")

    # Spoken replies: Claude Sonnet 5.5 at effort "low". The challenge asks
    # for answers within 1–2 s; in our measurements (check_apis.py) Sonnet 5.5
    # reached the first token in 0.9–2.0 s, Opus 5.5 in 1.3–3.3 s.
    llm_model = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
    llm_effort = os.getenv("LLM_EFFORT", "low")
    # Tracker, research and extraction run off the critical
    # path (nobody waits for them), so they use the most capable model.
    tracker_model = os.getenv("TRACKER_MODEL", "") or "claude-opus-5-5"
    tracker_effort = os.getenv("TRACKER_EFFORT", "low")

    # Speech recognition: "assemblyai" (default) or "deepgram"
    stt_provider = os.getenv("STT_PROVIDER", "assemblyai").lower()

    # AssemblyAI Universal-Streaming (v3)
    stt_speech_model = os.getenv("STT_SPEECH_MODEL", "universal-streaming-multilingual")
    stt_min_silence_ms = int(os.getenv("STT_MIN_SILENCE_MS", "400"))
    stt_max_silence_ms = int(os.getenv("STT_MAX_SILENCE_MS", "1280"))

    # Deepgram Flux (/v2/listen); defaults are Deepgram's own
    deepgram_model = os.getenv("DEEPGRAM_MODEL", "flux-general-multi")
    deepgram_eot_threshold = float(os.getenv("DEEPGRAM_EOT_THRESHOLD", "0.7"))
    deepgram_eot_timeout_ms = int(os.getenv("DEEPGRAM_EOT_TIMEOUT_MS", "5000"))

    # Cartesia Sonic
    tts_model = os.getenv("TTS_MODEL", "sonic-3.6")
    tts_version = os.getenv("CARTESIA_VERSION", "2026-08-14")
    tts_sample_rate = int(os.getenv("TTS_SAMPLE_RATE", "24000"))
    tts_default_voice_id = os.getenv("CARTESIA_VOICE_ID", "")
    # Cartesia buffers continued text up to 3 s by default to get better
    # prosody. We already send phrase-sized chunks (PhraseChunker), so that
    # buffering would only add latency → 0.
    tts_max_buffer_delay_ms = int(os.getenv("TTS_MAX_BUFFER_DELAY_MS", "0"))

    # Web research via Claude's server-side web search tool (same API key).
    # Must be enabled for the organisation in the Claude Console.
    web_search_enabled = os.getenv("WEB_SEARCH", "on").lower() not in ("0", "off", "false")

    @classmethod
    def missing_keys(cls) -> list[str]:
        # The SDK can also resolve Claude credentials from ANTHROPIC_AUTH_TOKEN
        # or an `ant auth login` profile, so only flag the key if neither is there.
        keys = {
            "ANTHROPIC_API_KEY": cls.anthropic_api_key or os.getenv("ANTHROPIC_AUTH_TOKEN")
                                 or os.getenv("ANTHROPIC_PROFILE"),
            **({"DEEPGRAM_API_KEY": cls.deepgram_api_key} if cls.stt_provider == "deepgram"
               else {"ASSEMBLYAI_API_KEY": cls.assemblyai_api_key}),
            "CARTESIA_API_KEY": cls.cartesia_api_key,
        }
        return [k for k, v in keys.items() if not v]


class Topic(BaseModel):
    id: str
    label: str
    description: str = ""


DEFAULT_CATALOG = [
    Topic(id="team", label="Team", description="Gründer, Hintergrund, Rollen, Teamgröße, fehlende Kompetenzen"),
    Topic(id="product", label="Produkt & Entwicklungsstand",
          description="Problem, Lösung, Zielkunde, Stand (Idee/MVP/Live), Technologie"),
    Topic(id="traction", label="Traktion", description="Kunden, Nutzer, Umsatz/MRR, Wachstum, Piloten, LOIs"),
    Topic(id="market", label="Markt & Wettbewerb",
          description="Marktgröße, Zielsegment, Wettbewerber, Differenzierung"),
    Topic(id="funding", label="Finanzierung & Runde",
          description="Kapitalbedarf, geplante Runde, Bewertung, Verwendung der Mittel, Runway"),
]


class AgentSettings(BaseModel):
    agent_name: str = "Lea"
    language: Literal["de", "en"] = "de"
    tone: str = "freundlich-professionell"
    voice_id: str = Field(default_factory=lambda: Env.tts_default_voice_id)
    greeting: str = ""  # empty → language-specific default greeting
    farewell: str = ""  # spoken once the result is saved; empty → language-specific default
    question_catalog: list[Topic] = Field(default_factory=lambda: list(DEFAULT_CATALOG))
    max_follow_ups: int = Field(default=1, ge=0, le=3)
    custom_instructions: str = ""
    barge_in: bool = True
    # Push-to-talk: the founder holds a button (or the space bar) while
    # speaking; releasing it ends the turn at once (no silence detection).
    push_to_talk: bool = False
    web_research: bool = True


def load_settings() -> AgentSettings:
    if SETTINGS_FILE.exists():
        try:
            return AgentSettings.model_validate_json(SETTINGS_FILE.read_text())
        except ValueError:
            pass  # corrupt or outdated file → fall back to defaults
    return AgentSettings()


def save_settings(settings: AgentSettings) -> None:
    SETTINGS_FILE.write_text(json.dumps(settings.model_dump(), ensure_ascii=False, indent=2))
