# Startup Voice Agent

A browser voice agent that runs a first conversation with a startup founder. It covers team, product,
traction, market and competition, and funding. It follows up once on vague answers, never re-asks what is
already settled, and at the end saves a structured profile.

```
Browser (mic → AudioWorklet 16 kHz PCM) ──ws──► FastAPI
   ▲                                             │  stt_stream   AssemblyAI Universal-Streaming or Deepgram Flux (turn detection)
   │ PCM 24 kHz + JSON events                    │  agent_stream Claude Sonnet 5.5 via Anthropic SDK (streaming, tools, web search)
   └─────────────────────────────────────────────┘  tts_stream   Cartesia Sonic (websocket, one context per turn)
                                                     tracker      Claude Opus 5.5 in parallel → "Gesprächsstand"
                                                     SQLite       conversations, messages, result, latency
```

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY, ASSEMBLYAI_API_KEY, CARTESIA_API_KEY (+ CARTESIA_VOICE_ID)
                            # Deepgram instead of AssemblyAI: STT_PROVIDER=deepgram + DEEPGRAM_API_KEY
.venv/bin/python check_apis.py  # preflight: tests LLM, tools, search, STT, TTS individually
.venv/bin/python app.py     # → http://127.0.0.1:8000
```

**Tests and linters** (dev only; the app needs neither Node nor a build step):

```bash
.venv/bin/pip install -r requirements-dev.txt   # pytest, ruff, mypy
npm install                                     # ESLint for static/*.js
make check      # ruff + ESLint + mypy + tests
make coverage   # tests with line coverage per module
make fix        # apply ruff's safe auto-fixes
```

- **Tests** (`tests/`, 59, offline with fake STT/LLM/TTS, no keys needed, ~10 s): the pipeline end to end
  (`test_pipeline.py`), the FastAPI app with WebSocket and REST (`test_app.py`), and the network clients'
  protocol handling against a fake websocket (`test_clients.py`: AssemblyAI and Deepgram turns/duplicates/errors,
  Cartesia messages/reconnect/error detection, LLM error messages, web research). Coverage: 94 %.
- **ruff** (`pyproject.toml`): pyflakes, pycodestyle, import order, bugbear, pyupgrade, async checks. German
  typography (–, „“) is allowed; prompt texts are exempt from the line length (wrapping would change them).
- **mypy**: app code including the bodies of unannotated functions; tests only where annotated (the fakes
  stand in for the real clients by duck typing).
- **ESLint** (`eslint.config.js`): recommended rules plus `eqeqeq`, `prefer-const`, `no-var` for the
  browser scripts.

Chrome works best. Use headphones when barge-in is on. Microphone access needs `localhost` or HTTPS.

**Test personas:** `examples/startups.json` has six fictional founders and one based on the real Munich startup explaino (public sources listed in the file) to role-play. Each one has an opening line, a vague and a concrete answer per topic (answer vague first: the agent should follow up exactly once), the behaviour it tests, and the `expected_profile` to compare with the saved result.

## Requirements → implementation

| Requirement | Where / how |
|---|---|
| Latency < 1–2 s | Sonnet 5.5 + cache pre-warm + streaming at every stage, see [Latency](#latency). Each answer shows its measured time, also stored in the history. |
| Natural TTS | Cartesia Sonic, phrase-wise synthesis inside one context per turn (continuous prosody) |
| Start/stop | Button; on stop the result is always saved (tool call or fallback extraction) |
| Follows up, max. once | Prompt rule + tracker counts `follow_ups` per topic; the prompt says "do NOT ask again" once the limit is reached |
| Thread through the conversation, no repetition | Tracker dossier is appended as a "Gesprächsstand" system message after each founder turn (see 8) |
| Visible transcript | Live bubbles, including partial transcripts and streaming agent text |
| Past conversations with timestamps | "Verlauf" tab, SQLite, every message has its own timestamp; full-text search, resume, report (print/PDF), corrections (see 19) |
| ≥ 2 settings | Name, language (de/en), tone, voice, greeting, farewell, question catalogue, max. follow-ups, extra system prompt, barge-in, push-to-talk, web research |
| Bonus: tool calling | `save_startup_profile` (Startup, sector, stage, team, traction, funding need, round, next step, …) and `web_search` |
| Bonus: web search on the startup | Background research as soon as the name is known, plus the agent tool `web_search`; sources shown in the UI and history |
| Bonus: streaming | LLM tokens → TTS phrases → audio chunks, all streamed |
| Bonus: UI/UX | Status orb (listening/thinking/speaking), live checklist of topics, result card, dark mode, mobile layout |

## Latency

The budget from end of speech to first audio is roughly:

| Step | ~ms |
|---|---|
| Turn detection (silence after a confident end-of-turn) | 100–400 (`STT_MIN_SILENCE_MS`) |
| LLM time-to-first-token (Sonnet 5.5, effort low, pre-warmed cache) | 900–1,700 (measured with `check_apis.py`) |
| First phrase complete (12+ characters up to a punctuation mark) | 50–150 |
| Cartesia time-to-first-audio | ~100 |
| Network + playback | 50–100 |

The server measures "transcript final → first audio chunk", plus LLM TTFT, for every answer; the UI shows
it live and the history keeps it per turn (median and maximum in the header, per answer in the transcript).
In a live browser test (typed input, so without turn detection) the first audio came after 1.2 s.


## Trade-offs / next steps

- All external APIs are checked by `check_apis.py`; the pipeline and the app (WebSocket + REST) are
  covered by offline tests with fake services. Microphone audio and real barge-in are tested by hand.
- Web search is billed per search on top of tokens and must be enabled for the organisation in the Claude
  Console. The background search runs once per conversation; the agent tool is capped with `max_uses`.
- **Latency:** Sonnet 5.5 after the cache pre-warm meets the budget in our measurements, but the
  numbers vary per request (up to ~2 s). `LLM_MODEL=claude-opus-5-5` gives deeper questions at higher
  latency.
- Single-instance, no auth. For production: auth, Postgres, and LiveKit/WebRTC instead of a raw websocket
  (better jitter and echo handling).
- The tracker costs a second LLM call per turn (on Opus 5.5). It runs off the critical path, so it can
  move to a cheaper model via `TRACKER_MODEL` without affecting latency.
