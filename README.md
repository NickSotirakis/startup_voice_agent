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

## Design decisions and reasons

**1. Cascaded pipeline (STT → LLM → TTS) rather than a speech-to-speech model.** Every step is visible
(transcript, text that can be traced, tool calls) and each component can be swapped on its own. A
speech-to-speech model would be a little faster but harder to control, and its tool calling and transcript
are a black box. I kept the starter's structure, three stream transformers over one event stream.

**2. Event stream as the only interface between stages** (`events.py`). Each stage passes through what it
doesn't understand. As a result, stages can be tested in isolation: the tests run the full pipeline with
fakes. Control signals like barge-in travel through the same ordered stream, so there are no race conditions
from side channels.

**3. AssemblyAI Universal-Streaming** (`assemblyai_stt.py`). Its turn detection is semantic as well as
acoustic: it predicts when the speaker is finished instead of only waiting for silence. That is the biggest
single factor in perceived latency. `min_turn_silence`/`max_turn_silence` are tunable in `.env`. The LLM
starts on the first `end_of_turn` and doesn't wait for the formatted version, which would cost time for
punctuation the model doesn't need. I wrote my own client instead of using the SDK: the protocol is three
message types, and this way it stays fully async with no SDK threads.
*Alternative:* `STT_PROVIDER=deepgram` switches to **Deepgram Flux** (`deepgram_stt.py`), Deepgram's model
with built-in end-of-turn detection. `flux-general-multi` covers German and English; the language setting
is sent as `language_hint`. Push-to-talk uses Flux's `ForceEndTurn`. Both clients have the same interface
(`SpeechToText` in `stt.py`), so the rest of the pipeline doesn't know which one runs. Tuning:
`DEEPGRAM_EOT_THRESHOLD` / `DEEPGRAM_EOT_TIMEOUT_MS`. Flux was not benchmarked against AssemblyAI here.

**4. Two Claude models by role, called directly through the Anthropic SDK** (`llm.py`, `agent.py`).
The spoken reply is the only latency-critical call, so it uses **Claude Sonnet 5.5** at `effort=low`
(`LLM_MODEL`): in our measurements it reached the first token in 0.9–2.0 s, Opus 5.5 in 1.3–3.3 s, and
only Sonnet stayed inside the 1–2 s budget. Effort is the latency control: thinking happens before the
first visible token, and `low` keeps it short; the interview questions don't need deep reasoning. Everything
nobody waits for (tracker, web research, fallback extraction) uses **Claude Opus 5.5**
(`TRACKER_MODEL`), the most capable model. LangChain is gone: the agent loop is about
40 lines (stream, run a tool if asked, stream again), and owning it gives direct control over effort,
prompt caching, refusal fallbacks, `pause_turn`, and exactly what goes into the history (see 6 and 8).
**Refusal fallbacks** (`fallbacks: "default"`) are on, so if a safety classifier wrongly declines a
request, the API retries on a recommended model inside the same call instead of the agent going silent.
Both models are configurable in `.env`.

**5. Agent turns as cancellable tasks** (`agent.py`). In the starter, the stage was blocked while the LLM
was streaming, so it received no new STT events and barge-in was impossible. Now a new user turn or an
interrupt cancels the running answer immediately.

**6. Own message history instead of `InMemorySaver`.** When the user interrupts, the part of the answer
already spoken has to stay in the history, marked as "interrupted". Otherwise the agent forgets what it
said and repeats itself. That is trivial with an explicit list and awkward with a checkpoint from an aborted
graph run. It also removes a global store that never got cleaned up. Claude's responses are appended
verbatim, including thinking blocks, which Claude needs back unchanged in multi-turn tool use.

**7. Background tracker for the conversation thread** (`tracker.py`). After each user turn, a second
structured-output call updates the "Gesprächsstand" (conversation state): each topic is open, vague or
settled, with notes and a follow-up count. *Why not a tool the agent calls every turn?* That would add a
model round trip before every spoken answer and roughly double latency. The tracker runs in parallel with
the spoken answer, so it costs no perceived latency. *Trade-off:* the dossier lags one turn behind, which
is acceptable because the model also sees the full history. Progress is **monotonic** (`merge_dossier`):
a settled topic never falls back to "vague", so a noisy tracker can't trigger repeat questions. Tracker
calls are coalesced, so at most one is in flight at a time.

**8. Frozen system prompt + appended state messages, so the history stays append-only** (`prompts.py`).
Claude binds its thinking blocks to the exact prefix they were produced with ("preserved
thinking"): system prompt, tool list and earlier messages. A system prompt rebuilt every turn (my Gemini
version) would invalidate them; newer accounts get a 400. So the system prompt is now fixed for the whole
conversation, the tool list is fixed from the first request, and the current conversation state (what's
settled, what's vague and already followed up, the next topic, web research) is *appended* after the user's
turn as a mid-conversation `system` message, only when it changed. Nothing is ever edited or removed. Side
effect: every turn reads the earlier turns from the **prompt cache** (`cache_control`), which makes it
cheaper and lowers time-to-first-token as the conversation grows. The prompt is written for speech: one
question per answer, 1–2 sentences, no Markdown, and a lenient reading of STT errors.

**9. Summary and tool call in the same answer.** The agent says the summary *and* calls
`save_startup_profile` in one response, so there is no extra round trip before the summary. The tool has a
strict schema, and its input is validated with Pydantic before it runs. Its input streams as it is
generated (`eager_input_streaming`), which turns off server-side validation, hence the local check.
Forced `tool_choice` isn't available on Opus 5.5, so the tracker and the fallback extraction use
**structured outputs** (`messages.parse` + Pydantic) instead of a forced tool call.
The goodbye is a fixed sentence (setting "Verabschiedung"), spoken the moment the tool call *starts*.
Claude needs ~6–8 s to write the profile; that now happens while the summary is still being spoken, so
there's no silence and no second model call after the tool. The history records the farewell as the
assistant's reply to the tool result. The tool notice is not shown in the chat; the saved result appears in
the "Ergebnis" panel. **Fallback:** if the founder presses stop first, `finalize()`
extracts the profile from the transcript. Every conversation ends with a structured result, and its source
(`agent` / `auto_extraction`) is shown in the UI.

**10. Web search in two forms** (`research.py`).
*Background:* once the tracker knows the startup's name, a search runs once, in parallel with the
conversation. The result goes into the next state message as background knowledge (never read aloud), so the
agent can ask sharper questions, for example about a competitor the founder didn't mention, at no added
latency. *Tool:* `web_search` for specific checks mid-conversation. A search takes 1–3 s, so the prompt
asks the agent to say a short bridging sentence first ("Moment, ich schaue kurz nach"). That sentence
streams to TTS before the search runs, so the user hears something instead of silence. *Provider:*
Claude's **server-side web search tool** (`web_search_20260209`): Anthropic runs the search inside the same
API call, so there is no separate search API or key. Sources are read from the result blocks and shown in
the UI. `pause_turn` (the server tool loop limit) is handled by continuing the turn. Search can be turned
off in the UI or with `WEB_SEARCH=off`.
Trade-off: a name match can hit a different company with the same name. The search prompt therefore asks
for explicit uncertainty, and the agent prompt says to ignore uncertain hits and to ask about
contradictions neutrally.

**10b. Greeting without an LLM call.** The conversation starts instantly. The greeting is configurable and
is placed in the system prompt so the model knows it has already been said.

**11. Cartesia Sonic over a websocket, one *context* per turn** (`cartesia_tts.py`, `tts.py`). One
persistent connection per conversation means no handshake per sentence. Inside a context, phrases keep a
continuous intonation, and on barge-in exactly that context is cancelled. `PhraseChunker` sends sentences
(at commas too once a phrase is long enough). The first phrase is cut early so audio starts soon. Decimal
points ("3.5 Mio") are not split, and Markdown is stripped. Because the phrases are already sized for good
prosody, Cartesia's own buffering is set to `max_buffer_delay_ms=0` (its default of 3 s would only add
latency).

A context closes about 5 s after its last input, and Cartesia silently drops text sent to it later
(measured). That cut off the goodbye after the final summary: Claude needs ~8 s to write the profile for
`save_startup_profile` between the two. So a turn that pauses for more than 3 s continues in a new context, and
when a tool call starts, the sentence still held by the chunker is released right away instead of after
the tool.

**12. Barge-in on two layers.** The browser stops playback *immediately* (no round trip) as soon as the
partial transcript has ≥ 2 words. One stray word or echo isn't enough. The server cancels the LLM and the
TTS context. Audio frames carry a 4-byte turn-id header, so the browser drops late audio from interrupted
turns. If barge-in is turned off, the client runs half-duplex: while the agent speaks it sends silence.
That is the robust mode for demos on laptop speakers.

*Push-to-talk* (setting) is the most robust mode for noisy rooms: the browser sends silence unless the
button or the space bar is held, so neither echo nor background noise reaches speech recognition. Pressing
interrupts the agent. Releasing sends `end_turn`, and the server passes AssemblyAI a `ForceEndpoint` in the
same ordered loop as the audio (so it arrives after the last frame). The turn ends at once instead of
waiting for silence detection: in a live test the final transcript came 40–70 ms after the last frame,
against ~460 ms with silence detection. The browser keeps sending for 250 ms after release so the last
word isn't cut off. The setting applies to resumed conversations too, because it belongs to the input
device rather than to the conversation.
Only the release ends the turn: AssemblyAI's pause detection can't be switched off, so `stt_stream`
collects the pieces it finalizes while the button is held and sends them on as one turn after the release
(the live partial shows the whole answer so far). After the release it waits for ForceEndpoint's final (up
to 1.5 s if a piece is still open, otherwise a 0.3 s grace for words not yet seen). Live test: one sentence,
3 s pause while holding, second sentence → one turn with both, 43 ms after the release.

**13. Browser audio:** an AudioWorklet (runs on the audio thread, so there are no dropouts when the UI is
busy) downsamples to 16 kHz itself, because Firefox doesn't allow a 16 kHz context with a mic stream. 50 ms
frames sit inside AssemblyAI's accepted range of 50–1000 ms. Browser-side echo cancellation and noise
suppression are on. Playback is gapless through scheduled `AudioBufferSourceNode`s.

**14. SQLite, written incrementally** (`storage.py`). No infrastructure, transactional, and each message
is saved as it happens, so a crashed tab doesn't lose the conversation. Each conversation stores a snapshot
of the settings that were used.

**15. Configuration split in two** (`config.py`). Secrets and infrastructure come from `.env`; settings
relevant to the conversation are edited in the UI (as JSON, validated with Pydantic) and take effect from
the next conversation. API keys never reach the browser: the voice list is proxied through the server.

**16. Vanilla JS, no build step.** One page, nothing to install, fast to demo. For a product I would use
React/TS.

**17. Cache pre-warm while the greeting plays** (`agent.py`, `llm.py`). The system prompt and tools are
about 8,500 tokens and identical for every turn. The system prompt carries an explicit cache breakpoint, so
that prefix has its own cache entry; the conversation tail uses automatic caching on top. The greeting is
spoken without an LLM call, and while it plays the agent sends one `max_tokens: 0` request with the same
model, effort, tools and system prompt: prefill only, no output billed. The first real answer then reads
the prefix from cache instead of paying the cold prefill (the very first call of a process took ~20 s in an
early measurement). `check_apis.py` asserts the cache hit.

**18. Robustness: automatic reconnect, typed fallback, clear errors** (`app.py`, `static/app.js`).
- *Reconnect:* if the speech recognition connection drops, the server ends the session with close code
  4001; an unexpected network drop arrives as 1006. In both cases the browser resumes the same conversation
  automatically (3 attempts, 1/2/4 s backoff), and the agent says the connection was briefly gone and
  repeats its last question. The server waits until the dropped session has saved its final state before
  the new one starts, so the two can't overwrite each other.
- *Typed fallback:* a text field under the transcript. A typed answer enters the pipeline exactly like a
  finished spoken turn (marked "getippt"). Without microphone access the call still starts in text-only mode.
- *Errors:* the server sends complete German sentences ("Sprachausgabe gestört – die Antwort steht im
  Transkript.") instead of raw exceptions; details go to the server log.

**19. Investor features in the history** (`report.py`, `storage.py`).
- *Report:* a printable HTML page; PDF is the browser's "save as PDF", so there is no PDF library to
  install. All content is HTML-escaped, and only
  http(s) links are rendered.
- *Editing:* the founder's messages can be corrected (speech recognition errors). The
  agent's messages stay as they were said. The original text is kept, the entry is marked as edited, and a
  resumed conversation uses the corrected text.
- *Startup name:* "Umbenennen" next to the title. The corrected name goes into the result and the conversation
  status, and is also stored separately: when a conversation is resumed, the tracker and the extraction
  re-read the transcript (which may still contain the misheard name), and the correction wins over both.
- *Search:* full text over transcript, result and dossier, case-insensitive including umlauts
  (done in Python because SQLite's `LIKE` only folds ASCII).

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
