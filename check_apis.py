"""Preflight check: test every external API on its own before a live call.

    .venv/bin/python check_apis.py

Each check prints OK/FAIL with timing, so a misconfigured model id, key or
voice shows up here – not as a silent voice pipeline in the browser.
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from typing import Any

from config import Env, load_settings


async def check(name, coro):
    t0 = time.perf_counter()
    try:
        detail = await coro
        print(f"  OK    {name:<28} {(time.perf_counter() - t0) * 1000:7.0f} ms  {detail or ''}")
        return True
    except Exception as exc:
        print(f"  FAIL  {name:<28} {type(exc).__name__}: {exc}")
        if "-v" in __import__("sys").argv:
            traceback.print_exc()
        return False


async def llm_ttft():
    """A live agent's first turn, exactly as the app sends it: the agent's own
    system prompt (with cache breakpoint), tools and settings, after the same
    cache pre-warm the app runs while the greeting plays."""
    from agent import VoiceAgent
    from config import AgentSettings
    from prompts import state_message
    from storage import Store
    store = Store(":memory:")
    agent = VoiceAgent(AgentSettings(), store, store.create_conversation({}))
    t0 = time.perf_counter()
    await agent.prewarm()
    warm_ms = (time.perf_counter() - t0) * 1000
    messages: list[Any] = [{"role": "user", "content": "Wir sind Acme, wir bauen eine Buchhaltungs-KI für Handwerker."},
                {"role": "system", "content": state_message(agent.settings, None)}]
    t0 = time.perf_counter()
    first, text = None, ""
    async with agent.client.beta.messages.stream(**agent.kwargs, system=agent.system, tools=agent.tools,
                                                 messages=messages) as stream:
        async for ev in stream:
            if ev.type == "text":
                first = first or (time.perf_counter() - t0) * 1000
                text += ev.text
        msg = await stream.get_final_message()
    assert msg.stop_reason != "refusal", "request declined"
    cache = getattr(msg.usage, "cache_read_input_tokens", 0)
    assert cache, "pre-warm did not produce a cache hit"
    return (f"TTFT {first:.0f} ms (pre-warm {warm_ms:.0f} ms) · {Env.llm_model} effort={Env.llm_effort} · "
            f"cache_read={cache} · „{text.strip()[:40]}…“")


async def llm_tools():
    from agent import SAVE_PROFILE_TOOL
    from llm import make_client, request_kwargs
    msg = await make_client().beta.messages.create(
        **request_kwargs(Env.llm_model, Env.llm_effort), tools=[SAVE_PROFILE_TOOL],
        messages=[{"role": "user", "content": "Speichere ein Profil für das Startup 'Acme' (Fintech, Seed), "
                                              "alle anderen Felder 'unbekannt'. Nutze das Tool save_startup_profile."}])
    calls = [b for b in msg.content if b.type == "tool_use"]
    assert calls, f"model did not call the tool (stop_reason={msg.stop_reason})"
    from schemas import StartupProfile
    StartupProfile.model_validate(calls[0].input)
    return f"tool_call={calls[0].name}, input valid"


async def structured():
    from config import AgentSettings
    from llm import make_client
    from tracker import Tracker
    d = await Tracker(AgentSettings(), make_client()).update(
        [("agent", "Wie heißt Ihr Startup?"), ("user", "Acme, wir sind zu zweit und haben 20 zahlende Kunden.")],
        __import__("schemas").Dossier())
    return f"tracker: startup={d.startup_name} · " + ", ".join(f"{t.topic_id}={t.status}" for t in d.topics)


async def search():
    from llm import make_client
    from research import WebResearcher
    r = WebResearcher(make_client())
    if not r.enabled:
        return "disabled (WEB_SEARCH=off)"
    res = await r.search("Personio Startup")
    return f"{len(res.sources)} sources · „{res.summary[:60]}…“"


async def assemblyai():
    from assemblyai_stt import AssemblyAISTT
    stt = AssemblyAISTT()
    await stt.connect()
    assert stt._ws is not None
    begin = json.loads(await asyncio.wait_for(stt._ws.recv(), 5))
    assert begin.get("type") == "Begin", begin
    await stt.send_audio(b"\x00\x00" * 1600)          # 100 ms silence
    await stt.close()
    return f"session {begin.get('id', '')[:8]}… · {Env.stt_speech_model}"


async def deepgram():
    from deepgram_stt import DeepgramSTT
    stt = DeepgramSTT(language=load_settings().language)
    await stt.connect()
    assert stt._ws is not None
    hello = json.loads(await asyncio.wait_for(stt._ws.recv(), 5))
    assert hello.get("type") == "Connected", hello
    await stt.send_audio(b"\x00\x00" * 1600)          # 100 ms silence
    await stt.close()
    return f"request {hello.get('request_id', '')[:8]}… · {Env.deepgram_model}"


async def cartesia():
    from cartesia_tts import CartesiaTTS
    voice = load_settings().voice_id or Env.tts_default_voice_id
    assert voice, "no voice selected (CARTESIA_VOICE_ID or UI settings)"
    tts = CartesiaTTS(voice_id=voice, language=load_settings().language)
    t0 = time.perf_counter()
    await tts.send_text("check", "Hallo, das ist ein kurzer Test.")
    await tts.end_context("check")
    first, n = None, 0
    async for kind, _, payload in tts.receive_events():
        if kind == "chunk" and isinstance(payload, bytes):
            first = first or (time.perf_counter() - t0) * 1000
            n += len(payload)
        elif kind == "error":
            raise RuntimeError(payload)
        elif kind == "done":
            break
    await tts.close()
    return f"first audio {first:.0f} ms · {n / 2 / Env.tts_sample_rate:.1f}s audio · {Env.tts_model}"


async def voices():
    from app import list_voices
    vs = await list_voices(load_settings().language)
    assert vs, "no voices returned (CARTESIA_API_KEY?)"
    return f"{len(vs)} voices for '{load_settings().language}', e.g. " + ", ".join(v["name"] for v in vs[:3])


async def main():
    if missing := Env.missing_keys():
        print("Missing keys in .env:", ", ".join(missing))
    print("Checking APIs …")
    results = [
        await check("LLM streaming (TTFT)", llm_ttft()),
        await check("LLM tool calling (strict)", llm_tools()),
        await check("Structured output (tracker)", structured()),
        await check("Web search", search()),
        await (check("Deepgram streaming", deepgram()) if Env.stt_provider == "deepgram"
               else check("AssemblyAI streaming", assemblyai())),
        await check("Cartesia voices", voices()),
        await check("Cartesia TTS", cartesia()),
    ]
    print("All good – start with: .venv/bin/python app.py" if all(results)
          else "Fix the failures above (-v for tracebacks).")


if __name__ == "__main__":
    asyncio.run(main())
