// Vanilla JS on purpose: one page, no build step, nothing to install for the demo.
"use strict";

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const STATUS_LABEL = { offen: "offen", vage: "vage", "geklärt": "geklärt" };
const PROFILE_LABELS = {
  startup_name: "Startup", sector: "Sektor", stage: "Phase", team: "Team", product: "Produkt",
  traction: "Traktion", market: "Markt", competition: "Wettbewerb", funding_need: "Finanzierungsbedarf",
  planned_round: "Geplante Runde", next_step: "Nächster Schritt", summary: "Zusammenfassung",
  open_questions: "Offene Punkte",
};
// Inline SVG icons (stroke = currentColor) instead of emoji: emoji look different
// on every OS and ignore the colour theme. Paths after Lucide (ISC licence).
const svg = (paths) => `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" `
  + `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
const ICONS = {
  mic: svg('<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><path d="M12 19v3"/>'),
  stop: svg('<rect x="6" y="6" width="12" height="12" rx="2"/>'),
  tool: svg('<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>'),
  search: svg('<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>'),
  timer: svg('<path d="M10 2h4"/><path d="m12 14 3-3"/><circle cx="12" cy="14" r="8"/>'),
};
function icon(name) {
  const s = el("span", "icon");
  s.innerHTML = ICONS[name]; // static strings only, never user content
  return s;
}

const BARGE_IN_MIN_WORDS = 2; // one stray word (or echo) should not cut the agent off
const PTT_TAIL_MS = 250;      // push-to-talk: keep sending briefly after release so the last word is not cut
const MAX_RECONNECTS = 3;      // automatic reconnect attempts after a dropped connection
const CLOSE_RECONNECT = 4001;  // server: "reconnect and resume" (see app.py)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let settings = null;
let activeCatalog = null; // question catalogue of a resumed conversation (it keeps its own settings)

// ---------------------------------------------------------------- tabs
const tabs = [...document.querySelectorAll(".tab")];
tabs.forEach((btn, i) => {
  btn.addEventListener("click", () => {
    for (const b of tabs) {
      const on = b === btn;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on);
      b.tabIndex = on ? 0 : -1;
    }
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + btn.dataset.view));
    if (btn.dataset.view === "history") loadHistory();
  });
  btn.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    next.click();
  });
});

let bannerTimer = null;
function banner(msg, kind = "error", autoHide = kind === "ok") {
  const b = $("#banner");
  b.textContent = msg;
  b.className = "banner " + kind;
  clearTimeout(bannerTimer);
  if (autoHide) bannerTimer = setTimeout(() => b.classList.add("hidden"), 4000);
}
function hideBanner() { $("#banner").classList.add("hidden"); }

// ---------------------------------------------------------------- audio playback
// Gapless playback of streamed PCM chunks: each chunk is scheduled exactly at
// the end of the previous one. flush() stops everything instantly (barge-in).
class Player {
  constructor(sampleRate) {
    this.ctx = new AudioContext({ sampleRate });
    this.nextTime = 0;
    this.sources = new Set();
    this.onIdle = null;
  }
  play(int16) {
    const f32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) f32[i] = int16[i] / 0x8000;
    const buf = this.ctx.createBuffer(1, f32.length, this.ctx.sampleRate);
    buf.copyToChannel(f32, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    // small lead time on the first chunk avoids an audible click/underrun
    const start = Math.max(this.nextTime, this.ctx.currentTime + 0.03);
    src.start(start);
    this.nextTime = start + buf.duration;
    this.sources.add(src);
    src.onended = () => {
      this.sources.delete(src);
      if (!this.sources.size && this.onIdle) this.onIdle();
    };
  }
  get playing() { return this.sources.size > 0; }
  flush() {
    for (const s of this.sources) { try { s.stop(); } catch (_) { /* not started yet or already ended */ } }
    this.sources.clear();
    this.nextTime = 0;
  }
  close() { this.flush(); this.ctx.close(); }
}

// ---------------------------------------------------------------- session
class Session {
  constructor(resume = null, attempt = 0) {
    this.resume = resume;   // stored conversation to continue, or null for a new one
    this.attempt = attempt; // > 0: automatic reconnect after a dropped connection
    this.cid = null;
    this.userStopped = false;
    this.textOnly = false;  // no microphone: answers are typed
    this.keepAlive = null;
    this.liveSince = 0;
    this.ws = null;
    this.player = null;
    this.mic = null;
    this.captureCtx = null;
    this.dropUpToTurn = -1;   // audio of turns <= this is discarded (interrupted)
    this.currentTurn = -1;
    this.agentBubbles = new Map();
    this.partialBubble = null;
    this.bargeIn = true;
    this.pushToTalk = false;  // setting; the mic is only sent while the button is held
    this.talking = false;
    this.releaseTimer = null;
    this.ended = false;
  }

  async start() {
    setCall("connecting");
    try {
      // Browser-side echo cancellation + noise suppression are essential:
      // without them the agent hears (and interrupts) itself on speakers.
      this.mic = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
    } catch (e) {
      // Still usable: the founder types, the agent still speaks.
      this.textOnly = true;
      banner("Kein Mikrofonzugriff – Sie können Ihre Antworten unten eintippen.", "info");
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const params = new URLSearchParams();
    if (this.resume) params.set("resume", this.resume.id);
    if (this.attempt) params.set("reconnect", "1");
    this.ws = new WebSocket(`${proto}://${location.host}/ws${params.size ? "?" + params : ""}`);
    this.ws.binaryType = "arraybuffer";
    this.ws.onmessage = (ev) => (typeof ev.data === "string" ? this.onEvent(JSON.parse(ev.data)) : this.onAudio(ev.data));
    this.ws.onclose = (ev) => this.onClose(ev);
  }

  onClose(ev) {
    // A connection that ran for a while earns a fresh set of attempts; one that
    // fails right after connecting does not, so a broken setup cannot loop.
    const attempt = Date.now() - this.liveSince > 30000 ? 0 : this.attempt;
    const dropped = ev.code === CLOSE_RECONNECT || ev.code === 1006;
    this.cleanup();
    if (this.userStopped || !this.cid || !dropped) {
      if (!this.cid && !this.userStopped && ev.code === 1006) banner("Server nicht erreichbar – läuft app.py?");
      return;
    }
    if (attempt < MAX_RECONNECTS) reconnect(this.cid, attempt + 1);
    else banner("Verbindung verloren. Das Gespräch ist gespeichert und lässt sich im Verlauf fortsetzen.");
  }

  sendText(text) {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    if (this.player?.playing) this.interrupt();
    this.ws.send(JSON.stringify({ type: "text", text }));
  }

  async startCapture() {
    if (this.textOnly) {
      // Speech recognition still runs (the founder may get a microphone back
      // after a reconnect); 100 ms of silence keeps its session alive.
      const silence = new Int16Array(1600).buffer;
      this.keepAlive = setInterval(() => this.ws?.readyState === WebSocket.OPEN && this.ws.send(silence), 100);
      return;
    }
    this.captureCtx = new AudioContext();
    await this.captureCtx.audioWorklet.addModule("/static/capture-worklet.js");
    const source = this.captureCtx.createMediaStreamSource(this.mic);
    const node = new AudioWorkletNode(this.captureCtx, "capture-processor");
    const silence = new Int16Array(800).buffer;
    node.port.onmessage = ({ data }) => {
      if (this.ws?.readyState !== WebSocket.OPEN || this.ended) return;
      // Push-to-talk: silence unless the button is held. Without barge-in we
      // are half-duplex: silence while the agent speaks. Silence keeps the STT
      // session alive, but it cannot hear the echo.
      const muted = this.pushToTalk ? !this.talking : !this.bargeIn && this.player?.playing;
      this.ws.send(muted ? silence : data.pcm);
      $("#orbLevel").style.transform = `scale(${1 + Math.min(1, (muted ? 0 : data.rms) * 8)})`;
    };
    source.connect(node);
  }

  onAudio(buf) {
    const turn = new DataView(buf).getUint32(0, true);
    if (turn <= this.dropUpToTurn || !this.player) return;
    this.player.play(new Int16Array(buf, 4));
    setState("speaking");
  }

  pressTalk() {
    if (!this.pushToTalk || this.ended) return;
    clearTimeout(this.releaseTimer);
    if (this.talking) return;
    this.talking = true;
    if (this.player?.playing) this.interrupt();  // pressing is an explicit barge-in
    setPtt("talking");
    setState("listening");
  }

  releaseTalk() {
    if (!this.talking) return;
    setPtt("ready");
    clearTimeout(this.releaseTimer);
    this.releaseTimer = setTimeout(() => {
      this.talking = false;
      // Ends the turn now; the server forwards it to AssemblyAI after the last frame.
      if (this.ws?.readyState === WebSocket.OPEN && !this.ended) this.ws.send(JSON.stringify({ type: "end_turn" }));
    }, PTT_TAIL_MS);
  }

  interrupt() {
    if (!this.player?.playing && this.currentTurn < 0) return;
    this.player?.flush();
    this.dropUpToTurn = this.currentTurn;
    this.agentBubbles.get(this.currentTurn)?.classList.add("interrupted");
    this.ws.send(JSON.stringify({ type: "interrupt" }));
  }

  onEvent(ev) {
    switch (ev.type) {
      case "session_started":
        this.cid = ev.conversation_id;
        this.liveSince = Date.now();
        if (this.attempt) banner("Wieder verbunden.", "ok");
        else if (!this.textOnly) hideBanner();
        setTextInput(true);
        this.bargeIn = ev.barge_in;
        this.pushToTalk = ev.push_to_talk && !this.textOnly;
        this.player = new Player(ev.sample_rate);
        this.player.onIdle = () => !this.ended && setState("listening");
        clearTranscript();
        resetSidePanel();
        if (this.resume) showResumed(this.resume, this.attempt > 0);
        this.startCapture().then(() => { setCall("live"); if (this.pushToTalk) setPtt("ready"); });
        break;
      case "stt_partial": {
        if (!this.partialBubble) this.partialBubble = addBubble("user", "", "partial");
        this.partialBubble.querySelector(".text").textContent = ev.text;
        scrollDown();
        if (this.bargeIn && this.player?.playing && ev.text.trim().split(/\s+/).length >= BARGE_IN_MIN_WORDS) {
          this.interrupt();
        }
        setState("listening");
        break;
      }
      case "stt_output":
        if (ev.typed) {
          addBubble("user", ev.text).querySelector(".meta").textContent = "getippt";
        } else if (this.partialBubble) {
          this.partialBubble.classList.remove("partial");
          this.partialBubble.querySelector(".text").textContent = ev.text;
          this.partialBubble = null;
        } else addBubble("user", ev.text);
        if (this.player?.playing) this.interrupt();
        setState("thinking");
        break;
      case "agent_turn_start":
        // A newer turn supersedes anything still playing from an older one.
        if (this.currentTurn >= 0 && ev.turn_id > this.currentTurn) {
          this.player?.flush();
          this.dropUpToTurn = Math.max(this.dropUpToTurn, this.currentTurn);
        }
        this.currentTurn = ev.turn_id;
        break;
      case "agent_chunk": {
        let b = this.agentBubbles.get(ev.turn_id);
        if (!b) { b = addBubble("agent", ""); this.agentBubbles.set(ev.turn_id, b); }
        b.querySelector(".text").textContent += ev.text;
        scrollDown();
        break;
      }
      case "agent_turn_end":
        if (ev.interrupted) this.agentBubbles.get(ev.turn_id)?.classList.add("interrupted");
        break;
      case "metrics": {
        const b = this.agentBubbles.get(ev.turn_id);
        const txt = `Ton nach ${ev.first_audio_ms} ms · Text nach ${ev.llm_first_token_ms ?? "–"} ms`;
        if (b) b.querySelector(".meta").replaceChildren(icon("timer"), txt);
        $("#latency").textContent = "Letzte Antwort: " + txt;
        break;
      }
      case "dossier":
        renderDossier(ev.dossier);
        break;
      case "research":
        renderResearchEvent(ev);
        break;
      case "profile_saved":
        renderProfile(ev.profile, ev.source);
        break;
      case "session_ended":
        if (ev.reconnect) break;  // a reconnect follows; the new session shows the state
        if (ev.dossier) renderDossier(ev.dossier);
        if (ev.profile) renderProfile(ev.profile, ev.profile_source);
        banner("Gespräch inkl. Gesprächsstand und Ergebnis im Verlauf gespeichert.", "ok");
        break;
      case "error":
        // Server messages are complete German sentences meant for the user.
        if (ev.recoverable) banner(`${ev.message} Verbinde neu …`, "info");
        else banner(ev.message);
        break;
    }
  }

  stop() {
    this.userStopped = true;
    this.ended = true;
    this.player?.flush();
    this.mic?.getTracks().forEach((t) => t.stop());
    if (this.ws?.readyState === WebSocket.OPEN) {
      setCall("saving");
      this.ws.send(JSON.stringify({ type: "stop" }));  // server finalizes, then closes
    } else this.cleanup();
  }

  cleanup() {
    this.ended = true;
    clearInterval(this.keepAlive);
    clearTimeout(this.releaseTimer);
    this.talking = false;
    setPtt("off");
    setTextInput(false);
    this.mic?.getTracks().forEach((t) => t.stop());
    this.captureCtx?.close().catch(() => {});
    this.player?.close();
    this.player = null;
    setCall("idle");
    setState("idle");
    session = null;
  }
}

let session = null;
$("#callBtn").addEventListener("click", () => {
  if (!session) startSession();
  else if (!session.ended) session.stop();
});

function startSession(resume = null, attempt = 0) {
  activeCatalog = resume?.settings.question_catalog || null;
  session = new Session(resume, attempt);
  session.start();
}

// Automatic reconnect: resume the same conversation (the server waits until
// the dropped session has saved its state). Backoff 1 s, 2 s, 4 s.
async function reconnect(cid, attempt) {
  banner(`Verbindung unterbrochen – verbinde neu (Versuch ${attempt} von ${MAX_RECONNECTS}) …`, "info");
  await sleep(1000 * 2 ** (attempt - 1));
  if (session) return; // the user started something else meanwhile
  try {
    const r = await fetch(`/api/conversations/${cid}`);
    if (!r.ok) throw new Error(r.status);
    startSession(await r.json(), attempt);
  } catch (_) {
    if (attempt < MAX_RECONNECTS) reconnect(cid, attempt + 1);
    else banner("Verbindung verloren. Das Gespräch ist gespeichert und lässt sich im Verlauf fortsetzen.");
  }
}

function setTextInput(on) {
  $("#textInput").disabled = !on;
  $("#textForm button").disabled = !on;
}
$("#textForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("#textInput").value.trim();
  if (!text || !session || session.ended) return;
  session.sendText(text);
  $("#textInput").value = "";
});

// Fill the live view with what was said and found so far, so it continues
// visibly where the conversation stopped.
function showResumed(c, reconnected = false) {
  renderMessages(c, $("#transcript"));
  $("#transcript").append(el("div", "divider", reconnected ? "Verbindung wiederhergestellt" : "Gespräch fortgesetzt"));
  scrollDown();
  if (c.dossier) renderDossier(c.dossier);
  if (c.research?.length) {
    $("#researchBox").classList.remove("hidden");
    for (const r of c.research) $("#research").prepend(researchCard(r));
  }
  if (c.profile) renderProfile(c.profile, c.profile_source);
}

async function resumeConversation(id) {
  if (session) return banner("Bitte zuerst das laufende Gespräch beenden.");
  const c = await (await fetch(`/api/conversations/${id}`)).json();
  document.querySelector('.tab[data-view="talk"]').click();
  startSession(c);
}

function setCall(mode) {
  const btn = $("#callBtn");
  btn.dataset.mode = mode;
  btn.disabled = mode === "connecting" || mode === "saving";
  $("#callLabel").textContent = { idle: "Gespräch starten", connecting: "Verbinde…", live: "Gespräch beenden",
    saving: "Speichere Ergebnis…" }[mode];
  $("#callIcon").innerHTML = mode === "live" || mode === "saving" ? ICONS.stop : ICONS.mic;
  if (mode === "live") setState("speaking");
}

// Push-to-talk button: off (hidden) | ready | talking
function setPtt(mode) {
  const btn = $("#pttBtn");
  btn.classList.toggle("hidden", mode === "off");
  btn.classList.toggle("talking", mode === "talking");
  btn.setAttribute("aria-pressed", mode === "talking");
  btn.querySelector(".ptt-icon").innerHTML = ICONS.mic;
  $("#pttLabel").textContent = mode === "talking" ? "Loslassen zum Senden" : "Halten zum Sprechen";
  btn.querySelector(".kbd-hint").classList.toggle("hidden", mode === "talking");
}

const pttBtn = $("#pttBtn");
pttBtn.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  pttBtn.setPointerCapture(e.pointerId);  // release fires even if the pointer slides off
  session?.pressTalk();
});
for (const type of ["pointerup", "pointercancel"]) pttBtn.addEventListener(type, () => session?.releaseTalk());
pttBtn.addEventListener("contextmenu", (e) => e.preventDefault());  // long press on touch
// Space bar, except while typing in a field.
const typing = (t) => t.closest?.("input, textarea, select, [contenteditable]");
document.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || !session?.pushToTalk || typing(e.target)) return;
  e.preventDefault();  // no page scroll, no click on a focused button
  if (!e.repeat) session.pressTalk();
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space" && session?.talking) { e.preventDefault(); session.releaseTalk(); }
});
window.addEventListener("blur", () => session?.releaseTalk());  // key-up is lost when the window loses focus

function setState(state) {
  $("#orb").className = "orb " + state;
  $("#stateLabel").textContent = { idle: "Bereit", listening: "Hört zu", thinking: "Denkt nach…",
    speaking: `${settings?.agent_name || "Agent"} spricht` }[state];
}

// ---------------------------------------------------------------- transcript
function clearTranscript() { $("#transcript").innerHTML = ""; }
function scrollDown() { const t = $("#transcript"); t.scrollTop = t.scrollHeight; }

function addBubble(role, text, extraCls = "", time = new Date(), container = $("#transcript")) {
  const who = role === "user" ? "Gründer" : role === "agent" ? (settings?.agent_name || "Agent") : "Tool";
  const b = el("div", `bubble ${role} ${extraCls}`);
  const head = el("div", "who");
  const name = el("span", "", who);
  if (role === "tool") name.prepend(icon("tool"));
  head.append(name, el("span", "time", time.toLocaleTimeString("de-DE", { hour: "2-digit", minute: "2-digit", second: "2-digit" })));
  b.append(head, el("div", "text", text), el("div", "meta"));
  container.append(b);
  scrollDown();
  return b;
}

// ---------------------------------------------------------------- dossier & profile
function resetSidePanel() {
  renderDossier(null);
  $("#profileBox").classList.add("hidden");
  $("#researchBox").classList.add("hidden");
  $("#research").innerHTML = "";
  pendingResearch = 0;
}

// ---------------------------------------------------------------- web research
let pendingResearch = 0;

function researchCard(r) {
  const card = el("div", "research-item");
  const head = el("div", "muted small research-head");
  head.append(icon(r.kind === "agent" ? "tool" : "search"),
    `${r.kind === "agent" ? "Vom Agent im Gespräch gesucht" : "Hintergrundsuche"} · „${r.query}“`);
  card.append(head);
  if (r.summary) card.append(el("div", "research-summary", r.summary));
  if (r.sources?.length) {
    const ul = el("ul", "sources");
    for (const s of r.sources) {
      const li = el("li");
      const a = el("a", "", s.title);
      a.href = s.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      li.append(a);
      ul.append(li);
    }
    card.append(ul);
  }
  return card;
}

function renderResearchEvent(ev) {
  $("#researchBox").classList.remove("hidden");
  if (ev.status === "running") pendingResearch++;
  else pendingResearch = Math.max(0, pendingResearch - 1);
  $("#researchStatus").textContent = pendingResearch ? "sucht…" : "";
  if (ev.status === "done") $("#research").prepend(researchCard(ev.result));
  if (ev.status === "error") $("#research").prepend(el("div", "muted small", `Suche fehlgeschlagen: ${ev.query}`));
}

function renderDossier(d, list = $("#dossier"), header = $("#dossierHeader"), catalog = activeCatalog || settings?.question_catalog) {
  const states = Object.fromEntries((d?.topics || []).map((t) => [t.topic_id, t]));
  list.innerHTML = "";
  for (const topic of catalog || []) {
    const st = states[topic.id] || { status: "offen", follow_ups: 0, notes: "" };
    const li = el("li", "topic " + st.status.replace("ä", "ae"));
    const top = el("div", "topic-head");
    top.append(el("span", "topic-label", topic.label), el("span", "chip " + st.status.replace("ä", "ae"), STATUS_LABEL[st.status]));
    li.append(top);
    // The tracker writes notes as "Fakt; Fakt; …" – one fact per line reads better.
    if (st.notes) li.append(el("div", "notes", st.notes.split(/\s*;\s*/).filter(Boolean).join("\n")));
    if (st.follow_ups) li.append(el("div", "muted small", `${st.follow_ups}× nachgehakt`));
    list.append(li);
  }
  if (d) {
    header.textContent = [d.startup_name, d.sector, d.stage].filter(Boolean).join(" · ") || "Gespräch läuft…";
  } else header.textContent = "Wird nach der ersten Antwort gefüllt.";
}

function renderProfile(p, source, box = $("#profileBox"), dl = $("#profile"), chip = $("#profileSource")) {
  if (!p) return;
  box.classList.remove("hidden");
  chip.textContent = { agent: "vom Agent gespeichert", edited: "bearbeitet" }[source] || "automatisch extrahiert";
  dl.innerHTML = "";
  for (const [k, label] of Object.entries(PROFILE_LABELS)) {
    let v = p[k];
    if (Array.isArray(v)) v = v.length ? v.join(" · ") : "—";
    if (!v) continue;
    dl.append(el("dt", "", label), el("dd", "", v));
  }
}

// ---------------------------------------------------------------- history
const NOT_DISCUSSED = "nicht besprochen"; // placeholder in results, see schemas.NOT_DISCUSSED
const known = (v) => (v && v.trim().toLowerCase() !== NOT_DISCUSSED ? v : null);
const startupName = (c) => c.startup_name || known(c.profile?.startup_name) || known(c.dossier?.startup_name);
let historyItems = [];
let activeHistoryId = null;

async function loadHistory() {
  const q = $("#historySearch").value.trim();
  historyItems = await (await fetch(`/api/conversations?q=${encodeURIComponent(q)}`)).json();
  renderHistoryList();
}

function renderHistoryList() {
  const list = $("#historyList");
  list.innerHTML = "";
  if (!historyItems.length) {
    list.append(el("li", "empty", $("#historySearch").value.trim() ? "Keine Treffer." : "Noch keine Gespräche."));
  }
  for (const c of historyItems) {
    const li = el("li", "history-item" + (c.id === activeHistoryId ? " active" : ""));
    const when = new Date(c.started_at).toLocaleString("de-DE", { dateStyle: "medium", timeStyle: "short" });
    const top = el("div", "h-top");
    top.append(el("span", "h-title", c.startup_name || "Unbenanntes Startup"));
    li.append(top);
    const what = [c.sector, c.stage].filter(Boolean).join(" · ");
    if (what) li.append(el("div", "small h-what", what));
    li.append(el("div", "muted small", `${when} · ${c.n_messages} Beiträge · ${c.topics_done} Themen geklärt`
      + `${c.ended_at ? "" : " · nicht beendet"}`));
    li.addEventListener("click", () => {
      activeHistoryId = c.id;
      list.querySelectorAll(".history-item").forEach((x) => x.classList.toggle("active", x === li));
      showConversation(c.id);
    });
    list.append(li);
  }
}

let searchTimer = null;
$("#historySearch").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(loadHistory, 250);
});

function latencySummary(metrics) {
  const audio = (metrics || []).map((m) => m.audio_ms).filter((v) => v != null).sort((a, b) => a - b);
  if (!audio.length) return null;
  return `Antwortzeit Median ${audio[Math.floor((audio.length - 1) / 2)]} ms, max. ${audio.at(-1)} ms`;
}

async function showConversation(id) {
  const r = await fetch(`/api/conversations/${id}`);
  const box = $("#historyDetail");
  if (!r.ok) { box.innerHTML = '<div class="empty">Gespräch nicht gefunden.</div>'; return; }
  const c = await r.json();
  box.innerHTML = "";
  const head = el("div", "detail-head");
  const started = new Date(c.started_at).toLocaleString("de-DE");
  const meta = [started, `Agent: ${c.settings.agent_name}`, `Ton: ${c.settings.tone}`, latencySummary(c.metrics)];
  head.append(nameEditor(c), el("div", "muted small", meta.filter(Boolean).join(" · ")));

  const cont = el("button", "small-btn", "Gespräch fortsetzen");
  cont.onclick = () => resumeConversation(id);
  const del = el("button", "small-btn ghost danger", "Löschen");
  del.onclick = async () => {
    if (!confirm("Gespräch endgültig löschen?")) return;
    await fetch(`/api/conversations/${id}`, { method: "DELETE" });
    box.innerHTML = '<div class="empty">Gelöscht.</div>';
    activeHistoryId = null;
    loadHistory();
  };
  const actions = el("div", "detail-actions");
  actions.append(cont, exportMenu(c), del);
  head.append(actions);
  box.append(head);

  if (c.dossier) {
    const dbox = el("div", "history-dossier");
    const header = el("div", "muted small");
    const list = el("ul", "dossier");
    dbox.append(el("h3", "", "Gesprächsstand"), header, list);
    box.append(dbox);
    renderDossier(c.dossier, list, header, c.settings.question_catalog);
  }
  if (c.research?.length) {
    const rbox = el("div", "research");
    rbox.append(el("h3", "", "Web-Recherche"));
    for (const res of c.research) rbox.append(researchCard(res));
    box.append(rbox);
  }
  const t = el("div", "transcript history-transcript");
  box.append(el("h3", "", "Transkript"), t);
  renderMessages(c, t, true);
}

// Title with an inline rename, e.g. when speech recognition misheard the name.
function nameEditor(c) {
  const box = el("div", "name-edit");
  const title = el("h3", "", startupName(c) || "Unbenanntes Startup");
  const btn = el("button", "link-btn", "Umbenennen");
  btn.setAttribute("aria-label", "Startup umbenennen");
  box.append(title, btn);
  btn.onclick = () => {
    const form = el("form", "name-form");
    const input = el("input");
    input.value = startupName(c) || "";
    input.maxLength = 120;
    input.required = true;
    input.setAttribute("aria-label", "Name des Startups");
    const save = el("button", "small-btn", "Speichern");
    const cancel = el("button", "small-btn ghost", "Abbrechen");
    cancel.type = "button";
    form.append(input, save, cancel);
    box.replaceChildren(form);
    input.focus();
    input.select();
    const close = () => box.replaceChildren(title, btn);
    cancel.onclick = close;
    input.addEventListener("keydown", (e) => e.key === "Escape" && close());
    form.onsubmit = async (e) => {
      e.preventDefault();
      const r = await fetch(`/api/conversations/${c.id}/name`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: input.value.trim() }) });
      if (!r.ok) return banner((await r.json().catch(() => ({}))).detail || "Name konnte nicht gespeichert werden.");
      showConversation(c.id);
      loadHistory();
    };
  };
  return box;
}

// One "Exportieren" menu instead of three more buttons in the header.
function exportMenu(c) {
  const menu = el("details", "menu");
  menu.append(el("summary", "small-btn ghost", "Exportieren"));
  const items = el("div", "menu-items");
  const pdf = el("a", "", "Bericht drucken / als PDF");
  pdf.href = `/report/${c.id}`;
  pdf.target = "_blank";
  pdf.rel = "noopener";
  const json = el("button", "", "Rohdaten als JSON");
  json.onclick = () => {
    const a = el("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(c, null, 2)], { type: "application/json" }));
    a.download = `gespraech-${(startupName(c) || c.id).replace(/[^\p{L}\p{N}]+/gu, "_")}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  items.append(pdf, json);
  items.addEventListener("click", () => menu.removeAttribute("open"));
  menu.append(items);
  return menu;
}

function renderMessages(c, container, editable = false) {
  const latency = Object.fromEntries((c.metrics || []).map((m) => [m.turn, m]));
  for (const m of c.messages) {
    if (m.meta?.name === "save_startup_profile") continue;  // older conversations: tool notice, shown as the result
    if (m.role === "note") {
      container.append(el("div", "divider", `${m.content} · ${new Date(m.created_at).toLocaleString("de-DE")}`));
      continue;
    }
    const b = addBubble(m.role, m.content, m.meta?.interrupted ? "interrupted" : "", new Date(m.created_at), container);
    if (m.role === "agent") b.querySelector(".who span").textContent = c.settings.agent_name;
    const meta = b.querySelector(".meta");
    const lat = m.role === "agent" ? latency[m.meta?.turn] : null;
    if (lat) meta.append(icon("timer"), `Ton nach ${lat.audio_ms} ms · Text nach ${lat.llm_ms ?? "–"} ms `);
    if (m.meta?.typed) meta.append("getippt ");
    if (m.meta?.edited) {
      const tag = el("span", "edited", "bearbeitet ");
      tag.title = `Ursprünglich: ${m.meta.original}`;
      meta.append(tag);
    }
    if (editable && m.id && m.role === "user") makeEditable(b, m, c.id);  // only the founder's words can be misheard
  }
}

// Correct a founder message in place, e.g. a speech recognition error.
function makeEditable(bubble, m, cid) {
  const btn = el("button", "link-btn", "Bearbeiten");
  bubble.querySelector(".meta").append(btn);
  btn.onclick = () => {
    const text = bubble.querySelector(".text");
    const ta = el("textarea", "edit-area");
    ta.value = m.content;
    ta.rows = Math.min(8, Math.ceil(m.content.length / 60) + 1);
    const bar = el("div", "edit-bar");
    const save = el("button", "small-btn", "Speichern");
    const cancel = el("button", "small-btn ghost", "Abbrechen");
    bar.append(save, cancel);
    text.replaceWith(ta);
    ta.after(bar);
    btn.hidden = true;
    ta.focus();
    const close = () => { ta.replaceWith(text); bar.remove(); btn.hidden = false; };
    cancel.onclick = close;
    save.onclick = async () => {
      const v = ta.value.trim();
      if (!v) return;
      const r = await fetch(`/api/conversations/${cid}/messages/${m.id}`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: v }) });
      if (!r.ok) return banner("Beitrag konnte nicht gespeichert werden.");
      m.content = v;
      text.textContent = v;
      close();
      if (!bubble.querySelector(".edited")) btn.before(el("span", "edited", "bearbeitet "));
    };
  };
}

// ---------------------------------------------------------------- settings
const form = $("#settingsForm");

function catalogToText(cat) { return cat.map((t) => [t.id, t.label, t.description].join(" | ")).join("\n"); }
function textToCatalog(text) {
  return text.split("\n").map((l) => l.trim()).filter(Boolean).map((l, i) => {
    const [id, label, ...desc] = l.split("|").map((s) => s.trim());
    return label ? { id: id || `topic${i}`, label, description: desc.join(" | ") }
                 : { id: `topic${i}`, label: id, description: "" };
  });
}

function fillForm(s) {
  for (const [k, v] of Object.entries(s)) {
    const input = form.elements[k];
    if (!input) continue;
    if (k === "question_catalog") input.value = catalogToText(v);
    else if (input.type === "checkbox") input.checked = v;
    else input.value = v;
  }
  $("#agentNameHint").textContent = s.agent_name;
}

async function loadVoices(language, selected) {
  const sel = $("#voiceSelect");
  sel.innerHTML = "";
  try {
    const voices = await (await fetch(`/api/voices?language=${language}`)).json();
    if (selected && !voices.some((v) => v.id === selected)) voices.unshift({ id: selected, name: `Aktuell (${selected.slice(0, 8)}…)` });
    if (!voices.length) sel.append(el("option", "", "Keine Stimmen (CARTESIA_API_KEY?)"));
    for (const v of voices) {
      const o = el("option", "", v.name);
      o.value = v.id;
      o.title = v.description;
      sel.append(o);
    }
    if (selected) sel.value = selected;
  } catch (_) {
    sel.append(el("option", "", "Stimmen konnten nicht geladen werden"));
  }
}

async function loadSettings() {
  const { settings: s, missing_keys } = await (await fetch("/api/settings")).json();
  settings = s;
  fillForm(s);
  loadVoices(s.language, s.voice_id);
  if (missing_keys.length) banner(`Fehlende API-Keys in .env: ${missing_keys.join(", ")}`);
}

form.elements.language.addEventListener("change", (e) => loadVoices(e.target.value, null));

async function saveSettings(payload) {
  const r = await fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  if (!r.ok) return banner("Einstellungen ungültig: " + (await r.text()));
  settings = await r.json();
  fillForm(settings);
  $("#settingsStatus").textContent = "Gespeichert – gilt ab dem nächsten Gespräch.";
  setTimeout(() => ($("#settingsStatus").textContent = ""), 3000);
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const f = form.elements;
  saveSettings({
    agent_name: f.agent_name.value.trim(), language: f.language.value, tone: f.tone.value.trim(),
    voice_id: f.voice_id.value, greeting: f.greeting.value, farewell: f.farewell.value, question_catalog: textToCatalog(f.question_catalog.value),
    max_follow_ups: Number(f.max_follow_ups.value), custom_instructions: f.custom_instructions.value,
    barge_in: f.barge_in.checked, push_to_talk: f.push_to_talk.checked, web_research: f.web_research.checked,
  });
});
$("#resetBtn").addEventListener("click", () => saveSettings({ voice_id: form.elements.voice_id.value }));

setCall("idle");
loadSettings().then(() => renderDossier(null));
