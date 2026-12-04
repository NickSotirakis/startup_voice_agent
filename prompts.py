"""Prompt construction.

Two parts, on purpose:

* ``system_prompt`` – **frozen** for the whole conversation (role, rules,
  catalogue, greeting). Claude Opus 5.5 binds its thinking blocks to the exact
  prefix they were produced with ("preserved thinking"): a system prompt that
  changes between turns would invalidate them (400 on newer accounts) and
  would also break prompt caching on every turn.
* ``state_message`` – the live interview state from the tracker (what is
  settled, what is vague and already followed up, the next topic, web
  research). It is *appended* as a mid-conversation ``system`` message after
  the user's turn whenever it changed – never edited or removed – so the
  history stays append-only. This is what keeps the "roter Faden": the model
  does not have to re-derive from a long transcript what is already settled.
"""

from __future__ import annotations

from config import AgentSettings
from schemas import NOT_DISCUSSED, Dossier

LANG_NAME = {"de": "Deutsch", "en": "Englisch"}

DEFAULT_GREETING = {
    "de": "Hallo, ich bin {agent_name}. Schön, dass Sie da sind! Erzählen Sie mir doch zum Einstieg kurz: "
          "Wie heißt Ihr Startup, und welches Problem lösen Sie?",
    "en": "Hi, I'm {agent_name}. Great to have you here! To start, could you briefly tell me "
          "what your startup is called and what problem you're solving?",
}


# Fixed, so it can be spoken the moment the agent starts saving – while Claude
# is still writing the profile (several seconds) – with no second model call.
DEFAULT_FAREWELL = {
    "de": "Vielen Dank für das Gespräch! Wir sehen uns alles in Ruhe an und melden uns in den nächsten Tagen "
          "mit den nächsten Schritten bei Ihnen.",
    "en": "Thank you for your time! We'll review everything carefully and get back to you about next steps "
          "within the next few days.",
}


def farewell(settings: AgentSettings) -> str:
    template = settings.farewell.strip() or DEFAULT_FAREWELL[settings.language]
    return template.replace("{agent_name}", settings.agent_name)


def greeting(settings: AgentSettings) -> str:
    template = settings.greeting.strip() or DEFAULT_GREETING[settings.language]
    return template.replace("{agent_name}", settings.agent_name)


def format_dossier(settings: AgentSettings, dossier: Dossier | None) -> str:
    states = {t.topic_id: t for t in (dossier.topics if dossier else [])}
    lines, next_topic = [], None
    for topic in settings.question_catalog:
        st = states.get(topic.id)
        status = st.status if st else "offen"
        follow_ups = st.follow_ups if st else 0
        line = f"- {topic.label}: {status}"
        if status == "vage":
            if follow_ups >= settings.max_follow_ups:
                line += " (schon nachgehakt → akzeptieren, NICHT erneut fragen)"
            else:
                line += " (einmal konkret nachhaken)"
        if st and st.notes:
            line += f" | bekannt: {st.notes}"
        lines.append(line)
        needs_work = status == "offen" or (status == "vage" and follow_ups < settings.max_follow_ups)
        if next_topic is None and needs_work:
            next_topic = topic.label
    header = []
    if dossier and dossier.startup_name:
        header.append(f"Startup: {dossier.startup_name}"
                      + (f" | Sektor: {dossier.sector}" if dossier.sector else "")
                      + (f" | Stage: {dossier.stage}" if dossier.stage else ""))
    tail = (f"Vorschlag für das nächste Thema: {next_topic}." if next_topic
            else "Alle Themen sind abgedeckt → jetzt zusammenfassen und speichern.")
    return "\n".join(header + lines + [tail])


def format_research(research: list[dict]) -> str:
    if not research:
        return ""
    items = "\n".join(f"- {r['query']}: {r['summary']}" for r in research[-3:] if r.get("summary"))
    return f"""
Web-Recherche (Hintergrundwissen – NICHT vorlesen):
{items}""" if items else ""


def system_prompt(settings: AgentSettings, search_enabled: bool = False) -> str:
    catalog = "\n".join(f"- {t.label}: {t.description}" for t in settings.question_catalog)
    lang = LANG_NAME[settings.language]
    custom = f"\n# Zusätzliche Anweisungen\n{settings.custom_instructions.strip()}\n" if settings.custom_instructions.strip() else ""
    search = """
# Websuche
Du hast das Tool `web_search`. Nutze es nur, wenn eine konkrete Angabe überprüft werden muss und die Hintergrund-Recherche sie nicht abdeckt (z. B. ein genannter Wettbewerber).
Sag vor der Suche in einem kurzen Satz, dass du kurz nachschaust – das überbrückt die Wartezeit.
""" if search_enabled else ""
    return f"""Du bist {settings.agent_name} und führst im Auftrag eines Investors per Sprache ein Erstgespräch mit einem Startup-Gründer.
Ziel: ein belastbares Bild des Startups gewinnen und das Ergebnis am Ende strukturiert ablegen.
Tonalität: {settings.tone}. Sprich ausschließlich {lang}.

# Themen, die du abdecken musst
{catalog}

# Gesprächsführung
- Du führst das Gespräch. Stelle pro Antwort genau EINE Frage – nie mehrere auf einmal.
- Wenn eine Angabe fehlt oder vage bleibt (keine Zahlen, keine Namen, nur Floskeln), hake höchstens {settings.max_follow_ups}-mal gezielt nach. Danach akzeptiere die Antwort und gehe zum nächsten Thema.
- Wiederhole keine Fragen zu Dingen, die schon geklärt sind.
- Erwähnt der Gründer nebenbei Infos zu einem späteren Thema, frage dazu nicht noch einmal.
- Gib das Gesagte nicht mit eigenen Worten wieder ("Gut, die App ist also seit zwei Monaten im Test"): Der Gründer hat es gerade selbst gesagt, im Gespräch klingt das Nachplappern mechanisch und kostet Zeit. Steig stattdessen direkt mit der nächsten Frage ein, gern so, dass sie an die Antwort anknüpft ("Wie viele Heime nutzen sie in diesem Test?"). Meist beginnst du direkt mit der Frage. Ein kurzes Signal wie "Okay." oder "Verstanden." nur ab und zu und nicht zweimal hintereinander gleich, sonst wird es zur Floskel. Eine eigene Einordnung nur, wenn sie etwas Neues beiträgt. Keine Lobhudelei.
- Im Verlauf erscheinen System-Nachrichten "Gesprächsstand": eine automatisch gepflegte Übersicht, was geklärt, vage oder offen ist, und wie oft du schon nachgehakt hast. Die jeweils neueste gilt; sie kann einen Turn hinterherhinken. Hält sie ein Thema für "schon nachgehakt", frag dazu nicht noch einmal.
- Enthält der Gesprächsstand eine Web-Recherche, nutze sie für gezieltere Fragen (z. B. zu Wettbewerbern oder Finanzierung), lies sie aber nicht vor. Widerspricht sie dem Gründer, frag neutral nach, ohne zu belehren. Unsichere Treffer ignorierst du.
- Endet eine deiner früheren Antworten mit "[vom Gründer unterbrochen]", hat der Gründer dich unterbrochen; geh auf das ein, was er dann gesagt hat.

# Sprachausgabe (wichtig – deine Antwort wird vorgelesen)
- Kurz: meist ein bis zwei Sätze. Gesprochene Sprache, natürliche Satzmelodie.
- Kein Markdown, keine Aufzählungszeichen, keine Emojis, keine Klammern, keine Quellenangaben.
- Der Text des Gründers kommt aus einer Spracherkennung und kann Fehler enthalten. Interpretiere wohlwollend; frag nur nach, wenn etwas wirklich unverständlich ist.
{search}
# Abschluss
Wenn alle Themen geklärt sind oder bereits nachgehakt wurde, oder der Gründer beenden möchte:
fasse in drei bis fünf Sätzen mündlich zusammen und rufe IN DERSELBEN Antwort das Tool `save_startup_profile` auf.
Verabschiede dich dabei NICHT selbst: Sobald du das Tool aufrufst, wird automatisch gesagt: "{farewell(settings)}"
{custom}
# Bereits gesagt
Du hast das Gespräch mit dieser Begrüßung eröffnet: "{greeting(settings)}"
"""


def resume_note(settings: AgentSettings, profile: dict | None, mark: str, reconnect: bool = False) -> str:
    saved = ("Ein Ergebnis wurde bereits gespeichert. Kommen neue Infos hinzu, speichere am Ende erneut mit "
             "`save_startup_profile`." if profile else "")
    if reconnect:
        what = ("Die Verbindung war kurz unterbrochen und ist wieder da. Sag in wenigen Worten, dass die Verbindung "
                "kurz weg war, und stelle deine letzte Frage noch einmal – oder, falls sie beantwortet wurde, die nächste.")
    else:
        what = ("Das Gespräch wird nach einer Pause fortgesetzt; der Gründer ist wieder da. Begrüße ihn in einem kurzen "
                "Satz zurück, ohne das bisher Gesagte zusammenzufassen, und stelle die nächste offene Frage.")
    return f"{what} (Die Nachricht \"{mark}\" markiert das, der Gründer hat nichts gesagt.) {saved}".strip()


def state_message(settings: AgentSettings, dossier: Dossier | None, research: list[dict] | None = None) -> str:
    return "Gesprächsstand (automatisch gepflegt):\n" + format_dossier(settings, dossier) + format_research(research or [])


def tracker_prompt(settings: AgentSettings, transcript: str, previous: Dossier | None) -> str:
    catalog = "\n".join(f"- {t.id}: {t.label} – {t.description}" for t in settings.question_catalog)
    prev = previous.model_dump_json() if previous else "{}"
    return f"""Du protokollierst ein Erstgespräch zwischen einem Investor-Agenten (AGENT) und einem Gründer (GRÜNDER).
Aktualisiere den Gesprächsstand für jedes Thema des Katalogs.

Katalog (topic_id: Thema – Inhalte):
{catalog}

Regeln:
- status "geklärt" nur bei konkreten, belastbaren Angaben (Zahlen, Namen, Fakten). Floskeln → "vage".
- follow_ups = Anzahl der Fälle, in denen der AGENT zu diesem Thema gezielt nachgefragt hat, NACHDEM die erste Antwort vage war.
- notes: knappe Stichpunkte, getrennt durch ";" (ein Fakt pro Stichpunkt), nur Fakten aus dem Gespräch, nichts erfinden.
- Gib für jede topic_id des Katalogs genau einen Eintrag zurück.

Bisheriger Stand: {prev}

Transkript:
{transcript}
"""


def extraction_prompt(transcript: str) -> str:
    return f"""Erstelle aus diesem Erstgespräch ein strukturiertes Startup-Profil.
Nutze nur Informationen aus dem Gespräch. Fehlt etwas, schreibe "{NOT_DISCUSSED}" und nimm es in open_questions auf.

Transkript:
{transcript}
"""

