"""Shareable report of one conversation as a printable HTML page.

PDF is the browser's "print → save as PDF" on that page – no PDF library to
install, and the result looks like the page. The content is built as a list
of blocks first, which keeps the layout code separate from what goes in.
"""

from __future__ import annotations

import html
import statistics
from datetime import datetime

from schemas import known

PROFILE_LABELS = {
    "sector": "Sektor", "stage": "Phase", "team": "Team", "product": "Produkt", "traction": "Traktion",
    "market": "Markt", "competition": "Wettbewerb", "funding_need": "Finanzierungsbedarf",
    "planned_round": "Geplante Runde", "next_step": "Nächster Schritt",
}
SOURCE_LABELS = {"agent": "vom Agent gespeichert", "auto_extraction": "automatisch extrahiert", "edited": "bearbeitet"}


def _when(iso: str | None) -> str:
    return datetime.fromisoformat(iso).astimezone().strftime("%d.%m.%Y, %H:%M") if iso else "–"


def _time(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone().strftime("%H:%M:%S")


def title(conv: dict) -> str:
    return (conv.get("startup_name") or known((conv.get("profile") or {}).get("startup_name"))
            or known((conv.get("dossier") or {}).get("startup_name")) or "Unbenanntes Startup")


def latency_summary(metrics: list[dict]) -> str | None:
    audio = [m["audio_ms"] for m in metrics if m.get("audio_ms") is not None]
    if not audio:
        return None
    return (f"{len(audio)} Antworten · Median {round(statistics.median(audio))} ms · "
            f"langsamste {max(audio)} ms bis zum ersten Ton")


def blocks(conv: dict) -> list[tuple]:
    """The report as (kind, ...) tuples: h1, meta, h2, p, kv, list, links, msg."""
    s = conv["settings"]
    out: list[tuple] = []
    out.append(("h1", title(conv)))
    duration = ""
    if conv.get("ended_at"):
        minutes = (datetime.fromisoformat(conv["ended_at"]) - datetime.fromisoformat(conv["started_at"])).seconds // 60
        duration = f" · Dauer {minutes} min" if minutes else " · Dauer unter 1 min"
    out.append(("meta", f"Erstgespräch vom {_when(conv['started_at'])}{duration} · Agent: {s.get('agent_name', '–')}"))

    if p := conv.get("profile"):
        out.append(("h2", "Ergebnis"))
        out.append(("p", p.get("summary", "")))
        out.append(("kv", [(label, p[k]) for k, label in PROFILE_LABELS.items() if p.get(k)]))
        if p.get("open_questions"):
            out.append(("list", "Offene Punkte", p["open_questions"]))
        source = conv.get("profile_source")
        out.append(("meta", f"Quelle: {SOURCE_LABELS.get(source or '', source or '–')}"))

    if d := conv.get("dossier"):
        labels = {t["id"]: t["label"] for t in s.get("question_catalog", [])}
        rows = [(f"{labels.get(t['topic_id'], t['topic_id'])} ({t['status']})", t.get("notes") or "–")
                for t in d["topics"]]
        out += [("h2", "Gesprächsstand"), ("kv", rows)]

    if conv.get("research"):
        out.append(("h2", "Web-Recherche"))
        for r in conv["research"]:
            out.append(("p", f"„{r['query']}“: {r.get('summary', '')}"))
            if r.get("sources"):
                out.append(("links", [(x["title"], x["url"]) for x in r["sources"]]))

    if summary := latency_summary(conv.get("metrics") or []):
        out += [("h2", "Antwortzeiten"), ("p", summary)]

    out.append(("h2", "Transkript"))
    for m in conv["messages"]:
        if m["role"] == "note":
            out.append(("meta", f"— {m['content']} ({_when(m['created_at'])}) —"))
        elif m["role"] in ("user", "agent"):
            who = "Gründer" if m["role"] == "user" else s.get("agent_name", "Agent")
            out.append(("msg", who, _time(m["created_at"]), m["content"]))
    return out


PRINT_CSS = """
body { font: 15px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; color: #1b1f24; max-width: 760px;
       margin: 32px auto; padding: 0 16px; }
h1 { font-size: 28px; line-height: 1.2; letter-spacing: -0.01em; margin: 0 0 4px; }
h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .07em; color: #6b7280; margin: 28px 0 8px;
     padding-top: 12px; border-top: 1px solid #e5e7eb; }
.meta { color: #6b7280; font-size: 13px; }
dl { display: grid; grid-template-columns: 180px 1fr; gap: 4px 16px; margin: 0; }
dt { color: #6b7280; } dd { margin: 0; }
.msg { margin: 6px 0; } .msg b { font-weight: 600; } .msg .t { color: #6b7280; font-size: 12px; }
a { color: #1f4e79; word-break: break-word; }
.print { position: fixed; top: 16px; right: 16px; border: 0; border-radius: 8px; padding: 10px 16px;
         background: #1f4e79; color: #fff; font: inherit; font-weight: 600; cursor: pointer; }
@media (max-width: 600px) { dl { grid-template-columns: 1fr; } dd { margin-bottom: 6px; } }
@media print { .print { display: none; } body { margin: 0; } h2 { break-after: avoid; } .msg { break-inside: avoid; } }
"""


# Same sound-wave logo as the app.
FAVICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
           "stroke='%231f4e79' stroke-width='2.5' stroke-linecap='round'%3E%3Cpath d='M2 10v3M6 6v11M10 3v18M14 8v7"
           "M18 5v13M22 10v3'/%3E%3C/svg%3E")


def to_html(conv: dict) -> str:
    e = html.escape
    parts: list[str] = []
    for b in blocks(conv):
        kind = b[0]
        if kind == "h1":
            parts.append(f"<h1>{e(b[1])}</h1>")
        elif kind == "h2":
            parts.append(f"<h2>{e(b[1])}</h2>")
        elif kind == "p":
            parts.append(f"<p>{e(b[1])}</p>")
        elif kind == "meta":
            parts.append(f'<p class="meta">{e(b[1])}</p>')
        elif kind == "kv":
            parts.append("<dl>" + "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in b[1]) + "</dl>")
        elif kind == "list":
            parts.append(f"<p><b>{e(b[1])}</b></p><ul>" + "".join(f"<li>{e(x)}</li>" for x in b[2]) + "</ul>")
        elif kind == "links":
            parts.append("<ul>" + "".join(f'<li><a href="{e(u)}" rel="noopener noreferrer">{e(t)}</a></li>'
                                          for t, u in b[1] if u.startswith(("https://", "http://"))) + "</ul>")
        elif kind == "msg":
            parts.append(f'<p class="msg"><b>{e(b[1])}</b> <span class="t">{e(b[2])}</span><br>{e(b[3])}</p>')
    return f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bericht: {e(title(conv))}</title><link rel="icon" href="{FAVICON}"><style>{PRINT_CSS}</style></head>
<body><button class="print" onclick="print()">Drucken / als PDF speichern</button>
{"".join(parts)}
</body></html>"""
