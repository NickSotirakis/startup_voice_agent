"""Conversation history in SQLite.

Why SQLite: zero setup, a single file, transactional, and queryable – enough
for a single-instance demo and trivially swappable for Postgres later (the
schema is plain SQL). Messages are written as they happen rather than at the
end, so a crashed browser tab or server never loses a conversation.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from config import DATA_DIR
from schemas import known

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    settings    TEXT NOT NULL,
    dossier     TEXT,
    profile     TEXT,
    profile_source TEXT,
    research    TEXT,
    metrics     TEXT,       -- latency per agent turn (JSON list)
    startup_name TEXT       -- corrected by hand; wins over what tracker and extraction heard
);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    created_at      TEXT NOT NULL,
    role            TEXT NOT NULL,          -- user | agent | tool | note
    content         TEXT NOT NULL,
    meta            TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    """Synchronous on purpose: every call is a sub-millisecond local write.
    Wrapping them in threads would add more overhead than it saves."""

    def __init__(self, path: Path | str = DATA_DIR / "conversations.db"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        # Lightweight migration for databases created by earlier versions.
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(conversations)")}
        for col in ("research", "metrics", "startup_name"):
            if col not in cols:
                self._conn.execute(f"ALTER TABLE conversations ADD COLUMN {col} TEXT")
        self._lock = threading.Lock()

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    def create_conversation(self, settings: dict) -> str:
        cid = uuid.uuid4().hex[:12]
        self._exec("INSERT INTO conversations (id, started_at, settings) VALUES (?, ?, ?)",
                   (cid, now_iso(), json.dumps(settings, ensure_ascii=False)))
        return cid

    def add_message(self, cid: str, role: str, content: str, meta: dict | None = None) -> None:
        self._exec("INSERT INTO messages (conversation_id, created_at, role, content, meta) VALUES (?, ?, ?, ?, ?)",
                   (cid, now_iso(), role, content, json.dumps(meta, ensure_ascii=False) if meta else None))

    def save_dossier(self, cid: str, dossier: dict) -> None:
        self._exec("UPDATE conversations SET dossier = ? WHERE id = ?", (json.dumps(dossier, ensure_ascii=False), cid))

    def save_profile(self, cid: str, profile: dict, source: str) -> None:
        self._exec("UPDATE conversations SET profile = ?, profile_source = ? WHERE id = ?",
                   (json.dumps(profile, ensure_ascii=False), source, cid))

    def set_startup_name(self, cid: str, name: str) -> bool:
        """Correct the startup's name (e.g. misheard by speech recognition) in
        the result and the conversation status too. Kept separately so a
        resumed conversation keeps it instead of re-reading it from the transcript."""
        cur = self._exec("""
            UPDATE conversations SET startup_name = ?1,
                profile = CASE WHEN profile IS NULL THEN NULL ELSE json_set(profile, '$.startup_name', ?1) END,
                dossier = CASE WHEN dossier IS NULL THEN NULL ELSE json_set(dossier, '$.startup_name', ?1) END
            WHERE id = ?2""", (name, cid))
        return cur.rowcount > 0

    def save_research(self, cid: str, research: list[dict]) -> None:
        self._exec("UPDATE conversations SET research = ? WHERE id = ?",
                   (json.dumps(research, ensure_ascii=False), cid))

    def add_metric(self, cid: str, metric: dict) -> None:
        # json_insert appends in one statement – no read-modify-write race.
        self._exec("UPDATE conversations SET metrics = json_insert(COALESCE(metrics, '[]'), '$[#]', json(?)) "
                   "WHERE id = ?", (json.dumps({**metric, "at": now_iso()}), cid))

    def edit_message(self, cid: str, mid: int, content: str) -> bool:
        """Correct a founder message (speech recognition errors). The agent's
        own words are what was actually said and stay as they are. The original
        text is kept in ``meta.original`` the first time."""
        row = self._exec("SELECT content, meta FROM messages WHERE id = ? AND conversation_id = ? AND role = 'user'",
                         (mid, cid)).fetchone()
        if row is None:
            return False
        meta = json.loads(row["meta"]) if row["meta"] else {}
        meta.setdefault("original", row["content"])
        meta["edited"] = True
        self._exec("UPDATE messages SET content = ?, meta = ? WHERE id = ?",
                   (content, json.dumps(meta, ensure_ascii=False), mid))
        return True

    def get_profile(self, cid: str) -> dict | None:
        row = self._exec("SELECT profile FROM conversations WHERE id = ?", (cid,)).fetchone()
        return json.loads(row["profile"]) if row and row["profile"] else None

    def reopen_conversation(self, cid: str) -> None:
        self._exec("UPDATE conversations SET ended_at = NULL WHERE id = ?", (cid,))

    def end_conversation(self, cid: str) -> None:
        self._exec("UPDATE conversations SET ended_at = ? WHERE id = ?", (now_iso(), cid))

    def list_conversations(self, query: str = "") -> list[dict]:
        """All conversations, newest first. ``query`` filters by a case-
        insensitive full-text match on transcript, result and dossier (in
        Python: SQLite's LIKE only folds ASCII, so "Ä" would not match "ä")."""
        rows = self._exec("""
            SELECT c.id, c.started_at, c.ended_at, c.profile, c.dossier, c.startup_name,
                   json_extract(c.settings, '$.agent_name') AS agent_name,
                   (SELECT COUNT(*) FROM messages m
                    WHERE m.conversation_id = c.id AND m.role IN ('user', 'agent')) AS n_messages,
                   (SELECT group_concat(m.content, ' ') FROM messages m WHERE m.conversation_id = c.id) AS text
            FROM conversations c ORDER BY c.started_at DESC
        """).fetchall()
        needle = query.strip().casefold()
        out = []
        for r in rows:
            if needle and needle not in " ".join(filter(None, (r["text"], r["profile"], r["dossier"]))).casefold():
                continue
            profile = json.loads(r["profile"]) if r["profile"] else {}
            dossier = json.loads(r["dossier"]) if r["dossier"] else {}
            topics = dossier.get("topics", [])
            out.append({
                "id": r["id"], "started_at": r["started_at"], "ended_at": r["ended_at"],
                "agent_name": r["agent_name"], "n_messages": r["n_messages"],
                "startup_name": (r["startup_name"] or known(profile.get("startup_name"))
                                 or known(dossier.get("startup_name"))),
                "has_profile": bool(profile),
                "topics_done": sum(t.get("status") == "geklärt" for t in topics),
                "sector": known(profile.get("sector")) or known(dossier.get("sector")),
                "stage": known(profile.get("stage")) or known(dossier.get("stage")),
            })
        return out

    def get_conversation(self, cid: str) -> dict | None:
        c = self._exec("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
        if not c:
            return None
        msgs = self._exec("SELECT id, created_at, role, content, meta FROM messages "
                          "WHERE conversation_id = ? ORDER BY id", (cid,)).fetchall()
        return {
            "id": c["id"], "started_at": c["started_at"], "ended_at": c["ended_at"],
            "settings": json.loads(c["settings"]),
            "dossier": json.loads(c["dossier"]) if c["dossier"] else None,
            "profile": json.loads(c["profile"]) if c["profile"] else None,
            "profile_source": c["profile_source"],
            "research": json.loads(c["research"]) if c["research"] else [],
            "metrics": json.loads(c["metrics"]) if c["metrics"] else [],
            "startup_name": c["startup_name"],
            "messages": [{"id": m["id"], "created_at": m["created_at"], "role": m["role"], "content": m["content"],
                          "meta": json.loads(m["meta"]) if m["meta"] else None} for m in msgs],
        }

    def delete_conversation(self, cid: str) -> None:
        self._exec("DELETE FROM conversations WHERE id = ?", (cid,))
