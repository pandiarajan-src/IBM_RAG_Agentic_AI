"""SQLite: the lab's "ordinary" database. (ChromaDB stores meaning; SQLite stores facts.)

Two small tables:
    documents  which files are loaded (so we never embed the same file twice)
    messages   the chat history, per session (this IS the conversation memory)

WHY SQLite?  It is a full SQL database in a single file, with nothing to install.
Python ships with it (`import sqlite3`). Perfect for a lab and fine for small
internal tools; PRODUCTION.md explains when to move to PostgreSQL.

SECURITY NOTE: every query uses `?` placeholders. NEVER build SQL by gluing user
text into a string - that is how SQL-injection attacks work.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id         TEXT PRIMARY KEY,      -- first 12 chars of the file's SHA-256 fingerprint
    filename   TEXT NOT NULL,
    chunks     INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role       TEXT NOT NULL,         -- 'user' or 'assistant'
    content    TEXT NOT NULL,
    sources    TEXT,                  -- JSON list of the chunks an answer used
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


@contextmanager
def connect():
    """Open a connection, make sure the tables exist, commit on success, always close."""
    conn = sqlite3.connect(config.db_path())
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["filename"]
    try:
        conn.executescript(SCHEMA)  # cheap: "IF NOT EXISTS" does nothing after the first run
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- documents ---------------------------------------------------------------------
def add_document(doc_id: str, filename: str, chunks: int) -> dict:
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO documents (id, filename, chunks, created_at) VALUES (?, ?, ?, ?)",
            (doc_id, filename, chunks, _now()),
        )
    return get_document(doc_id)


def get_document(doc_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def list_documents() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY created_at, filename").fetchall()
    return [dict(r) for r in rows]


def delete_document(doc_id: str) -> bool:
    with connect() as conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return cursor.rowcount > 0


# ---- chat memory -------------------------------------------------------------------
def add_message(session_id: str, role: str, content: str, sources: list[dict] | None = None) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, json.dumps(sources) if sources else None, _now()),
        )


def get_messages(session_id: str, limit: int | None = None) -> list[dict]:
    """Oldest first. With `limit`, returns only the most recent `limit` messages (still oldest first)."""
    with connect() as conn:
        rows = conn.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
    messages = [
        {
            "role": r["role"],
            "content": r["content"],
            "sources": json.loads(r["sources"]) if r["sources"] else [],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return messages[-limit:] if limit else messages


def clear_session(session_id: str) -> int:
    with connect() as conn:
        cursor = conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    return cursor.rowcount
