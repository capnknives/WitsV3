"""Persist web/CLI chat sessions.

With ``memory_manager.backend: sqlite`` (the default) sessions live in a SQLite file of
their own (``memory_manager.sessions_sqlite_path``, see core/sqlite_store.py), one row per
session. JSON files under ``var/sessions/`` are then an export format only: old ones are
imported once and left in place, and ``export_sessions_to_json`` writes them out again.
The session table needs no extension, so it is used even on a run where the memory
backend fell back to FAISS. With any other backend the JSON files stay the store.

Callers use ``save_session`` and ``restore_sessions``; both are synchronous, because a
stopped turn saves its session while the stream is closing and may not await.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from core.runtime_paths import sessions_dir
from core.schemas import ConversationHistory
from core.sqlite_store import connect_sync, sessions_store_path, uses_sqlite_store

logger = logging.getLogger("WitsV3.SessionStore")

SESSIONS_IMPORT_KEY = "legacy_sessions_import"

_SAFE_ID_RE = re.compile(r"^[\w:\-]+$")


def _safe_session_filename(session_id: str) -> str | None:
    """Return a filesystem-safe filename stem for a session id."""
    if not session_id or not _SAFE_ID_RE.match(session_id):
        return None
    return session_id.replace(":", "_")


def session_file_path(session_id: str, root: str = "var") -> Path | None:
    stem = _safe_session_filename(session_id)
    if not stem:
        return None
    return sessions_dir(root) / f"{stem}.json"


def persist_session(
    conversation: ConversationHistory,
    root: str = "var",
) -> Path | None:
    """Write one session to disk (atomic replace)."""
    path = session_file_path(conversation.session_id, root)
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    payload = conversation.model_dump(mode="json")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def load_sessions(root: str = "var") -> dict[str, ConversationHistory]:
    """Load all persisted sessions from var/sessions/."""
    store = sessions_dir(root)
    if not store.is_dir():
        return {}
    sessions: dict[str, ConversationHistory] = {}
    for path in store.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            conv = ConversationHistory.model_validate(data)
            sessions[conv.session_id] = conv
        except Exception as e:
            logger.warning("Skipping corrupt session file %s: %s", path, e)
    return sessions


def load_persisted_sessions_into(
    target: dict[str, ConversationHistory],
    root: str = "var",
) -> int:
    """Merge disk sessions into an in-memory session_histories dict."""
    loaded = load_sessions(root)
    for sid, conv in loaded.items():
        if sid not in target:
            target[sid] = conv
    return len(loaded)


# --- SQLite store (roadmap 2.8) ---


def _runtime_root(config: Any) -> str:
    return getattr(getattr(config, "runtime_paths", None), "root", "var")


def persist_session_sqlite(conversation: ConversationHistory, db_path: Path) -> bool:
    """Insert or replace one session row. Returns False for an unusable session id."""
    if not _safe_session_filename(conversation.session_id):
        return False
    payload = json.dumps(conversation.model_dump(mode="json"), ensure_ascii=False)
    conn = connect_sync(db_path)
    try:
        conn.execute(
            "INSERT INTO sessions (session_id, title, created_at, updated_at, message_count, "
            "payload) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET "
            "title=excluded.title, updated_at=excluded.updated_at, "
            "message_count=excluded.message_count, payload=excluded.payload",
            (
                conversation.session_id,
                conversation.title,
                conversation.created_at.isoformat(),
                conversation.updated_at.isoformat(),
                len(conversation.messages),
                payload,
            ),
        )
    finally:
        conn.close()
    return True


def load_sessions_sqlite(db_path: Path) -> dict[str, ConversationHistory]:
    """Load every session row; a row that no longer parses is skipped with a warning."""
    sessions: dict[str, ConversationHistory] = {}
    conn = connect_sync(db_path)
    try:
        rows = conn.execute("SELECT session_id, payload FROM sessions").fetchall()
    finally:
        conn.close()
    for row in rows:
        try:
            conv = ConversationHistory.model_validate(json.loads(row["payload"]))
            sessions[conv.session_id] = conv
        except Exception as e:
            logger.warning("Skipping unreadable session row %s: %s", row["session_id"], e)
    return sessions


def import_json_sessions(db_path: Path, root: str = "var") -> int | None:
    """Copy the old ``var/sessions/*.json`` files into SQLite, once.

    The files are left in place. A session already in SQLite is not overwritten.

    Returns:
        How many sessions were imported, or None when the import had already run.
    """
    conn = connect_sync(db_path)
    try:
        done = conn.execute("SELECT 1 FROM meta WHERE key=?", (SESSIONS_IMPORT_KEY,)).fetchone()
        if done is not None:
            return None
        found = load_sessions(root)
        imported = 0
        conn.execute("BEGIN IMMEDIATE")
        try:
            for conv in found.values():
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO sessions (session_id, title, created_at, "
                    "updated_at, message_count, payload) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        conv.session_id,
                        conv.title,
                        conv.created_at.isoformat(),
                        conv.updated_at.isoformat(),
                        len(conv.messages),
                        json.dumps(conv.model_dump(mode="json"), ensure_ascii=False),
                    ),
                )
                imported += cursor.rowcount
            # Reason: the marker is written in the same transaction as the rows, so a
            # crash cannot leave the sessions imported but the import not marked done.
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                (SESSIONS_IMPORT_KEY, json.dumps({"found": len(found), "imported": imported})),
            )
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    finally:
        conn.close()
    logger.info(
        "One-time import of old sessions from %s: %s found, %s imported. "
        "The old files are left in place.",
        sessions_dir(root),
        len(found),
        imported,
    )
    return imported


def save_session(conversation: ConversationHistory, config: Any) -> None:
    """Save one session to the store this configuration uses."""
    if uses_sqlite_store(config):
        persist_session_sqlite(conversation, sessions_store_path(config))
    else:
        persist_session(conversation, _runtime_root(config))


def restore_sessions(target: dict[str, ConversationHistory], config: Any) -> int:
    """Merge stored sessions into ``target``; returns how many were found."""
    if not uses_sqlite_store(config):
        return load_persisted_sessions_into(target, _runtime_root(config))
    db_path = sessions_store_path(config)
    import_json_sessions(db_path, _runtime_root(config))
    loaded = load_sessions_sqlite(db_path)
    for sid, conv in loaded.items():
        target.setdefault(sid, conv)
    return len(loaded)


def export_sessions_to_json(config: Any, out_dir: Path) -> int:
    """Write every stored session as ``<session id>.json`` under ``out_dir``."""
    if uses_sqlite_store(config):
        sessions = load_sessions_sqlite(sessions_store_path(config))
    else:
        sessions = load_sessions(_runtime_root(config))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for conv in sessions.values():
        stem = _safe_session_filename(conv.session_id)
        if stem:
            (out_dir / f"{stem}.json").write_text(
                json.dumps(conv.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    return len(sessions)
