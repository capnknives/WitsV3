"""SQLite stores for memory and chat sessions (roadmap 2.8).

Memory records and their embeddings share one file so that forgetting a record removes its
vector in the same transaction. The vectors sit in a ``sqlite-vec`` ``vec0`` table keyed by
the record's rowid.

Chat sessions have a file of their own beside it. Reason: sessions are saved by
synchronous callers on the event loop (a stopped turn saves while its stream closes and
may not await), and the memory store is written through aiosqlite. In one file, a session
save could wait on a memory transaction that itself needs the event loop to finish, and
the app would stall until SQLite's busy timeout. Two files cannot block each other.

This module holds what the memory backend and the session store share: where the files
are, how a connection is opened, whether the extension can load, and the schema.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path
from typing import Any

import aiosqlite

from core.workspace.db import Database

logger = logging.getLogger("WitsV3.SqliteStore")

DEFAULT_SQLITE_PATH = "var/data/wits_memory.sqlite3"
DEFAULT_SESSIONS_PATH = "var/data/wits_sessions.sqlite3"
SCHEMA_VERSION = 1

# Reason: the same settings as the workspace store (core/workspace/db.py), plus
# secure_delete, so a forgotten record's bytes are overwritten in the file and not left in
# a free page. Linux builds often default it on; the SQLite inside Windows Python does not.
PRAGMAS = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA foreign_keys=ON",
    "PRAGMA busy_timeout=5000",
    "PRAGMA secure_delete=ON",
)

_META_TABLE = "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"

_SESSIONS_SCHEMA = (
    _META_TABLE,
    # Reason: the whole conversation is one JSON payload, as the old files were, so a new
    # field on ConversationHistory needs no schema change; the columns are for listing.
    """CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        message_count INTEGER NOT NULL DEFAULT 0,
        payload TEXT NOT NULL
    )""",
)

_MEMORY_SCHEMA = (
    _META_TABLE,
    # Reason: AUTOINCREMENT never hands a deleted record's rowid to a new record, so a
    # vector row can never end up attached to the wrong record.
    """CREATE TABLE IF NOT EXISTS memory_records (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        id TEXT NOT NULL UNIQUE,
        ts REAL NOT NULL,
        timestamp TEXT NOT NULL,
        type TEXT NOT NULL,
        source TEXT NOT NULL,
        origin TEXT NOT NULL DEFAULT 'other',
        importance REAL NOT NULL DEFAULT 0.5,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL DEFAULT '{}',
        has_vector INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX IF NOT EXISTS idx_memory_records_ts ON memory_records (ts)",
    "CREATE INDEX IF NOT EXISTS idx_memory_records_type ON memory_records (type)",
)


def sqlite_store_path(config: Any) -> Path:
    """Path of the memory store from ``memory_manager.sqlite_path`` (default under var/data)."""
    settings = getattr(config, "memory_manager", None)
    return Path(getattr(settings, "sqlite_path", None) or DEFAULT_SQLITE_PATH)


def sessions_store_path(config: Any) -> Path:
    """Path of the session store from ``memory_manager.sessions_sqlite_path``."""
    settings = getattr(config, "memory_manager", None)
    return Path(getattr(settings, "sessions_sqlite_path", None) or DEFAULT_SESSIONS_PATH)


def uses_sqlite_store(config: Any) -> bool:
    """True when ``memory_manager.backend`` is ``sqlite``."""
    return getattr(getattr(config, "memory_manager", None), "backend", "") == "sqlite"


def vec_extension_error() -> str | None:
    """Why the ``sqlite-vec`` extension cannot be used here, or None when it loads.

    Some Python builds ship a ``sqlite3`` module without ``enable_load_extension`` (seen on
    Windows and macOS system Pythons); there the extension cannot load at all.
    """
    try:
        import sqlite_vec
    except ImportError as exc:
        return f"the sqlite-vec package is not installed ({exc})"
    conn = sqlite3.connect(":memory:")
    try:
        if not hasattr(conn, "enable_load_extension"):
            return "this Python's sqlite3 module was built without extension loading"
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("SELECT vec_version()").fetchone()
    except Exception as exc:
        return f"the sqlite-vec extension did not load ({type(exc).__name__}: {exc})"
    finally:
        conn.close()
    return None


def vector_table_sql(dim: int) -> str:
    """DDL for the vector table; cosine distance, so similarity is ``1 - distance``."""
    return (
        "CREATE VIRTUAL TABLE IF NOT EXISTS memory_vectors "
        f"USING vec0(embedding float[{int(dim)}] distance_metric=cosine)"
    )


def connect_sync(path: Path) -> sqlite3.Connection:
    """Open the session store: a plain connection (no extension) with its tables in place.

    The session store's callers are synchronous. Close the connection after use.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reason: isolation_level=None leaves transaction control to explicit BEGIN/COMMIT.
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        for pragma in PRAGMAS:
            conn.execute(pragma).close()
        for statement in _SESSIONS_SCHEMA:
            conn.execute(statement)
    except BaseException:
        conn.close()
        raise
    return conn


async def _connect_async(path: Path) -> aiosqlite.Connection:
    import sqlite_vec

    conn = aiosqlite.connect(path, isolation_level=None)
    # Reason: aiosqlite runs each connection on a normal thread, and Python waits for those
    # at exit. A script that builds WITS and ends without closing the store would then hang
    # forever. As a daemon thread it cannot; committed data is safe either way, because
    # SQLite replays the write-ahead log on the next open.
    worker = getattr(conn, "_thread", None)
    if worker is not None and not worker.is_alive():
        worker.daemon = True
    await conn
    try:
        conn.row_factory = sqlite3.Row
        await conn.enable_load_extension(True)
        await conn.load_extension(sqlite_vec.loadable_path())
        # Reason: off again straight away, so SQL run later cannot load other libraries.
        await conn.enable_load_extension(False)
        for pragma in PRAGMAS:
            await (await conn.execute(pragma)).close()
    except BaseException:
        await conn.close()
        raise
    return conn


async def _ensure_memory_schema(conn: aiosqlite.Connection, dim: int) -> None:
    """Create the tables; rebuild the vector table when ``vector_dim`` has changed."""
    await conn.execute("BEGIN IMMEDIATE")
    try:
        for statement in _MEMORY_SCHEMA:
            await conn.execute(statement)
        async with conn.execute("SELECT value FROM meta WHERE key='vector_dim'") as cur:
            row = await cur.fetchone()
        if row is not None and int(row[0]) != int(dim):
            # Reason: vectors of another size cannot be searched with the new embedding
            # model. The records stay; only their vectors go (FAISS did the same).
            logger.warning(
                "memory vector size changed from %s to %s: dropping stored vectors, "
                "records are kept",
                row[0],
                dim,
            )
            await conn.execute("DROP TABLE IF EXISTS memory_vectors")
            await conn.execute("UPDATE memory_records SET has_vector=0")
        await conn.execute(vector_table_sql(dim))
        await conn.execute(
            "INSERT INTO meta (key, value) VALUES ('vector_dim', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(int(dim)),),
        )
        await conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
    except BaseException:
        await conn.execute("ROLLBACK")
        raise
    await conn.execute("COMMIT")


async def open_memory_db(path: Path, dim: int) -> Database:
    """Open the store with the vector extension loaded and the schema in place.

    Args:
        path: Store file; parent directories are created.
        dim: Embedding size for the ``vec0`` table (``memory_manager.vector_dim``).

    Returns:
        A ``Database`` (one write connection behind a lock, one read connection).
    """
    path = Path(path).resolve()
    await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
    write_conn = await _connect_async(path)
    try:
        await _ensure_memory_schema(write_conn, dim)
        read_conn = await _connect_async(path)
    except BaseException:
        await write_conn.close()
        raise
    return Database(path, write_conn, read_conn)
