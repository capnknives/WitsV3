"""One-time import of the old JSON memory file into the SQLite store (roadmap 2.8).

The FAISS and basic backends keep every record, embedding included, in
``memory_manager.memory_file_path``; the FAISS index file only repeats those embeddings, so
the JSON file is all the import needs. The old files are read and never changed.

The import is recorded in the ``meta`` table and does not run again. One case brings it
back for a catch-up: if the old file has changed since (WITS ran on the FAISS fallback for
a while, so new records went there), records newer than the last import are copied in.
Older ones are left alone, so a record forgotten in SQLite is not brought back.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from core.memory_embedding import (
    SKIP_EMBEDDING_SEGMENT_TYPES,
    resolve_max_embedding_chars,
    truncate_for_embedding,
)
from core.memory_manager import MemorySegment

if TYPE_CHECKING:
    from core.sqlite_memory_backend import SqliteVecMemoryBackend

logger = logging.getLogger("WitsV3.SqliteMemory")

IMPORT_KEY = "legacy_memory_import"


def _fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}


def _load_segments(path: Path) -> list[MemorySegment]:
    data = json.loads(path.read_text(encoding="utf-8"))
    # Reason: both shapes exist on disk: a plain list, and {"segments": [...]} (template).
    if isinstance(data, dict):
        data = data.get("segments", [])
    return TypeAdapter(list[MemorySegment]).validate_python(data)


async def _read_marker(backend: SqliteVecMemoryBackend) -> dict[str, Any] | None:
    assert backend.db is not None
    async with backend.db.read().execute("SELECT value FROM meta WHERE key=?", (IMPORT_KEY,)) as c:
        row = await c.fetchone()
    return json.loads(row[0]) if row else None


async def _write_marker(backend: SqliteVecMemoryBackend, marker: dict[str, Any]) -> None:
    assert backend.db is not None
    async with backend.db.write() as conn:
        await conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (IMPORT_KEY, json.dumps(marker)),
        )


async def _embed_missing(backend: SqliteVecMemoryBackend, segments: list[MemorySegment]) -> int:
    """Embed records stored without a vector; stop asking after the first failure."""
    embedded = 0
    max_chars = resolve_max_embedding_chars(backend.settings)
    for segment in segments:
        if segment.embedding or segment.type in SKIP_EMBEDDING_SEGMENT_TYPES:
            continue
        text = segment.content.text or segment.content.tool_output
        if not text or (
            len(text) > max_chars * 2 and segment.type in ("TOOL_RESPONSE", "TOOL_CALL")
        ):
            continue
        try:
            vector = await backend.llm_interface.get_embedding(
                truncate_for_embedding(text, max_chars),
                model=backend.config.ollama_settings.embedding_model,
            )
        except Exception as exc:
            vector = None
            logger.warning("Embedding during import failed: %s", exc)
        if not vector:
            # Reason: with Ollama down every call waits out its retries; one failure is
            # enough to stop, and the records are still imported without a vector.
            logger.warning("Embedding model not reachable: the rest are imported without vectors")
            break
        segment.embedding = vector
        embedded += 1
    return embedded


async def import_legacy_memory(backend: SqliteVecMemoryBackend) -> dict[str, int] | None:
    """Copy the old JSON memory into SQLite once. Returns the counts, or None when skipped."""
    path = Path(backend.settings.memory_file_path)
    marker = await _read_marker(backend)
    if not path.is_file():
        if marker is None:
            await _write_marker(backend, {"done_at": _now(), "source": None, "imported": 0})
        return None
    fingerprint = await asyncio.to_thread(_fingerprint, path)
    if marker is not None and marker.get("fingerprint") == fingerprint:
        return None

    segments = await asyncio.to_thread(_load_segments, path)
    total = len(segments)
    # Reason: a marker without a source means the first start found no old file, so
    # nothing from this file was ever imported and the whole file is taken.
    catch_up = marker is not None and marker.get("source") is not None
    if catch_up:
        cutoff = datetime.fromisoformat(marker["done_at"])
        segments = [s for s in segments if _aware(s.timestamp) > cutoff]
    with_vectors = sum(1 for s in segments if s.embedding)
    embedded = await _embed_missing(backend, segments)
    imported = await backend.add_segments(segments)
    counts = {
        "found": total,
        "imported": imported,
        "already_present": len(segments) - imported,
        "stored_vectors": with_vectors,
        "re_embedded": embedded,
    }
    await _write_marker(
        backend,
        {"done_at": _now(), "source": str(path), "fingerprint": fingerprint, **counts},
    )
    logger.info(
        "%s of old memory from %s: %s records found, %s imported (%s with stored vectors, "
        "%s embedded now, %s already present). The old file is left in place.",
        "Catch-up import" if catch_up else "One-time import",
        path,
        total,
        imported,
        with_vectors,
        embedded,
        counts["already_present"],
    )
    return counts


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
