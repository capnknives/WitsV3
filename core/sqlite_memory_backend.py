"""SQLite memory backend: records and their vectors in one file (roadmap 2.8).

``memory_manager.backend: sqlite``. A record is a row in ``memory_records``; its embedding
is a row in the ``sqlite-vec`` table ``memory_vectors`` with the same rowid. Every add,
update and delete changes both inside one transaction, so a forgotten record never leaves
a vector behind and a vector never exists without its record.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

from core.config import WitsV3Config
from core.llm_interface import BaseLLMInterface
from core.memory_manager import BaseMemoryBackend, MemorySegment, MemorySegmentContent
from core.memory_origin import ORIGIN_KEY, record_origin
from core.sqlite_store import open_memory_db, sqlite_store_path
from core.workspace.db import Database

logger = logging.getLogger("WitsV3.SqliteMemory")

_RECORD_COLUMNS = (
    "r.rowid, r.id, r.timestamp, r.type, r.source, r.origin, r.importance, r.content, r.metadata"
)
# Reason: sqlite-vec refuses a k above 4096 unless the table is built with a higher limit.
_MAX_K = 4096
# Reason: SQLite's default cap on bound parameters is 999 on older builds; stay below it.
_DELETE_BATCH = 500


def _serialize(vector: list[float]) -> bytes:
    import sqlite_vec

    return sqlite_vec.serialize_float32(vector)


def _deserialize(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    import struct

    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def _epoch(moment: datetime) -> float:
    # Reason: old records can hold a time without a zone; read those as UTC, as the
    # pruning code in memory_manager.py does, so ordering does not depend on the PC's zone.
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


class SqliteVecMemoryBackend(BaseMemoryBackend):
    """Memory records and vectors in one SQLite file, searched with ``sqlite-vec``."""

    def __init__(self, config: WitsV3Config, llm_interface: BaseLLMInterface):
        super().__init__(config, llm_interface)
        self.db_path = sqlite_store_path(config)
        self.vector_dim = int(self.settings.vector_dim)
        self.db: Database | None = None

    # ----- lifecycle -----

    async def initialize(self) -> None:
        """Open the file, create the schema, and import the old JSON memory once."""
        if self.is_initialized:
            return
        self.db = await open_memory_db(self.db_path, self.vector_dim)
        self.is_initialized = True
        logger.info("SQLite memory store open at %s (%s records)", self.db.path, await self.count())
        from core.sqlite_memory_import import import_legacy_memory

        try:
            await import_legacy_memory(self)
        except Exception:
            # Reason: a failed import must not stop WITS starting. Nothing is marked done,
            # so the next start tries again, and the old files are never changed.
            logger.exception("Import of the old memory file failed; it will be retried")

    async def close(self) -> None:
        """Close both connections; SQLite folds the write-ahead log into the file."""
        if self.db is None:
            return
        db, self.db, self.is_initialized = self.db, None, False
        try:
            # Reason: a full checkpoint here leaves one tidy file even if another
            # connection (the session store) keeps SQLite from doing it on close.
            await db.read().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            logger.debug("checkpoint on close failed", exc_info=True)
        await db.close()
        logger.info("SQLite memory store closed")

    async def flush_persist(self) -> None:
        """Nothing to flush: every add is already committed."""

    async def _ready(self) -> Database:
        if self.db is None:
            await self.initialize()
        assert self.db is not None
        return self.db

    # ----- rows -----

    def _has_valid_vector(self, segment: MemorySegment) -> bool:
        return bool(segment.embedding) and len(segment.embedding or []) == self.vector_dim

    def _row_values(self, segment: MemorySegment) -> tuple[Any, ...]:
        origin = record_origin(segment.type, segment.metadata)
        # Reason: the origin is also kept in metadata so exports and other backends carry it.
        segment.metadata[ORIGIN_KEY] = origin
        return (
            segment.id,
            _epoch(segment.timestamp),
            segment.timestamp.isoformat(),
            segment.type,
            segment.source,
            origin,
            float(segment.importance),
            json.dumps(segment.content.model_dump(mode="json"), ensure_ascii=False),
            json.dumps(segment.metadata, ensure_ascii=False, default=str),
            1 if self._has_valid_vector(segment) else 0,
        )

    @staticmethod
    def _segment_from_row(row: Any, embedding: bytes | None = None) -> MemorySegment:
        return MemorySegment(
            id=row["id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            type=row["type"],
            source=row["source"],
            content=MemorySegmentContent(**json.loads(row["content"])),
            importance=row["importance"],
            metadata=json.loads(row["metadata"]),
            embedding=_deserialize(embedding),
        )

    async def _insert(self, conn: Any, segment: MemorySegment) -> None:
        """Insert one record and its vector. The caller holds the write transaction."""
        cursor = await conn.execute(
            "INSERT INTO memory_records (id, ts, timestamp, type, source, origin, importance, "
            "content, metadata, has_vector) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            self._row_values(segment),
        )
        if self._has_valid_vector(segment):
            await conn.execute(
                "INSERT INTO memory_vectors (rowid, embedding) VALUES (?, ?)",
                (cursor.lastrowid, _serialize(segment.embedding or [])),
            )

    async def _delete_rowids(self, conn: Any, rowids: list[int]) -> None:
        """Delete records and their vectors. The caller holds the write transaction."""
        for start in range(0, len(rowids), _DELETE_BATCH):
            batch = rowids[start : start + _DELETE_BATCH]
            marks = ",".join("?" * len(batch))
            await conn.execute(f"DELETE FROM memory_vectors WHERE rowid IN ({marks})", batch)
            await conn.execute(f"DELETE FROM memory_records WHERE rowid IN ({marks})", batch)

    # ----- interface -----

    async def add_segment(self, segment: MemorySegment, *, persist: bool = True) -> str:
        """Store a record and its vector in one transaction.

        ``persist`` is accepted for the shared interface; each add is committed either way.
        """
        db = await self._ready()
        # Reason: the embedding call goes to Ollama, so it runs before the write lock.
        await self._generate_embedding_if_needed(segment)
        async with db.write() as conn:
            await self._insert(conn, segment)
        await self._prune_on_interval()
        return segment.id

    async def add_segments(self, segments: list[MemorySegment]) -> int:
        """Store many records in one transaction, skipping ids already stored."""
        db = await self._ready()
        added = 0
        async with db.write() as conn:
            for segment in segments:
                async with conn.execute(
                    "SELECT 1 FROM memory_records WHERE id=?", (segment.id,)
                ) as cur:
                    if await cur.fetchone() is not None:
                        continue
                await self._insert(conn, segment)
                added += 1
        return added

    async def update_segment(self, segment: MemorySegment) -> bool:
        """Replace a stored record, and its vector, by id in one transaction.

        A segment passed with ``embedding=None`` is embedded again from its new text.

        Returns:
            True when a record with that id existed and was replaced.
        """
        db = await self._ready()
        await self._generate_embedding_if_needed(segment)
        async with db.write() as conn:
            async with conn.execute(
                "SELECT rowid FROM memory_records WHERE id=?", (segment.id,)
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                return False
            rowid = row[0]
            values = self._row_values(segment)
            await conn.execute(
                "UPDATE memory_records SET ts=?, timestamp=?, type=?, source=?, origin=?, "
                "importance=?, content=?, metadata=?, has_vector=? WHERE rowid=?",
                (*values[1:], rowid),
            )
            # Reason: delete then insert, so an old vector never outlives changed text
            # (for example when the new text could not be embedded).
            await conn.execute("DELETE FROM memory_vectors WHERE rowid=?", (rowid,))
            if self._has_valid_vector(segment):
                await conn.execute(
                    "INSERT INTO memory_vectors (rowid, embedding) VALUES (?, ?)",
                    (rowid, _serialize(segment.embedding or [])),
                )
        return True

    async def get_segment(self, segment_id: str) -> MemorySegment | None:
        db = await self._ready()
        async with db.read().execute(
            f"SELECT {_RECORD_COLUMNS}, v.embedding AS embedding FROM memory_records r "
            "LEFT JOIN memory_vectors v ON v.rowid = r.rowid WHERE r.id=?",
            (segment_id,),
        ) as cur:
            row = await cur.fetchone()
        return self._segment_from_row(row, row["embedding"]) if row is not None else None

    async def search_segments(
        self,
        query_text: str,
        limit: int = 5,
        min_relevance: float = 0.0,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[MemorySegment]:
        """Return the nearest records to ``query_text`` by cosine similarity."""
        db = await self._ready()
        if not query_text or limit <= 0:
            return []
        try:
            query = await self.llm_interface.get_embedding(
                query_text, model=self.config.ollama_settings.embedding_model
            )
            if not query or len(query) != self.vector_dim:
                logger.warning("Invalid query embedding size: %s", len(query) if query else 0)
                return []
            # Reason: the filter and the relevance floor are applied after the
            # nearest-neighbour step, so more rows are asked for than returned. With a
            # filter the widest k is used: the native loop recalls facts by type, and the
            # store is mostly transcript rows that would otherwise crowd the facts out.
            # The scan cost is the same for any k; rows are read one at a time and the
            # loop stops as soon as enough match.
            k = _MAX_K if filter_dict else min(_MAX_K, max(limit * 4, 20))
            results: list[MemorySegment] = []
            async with db.read().execute(
                f"SELECT {_RECORD_COLUMNS}, v.distance AS distance "
                "FROM memory_vectors v JOIN memory_records r ON r.rowid = v.rowid "
                "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
                (_serialize(query), k),
            ) as cur:
                async for row in cur:
                    # Reason: search results carry no embedding; nothing reads it, and
                    # get_segment and get_recent_segments (the export) still return it.
                    segment = self._segment_from_row(row)
                    if filter_dict and not self._segment_matches(segment, filter_dict):
                        continue
                    similarity = max(0.0, 1.0 - float(row["distance"]))
                    if similarity < min_relevance:
                        # Rows come nearest first, so nothing after this one can pass.
                        break
                    segment.relevance_score = similarity
                    results.append(segment)
                    if len(results) >= limit:
                        break
            return results
        except Exception as exc:
            logger.error("Error searching memory: %s", exc)
            return []

    async def get_recent_segments(
        self, limit: int = 10, filter_dict: dict[str, Any] | None = None
    ) -> list[MemorySegment]:
        """Newest records first, with their embeddings (the JSON export reads these)."""
        db = await self._ready()
        results: list[MemorySegment] = []
        async with db.read().execute(
            f"SELECT {_RECORD_COLUMNS}, v.embedding AS embedding FROM memory_records r "
            "LEFT JOIN memory_vectors v ON v.rowid = r.rowid ORDER BY r.ts DESC, r.rowid DESC"
        ) as cur:
            async for row in cur:
                if len(results) >= limit:
                    break
                segment = self._segment_from_row(row, row["embedding"])
                # Reason: the same attribute-or-metadata rule as the other backends, applied
                # in Python so "type", "file_path" and nested values match identically.
                if filter_dict and not self._segment_matches(segment, filter_dict):
                    continue
                results.append(segment)
        return results

    async def delete_segments(self, filter_dict: dict[str, Any]) -> int:
        """Delete every record matching ``filter_dict`` together with its vector."""
        db = await self._ready()
        if not filter_dict:
            return 0  # refuse to wipe everything on an empty filter
        async with db.write() as conn:
            rowids: list[int] = []
            # Reason: matched inside the write transaction, so a record added while this
            # runs cannot slip between the match and the delete.
            async with conn.execute(
                f"SELECT {_RECORD_COLUMNS} FROM memory_records r ORDER BY r.rowid"
            ) as cur:
                async for row in cur:
                    if self._segment_matches(self._segment_from_row(row), filter_dict):
                        rowids.append(row["rowid"])
            await self._delete_rowids(conn, rowids)
        return len(rowids)

    async def count(self) -> int:
        """Number of stored records."""
        db = await self._ready()
        async with db.read().execute("SELECT COUNT(*) FROM memory_records") as cur:
            row = await cur.fetchone()
        return int(row[0])

    async def vector_count(self) -> int:
        """Number of stored vectors."""
        db = await self._ready()
        async with db.read().execute("SELECT COUNT(*) FROM memory_vectors") as cur:
            row = await cur.fetchone()
        return int(row[0])

    async def _get_memory_size_mb(self) -> float:
        try:
            return self.db_path.stat().st_size / (1024 * 1024)
        except OSError:
            return 0.0

    async def _prune_on_interval(self) -> None:
        now = time.monotonic()
        if now - self.last_prune_time > self.settings.pruning_interval_seconds:
            self.last_prune_time = now
            await self.prune_memory()

    async def prune_memory(self) -> None:
        """Keep the ``max_memory_segments`` most important, then newest, records."""
        db = await self._ready()
        keep = int(self.settings.max_memory_segments)
        if await self.count() <= keep:
            return
        async with db.write() as conn:
            async with conn.execute(
                "SELECT rowid FROM memory_records ORDER BY importance DESC, ts DESC "
                "LIMIT -1 OFFSET ?",
                (keep,),
            ) as cur:
                rowids = [row[0] for row in await cur.fetchall()]
            await self._delete_rowids(conn, rowids)
        logger.info("Pruned %s memory records", len(rowids))
