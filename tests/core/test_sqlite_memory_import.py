"""One-time import of the old JSON memory into the SQLite store (2.8)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from core.sqlite_memory_backend import SqliteVecMemoryBackend
from core.sqlite_memory_import import IMPORT_KEY
from tests.core.sqlite_memory_helpers import DIM, FakeEmbedder, make_config, make_segment

pytestmark = pytest.mark.asyncio

_OLD = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


def _record(seg_id: str, text: str, seg_type: str = "NOTE", embedding=None, **extra) -> dict:
    return {
        "id": seg_id,
        "timestamp": extra.pop("timestamp", _OLD).isoformat(),
        "type": seg_type,
        "source": "wcca",
        "content": {"text": text},
        "importance": 0.5,
        "embedding": embedding,
        "metadata": extra.pop("metadata", {}),
    }


def _fixture_records() -> list[dict]:
    """A small old memory file: two with stored vectors, one without, one never embedded."""
    return [
        _record(
            "fact-1",
            "my truck is a 2014 Tacoma",
            "USER_FACT",
            embedding=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            metadata={"remember": True, "source": "user", "session_id": "s1"},
        ),
        _record("note-1", "pool pump model is VS-3", embedding=[0.0, 1.0] + [0.0] * 6),
        _record("note-2", "stored before the embedding model was pulled"),
        _record("intent-1", "routing output", "INTENT_ANALYSIS"),
    ]


def _write_legacy(config, records: list[dict], wrapped: bool = False) -> Path:
    path = Path(config.memory_manager.memory_file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"segments": records} if wrapped else records), encoding="utf-8")
    # The FAISS index is never read by the import; any bytes will do.
    Path(config.memory_manager.faiss_index_path).write_bytes(b"not a real index")
    return path


async def _open(config, embedder=None) -> SqliteVecMemoryBackend:
    backend = SqliteVecMemoryBackend(config, embedder or FakeEmbedder())
    await backend.initialize()
    return backend


async def _marker(backend) -> dict | None:
    async with backend.db.read().execute("SELECT value FROM meta WHERE key=?", (IMPORT_KEY,)) as c:
        row = await c.fetchone()
    return json.loads(row[0]) if row else None


async def test_first_start_imports_old_memory_and_leaves_the_files_alone(tmp_path, caplog):
    config = make_config(tmp_path)
    legacy = _write_legacy(config, _fixture_records())
    before = legacy.read_bytes()
    index_before = Path(config.memory_manager.faiss_index_path).read_bytes()
    embedder = FakeEmbedder()

    with caplog.at_level(logging.INFO, logger="WitsV3.SqliteMemory"):
        backend = await _open(config, embedder)
    try:
        assert await backend.count() == 4
        # Two stored vectors kept as they were, one embedded now, the intent record none.
        assert await backend.vector_count() == 3
        assert embedder.calls == 1
        fact = await backend.get_segment("fact-1")
        assert fact.embedding == [1.0] + [0.0] * (DIM - 1)
        assert fact.timestamp == _OLD
        assert fact.metadata["origin"] == "owner_stated"
        assert (await backend.get_segment("note-1")).metadata["origin"] == "other"
        assert (await backend.get_segment("intent-1")).embedding is None

        marker = await _marker(backend)
        assert marker["found"] == 4 and marker["imported"] == 4
        assert marker["stored_vectors"] == 2 and marker["re_embedded"] == 1
        assert "4 records found, 4 imported" in caplog.text
    finally:
        await backend.close()

    assert legacy.read_bytes() == before
    assert Path(config.memory_manager.faiss_index_path).read_bytes() == index_before


async def test_import_never_runs_twice_so_a_forgotten_record_stays_forgotten(tmp_path):
    config = make_config(tmp_path)
    _write_legacy(config, _fixture_records(), wrapped=True)
    first = await _open(config)
    assert await first.delete_segments({"id": "fact-1"}) == 1
    await first.close()

    embedder = FakeEmbedder()
    second = await _open(config, embedder)
    try:
        assert await second.get_segment("fact-1") is None
        assert await second.count() == 3
        assert embedder.calls == 0
    finally:
        await second.close()


async def test_no_old_file_marks_the_import_done(tmp_path):
    config = make_config(tmp_path)
    backend = await _open(config)
    try:
        assert await backend.count() == 0
        assert (await _marker(backend))["source"] is None
    finally:
        await backend.close()


async def test_embedding_model_down_imports_everything_without_waiting(tmp_path):
    config = make_config(tmp_path)
    records = _fixture_records() + [_record(f"extra-{i}", f"no vector {i}") for i in range(5)]
    _write_legacy(config, records)
    embedder = FakeEmbedder()
    embedder.fail = True

    backend = await _open(config, embedder)
    try:
        assert await backend.count() == 9
        assert await backend.vector_count() == 2
        # One failed call is enough; the other five are not tried.
        assert embedder.calls == 1
    finally:
        await backend.close()


async def test_unreadable_old_file_is_not_marked_done_and_wits_still_starts(tmp_path):
    config = make_config(tmp_path)
    legacy = Path(config.memory_manager.memory_file_path)
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{ not json", encoding="utf-8")

    backend = await _open(config)
    try:
        assert await backend.count() == 0
        assert await _marker(backend) is None
        await backend.add_segment(make_segment("works"))
    finally:
        await backend.close()
    assert legacy.read_text(encoding="utf-8") == "{ not json"

    # Once the file is readable again the import runs.
    _write_legacy(config, _fixture_records())
    backend = await _open(config)
    try:
        assert await backend.count() == 5
    finally:
        await backend.close()


async def test_catch_up_after_a_run_on_the_fallback_backend(tmp_path):
    """Records the FAISS fallback wrote to the old file later are brought in, once.

    A record forgotten in SQLite is older than the first import, so it is not brought back.
    """
    config = make_config(tmp_path)
    _write_legacy(config, _fixture_records())
    first = await _open(config)
    await first.delete_segments({"id": "fact-1"})
    await first.close()

    newer = datetime.now(timezone.utc) + timedelta(minutes=5)
    grown = _fixture_records() + [
        _record("fallback-1", "saved while sqlite-vec could not load", timestamp=newer)
    ]
    _write_legacy(config, grown)

    second = await _open(config)
    try:
        assert (await second.get_segment("fallback-1")) is not None
        assert await second.get_segment("fact-1") is None
        assert await second.count() == 4
    finally:
        await second.close()

    third = await _open(config)
    try:
        assert await third.count() == 4
    finally:
        await third.close()
