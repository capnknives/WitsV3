"""SQLite memory backend: records and vectors in one file, changed together (2.8)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from core.memory_manager import MemoryManager
from core.sqlite_memory_backend import SqliteVecMemoryBackend
from core.sqlite_store import vec_extension_error
from tests.core.sqlite_memory_helpers import (
    DIM,
    FakeEmbedder,
    float32_bytes,
    make_config,
    make_segment,
    store_bytes,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def backend(tmp_path):
    store = SqliteVecMemoryBackend(make_config(tmp_path), FakeEmbedder())
    await store.initialize()
    yield store
    await store.close()


def _raw_counts(db_path: Path, segment_id: str) -> tuple[int, int]:
    """(matching record rows, vector rowids) read straight from the file, no extension."""
    conn = sqlite3.connect(str(db_path))
    try:
        records = conn.execute(
            "SELECT COUNT(*) FROM memory_records WHERE id=?", (segment_id,)
        ).fetchone()[0]
        # Reason: vec0 keeps one row per stored vector in this plain shadow table.
        vectors = conn.execute("SELECT COUNT(*) FROM memory_vectors_rowids").fetchone()[0]
    finally:
        conn.close()
    return records, vectors


async def test_extension_loads_here():
    assert vec_extension_error() is None


async def test_add_get_and_search_nearest(backend):
    cat = await backend.add_segment(make_segment("the cat likes tuna fish"))
    await backend.add_segment(make_segment("python sqlite vector search"))

    stored = await backend.get_segment(cat)
    assert stored.content.text == "the cat likes tuna fish"
    assert len(stored.embedding) == DIM

    results = await backend.search_segments("tuna cat", limit=1)
    assert [r.id for r in results] == [cat]
    assert 0.0 < results[0].relevance_score <= 1.0
    assert await backend.count() == 2
    assert await backend.vector_count() == 2


async def test_search_applies_filter_and_relevance_floor(backend):
    await backend.add_segment(make_segment("alpha beta", "NOTE", metadata={"session_id": "s1"}))
    wanted = await backend.add_segment(
        make_segment("alpha beta", "USER_FACT", metadata={"session_id": "s2"})
    )

    by_type = await backend.search_segments("alpha beta", filter_dict={"type": "USER_FACT"})
    assert [r.id for r in by_type] == [wanted]
    by_meta = await backend.search_segments("alpha beta", filter_dict={"session_id": "s2"})
    assert [r.id for r in by_meta] == [wanted]
    assert await backend.search_segments("zzz qqq", min_relevance=0.99) == []


async def test_recent_is_newest_first_with_filter(backend):
    now = datetime.now(timezone.utc)
    old = await backend.add_segment(make_segment("old", timestamp=now - timedelta(days=2)))
    new = await backend.add_segment(make_segment("new", timestamp=now))
    chunk = await backend.add_segment(
        make_segment("chunk", "DOCUMENT_CHUNK", timestamp=now - timedelta(days=1))
    )

    assert [s.id for s in await backend.get_recent_segments(10)] == [new, chunk, old]
    assert [s.id for s in await backend.get_recent_segments(1)] == [new]
    only = await backend.get_recent_segments(10, {"type": "DOCUMENT_CHUNK"})
    assert [s.id for s in only] == [chunk]


async def test_forgetting_removes_row_and_vector_and_search_cannot_return_it(tmp_path):
    """The owner's reason for sqlite-vec: a forgotten fact leaves nothing behind."""
    config = make_config(tmp_path)
    store = SqliteVecMemoryBackend(config, FakeEmbedder())
    await store.initialize()
    secret_vector = [1234.5, -987.25, 55.125, 0.5, 7.75, -3.5, 42.0, 9.0]
    secret = make_segment(
        "SECRETFACT the gate code is 4417", "USER_FACT", embedding=list(secret_vector)
    )
    await store.add_segment(secret)
    keep = await store.add_segment(make_segment("the gate is painted green"))
    db_path = Path(config.memory_manager.sqlite_path)
    assert b"SECRETFACT" in store_bytes(db_path)
    assert float32_bytes(secret_vector) in store_bytes(db_path)
    before = await store.search_segments("SECRETFACT the gate code is 4417", limit=5)
    assert secret.id in [r.id for r in before]

    removed = await store.delete_segments({"id": secret.id})

    assert removed == 1
    assert await store.get_segment(secret.id) is None
    assert await store.count() == 1
    assert await store.vector_count() == 1
    found = await store.search_segments("SECRETFACT the gate code is 4417", limit=10)
    assert [r.id for r in found] == [keep]
    assert secret.id not in [s.id for s in await store.get_recent_segments(100)]

    await store.close()
    # Read without the extension: the row is gone and exactly one vector row is left.
    assert _raw_counts(db_path, secret.id) == (0, 1)
    # The text and the vector's bytes are gone from the file itself, not just unlinked.
    on_disk = store_bytes(db_path)
    assert b"SECRETFACT" not in on_disk
    assert float32_bytes(secret_vector) not in on_disk


async def test_empty_filter_deletes_nothing(backend):
    await backend.add_segment(make_segment("stay"))
    assert await backend.delete_segments({}) == 0
    assert await backend.count() == 1


async def test_failed_vector_write_rolls_the_record_back(backend, monkeypatch):
    def boom(_vector):
        raise RuntimeError("vector write failed")

    monkeypatch.setattr("core.sqlite_memory_backend._serialize", boom)
    with pytest.raises(RuntimeError):
        await backend.add_segment(make_segment("half written"))
    monkeypatch.undo()

    assert await backend.count() == 0
    assert await backend.vector_count() == 0
    # The write connection is usable again after the rollback.
    await backend.add_segment(make_segment("whole"))
    assert await backend.count() == 1


async def test_failed_delete_rolls_back_both_tables(backend, monkeypatch):
    seg_id = await backend.add_segment(make_segment("still here"))

    async def half_delete(conn, rowids):
        await conn.execute("DELETE FROM memory_vectors WHERE rowid=?", (rowids[0],))
        raise RuntimeError("crash between the two deletes")

    monkeypatch.setattr(backend, "_delete_rowids", half_delete)
    with pytest.raises(RuntimeError):
        await backend.delete_segments({"id": seg_id})

    assert await backend.count() == 1
    assert await backend.vector_count() == 1
    assert [r.id for r in await backend.search_segments("still here")] == [seg_id]


async def test_update_replaces_text_and_vector_together(backend):
    seg_id = await backend.add_segment(make_segment("favourite colour is blue"))
    await backend.add_segment(make_segment("unrelated filler words"))

    changed = make_segment("favourite colour is green")
    changed.id = seg_id
    assert await backend.update_segment(changed) is True

    assert (await backend.get_segment(seg_id)).content.text == "favourite colour is green"
    assert await backend.vector_count() == 2
    assert (await backend.search_segments("favourite colour is green", limit=1))[0].id == seg_id
    # The stored vector is the new text's, not the old one's.
    expected = await FakeEmbedder().get_embedding("favourite colour is green")
    assert (await backend.get_segment(seg_id)).embedding == expected

    missing = make_segment("nobody")
    assert await backend.update_segment(missing) is False


async def test_update_that_cannot_embed_drops_the_old_vector(backend):
    seg_id = await backend.add_segment(make_segment("old text with a vector"))
    backend.llm_interface.fail = True
    changed = make_segment("new text, embedding model down")
    changed.id = seg_id

    assert await backend.update_segment(changed) is True

    assert await backend.vector_count() == 0
    assert (await backend.get_segment(seg_id)).embedding is None


async def test_wrong_size_embedding_is_stored_without_a_vector(backend):
    seg_id = await backend.add_segment(make_segment("odd", embedding=[1.0, 2.0]))
    assert await backend.count() == 1
    assert await backend.vector_count() == 0
    assert (await backend.get_segment(seg_id)).embedding is None


async def test_skip_types_get_no_vector(backend):
    await backend.add_segment(make_segment("routing output", "INTENT_ANALYSIS"))
    assert await backend.count() == 1
    assert await backend.vector_count() == 0
    assert backend.llm_interface.calls == 0


async def test_prune_keeps_most_important_and_removes_their_vectors(backend):
    backend.settings.max_memory_segments = 2
    low = await backend.add_segment(make_segment("low", importance=0.1))
    high = await backend.add_segment(make_segment("high", importance=0.9))
    mid = await backend.add_segment(make_segment("mid", importance=0.5))

    await backend.prune_memory()

    assert {s.id for s in await backend.get_recent_segments(10)} == {high, mid}
    assert await backend.get_segment(low) is None
    assert await backend.vector_count() == 2


async def test_close_leaves_one_file_and_data_survives_reopen(tmp_path):
    config = make_config(tmp_path)
    first = SqliteVecMemoryBackend(config, FakeEmbedder())
    await first.initialize()
    seg_id = await first.add_segment(make_segment("survives a restart"))
    db_path = Path(config.memory_manager.sqlite_path)
    assert Path(str(db_path) + "-wal").exists()

    await first.close()

    # A clean close folds the write-ahead log into the file and removes it.
    assert not Path(str(db_path) + "-wal").exists()
    assert first.db is None
    await first.close()  # closing twice is harmless

    second = SqliteVecMemoryBackend(config, FakeEmbedder())
    await second.initialize()
    try:
        assert (await second.get_segment(seg_id)).content.text == "survives a restart"
        assert (await second.search_segments("survives restart"))[0].id == seg_id
    finally:
        await second.close()


async def test_changed_vector_size_keeps_records_and_drops_vectors(tmp_path):
    config = make_config(tmp_path, dim=8)
    first = SqliteVecMemoryBackend(config, FakeEmbedder(8))
    await first.initialize()
    seg_id = await first.add_segment(make_segment("kept across a model change"))
    await first.close()

    config.memory_manager.vector_dim = 4
    second = SqliteVecMemoryBackend(config, FakeEmbedder(4))
    await second.initialize()
    try:
        assert (await second.get_segment(seg_id)).content.text == "kept across a model change"
        assert await second.vector_count() == 0
        new_id = await second.add_segment(make_segment("new model text"))
        assert (await second.search_segments("new model text"))[0].id == new_id
    finally:
        await second.close()


async def test_records_carry_their_origin(backend):
    stated = await backend.add_segment(
        make_segment("my dog is called Rex", "USER_FACT", metadata={"origin": "owner_stated"})
    )
    other = await backend.add_segment(make_segment("page said the sky is red", "TOOL_RESPONSE"))

    assert (await backend.get_segment(stated)).metadata["origin"] == "owner_stated"
    assert (await backend.get_segment(other)).metadata["origin"] == "other"
    only = await backend.get_recent_segments(10, {"origin": "owner_stated"})
    assert [s.id for s in only] == [stated]
    async with backend.db.read().execute(
        "SELECT origin FROM memory_records WHERE id=?", (other,)
    ) as cur:
        assert (await cur.fetchone())[0] == "other"


async def test_memory_manager_passes_update_and_close_through(tmp_path):
    manager = MemoryManager(make_config(tmp_path), FakeEmbedder())
    await manager.initialize()
    assert isinstance(manager.backend, SqliteVecMemoryBackend)
    seg_id = await manager.add_memory(type="NOTE", source="t", content_text="first wording")
    changed = make_segment("second wording")
    changed.id = seg_id

    assert await manager.update_memory(changed) is True
    assert (await manager.get_memory(seg_id)).content.text == "second wording"
    assert await manager.delete_segments({"id": seg_id}) == 1

    await manager.close()
    assert manager.backend.db is None


async def test_batch_add_is_searchable(tmp_path):
    manager = MemoryManager(make_config(tmp_path), FakeEmbedder())
    await manager.initialize()
    try:
        ids = await manager.add_memory_batch([make_segment("one apple"), make_segment("two pears")])
        assert len(ids) == 2
        assert (await manager.search_memory("apple", limit=1))[0].id == ids[0]
    finally:
        await manager.close()


_NO_CLOSE_SCRIPT = """
import asyncio, sys
from core.config import WitsV3Config
from core.memory_manager import MemoryManager

class Embedder:
    async def get_embedding(self, text, model=None):
        return [1.0] * 8

async def main():
    config = WitsV3Config()
    config.memory_manager.vector_dim = 8
    config.memory_manager.sqlite_path = sys.argv[1]
    config.memory_manager.memory_file_path = sys.argv[1] + ".none.json"
    manager = MemoryManager(config, Embedder())
    await manager.initialize()
    await manager.add_memory(type="NOTE", source="t", content_text="never closed")

asyncio.run(main())
print("returned")
"""


async def test_a_script_that_never_closes_the_store_still_exits_and_keeps_its_data(tmp_path):
    """The store's worker threads are daemon threads, so a missed close cannot hang exit."""
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[2]
    db_path = tmp_path / "unclosed.sqlite3"
    done = subprocess.run(
        [sys.executable, "-c", _NO_CLOSE_SCRIPT, str(db_path)],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "returned" in done.stdout

    config = make_config(tmp_path)
    config.memory_manager.sqlite_path = str(db_path)
    reopened = SqliteVecMemoryBackend(config, FakeEmbedder())
    await reopened.initialize()
    try:
        assert [s.content.text for s in await reopened.get_recent_segments(5)] == ["never closed"]
    finally:
        await reopened.close()


async def test_filtered_search_finds_a_fact_behind_many_nearer_rows(backend):
    """Recall by type must not be crowded out by transcript rows (the native loop's use)."""
    for _ in range(60):
        await backend.add_segment(make_segment("tacoma truck oil change", "USER_INPUT"))
    fact = await backend.add_segment(make_segment("my truck is a tacoma", "USER_FACT"))

    found = await backend.search_segments(
        "tacoma truck oil change", limit=3, filter_dict={"type": "USER_FACT"}
    )

    assert [r.id for r in found] == [fact]
    assert found[0].embedding is None
