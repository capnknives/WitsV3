"""Backend choice: sqlite by default, FAISS when the vector extension cannot load (2.8)."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pytest

from core.config import WitsV3Config
from core.faiss_memory_backend import FaissCPUMemoryBackend
from core.memory_backend_factory import create_memory_backend
from core.memory_manager import BasicMemoryBackend, MemoryManager
from core.sqlite_memory_backend import SqliteVecMemoryBackend
from core.sqlite_store import vec_extension_error
from tests.core.sqlite_memory_helpers import FakeEmbedder, make_config


def test_sqlite_is_the_default_backend():
    assert WitsV3Config().memory_manager.backend == "sqlite"
    assert WitsV3Config().memory_manager.sqlite_path.endswith("wits_memory.sqlite3")


def test_sqlite_backend_is_built_when_the_extension_loads(tmp_path):
    backend = create_memory_backend(make_config(tmp_path), FakeEmbedder())
    assert isinstance(backend, SqliteVecMemoryBackend)


def test_faiss_is_still_selectable(tmp_path):
    backend = create_memory_backend(make_config(tmp_path, backend="faiss_cpu"), FakeEmbedder())
    assert type(backend) is FaissCPUMemoryBackend


def test_python_without_extension_loading_is_reported(monkeypatch):
    class NoExtensions:
        def close(self):
            pass

    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: NoExtensions())
    assert "without extension loading" in vec_extension_error()


def test_extension_that_fails_to_load_is_reported(monkeypatch):
    import sqlite_vec

    def refuse(_conn):
        raise sqlite3.OperationalError("not authorized")

    monkeypatch.setattr(sqlite_vec, "load", refuse)
    assert "did not load" in vec_extension_error()


def test_missing_package_is_reported(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_sqlite_vec(name, *args, **kwargs):
        if name == "sqlite_vec":
            raise ImportError("No module named 'sqlite_vec'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sqlite_vec)
    assert "not installed" in vec_extension_error()


@pytest.mark.asyncio
async def test_fallback_to_faiss_is_loud_and_keeps_both_stores(tmp_path, monkeypatch, caplog):
    """No extension: WITS starts on FAISS with the old file, and the SQLite file is untouched."""
    config = make_config(tmp_path)
    sqlite_first = MemoryManager(config, FakeEmbedder())
    await sqlite_first.initialize()
    kept_id = await sqlite_first.add_memory(type="NOTE", source="t", content_text="in sqlite")
    await sqlite_first.close()
    db_path = Path(config.memory_manager.sqlite_path)
    db_before = db_path.read_bytes()

    monkeypatch.setattr(
        "core.sqlite_store.vec_extension_error",
        lambda: "this Python's sqlite3 module was built without extension loading",
    )
    with caplog.at_level(logging.ERROR, logger="WitsV3.MemoryBackend"):
        manager = MemoryManager(config, FakeEmbedder())
    assert type(manager.backend) is FaissCPUMemoryBackend
    assert "MEMORY BACKEND FALLBACK" in caplog.text
    assert "without extension loading" in caplog.text

    await manager.initialize()
    new_id = await manager.add_memory(type="NOTE", source="t", content_text="saved on faiss")
    await manager.close()  # FAISS has no store to close; this must not raise

    saved = json.loads(Path(config.memory_manager.memory_file_path).read_text(encoding="utf-8"))
    assert [row["id"] for row in saved] == [new_id]
    assert db_path.read_bytes() == db_before

    # The extension is back: the SQLite record is still there, and the record saved on
    # FAISS in between is picked up from the old file.
    monkeypatch.undo()
    back = MemoryManager(config, FakeEmbedder())
    await back.initialize()
    try:
        assert isinstance(back.backend, SqliteVecMemoryBackend)
        assert (await back.get_memory(kept_id)).content.text == "in sqlite"
        assert (await back.get_memory(new_id)).content.text == "saved on faiss"
    finally:
        await back.close()


def test_fallback_to_basic_when_faiss_is_missing_too(tmp_path, monkeypatch, caplog):
    import builtins

    real_import = builtins.__import__

    def no_faiss(name, *args, **kwargs):
        if name == "core.faiss_memory_backend":
            raise ImportError("No module named 'faiss'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("core.sqlite_store.vec_extension_error", lambda: "no extension")
    monkeypatch.setattr(builtins, "__import__", no_faiss)
    with caplog.at_level(logging.ERROR, logger="WitsV3.MemoryBackend"):
        backend = create_memory_backend(make_config(tmp_path), FakeEmbedder())
    assert type(backend) is BasicMemoryBackend
    assert "FAISS is not available either" in caplog.text
