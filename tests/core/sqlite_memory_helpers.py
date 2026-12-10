"""Shared helpers for the SQLite memory store tests (roadmap 2.8)."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

from core.config import WitsV3Config
from core.memory_manager import MemorySegment, MemorySegmentContent

DIM = 8


class FakeEmbedder:
    """Deterministic bag-of-words embeddings; counts calls and can be switched off."""

    def __init__(self, dim: int = DIM):
        self.dim = dim
        self.calls = 0
        self.fail = False

    async def get_embedding(self, text: str, model: str | None = None) -> list[float]:
        self.calls += 1
        if self.fail:
            raise ConnectionError("embedding model not reachable")
        vector = [0.0] * self.dim
        for word in text.lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        return vector


def make_config(tmp_path: Path, backend: str = "sqlite", dim: int = DIM) -> WitsV3Config:
    config = WitsV3Config()
    config.memory_manager.backend = backend
    config.memory_manager.vector_dim = dim
    config.memory_manager.sqlite_path = str(tmp_path / "data" / "wits_memory.sqlite3")
    config.memory_manager.sessions_sqlite_path = str(tmp_path / "data" / "wits_sessions.sqlite3")
    config.memory_manager.memory_file_path = str(tmp_path / "data" / "wits_memory.json")
    config.memory_manager.faiss_index_path = str(tmp_path / "data" / "wits_faiss_index.bin")
    return config


def make_segment(text: str, seg_type: str = "NOTE", **kwargs) -> MemorySegment:
    return MemorySegment(
        type=seg_type, source="test", content=MemorySegmentContent(text=text), **kwargs
    )


def float32_bytes(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def store_bytes(db_path: Path) -> bytes:
    """Everything SQLite has on disk for this store: the file and its write-ahead log."""
    data = b""
    for path in (db_path, Path(str(db_path) + "-wal")):
        if path.exists():
            data += path.read_bytes()
    return data
