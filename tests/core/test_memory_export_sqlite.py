"""The JSON and CSV exports read from the SQLite store (2.8: JSON is export only)."""

from __future__ import annotations

import csv
import json

import pytest

from core.memory_export import MemoryExporter
from core.memory_manager import MemoryManager
from tests.core.sqlite_memory_helpers import DIM, FakeEmbedder, make_config

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def manager(tmp_path, monkeypatch):
    async def allow(path, _mode):
        from pathlib import Path

        return Path(path)

    monkeypatch.setattr("core.memory_export._checked", allow)
    mgr = MemoryManager(make_config(tmp_path), FakeEmbedder())
    await mgr.initialize()
    await mgr.add_memory(type="USER_FACT", source="wcca", content_text="likes green tea")
    await mgr.add_memory(type="NOTE", source="wcca", content_text="pump serial 4471")
    yield mgr
    await mgr.close()


async def test_json_export_carries_records_and_their_vectors(manager, tmp_path):
    out = tmp_path / "export.json"

    assert await MemoryExporter(manager).export_to_json(out) == 2

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["metadata"]["segment_count"] == 2
    texts = {seg["content"]["text"] for seg in data["segments"]}
    assert texts == {"likes green tea", "pump serial 4471"}
    assert all(len(seg["embedding"]) == DIM for seg in data["segments"])
    assert {seg["metadata"]["origin"] for seg in data["segments"]} == {"other"}


async def test_json_export_filter_and_no_embeddings(manager, tmp_path):
    out = tmp_path / "facts.json"
    exporter = MemoryExporter(manager)

    count = await exporter.export_to_json(
        out, filter_dict={"type": "USER_FACT"}, include_embeddings=False
    )

    assert count == 1
    segment = json.loads(out.read_text(encoding="utf-8"))["segments"][0]
    assert segment["content"]["text"] == "likes green tea"
    assert segment["embedding"] is None


async def test_csv_export_reads_the_sqlite_store(manager, tmp_path):
    out = tmp_path / "export.csv"

    assert await MemoryExporter(manager).export_to_csv(out) == 2

    with open(out, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["content_text"] for row in rows} == {"likes green tea", "pump serial 4471"}
