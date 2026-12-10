"""Sessions in the SQLite store; JSON files are import and export only (2.8)."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

from core.schemas import ConversationHistory
from core.session_store import (
    export_sessions_to_json,
    import_json_sessions,
    load_sessions_sqlite,
    persist_session,
    restore_sessions,
    save_session,
)
from tests.core.sqlite_memory_helpers import make_config


def _conversation(session_id: str, *lines: str) -> ConversationHistory:
    conv = ConversationHistory(session_id=session_id)
    conv.title = f"Chat {session_id}"
    for index, line in enumerate(lines):
        conv.add_message("user" if index % 2 == 0 else "assistant", line)
    return conv


def test_save_and_restore_round_trip_in_sqlite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = make_config(tmp_path)
    conv = _conversation("sess-1", "hello", "hi there")
    conv.stream_traces.append({"turn": 1, "events": [{"type": "tool_call"}]})

    save_session(conv, config)
    conv.add_message("user", "one more")
    save_session(conv, config)

    restored: dict = {}
    assert restore_sessions(restored, config) == 1
    assert [m.content for m in restored["sess-1"].messages] == ["hello", "hi there", "one more"]
    assert restored["sess-1"].title == "Chat sess-1"
    assert restored["sess-1"].stream_traces == conv.stream_traces
    # Nothing is written as JSON any more.
    assert not (tmp_path / "var" / "sessions").exists()

    conn = sqlite3.connect(config.memory_manager.sessions_sqlite_path)
    try:
        row = conn.execute("SELECT title, message_count FROM sessions").fetchone()
    finally:
        conn.close()
    assert row == ("Chat sess-1", 3)
    # Each call closes its connection, so no write-ahead log is left open.
    assert not Path(config.memory_manager.sessions_sqlite_path + "-wal").exists()


def test_unsafe_session_id_is_not_stored(tmp_path):
    config = make_config(tmp_path)
    save_session(_conversation("../escape", "x"), config)
    assert load_sessions_sqlite(Path(config.memory_manager.sessions_sqlite_path)) == {}


def test_old_json_sessions_are_imported_once_and_left_in_place(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    config = make_config(tmp_path)
    first = persist_session(_conversation("old-1", "from json", "yes"), "var")
    second = persist_session(_conversation("old-2", "also json"), "var")
    (tmp_path / "var" / "sessions" / "broken.json").write_text("{ nope", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in (first, second)}

    restored: dict = {}
    with caplog.at_level(logging.INFO, logger="WitsV3.SessionStore"):
        assert restore_sessions(restored, config) == 2
    assert set(restored) == {"old-1", "old-2"}
    assert "2 found, 2 imported" in caplog.text
    assert {p.name: p.read_bytes() for p in (first, second)} == before

    # A later change to the JSON file is not imported: the import ran once.
    persist_session(_conversation("old-1", "edited behind our back"), "var")
    persist_session(_conversation("late-3", "added later"), "var")
    assert import_json_sessions(Path(config.memory_manager.sessions_sqlite_path), "var") is None
    again: dict = {}
    assert restore_sessions(again, config) == 2
    assert again["old-1"].messages[0].content == "from json"


def test_import_does_not_overwrite_a_session_already_in_sqlite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = make_config(tmp_path)
    save_session(_conversation("same", "the sqlite copy"), config)
    persist_session(_conversation("same", "the json copy"), "var")

    restored: dict = {}
    restore_sessions(restored, config)
    assert restored["same"].messages[0].content == "the sqlite copy"


def test_sessions_already_in_memory_are_not_replaced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = make_config(tmp_path)
    save_session(_conversation("live", "stored"), config)
    live = _conversation("live", "in memory")
    target = {"live": live}
    restore_sessions(target, config)
    assert target["live"] is live


def test_export_writes_json_files_from_sqlite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = make_config(tmp_path)
    save_session(_conversation("web:abc", "export me", "ok"), config)

    out = tmp_path / "exported"
    assert export_sessions_to_json(config, out) == 1
    data = json.loads((out / "web_abc.json").read_text(encoding="utf-8"))
    assert ConversationHistory.model_validate(data).messages[0].content == "export me"


def test_other_backends_keep_using_json_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = make_config(tmp_path, backend="faiss_cpu")
    save_session(_conversation("json-1", "still a file"), config)

    assert (tmp_path / "var" / "sessions" / "json-1.json").is_file()
    assert not Path(config.memory_manager.sessions_sqlite_path).exists()
    restored: dict = {}
    assert restore_sessions(restored, config) == 1
    assert restored["json-1"].messages[0].content == "still a file"
