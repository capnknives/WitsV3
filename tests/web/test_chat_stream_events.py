"""/api/chat: metadata, token, draft_clear and trace events (plan C7, UI package U3)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.schemas import StreamData
from tests.web.test_chat_stop import _chat_endpoint, _owner_request
from tests.web.test_web_server import FakeSystem, _parse_sse
from web.schemas import ChatRequest
from web.server import PUBLIC_PATHS, create_app
from web.stream_payload import hidden_from_guest, stream_metadata

STATIC = Path(__file__).resolve().parents[2] / "web" / "static"
HTML_SINKS = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write")


def _event(kind: str, content: str = "", metadata=None) -> StreamData:
    return StreamData(type=kind, content=content, source="native", metadata=metadata)


class StreamingControlCenter:
    """A native-loop turn: draft text, a tool round, a refused call, then the reply."""

    EVENTS = [
        _event("token", "Let me "),
        _event("token", "look."),
        _event("draft_clear"),
        _event("tool_call", "Called read_file", {"tool_name": "read_file", "ok": True}),
        _event("tool_call", "indexing", {"tool_name": "ingest", "progress_phase": "embedding"}),
        _event(
            "trace",
            "Refused a call to write_file",
            {"tool_name": "write_file", "outcome": "rejected", "reason": "Not asked for."},
        ),
        _event("token", "The file says hi."),
        _event("result", "The file says hi."),
    ]

    async def run(self, user_input, conversation_history=None, session_id=None, **kwargs):
        for event in self.EVENTS:
            yield event


def _stream_payloads(system, request=None) -> list[dict]:
    async def collect() -> str:
        endpoint = _chat_endpoint(create_app(system))
        response = await endpoint(ChatRequest(message="read it"), request or _owner_request())
        return "".join([chunk async for chunk in response.body_iterator])

    return _parse_sse(asyncio.run(collect()))


@pytest.fixture
def system(tmp_path, monkeypatch):
    monkeypatch.delenv("WITSV3_WEB_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    fake = FakeSystem(tmp_path)
    fake.control_center = StreamingControlCenter()
    return fake


def test_owner_gets_every_event_with_its_metadata(system):
    events = _stream_payloads(system)

    stream = [data for name, data in events if name == "stream"]
    assert [d["type"] for d in stream] == [e.type for e in StreamingControlCenter.EVENTS]
    assert stream[3]["metadata"] == {"tool_name": "read_file", "ok": True}
    assert stream[4]["metadata"]["progress_phase"] == "embedding"
    assert stream[5]["metadata"]["outcome"] == "rejected"
    assert "metadata" not in stream[0] and "metadata" not in stream[-1]
    assert events[-1] == ("done", {"final": "The file says hi."})


def test_saved_reply_is_the_result_only(system):
    _stream_payloads(system)

    conversation = next(iter(system.session_histories.values()))
    assert [m.role for m in conversation.messages] == ["user", "assistant"]
    reply = conversation.messages[-1]
    assert reply.content == "The file says hi."
    # Reason: draft and trace events are live-only; the saved trace is what ran.
    assert [t["type"] for t in reply.metadata["tool_traces"]] == ["tool_call", "tool_call"]
    assert "Let me" not in json.dumps(reply.metadata)


def test_a_turn_that_is_not_the_owners_gets_no_draft_events_and_guest_metadata_only(system):
    request = _owner_request()
    request.state.auth_role = "anonymous"

    events = _stream_payloads(system, request)

    stream = [data for name, data in events if name == "stream"]
    assert not {"token", "draft_clear"} & {d["type"] for d in stream}
    assert [d.get("metadata") for d in stream if d["type"] == "tool_call"] == [
        None,
        {"progress_phase": "embedding"},
    ]
    assert events[-1][0] == "done"


def test_metadata_that_cannot_be_serialised_is_dropped():
    event = _event("tool_call", "Called x", {"tool_name": "x", "handle": object()})
    assert stream_metadata(event, owner=True) is None
    assert stream_metadata(_event("result", "hi"), owner=True) is None
    assert stream_metadata(_event("result", "hi", {}), owner=True) is None


def test_guest_metadata_is_limited_to_the_progress_phase():
    event = _event("tool_call", "x", {"session_id": "s1", "file": "/a", "progress_phase": "p"})
    assert stream_metadata(event, owner=True) == event.metadata
    assert stream_metadata(event, owner=False) == {"progress_phase": "p"}
    assert stream_metadata(_event("tool_call", "x", {"session_id": "s1"}), owner=False) is None


def test_hidden_from_guest_covers_only_draft_events():
    assert hidden_from_guest(_event("token", "x"), owner=False)
    assert hidden_from_guest(_event("draft_clear"), owner=False)
    assert not hidden_from_guest(_event("token", "x"), owner=True)
    assert not hidden_from_guest(_event("result", "x"), owner=False)
    assert not hidden_from_guest(_event("trace", "x"), owner=False)


# ---------------------------------------------------------------- static files


def _read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def _send_message_source() -> str:
    src = _read("app.js")
    start = src.index("async function sendMessage(text)")
    return src[start : src.index('$("#composer").addEventListener("submit"', start)]


@pytest.mark.parametrize("sink", HTML_SINKS)
def test_chat_stream_has_no_html_sinks(sink):
    assert sink not in _read("chat-stream.js")


def test_chat_stream_exposes_one_namespace_and_sets_text_only():
    src = _read("chat-stream.js")
    assert "global.WitsStream = { createDraft }" in src
    assert src.count("global.") == 1
    assert "node.textContent = text" in src
    assert 'node.className = "msg assistant draft"' in src
    assert 'node.classList.add("cut-off")' in src
    for method in ("append(delta)", "clear()", "finish()", "stop()"):
        assert method in src


def test_index_loads_chat_stream_before_app():
    html = _read("index.html")
    stream = html.index('<script src="/chat-stream.js"></script>')
    assert stream < html.index('<script src="/app.js"></script>')


def test_server_serves_chat_stream_js(system):
    assert "/chat-stream.js" in PUBLIC_PATHS
    response = TestClient(create_app(system)).get("/chat-stream.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert "WitsStream" in response.text


def test_send_message_drives_the_draft():
    body = _send_message_source()
    assert "WitsStream.createDraft(chatEl, { onChange: scrollDown })" in body
    assert 'payload.type === "token"' in body and "draft.append(payload.content)" in body
    assert 'payload.type === "draft_clear"' in body and "draft.clear()" in body
    result = body[body.index('payload.type === "result"') :]
    assert result.index("draft.finish()") < result.index("addAssistantMsg(payload.content)")
    error = body[body.index('payload.type === "error"') :]
    assert error.index("draft.finish()") < error.index("addErrorMsg(payload.content")
    stopped = body[body.index("if (abort.signal.aborted)") :]
    assert stopped.index("draft.stop()") < stopped.index("addStoppedNote()")


def test_send_message_adds_no_html_sink():
    body = _send_message_source()
    for sink in HTML_SINKS:
        assert sink not in body


def test_trace_events_go_to_the_activity_line_as_text():
    assert 'payload.type === "trace") activity.addNote(payload.content)' in _send_message_source()
    src = _read("chat-activity.js")
    note = src[src.index("addNote(text)") :]
    assert 'makeNode("div", "tool-chip tool-note"' in note[: note.index("};")]


def test_draft_styles_exist():
    css = _read("style.css")
    assert ".msg.assistant.draft" in css
    assert ".msg.assistant.draft.cut-off" in css
