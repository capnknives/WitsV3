"""Static checks for the stop button and the activity line (no JS test runner in this repo)."""

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "web" / "static"
HTML_SINKS = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write")


def _read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def _send_message_source() -> str:
    """The body of sendMessage in app.js, up to the composer submit listener."""
    src = _read("app.js")
    start = src.index("async function sendMessage(text)")
    return src[start : src.index('$("#composer").addEventListener("submit"', start)]


def test_index_loads_chat_activity_before_app():
    html = _read("index.html")
    activity = html.index('<script src="/chat-activity.js"></script>')
    assert activity < html.index('<script src="/app.js"></script>')


def test_index_loads_chat_markdown_before_app():
    html = _read("index.html")
    markdown = html.index('<script src="/chat-markdown.js"></script>')
    assert markdown < html.index('<script src="/app.js"></script>')
    server = (STATIC.parent / "server.py").read_text(encoding="utf-8")
    assert server.count('"/chat-markdown.js"') == 2  # public path and route


@pytest.mark.parametrize("sink", HTML_SINKS)
def test_chat_markdown_has_no_html_sinks(sink):
    assert sink not in _read("chat-markdown.js")


def test_chat_markdown_builds_text_only_nodes():
    src = _read("chat-markdown.js")
    assert "global.WitsMarkdown = { renderInto, tokenize }" in src
    assert src.count("global.") == 1
    assert "node.textContent = token.text" in src
    assert "document.createTextNode(token.text)" in src
    # Bold needs a non-space at both ends and stays on one line.
    assert r"\*\*(?=\S)([^\n]*?\S)\*\*" in src


def test_assistant_replies_render_through_markdown():
    src = _read("app.js")
    start = src.index("function addAssistantMsg(")
    body = src[start : src.index("function addErrorMsg(", start)]
    assert "WitsMarkdown.renderInto(node, text)" in body


def test_saved_activity_is_replayed_on_load():
    src = _read("app.js")
    start = src.index("function renderChatMessages(")
    body = src[start : src.index("async function switchSession(", start)]
    assert body.index("replayActivity(m.activity)") < body.index("addAssistantMsg(m.content)")
    replay = src[src.index("function replayActivity(") : start]
    assert "WitsActivity.createActivityLine(chatEl)" in replay
    assert "activity.addObservation(ev.content, ev.source)" in replay
    assert "activity.addTool(ev.content)" in replay


@pytest.mark.parametrize("sink", HTML_SINKS)
def test_chat_activity_has_no_html_sinks(sink):
    assert sink not in _read("chat-activity.js")


def test_chat_activity_exposes_one_namespace():
    src = _read("chat-activity.js")
    assert "global.WitsActivity = {" in src
    assert "createActivityLine" in src
    assert src.count("global.") == 1


def test_chat_fetch_gets_abort_signal():
    body = _send_message_source()
    assert "new AbortController()" in body
    call = body[body.index('api("/api/chat"') : body.index("res.body.getReader()")]
    assert "signal: abort.signal" in call


def test_api_helper_passes_options_to_fetch():
    assert re.search(r"fetch\(path, \{ \.\.\.opts,", _read("app.js"))


def test_stopped_note_replaces_server_error_when_aborted():
    body = _send_message_source()
    aborted = body.index("if (abort.signal.aborted)")
    assert aborted < body.index("Can't reach the WITS web server.")
    assert "addStoppedNote()" in body[aborted:]
    assert 'el("div", "turn-note", "Stopped.")' in _read("app.js")


def test_finally_resets_busy_and_button():
    body = _send_message_source()
    tail = body[body.index("} finally {") :]
    assert "busy = false;" in tail
    assert "setSendButtonMode(false);" in tail


def test_stop_label_and_busy_guards():
    src = _read("app.js")
    assert 'running ? "Stop" : "Send"' in src
    assert 'sendBtn.setAttribute("aria-label", label)' in src
    assert 'if (!busy) $("#composer").requestSubmit();' in src
    assert 'aria-label="Send"' in _read("index.html")


def test_tool_events_go_through_the_activity_line():
    body = _send_message_source()
    assert "WitsActivity.createActivityLine(chatEl" in body
    assert "activity.addTool(" in body
    assert "activity.addObservation(" in body
    assert "addToolChip" not in _read("app.js")


def test_send_waits_for_a_new_chat_in_flight():
    # Reason: a message sent during POST /api/sessions used the old session id and was
    # then cleared from the screen (Dec 8 browser check).
    body = _send_message_source()
    wait = body.index("if (newChatPending) await newChatPending")
    assert body.index("busy = true;") < wait < body.index("addUserMsg(text)")
    assert wait < body.index("session_id: sessionId")


def test_new_chat_is_single_flight_and_not_started_mid_turn():
    src = _read("app.js")
    start = src.index("function startNewChat()")
    body = src[start : src.index("async function createNewChat()", start)]
    assert "if (busy) return Promise.resolve();" in body
    assert "if (newChatPending) return newChatPending;" in body
    assert "newChatPending = null;" in body
    create = src[src.index("async function createNewChat()") :]
    create = create[: create.index("addEventListener")]
    assert create.index("sessionId = body.session_id;") < create.index("addAssistantMsg(")


def test_new_chat_keeps_the_old_session_when_the_server_fails():
    # Gemini Dec 9 audit: with no res.ok check a server error set sessionId to undefined
    # and stored "undefined" in localStorage.
    src = _read("app.js")
    create = src[src.index("async function createNewChat()") :]
    create = create[: create.index("addEventListener")]
    guard = create.index("res.ok")
    check = create.index('typeof body.session_id !== "string"')
    assign = create.index("sessionId = body.session_id;")
    assert guard < check < assign < create.index('localStorage.setItem("wits_session"')
    assert create.count("sessionId =") == 1
    assert "Couldn't start a new chat" in create[assign:]
