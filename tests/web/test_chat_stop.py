"""A stopped chat turn records an assistant reply (plan C7a)."""

import asyncio

from starlette.requests import Request

from core.schemas import StreamData
from tests.web.test_web_server import FakeSystem
from web.schemas import ChatRequest
from web.server import STOPPED_REPLY, create_app


class TwoStepControlCenter:
    """Yields one tool event, then a result the stopped stream must never reach."""

    async def run(self, user_input, conversation_history=None, session_id=None, **kwargs):
        yield StreamData(type="tool_call", content="Called read_file", source="orchestrator")
        yield StreamData(type="result", content="never sent", source="orchestrator")


def _chat_endpoint(app):
    return next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/chat")


def _owner_request() -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/chat",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
        "scheme": "http",
    }
    request = Request(scope)
    # Reason: the endpoint is called without the auth middleware, which sets these.
    request.state.auth_role = "owner"
    request.state.guest = None
    return request


async def _stop_after_first_stream_event(system) -> list[str]:
    """Drive the chat stream by hand and close it the way a client disconnect does."""
    endpoint = _chat_endpoint(create_app(system))
    response = await endpoint(ChatRequest(message="read the file"), _owner_request())
    stream = response.body_iterator
    seen = [await anext(stream), await anext(stream)]
    await stream.aclose()
    return seen


def test_stopped_stream_records_reply(tmp_path, monkeypatch):
    monkeypatch.delenv("WITSV3_WEB_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    system = FakeSystem(tmp_path)
    system.control_center = TwoStepControlCenter()

    seen = asyncio.run(_stop_after_first_stream_event(system))

    assert seen[0].startswith("event: session")
    assert "Called read_file" in seen[1]
    conversation = next(iter(system.session_histories.values()))
    assert [m.role for m in conversation.messages] == ["user", "assistant"]
    assert conversation.messages[-1].content == STOPPED_REPLY == "Stopped before finishing."


def test_stopped_stream_is_persisted(tmp_path, monkeypatch):
    monkeypatch.delenv("WITSV3_WEB_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "var" / "sessions").mkdir(parents=True)
    system = FakeSystem(tmp_path)
    system.control_center = TwoStepControlCenter()

    asyncio.run(_stop_after_first_stream_event(system))

    from core.session_store import load_persisted_sessions_into

    reloaded: dict = {}
    load_persisted_sessions_into(reloaded, "var")
    assert any(
        m.content == STOPPED_REPLY for conv in reloaded.values() for m in conv.messages
    ), reloaded
