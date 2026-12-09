"""generate_chat with on_token: streamed NDJSON from a mock Ollama (plan C7)."""

from __future__ import annotations

import json

import httpx
import pytest

from core import turn_metrics
from core.config import WitsV3Config
from core.llm_interface import LLMMessage, OllamaInterface

_DONE = {"done": True, "eval_count": 7, "prompt_eval_count": 11, "eval_duration": 5_000_000}


def _ndjson(*chunks: dict) -> bytes:
    return "".join(json.dumps(c) + "\n" for c in chunks).encode()


def _content(text: str, **message) -> dict:
    return {"message": {"role": "assistant", "content": text, **message}, "done": False}


def _interface(replies: list, requests: list) -> OllamaInterface:
    """An OllamaInterface whose HTTP client answers /api/chat from ``replies`` in order."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["tools"]})
        requests.append(json.loads(request.content))
        reply = replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, content=reply)

    config = WitsV3Config()
    config.ollama_settings.retry_delay = 0.0
    iface = OllamaInterface(config)
    iface.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return iface


_MESSAGES = [LLMMessage(role="user", content="hi")]


async def test_streamed_deltas_reach_on_token_after_a_reset():
    requests: list = []
    body = _ndjson(_content("Hel"), _content(""), _content("lo"), {"message": {}, **_DONE})
    iface = _interface([body], requests)
    seen: list = []

    response = await iface.generate_chat(_MESSAGES, on_token=seen.append)

    assert seen == [None, "Hel", "lo"]
    assert response.content == "Hello"
    assert response.tool_calls is None
    assert requests[0]["stream"] is True


async def test_thinking_deltas_are_not_passed_on():
    body = _ndjson(
        {"message": {"content": "", "thinking": "secret plan"}, "done": False},
        _content("Answer"),
        {"message": {"content": ""}, **_DONE},
    )
    iface = _interface([body], [])
    seen: list = []

    response = await iface.generate_chat(_MESSAGES, on_token=seen.append)

    assert seen == [None, "Answer"]
    assert response.content == "Answer"


async def test_tool_calls_in_a_chunk_come_back_in_the_response():
    call = {"function": {"name": "read_file", "arguments": {"file_path": "a.txt"}}}
    body = _ndjson(
        _content("Looking"),
        _content("", tool_calls=[call]),
        {"message": {"content": ""}, **_DONE},
    )
    iface = _interface([body], [])

    response = await iface.generate_chat(_MESSAGES, on_token=lambda _: None)

    assert response.content == "Looking"
    assert response.tool_calls == [{"name": "read_file", "arguments": {"file_path": "a.txt"}}]


async def test_first_token_and_final_counts_are_recorded():
    body = _ndjson(_content("a"), _content("b"), {"message": {"content": ""}, **_DONE})
    iface = _interface([body], [])
    turn = turn_metrics.start_turn("test", "s", 2)

    await iface.generate_chat(_MESSAGES, on_token=lambda _: None)

    assert turn.first_token_ms is not None
    assert [c["endpoint"] for c in turn.llm_calls] == ["chat"]
    assert turn.llm_calls[0]["eval_tokens"] == 7
    assert turn.llm_calls[0]["prompt_tokens"] == 11


async def test_first_token_recorded_once_on_first_content_delta(monkeypatch):
    calls: list = []
    monkeypatch.setattr("core.ollama_chat_stream.record_first_token", lambda: calls.append(1))
    body = _ndjson(_content(""), _content("a"), _content("b"), {"message": {}, **_DONE})
    iface = _interface([body], [])

    await iface.generate_chat(_MESSAGES, on_token=lambda _: None)

    assert calls == [1]


async def test_without_on_token_the_request_is_not_streamed():
    requests: list = []
    reply = httpx.Response(200, json={"message": {"content": "plain"}, "done": True})
    iface = _interface([reply], requests)

    response = await iface.generate_chat(_MESSAGES)

    assert response.content == "plain"
    assert requests[0]["stream"] is False


async def test_a_raising_callback_does_not_break_the_call():
    def boom(_):
        raise RuntimeError("draft bug")

    body = _ndjson(_content("still"), _content(" fine"), {"message": {}, **_DONE})
    iface = _interface([body], [])

    response = await iface.generate_chat(_MESSAGES, on_token=boom)

    assert response.content == "still fine"


async def test_a_retry_sends_a_second_reset():
    body = _ndjson(_content("ok"), {"message": {}, **_DONE})
    iface = _interface([httpx.Response(503, text="busy"), body], [])
    seen: list = []

    response = await iface.generate_chat(_MESSAGES, on_token=seen.append)

    assert seen == [None, None, "ok"]
    assert response.content == "ok"


async def test_an_error_line_in_the_stream_fails_the_call():
    body = _ndjson(_content("par"), {"error": "model crashed"})
    iface = _interface([body], [])

    with pytest.raises(RuntimeError, match="model crashed"):
        await iface.generate_chat(_MESSAGES, on_token=lambda _: None)


async def test_a_400_on_a_streamed_call_reports_the_body():
    iface = _interface([httpx.Response(400, text="bad tools")], [])

    with pytest.raises(ValueError, match="bad tools"):
        await iface.generate_chat(_MESSAGES, on_token=lambda _: None)
