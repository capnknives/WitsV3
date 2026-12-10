"""A reply that times out is not sent again; a connection error still is (stall fix)."""

from __future__ import annotations

import json

import httpx
import pytest

from core.config import WitsV3Config
from core.llm_interface import LLMMessage, OllamaInterface
from core.llm_retry import ReplyTimeoutError, reply_timed_out

_MESSAGES = [LLMMessage(role="user", content="hi")]
_CHAT_OK = {"message": {"role": "assistant", "content": "Hello"}, "done": True}


def _stream_body(done_reason: str = "stop") -> bytes:
    chunks = [
        {"message": {"content": "Hello"}, "done": False},
        {"message": {"content": ""}, "done": True, "done_reason": done_reason, "eval_count": 2},
    ]
    return "".join(json.dumps(c) + "\n" for c in chunks).encode()


def _interface(replies: list, requests: list) -> OllamaInterface:
    """An OllamaInterface whose client answers from ``replies``; an exception is raised."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["tools"]})
        requests.append((request.url.path, json.loads(request.content)))
        reply = replies.pop(0)
        if isinstance(reply, type) and issubclass(reply, Exception):
            raise reply("scripted", request=request)
        if isinstance(reply, bytes):
            return httpx.Response(200, content=reply)
        return httpx.Response(200, json=reply)

    config = WitsV3Config()
    config.ollama_settings.retry_delay = 0.0
    iface = OllamaInterface(config)
    iface.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return iface


def test_only_a_read_timeout_counts_as_a_reply_that_timed_out():
    assert reply_timed_out(httpx.ReadTimeout("slow"))
    for exc in (
        httpx.ConnectTimeout("down"),
        httpx.PoolTimeout("busy"),
        httpx.WriteTimeout("stuck"),
        httpx.ConnectError("refused"),
        httpx.ReadError("reset"),
    ):
        assert not reply_timed_out(exc)


@pytest.mark.parametrize("streamed", [False, True])
async def test_chat_read_timeout_is_not_sent_again(streamed):
    requests: list = []
    iface = _interface([httpx.ReadTimeout, _CHAT_OK, _CHAT_OK], requests)
    seen: list = []

    with pytest.raises(ReplyTimeoutError) as raised:
        await iface.generate_chat(_MESSAGES, on_token=seen.append if streamed else None)

    assert len(requests) == 1
    assert "120 seconds" in str(raised.value) and "not sent again" in str(raised.value)
    assert isinstance(raised.value, ValueError)  # callers that catch ValueError still do
    assert "failed to connect" not in str(raised.value).lower()  # Ollama is up
    assert seen == ([None] if streamed else [])


async def test_generate_text_read_timeout_is_not_sent_again():
    requests: list = []
    iface = _interface([httpx.ReadTimeout, {"response": "late"}], requests)

    with pytest.raises(ReplyTimeoutError):
        await iface.generate_text("hi")

    assert [path for path, _ in requests] == ["/api/generate"]


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError])
@pytest.mark.parametrize("streamed", [False, True])
async def test_chat_connection_error_is_still_retried(error, streamed):
    requests: list = []
    good = _stream_body() if streamed else _CHAT_OK
    iface = _interface([error, error, good], requests)

    response = await iface.generate_chat(_MESSAGES, on_token=(lambda _: None) if streamed else None)

    assert len(requests) == 3
    assert response.content == "Hello"


async def test_connection_error_on_every_attempt_still_ends_with_the_connect_message():
    requests: list = []
    iface = _interface([httpx.ConnectError] * 3, requests)

    with pytest.raises(ValueError, match="Failed to connect to Ollama") as raised:
        await iface.generate_chat(_MESSAGES)

    assert len(requests) == 3
    assert not isinstance(raised.value, ReplyTimeoutError)


async def test_embedding_read_timeout_is_still_retried():
    requests: list = []
    iface = _interface([httpx.ReadTimeout, {"embedding": [0.1, 0.2]}], requests)

    assert await iface.get_embedding("hello") == [0.1, 0.2]
    assert [path for path, _ in requests] == ["/api/embeddings"] * 2


# ---------------------------------------------------------------- done_reason and the cap


@pytest.mark.parametrize("streamed", [False, True])
async def test_num_predict_is_sent_and_done_reason_comes_back(streamed):
    requests: list = []
    good = _stream_body("length") if streamed else {**_CHAT_OK, "done_reason": "length"}
    iface = _interface([good], requests)

    response = await iface.generate_chat(
        _MESSAGES, num_predict=4096, on_token=(lambda _: None) if streamed else None
    )

    assert requests[0][1]["options"]["num_predict"] == 4096
    assert response.done_reason == "length"


@pytest.mark.parametrize("streamed", [False, True])
async def test_no_num_predict_and_no_done_reason_by_default(streamed):
    requests: list = []
    body = "".join(
        json.dumps(c) + "\n"
        for c in ({"message": {"content": "Hello"}, "done": False}, {"message": {}, "done": True})
    ).encode()
    iface = _interface([body if streamed else _CHAT_OK], requests)

    response = await iface.generate_chat(_MESSAGES, on_token=(lambda _: None) if streamed else None)

    assert "num_predict" not in requests[0][1]["options"]
    assert response.done_reason is None
