"""Chat providers beside Ollama (plan 2.4). Every request goes to a mocked transport."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from agents.native_loop_support import assistant_tool_message, resident_model, tool_reply
from agents.native_reply_cap import accepts_num_predict, hit_cap
from agents.native_token_stream import accepts_on_token
from core.config import WitsV3Config
from core.llm_interface import LLMMessage, OllamaInterface, get_llm_interface
from core.llm_retry import ReplyTimeoutError
from core.providers import (
    ProviderError,
    build_provider,
    is_loopback,
    is_private_safe,
    session_llm,
)

KEY = "sk-test-SECRET-123"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]
CALL = {"name": "read_file", "arguments": {"path": "a.txt"}}
HISTORY = [
    LLMMessage(role="system", content="You are WITS."),
    LLMMessage(role="user", content="read a.txt"),
    assistant_tool_message("", [CALL]),
    tool_reply(CALL, "hello"),
]
PROVIDERS = {
    "llama": {"type": "openai_compatible", "base_url": "http://127.0.0.1:8080/v1", "model": "q"},
    "cloud": {
        "type": "openai_compatible",
        "base_url": "https://api.example.com/v1",
        "model": "free-model",
        "api_key_env": "CLOUD_KEY",
    },
    "claude": {"type": "anthropic", "model": "claude-opus-5-5", "api_key_env": "ANTHROPIC_API_KEY"},
}


def sse(events: list[dict]) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"


def make(name: str, replies: list, requests: list, **overrides):
    """A provider whose client answers from ``replies``; an exception class is raised."""
    config = WitsV3Config(providers={name: {**PROVIDERS[name], "retry_delay": 0, **overrides}})

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = replies.pop(0)
        if isinstance(reply, type) and issubclass(reply, Exception):
            raise reply("scripted", request=request)
        if isinstance(reply, int):
            return httpx.Response(reply, text=f"error body echoing {KEY}")
        if isinstance(reply, bytes):
            return httpx.Response(200, content=reply)
        return httpx.Response(200, json=reply)

    provider = build_provider(config, name)
    provider.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return provider


def body(request: httpx.Request) -> dict:
    return json.loads(request.content)


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    monkeypatch.setenv("CLOUD_KEY", KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)


# --- defaults: nothing changes unless the owner configures a provider ------------------


def test_default_config_still_yields_ollama():
    config = WitsV3Config.from_yaml("config.yaml")
    assert config.providers == {} and config.conversation.provider is None
    ollama = get_llm_interface(config)
    assert isinstance(ollama, OllamaInterface)
    assert session_llm(config, ollama) is ollama
    assert resident_model(config, ollama) == resident_model(config)
    assert is_private_safe(ollama) and not is_private_safe(object())


def test_named_provider_serves_the_session_and_embeddings_stay_on_ollama():
    config = WitsV3Config(providers=PROVIDERS)
    config.conversation.provider = "llama"

    class Embedder:
        async def get_embedding(self, text, model=None):
            return [1.0]

    llm = session_llm(config, Embedder())
    assert llm.provider_name == "llama" and resident_model(config, llm) == "q"
    assert accepts_num_predict(llm.generate_chat) and accepts_on_token(llm.generate_chat)
    config.conversation.provider = "missing"
    with pytest.raises(ProviderError, match="missing"):
        session_llm(config, Embedder())


async def test_embeddings_are_delegated():
    class Embedder:
        async def get_embedding(self, text, model=None):
            return [1.0, 2.0]

    config = WitsV3Config(providers=PROVIDERS)
    assert await build_provider(config, "claude", Embedder()).get_embedding("x") == [1.0, 2.0]
    with pytest.raises(ProviderError):
        await build_provider(config, "claude").get_embedding("x")


# --- private_safe ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:8080/v1", True),
        ("http://127.0.0.1:8080/v1", True),
        ("http://[::1]:8080/v1", True),
        ("http://192.168.1.20:8080/v1", False),
        ("https://localhost.example.com/v1", False),
        ("https://api.example.com/v1", False),
        (None, False),
    ],
)
def test_is_loopback(url, expected):
    assert is_loopback(url) is expected


@pytest.mark.parametrize(
    ("name", "overrides", "expected"),
    [
        ("llama", {}, True),
        ("llama", {"private_safe": False}, False),
        ("cloud", {}, False),
        ("cloud", {"base_url": "http://192.168.1.20:8080/v1", "private_safe": True}, True),
        ("claude", {}, False),
        ("claude", {"private_safe": True}, False),
        ("claude", {"base_url": "http://127.0.0.1:9/", "private_safe": True}, False),
    ],
)
def test_private_safe_defaults(name, overrides, expected):
    provider = make(name, [], [], **overrides)
    assert provider.private_safe is expected and is_private_safe(provider) is expected


# --- keys ----------------------------------------------------------------------------------


async def test_key_comes_from_env_and_is_never_logged_or_shown(caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    requests: list = []
    provider = make("cloud", [401, 400], requests)
    assert KEY not in repr(provider) and KEY not in str(vars(provider))
    with pytest.raises(ProviderError, match="CLOUD_KEY") as refused:
        await provider.generate_chat(HISTORY)
    with pytest.raises(ProviderError) as bad:
        await provider.generate_chat(HISTORY)
    assert requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in str(refused.value) and KEY not in str(bad.value) and "***" in str(bad.value)
    assert KEY not in caplog.text
    monkeypatch.delenv("CLOUD_KEY")
    with pytest.raises(ProviderError, match="CLOUD_KEY"):
        await provider.generate_chat(HISTORY)
    assert len(requests) == 2  # nothing sent without the key


def test_a_key_in_the_config_is_refused_without_echoing_it(capsys):
    config = WitsV3Config(providers={"x": {**PROVIDERS["cloud"], "api_key_env": KEY}})
    assert KEY not in repr(config)
    with pytest.raises(ProviderError, match="name of an environment variable") as refused:
        build_provider(config, "x")
    assert KEY not in str(refused.value)


async def test_a_local_server_needs_no_key():
    requests: list = []
    provider = make("llama", [{"choices": [{"message": {"content": "hi"}}]}], requests)
    assert (await provider.generate_text("hello")) == "hi"
    assert "authorization" not in requests[0].headers


# --- OpenAI-compatible -----------------------------------------------------------------------


async def test_openai_request_shape_tool_calls_and_reply_cap():
    requests: list = []
    reply = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "b.txt"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }
    provider = make("cloud", [reply], requests)
    response = await provider.generate_chat(
        HISTORY, tools=TOOLS, model="qwen3:8b", temperature=0.2, num_predict=512
    )
    assert response.tool_calls == [{"name": "read_file", "arguments": {"path": "b.txt"}}]
    assert response.content == "" and response.done_reason == "stop"
    assert str(requests[0].url) == "https://api.example.com/v1/chat/completions"
    sent = body(requests[0])
    assert sent["model"] == "free-model" and sent["max_tokens"] == 512
    assert sent["temperature"] == 0.2 and sent["tools"] == TOOLS and "stream" not in sent
    assistant, tool = sent["messages"][2], sent["messages"][3]
    call = assistant["tool_calls"][0]
    assert call["function"] == {"name": "read_file", "arguments": '{"path": "a.txt"}'}
    assert tool == {"role": "tool", "tool_call_id": call["id"], "content": "hello"}
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool"]


async def test_openai_stream_and_length():
    events = [
        {"choices": [{"delta": {"role": "assistant", "reasoning_content": "hmm"}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "read_file"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"pa'}}]}}]},
        {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'th":"x"}'}}]},
                    "finish_reason": "length",
                }
            ]
        },
    ]
    requests: list = []
    provider = make("llama", [sse(events)], requests)
    tokens: list = []
    response = await provider.generate_chat(HISTORY, on_token=tokens.append)
    assert tokens == [None, "Hel", "lo"] and response.content == "Hello"
    assert response.tool_calls == [{"name": "read_file", "arguments": {"path": "x"}}]
    assert hit_cap(response) and body(requests[0])["stream"] is True
    assert "max_tokens" not in body(requests[0])


async def test_stream_text_and_json_format():
    requests: list = []
    stream = sse([{"choices": [{"delta": {"content": c}}]} for c in ("a", "b")])
    provider = make("llama", [stream, {"choices": [{"message": {"content": "{}"}}]}], requests)
    assert [chunk async for chunk in provider.stream_text("hi", stop_sequences=["X"])] == ["a", "b"]
    assert body(requests[0])["stop"] == ["X"]
    assert await provider.generate_text("hi", format="json", max_tokens=9) == "{}"
    assert body(requests[1])["response_format"] == {"type": "json_object"}
    assert body(requests[1])["max_tokens"] == 9


# --- Anthropic ---------------------------------------------------------------------------------

THINKING = {"type": "thinking", "thinking": "", "signature": "sig"}
TOOL_USE = {"type": "tool_use", "id": "toolu_real", "name": "read_file", "input": {"path": "b"}}


async def test_anthropic_request_shape_tool_calls_and_reply_cap():
    requests: list = []
    reply = {
        "content": [THINKING, {"type": "text", "text": "Reading."}, TOOL_USE],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 3, "output_tokens": 4},
    }
    done = {"content": [{"type": "text", "text": "Done"}], "stop_reason": "max_tokens"}
    provider = make("claude", [reply, done], requests)
    response = await provider.generate_chat(HISTORY, tools=TOOLS, temperature=0.2, num_predict=512)
    assert response.content == "Reading." and response.done_reason == "stop"
    assert response.tool_calls == [{"name": "read_file", "arguments": {"path": "b"}}]

    request = requests[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == KEY
    assert request.headers["anthropic-version"] == "2026-10-21"
    sent = body(request)
    assert sent["model"] == "claude-opus-5-5" and sent["max_tokens"] == 512
    assert sent["system"] == "You are WITS." and "temperature" not in sent
    assert sent["tools"] == [
        {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": TOOLS[0]["function"]["parameters"],
        }
    ]
    user, assistant, results = sent["messages"]
    assert user == {"role": "user", "content": "read a.txt"}
    use = assistant["content"][0]
    assert use["type"] == "tool_use" and use["input"] == {"path": "a.txt"}
    assert results == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": "hello"}],
    }

    # The next round sends the assistant turn back as it was written, thinking included.
    follow_up = [
        *HISTORY,
        assistant_tool_message(response.content, response.tool_calls),
        tool_reply(response.tool_calls[0], "one"),
    ]
    capped = await provider.generate_chat(follow_up)
    assert hit_cap(capped) and capped.tool_calls is None
    sent = body(requests[1])
    assert sent["max_tokens"] == 16000  # the provider's default when the call sets no cap
    assert sent["messages"][-2] == {"role": "assistant", "content": reply["content"]}
    assert sent["messages"][-1]["content"][0]["tool_use_id"] == "toolu_real"


async def test_anthropic_stream():
    def delta(index: int, **fields) -> dict:
        return {"type": "content_block_delta", "index": index, "delta": fields}

    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 9}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
        delta(0, type="thinking_delta", thinking="secret plan"),
        delta(0, type="signature_delta", signature="sig"),
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        delta(1, type="text_delta", text="Hel"),
        delta(1, type="text_delta", text="lo"),
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_s",
                "name": "read_file",
                "input": {},
            },
        },
        delta(2, type="input_json_delta", partial_json='{"path": '),
        delta(2, type="input_json_delta", partial_json='"x"}'),
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {}},
        {"type": "message_stop"},
    ]
    requests: list = []
    provider = make("claude", [sse(events)], requests)
    tokens: list = []
    response = await provider.generate_chat(HISTORY, on_token=tokens.append)
    assert tokens == [None, "Hel", "lo"]  # thinking is never shown
    assert response.content == "Hello" and response.done_reason == "stop"
    assert response.tool_calls == [{"name": "read_file", "arguments": {"path": "x"}}]
    assert body(requests[0])["stream"] is True


async def test_anthropic_refusal_is_an_error():
    provider = make("claude", [{"content": [], "stop_reason": "refusal"}], [])
    with pytest.raises(ProviderError, match="declined"):
        await provider.generate_chat(HISTORY)


# --- retries -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["cloud", "claude"])
@pytest.mark.parametrize("streamed", [False, True])
async def test_a_reply_that_timed_out_is_not_sent_again(name, streamed):
    requests: list = []
    provider = make(name, [httpx.ReadTimeout, {"choices": []}], requests)
    with pytest.raises(ReplyTimeoutError):
        await provider.generate_chat(HISTORY, on_token=(lambda _: None) if streamed else None)
    assert len(requests) == 1


async def test_connection_errors_and_overload_are_retried():
    requests: list = []
    ok = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    provider = make("cloud", [httpx.ConnectError, 429, ok], requests)
    assert (await provider.generate_chat(HISTORY)).content == "ok"
    assert len(requests) == 3
    provider = make("cloud", [httpx.ConnectError] * 3, requests, retry_attempts=2)
    with pytest.raises(ProviderError, match="Could not reach"):
        await provider.generate_chat(HISTORY)
    assert len(requests) == 5
