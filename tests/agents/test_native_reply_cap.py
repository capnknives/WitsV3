"""The reply length cap on the native loop's model calls (stall fix, December 10, 2026)."""

from __future__ import annotations

import asyncio

import pytest

from agents.native_loop_support import MODEL_CALL_FAILED, model_call_error
from agents.native_reply_cap import (
    EmptyCappedReply,
    accepts_num_predict,
    capped_event,
    hit_cap,
    reply_cap_kwargs,
)
from agents.native_tool_orchestrator import NativeToolOrchestrator
from core.config import WitsV3Config
from core.golden import tool_outcomes, tools_seen
from core.llm_interface import LLMResponse
from tests.agents.test_native_tool_orchestrator import (  # noqa: F401 (autouse fixture)
    _call,
    _classify_fakes,
    _FakeRegistry,
    _ScriptedLLM,
    _tools,
)
from web.stream_payload import hidden_from_guest, stream_metadata


class _CappedLLM:
    """Scripted replies; records ``num_predict`` and streams when given ``on_token``."""

    def __init__(self, replies: list):
        self.replies, self.calls = list(replies), []

    async def generate_chat(
        self, messages, tools=None, model=None, temperature=None, num_predict=None, on_token=None
    ):
        self.calls.append(
            {"tools": tools, "num_predict": num_predict, "streamed": on_token is not None}
        )
        reply = self.replies.pop(0) if self.replies else LLMResponse(content="out of script")
        if on_token is not None:
            on_token(None)
            for start in range(0, len(reply.content or ""), 4):
                on_token(reply.content[start : start + 4])
                await asyncio.sleep(0)
        return reply


def _make(replies: list, llm_cls=_CappedLLM, **conversation):
    config = WitsV3Config()
    config.conversation.tools.always = ["boom", "clock", "lookup", "sad"]
    for key, value in conversation.items():
        setattr(config.conversation, key, value)
    llm = llm_cls(replies)
    return NativeToolOrchestrator("native", config, llm, None, _FakeRegistry()), llm


async def _run(orch, message: str = "what is the weather word", **kwargs) -> list:
    kwargs.setdefault("user_role", "owner")
    # Reason: a turn that looped on a capped reply would hang the suite, so it is bounded.
    return await asyncio.wait_for(_collect(orch, message, kwargs), timeout=10)


async def _collect(orch, message, kwargs) -> list:
    return [event async for event in orch.run(message, **kwargs)]


def _capped(content: str = "", **fields) -> LLMResponse:
    return LLMResponse(content=content, done_reason="length", **fields)


def _traces(events) -> list:
    return [e for e in events if e.type == "trace"]


# ---------------------------------------------------------------- the setting


def test_default_cap_ends_inside_the_request_timeout_and_half_the_context():
    config = WitsV3Config()
    cap = config.conversation.reply_token_cap

    assert cap == 4096
    # 63 tokens a second is the slowest rate in the December 9 PC log.
    assert cap / 63 < config.ollama_settings.request_timeout * 0.6
    assert cap <= config.ollama_settings.num_ctx // 2


def test_cap_cannot_be_negative():
    with pytest.raises(ValueError):
        WitsV3Config(conversation={"reply_token_cap": -1})


def test_accepts_num_predict_reads_the_signature():
    async def with_arg(messages, num_predict=None): ...

    async def with_kwargs(messages, **kwargs): ...

    async def without(messages, tools=None): ...

    assert accepts_num_predict(with_arg) and accepts_num_predict(with_kwargs)
    assert not accepts_num_predict(without)
    assert not accepts_num_predict(None)


def test_reply_cap_kwargs_sends_nothing_for_zero_or_a_function_without_the_argument():
    config = WitsV3Config()

    async def with_arg(messages, num_predict=None): ...

    async def without(messages): ...

    assert reply_cap_kwargs(config, with_arg) == {"num_predict": 4096}
    assert reply_cap_kwargs(config, without) == {}
    config.conversation.reply_token_cap = 0
    assert reply_cap_kwargs(config, with_arg) == {}


# ---------------------------------------------------------------- the cap is passed


@pytest.mark.parametrize("stream_tokens", [True, False])
async def test_every_model_call_of_a_turn_carries_the_cap(stream_tokens):
    first = _tools(_call("lookup", {"term": "sun"}))
    orch, llm = _make([first, LLMResponse(content="Sunny.")], stream_tokens=stream_tokens)

    events = await _run(orch)

    assert [c["num_predict"] for c in llm.calls] == [4096, 4096]
    assert [c["streamed"] for c in llm.calls] == [stream_tokens, stream_tokens]
    assert events[-1].type == "result" and events[-1].content == "Sunny."
    assert not _traces(events)


async def test_configured_cap_is_the_one_sent():
    orch, llm = _make([LLMResponse(content="Hi.")], reply_token_cap=1500)

    await _run(orch, "hi")

    assert llm.calls[0]["num_predict"] == 1500


async def test_zero_sends_no_cap():
    orch, llm = _make([LLMResponse(content="Hi.")], reply_token_cap=0)

    await _run(orch, "hi")

    assert llm.calls[0]["num_predict"] is None


async def test_chat_function_without_the_argument_is_called_without_it():
    # _ScriptedLLM.generate_chat takes no num_predict; passing one would raise TypeError.
    orch, llm = _make([LLMResponse(content="Hi.")], llm_cls=_ScriptedLLM)

    events = await _run(orch, "hi")

    assert events[-1].type == "result" and events[-1].content == "Hi."
    assert len(llm.calls) == 1


async def test_out_of_steps_answer_call_carries_the_cap():
    rounds = [_tools(_call("lookup", {"term": str(i)})) for i in range(2)]
    orch, llm = _make([*rounds, LLMResponse(content="Best I can say.")], max_steps=1)
    # Reason: with nothing quotable the loop asks once more with no tools offered.
    orch._auto_synthesize_from_observations = lambda state: ""

    events = await _run(orch)

    assert llm.calls[-1]["tools"] is None
    assert [c["num_predict"] for c in llm.calls] == [4096] * len(llm.calls)
    assert events[-1].type == "result"


# ---------------------------------------------------------------- a capped reply


@pytest.mark.parametrize("stream_tokens", [True, False])
async def test_capped_reply_with_text_ends_the_turn_with_that_text(stream_tokens):
    orch, llm = _make([_capped("Once upon a time the")], stream_tokens=stream_tokens)

    events = await _run(orch, "tell me a story")

    assert len(llm.calls) == 1
    assert events[-1].type == "result" and events[-1].content == "Once upon a time the"
    (trace,) = _traces(events)
    assert trace.metadata == {"tool_name": "", "outcome": "capped", "reason": "reply_token_cap"}
    assert "4096" in trace.content
    assert "draft_clear" not in [e.type for e in events]


@pytest.mark.parametrize("stream_tokens", [True, False])
@pytest.mark.parametrize("content", ["", "  \n "])
async def test_capped_reply_with_no_text_ends_the_turn_with_an_error(stream_tokens, content):
    # More replies are scripted so a loop that asked again would be seen, not hang.
    orch, llm = _make(
        [_capped(content), LLMResponse(content="second try")], stream_tokens=stream_tokens
    )

    events = await _run(orch, "hi")

    assert len(llm.calls) == 1
    assert [e.type for e in events if e.type in ("result", "error")] == ["error"]
    assert events[-1].type == "error"
    assert "4096 tokens" in events[-1].content
    assert "Done." not in events[-1].content
    assert MODEL_CALL_FAILED not in events[-1].content
    assert len(_traces(events)) == 1
    # A streamed whitespace draft is cleared before the error.
    assert [e.type for e in events if e.type == "token"] == [] or "draft_clear" in [
        e.type for e in events
    ]


async def test_reply_that_is_empty_but_not_capped_keeps_the_old_answer():
    orch, _ = _make([LLMResponse(content="", done_reason="stop")])

    events = await _run(orch, "hi")

    assert events[-1].type == "result" and events[-1].content == "Done."
    assert not _traces(events)


async def test_capped_reply_with_tool_calls_runs_them_and_goes_on():
    first = _capped("", tool_calls=[_call("lookup", {"term": "sun"})])
    orch, llm = _make([first, LLMResponse(content="Sunny.")])

    events = await _run(orch)

    assert len(llm.calls) == 2
    assert tools_seen(events) == ["lookup"] and tool_outcomes(events) == {"lookup": True}
    assert events[-1].type == "result" and events[-1].content == "Sunny."
    assert len(_traces(events)) == 1


async def test_capped_empty_out_of_steps_answer_ends_with_an_error():
    rounds = [_tools(_call("lookup", {"term": str(i)})) for i in range(2)]
    orch, llm = _make([*rounds, _capped("")], max_steps=1)
    orch._auto_synthesize_from_observations = lambda state: ""

    events = await _run(orch)

    assert llm.calls[-1]["tools"] is None
    assert events[-1].type == "error" and "4096 tokens" in events[-1].content
    assert [e.type for e in events].count("error") == 1


# ---------------------------------------------------------------- helpers and the payload


def test_hit_cap_reads_done_reason_and_tolerates_replies_without_it():
    assert hit_cap(_capped("x"))
    assert not hit_cap(LLMResponse(content="x"))
    assert not hit_cap(LLMResponse(content="x", done_reason="stop"))
    assert not hit_cap(object()) and not hit_cap(None)


def test_model_call_error_passes_the_capped_message_through():
    text = model_call_error(EmptyCappedReply(4096), "qwen3:8b")

    assert text.startswith("The model used its whole reply allowance (4096 tokens)")
    assert model_call_error(RuntimeError("boom"), "qwen3:8b") == f"{MODEL_CALL_FAILED}: boom"


def test_capped_event_obeys_the_payload_rules():
    event = capped_event("native", 4096)

    assert stream_metadata(event, owner=True) == event.metadata
    # Owners-only metadata: a guest gets the sentence and nothing else.
    assert stream_metadata(event, owner=False) is None
    assert not hidden_from_guest(event, owner=False)
