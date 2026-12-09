"""Token streaming and rejected-call trace events in the native loop (plan C7, U3)."""

from __future__ import annotations

import asyncio

import pytest

from agents.native_token_stream import (
    ModelCall,
    TextCallFilter,
    accepts_on_token,
    may_stream,
    rejected_event,
    stream_chat,
)
from agents.native_tool_orchestrator import NativeToolOrchestrator
from core.config import WitsV3Config
from core.golden import GoldenCase, evaluate, routes_seen, tool_outcomes, tools_seen
from core.llm_interface import LLMResponse
from core.tool_call_guard import OUT_OF_STEPS
from tests.agents.test_native_tool_orchestrator import (  # noqa: F401 (autouse fixture)
    _call,
    _classify_fakes,
    _FakeRegistry,
    _ScriptedLLM,
    _tools,
)

TEXT_CALL = '<tool_call>{"name": "lookup", "arguments": {"term": "sun"}}</tool_call>'


def _pieces(text: str, size: int = 3) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


class _StreamingLLM:
    """Scripted replies; each reply's content is sent to on_token in small pieces."""

    def __init__(self, replies: list):
        self.replies, self.calls = list(replies), []

    async def generate_chat(
        self, messages, tools=None, model=None, temperature=None, on_token=None
    ):
        self.calls.append({"tools": tools, "streamed": on_token is not None})
        reply = self.replies.pop(0) if self.replies else LLMResponse(content="out of script")
        if isinstance(reply, Exception):
            raise reply
        if on_token is not None:
            on_token(None)
            for piece in _pieces(reply.content or ""):
                on_token(piece)
                await asyncio.sleep(0)
        return reply


def _make(replies: list, llm_cls=_StreamingLLM, **conversation):
    config = WitsV3Config()
    config.conversation.tools.always = ["boom", "clock", "lookup", "sad"]
    for key, value in conversation.items():
        setattr(config.conversation, key, value)
    llm = llm_cls(replies)
    return NativeToolOrchestrator("native", config, llm, None, _FakeRegistry()), llm


async def _run(orch, message: str = "what is the weather word", **kwargs) -> list:
    kwargs.setdefault("user_role", "owner")
    return [event async for event in orch.run(message, **kwargs)]


def _types(events) -> list[str]:
    return [e.type for e in events]


def _tokens(events) -> str:
    return "".join(e.content for e in events if e.type == "token")


# ---------------------------------------------------------------- the loop


async def test_plain_answer_streams_tokens_then_result_without_draft_clear():
    orch, llm = _make([LLMResponse(content="Hello there, owner.")])

    events = await _run(orch, "hi")

    assert llm.calls == [{"tools": llm.calls[0]["tools"], "streamed": True}]
    assert _tokens(events) == "Hello there, owner."
    assert "draft_clear" not in _types(events)
    assert events[-1].type == "result" and events[-1].content == "Hello there, owner."
    assert all(e.type == "token" for e in events[:-1])
    assert {e.source for e in events} == {"native"}


async def test_tool_round_clears_the_draft_before_the_tool_events():
    first = LLMResponse(content="Let me look.", tool_calls=[_call("lookup", {"term": "sun"})])
    orch, _ = _make([first, LLMResponse(content="Sunny.")])

    events = await _run(orch)

    kinds = _types(events)
    clear = kinds.index("draft_clear")
    assert set(kinds[:clear]) == {"token"}
    assert "".join(e.content for e in events[:clear]) == "Let me look."
    assert kinds.index("tool_call") > clear
    assert kinds.count("draft_clear") == 1
    assert _tokens(events[clear:]) == "Sunny."
    assert events[-1].type == "result" and events[-1].content == "Sunny."


async def test_tool_round_with_no_text_sends_no_draft_clear():
    orch, _ = _make([_tools(_call("clock", {})), LLMResponse(content="Noon.")])

    events = await _run(orch)

    assert "draft_clear" not in _types(events)
    assert _tokens(events) == "Noon."


async def test_written_tool_call_is_never_streamed_and_the_draft_is_cleared():
    orch, _ = _make([LLMResponse(content=f"One moment. {TEXT_CALL}"), LLMResponse("Sunny.")])

    events = await _run(orch)

    kinds = _types(events)
    clear = kinds.index("draft_clear")
    before = "".join(e.content for e in events[:clear] if e.type == "token")
    assert before == "One moment. "
    assert all("tool_call" not in e.content and "lookup" not in e.content for e in events[:clear])
    assert all("<tool_call>" not in (e.content or "") for e in events)
    assert events[-1].content == "Sunny."


async def test_written_tool_call_alone_emits_no_token_and_no_draft_clear():
    orch, _ = _make([LLMResponse(content=TEXT_CALL), LLMResponse("Sunny.")])

    events = await _run(orch)

    assert "draft_clear" not in _types(events)
    assert _tokens(events) == "Sunny."


async def test_guest_turn_gets_no_tokens():
    orch, llm = _make([LLMResponse(content="Hello guest.")])

    events = await _run(orch, "hi", user_role="guest")

    assert llm.calls[0]["streamed"] is False
    assert not {"token", "draft_clear"} & set(_types(events))
    assert events[-1].content == "Hello guest."


async def test_owner_role_with_a_guest_profile_gets_no_tokens():
    orch, llm = _make([LLMResponse(content="Hello.")])

    events = await _run(orch, "hi", guest_profile={"guest_id": "g1", "display_name": "G"})

    assert llm.calls[0]["streamed"] is False
    assert "token" not in _types(events)


async def test_stream_tokens_false_gets_no_tokens():
    orch, llm = _make([LLMResponse(content="Hello.")], stream_tokens=False)

    events = await _run(orch, "hi")

    assert llm.calls[0]["streamed"] is False
    assert _types(events) == ["result"]


async def test_chat_fn_without_on_token_still_works():
    orch, llm = _make([LLMResponse(content="Hello.")], llm_cls=_ScriptedLLM)

    events = await _run(orch, "hi")

    assert _types(events) == ["result"]
    assert events[-1].content == "Hello."
    assert len(llm.calls) == 1


async def test_reply_sent_back_for_another_round_clears_the_draft(monkeypatch):
    orch, _ = _make([LLMResponse(content="First try."), LLMResponse(content="Second try.")])
    answers = iter([False, True])

    def resolve(final_answer, state):
        done = next(answers)
        if not done:
            state["observations"].append("Try again.")
        return final_answer, done

    monkeypatch.setattr(orch, "_resolve_final_answer", resolve)

    events = await _run(orch, "hi")

    kinds = _types(events)
    assert kinds.count("draft_clear") == 1
    clear = kinds.index("draft_clear")
    assert _tokens(events[:clear]) == "First try."
    assert _tokens(events[clear:]) == "Second try."
    assert events[-1].type == "result" and events[-1].content == "Second try."


async def test_out_of_steps_answer_streams_too():
    rounds = [_tools(_call("sad", {})) for _ in range(2)]
    orch, llm = _make([*rounds, LLMResponse(content="Best I can say.")], max_steps=1)

    events = await _run(orch)

    assert events[-1].type == "result" and events[-1].content == "Best I can say."
    assert llm.calls[-1] == {"tools": None, "streamed": True}
    assert _tokens(events).endswith("Best I can say.")
    assert OUT_OF_STEPS not in _tokens(events)


async def test_model_error_after_tokens_ends_with_an_error_event():
    orch, _ = _make([RuntimeError("ollama fell over")])

    events = await _run(orch, "hi")

    assert _types(events) == ["error"]


async def test_stopping_the_turn_cancels_the_model_call():
    state = {"cancelled": False, "started": asyncio.Event()}

    class _SlowLLM:
        async def generate_chat(
            self, messages, tools=None, model=None, temperature=None, on_token=None
        ):
            on_token(None)
            on_token("partial ")
            state["started"].set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            return LLMResponse(content="never")

    orch, _ = _make([], llm_cls=lambda _replies: _SlowLLM())
    stream = orch.run("hi", user_role="owner")

    first = await anext(stream)
    assert first.type == "token" and first.content == "partial "
    # Reason: the stop button closes the stream; inner generators are then closed by
    # the event loop, which takes a few passes.
    await stream.aclose()
    del stream
    for _ in range(10):
        await asyncio.sleep(0)

    assert state["cancelled"] is True


# ---------------------------------------------------------------- the pieces


async def test_a_retry_reset_clears_what_was_shown():
    async def run(on_token):
        on_token(None)
        on_token("first attempt")
        on_token(None)
        on_token("second")
        return LLMResponse(content="second")

    call = ModelCall(streaming=True, source="native")
    events = [e async for e in stream_chat(run, call)]

    assert [(e.type, e.content) for e in events] == [
        ("token", "first attempt"),
        ("draft_clear", ""),
        ("token", "second"),
    ]
    assert call.response.content == "second" and call.shown is True
    assert [e.type for e in call.dropped()] == ["draft_clear"]
    assert call.dropped() == []


async def test_non_streaming_call_passes_no_on_token():
    seen = {}

    async def run(**kwargs):
        seen.update(kwargs)
        return LLMResponse(content="x")

    call = ModelCall(streaming=False)
    assert [e async for e in stream_chat(run, call)] == []
    assert seen == {} and call.response.content == "x" and call.dropped() == []


@pytest.mark.parametrize(
    "deltas, shown",
    [
        (["a < b and ", "c <d>"], "a < b and c <d>"),
        (["x <", "tool", "_call>", '{"name": "y"}'], "x "),
        (["x <tool", "box> y"], "x <toolbox> y"),
        (["x < TOOL_CALL >", "{}"], "x "),
        (["<", "t", "o", "o", "l", "_", "c", "a", "l", "l", ">", "{}"], ""),
        (["math: 1 <", " 2"], "math: 1 < 2"),
        (["ends with <tool_ca"], "ends with "),
    ],
)
def test_text_call_filter_holds_back_a_possible_tag(deltas, shown):
    text_filter = TextCallFilter()
    assert "".join(text_filter.feed(d) for d in deltas) == shown


def test_accepts_on_token_reads_the_signature():
    async def with_arg(messages, on_token=None): ...

    async def with_kwargs(messages, **kwargs): ...

    async def without(messages, tools=None): ...

    assert accepts_on_token(with_arg) and accepts_on_token(with_kwargs)
    assert not accepts_on_token(without)
    assert not accepts_on_token(None)


def test_may_stream_needs_an_exact_owner():
    async def chat(messages, on_token=None): ...

    config = WitsV3Config()
    owner = {"user_role": "owner", "guest_profile": {}}
    assert config.conversation.stream_tokens is True
    assert may_stream(config, owner, chat)
    assert not may_stream(config, {"user_role": "guest", "guest_profile": {}}, chat)
    assert not may_stream(config, {"user_role": "Owner", "guest_profile": {}}, chat)
    assert not may_stream(config, {"guest_profile": {}}, chat)
    assert not may_stream(config, {**owner, "guest_profile": {"guest_id": "g"}}, chat)
    config.conversation.stream_tokens = False
    assert not may_stream(config, owner, chat)


# ---------------------------------------------------------------- trace events


def _traces(events) -> list:
    return [e for e in events if e.type == "trace"]


async def test_guard_reject_yields_one_trace_event():
    orch, llm = _make([_tools(_call("nope", {})), LLMResponse(content="Sorry.")])

    events = await _run(orch)

    (trace,) = _traces(events)
    assert trace.content == "Refused a call to nope"
    assert trace.metadata["tool_name"] == "nope"
    assert trace.metadata["outcome"] == "rejected"
    assert trace.metadata["reason"].startswith("Unknown tool")
    assert "tool_call" not in _types(events)


async def test_route_reject_yields_one_trace_event():
    orch, _ = _make([_tools(_call("use_tool", {"name": "lookup"})), LLMResponse("Sorry.")])
    orch.config.conversation.tools.always = ["lookup", "find_tools", "use_tool"]

    events = await _run(orch)

    (trace,) = _traces(events)
    assert trace.metadata["outcome"] == "rejected"
    assert trace.metadata["tool_name"] == "lookup"
    assert "directly" in trace.metadata["reason"]
    assert orch.tool_registry.executed == []


async def test_written_tool_call_reject_yields_one_trace_event():
    orch, _ = _make([LLMResponse(content=TEXT_CALL), LLMResponse("Sunny.")])

    events = await _run(orch)

    (trace,) = _traces(events)
    assert trace.content == "Refused a tool call written as text"
    assert trace.metadata["outcome"] == "rejected" and trace.metadata["tool_name"] == ""
    assert "<tool_call>" not in trace.content


async def test_successful_calls_send_no_trace_event():
    orch, _ = _make([_tools(_call("lookup", {"term": "sun"})), LLMResponse("Sunny.")])

    assert _traces(await _run(orch)) == []


async def test_new_event_types_change_no_golden_reading():
    first = LLMResponse(content="Let me look.", tool_calls=[_call("lookup", {"term": "sun"})])
    orch, _ = _make([first, _tools(_call("nope", {})), LLMResponse(content="Sunny.")])
    events = await _run(orch)
    assert {"token", "draft_clear", "trace"} <= set(_types(events))
    plain = [e for e in events if e.type not in ("token", "draft_clear", "trace")]

    assert tools_seen(events) == tools_seen(plain) == ["lookup"]
    assert tool_outcomes(events) == tool_outcomes(plain) == {"lookup": True}
    assert routes_seen(events) == routes_seen(plain)
    case = GoldenCase(id="c", message="m", tags=[], tools=["lookup"], reply_contains_any=["Sunny"])
    with_new, without = evaluate(case, events), evaluate(case, plain)
    assert with_new.passed and without.passed
    assert (with_new.failures, with_new.unobserved) == (without.failures, without.unobserved)


def test_rejected_event_bounds_what_the_model_wrote():
    event = rejected_event("native", "x" * 500, "r" * 5000)
    assert len(event.metadata["tool_name"]) == 80 and len(event.metadata["reason"]) == 500


async def test_real_interface_streams_through_the_loop_and_records_the_turn():
    """OllamaInterface (mock HTTP) under the loop: tokens arrive, and the model call,
    which runs as its own task, still writes to this turn's metrics record."""
    import json

    import httpx

    from core import turn_metrics
    from core.llm_interface import OllamaInterface

    lines = [
        {"message": {"content": "Hi "}, "done": False},
        {"message": {"content": "owner."}, "done": False},
        {"message": {"content": ""}, "done": True, "eval_count": 3},
    ]
    sent: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": []})
        sent.append(json.loads(request.content))
        return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines))

    config = WitsV3Config()
    config.conversation.tools.always = ["clock", "lookup"]
    llm = OllamaInterface(config)
    llm.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    orch = NativeToolOrchestrator("native", config, llm, None, _FakeRegistry())
    turn = turn_metrics.start_turn("test", "s", 2)

    events = await _run(orch, "hi")

    assert sent[0]["stream"] is True and sent[0]["tools"]
    assert [(e.type, e.content) for e in events] == [
        ("token", "Hi "),
        ("token", "owner."),
        ("result", "Hi owner."),
    ]
    assert turn.first_token_ms is not None
    assert [c["eval_tokens"] for c in turn.llm_calls] == [3]
