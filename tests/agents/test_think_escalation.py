"""C6 first step: thinking turns on after failed tool rounds or a leading /think."""

from __future__ import annotations

import pytest

from agents.native_escalation import ThinkEscalation, accepts_think, split_think_command
from agents.native_tool_orchestrator import NativeToolOrchestrator
from core.config import ThinkEscalationSettings, WitsV3Config
from core.llm_interface import LLMResponse
from core.tool_call_guard import OUT_OF_STEPS

_PATH = {"type": "object", "properties": {"file_path": {"type": "string"}}}
_NOTICE = "Two tool rounds failed, so I'm thinking this through more carefully."
_UNSET = "unset"


class _Tool:
    def __init__(self, name: str, schema: dict):
        self.name, self._schema = name, schema

    def get_schema(self) -> dict:
        return self._schema

    def get_llm_description(self) -> dict:
        return {"description": f"{self.name} tool"}


class _Registry:
    """read_file succeeds; list_directory always raises."""

    def __init__(self):
        tools = [_Tool("read_file", _PATH), _Tool("list_directory", _PATH)]
        self.tools = {t.name: t for t in tools}
        self.executed: list[str] = []

    def get_tool(self, name):
        return self.tools.get(name)

    async def execute_tool(self, name, **kwargs):
        self.executed.append(name)
        if name == "list_directory":
            raise RuntimeError("disk unplugged")
        return "file contents"


class _LLM:
    """Records each call; ``think`` is _UNSET when the loop did not pass it."""

    def __init__(self, replies: list):
        self.replies, self.calls = list(replies), []

    async def generate_chat(self, messages, tools=None, model=None, temperature=None, **kwargs):
        assert set(kwargs) <= {"think", "on_token", "num_predict"}  # C7 streaming, reply cap
        self.calls.append(
            {"messages": list(messages), "tools": tools, "think": kwargs.get("think", _UNSET)}
        )
        if tools is None:
            return LLMResponse(content="final answer")
        return self.replies.pop(0) if self.replies else LLMResponse(content="done")


class _OldLLM:
    """A fake with the pre-C6 signature: any ``think`` argument is a TypeError."""

    def __init__(self):
        self.calls = 0

    async def generate_chat(self, messages, tools=None, model=None, temperature=None):
        self.calls += 1
        return LLMResponse(content="plain answer")


def _call(name: str, path: str = "a.txt") -> LLMResponse:
    return LLMResponse(content="", tool_calls=[{"name": name, "arguments": {"file_path": path}}])


def _calls(*names: str) -> LLMResponse:
    made = [{"name": n, "arguments": {"file_path": f"{i}.txt"}} for i, n in enumerate(names)]
    return LLMResponse(content="", tool_calls=made)


def _make(replies: list, **settings):
    config = WitsV3Config()
    config.conversation.think_escalation = ThinkEscalationSettings(**settings)
    llm, registry = _LLM(replies), _Registry()
    return NativeToolOrchestrator("native", config, llm, None, registry), llm, registry


async def _run(orch, message: str = "what is in my notes?") -> list:
    return [e async for e in orch.run(message, user_role="owner")]


def _thinks(llm) -> list:
    return [call["think"] for call in llm.calls]


def _notices(events: list) -> list[str]:
    return [e.content for e in events if e.type == "thinking" and "failed" in e.content]


def _user_text(llm, call: int = 0) -> str:
    return [m.content for m in llm.calls[call]["messages"] if m.role == "user"][-1]


# --- the policy class ---


def test_split_think_command_strips_only_a_whole_leading_command():
    assert split_think_command("/think why is the sky blue") == (True, "why is the sky blue")
    assert split_think_command("  /THINK\nplan the week") == (True, "plan the week")
    assert split_think_command("/thinking about lunch") == (False, "/thinking about lunch")
    assert split_think_command("please /think about it") == (False, "please /think about it")
    assert split_think_command("I think so") == (False, "I think so")


def test_split_think_command_keeps_a_bare_command_as_typed():
    assert split_think_command("/think") == (True, "/think")
    assert split_think_command("/think   ") == (True, "/think   ")


def test_policy_switches_on_once_at_the_threshold():
    policy, text = ThinkEscalation.from_message("hello", ThinkEscalationSettings())
    assert text == "hello" and not policy.active
    assert policy.note_round(False) is False
    assert not policy.active
    assert policy.note_round(False) is True
    assert policy.active and policy.failed_rounds == 2
    assert policy.note_round(False) is False
    assert policy.active


def test_policy_successful_round_is_not_counted_and_does_not_reset():
    policy = ThinkEscalation(after_failed_rounds=2)
    assert policy.note_round(False) is False
    assert policy.note_round(True) is False
    assert policy.failed_rounds == 1
    assert policy.note_round(False) is True


def test_policy_command_starts_active_and_never_announces():
    policy, text = ThinkEscalation.from_message("/think plan it", ThinkEscalationSettings())
    assert policy.active and text == "plan it"
    assert policy.note_round(False) is False
    assert policy.note_round(False) is False


def test_policy_disabled_ignores_both_triggers():
    settings = ThinkEscalationSettings(enabled=False, after_failed_rounds=1)
    policy, text = ThinkEscalation.from_message("/think plan it", settings)
    assert text == "/think plan it" and not policy.active
    assert policy.note_round(False) is False
    assert not policy.active


def test_policy_unsupported_model_call_ignores_both_triggers():
    policy, text = ThinkEscalation.from_message(
        "/think plan it", ThinkEscalationSettings(after_failed_rounds=1), supported=False
    )
    assert text == "/think plan it" and not policy.active
    assert policy.note_round(False) is False and not policy.active


def test_accepts_think_reads_the_signature():
    async def old(messages, tools=None, model=None, temperature=None): ...

    async def new(messages, tools=None, model=None, temperature=None, think=None): ...

    async def loose(messages, **kwargs): ...

    assert not accepts_think(old) and accepts_think(new) and accepts_think(loose)
    assert not accepts_think(None)


def test_policy_notice_names_the_configured_count():
    assert ThinkEscalation(after_failed_rounds=2).notice == _NOTICE
    assert ThinkEscalation(after_failed_rounds=1).notice.startswith("A tool round failed")
    assert ThinkEscalation(after_failed_rounds=5).notice.startswith("5 tool rounds failed")


def test_settings_defaults_and_bounds():
    conv = WitsV3Config().conversation
    assert conv.think_escalation.enabled is True
    assert conv.think_escalation.after_failed_rounds == 2
    with pytest.raises(ValueError):
        ThinkEscalationSettings(after_failed_rounds=0)


# --- the native loop ---


@pytest.mark.asyncio
async def test_normal_turn_never_passes_think():
    orch, llm, _ = _make([_call("read_file"), LLMResponse(content="It says hello.")])
    events = await _run(orch)
    assert _thinks(llm) == [_UNSET, _UNSET]
    assert _notices(events) == []


@pytest.mark.asyncio
async def test_fake_without_a_think_argument_still_works():
    llm = _OldLLM()
    orch = NativeToolOrchestrator("native", WitsV3Config(), llm, None, _Registry())
    events = await _run(orch, "/think what is in my notes?")
    assert llm.calls == 1
    assert events[-1].type == "result" and events[-1].content == "plain answer"


@pytest.mark.asyncio
async def test_fake_without_a_think_argument_is_never_escalated():
    class _FailingOldLLM(_OldLLM):
        async def generate_chat(self, messages, tools=None, model=None, temperature=None):
            self.calls += 1
            if self.calls <= 3:
                return _call("list_directory", str(self.calls))
            return LLMResponse(content="I could not list it.")

    llm = _FailingOldLLM()
    orch = NativeToolOrchestrator("native", WitsV3Config(), llm, None, _Registry())
    events = await _run(orch)
    assert llm.calls == 4 and _notices(events) == []
    assert events[-1].type == "result"


@pytest.mark.asyncio
async def test_rejected_round_then_failing_tool_switch_think_on_for_later_calls():
    # Reason: a second unknown-tool call ends the turn (schema retries), so the second
    # failed round is a tool that raises.
    replies = [_call("no_such_tool"), _call("list_directory"), _call("read_file")]
    orch, llm, registry = _make(replies + [LLMResponse(content="Found it.")])
    events = await _run(orch)
    assert _thinks(llm) == [_UNSET, _UNSET, True, True]
    assert _notices(events) == [_NOTICE]
    assert registry.executed == ["list_directory", "read_file"]


@pytest.mark.asyncio
async def test_two_rounds_of_a_raising_tool_switch_think_on():
    replies = [_call("list_directory", "a"), _call("list_directory", "b")]
    orch, llm, _ = _make(replies + [LLMResponse(content="I could not list it.")])
    events = await _run(orch)
    assert _thinks(llm) == [_UNSET, _UNSET, True]
    assert _notices(events) == [_NOTICE]


@pytest.mark.asyncio
async def test_notice_is_emitted_once_however_many_rounds_fail():
    replies = [_call("list_directory", str(i)) for i in range(4)]
    orch, llm, _ = _make(replies + [LLMResponse(content="Giving up.")])
    events = await _run(orch)
    assert _thinks(llm) == [_UNSET, _UNSET, True, True, True]
    assert _notices(events) == [_NOTICE]


@pytest.mark.asyncio
async def test_round_with_one_successful_call_is_not_failed():
    replies = [
        _call("no_such_tool"),
        _calls("list_directory", "read_file"),
        _call("read_file", "b.txt"),
        _call("list_directory", "c"),
    ]
    orch, llm, _ = _make(replies + [LLMResponse(content="Done reading.")])
    events = await _run(orch)
    # Reason: failed rounds are 1 and 4; the mixed round neither counts nor resets.
    assert _thinks(llm) == [_UNSET, _UNSET, _UNSET, _UNSET, True]
    assert _notices(events) == [_NOTICE]


@pytest.mark.asyncio
async def test_find_tools_counts_as_a_successful_round():
    find = LLMResponse(
        content="", tool_calls=[{"name": "find_tools", "arguments": {"query": "notes"}}]
    )
    orch, llm, _ = _make([find, find, LLMResponse(content="Nothing more.")])
    events = await _run(orch)
    assert set(_thinks(llm)) == {_UNSET}
    assert _notices(events) == []


@pytest.mark.asyncio
async def test_think_command_is_on_from_the_first_call_and_stripped():
    orch, llm, _ = _make([_call("read_file"), LLMResponse(content="Here is the plan.")])
    events = await _run(orch, "/Think plan my week around the dentist")
    assert _thinks(llm) == [True, True]
    assert _user_text(llm).startswith("plan my week around the dentist")
    assert "/think" not in _user_text(llm).lower()
    assert _notices(events) == []


@pytest.mark.asyncio
async def test_think_command_leaves_the_system_message_unchanged():
    plain, plain_llm, _ = _make([LLMResponse(content="ok")])
    await _run(plain, "plan my week")
    commanded, think_llm, _ = _make([LLMResponse(content="ok")])
    await _run(commanded, "/think plan my week")
    assert think_llm.calls[0]["messages"][0].content == plain_llm.calls[0]["messages"][0].content
    assert think_llm.calls[0]["tools"] == plain_llm.calls[0]["tools"]
    assert _user_text(think_llm) == _user_text(plain_llm)


@pytest.mark.asyncio
async def test_disabled_setting_means_neither_trigger():
    replies = [_call("list_directory", "a"), _call("list_directory", "b"), _call("read_file")]
    orch, llm, _ = _make(replies + [LLMResponse(content="Sorry.")], enabled=False)
    events = await _run(orch, "/think what is in my notes?")
    assert _thinks(llm) == [_UNSET] * 4
    assert _notices(events) == []
    assert _user_text(llm).startswith("/think what is in my notes?")


@pytest.mark.asyncio
async def test_after_failed_rounds_of_one():
    replies = [_call("no_such_tool"), LLMResponse(content="Let me answer directly.")]
    orch, llm, _ = _make(replies, after_failed_rounds=1)
    events = await _run(orch)
    assert _thinks(llm) == [_UNSET, True]
    assert len(_notices(events)) == 1 and _notices(events)[0].startswith("A tool round failed")


@pytest.mark.asyncio
async def test_out_of_steps_answer_carries_think_once_escalated():
    config = WitsV3Config()
    config.conversation.max_steps = 2
    llm = _LLM([_call("list_directory", str(i)) for i in range(5)])
    orch = NativeToolOrchestrator("native", config, llm, None, _Registry())
    events = await _run(orch)
    last = llm.calls[-1]
    assert last["tools"] is None and last["think"] is True
    assert last["messages"][-1].content == OUT_OF_STEPS
    assert _thinks(llm)[:2] == [_UNSET, _UNSET]
    assert _notices(events) == [_NOTICE]
    assert events[-1].type == "result" and events[-1].content == "final answer"


@pytest.mark.asyncio
async def test_out_of_steps_answer_has_no_think_when_not_escalated():
    config = WitsV3Config()
    config.conversation.max_steps = 2
    config.conversation.think_escalation.enabled = False
    llm = _LLM([_call("list_directory", str(i)) for i in range(5)])
    orch = NativeToolOrchestrator("native", config, llm, None, _Registry())
    await _run(orch)
    assert llm.calls[-1]["tools"] is None
    assert set(_thinks(llm)) == {_UNSET}


def test_the_real_ollama_interface_takes_think():
    # Reason: accepts_think turns escalation off for a chat function without ``think``;
    # this keeps that from silently switching it off in production.
    from core.llm_interface import OllamaInterface

    assert accepts_think(OllamaInterface.generate_chat)
