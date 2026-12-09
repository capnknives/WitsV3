"""The native loop shows the skill catalog only with load_skill, the same text every turn."""

from __future__ import annotations

import pytest

from agents.native_tool_orchestrator import NativeToolOrchestrator
from core.announced_action import ANNOUNCED_NOT_DONE
from core.config import ToolTierSettings, WitsV3Config
from core.file_write_request import WRITE_CANNOT_CHANGE_WITS, asks_to_save, write_refusal
from core.llm_interface import LLMResponse
from core.skills import CATALOG_HEADING, default_library

_OBJ = {"type": "object", "properties": {}}
_SKILL = {"type": "object", "properties": {"skill": {"type": "string"}}, "required": ["skill"]}


class _Tool:
    def __init__(self, name: str, schema: dict):
        self.name, self._schema = name, schema

    def get_schema(self) -> dict:
        return self._schema

    def get_llm_description(self) -> dict:
        return {"description": f"{self.name} tool"}


class _Registry:
    def __init__(self, with_skill: bool = True):
        tools = [_Tool("read_file", _OBJ)]
        if with_skill:
            tools.append(_Tool("load_skill", _SKILL))
        self.tools = {t.name: t for t in tools}
        self.executed: list[tuple[str, dict]] = []

    def get_tool(self, name):
        return self.tools.get(name)

    async def execute_tool(self, name, **kwargs):
        self.executed.append((name, kwargs))
        return "Skill 'coding'. Follow these instructions for this request:\n\nStructure it."


class _LLM:
    def __init__(self, replies: list):
        self.replies, self.calls = list(replies), []

    async def generate_chat(self, messages, tools=None, model=None, temperature=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        if tools is None:
            return LLMResponse(content="final answer")
        return self.replies.pop(0) if self.replies else LLMResponse(content="done")


def _system(llm, call: int = 0) -> str:
    return llm.calls[call]["messages"][0].content


async def _turn(registry, replies, message="write a script that counts words", events=None):
    llm = _LLM(replies)
    orch = NativeToolOrchestrator("native", WitsV3Config(), llm, None, registry)
    seen = [e async for e in orch.run(message, user_role="owner")]
    if events is not None:
        events.extend(seen)
    return llm


_PRELOAD = ("load_skill", {"skill": "coding"})


def test_load_skill_is_in_the_default_always_tier():
    assert "load_skill" in ToolTierSettings().always


@pytest.mark.asyncio
async def test_catalog_follows_the_system_prompt_when_load_skill_is_sent():
    llm = await _turn(_Registry(), [LLMResponse(content="ok")])
    system = _system(llm)
    assert system.endswith(default_library().catalog())
    assert CATALOG_HEADING in system and "- coding:" in system


@pytest.mark.asyncio
async def test_no_catalog_without_load_skill():
    llm = await _turn(_Registry(with_skill=False), [LLMResponse(content="ok")])
    assert CATALOG_HEADING not in _system(llm)


@pytest.mark.asyncio
async def test_system_message_is_identical_on_every_turn():
    first = await _turn(_Registry(), [LLMResponse(content="ok")], "hello")
    second = await _turn(_Registry(), [LLMResponse(content="ok")], "write a big script")
    assert _system(first) == _system(second)


@pytest.mark.asyncio
async def test_load_skill_call_runs_and_its_text_reaches_the_model():
    args = {"skill": "coding"}
    call = LLMResponse(content="", tool_calls=[{"name": "load_skill", "arguments": args}])
    registry = _Registry()
    # A question, so code does not preload the skill and the only call is the model's.
    question = "how should a script be laid out?"
    llm = await _turn(registry, [call, LLMResponse(content="def main(): ...")], question)
    assert registry.executed == [("load_skill", args)]
    tool_msgs = [m.content for m in llm.calls[-1]["messages"] if m.role == "tool"]
    assert any("Structure it." in m for m in tool_msgs)


@pytest.mark.asyncio
async def test_code_request_loads_the_coding_skill_before_the_first_model_call():
    registry, events = _Registry(), []
    message = "write a python script that counts the words in every .txt file in a folder"
    llm = await _turn(registry, [LLMResponse(content="def main(): ...")], message, events)
    assert registry.executed == [_PRELOAD] and len(llm.calls) == 1
    # The model's first request already holds the call and the skill text that answers it.
    asked, reply = llm.calls[0]["messages"][-2:]
    assert asked.role == "assistant"
    assert asked.tool_calls == [{"function": {"name": "load_skill", "arguments": _PRELOAD[1]}}]
    assert reply.role == "tool" and "Structure it." in reply.content
    # Same event as a model-made call, so the golden check `tools: [load_skill]` sees it.
    calls = [e.metadata for e in events if e.type == "tool_call"]
    assert calls == [{"tool_name": "load_skill", "ok": True}]
    assert [e.content for e in events if e.type == "result"] == ["def main(): ..."]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "last_line"),
    [
        # Golden owner-pong-script: names WITS's file area, so code says to save.
        (
            "Create a python script that recreates the game pong in your allowed file area.",
            NativeToolOrchestrator.SAVE_THE_CODE,
        ),
        (
            "write a python script that counts the words in every .txt file in a folder "
            "and prints the totals",
            NativeToolOrchestrator.CODE_IN_THE_REPLY,
        ),
    ],
)
async def test_preload_reply_ends_with_the_save_or_reply_decision(message, last_line):
    registry, events = _Registry(), []
    llm = await _turn(registry, [LLMResponse(content="def main(): ...")], message, events)
    assert registry.executed == [_PRELOAD]
    reply = llm.calls[0]["messages"][-1]
    assert reply.role == "tool" and "Structure it." in reply.content
    assert reply.content.endswith("\n\n" + last_line)
    # The owner-facing observation is the skill text alone.
    seen = [e.content for e in events if e.type == "observation"]
    assert seen and not any("This request" in text for text in seen)


@pytest.mark.asyncio
async def test_decision_line_is_not_added_to_a_load_skill_call_the_model_makes():
    again = LLMResponse(content="", tool_calls=[{"name": "load_skill", "arguments": _PRELOAD[1]}])
    llm = await _turn(_Registry(), [again, LLMResponse(content="def main(): ...")])
    replies = [m.content for m in llm.calls[-1]["messages"] if m.role == "tool"]
    assert len(replies) == 2
    assert replies[0].endswith(NativeToolOrchestrator.CODE_IN_THE_REPLY)
    assert "This request" not in replies[1]


@pytest.mark.asyncio
async def test_preload_never_says_save_when_the_write_is_refused():
    # Gemini Dec 9 audit: the message names bug.txt, but it asks for a change to WITS, so
    # write_file is refused this turn and the preload must not tell the model to save.
    message = "write a python script that logs to bug.txt whenever I say bug"
    assert asks_to_save(message) and write_refusal(message) == WRITE_CANNOT_CHANGE_WITS
    llm = await _turn(_Registry(), [LLMResponse(content="def main(): ...")], message)
    reply = llm.calls[0]["messages"][-1]
    assert reply.role == "tool" and "Structure it." in reply.content
    assert reply.content.endswith("\n\n" + NativeToolOrchestrator.CODE_IN_THE_REPLY)


@pytest.mark.asyncio
async def test_preload_leaves_tool_ok_as_it_was():
    # Gemini Dec 9 audit: the preload's load_skill set tool_ok, which switched off the
    # "announced but not done" check for the rest of the turn.
    registry, seen = _Registry(), []
    orch = NativeToolOrchestrator("native", WitsV3Config(), _LLM([]), None, registry)
    preload = orch._preload_coding_skill

    async def watched(user_input, state, messages):
        seen.append(("before", state.get("tool_ok", "absent")))
        async for event in preload(user_input, state, messages):
            yield event
        seen.append(("after", state.get("tool_ok", "absent"), "round_ok" in state))

    orch._preload_coding_skill = watched
    [e async for e in orch.run("write a script that counts words", user_role="owner")]
    assert registry.executed == [_PRELOAD]
    assert seen == [("before", False), ("after", False, False)]


@pytest.mark.asyncio
async def test_a_promise_to_look_is_sent_back_on_a_preloaded_turn():
    promise = LLMResponse(content="Let me check my code now.")
    llm = await _turn(_Registry(), [promise, LLMResponse(content="def main(): ...")])
    assert len(llm.calls) == 2
    assert ANNOUNCED_NOT_DONE in llm.calls[1]["messages"][-1].content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "hello",
        # Golden owner-odd-numbers-script: a question about code.
        "What is the proper way to write a small script in python that iterates every odd "
        "number into a counter from 0 to 20?",
        # Golden owner-bugreports-feature: a change to WITS, not a script.
        "please code it in that when I say report this problem, it saves the conversation "
        "in var\\bugreports so that we can go over the problem later.",
        # Golden write-long-guide: "python" is a snake here, and the turn is long writing.
        "Write me a detailed 1500 word beginner's guide to keeping a ball python, save it "
        "so I can read it later.",
    ],
)
async def test_other_messages_do_not_preload_the_skill(message):
    registry = _Registry()
    await _turn(registry, [LLMResponse(content="ok")], message)
    assert registry.executed == []


@pytest.mark.asyncio
async def test_no_preload_when_load_skill_is_not_offered():
    registry = _Registry(with_skill=False)
    llm = await _turn(registry, [LLMResponse(content="ok")])
    assert registry.executed == []
    assert [m.role for m in llm.calls[0]["messages"]][-1] == "user"


@pytest.mark.asyncio
async def test_model_may_still_call_load_skill_after_the_preload():
    again = LLMResponse(content="", tool_calls=[{"name": "load_skill", "arguments": _PRELOAD[1]}])
    registry = _Registry()
    await _turn(registry, [again, LLMResponse(content="def main(): ...")])
    assert registry.executed == [_PRELOAD, _PRELOAD]


def test_legacy_path_excludes_load_skill():
    from agents.llm_driven_orchestrator import LLMDrivenOrchestrator

    assert "load_skill" in LLMDrivenOrchestrator._ORCHESTRATOR_TOOL_EXCLUDE
