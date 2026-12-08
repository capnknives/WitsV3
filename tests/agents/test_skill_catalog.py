"""The native loop shows the skill catalog only with load_skill, the same text every turn."""

from __future__ import annotations

import pytest

from agents.native_tool_orchestrator import NativeToolOrchestrator
from core.config import ToolTierSettings, WitsV3Config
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


async def _turn(registry, replies, message="write a script that counts words"):
    llm = _LLM(replies)
    orch = NativeToolOrchestrator("native", WitsV3Config(), llm, None, registry)
    _ = [e async for e in orch.run(message, user_role="owner")]
    return llm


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
    llm = await _turn(registry, [call, LLMResponse(content="def main(): ...")])
    assert registry.executed == [("load_skill", args)]
    tool_msgs = [m.content for m in llm.calls[-1]["messages"] if m.role == "tool"]
    assert any("Structure it." in m for m in tool_msgs)


def test_legacy_path_excludes_load_skill():
    from agents.llm_driven_orchestrator import LLMDrivenOrchestrator

    assert "load_skill" in LLMDrivenOrchestrator._ORCHESTRATOR_TOOL_EXCLUDE
