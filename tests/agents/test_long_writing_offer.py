"""write_long_text is offered only on turns that ask for a long piece (C5a over-triggering)."""

from __future__ import annotations

import json

import pytest

from agents.native_tool_orchestrator import NativeToolOrchestrator
from agents.tool_tiers import build_tier_specs
from core.config import ToolTierSettings, WitsV3Config
from core.llm_interface import LLMResponse

_OBJ = {"type": "object", "properties": {}}
_LONG = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "brief": {"type": "string"}},
    "required": ["title", "brief"],
}
LONG_ASK = "Write a 2000 word story about a lighthouse keeper"
PLAIN_ASK = "yes please do that"


class _Tool:
    def __init__(self, name: str, schema: dict):
        self.name, self._schema = name, schema

    def get_schema(self) -> dict:
        return self._schema

    def get_llm_description(self) -> dict:
        return {"description": f"{self.name} tool"}


class _Registry:
    def __init__(self):
        tools = [
            _Tool("read_file", {**_OBJ, "properties": {"file_path": {"type": "string"}}}),
            _Tool("write_long_text", _LONG),
            _Tool("guest_accounts_list", _OBJ),
        ]
        self.tools = {t.name: t for t in tools}
        self.executed: list[tuple[str, dict]] = []

    def get_tool(self, name):
        return self.tools.get(name)

    async def execute_tool(self, name, **kwargs):
        self.executed.append((name, kwargs))
        return {"success": True, "file": "writing/x.md", "words": 2000}


class _LLM:
    def __init__(self, replies: list):
        self.replies, self.calls = list(replies), []

    async def generate_chat(self, messages, tools=None, model=None, temperature=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        if tools is None:
            return LLMResponse(content="final answer")
        return self.replies.pop(0) if self.replies else LLMResponse(content="done")


def _call(name: str, args: dict) -> LLMResponse:
    return LLMResponse(content="", tool_calls=[{"name": name, "arguments": args}])


def _make(replies: list):
    llm, registry = _LLM(replies), _Registry()
    orch = NativeToolOrchestrator("native", WitsV3Config(), llm, None, registry)
    return orch, llm, registry


async def _run(orch, message: str) -> list:
    return [e async for e in orch.run(message, user_role="owner")]


def _sent_names(llm, call: int = 0) -> list[str]:
    return [t["function"]["name"] for t in llm.calls[call]["tools"]]


def _replies(llm) -> list[str]:
    return [m.content for m in llm.calls[-1]["messages"] if m.role == "tool"]


def test_write_long_text_is_in_the_default_always_tier():
    # Reason: the per-turn check, not the tier, is what hides it on plain turns.
    assert "write_long_text" in ToolTierSettings().always


def test_without_drops_the_tool_everywhere_and_keeps_other_specs():
    specs = build_tier_specs(_Registry(), frozenset(), ToolTierSettings())
    assert "write_long_text" in specs.tiers.always
    hidden = specs.without({"write_long_text"})
    assert "write_long_text" not in hidden.tiers.always
    assert "write_long_text" not in hidden.schemas
    assert "write_long_text" not in {t["function"]["name"] for t in hidden.payload}
    assert "write_long_text" not in {e["name"] for e in hidden.lookup}
    assert hidden.payload == [
        t for t in specs.payload if t["function"]["name"] != "write_long_text"
    ]
    # Nothing to drop: the same object, so the payload bytes are unchanged.
    assert hidden.without({"write_long_text"}) is hidden


@pytest.mark.asyncio
async def test_plain_turn_does_not_see_the_tool():
    orch, llm, _ = _make([LLMResponse(content="Here is the grouped list.")])
    await _run(orch, PLAIN_ASK)
    assert "write_long_text" not in _sent_names(llm)
    assert "read_file" in _sent_names(llm)


@pytest.mark.asyncio
async def test_plain_turn_payload_matches_a_registry_without_the_tool():
    """On a plain turn the model sees exactly the tool list it saw before C5a."""
    orch, llm, _ = _make([LLMResponse(content="ok")])
    await _run(orch, PLAIN_ASK)
    before = _Registry()
    del before.tools["write_long_text"]
    expected = build_tier_specs(
        before, NativeToolOrchestrator._ORCHESTRATOR_TOOL_EXCLUDE, ToolTierSettings()
    ).payload
    assert json.dumps(llm.calls[0]["tools"]) == json.dumps(expected)


@pytest.mark.asyncio
async def test_plain_turn_cannot_call_the_tool_directly_or_through_use_tool():
    brief = {"title": "Packing list", "brief": "a packing list"}
    orch, llm, registry = _make(
        [
            _call("write_long_text", brief),
            _call("use_tool", {"name": "write_long_text", "arguments": brief}),
            LLMResponse(content="Here is the list."),
        ]
    )
    await _run(orch, PLAIN_ASK)
    assert registry.executed == []
    sent = [m.content for call in llm.calls for m in call["messages"] if m.role == "tool"]
    assert any("Unknown tool 'write_long_text'" in r for r in sent)


@pytest.mark.asyncio
async def test_find_tools_never_returns_it_on_a_plain_turn():
    orch, llm, _ = _make([_call("find_tools", {"query": "write long text story file"})])
    await _run(orch, PLAIN_ASK)
    assert "write_long_text" not in _replies(llm)[0]


@pytest.mark.asyncio
async def test_long_request_turn_offers_and_runs_the_tool():
    brief = {"title": "The Keeper", "brief": LONG_ASK}
    orch, llm, registry = _make([_call("write_long_text", brief), LLMResponse("Saved.")])
    await _run(orch, LONG_ASK)
    assert "write_long_text" in _sent_names(llm)
    assert [name for name, _ in registry.executed] == ["write_long_text"]


@pytest.mark.asyncio
async def test_offer_is_decided_per_turn():
    orch, llm, _ = _make([LLMResponse("one"), LLMResponse("two"), LLMResponse("three")])
    for message in (LONG_ASK, PLAIN_ASK, LONG_ASK):
        await _run(orch, message)
    offered = ["write_long_text" in _sent_names(llm, i) for i in range(3)]
    assert offered == [True, False, True]


@pytest.mark.asyncio
async def test_min_words_setting_moves_the_threshold():
    config = WitsV3Config()
    config.conversation.long_writing.min_words = 3000
    llm = _LLM([LLMResponse("ok")])
    orch = NativeToolOrchestrator("native", config, llm, None, _Registry())
    await _run(orch, LONG_ASK)
    assert "write_long_text" not in _sent_names(llm)


def test_legacy_path_never_lists_the_tool():
    from agents.llm_driven_orchestrator import LLMDrivenOrchestrator

    assert "write_long_text" in LLMDrivenOrchestrator._ORCHESTRATOR_TOOL_EXCLUDE
