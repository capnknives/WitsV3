"""Native loop: write_file is refused when no file was asked for, and a question about
the code is sent back once when the model answers without looking (Dec 8 golden misses)."""

from __future__ import annotations

import pytest

from agents.native_tool_orchestrator import NativeToolOrchestrator
from agents.orchestrator_synthesis import CODEBASE_NOT_LOOKED
from core.config import WitsV3Config
from core.llm_interface import LLMResponse
from core.schemas import ConversationHistory

_SCHEMAS = {
    "write_file": {"file_path": "string", "content": "string"},
    "list_directory": {"directory_path": "string"},
    "read_file": {"file_path": "string"},
}


class _Tool:
    def __init__(self, name: str):
        self.name = name

    def get_schema(self) -> dict:
        props = {k: {"type": v} for k, v in _SCHEMAS[self.name].items()}
        return {"type": "object", "properties": props, "required": list(props)}

    def get_llm_description(self) -> dict:
        return {"description": f"{self.name} tool"}


class _Registry:
    def __init__(self):
        self.tools = {n: _Tool(n) for n in _SCHEMAS}
        self.executed: list[str] = []

    def get_tool(self, name):
        return self.tools.get(name)

    async def execute_tool(self, name, **kwargs):
        self.executed.append(name)
        if name == "list_directory":
            return "Contents of /repo:\nDIR  agents\nDIR  core\nDIR  tools\nDIR  web"
        return "Successfully written to file: /base/projects/list.txt"


class _LLM:
    def __init__(self, replies: list):
        self.replies, self.calls = list(replies), []

    async def generate_chat(self, messages, tools=None, model=None, temperature=None):
        self.calls.append(list(messages))
        return self.replies.pop(0) if self.replies else LLMResponse(content="done")


def _call(name: str, arguments: dict) -> LLMResponse:
    return LLMResponse(content="", tool_calls=[{"name": name, "arguments": arguments}])


_WRITE = _call("write_file", {"file_path": "list.txt", "content": "tent, stove"})


async def _turn(message: str, replies: list, earlier: tuple[str, ...] = ()):
    config = WitsV3Config()
    config.conversation.tools.always = list(_SCHEMAS)
    llm, registry = _LLM(replies), _Registry()
    orch = NativeToolOrchestrator("native", config, llm, None, registry)
    history = ConversationHistory(session_id="s")
    for index, text in enumerate(earlier):
        history.add_message("user" if index % 2 == 0 else "assistant", text)
    history.add_message("user", message)
    events = [e async for e in orch.run(message, conversation_history=history, user_role="owner")]
    return events, llm, registry


def _tool_replies(llm) -> list[str]:
    return [m.content for m in llm.calls[-1] if m.role == "tool"]


@pytest.mark.asyncio
async def test_write_after_a_chat_follow_up_is_refused_and_not_reported_as_a_call():
    earlier = (
        "I need a packing list for a weekend camping trip",
        "Want me to group the list by tent gear, food and clothing?",
    )
    replies = [_WRITE, LLMResponse(content="Tent gear: tent, pegs.")]
    events, llm, registry = await _turn("yes please do that", replies, earlier)
    assert registry.executed == []
    assert not [e for e in events if e.type == "tool_call"]
    assert "was not run" in _tool_replies(llm)[0]
    assert [e.content for e in events if e.type == "result"] == ["Tent gear: tent, pegs."]


@pytest.mark.asyncio
async def test_write_runs_when_the_message_asks_for_a_file():
    events, _, registry = await _turn("save a packing list as list.txt", [_WRITE])
    assert registry.executed == ["write_file"]
    assert [e.metadata["tool_name"] for e in events if e.type == "tool_call"] == ["write_file"]


@pytest.mark.asyncio
async def test_write_runs_when_yes_answers_an_offer_to_save():
    earlier = ("what should I pack?", "A tent and a stove. Want me to save that to a file?")
    _, _, registry = await _turn("yes please do that", [_WRITE], earlier)
    assert registry.executed == ["write_file"]


@pytest.mark.asyncio
async def test_answer_about_the_code_without_looking_is_sent_back_once():
    replies = [
        LLMResponse(content="WitsV3 is a local-first assistant."),
        _call("list_directory", {"directory_path": "."}),
        LLMResponse(content="WitsV3 has agents/, core/, tools/ and web/ folders."),
    ]
    question = "What can you tell me about your codebase wits?"
    events, llm, registry = await _turn(question, replies)
    assert registry.executed == ["list_directory"]
    assert llm.calls[1][-1].role == "user" and CODEBASE_NOT_LOOKED in llm.calls[1][-1].content
    results = [e.content for e in events if e.type == "result"]
    assert results == ["WitsV3 has agents/, core/, tools/ and web/ folders."]


@pytest.mark.asyncio
async def test_a_second_unseen_answer_about_the_code_is_accepted():
    replies = [LLMResponse(content="It is a local assistant."), LLMResponse(content="As I said.")]
    events, llm, registry = await _turn("tell me about your codebase", replies)
    assert registry.executed == [] and len(llm.calls) == 2
    assert [e.content for e in events if e.type == "result"] == ["As I said."]


@pytest.mark.asyncio
async def test_plain_chat_is_not_sent_back():
    events, llm, _ = await _turn("is water wet?", [LLMResponse(content="Yes.")])
    assert len(llm.calls) == 1
    assert [e.content for e in events if e.type == "result"] == ["Yes."]
