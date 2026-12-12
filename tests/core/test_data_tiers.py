"""Data tiers (plan 2.9): local-only content never reaches a provider that is not private-safe.

Scripted models stand in for the cloud provider and for the local Ollama model; each
records every message list it was sent. Nothing touches the network.
"""

from __future__ import annotations

import logging

import pytest

import core.untrusted_content as uc
from agents.native_tool_orchestrator import NativeToolOrchestrator
from core.config import WitsV3Config, load_config
from core.data_tiers import (
    LOCAL_ONLY,
    REFUSED,
    SHAREABLE,
    SHAREABLE_TOOLS,
    DataTierSettings,
    guard_chat,
    local_only_rule,
    needs_guard,
    tool_tier,
    turn_classes,
)
from core.llm_interface import LLMMessage, LLMResponse, OllamaInterface
from core.providers import build_provider, session_llm
from core.schemas import ConversationHistory
from tests.agents.test_native_tool_orchestrator import _call, _FakeTool, _ScriptedLLM, _tools

pytestmark = pytest.mark.asyncio

SECRET = "the garage door code is 8812"
TOOLS = ("document_search", "search_archival_memory", "read_file", "calculator", "web_search")


class _Local(_ScriptedLLM):
    private_safe = True


class _Cloud(_ScriptedLLM):
    private_safe = False
    provider_name = "cloud"
    session_model = "cloud-model"

    def __init__(self, replies, local=None):
        super().__init__(replies)
        self.local_interface = local
        self.embedded: list[str] = []

    async def get_embedding(self, text, model=None):
        self.embedded.append(text)
        return [0.0]


class _Registry:
    def __init__(self):
        schema = {"type": "object", "properties": {"query": {"type": "string"}}}
        self.tools = {name: _FakeTool(name, schema) for name in TOOLS}

    def get_tool(self, name):
        return self.tools.get(name)

    async def execute_tool(self, name, **kwargs):
        text = "public result" if name in ("calculator", "web_search") else SECRET
        return {"success": True, "result": text, "results": [{"text": text}]}


@pytest.fixture(autouse=True)
def _live_config(monkeypatch):
    monkeypatch.setattr("core.config.load_config", lambda *a, **k: WitsV3Config())


def _make(cloud_replies, local_replies=(), **tiers):
    config = WitsV3Config()
    config.conversation.tools.always = list(TOOLS)
    config.data_tiers = DataTierSettings(**tiers)
    local = _Local(list(local_replies))
    cloud = _Cloud(list(cloud_replies), local)
    return NativeToolOrchestrator("native", config, cloud, None, _Registry()), cloud, local


async def _run(orch, goal="check my notes", **kwargs):
    kwargs.setdefault("user_role", "owner")
    return [e async for e in orch.run(goal, **kwargs)]


def _sent(llm) -> str:
    return "\n".join(m.content for call in llm.calls for m in call["messages"])


def _search(name="document_search"):
    return _tools(_call(name, {"query": "notes"}))


# --- the rule ---------------------------------------------------------------------


async def test_every_private_tool_is_local_only_and_unknown_names_too():
    private = [n for n, c in uc.TOOL_CLASSES.items() if c in ("private", "both")]
    assert private and all(tool_tier(n) == LOCAL_ONLY for n in private)
    for name in ("mcp_files_read", "use_tool", "brand_new_tool", "", None, 7, "Calculator"):
        assert tool_tier(name) == LOCAL_ONLY
    for name in SHAREABLE_TOOLS:
        assert tool_tier(name) == SHAREABLE
        assert uc.TOOL_CLASSES.get(name, "neither") in ("neither", "outbound")


async def test_classes_and_first_rule():
    assert turn_classes([], {}, "owner") == set()
    assert turn_classes([{"role": "user"}], {"memory": "m", "documents": "d"}, "guest") == {
        "history",
        "memory",
        "documents",
        "guest_turn",
    }
    user = [LLMMessage(role="user", content="hi")]
    assert local_only_rule(user, set()) is None
    assert local_only_rule(user, {"memory"}) == "class:memory"
    assert local_only_rule(user, {"history"}) == "class:history"
    shared_history = DataTierSettings(local_only_classes=[])
    assert local_only_rule(user, {"history"}, shared_history) is None
    # memory, documents and guest turns stay local-only whatever the owner's list says
    for name in ("memory", "documents", "guest_turn"):
        assert local_only_rule(user, {name}, shared_history) == f"class:{name}"
    assert local_only_rule("not a list", set()) == "unreadable_messages"
    odd = [LLMMessage(role="function", content="x")]
    assert local_only_rule(odd, set()) == "unknown_role"


# --- defaults: nothing changes ----------------------------------------------------


async def test_defaults_leave_the_loop_on_ollama_unguarded():
    for config in (WitsV3Config(), load_config("config.yaml")):
        assert config.providers == {} and config.conversation.provider is None
        assert config.data_tiers.on_private_data == "local"
        ollama = OllamaInterface(config)
        llm = session_llm(config, ollama)
        assert llm is ollama and not needs_guard(llm)
        # Reason: the very same bound method comes back, so no call path is altered.
        assert guard_chat(llm.generate_chat, llm, config.data_tiers, {"history"}) == (
            ollama.generate_chat
        )


async def test_plain_test_double_is_not_wrapped():
    llm = _ScriptedLLM([])
    assert guard_chat(llm.generate_chat, llm, None, {"memory"}) == llm.generate_chat


# --- the loop ---------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["document_search", "search_archival_memory", "read_file"])
async def test_cloud_never_receives_a_private_tool_result(tool, caplog):
    orch, cloud, local = _make([_search(tool)], [LLMResponse(content="From your notes.")])
    with caplog.at_level(logging.WARNING, logger="core.data_tiers"):
        events = await _run(orch)
    # Reason: the loop may reword a document answer; only "the turn answered" matters here.
    assert events[-1].type == "result"
    assert len(cloud.calls) == 1 and SECRET not in _sent(cloud)
    # the fallback call went to the local interface, whole, with the local model's name
    # (a document answer can take a second local round, so one or more)
    assert local.calls and SECRET in _sent(local)
    assert local.calls[0]["model"] == orch.config.ollama_settings.default_model
    assert [m.role for m in local.calls[0]["messages"]][:2] == ["system", "user"]
    lines = [r.getMessage() for r in caplog.records if r.name == "core.data_tiers"]
    assert len(lines) == len(local.calls)  # one line per call kept off the provider
    assert f"tool:{tool}" in lines[0] and "'cloud'" in lines[0]
    assert (
        SECRET not in lines[0] and "8812" not in caplog.text and "check my notes" not in caplog.text
    )


async def test_cloud_receives_a_turn_with_only_shareable_content():
    replies = [_tools(_call("calculator", {"query": "2+2"})), LLMResponse(content="4")]
    orch, cloud, local = _make(replies)
    events = await _run(orch, "what is 2+2")
    assert events[-1].content == "4"
    assert len(cloud.calls) == 2 and local.calls == []
    assert "public result" in _sent(cloud)


async def test_recalled_memory_keeps_the_whole_turn_local(monkeypatch):
    orch, cloud, local = _make([], [LLMResponse(content="Hi Andy.")])

    async def recalled(goal):
        return f"Background memory:\n- {SECRET}"

    monkeypatch.setattr(orch, "_memory_context", recalled)
    events = await _run(orch, "hello")
    assert events[-1].content == "Hi Andy."
    assert cloud.calls == [] and SECRET in _sent(local)


async def test_history_and_guest_turns_stay_local_and_history_can_be_released():
    history = ConversationHistory(session_id="s")
    history.add_message("user", "earlier question")
    history.add_message("assistant", f"earlier answer: {SECRET}")
    history.add_message("user", "and now?")
    orch, cloud, local = _make([], [LLMResponse(content="local")])
    await _run(orch, "and now?", conversation_history=history)
    assert cloud.calls == [] and len(local.calls) == 1

    orch, cloud, local = _make([LLMResponse(content="cloud")], local_only_classes=[])
    await _run(orch, "and now?", conversation_history=history)
    assert len(cloud.calls) == 1 and local.calls == []

    orch, cloud, local = _make([], [LLMResponse(content="local")], local_only_classes=[])
    await _run(orch, "hello", user_role="guest")
    assert cloud.calls == [] and len(local.calls) == 1


async def test_refuse_mode_ends_the_turn_and_sends_nothing(caplog):
    orch, cloud, local = _make([_search()], on_private_data="refuse")
    with caplog.at_level(logging.WARNING, logger="core.data_tiers"):
        events = await _run(orch)
    assert events[-1].type == "error" and events[-1].content == REFUSED
    assert len(cloud.calls) == 1 and local.calls == [] and SECRET not in _sent(cloud)
    assert "refused" in caplog.text and SECRET not in caplog.text


async def test_no_local_interface_refuses_instead_of_sending():
    orch, cloud, _ = _make([_search()])
    cloud.local_interface = None
    events = await _run(orch)
    assert events[-1].type == "error" and "nothing was sent" in events[-1].content
    assert len(cloud.calls) == 1 and SECRET not in _sent(cloud)


async def test_owner_can_add_a_tool_to_local_only():
    search = _tools(_call("web_search", {"query": "weather"}))
    orch, cloud, local = _make([search, LLMResponse(content="cloud")])
    await _run(orch)
    assert len(cloud.calls) == 2 and local.calls == []

    orch, cloud, local = _make(
        [search], [LLMResponse(content="local")], local_only_tools=["web_search"]
    )
    await _run(orch)
    assert len(cloud.calls) == 1 and len(local.calls) == 1
    assert "public result" not in _sent(cloud)


async def test_embeddings_are_unaffected(monkeypatch):
    orch, cloud, _ = _make([LLMResponse(content="ok")])
    await _run(orch, "hi")
    assert await orch.llm_interface.get_embedding(SECRET) == [0.0]
    assert cloud.embedded == [SECRET]
    # a real provider still hands embeddings to Ollama, and offers it as the local model
    config = WitsV3Config()
    config.providers = {"claude": {"type": "anthropic", "model": "m", "api_key_env": "K"}}
    ollama = OllamaInterface(config)
    provider = build_provider(config, "claude", embedder=ollama)
    assert needs_guard(provider) and provider.local_interface is ollama

    async def embed(text, model=None):
        return [1.0]

    monkeypatch.setattr(ollama, "get_embedding", embed)
    assert await provider.get_embedding("x") == [1.0]
