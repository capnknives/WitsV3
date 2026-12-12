"""Data tiers (plan item 2.9): content that must stay on this computer never goes to a cloud model.

Two tiers: ``local_only`` and ``shareable``. Code decides which applies, from where the
content came (the tool that returned it, or the part of the turn it sits in), never from
its wording. ``guard_chat`` wraps the native loop's one model-call function: before a
call to a provider that is not private-safe, a message list holding any local-only
content is sent to the local model instead, or the turn is refused. Nothing is ever
removed from a message list so that the rest can be sent.

With no provider configured the loop's interface is Ollama and nothing here runs.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .untrusted_content import is_private_read

logger = logging.getLogger(__name__)

LOCAL_ONLY = "local_only"
SHAREABLE = "shareable"

# Data classes: parts of a turn other than tool results.
HISTORY = "history"  # earlier messages of the conversation
MEMORY = "memory"  # recalled owner facts in the turn context
DOCUMENTS = "documents"  # the list of the owner's ingested documents in the turn context
GUEST_TURN = "guest_turn"  # any turn that is not the owner's
# Reason: these three are local-only whatever the config says; "history" is the default
# of the owner's list, so it is the only one the owner can release.
ALWAYS_LOCAL_CLASSES = frozenset({MEMORY, DOCUMENTS, GUEST_TURN})

# Reason: an allowlist, so a new, renamed, wrapped (use_tool) or MCP tool is local-only
# until someone adds it here. Each of these returns nothing of the owner's: the clock,
# arithmetic, the model's own note, a shipped skill file, tool names, public web results.
# Every other tool result is local-only: files, documents, memory, conversation history,
# core memory and saved facts, logs, guest data, code output, and replies that name paths.
SHAREABLE_TOOLS = frozenset(
    {
        "datetime",
        "calculator",
        "math_operations",
        "think",
        "load_skill",
        "find_tools",
        "list_mcp_tools",
        "search_mcp_tools",
        "web_search",
    }
)

REFUSED = (
    "This turn includes private data from this computer, and the chosen model runs in the "
    "cloud, so nothing was sent. Set data_tiers.on_private_data to local to have such "
    "turns answered by the local model."
)
NO_LOCAL_MODEL = (
    "This turn includes private data from this computer, the chosen model runs in the "
    "cloud, and no local model is available to answer instead, so nothing was sent."
)


class DataTierSettings(BaseModel):
    """The ``data_tiers:`` section. It only matters once a cloud provider is in use."""

    model_config = ConfigDict(extra="forbid")

    on_private_data: Literal["local", "refuse"] = Field(
        default="local",
        description="A turn with local-only content and a cloud provider: 'local' sends that "
        "model call to the local Ollama model, 'refuse' ends the turn with a sentence.",
    )
    local_only_tools: list[str] = Field(
        default_factory=list,
        description="Tool names whose results are local-only, added to the built-in rule "
        "(every tool outside a short shareable list already is).",
    )
    local_only_classes: list[Literal["history", "memory", "documents", "guest_turn"]] = Field(
        default_factory=lambda: [HISTORY],
        description="Data classes that are local-only besides memory, documents and guest "
        "turns, which always are. Default: earlier conversation messages.",
    )


class PrivateDataRefused(RuntimeError):
    """A model call was not made because it would send local-only content to the cloud.

    The message is a fixed sentence for the owner; it never holds content.
    """


def _label(name: Any) -> str:
    # Reason: a tool name is chosen by the model, so it is cut down before it is logged.
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:64] or "unnamed"


def tool_tier(name: Any, settings: DataTierSettings | None = None) -> str:
    """The tier of a result of tool ``name``; anything not known to be shareable is local-only."""
    extra = settings.local_only_tools if settings else ()
    if not isinstance(name, str) or name not in SHAREABLE_TOOLS or name in extra:
        return LOCAL_ONLY
    # Reason: find_tools is answered by the loop and has no class; any other name the
    # RT-11 table (core/untrusted_content.py) marks as a private read stays local-only.
    if name != "find_tools" and is_private_read(name):
        return LOCAL_ONLY
    return SHAREABLE


def turn_classes(history: Any, turn_context: dict[str, str] | None, user_role: Any) -> set[str]:
    """The data classes present in a turn, from how the loop built it.

    Args:
        history: The earlier messages being sent (empty on a first message).
        turn_context: The context block's parts; keys "memory" and "documents" count.
        user_role: The turn's role; anything but exactly "owner" is a guest turn.
    """
    found = {key for key in (MEMORY, DOCUMENTS) if (turn_context or {}).get(key)}
    if history:
        found.add(HISTORY)
    if user_role != "owner":
        found.add(GUEST_TURN)
    return found


def local_only_rule(
    messages: Any, classes: Iterable[str], settings: DataTierSettings | None = None
) -> str | None:
    """The first rule that makes this message list local-only, or None when all is shareable.

    Returns a rule name such as ``class:history`` or ``tool:document_search``; it names
    where content came from and never quotes it.
    """
    local_classes = ALWAYS_LOCAL_CLASSES | set(
        settings.local_only_classes if settings else [HISTORY]
    )
    for name in sorted(set(classes) & local_classes):
        return f"class:{name}"
    if not isinstance(messages, list):
        return "unreadable_messages"  # Reason: fail closed on a shape this code cannot check.
    for message in messages:
        role = getattr(message, "role", None)
        if role == "tool" and tool_tier(getattr(message, "name", None), settings) == LOCAL_ONLY:
            return f"tool:{_label(getattr(message, 'name', None))}"
        if role not in ("system", "user", "assistant", "tool"):
            return "unknown_role"
    return None


def needs_guard(interface: Any) -> bool:
    """True when ``interface`` says it is not private-safe (a cloud provider).

    Reason: only an explicit ``private_safe = False`` counts. The loop's interface is
    Ollama unless ``core.providers.session_llm`` built a provider, and every provider
    carries the flag; an object without it is Ollama or a test double.
    """
    return getattr(interface, "private_safe", None) is False


def guard_chat(
    chat_fn: Any,
    interface: Any,
    settings: DataTierSettings | None,
    classes: Iterable[str],
    local_model: str | None = None,
) -> Any:
    """Wrap one turn's model-call function with the tier rule; private-safe: unchanged.

    Args:
        chat_fn: ``interface.generate_chat``.
        interface: The loop's interface.
        settings: ``config.data_tiers``.
        classes: This turn's data classes (``turn_classes``).
        local_model: The model the local interface should use for a rerouted call.

    Raises (from the wrapper):
        PrivateDataRefused: local-only content, and refuse mode or no local interface.
    """
    if not needs_guard(interface):
        return chat_fn
    from .providers import is_private_safe  # Reason: core.providers imports the config.

    classes = set(classes)
    local = getattr(interface, "local_interface", None)
    local_chat = getattr(local, "generate_chat", None) if is_private_safe(local) else None
    target = _label(getattr(interface, "provider_name", "provider"))

    # Reason: wraps keeps the signature, which the loop inspects (think, num_predict, on_token).
    @functools.wraps(chat_fn)
    async def guarded(*args: Any, **kwargs: Any) -> Any:
        messages = kwargs["messages"] if "messages" in kwargs else (args[0] if args else None)
        rule = local_only_rule(messages, classes, settings)
        if rule is None:
            return await chat_fn(*args, **kwargs)
        if (settings and settings.on_private_data == "refuse") or local_chat is None:
            outcome = "refused" if local_chat is not None else "refused, no local model"
            logger.warning("Data tier rule %s: call to '%s' %s", rule, target, outcome)
            raise PrivateDataRefused(REFUSED if local_chat is not None else NO_LOCAL_MODEL)
        logger.warning("Data tier rule %s: call sent to the local model, not '%s'", rule, target)
        return await local_chat(*args, **{**kwargs, "model": local_model})

    return guarded
