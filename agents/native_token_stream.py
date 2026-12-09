"""Token streaming for the native loop's model calls (plan C7, UI package U3).

The loop's model call runs as a task; its content deltas come back through a queue
and are yielded as ``token`` events while the call is still running. Also builds the
``draft_clear`` and rejected-call ``trace`` events (docs/architecture/chat-stream.md).
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from core.schemas import StreamData

# Reason: the same pattern the guard uses (core/tool_call_guard.py), so text the guard
# would refuse as a written tool call is the text this module holds back.
_OPEN_TAG_RE = re.compile(r"<\s*tool_call\s*>", re.IGNORECASE)
_TAG_WORD = "tool_call"
_DONE = object()
_REASON_MAX_CHARS = 500


def accepts_on_token(chat_fn: Any) -> bool:
    """Report whether a chat function can be called with an ``on_token`` argument.

    Reason: the same rule as ``accepts_think``; a ``generate_chat`` written without the
    argument would raise on a streamed call and end the turn with an error.
    """
    try:
        parameters = inspect.signature(chat_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "on_token" or p.kind is p.VAR_KEYWORD for p in parameters)


def may_stream(config: Any, state: dict[str, Any], chat_fn: Any) -> bool:
    """Decide once per turn whether the owner sees tokens as they are produced.

    Reason: a guest's reply goes through an output content check and PII redaction on
    the final text in web/server.py, so a guest must never see raw tokens. Only an
    exact owner turn with no guest profile streams.
    """
    if not getattr(config.conversation, "stream_tokens", False):
        return False
    if state.get("user_role") != "owner" or state.get("guest_profile"):
        return False
    return accepts_on_token(chat_fn)


def _could_open_tag(tail: str) -> bool:
    """True when ``tail`` (starting at a "<") may still grow into ``<tool_call>``."""
    body = tail[1:].lstrip().lower()
    if len(body) <= len(_TAG_WORD):
        return _TAG_WORD.startswith(body)
    return body.startswith(_TAG_WORD) and not body[len(_TAG_WORD) :].strip()


class TextCallFilter:
    """Holds back text that could be a tool call written as text.

    Text from a "<" onward is kept until it is clear it is not the start of
    ``<tool_call>``. Once the tag appears, nothing more of that call is released.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._blocked = False

    def feed(self, delta: str) -> str:
        """Add one delta and return the text that is safe to show now (maybe "")."""
        if self._blocked:
            return ""
        self._pending += delta
        tag = _OPEN_TAG_RE.search(self._pending)
        if tag:
            safe = self._pending[: tag.start()]
            self._blocked, self._pending = True, ""
            return safe
        start = self._pending.find("<")
        while start != -1:
            if _could_open_tag(self._pending[start:]):
                safe, self._pending = self._pending[:start], self._pending[start:]
                return safe
            start = self._pending.find("<", start + 1)
        safe, self._pending = self._pending, ""
        return safe


@dataclass
class ModelCall:
    """One model call of a turn: whether it streams, its reply, and what is on screen."""

    streaming: bool = False
    source: str = "native"
    response: Any = None
    # True while tokens of this call are shown and have not been cleared.
    shown: bool = False

    def dropped(self) -> list[StreamData]:
        """The ``draft_clear`` event for text that will not be this turn's answer.

        Returns an empty list when nothing of the call is on screen, so the loop can
        ``for event in call.dropped(): yield event`` at every place a reply is not
        accepted (tool calls, a written tool call, a reply sent back for another round).
        """
        if not self.shown:
            return []
        self.shown = False
        return [StreamData(type="draft_clear", content="", source=self.source)]


def _retrieve(task: asyncio.Future) -> None:
    # Reason: a call cancelled by the stop button is never awaited again; reading its
    # outcome here keeps asyncio from logging "exception was never retrieved".
    if not task.cancelled():
        task.exception()


async def stream_chat(
    run: Callable[..., Awaitable[Any]], call: ModelCall
) -> AsyncGenerator[StreamData, None]:
    """Run one model call, yielding ``token`` / ``draft_clear`` events as it goes.

    Args:
        run: Starts the model call; takes ``on_token=...`` only when streaming.
        call: Holder that receives the reply in ``call.response``.

    Raises:
        Whatever the model call raises, after the events already yielded.
    """
    if not call.streaming:
        call.response = await run()
        return
    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.ensure_future(run(on_token=queue.put_nowait))
    task.add_done_callback(lambda _: queue.put_nowait(_DONE))
    task.add_done_callback(_retrieve)
    text_filter = TextCallFilter()
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                break
            if item is None:
                # Reason: a retry inside the LLM interface starts the reply over.
                text_filter = TextCallFilter()
                for event in call.dropped():
                    yield event
                continue
            safe = text_filter.feed(str(item))
            if safe:
                call.shown = True
                yield StreamData(type="token", content=safe, source=call.source)
        call.response = task.result()
    finally:
        # Reason: the stop button ends the turn with GeneratorExit or CancelledError
        # here; the model call must stop too, or Ollama keeps generating for nobody.
        if not task.done():
            task.cancel()


def rejected_event(source: str, tool_name: Any, reason: str) -> StreamData:
    """The ``trace`` event for a call the route or the guard refused.

    Reason: a refused call ran nothing, so it sends no ``tool_call`` event; without
    this the owner's trace showed nothing at all for it (UI overhaul notes, Dec 8).
    """
    name = str(tool_name)[:80] if tool_name else ""
    content = f"Refused a call to {name}" if name else "Refused a tool call written as text"
    return StreamData(
        type="trace",
        content=content,
        source=source,
        metadata={
            "tool_name": name,
            "outcome": "rejected",
            "reason": str(reason)[:_REASON_MAX_CHARS],
        },
    )
