"""The reply length cap for the native loop's model calls (stall fix, December 10, 2026).

A model that never emits a stop token used to write until the request timed out. Every
model call of the loop now carries ``conversation.reply_token_cap`` as Ollama's
``num_predict``; a reply that reached it comes back with ``done_reason`` "length".
Kept apart so the loop file stays short.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from agents.native_token_stream import ModelCall, stream_chat
from core.schemas import StreamData

# Ollama's done_reason for a reply that num_predict cut off.
LENGTH = "length"


class EmptyCappedReply(RuntimeError):
    """A model call used its whole cap and wrote no reply and no tool call."""

    def __init__(self, cap: int):
        self.cap = cap
        super().__init__(
            f"The model used its whole reply allowance ({cap} tokens) without writing an "
            "answer, so the turn was stopped. Try again, or ask for a smaller piece at a time."
        )


def accepts_num_predict(chat_fn: Any) -> bool:
    """Report whether a chat function can be called with a ``num_predict`` argument.

    Reason: the same rule as ``accepts_think`` and ``accepts_on_token``; a
    ``generate_chat`` written without the argument would raise on every call.
    """
    try:
        parameters = inspect.signature(chat_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "num_predict" or p.kind is p.VAR_KEYWORD for p in parameters)


def reply_cap_kwargs(config: Any, chat_fn: Any) -> dict[str, Any]:
    """The ``num_predict`` keyword for one model call, or {} when no cap is sent."""
    cap = getattr(config.conversation, "reply_token_cap", 0)
    if not isinstance(cap, int) or cap <= 0 or not accepts_num_predict(chat_fn):
        return {}
    return {"num_predict": cap}


def hit_cap(response: Any) -> bool:
    """True when the reply was cut off by the cap."""
    return getattr(response, "done_reason", None) == LENGTH


def capped_event(source: str, cap: int) -> StreamData:
    """The ``trace`` event for a model call whose reply reached the cap.

    Reason: a cut-off reply looks like a finished one; this line in the turn's activity
    is how the owner can tell. Only fixed text and the number, so it is safe for any role.
    """
    return StreamData(
        type="trace",
        content=f"The model's reply reached the length limit ({cap} tokens) and was cut off",
        source=source,
        metadata={"tool_name": "", "outcome": "capped", "reason": "reply_token_cap"},
    )


async def capped_chat(
    run: Callable[..., Awaitable[Any]], call: ModelCall
) -> AsyncGenerator[StreamData, None]:
    """Run one model call (``stream_chat``), then report a reply that reached the cap.

    Args:
        run: Starts the model call; its ``num_predict`` keyword, if any, is the cap.
        call: The ``ModelCall`` that receives the reply.

    Raises:
        EmptyCappedReply: the cap was reached with no text and no tool call (all of it
            went on thinking). Reason: asking again would run the same way, and an
            empty reply must not be accepted as an answer, so the loop's model-call
            error path ends the turn. A capped reply that has text or tool calls goes
            on through the loop like any other reply.
        Whatever the model call raises.
    """
    # Reason: aclosing, so closing this generator (a stopped turn) cancels the model call.
    async with contextlib.aclosing(stream_chat(run, call)) as events:
        async for event in events:
            yield event
    response = call.response
    if not hit_cap(response):
        return
    cap = int(getattr(run, "keywords", {}).get("num_predict", 0) or 0)
    yield capped_event(call.source, cap)
    if not (getattr(response, "content", "") or "").strip() and not response.tool_calls:
        for event in call.dropped():
            yield event
        raise EmptyCappedReply(cap)
