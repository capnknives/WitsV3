"""Read one streamed Ollama /api/chat reply (NDJSON) for ``generate_chat`` (plan C7).

Kept apart from core/llm_interface.py, which is already over the file-size rule.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import httpx

from .turn_metrics import record_first_token

logger = logging.getLogger(__name__)

# None means "a new attempt starts: drop what was shown"; a string is one content delta.
TokenCallback = Callable[[str | None], None]


def tool_calls_from(raw_calls: Any) -> list[dict[str, Any]]:
    """Turn Ollama's ``message.tool_calls`` into the loop's ``{"name", "arguments"}`` shape."""
    calls: list[dict[str, Any]] = []
    for call in raw_calls or []:
        fn = call.get("function") or {}
        calls.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", {})})
    return calls


def notify(on_token: TokenCallback, value: str | None) -> None:
    """Call ``on_token`` and swallow anything it raises.

    Reason: the callback only draws a draft for the owner; a bug in it must not turn a
    good model reply into a failed turn.
    """
    try:
        on_token(value)
    except Exception:
        logger.debug("on_token callback failed", exc_info=True)


async def read_chat_stream(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    timeout: Any,
    on_token: TokenCallback,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Run one streamed attempt and return (content, tool_calls, final chunk).

    ``on_token(None)`` is called first, so a retry tells the caller to drop the text of
    the failed attempt. Only non-empty ``message.content`` deltas are passed on;
    ``message.thinking`` deltas never are.

    Raises:
        httpx.HTTPStatusError, httpx.RequestError: as the non-streaming call does, so
            the caller's retry rules apply unchanged.
        RuntimeError: when Ollama reports an error inside the stream.
    """
    notify(on_token, None)
    parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    final: dict[str, Any] = {}
    async with client.stream("POST", url, json=payload, timeout=timeout) as response:
        if response.is_error:
            # Reason: the retry code reads e.response.text, which a streamed response
            # only has after its body is read.
            await response.aread()
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Failed to decode JSON chat stream line: %s", line[:200])
                continue
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                raise RuntimeError(f"Ollama chat stream error: {chunk['error']}")
            message = chunk.get("message") or {}
            delta = message.get("content") or ""
            if delta:
                if not parts:
                    record_first_token()
                parts.append(delta)
                notify(on_token, delta)
            # Reason: Ollama sends a tool call whole, in whichever chunk it finishes in
            # (not always the last), so calls are collected from every chunk.
            tool_calls.extend(tool_calls_from(message.get("tool_calls")))
            if chunk.get("done"):
                final = chunk
                break
    return "".join(parts), tool_calls, final
