"""OpenAI-compatible chat provider: ``/chat/completions`` with tools and SSE streaming.

Covers a local ``llama-server`` and the free cloud tiers that speak the same API.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from typing import Any

from ..llm_interface import LLMMessage, LLMResponse
from .base import ChatProvider, ProviderError, parse_arguments

# finish_reason -> the done_reason the loop reads ("length" is the reply cap).
_DONE_REASONS = {"stop": "stop", "tool_calls": "stop", "function_call": "stop", "length": "length"}


def _usage(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    return {
        "prompt_eval_count": raw.get("prompt_tokens"),
        "eval_count": raw.get("completion_tokens"),
    }


def _calls(raw_calls: Any) -> list[dict[str, Any]] | None:
    calls = []
    for call in raw_calls or []:
        fn = call.get("function") or {}
        calls.append(
            {"name": fn.get("name") or "", "arguments": parse_arguments(fn.get("arguments"))}
        )
    return calls or None


class OpenAICompatProvider(ChatProvider):
    """Any server with OpenAI's chat completions API; ``base_url`` includes ``/v1``."""

    CHAT_PATH = "/chat/completions"

    def _auth_headers(self, key: str | None) -> dict[str, str]:
        return {"authorization": f"Bearer {key}"} if key else {}

    def _messages(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        pending: list[str] = []
        for index, m in enumerate(messages):
            if m.role == "assistant" and m.tool_calls:
                # Reason: the loop's history carries no call ids, and this API pairs a
                # tool reply to its call by id, so ids are made from the position.
                calls = []
                for n, call in enumerate(m.tool_calls):
                    fn = call.get("function") or {}
                    arguments = json.dumps(fn.get("arguments") or {})
                    calls.append(
                        {
                            "id": f"call_{index}_{n}",
                            "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": arguments},
                        }
                    )
                pending = [c["id"] for c in calls]
                out.append({"role": "assistant", "content": m.content or None, "tool_calls": calls})
            elif m.role == "tool" and pending:
                out.append({"role": "tool", "tool_call_id": pending.pop(0), "content": m.content})
            elif m.role == "tool":
                out.append({"role": "user", "content": f"Tool result ({m.name}): {m.content}"})
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def _payload(self, messages, tools, temperature, max_tokens, stop=None, json_format=False):
        payload: dict[str, Any] = {
            "model": self.session_model,
            "messages": self._messages(messages),
            "temperature": (
                temperature if temperature is not None else self.config.agents.default_temperature
            ),
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        if stop:
            payload["stop"] = stop
        if json_format:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _parse(self, data: dict[str, Any]) -> tuple[LLMResponse, dict[str, Any]]:
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason")
        reply = LLMResponse(
            content=message.get("content") or "",
            tool_calls=_calls(message.get("tool_calls")),
            done_reason=_DONE_REASONS.get(finish, finish),
        )
        return reply, _usage(data.get("usage"))

    async def _parse_stream(
        self, events: AsyncGenerator[dict[str, Any], None], emit: Callable[[str], None]
    ) -> tuple[LLMResponse, dict[str, Any]]:
        parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        finish, usage = None, None
        async for event in events:
            if event.get("error"):
                raise ProviderError(f"Provider '{self.provider_name}' stream error")
            usage = event.get("usage") or usage
            choice = (event.get("choices") or [{}])[0]
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            # Reason: only "content" is the answer; reasoning deltas are never shown.
            text = delta.get("content") or ""
            if text:
                parts.append(text)
                emit(text)
            # A call arrives in pieces keyed by index: the name once, the arguments as text.
            for piece in delta.get("tool_calls") or []:
                call = calls.setdefault(piece.get("index", 0), {"name": "", "arguments": ""})
                fn = piece.get("function") or {}
                call["name"] += fn.get("name") or ""
                call["arguments"] += fn.get("arguments") or ""
        tool_calls = [
            {"name": c["name"], "arguments": parse_arguments(c["arguments"])}
            for _, c in sorted(calls.items())
        ]
        reply = LLMResponse(
            content="".join(parts),
            tool_calls=tool_calls or None,
            done_reason=_DONE_REASONS.get(finish, finish),
        )
        return reply, _usage(usage)
