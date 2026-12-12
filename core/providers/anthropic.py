"""Anthropic provider: the Messages API (``/v1/messages``) with tools and SSE streaming.

Plain httpx, no SDK. Reason: the loop needs one request shape and one stream parser,
and the owner's rule is no new dependency for a provider that is off by default.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable
from typing import Any

from ..llm_interface import LLMMessage, LLMResponse
from .base import ChatProvider, ProviderError, parse_arguments

API_VERSION = "2026-10-21"
# stop_reason -> the done_reason the loop reads ("length" is the reply cap).
_DONE_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "stop",
    "max_tokens": "length",
}
_KEPT_TURNS = 64


def _turn_key(content: str, calls: list[tuple[str, Any]]) -> str:
    return json.dumps([content.strip(), calls], sort_keys=True, default=str)


def _usage(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    return {"prompt_eval_count": raw.get("input_tokens"), "eval_count": raw.get("output_tokens")}


class AnthropicProvider(ChatProvider):
    """Claude over the Messages API. Never private-safe: it is a cloud service."""

    DEFAULT_BASE_URL = "https://api.anthropic.com"
    CHAT_PATH = "/v1/messages"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        # Reason: the loop's history keeps only text and calls, but the API wants an
        # assistant tool turn sent back as it was written (thinking blocks and call ids
        # included). The blocks of recent tool turns are kept here and put back.
        self._raw_turns: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    def _auth_headers(self, key: str | None) -> dict[str, str]:
        return {"x-api-key": key or "", "anthropic-version": API_VERSION}

    def _api_key(self) -> str | None:
        if not self.settings.api_key_env:
            raise ProviderError(f"Provider '{self.provider_name}' needs api_key_env.")
        return super()._api_key()

    def _assistant_blocks(self, index: int, m: LLMMessage) -> list[dict[str, Any]]:
        functions = [call.get("function") or {} for call in m.tool_calls or []]
        calls = [(fn.get("name", ""), fn.get("arguments") or {}) for fn in functions]
        kept = self._raw_turns.get(_turn_key(m.content, calls))
        if kept:
            return kept
        blocks: list[dict[str, Any]] = [{"type": "text", "text": m.content}] if m.content else []
        for n, (name, arguments) in enumerate(calls):
            blocks.append(
                {"type": "tool_use", "id": f"toolu_{index}_{n}", "name": name, "input": arguments}
            )
        return blocks

    def _messages(self, messages: list[LLMMessage]) -> tuple[str, list[dict[str, Any]]]:
        """(system text, messages) in the Messages API shape."""
        system: list[str] = []
        out: list[dict[str, Any]] = []
        pending: list[str] = []
        for index, m in enumerate(messages):
            if m.role == "system":
                system.append(m.content)
            elif m.role == "assistant" and m.tool_calls:
                blocks = self._assistant_blocks(index, m)
                pending = [b["id"] for b in blocks if b.get("type") == "tool_use"]
                out.append({"role": "assistant", "content": blocks})
            elif m.role == "tool" and pending:
                result = {
                    "type": "tool_result",
                    "tool_use_id": pending.pop(0),
                    "content": m.content,
                }
                # Reason: every result of one assistant turn goes in a single user message.
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(result)
                else:
                    out.append({"role": "user", "content": [result]})
            elif m.role == "tool":
                out.append({"role": "user", "content": f"Tool result ({m.name}): {m.content}"})
            elif m.content:  # the API refuses an empty text message
                role = "assistant" if m.role == "assistant" else "user"
                out.append({"role": role, "content": m.content})
        return "\n\n".join(s for s in system if s), out

    def _payload(self, messages, tools, temperature, max_tokens, stop=None, json_format=False):
        system, converted = self._messages(messages)
        # Reason: temperature is not sent. API version 2026-10-21 refuses the sampling
        # fields on every model, so the loop's temperature has no place here.
        payload: dict[str, Any] = {
            "model": self.session_model,
            "max_tokens": max_tokens if max_tokens is not None else self.settings.max_tokens,
            "messages": converted,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
                for fn in (tool.get("function") or tool for tool in tools)
            ]
        if stop:
            payload["stop_sequences"] = stop
        return payload

    def _reply(self, blocks: list[dict[str, Any]], stop_reason: str | None) -> LLMResponse:
        if stop_reason == "refusal":
            # Reason: a declined request has no usable answer; the loop's model-call
            # error path must end the turn instead of treating it as a reply.
            raise ProviderError(f"Provider '{self.provider_name}' declined this request.")
        content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        if uses:
            key = _turn_key(content, [(b.get("name", ""), b.get("input") or {}) for b in uses])
            self._raw_turns[key] = blocks
            while len(self._raw_turns) > _KEPT_TURNS:
                self._raw_turns.popitem(last=False)
        return LLMResponse(
            content=content,
            tool_calls=[{"name": b.get("name", ""), "arguments": b.get("input")} for b in uses]
            or None,
            done_reason=_DONE_REASONS.get(stop_reason, stop_reason),
        )

    def _parse(self, data: dict[str, Any]) -> tuple[LLMResponse, dict[str, Any]]:
        blocks = [b for b in data.get("content") or [] if isinstance(b, dict)]
        return self._reply(blocks, data.get("stop_reason")), _usage(data.get("usage"))

    async def _parse_stream(
        self, events: AsyncGenerator[dict[str, Any], None], emit: Callable[[str], None]
    ) -> tuple[LLMResponse, dict[str, Any]]:
        blocks: dict[int, dict[str, Any]] = {}
        partial: dict[int, str] = {}
        usage: dict[str, Any] = {}
        stop_reason = None
        async for event in events:
            kind, index = event.get("type"), event.get("index", 0)
            if kind == "error":
                detail = (event.get("error") or {}).get("type", "error")
                raise ProviderError(f"Provider '{self.provider_name}' stream error: {detail}")
            if kind == "message_start":
                usage.update((event.get("message") or {}).get("usage") or {})
            elif kind == "content_block_start":
                blocks[index] = dict(event.get("content_block") or {})
            elif kind == "content_block_delta" and index in blocks:
                block, delta = blocks[index], event.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta":
                    block["text"] = block.get("text", "") + delta.get("text", "")
                    emit(delta.get("text", ""))
                elif dtype == "input_json_delta":
                    partial[index] = partial.get(index, "") + delta.get("partial_json", "")
                # Reason: thinking is rebuilt so the turn can be sent back whole, but
                # it is never passed to emit.
                elif dtype == "thinking_delta":
                    block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
                elif dtype == "signature_delta":
                    block["signature"] = block.get("signature", "") + delta.get("signature", "")
            elif kind == "message_delta":
                stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
                usage.update(event.get("usage") or {})
        for index, text in partial.items():
            blocks[index]["input"] = parse_arguments(text)
        ordered = [block for _, block in sorted(blocks.items())]
        return self._reply(ordered, stop_reason), _usage(usage)
