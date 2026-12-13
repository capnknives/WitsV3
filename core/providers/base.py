"""Shared part of the chat providers that sit beside OllamaInterface (plan item 2.4).

A provider is a ``BaseLLMInterface`` with the ``generate_chat`` the native loop calls:
same arguments it uses, same ``LLMResponse`` back. Subclasses only translate the
request and the reply.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncGenerator, Callable
from typing import Any

import httpx

from ..config import WitsV3Config
from ..llm_interface import BaseLLMInterface, LLMMessage, LLMResponse
from ..llm_retry import ReplyTimeoutError, reply_timed_out
from ..ollama_chat_stream import TokenCallback, notify
from ..provider_settings import ProviderSettings
from ..turn_metrics import record_first_token, record_llm_call

# 529 is Anthropic's "overloaded".
RETRY_STATUS = frozenset({429, 502, 503, 504, 529})
_ERROR_BODY_CHARS = 300
_DONE = object()


class ProviderError(ValueError):
    """A provider call failed. A ValueError, like the Ollama interface's own errors."""


def parse_arguments(raw: Any) -> Any:
    """Tool arguments as an object; text that is not JSON is returned for the guard to refuse."""
    if not isinstance(raw, str):
        return raw if raw is not None else {}
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return raw


async def sse_events(response: httpx.Response) -> AsyncGenerator[dict[str, Any], None]:
    """The JSON objects of a server-sent event stream; ``[DONE]`` and other lines are skipped."""
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:].strip())
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


class ChatProvider(BaseLLMInterface):
    """Base for a chat provider reached over HTTP."""

    DEFAULT_BASE_URL = ""
    CHAT_PATH = ""

    def __init__(
        self,
        name: str,
        settings: ProviderSettings,
        config: WitsV3Config,
        private_safe: bool,
        embedder: BaseLLMInterface | None = None,
    ):
        super().__init__(config)
        self.provider_name = name
        self.settings = settings
        # Read by item 2.9 (data tiers): may local-only data be sent to this provider.
        self.private_safe = private_safe
        # The native loop names this model in its prompt and errors (it serves no other).
        self.session_model = settings.model
        self.base_url = (settings.base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self._embedder = embedder
        self.http_client = httpx.AsyncClient(timeout=settings.request_timeout)

    def __repr__(self) -> str:
        # Reason: the key is never held on the instance, so it cannot appear here.
        return (
            f"{type(self).__name__}(name={self.provider_name!r}, model={self.session_model!r}, "
            f"base_url={self.base_url!r}, private_safe={self.private_safe})"
        )

    @property
    def local_interface(self) -> BaseLLMInterface | None:
        """The Ollama interface beside this provider; item 2.9 sends local-only turns to it."""
        return self._embedder

    # --- for subclasses -------------------------------------------------------------

    def _auth_headers(self, key: str | None) -> dict[str, str]:
        raise NotImplementedError

    def _payload(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float | None,
        max_tokens: int | None,
        stop: list[str] | None = None,
        json_format: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _parse(self, data: dict[str, Any]) -> tuple[LLMResponse, dict[str, Any]]:
        """(reply, usage) from a whole response body."""
        raise NotImplementedError

    async def _parse_stream(
        self, events: AsyncGenerator[dict[str, Any], None], emit: Callable[[str], None]
    ) -> tuple[LLMResponse, dict[str, Any]]:
        """(reply, usage) from a stream; ``emit`` gets each answer-text delta."""
        raise NotImplementedError

    # --- the request ----------------------------------------------------------------

    def _api_key(self) -> str | None:
        """The key, read from the environment for each request and never stored."""
        env = self.settings.api_key_env
        if not env:
            return None
        key = os.environ.get(env, "").strip()
        if not key:
            raise ProviderError(
                f"Provider '{self.provider_name}' needs the environment variable {env}, "
                "which is not set."
            )
        return key

    def _status_error(self, exc: httpx.HTTPStatusError, key: str | None) -> ProviderError:
        status = exc.response.status_code
        who = f"Provider '{self.provider_name}'"
        if status in (401, 403):
            env = self.settings.api_key_env or "api_key_env (not configured)"
            return ProviderError(f"{who} refused the key (HTTP {status}); check {env}.")
        body = exc.response.text[:_ERROR_BODY_CHARS]
        if key:
            body = body.replace(key, "***")  # Reason: some servers echo the request.
        return ProviderError(f"{who} returned HTTP {status} for {self.session_model}: {body}")

    async def _attempt(
        self, payload: dict[str, Any], headers: dict[str, str], on_token: TokenCallback | None
    ) -> tuple[LLMResponse, dict[str, Any]]:
        url = f"{self.base_url}{self.CHAT_PATH}"
        if on_token is None:
            response = await self.http_client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return self._parse(response.json())

        def emit(delta: str) -> None:
            if delta:
                record_first_token()
                notify(on_token, delta)

        # Reason: as read_chat_stream does, so a retry drops the failed attempt's text.
        notify(on_token, None)
        body = {**payload, "stream": True}
        async with self.http_client.stream("POST", url, json=body, headers=headers) as response:
            if response.is_error:
                await response.aread()
            response.raise_for_status()
            return await self._parse_stream(sse_events(response), emit)

    async def _send(self, payload: dict[str, Any], on_token: TokenCallback | None) -> LLMResponse:
        """One model call under the retry rules of the Ollama interface.

        Reason: a reply that timed out (core/llm_retry.py) is never sent again; rate
        limits, overload and connection errors are.
        """
        key = self._api_key()
        headers = {"content-type": "application/json", **self._auth_headers(key)}
        attempts = self.settings.retry_attempts
        for attempt in range(1, attempts + 1):
            started = time.perf_counter()
            try:
                reply, usage = await self._attempt(payload, headers, on_token)
            except httpx.HTTPStatusError as e:
                if e.response.status_code in RETRY_STATUS and attempt < attempts:
                    await asyncio.sleep(self.settings.retry_delay * 2 ** (attempt - 1))
                    continue
                raise self._status_error(e, key) from e
            except httpx.RequestError as e:
                if reply_timed_out(e):
                    raise ReplyTimeoutError(
                        f"Provider '{self.provider_name}' did not finish the reply within "
                        f"{self.settings.request_timeout:g} seconds, so it was stopped and "
                        "not sent again."
                    ) from e
                if attempt < attempts:
                    await asyncio.sleep(self.settings.retry_delay * 2 ** (attempt - 1))
                    continue
                raise ProviderError(
                    f"Could not reach provider '{self.provider_name}' at {self.base_url}."
                ) from e
            record_llm_call(
                "chat", self.session_model, (time.perf_counter() - started) * 1000.0, usage
            )
            return reply
        raise ProviderError(f"Provider '{self.provider_name}' failed after {attempts} attempts")

    # --- the interface the agents use -------------------------------------------------

    async def generate_chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        on_token: TokenCallback | None = None,
    ) -> LLMResponse:
        """One chat round, with tools; the arguments are the ones the native loop sends.

        Args:
            messages: Conversation in the loop's shape (tool calls in Ollama's shape).
            tools: Tool schemas in the loop's (OpenAI function) shape.
            model: Ignored. Reason: callers pass an Ollama model name; a provider serves
                the one model it was configured with.
            temperature: Sampling temperature, where the provider accepts one.
            num_predict: The reply cap, sent as the provider's ``max_tokens``; a reply
                that reached it has ``done_reason`` "length".
            on_token: Streams the reply, as ``OllamaInterface.generate_chat`` does.
        """
        payload = self._payload(messages, tools, temperature, num_predict)
        return await self._send(payload, on_token)

    async def generate_text(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
        format: str | None = None,
        num_ctx: int | None = None,
    ) -> str:
        payload = self._payload(
            [LLMMessage(role="user", content=prompt)],
            None,
            temperature,
            max_tokens,
            stop_sequences,
            format == "json",
        )
        return (await self._send(payload, None)).content

    async def stream_text(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
    ) -> AsyncGenerator[str, None]:
        payload = self._payload(
            [LLMMessage(role="user", content=prompt)], None, temperature, max_tokens, stop_sequences
        )
        queue: asyncio.Queue = asyncio.Queue()
        task = asyncio.ensure_future(self._send(payload, queue.put_nowait))
        task.add_done_callback(lambda _: queue.put_nowait(_DONE))
        try:
            while (item := await queue.get()) is not _DONE:
                if item:
                    yield item
            task.result()
        finally:
            if not task.done():
                task.cancel()

    async def get_embedding(self, text: str, model: str | None = None) -> list[float]:
        # Reason: embeddings stay on Ollama; stored vectors must all come from one model.
        if self._embedder is None:
            raise ProviderError(f"Provider '{self.provider_name}' has no embedding model.")
        return await self._embedder.get_embedding(text, model)

    async def shutdown(self) -> None:
        await self.http_client.aclose()
