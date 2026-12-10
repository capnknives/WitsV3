# c:\\WITS\\WitsV3\\core\\llm_interface.py
import asyncio
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx

# Import AppConfig and relevant settings models from core.config
from .config import OllamaSettings, WitsV3Config
from .llm_retry import reply_timed_out, reply_timeout_error
from .ollama_chat_stream import TokenCallback, read_chat_stream, tool_calls_from
from .turn_metrics import record_first_token, record_llm_call

logger = logging.getLogger(__name__)


# Simple message/response structures used in tests
@dataclass
class LLMMessage:
    role: str
    content: str
    name: str | None = None
    # Reason: an assistant turn's calls, already in Ollama's shape
    # ([{"function": {"name", "arguments": {...}}}]), so replies can follow their calls.
    tool_calls: list[dict[str, Any]] | None = None


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    # Ollama's done_reason for a chat reply: "stop", or "length" when num_predict cut it.
    done_reason: str | None = None


# Define a generic type for the retry function
T = TypeVar("T")


class BaseLLMInterface(ABC):
    def __init__(self, config: WitsV3Config):
        self.config = config

    @abstractmethod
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
        """Generate text from the LLM. format="json" constrains output to valid JSON
        (Ollama structured output). num_ctx overrides the model's runtime context
        window — Ollama otherwise falls back to its own default (commonly 2k-4k
        tokens) regardless of the model's trained context length, which silently
        truncates prompt+completion for long-form generation (e.g. novella
        chapters) unless a caller asks for more room explicitly."""
        pass

    @abstractmethod
    async def stream_text(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream text from the LLM."""
        pass

    @abstractmethod
    async def get_embedding(self, text: str, model: str | None = None) -> list[float]:
        """Get an embedding for the given text."""
        pass


class OllamaInterface(BaseLLMInterface):
    def __init__(self, config: WitsV3Config):
        super().__init__(config)
        self.ollama_settings: OllamaSettings = config.ollama_settings
        # TODO: Consider managing the lifecycle of the client, e.g., closing it on app shutdown.
        self.http_client = httpx.AsyncClient(timeout=self.ollama_settings.request_timeout)
        self.logger = logging.getLogger("WitsV3.OllamaInterface")
        # Reason: /api/show is slow-ish and a model's capabilities do not change at runtime.
        self._thinking_support: dict[str, bool] = {}

    async def _supports_thinking(self, model: str) -> bool:
        """Return whether Ollama lists the "thinking" capability for a model.

        Args:
            model: Model name.

        Returns:
            True only when /api/show lists "thinking"; any failure counts as False.
        """
        if model in self._thinking_support:
            return self._thinking_support[model]
        try:
            response = await self.http_client.post(
                f"{self.ollama_settings.url}/api/show", json={"model": model}
            )
            response.raise_for_status()
            supported = "thinking" in (response.json().get("capabilities") or [])
        except Exception as e:
            self.logger.debug(f"Could not read capabilities for {model}: {e}")
            supported = False
        self._thinking_support[model] = supported
        return supported

    async def _prepare_payload(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
        stream: bool = False,
        format: str | None = None,
        num_ctx: int | None = None,
    ) -> dict[str, Any]:
        effective_model = model or self.ollama_settings.default_model
        options: dict[str, Any] = {
            "temperature": (
                temperature if temperature is not None else self.config.agents.default_temperature
            )
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if stop_sequences is not None:
            options["stop"] = stop_sequences
        # Reason: without num_ctx Ollama loads the model's own (huge) default and spills to CPU.
        options["num_ctx"] = num_ctx if num_ctx is not None else self.ollama_settings.num_ctx

        payload = {"model": effective_model, "prompt": prompt, "stream": stream, "options": options}
        if format is not None:
            payload["format"] = format
        payload["keep_alive"] = self.ollama_settings.keep_alive
        if await self._supports_thinking(effective_model):
            payload["think"] = self.ollama_settings.think
        return payload

    async def _execute_with_retry(
        self,
        operation_name: str,
        func: Callable[..., Awaitable[T]],
        *args,
        resend_after_timeout: bool = False,
        **kwargs,
    ) -> T:
        """Execute a function with retry logic on failure.

        Args:
            operation_name: Name used in log lines and errors.
            func: The request to run.
            resend_after_timeout: False (generation) raises ReplyTimeoutError when the
                reply times out instead of sending the same request again.
        """
        max_attempts = self.ollama_settings.retry_attempts
        base_delay = self.ollama_settings.retry_delay
        use_exponential_backoff = self.ollama_settings.exponential_backoff

        for attempt in range(1, max_attempts + 1):
            try:
                return await func(*args, **kwargs)
            except httpx.HTTPStatusError as e:
                error_msg = f"{operation_name} failed (Attempt {attempt}/{max_attempts}): HTTP {e.response.status_code}"

                # Service unavailable (503) or too many requests (429) - retry
                if e.response.status_code in (429, 503, 502, 504) and attempt < max_attempts:
                    # Get retry delay - use exponential backoff if configured
                    delay = (
                        base_delay * (2 ** (attempt - 1)) if use_exponential_backoff else base_delay
                    )

                    self.logger.warning(f"{error_msg}. Retrying in {delay:.2f} seconds...")
                    await asyncio.sleep(delay)
                    continue

                # Process specific error codes
                if e.response.status_code == 404:
                    self.logger.error(f"{error_msg}. Model not found.")
                    raise ValueError(
                        "Model not found. Check if the model is available in Ollama."
                    ) from e
                elif e.response.status_code == 400:
                    self.logger.error(f"{error_msg}. Bad request: {e.response.text}")
                    raise ValueError(f"Bad request to Ollama API: {e.response.text}") from e
                elif e.response.status_code == 401:
                    self.logger.error(f"{error_msg}. Authentication required.")
                    raise ValueError("Authentication required for Ollama API") from e

                # For other status codes
                self.logger.error(f"{error_msg}. Response: {e.response.text}")
                raise

            except httpx.RequestError as e:
                # Reason: Ollama had the prompt and the model did not stop in time (PC
                # log, December 9: a reply that never ended). The same prompt runs away
                # again, so a resend only doubles the wait.
                if reply_timed_out(e) and not resend_after_timeout:
                    timeout = self.ollama_settings.request_timeout
                    self.logger.error(f"{operation_name} timed out after {timeout}s; not resent.")
                    raise reply_timeout_error(operation_name, timeout) from e
                error_msg = (
                    f"{operation_name} failed (Attempt {attempt}/{max_attempts}): Connection error"
                )

                if attempt < max_attempts:
                    delay = (
                        base_delay * (2 ** (attempt - 1)) if use_exponential_backoff else base_delay
                    )
                    self.logger.warning(f"{error_msg}. Retrying in {delay:.2f} seconds...")
                    await asyncio.sleep(delay)
                    continue

                self.logger.error(
                    f"{error_msg}. Ollama service may be unavailable at {self.ollama_settings.url}."
                )
                raise ValueError(
                    f"Failed to connect to Ollama at {self.ollama_settings.url}. Please ensure Ollama is running."
                ) from e

            except Exception as e:
                self.logger.error(f"{operation_name} failed with unexpected error: {str(e)}")
                raise

        # This should never be reached due to the for loop structure and exception handling
        raise RuntimeError(f"{operation_name} failed after {max_attempts} attempts")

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
        payload = await self._prepare_payload(
            prompt,
            model,
            temperature,
            max_tokens,
            stop_sequences,
            stream=False,
            format=format,
            num_ctx=num_ctx,
        )

        async def _generate() -> str:
            started = time.perf_counter()
            response = await self.http_client.post(
                f"{self.ollama_settings.url}/api/generate",
                json=payload,
            )
            response.raise_for_status()
            response_data = response.json()
            record_llm_call(
                "generate",
                str(payload.get("model", "")),
                (time.perf_counter() - started) * 1000.0,
                response_data,
            )
            return response_data.get("response", "")

        return await self._execute_with_retry("Text generation", _generate)

    async def generate_chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        num_predict: int | None = None,
        on_token: TokenCallback | None = None,
    ) -> LLMResponse:
        """Ollama /api/chat with optional native tool calling.

        Args:
            messages: Conversation messages.
            tools: Optional tool schemas.
            model: Model name (defaults to config).
            temperature: Sampling temperature (defaults to config).
            num_ctx: Context window (defaults to ollama_settings.num_ctx).
            think: Thinking flag (defaults to ollama_settings.think); only sent to models
                that list the "thinking" capability.
            keep_alive: Model residency (defaults to ollama_settings.keep_alive).
            num_predict: Output token cap (thinking tokens count); unset leaves Ollama's
                default, which is no cap. A capped reply has done_reason "length".
            on_token: When set, the reply is streamed: the callback gets None at the
                start of every attempt (drop what was shown), then each content delta.
                Thinking deltas are never passed. Unset keeps the non-streaming request.

        Returns:
            The model reply with any tool calls (the same shape streamed or not).
        """
        effective_model = model or self.ollama_settings.default_model
        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    **({"name": m.name} if m.name else {}),
                    **({"tool_calls": m.tool_calls} if m.tool_calls else {}),
                }
                for m in messages
            ],
            "stream": on_token is not None,
            "options": {
                "temperature": (
                    temperature
                    if temperature is not None
                    else self.config.agents.default_temperature
                ),
                "num_ctx": num_ctx if num_ctx is not None else self.ollama_settings.num_ctx,
            },
            "keep_alive": keep_alive if keep_alive is not None else self.ollama_settings.keep_alive,
        }
        if await self._supports_thinking(effective_model):
            payload["think"] = think if think is not None else self.ollama_settings.think
        if num_predict is not None:
            payload["options"]["num_predict"] = num_predict
        if tools:
            payload["tools"] = tools

        async def _chat() -> LLMResponse:
            started = time.perf_counter()
            response = await self.http_client.post(
                f"{self.ollama_settings.url}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            record_llm_call("chat", effective_model, (time.perf_counter() - started) * 1000.0, data)
            message = data.get("message") or {}
            content = message.get("content", "") or ""
            return LLMResponse(
                content=content,
                tool_calls=tool_calls_from(message.get("tool_calls")) or None,
                done_reason=data.get("done_reason"),
            )

        async def _chat_stream() -> LLMResponse:
            started = time.perf_counter()
            content, tool_calls, final = await read_chat_stream(
                self.http_client,
                f"{self.ollama_settings.url}/api/chat",
                payload,
                self.ollama_settings.request_timeout,
                on_token,
            )
            # Reason: the done chunk carries the eval counts the turn record reads.
            record_llm_call(
                "chat", effective_model, (time.perf_counter() - started) * 1000.0, final
            )
            return LLMResponse(
                content=content, tool_calls=tool_calls or None, done_reason=final.get("done_reason")
            )

        if on_token is not None:
            return await self._execute_with_retry("Chat generation", _chat_stream)
        return await self._execute_with_retry("Chat generation", _chat)

    async def stream_text(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream text from the LLM.

        Args:
            prompt: The prompt to send to the LLM
            model: Optional model name (defaults to config)
            temperature: Optional temperature (defaults to config)
            max_tokens: Optional max tokens (defaults to config)
            stop_sequences: Optional stop sequences

        Yields:
            Text chunks from the LLM
        """
        payload = await self._prepare_payload(
            prompt, model, temperature, max_tokens, stop_sequences, stream=True
        )
        url = f"{self.ollama_settings.url}/api/generate"

        # Initialize counters for retry logic
        attempt = 0
        max_attempts = self.ollama_settings.retry_attempts
        base_delay = self.ollama_settings.retry_delay
        use_exponential_backoff = self.ollama_settings.exponential_backoff

        while attempt < max_attempts:
            attempt += 1
            stream_started = time.perf_counter()
            try:
                # This properly handles streaming in httpx
                async with self.http_client.stream(
                    "POST", url, json=payload, timeout=self.ollama_settings.request_timeout
                ) as response:
                    response.raise_for_status()
                    # Process streaming response line by line
                    async for line in response.aiter_lines():
                        if not line:
                            continue

                        try:
                            chunk = json.loads(line)
                            if "response" in chunk and not chunk.get("done", False):
                                if chunk["response"]:
                                    record_first_token()
                                yield chunk["response"]
                            elif chunk.get("done"):
                                # End of stream
                                record_llm_call(
                                    "generate_stream",
                                    str(payload.get("model", "")),
                                    (time.perf_counter() - stream_started) * 1000.0,
                                    chunk,
                                )
                                break
                        except json.JSONDecodeError:
                            self.logger.warning(f"Failed to decode JSON stream line: {line}")

                # If we reach here, streaming completed successfully
                break

            except httpx.HTTPStatusError as e:
                error_msg = f"Stream generation failed (Attempt {attempt}/{max_attempts}): HTTP {e.response.status_code}"

                # Only retry for certain status codes and if we have attempts left
                if e.response.status_code in (429, 503, 502, 504) and attempt < max_attempts:
                    delay = (
                        base_delay * (2 ** (attempt - 1)) if use_exponential_backoff else base_delay
                    )
                    self.logger.warning(f"{error_msg}. Retrying in {delay:.2f} seconds...")
                    await asyncio.sleep(delay)
                    continue

                # Handle specific error codes
                if e.response.status_code == 404:
                    self.logger.error(f"{error_msg}. Model not found.")
                    yield "\n\nError: Model not found. Please check if the model is available in Ollama.\n"
                elif e.response.status_code == 400:
                    self.logger.error(f"{error_msg}. Bad request: {e.response.text}")
                    yield f"\n\nError: Invalid request to Ollama API: {e.response.text}\n"
                else:
                    self.logger.error(f"{error_msg}. Response: {e.response.text}")
                    yield f"\n\nError: Ollama API error ({e.response.status_code}). Please check logs for details.\n"
                break

            except httpx.RequestError:
                error_msg = (
                    f"Stream generation failed (Attempt {attempt}/{max_attempts}): Connection error"
                )

                if attempt < max_attempts:
                    delay = (
                        base_delay * (2 ** (attempt - 1)) if use_exponential_backoff else base_delay
                    )
                    self.logger.warning(f"{error_msg}. Retrying in {delay:.2f} seconds...")
                    await asyncio.sleep(delay)
                    continue

                self.logger.error(
                    f"{error_msg}. Ollama service may be unavailable at {self.ollama_settings.url}."
                )
                yield f"\n\nError: Failed to connect to Ollama at {self.ollama_settings.url}. Please ensure Ollama is running.\n"
                break

            except Exception as e:
                self.logger.error(f"Stream generation failed with unexpected error: {str(e)}")
                yield "\n\nError: An unexpected error occurred. Please check logs for details.\n"
                break

    async def get_embedding(self, text: str, model: str | None = None) -> list[float]:
        from core.memory_embedding import prepare_text_for_embedding

        safe_text = prepare_text_for_embedding(text or "", self.config)
        effective_model = model or self.ollama_settings.embedding_model
        payload: dict[str, Any] = {
            "model": effective_model,
            "prompt": safe_text,
            "keep_alive": self.ollama_settings.keep_alive,
        }
        if self.ollama_settings.embedding_on_cpu:
            payload["options"] = {"num_gpu": 0}

        async def _get_embedding() -> list[float]:
            response = await self.http_client.post(
                f"{self.ollama_settings.url}/api/embeddings",
                json=payload,
            )
            response.raise_for_status()
            embedding = response.json().get("embedding", [])

            # Check if the embedding is not empty
            if not embedding:
                self.logger.warning("Received empty embedding from Ollama API")

            return embedding

        # Reason: an embedding has no reply that can run away; a slow one is a cold model
        # load, which a second try gets past, so it keeps the resend.
        return await self._execute_with_retry(
            "Embedding generation", _get_embedding, resend_after_timeout=True
        )

    async def is_service_available(self) -> bool:
        """Check if the Ollama service is available."""
        try:
            response = await self.http_client.get(
                f"{self.ollama_settings.url}/api/tags",
                timeout=5.0,  # Short timeout for availability check
            )
            response.raise_for_status()
            return True
        except Exception as e:
            self.logger.warning(f"Ollama service check failed: {str(e)}")
            return False

    async def shutdown(self) -> None:
        """Close the HTTP client."""
        if self.http_client:
            await self.http_client.aclose()
            self.logger.info("Ollama interface HTTP client closed")


class LLMInterface(OllamaInterface):
    """Backward compatible alias used in some modules."""

    async def generate_response(self, messages: list[LLMMessage]) -> LLMResponse:
        prompt = "\n".join(m.content for m in messages)
        text = await self.generate_text(prompt)
        return LLMResponse(content=text)


def get_llm_interface(config: WitsV3Config) -> BaseLLMInterface:
    if config.llm_interface.default_provider == "adaptive":
        # Reason: adaptive_llm_interface routes to on-disk "modules" that do not
        # exist in the revival stack; model_router + Ollama is the supported path.
        import logging

        logging.getLogger("WitsV3.LLMInterface").warning(
            "llm_interface.default_provider 'adaptive' is deprecated and ignored — "
            "using Ollama. See docs/archive/adaptive_llm/README.md and "
            "core/model_router.py for smart routing."
        )
        return OllamaInterface(config)
    elif config.llm_interface.default_provider == "ollama":
        return OllamaInterface(config)
    # Example for future extension:
    # elif config.llm_interface.default_provider == "openai":
    #     return OpenAIInterface(config) # To be implemented
    else:
        raise ValueError(f"Unsupported LLM provider: {config.llm_interface.default_provider}")


# Example usage (for testing this file directly)
if __name__ == "__main__":
    import asyncio

    from .config import WitsV3Config  # Relative import for testing

    async def main_test():
        # Construct the path to config.yaml relative to this script's location
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root_dir = os.path.dirname(current_script_dir)  # Moves from core to WitsV3
        config_file_path = os.path.join(project_root_dir, "config.yaml")

        print(f"Attempting to load configuration from: {config_file_path}")
        app_config = WitsV3Config.from_yaml(config_file_path)

        if not app_config:
            print("Failed to load configuration. Exiting test.")
            return

        print("Configuration loaded. Initializing LLM interface...")
        try:
            llm_interface = get_llm_interface(app_config)
        except Exception as e:
            print(f"Error initializing LLM interface: {e}")
            return

        print(f"Using Ollama URL: {app_config.ollama_settings.url}")
        print(f"Default model for generation: {app_config.ollama_settings.default_model}")
        print(f"Embedding model: {app_config.ollama_settings.embedding_model}")

        try:
            # Check if service is available
            if isinstance(llm_interface, OllamaInterface):
                available = await llm_interface.is_service_available()
                if not available:
                    print("\n⚠️ WARNING: Ollama service appears to be unavailable.")
                    print(f"Please ensure Ollama is running at {app_config.ollama_settings.url}\n")

            # Test non-streaming generation
            print("\n--- Non-Streaming Generation Test ---")
            response = await llm_interface.generate_text(
                prompt="Why is the sky blue? Explain briefly.",
                model=app_config.ollama_settings.default_model,  # Explicitly pass model for clarity
            )
            print(f"Full Response:\n{response}")

            # Test streaming generation
            print("\n--- Streaming Generation Test ---")
            print("Streamed Response:")
            async for chunk in llm_interface.stream_text(
                prompt="Tell me a very short story about a curious robot.",
                model=app_config.ollama_settings.default_model,
            ):
                print(chunk, end="", flush=True)
            print("\n--- End of Stream ---")

            # Test embedding generation
            print("\n--- Embedding Generation Test ---")
            embedding = await llm_interface.get_embedding(
                text="Hello WitsV3!", model=app_config.ollama_settings.embedding_model
            )
            if embedding:
                print(f"Generated embedding with {len(embedding)} dimensions.")
                print(f"First 5 dimensions: {embedding[:5]}")
            else:
                print("Failed to generate embedding or embedding was empty.")

        except ValueError as e:
            print(f"\n⚠️ {e}")
        except httpx.RequestError:
            print(
                f"\n⚠️ Connection Error: Could not connect to Ollama at {app_config.ollama_settings.url}."
            )
            print("Please ensure Ollama is running and accessible.")
        except Exception as e:
            print(f"\n⚠️ An unexpected error occurred during LLM interface tests: {e}")
        finally:
            # Cleanup
            if isinstance(llm_interface, OllamaInterface):
                await llm_interface.shutdown()

    asyncio.run(main_test())
