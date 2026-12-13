"""Chat providers beside Ollama (plan item 2.4): build one by name, read its privacy flag.

Nothing here runs unless the owner lists a provider under ``providers:`` and names it
in ``conversation.provider``; with neither, every call still goes to Ollama.
"""

from __future__ import annotations

import ipaddress
import logging
from typing import Any
from urllib.parse import urlsplit

from ..config import WitsV3Config
from ..llm_interface import BaseLLMInterface, OllamaInterface
from ..provider_settings import ProviderSettings
from .anthropic import AnthropicProvider
from .base import ChatProvider, ProviderError
from .openai_compat import OpenAICompatProvider

logger = logging.getLogger(__name__)

__all__ = [
    "AnthropicProvider",
    "ChatProvider",
    "OpenAICompatProvider",
    "ProviderError",
    "build_provider",
    "is_loopback",
    "is_private_safe",
    "resolve_private_safe",
    "session_llm",
]

_TYPES: dict[str, type[ChatProvider]] = {
    "openai_compatible": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
}


def is_loopback(url: str | None) -> bool:
    """True when ``url`` points at this computer (``localhost`` or a loopback address).

    Reason: no DNS lookup. Any other name could resolve anywhere, so it is not local.
    """
    host = (urlsplit(url or "").hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_private_safe(name: str, settings: ProviderSettings) -> bool:
    """Whether local-only data may go to this provider.

    Anthropic: never. OpenAI-compatible: what the owner set, else true only for a
    loopback ``base_url`` (so a LAN server is private-safe only when marked so).
    """
    if settings.type == "anthropic":
        if settings.private_safe:
            logger.warning("providers.%s: private_safe ignored, Anthropic is a cloud service", name)
        return False
    if settings.private_safe is not None:
        if settings.private_safe and not is_loopback(settings.base_url):
            logger.warning("providers.%s is marked private_safe but is not on this computer", name)
        return settings.private_safe
    return is_loopback(settings.base_url)


def build_provider(
    config: WitsV3Config, name: str, embedder: BaseLLMInterface | None = None
) -> ChatProvider:
    """Build the provider listed as ``providers.<name>``.

    Raises:
        ProviderError: no such entry, a bad ``api_key_env``, or an openai_compatible
            entry without ``base_url``.
    """
    settings = config.providers.get(name)
    if settings is None:
        raise ProviderError(f"No provider named '{name}' under providers: in the config.")
    if settings.api_key_env == "":
        raise ProviderError(
            f"providers.{name}.api_key_env must be the name of an environment variable, "
            "not the key itself."
        )
    if settings.type == "openai_compatible" and not settings.base_url:
        raise ProviderError(f"providers.{name} needs a base_url.")
    private_safe = resolve_private_safe(name, settings)
    provider = _TYPES[settings.type](name, settings, config, private_safe, embedder)
    logger.info("Chat provider ready: %r", provider)
    return provider


def session_llm(config: WitsV3Config, default: BaseLLMInterface) -> BaseLLMInterface:
    """The interface for the native loop's session model.

    ``default`` (Ollama) unless ``conversation.provider`` names a listed provider;
    embeddings stay on ``default`` either way.
    """
    name = getattr(config.conversation, "provider", None)
    return build_provider(config, name, embedder=default) if name else default


def is_private_safe(interface: Any) -> bool:
    """True when local-only data may be sent through ``interface`` (for item 2.9).

    A provider carries its own flag; the Ollama interface counts as local; anything
    unknown is not private-safe.
    """
    flag = getattr(interface, "private_safe", None)
    if isinstance(flag, bool):
        return flag
    return isinstance(interface, OllamaInterface)
