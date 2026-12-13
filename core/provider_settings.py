"""Settings for one named chat provider (plan item 2.4).

Kept out of core/config.py, which is over the file-size rule, and outside the
core/providers package so the config can import it without importing httpx clients.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ProviderSettings(BaseModel):
    """One entry of the ``providers:`` section. Nothing is listed by default."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["openai_compatible", "anthropic"]
    model: str = Field(min_length=1, description="The model this provider serves")
    base_url: str | None = Field(
        default=None,
        description="openai_compatible: the server's /v1 address (required). "
        "anthropic: unset uses the public API.",
    )
    api_key_env: str | None = Field(
        default=None,
        description="NAME of the environment variable that holds the key; never the key. "
        "Unset sends no key (a local llama-server).",
    )
    private_safe: bool | None = Field(
        default=None,
        description="Whether local-only data may be sent here. Unset: true only for a "
        "loopback base_url. Anthropic is never private-safe.",
    )
    max_tokens: int = Field(default=16000, gt=0, description="Reply cap when the call sets none")
    request_timeout: float = Field(default=120.0, gt=0)
    retry_attempts: int = Field(default=3, ge=1)
    retry_delay: float = Field(default=1.0, ge=0)

    @field_validator("api_key_env")
    @classmethod
    def _env_name_only(cls, value: str | None) -> str | None:
        # Reason: no error is raised here, because a validation error prints the value
        # and the value may be a key pasted into the wrong field. "" is refused when the
        # provider is built (core/providers), with fixed text.
        if value is not None and not _ENV_NAME.fullmatch(value):
            return ""
        return value
