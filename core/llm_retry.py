"""When a failed Ollama request must not be sent again (stall fix, December 10, 2026).

Kept apart from core/llm_interface.py, which is already over the file-size rule.
"""

from __future__ import annotations

import httpx


class ReplyTimeoutError(ValueError):
    """Ollama took the request but did not finish the reply within the request timeout.

    Reason: a ValueError, like the "Failed to connect" error the retry code raises, so
    callers that already catch ValueError for a failed model call keep working.
    """


def reply_timed_out(exc: BaseException) -> bool:
    """True when the request reached Ollama and the reply then took too long.

    Reason: only ``ReadTimeout``. ``ConnectTimeout`` and ``PoolTimeout`` are also
    ``httpx.TimeoutException`` but mean the request never reached the model (Ollama not
    up yet), so they keep the retry that connection errors get.
    """
    return isinstance(exc, httpx.ReadTimeout)


def reply_timeout_error(operation_name: str, seconds: float) -> ReplyTimeoutError:
    """The error raised in place of a resend."""
    return ReplyTimeoutError(
        f"{operation_name} did not finish within {seconds:g} seconds "
        "(ollama_settings.request_timeout), so it was stopped and not sent again."
    )
