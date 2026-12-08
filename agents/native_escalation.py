"""Thinking escalation for one native-loop turn (C6, first step).

A turn starts with thinking at the configured default. It is turned on for the rest of
the turn after a set number of failed tool rounds, or from the first round when the
message starts with ``/think``. The heavy provider step of C6 is not built here.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

from core.config import ThinkEscalationSettings

THINK_COMMAND = "/think"
# Reason: the command must be a whole word, so "/thinking about it" stays a plain message.
_COMMAND_RE = re.compile(r"^\s*/think(?:\s+|$)", re.IGNORECASE)
_COUNT_WORDS = {1: "A tool round", 2: "Two tool rounds", 3: "Three tool rounds"}


def split_think_command(message: str) -> tuple[bool, str]:
    """Report whether ``message`` starts with ``/think`` and return it without the prefix.

    Args:
        message: The owner's message as typed.

    Returns:
        (command found, text for the model). A message that is only the command is
        returned as typed, so the model is never sent an empty message.
    """
    match = _COMMAND_RE.match(message or "")
    if not match:
        return False, message
    rest = message[match.end() :]
    return True, rest if rest.strip() else message


def accepts_think(chat_fn: Any) -> bool:
    """Report whether a chat function can be called with a ``think`` argument.

    Reason: the loop takes whatever ``generate_chat`` the LLM interface has; one written
    without ``think`` would raise on the escalated call and end the turn with an error.
    """
    try:
        parameters = inspect.signature(chat_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "think" or p.kind is p.VAR_KEYWORD for p in parameters)


class ThinkEscalation:
    """Decides when a turn's model calls carry ``think=True``.

    A failed round is one where the model made at least one tool call and none of them
    ran successfully. The loop reports only rounds that had a tool call.
    """

    def __init__(self, enabled: bool = True, after_failed_rounds: int = 2, active: bool = False):
        self._enabled = enabled
        self._after = after_failed_rounds
        self._active = enabled and active
        self._failed_rounds = 0

    @classmethod
    def from_message(
        cls, message: str, settings: ThinkEscalationSettings, supported: bool = True
    ) -> tuple[ThinkEscalation, str]:
        """Build the turn's policy and the message text the model should see.

        Args:
            message: The owner's message as typed.
            settings: ``conversation.think_escalation``.
            supported: False when the model call cannot take ``think`` (see
                ``accepts_think``); the turn then runs as if escalation were disabled.

        Returns:
            (policy, message). With escalation enabled a leading ``/think`` is removed
            and thinking starts on; when disabled the message is returned untouched.
        """
        if not (settings.enabled and supported):
            return cls(enabled=False, after_failed_rounds=settings.after_failed_rounds), message
        commanded, cleaned = split_think_command(message)
        return cls(True, settings.after_failed_rounds, active=commanded), cleaned

    @property
    def active(self) -> bool:
        """True once thinking is on for the rest of the turn."""
        return self._active

    @property
    def failed_rounds(self) -> int:
        """Failed tool rounds counted so far this turn."""
        return self._failed_rounds

    @property
    def notice(self) -> str:
        """The owner-visible line for the moment thinking switches on."""
        count = _COUNT_WORDS.get(self._after, f"{self._after} tool rounds")
        return f"{count} failed, so I'm thinking this through more carefully."

    def note_round(self, any_success: bool) -> bool:
        """Close a round in which the model made at least one tool call.

        Args:
            any_success: Whether any call in the round ran successfully.

        Returns:
            True only on the round that turns thinking on, so the caller can tell the
            owner once.
        """
        if any_success:
            return False
        self._failed_rounds += 1
        if not self._enabled or self._active or self._failed_rounds < self._after:
            return False
        self._active = True
        return True
