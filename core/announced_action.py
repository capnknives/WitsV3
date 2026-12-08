"""Did a reply only promise to look? (the announce-then-stop nudge)

Pure logic, no I/O. On held-out ``heldout-22`` the resident 8B model replied "I'll look
through my source files... Let me check my code now." and the turn ended with no tool
call. So code decides: when no tool has run this turn and the reply ends on such a
promise, the native loop sends it back once (agents/orchestrator_synthesis.py).

The test is deliberately narrow, because sending back a real answer costs a model round
and may lose the answer. Only a short reply with no code block counts, the promise must
be in its last sentence, and an offer that waits for the owner ("want me to look?") is
an answer.
"""

from __future__ import annotations

import re

# Sent back to the model once when its whole reply is a promise to look and no tool ran.
ANNOUNCED_NOT_DONE = (
    "You said you would look, but you made no tool call. Call the tool now, or give " "your answer."
)
ANNOUNCE_MAX_CHARS = 400

_PROMISE_RE = re.compile(
    r"\b(?:let\s+me|i'll|i\s+will|i'm\s+going\s+to|i\s+am\s+going\s+to)\s+"
    r"(?:just\s+|now\s+|first\s+|quickly\s+|go\s+(?:and\s+)?|take\s+a\s+)*"
    r"(?:check|look|read|search|open|inspect|examine|review|scan|browse|explore|find|fetch)\b",
    re.IGNORECASE,
)
_OFFER_RE = re.compile(
    r"\b(?:if\s+you|would\s+you|do\s+you\s+want|want\s+me|let\s+me\s+know|shall\s+i)\b",
    re.IGNORECASE,
)
# Reason: a colon ends a sentence here, so "Let me check: 2 + 2 is 4." closes on the answer.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?:])\s+|\n+")


def announces_without_doing(answer: str) -> bool:
    """True when ``answer`` is a short reply whose last sentence promises to look.

    Args:
        answer: The model's final text for the turn.

    Returns:
        True for "I'll look through my source files. Let me check my code now."; False
        for a long reply, one with a code block, a question, an offer, or an answer
        that only says "let me check" on the way.
    """
    text = (answer or "").strip().replace("\u2019", "'")
    if not text or len(text) > ANNOUNCE_MAX_CHARS or "```" in text or text.endswith("?"):
        return False
    closing = [part for part in _SENTENCE_END_RE.split(text) if part.strip()][-1]
    return bool(_PROMISE_RE.search(closing)) and not _OFFER_RE.search(closing)
