"""Has the owner asked for a file? (the write_file side of the C5a over-triggering fix)

Pure logic, no I/O. On the resident 8B model no prompt or description wording stopped
``write_file`` being called for a plain chat follow-up: golden ``followup-yes-do-it`` is
"yes please do that" after an offer to group a packing list, and the model saved a file
nobody asked for on every run. So code decides: the native loop refuses ``write_file``
on a turn where nothing in the recent conversation mentions saving or making anything.

The test is deliberately loose, because refusing a write the owner wanted is worse than
letting an unasked one through. The gate is off as soon as the newest message, or any
of the few messages before it, holds one word that could be about a file: a verb such as
save, write, create or export, a noun such as file, script, page or notes, or a file name
with an extension. So "yes" after "Want me to save that as starter.md?" still writes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Tools the gate refuses when nothing was asked for.
GATED_TOOLS = frozenset({"write_file"})
# Earlier messages read with the newest one: the offer being answered and the turn before.
RECENT_MESSAGES = 4

WRITE_NOT_ASKED = (
    "'{name}' was not run: the owner has not asked for a file in this conversation. Give "
    "the answer in your reply. If a file would help, offer it and wait for a yes."
)

_VERBS = (
    r"sav(?:e|es|ed|ing)|stor(?:e|es|ed|ing)|export\w*|writ(?:e|es|ing|ten)|wrote|"
    r"creat(?:e|es|ed|ing)|buil[dt]\w*|generat\w+|cod(?:e|es|ed|ing)|program\w*|"
    r"append\w*|updat\w+|edit\w*|renam\w+|cop(?:y|ies|ied|ying)|record\w*|"
    r"log(?:s|ged|ging)?|download\w*|jot\w*|draft\w*"
)
_NOUNS = (
    r"files?|scripts?|(?:web)?sites?|(?:web)?pages?|projects?|folders?|director(?:y|ies)|"
    r"documents?|docs?|notes?|apps?|games?|backups?|html|css|json|csv|markdown|python|"
    r"bash|javascript"
)
_FILE_NAME = r"[\w-]+\.[a-z][a-z0-9]{0,4}\b"
_INTENT_RE = re.compile(rf"\b(?:{_VERBS}|{_NOUNS})\b|{_FILE_NAME}", re.IGNORECASE)


def mentions_a_file(text: str) -> bool:
    """True when ``text`` holds a word that could be about saving or making a file."""
    return bool(_INTENT_RE.search(text or ""))


def file_was_asked_for(message: str, earlier: Iterable[str] = ()) -> bool:
    """True unless nothing in the newest message or the ones before it is about a file.

    Args:
        message: The owner's newest message, as typed.
        earlier: Earlier messages of the conversation, oldest first, either role; only
            the last ``RECENT_MESSAGES`` are read.

    Returns:
        False only when neither ``message`` nor any recent earlier message mentions a
        file, so a write this turn cannot be something the owner asked for.
    """
    recent = [text for text in earlier if isinstance(text, str)][-RECENT_MESSAGES:]
    return any(mentions_a_file(text) for text in (message, *recent))


def unasked_write_reason(tool_name: str, asked: bool) -> str | None:
    """The tool reply for a refused write, or None when ``tool_name`` may run."""
    if asked or tool_name not in GATED_TOOLS:
        return None
    return WRITE_NOT_ASKED.format(name=tool_name)
