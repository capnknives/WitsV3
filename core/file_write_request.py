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

Two narrower rules read the newest message alone (Dec 8 rerun: on golden
``owner-odd-numbers-script`` and ``owner-bugreports-feature`` write_file was the first and
only call on every run, and both messages pass the loose test above):

- A how-to question ("what is the proper way to ...", "how do I ...") is answered in the
  reply, unless the same message also tells WITS to save: "save it", "to a file", a file
  name, or a place in WITS's file area ("in your allowed file area", "in my files").
  "how do I save a file in python" is still only a question.
- A request to change how WITS itself behaves ("code it in that when I say ...") cannot
  be met by write_file, which only writes in the projects folder.

``write_refusal`` gives the one decision per turn; ``unasked_write_reason`` turns it into
the tool reply.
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

WRITE_FOR_A_QUESTION = (
    "'{name}' was not run: the owner asked how to do something and did not ask for a file. "
    "Answer in your reply, with any code in a code block. If a file would help, offer it "
    "and wait for a yes."
)
WRITE_CANNOT_CHANGE_WITS = (
    "'{name}' was not run: it only writes in the projects folder and cannot change WITS "
    "itself. Explain in your reply what the change would take and do not say it is done. "
    "Changing WITS's own code is a job for apply_code_fix, and only when the owner asks "
    "for that fix."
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
# Reason: Gemini Dec 9 audit, checked on 3cadd8f. The loose _FILE_NAME above also matches
# dotted code names, so "write a Node.js function", "a snippet with json.loads" and "How do
# I use asyncio.run in Python?" counted as save requests: the preload told the model to
# save inline code, and the how-to question escaped WRITE_FOR_A_QUESTION. A save request
# needs a name that ends in a real file extension, is not a framework or library name,
# and is not a call ("response.json()").
_FILE_EXTENSIONS = (
    "py|pyw|js|mjs|cjs|ts|tsx|jsx|html|htm|css|md|txt|json|yaml|yml|toml|ini|cfg|conf|"
    "sh|ps1|bat|cmd|sql|csv|tsv|xml|log|rst|ipynb|java|c|h|cpp|hpp|cs|go|rs|rb|php|lua|"
    "swift|kt"
)
_NOT_FILES = (
    r"(?:node|next|vue|react|three|express|nuxt|angular|ember|d3|chart|p5|svelte|deno|bun)"
    r"\.js\b"
    r"|(?:console|math|np|numpy)\.log\b"
    r"|(?:response|res|resp|request|req)\.json\b"
)
_REAL_FILE_NAME = rf"(?<![\w.])(?!{_NOT_FILES})[\w-]+(?:\.[\w-]+)*\.(?:{_FILE_EXTENSIONS})\b(?!\()"
# Reason: _INTENT_RE and _PROJECT_TARGET_RE keep the loose _FILE_NAME on purpose. They feed
# the loose follow-up rule, where refusing a wanted write is the worse mistake ("make
# report.docx" has no verb from _VERBS and passes on the file name alone).
_INTENT_RE = re.compile(rf"\b(?:{_VERBS}|{_NOUNS})\b|{_FILE_NAME}", re.IGNORECASE)

# A how-to question: the message opens (after a greeting) by asking for a way to do it.
_HOW_TO_RE = re.compile(
    r"^\W*(?:(?:hey|hi|hello|ok|okay|so|well|wits|please)[,!.]?\s+)*"
    r"(?:what(?:'s|\s+is|\s+are|\s+would\s+be)\s+(?:the\s+|a\s+|some\s+)?"
    r"(?:\w+\s+){0,2}?ways?\s+(?:to|of|i|you)\b"
    r"|how\s+(?:do|would|can|should|could|does)\s+(?:i|you|we|one|someone|people)\b"
    r"|how\s+to\b)",
    re.IGNORECASE,
)
# The newest message itself tells WITS to save: an imperative, a file, or a file name.
_SAVE_VERB = r"(?:sav(?:e|es|ed|ing)|stor(?:e|es|ed|ing)|export(?:s|ed|ing)?)"
# Reason: run 3 on Dec 8. "Create a python script ... in your allowed file area" names
# WITS's own file area and no file, so it did not count and the script stayed in the reply.
# Only "your" and "my" count: "in a folder" or "in the folder" is what a script reads.
_FILE_AREA = (
    r"(?:in|into|to|inside)\s+(?:your|my)\s+(?:own\s+)?(?:"
    r"(?:allowed\s+)?(?:(?:files?|projects?|work)\s+)?"
    r"(?:files|folders?|director(?:y|ies)|workspace)"
    # A bare "area" is not a place for files ("in your area of expertise").
    r"|(?:allowed\s+(?:\w+\s+)?|(?:files?|projects?|work)\s+)areas?)"
)
_SAVE_REQUEST_RE = re.compile(
    rf"\b{_SAVE_VERB}\s+(?:it|that|this|these|those|them)\b"
    rf"|\b{_SAVE_VERB}\s+(?:the|my|your)\s+(?:script|code|program|game)\b"
    r"|\b(?:and|then|also|please)\s+(?:save|store|export)\b"
    r"|\b(?:to|as|in|into)\s+(?:a|the|my)\s+(?:\w+\s+)?file\b"
    rf"|\b{_FILE_AREA}\b"
    rf"|{_REAL_FILE_NAME}",
    re.IGNORECASE,
)
_IT = r"(?:it|that|this)"
_SELF_CHANGE_RE = re.compile(
    # "code it in that when ...", "build that in." but not "build it in python".
    rf"\b(?:code|build|program|bake|wire)\s+{_IT}\s+in(?=\s*(?:$|[,.!?;:])|\s+(?:that|so|when)\b)"
    r"|\bmake\s+it\s+so\s+(?:that\s+)?(?:when|whenever|every\s+time)\b"
    r"|\b(?:when|whenever|every\s+time|any\s*time)\s+i\s+(?:say|type|tell\s+you)\b"
    rf"|\badd\s+{_IT}\s+to\s+(?:yourself|your\s+(?:own\s+)?(?:code|source|codebase|program))"
    r"|\b(?:change|update|modify|edit|rewrite|patch)\s+your\s+(?:own\s+)?"
    r"(?:source\s+code|code|source|codebase|programming|behaviou?r)\b",
    re.IGNORECASE,
)
# Reason: "add a feature" alone is also how the owner asks for work on a project of
# theirs, so it counts as a change to WITS only when the message names no such target.
_ADD_FEATURE_RE = re.compile(r"\badd\s+(?:a|an|this|that|the)\s+(?:new\s+)?feature\b", re.I)
_PROJECT_TARGET_RE = re.compile(
    r"\b(?:my|the|this|that|our)\s+(?:\w+\s+)?(?:script|app|site|website|page|game|"
    rf"project|program|file|code)\b|{_FILE_NAME}",
    re.IGNORECASE,
)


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


def is_how_to_question(message: str) -> bool:
    """True when ``message`` opens by asking how to do something ("how do I ...")."""
    return bool(_HOW_TO_RE.match((message or "").replace("\u2019", "'")))


def asks_to_save(message: str) -> bool:
    """True when ``message`` itself tells WITS to save.

    That is "save it" or "saves the script", "to a file", a file name, or a place in
    WITS's file area such as "in your allowed file area" or "in my files". A bare "save"
    does not count, so "how do I save a file in python" is not a request.
    """
    return bool(_SAVE_REQUEST_RE.search(message or ""))


def asks_to_change_wits(message: str) -> bool:
    """True when ``message`` asks for a change to how WITS itself behaves or is coded."""
    text = (message or "").replace("\u2019", "'")
    if _SELF_CHANGE_RE.search(text):
        return True
    return bool(_ADD_FEATURE_RE.search(text)) and not _PROJECT_TARGET_RE.search(text)


def write_refusal(message: str, earlier: Iterable[str] = ()) -> str | None:
    """Why a write is refused this turn, as a template with ``{name}``; None when it may run.

    Args:
        message: The owner's newest message, as typed.
        earlier: Earlier messages of the conversation, oldest first, either role.

    Returns:
        ``WRITE_CANNOT_CHANGE_WITS`` for a request to change WITS, ``WRITE_FOR_A_QUESTION``
        for a how-to question with no save request in it, ``WRITE_NOT_ASKED`` when nothing
        recent mentions a file, otherwise None.
    """
    if asks_to_change_wits(message):
        return WRITE_CANNOT_CHANGE_WITS
    if is_how_to_question(message) and not asks_to_save(message):
        return WRITE_FOR_A_QUESTION
    if not file_was_asked_for(message, earlier):
        return WRITE_NOT_ASKED
    return None


def unasked_write_reason(tool_name: str, refusal: str | None) -> str | None:
    """The tool reply for a refused write, or None when ``tool_name`` may run.

    Args:
        tool_name: The tool about to run.
        refusal: This turn's ``write_refusal`` result; None lets every tool run.
    """
    if not refusal or tool_name not in GATED_TOOLS:
        return None
    return refusal.format(name=tool_name)
