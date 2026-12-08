"""Does the owner's message ask for a long piece of writing? (WP C5a, over-triggering fix)

Pure logic, no I/O. The native loop offers ``write_long_text`` only on turns where this
returns True, because on the resident 8B model no tool description or system prompt
wording stopped it from calling the tool for plain chat requests such as "yes please do
that" or "make these instructions much more in depth" (draft PR #82, measured on the PC).
Code decides when the tool is visible; the model only decides how to call it.

A message asks for a long piece when either:

1. it names a length of at least ``min_words`` words (``"4500 word story"``,
   ``"a 1,500-word guide"``, ``"2k words"``, ``"two thousand words"``, ``"three pages"``),
   and the number is not an upper bound (``"in under 1000 words"``); or
2. it asks for a long-form piece (story, guide, article, report, essay, chapter and so on)
   to be saved (``"write a guide to ball pythons and save it so I can read it later"``).

Anything else is answered in the chat, at the length asked for.
"""

from __future__ import annotations

import re

DEFAULT_MIN_WORDS = 600
WORDS_PER_PAGE = 300

_SMALL = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
}
_SCALE = {"hundred": 100, "thousand": 1000}
_NUMBER_WORDS = "|".join(sorted(set(_SMALL) | set(_SCALE), key=len, reverse=True))

# Reason: "4,500" and "4.500" are thousands, "1.5k" is 1,500; the separator form must be
# tried first so "4,500" is not read as 4.
_DIGITS = r"(?P<num>\d{1,3}(?:[,.]\d{3})+|\d+(?:\.\d+)?)\s*(?P<k>k\b)?"
_SPELLED = rf"(?P<spelled>(?:(?:{_NUMBER_WORDS})[\s-]+){{1,3}})"
_UNIT = r"[\s-]*(?P<unit>words?|pages?)\b"
_LENGTH_RE = re.compile(rf"(?:\b{_DIGITS}|\b{_SPELLED}){_UNIT}", re.IGNORECASE)
# Reason: a cap is a request for something short ("explain it in under 1000 words").
_UPPER_BOUND_RE = re.compile(
    r"\b(?:under|below|less than|fewer than|no more than|not more than|at most|max(?:imum)?|"
    r"up to|within|shorter than)\s*$",
    re.IGNORECASE,
)
_UPPER_BOUND_AFTER_RE = re.compile(
    r"^[\s,(]*(?:or (?:less|fewer|under|below)|max(?:imum)?\b|at most|tops\b)", re.IGNORECASE
)
_FORMS = (
    r"stor(?:y|ies)|guide|article|report|essay|chapter|novel(?:la)?|manual|tutorial|"
    r"handbook|paper|write-?up|screenplay"
)
_FORM_RE = re.compile(rf"\b(?:{_FORMS})\b", re.IGNORECASE)
_SAVE_RE = re.compile(
    r"\b(?:save|store)\b[^.?!]{0,40}?\b(?:it|this|that|them|to|in|into|as|so)\b"
    r"|\b(?:to|in|into|as) (?:a |an |my |the )?(?:file|document|doc|\.md|\.txt)\b"
    r"|\bread (?:it|this) later\b",
    re.IGNORECASE,
)


def _spelled_value(text: str) -> int | None:
    """Value of up to three number words ("two thousand", "a hundred"), or None."""
    total, current = 0, 0
    for word in re.split(r"[\s-]+", text.strip().lower()):
        if not word:
            continue
        if word in _SMALL:
            current += _SMALL[word]
        elif word in _SCALE:
            current = max(current, 1) * _SCALE[word]
            if word == "thousand":
                total, current = total + current, 0
        else:
            return None
    value = total + current
    return value or None


def _digit_value(num: str, thousands: bool) -> float | None:
    """Value of a digit string such as "4,500", "4.500", "1.5" (with k) or "800"."""
    if re.fullmatch(r"\d{1,3}(?:[,.]\d{3})+", num):
        value = float(re.sub(r"[,.]", "", num))
    else:
        try:
            value = float(num)
        except ValueError:
            return None
    return value * (1000 if thousands else 1)


def requested_words(message: str) -> int:
    """The longest length the message asks for, in words; 0 when it names none.

    Pages count as ``WORDS_PER_PAGE`` words each. A number after an upper-bound phrase
    ("under", "no more than", ...) is a cap, not a request, so it is ignored.
    """
    best = 0
    for match in _LENGTH_RE.finditer(message or ""):
        before, after = message[: match.start()], message[match.end() :]
        if _UPPER_BOUND_RE.search(before) or _UPPER_BOUND_AFTER_RE.search(after):
            continue
        if match.group("num"):
            value = _digit_value(match.group("num"), bool(match.group("k")))
        else:
            value = _spelled_value(match.group("spelled"))
        if not value:
            continue
        if match.group("unit").lower().startswith("page"):
            value *= WORDS_PER_PAGE
        best = max(best, round(value))
    return best


def asks_for_long_text(message: str, min_words: int = DEFAULT_MIN_WORDS) -> bool:
    """True when the owner's message asks for a long piece of writing.

    Args:
        message: The owner's newest message, as typed (no context block).
        min_words: Shortest named length that counts as long.

    Returns:
        True when the message names a length of at least ``min_words`` words, or asks
        for a long-form piece (story, guide, article, ...) to be saved.
    """
    text = message or ""
    if requested_words(text) >= min_words:
        return True
    return bool(_FORM_RE.search(text) and _SAVE_RE.search(text))
