"""Repeated phrases in generated prose (C5a writing quality).

Pure, no I/O. Used two ways: ``write_long_text`` tells the next section which phrases
the piece already leans on, and the golden runner measures how repetitive a written file
is (``written_max_repeat``), so "the text is repetitive" becomes a number.
"""

from __future__ import annotations

import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9']+")
# Reason: phrases made only of these words ("and then he said that") are how English
# works, not a writer's tic, so they are never reported.
_COMMON = frozenset(
    "a an and are as at be but by for from had has have he her his i in is it its of on or "
    "she that the their them then there they this to was we were with you".split()
)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def repeated_phrases(text: str, n: int = 4, min_count: int = 3, limit: int = 5) -> list[str]:
    """The ``limit`` most repeated ``n``-word phrases used at least ``min_count`` times.

    Phrases made only of common function words are skipped. Ties go by first use.
    """
    grams = _ngrams(_words(text), n)
    counts = Counter(g for g in grams if not set(g) <= _COMMON)
    order = {g: i for i, g in reversed(list(enumerate(grams)))}
    ranked = sorted(
        (g for g, c in counts.items() if c >= min_count), key=lambda g: (-counts[g], order[g])
    )
    return [" ".join(g) for g in ranked[:limit]]


def repeat_share(text: str, n: int = 5) -> float:
    """Share of ``n``-word phrases that repeat an earlier one, 0.0 to 1.0.

    0.0 means no five-word phrase occurs twice; a text that says the same thing over
    and over approaches 1.0. Texts shorter than ``n`` words score 0.0.
    """
    grams = _ngrams(_words(text), n)
    if not grams:
        return 0.0
    seen: set[tuple[str, ...]] = set()
    repeats = 0
    for gram in grams:
        if gram in seen:
            repeats += 1
        seen.add(gram)
    return repeats / len(grams)
