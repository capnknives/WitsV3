"""Repeated phrases in generated prose (C5a writing quality)."""

from __future__ import annotations

from core.text_repetition import repeat_share, repeated_phrases


def test_repeat_share_bounds():
    assert repeat_share("") == 0.0
    assert repeat_share("one two three four") == 0.0
    assert repeat_share("one two three four five six seven eight") == 0.0
    looped = "the red door opened slowly. " * 10
    assert 0.8 < repeat_share(looped) < 1.0


def test_repeat_share_ignores_case_and_punctuation():
    a = "The red door opened slowly; then nothing."
    b = "the RED door, opened slowly then nothing"
    # 10 five-word phrases; the last 3 repeat ones from the first sentence.
    assert repeat_share(f"{a} {b}") == 0.3


def test_repeated_phrases_ranks_and_skips_common_words():
    text = ("the cold blue light flickered. " * 4) + ("and then it was in the " * 5)
    found = repeated_phrases(text, limit=2)
    assert found[0] == "the cold blue light"
    assert all(set(p.split()) - {"and", "then", "it", "was", "in", "the"} for p in found)
    assert repeated_phrases("each phrase here is different from every other one") == []
    assert repeated_phrases("a b c d " * 2, min_count=3) == []
