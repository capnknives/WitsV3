"""When the owner's message asks for a long piece (C5a over-triggering fix)."""

from __future__ import annotations

import pytest

from core.long_writing_request import asks_for_long_text, requested_words

ASKS = [
    # The two golden cases that must reach write_long_text.
    "Generate a 4500 word story titled The Great War. The concept is an AI becoming Sentient.",
    "Write me a detailed 1500 word beginner's guide to keeping a ball python, save it so I can "
    "read it later.",
    "write a 4,500-word essay on Rome",
    "a 1.5k word article on tides",
    "write me 2k words on the war",
    "write two thousand words about cats",
    "write three pages on the moon landing",
    "write a story about dragons and save it to a file",
]

CHAT = [
    # The over-triggering cases from draft PR #82, and the cases that regressed there.
    "yes please do that",
    "please make these instructions you just gave me, much more in depth.",
    "How can I make cinnamon rolls from scratch",
    "set the guest account sam to the adult age band",
    # Short or capped lengths, and lengths that are not words.
    "write a 300 word story about a fox",
    "explain photosynthesis in under 1000 words",
    "explain photosynthesis in 800 words or less",
    "Please give me in less than 100 steps, how to make a small boat",
    "write one page on ferns",
    "in a word, yes",
    # Saving something that is not a long-form piece is write_file's job.
    "Please save that recipe in exports\\cinnamonrolls.txt",
    "save this list to notes.md",
    # A long-form noun without a length or a save is answered in the chat.
    "write me a story, keep it short",
    "write the opening paragraph of a story about a lost robot",
    "write a guide to ferns",
    "",
]


@pytest.mark.parametrize("message", ASKS)
def test_long_requests_are_offered_the_tool(message):
    assert asks_for_long_text(message)


@pytest.mark.parametrize("message", CHAT)
def test_chat_requests_are_not(message):
    assert not asks_for_long_text(message)


@pytest.mark.parametrize(
    "message,words",
    [
        ("a 4,500-word story", 4500),
        ("4.500 words", 4500),
        ("1.5k words", 1500),
        ("a thousand words", 1000),
        ("two thousand words", 2000),
        ("five hundred words", 500),
        ("three pages", 900),
        ("2.5 pages", 750),
        ("under 1000 words", 0),
        ("no more than 2000 words", 0),
        ("about 800 words, max", 0),
        ("between 300 words and 900 words", 900),
        ("no length at all", 0),
    ],
)
def test_requested_words(message, words):
    assert requested_words(message) == words


def test_min_words_is_the_threshold():
    assert asks_for_long_text("write a 400 word story", min_words=400)
    assert not asks_for_long_text("write a 400 word story", min_words=401)
