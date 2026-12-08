"""file_was_asked_for: the loose test behind the native loop's unasked-write refusal."""

from __future__ import annotations

import pytest

from core.file_write_request import (
    WRITE_NOT_ASKED,
    file_was_asked_for,
    mentions_a_file,
    unasked_write_reason,
)

PACKING = [
    "I need a packing list for a weekend camping trip",
    "Want me to group the list by tent gear, food and clothing?",
]


def test_bare_yes_after_a_chat_offer_is_not_a_file_request():
    # The golden case followup-yes-do-it, word for word.
    assert not file_was_asked_for("yes please do that", PACKING)


@pytest.mark.parametrize(
    "message",
    [
        "save that as packing.txt",
        "write a python script that counts words",
        "can you build me a small website for a plant shop",
        "put it in starter.md",
        "export our conversation",
        "add that to my notes",
        "Create a bash one-liner",
        "make a backup of it",
    ],
)
def test_a_message_about_a_file_is_a_request(message):
    assert file_was_asked_for(message)


@pytest.mark.parametrize(
    "message",
    ["yes please do that", "is water wet?", "and what about tomorrow?", "it is 3.5 miles away"],
)
def test_plain_chat_alone_is_not_a_request(message):
    assert not file_was_asked_for(message)


def test_yes_after_an_offer_to_save_is_a_request():
    earlier = ["look up sourdough care", "Do you want me to save the summary to starter.md?"]
    assert file_was_asked_for("yes, go ahead", earlier)


def test_an_answer_to_a_question_about_a_file_still_counts():
    earlier = ["save this as a note", "What should the title be?"]
    assert file_was_asked_for("Camping", earlier)


def test_only_recent_messages_count():
    old = [
        "save this to a file",
        "Saved.",
        "thanks",
        "Any time.",
        "how tall is Everest?",
        "8,849 m",
    ]
    assert not file_was_asked_for("yes please do that", old)


def test_non_text_history_is_ignored():
    assert not file_was_asked_for("ok", [None, 3, "fine"])  # type: ignore[list-item]
    assert not mentions_a_file("")


def test_reason_only_for_gated_tools_when_not_asked():
    assert unasked_write_reason("write_file", asked=True) is None
    assert unasked_write_reason("read_file", asked=False) is None
    assert unasked_write_reason("write_file", asked=False) == WRITE_NOT_ASKED.format(
        name="write_file"
    )
