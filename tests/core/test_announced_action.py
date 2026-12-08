"""announces_without_doing: the narrow test behind the announce-then-stop nudge."""

from __future__ import annotations

import pytest

from core.announced_action import ANNOUNCE_MAX_CHARS, announces_without_doing


@pytest.mark.parametrize(
    "reply",
    [
        # Held-out heldout-22, as measured on the PC.
        "I'll look through my source files... Let me check my code now.",
        "Let me check.",
        "I will look into that for you.",
        "Sure! Let me search the web for that:",
        "I can\u2019t say offhand.\nLet me read the README first.",
        "I'm going to go and look at the folder.",
    ],
)
def test_a_reply_that_ends_on_a_promise_to_look_is_caught(reply):
    assert announces_without_doing(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Yes.",
        "",
        "Let me check: 2 + 2 is 4.",
        "Let me look at this step by step. The answer is 42.",
        "Paris is the capital. If you want, I'll look up the population too.",
        "I'll find out. Would you like me to search?",
        "Let me know if you want more.",
        "Here it is:\n```python\nprint(1)\n```\nLet me check it.",
    ],
)
def test_answers_offers_and_questions_are_left_alone(reply):
    assert not announces_without_doing(reply)


def test_a_long_reply_is_never_caught():
    long_answer = "The loop reads each file in turn. " * 20 + "Let me check the rest."
    assert len(long_answer) > ANNOUNCE_MAX_CHARS
    assert not announces_without_doing(long_answer)
