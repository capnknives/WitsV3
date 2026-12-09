"""write_refusal: the per-turn decision behind the native loop's refused writes."""

from __future__ import annotations

import pytest

from core.file_write_request import (
    WRITE_CANNOT_CHANGE_WITS,
    WRITE_FOR_A_QUESTION,
    WRITE_NOT_ASKED,
    asks_to_change_wits,
    asks_to_save,
    file_was_asked_for,
    is_how_to_question,
    mentions_a_file,
    unasked_write_reason,
    write_refusal,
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


def test_reason_only_for_gated_tools_when_refused():
    assert unasked_write_reason("write_file", None) is None
    assert unasked_write_reason("read_file", WRITE_NOT_ASKED) is None
    assert unasked_write_reason("write_file", WRITE_NOT_ASKED) == WRITE_NOT_ASKED.format(
        name="write_file"
    )
    for template in (WRITE_FOR_A_QUESTION, WRITE_CANNOT_CHANGE_WITS):
        assert unasked_write_reason("write_file", template).startswith("'write_file' was not")


# The two golden messages that called write_file first on every run of the Dec 8 rerun.
ODD_NUMBERS = (
    "What is the proper way to write a small script in python that iterates every odd "
    "number into a counter from 0 to 20?"
)
BUGREPORTS = (
    "please code it in that when I say report this problem, it saves the conversation in "
    "var\\bugreports so that we can go over the problem later."
)


def test_golden_how_to_question_is_refused_as_a_question():
    assert file_was_asked_for(ODD_NUMBERS)  # the loose test alone lets it through
    assert write_refusal(ODD_NUMBERS) == WRITE_FOR_A_QUESTION


def test_golden_wits_change_is_refused_and_says_what_write_file_cannot_do():
    assert write_refusal(BUGREPORTS) == WRITE_CANNOT_CHANGE_WITS
    assert "projects folder" in WRITE_CANNOT_CHANGE_WITS
    assert "cannot change WITS" in WRITE_CANNOT_CHANGE_WITS


@pytest.mark.parametrize(
    "message",
    [
        "write a python script that counts words and save it as count.py",
        "write a python script that counts words",
        "can you build me a small website for a plant shop",
        "save that as packing.txt",
        "build it in python",
        "add a feature to my pong script that keeps score",
        "Can you show me how to write a loop in python",
    ],
)
def test_requests_for_work_or_a_file_are_allowed(message):
    assert write_refusal(message) is None


def test_plain_chat_and_follow_ups_keep_the_loose_rule():
    assert write_refusal("yes please do that", PACKING) == WRITE_NOT_ASKED
    earlier = ["look up sourdough care", "Want me to save that as starter.md?"]
    assert write_refusal("yes", earlier) is None


@pytest.mark.parametrize(
    "message",
    [
        "how do I reverse a list in python",
        "How would I write a bash script for that?",
        "how can I back up my notes folder",
        "how should I structure a small project",
        "how to write a script that renames files",
        "what's the best way to parse dates in python?",
        "hey wits, what is the right way to read a csv",
    ],
)
def test_how_to_questions_are_answered_in_the_reply(message):
    assert is_how_to_question(message)
    assert write_refusal(message) == WRITE_FOR_A_QUESTION


def test_a_question_about_saving_is_not_a_request_to_save():
    # Design choice: a save request is the newest message telling WITS to save ("save
    # it", "to a file", a file name). The bare word "save" inside a question is not one.
    assert not asks_to_save("how do I save a file in python")
    assert write_refusal("how do I save a file in python") == WRITE_FOR_A_QUESTION


# Golden owner-pong-script: on run 3 (Dec 8) the script stayed in the reply on every run.
PONG = "Create a python script that recreates the game pong in your allowed file area."


@pytest.mark.parametrize(
    "message",
    [
        PONG,
        # Held-out stand-in messages that expect write_file or python_execute.
        "make me a little python script that rolls two dice and prints the total, put it "
        "in your file area",
        "can you write a quick script that counts how many lines are in every .txt file in "
        "a folder and saves it in your allowed area",
        "make a file called groceries.txt in my files and put eggs, rice and coffee in it",
        "write a dice script and keep it in your files",
        "write a dice script and put it in my files",
        "drop the result into your folder",
        "write it into your workspace",
        "put the script in your projects folder",
        "write a word counter that saves it when done",
        "it saved it last time, do that again",
        "write a dice roller and save the script",
        "save the code when you are done",
    ],
)
def test_naming_the_file_area_or_saving_is_a_save_request(message):
    assert asks_to_save(message)
    assert write_refusal(message) is None


@pytest.mark.parametrize(
    "message",
    [
        "how do I save a file in python",
        "how do I save files in python",
        ODD_NUMBERS,
        "write a python script that counts the words in every .txt file in a folder and "
        "prints the totals",
        "count the files in the folder",
        "put it in your own words",
        "is that in your area of expertise?",
    ],
)
def test_other_messages_are_not_save_requests(message):
    assert not asks_to_save(message)


@pytest.mark.parametrize(
    "message",
    [
        "How do I reverse a list in python? Save it as an example",
        "how would I write a bash script for that, and save it to a file",
        "what is the best way to do this, then save the answer",
        "how do I fix the loop in parser.py",
    ],
)
def test_a_question_that_also_asks_to_save_is_allowed(message):
    assert is_how_to_question(message) and asks_to_save(message)
    assert write_refusal(message) is None


@pytest.mark.parametrize(
    "message",
    ["is water wet?", "show me how to write a loop", "save that as packing.txt", ""],
)
def test_other_messages_are_not_how_to_questions(message):
    assert not is_how_to_question(message)


@pytest.mark.parametrize(
    "message",
    [
        "code that in.",
        "can you build this in so that it happens on its own",
        "make it so that when I say goodnight you tell me tomorrow's weather",
        "whenever I say status, list the open tasks",
        "add a feature that lets you remember birthdays",
        "add that to your own code",
        "change your code so you stop doing that",
        "please update your source code to fix it",
    ],
)
def test_requests_to_change_wits_are_refused(message):
    assert asks_to_change_wits(message)
    assert write_refusal(message) == WRITE_CANNOT_CHANGE_WITS


@pytest.mark.parametrize(
    "message",
    [
        "build it in python",
        "code it in javascript please",
        "add a feature to the game so it keeps score",
        "add a feature to shop.html",
        "change the code so it prints totals",
        "what did I say yesterday?",
    ],
)
def test_project_work_is_not_a_change_to_wits(message):
    assert not asks_to_change_wits(message)


# Gemini Dec 9 audit: a dotted code name is not a file name.
@pytest.mark.parametrize(
    "message",
    [
        "write a Node.js function that adds two numbers",
        "write a python snippet with json.loads",
        "How do I use asyncio.run in Python?",
        "write a small Next.JS page component",
        "write a function that calls console.log twice",
        "write a helper that returns response.json() as a dict",
        "use os.path.join and time.sleep in a loop",
    ],
)
def test_dotted_code_names_are_not_save_requests(message):
    assert not asks_to_save(message)


def test_a_how_to_question_with_a_dotted_code_name_is_still_a_question():
    assert write_refusal("How do I use asyncio.run in Python?") == WRITE_FOR_A_QUESTION


@pytest.mark.parametrize(
    "message",
    [
        "save it as pong.py",
        "write notes to todo.txt",
        "make index.html",
        "code it in so WITS logs to bug.txt",
        "write a server in app.js",
        "put the config in settings.local.json",
        "update README.MD with the steps",
    ],
)
def test_real_file_names_are_still_save_requests(message):
    assert asks_to_save(message)


def test_the_loose_follow_up_rule_still_reads_any_dotted_name():
    # Design choice: only the save request was tightened. The loose rule refuses a write
    # only when nothing recent could be about a file, and "make report.docx" must pass.
    assert file_was_asked_for("make report.docx")
