"""document_search is not blocked as a "web lookup" for questions about the owner's things."""

import pytest

from agents.base_orchestrator_agent import BaseOrchestratorAgent
from agents.native_tool_orchestrator import NativeToolOrchestrator

BOAT_GOAL = "What is my test boat called, and where is it moored?"
PUBLIC_GOAL = "Look up Dragon Ball Advent Truth MUD and give a small report"


class _ReactHarness(BaseOrchestratorAgent):
    def _build_reasoning_prompt(self, state):
        return ""

    def _parse_reasoning_response(self, response):
        return {}


def _preflight(cls, goal: str, tool_name: str, **extra):
    # Reason: __new__ skips construction; the preflight rules read only the state.
    orch = cls.__new__(cls)
    state = {
        "goal": goal,
        "observations": [],
        "tool_repeat_failures": {},
        "tool_total_failures": {},
        "user_role": "owner",
        **extra,
    }
    return orch._preflight_tool_call(tool_name, {"query": "test boat"}, state)


@pytest.mark.parametrize("cls", [NativeToolOrchestrator, _ReactHarness])
def test_document_search_allowed_for_owner_things_question(cls):
    assert _preflight(cls, BOAT_GOAL, "document_search") is None


@pytest.mark.parametrize(
    "goal",
    [
        "Tell me about our mooring contract",
        "Who is my insurance agent?",
        "Find out which of the notes is mine",
    ],
)
def test_other_owner_wordings_are_not_web_lookups(goal):
    assert not NativeToolOrchestrator._goal_is_web_lookup(goal)
    assert _preflight(NativeToolOrchestrator, goal, "document_search") is None


@pytest.mark.parametrize("cls", [NativeToolOrchestrator, _ReactHarness])
def test_public_lookup_still_blocks_document_search(cls):
    msg = _preflight(cls, PUBLIC_GOAL, "document_search")
    assert msg is not None
    assert "Blocked document_search" in msg


@pytest.mark.parametrize(
    "goal",
    ["What is the capital of Peru?", "Who is Ada Lovelace?", "Tell me about the Amyloid plaque"],
)
def test_public_questions_are_still_web_lookups(goal):
    # Reason: "my" must match as a whole word, so "Amyloid" stays a public lookup.
    assert NativeToolOrchestrator._goal_is_web_lookup(goal)


def test_owner_question_is_not_held_to_one_web_search():
    # Reason: the repeat-web_search skip hangs off the same rule, and it tells the model
    # to answer from web results alone, which is wrong for a question about a document.
    seen = ["web_search results (base your answer on the SOURCES below):"]
    assert _preflight(_ReactHarness, BOAT_GOAL, "web_search", observations=seen) is None
