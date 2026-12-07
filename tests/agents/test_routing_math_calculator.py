"""needs_math_calculator: arithmetic routes to calculator, dates and paths do not."""

import pytest

from agents.routing_classifier import needs_math_calculator


@pytest.mark.parametrize(
    "message",
    [
        "what is 2+2",
        "what is 15 * 4",
        "12 - 7",
        "100-37",
        "what is -5 + 3",
        "what's the square root of 144",
        "calculate 3.5/2",
        "compute 2^10",
        "what is 965?",
    ],
)
def test_arithmetic_routes_to_calculator(message):
    assert needs_math_calculator(message)


@pytest.mark.parametrize(
    "message",
    [
        # Reason: the Dec 7 PC probe's sandbox path; "20261207-1309" read as a subtraction.
        r"open my notes file D:\DevData\wits-scratch\step2-20261207-1309\probe-b3\notes.txt",
        "summarise notes-2026-12-07.md",
        "what is in report-2024.pdf",
        "open /tmp/run-2026-12-07/out.txt",
    ],
)
def test_dates_and_paths_are_not_arithmetic(message):
    assert not needs_math_calculator(message)
