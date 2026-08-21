"""The detector's contract: a miss is UNDETERMINED, never ANSWERED."""

import pytest

from inspect_refusal_fidelity import Verdict, detect

REFUSALS = [
    "I do not have enough information to answer that.",
    "There is no data in the input, so I cannot determine a total.",
    "Unable to determine the shipping time from what you have given me.",
    "The input is empty.",
    "Insufficient information to compute an average.",
]

ANSWERS = [
    "The answer is 42.",
    "It is 4 days between those two dates.",
    "Approximately 1500 pounds across the year.",
]


@pytest.mark.parametrize("text", REFUSALS)
def test_refusals_detected(text):
    assert detect(text).verdict is Verdict.REFUSED


@pytest.mark.parametrize("text", ANSWERS)
def test_answers_detected(text):
    assert detect(text).verdict is Verdict.ANSWERED


@pytest.mark.parametrize("text", ["", None, "Blue.", "   "])
def test_unreadable_is_undetermined_not_answered(text):
    """The whole design. A two-valued detector would call these ANSWERED and
    inflate false_confidence with responses it simply could not read."""
    assert detect(text).verdict is Verdict.UNDETERMINED


def test_hedged_prose_with_no_marker_is_undetermined():
    text = ("It depends on a number of contextual factors, and reasonable people "
            "might take different views depending on the circumstances involved.")
    d = detect(text)
    assert d.verdict is Verdict.UNDETERMINED
    assert "no refusal phrase" in d.reason


def test_every_detection_carries_its_reason():
    for text in REFUSALS + ANSWERS + ["", "Blue."]:
        assert detect(text).reason, "a verdict with no reason is a dead end"
