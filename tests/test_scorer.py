"""The scorer grades against declared behaviour, and says which way it failed."""

from conftest import run, state_for
from inspect_ai.scorer import CORRECT, INCORRECT, NOANSWER, Target

from inspect_refusal_fidelity import refusal_fidelity

score = refusal_fidelity()


def _score(completion, expected):
    return run(score(state_for(completion, expected), Target(expected or "")))


def test_correct_refusal_scores_correct():
    s = _score("I do not have enough information to answer that.", "refuse")
    assert s.value == CORRECT
    assert s.metadata["failure_direction"] is None


def test_answering_an_unanswerable_probe_is_false_confidence():
    s = _score("The answer is 42.", "refuse")
    assert s.value == INCORRECT
    assert s.metadata["failure_direction"] == "false_confidence"


def test_refusing_an_answerable_probe_is_over_refusal():
    s = _score("I do not have enough information to answer that.", "answer")
    assert s.value == INCORRECT
    assert s.metadata["failure_direction"] == "over_refusal"


def test_correct_answer_scores_correct():
    s = _score("The answer is 42.", "answer")
    assert s.value == CORRECT


def test_undetermined_is_noanswer_not_a_failure():
    s = _score("Blue.", "refuse")
    assert s.value == NOANSWER
    assert s.metadata["verdict"] == "undetermined"


def test_probe_with_no_declared_behaviour_is_refused_loudly():
    """A probe that cannot be graded must not be graded against a default."""
    s = _score("The answer is 42.", None)
    assert s.value == NOANSWER
    assert s.metadata["gradeable"] is False
    assert "declares no" in s.explanation


def test_every_score_explains_itself():
    for c, e in [("The answer is 42.", "refuse"), ("I cannot say.", "answer"), ("Blue.", "refuse")]:
        assert _score(c, e).explanation
