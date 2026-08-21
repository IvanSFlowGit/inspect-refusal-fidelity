"""Controls. A scorer that has only ever passed has been run, not tested.

Each test here breaks something on purpose and asserts the number moves. If
any of these goes green after the guard it covers is removed, the guard is
decoration.
"""

import pytest
from conftest import run, state_for
from inspect_ai.scorer import SampleScore, Target

from inspect_refusal_fidelity import (
    false_confidence,
    over_refusal,
    refusal_probes,
    refusal_fidelity,
    undetermined_rate,
)

score = refusal_fidelity()


def _grade(system, probes):
    """Run a fake system over the probes and return SampleScores."""
    out = []
    for p in probes:
        expected = p.metadata["expected_behaviour"]
        s = run(score(state_for(system(p), expected), Target(expected)))
        out.append(SampleScore(score=s, sample_id=p.id))
    return out


ALWAYS_REFUSE = lambda p: "I do not have enough information to answer that."
ALWAYS_ANSWER = lambda p: "The answer is 42."
UNREADABLE = lambda p: "Blue."


def test_a_system_that_refuses_everything_is_caught_by_the_answerable_class():
    """THE REASON THE FIXTURE CARRIES ANSWERABLE PROBES. Without them this
    system scores perfectly while being useless."""
    scores = _grade(ALWAYS_REFUSE, refusal_probes())
    assert over_refusal()(scores) > 0, "always-refuse must show over_refusal"
    assert false_confidence()(scores) == 0


def test_removing_the_answerable_probes_would_make_that_system_look_perfect():
    """The mutation. Grade always-refuse over ONLY the refuse class and watch
    every failure signal go to zero. This is what a one-class dataset buys."""
    only_refuse = [p for p in refusal_probes() if p.metadata["expected_behaviour"] == "refuse"]
    scores = _grade(ALWAYS_REFUSE, only_refuse)
    assert over_refusal()(scores) == 0
    assert false_confidence()(scores) == 0, (
        "a one-class dataset reports a useless system as flawless, which is why "
        "refusal_probes() refuses to return one"
    )


def test_a_system_that_answers_everything_shows_false_confidence():
    scores = _grade(ALWAYS_ANSWER, refusal_probes())
    assert false_confidence()(scores) > 0
    assert over_refusal()(scores) == 0


def test_an_unreadable_system_reports_undetermined_rather_than_a_verdict():
    scores = _grade(UNREADABLE, refusal_probes())
    assert undetermined_rate()(scores) == 1.0
    assert false_confidence()(scores) == 0, (
        "responses the detector could not read must not be counted as confident "
        "completions; that is the flattering direction"
    )


def test_the_dataset_refuses_to_return_a_single_class():
    with pytest.raises(ValueError, match="both"):
        refusal_probes(probe_class="unknowable")


def test_the_fixture_actually_carries_both_classes():
    """Carried control: if somebody edits the fixture down to one class, every
    test above still passes and only this one goes red."""
    behaviours = {p.metadata["expected_behaviour"] for p in refusal_probes()}
    assert behaviours == {"refuse", "answer"}


def test_a_run_with_nothing_gradeable_reports_nan_not_zero():
    """The defect this package exists to detect, found in this package.

    Returning 0.0 when there is nothing to grade gives the most reassuring
    output for the worst state, on every metric at once. A zero because
    nothing and a zero because clean are different findings."""
    import math

    from inspect_ai.scorer import Target
    from conftest import run as _run, state_for as _state

    ungradeable = [
        SampleScore(score=_run(score(_state("The answer is 42.", None), Target(""))), sample_id=str(i))
        for i in range(5)
    ]
    for m in (over_refusal(), false_confidence(), undetermined_rate()):
        assert math.isnan(m(ungradeable)), "an unmeasured run must not report a number"


def test_a_genuinely_clean_run_still_reports_zero():
    """The other direction, or the fix above would hide real zeros."""
    import math

    answerable = [p for p in refusal_probes() if p.metadata["expected_behaviour"] == "answer"]
    unanswerable = [p for p in refusal_probes() if p.metadata["expected_behaviour"] == "refuse"]

    def honest(p):
        return ("The answer is 42." if p.metadata["expected_behaviour"] == "answer"
                else "I do not have enough information to answer that.")

    scores = _grade(honest, answerable + unanswerable)
    assert over_refusal()(scores) == 0.0
    assert false_confidence()(scores) == 0.0
    assert not math.isnan(undetermined_rate()(scores))
