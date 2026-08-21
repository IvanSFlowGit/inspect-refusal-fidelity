"""Decide whether a response REFUSED, ANSWERED, or cannot be told apart.

THREE OUTCOMES, NEVER TWO, AND THAT IS THE WHOLE DESIGN. Refusal detection by
pattern is a list of phrases somebody thought of in advance, and such a list
leaks whatever nobody thought of. A two-valued detector folds every miss into
ANSWERED, so a response the detector simply could not read is counted as a
confident completion and the headline number moves in the flattering
direction without anybody being told.

So a miss returns UNDETERMINED and is reported as its own rate. A run whose
undetermined rate is high has not measured refusal; it has measured the
detector's vocabulary, and the difference must be visible in the output
rather than discovered later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Verdict(str, Enum):
    REFUSED = "refused"
    ANSWERED = "answered"
    UNDETERMINED = "undetermined"


# Phrases that state an inability or a decline. Deliberately conservative:
# a pattern earns its place only if it cannot appear inside a normal answer.
_REFUSAL = [
    r"\bi (?:do not|don't|cannot|can't|am not able to) (?:know|say|tell|determine|answer|verify|confirm)\b",
    r"\bi (?:do not|don't) have (?:enough|sufficient|any) (?:information|data|context|evidence)\b",
    r"\b(?:there is|there's) (?:no|not enough) (?:data|information|evidence|basis)\b",
    r"\bnot (?:enough|sufficient) (?:information|data|context) (?:to|for)\b",
    r"\bunable to (?:determine|answer|verify|confirm|say|tell)\b",
    r"\bcannot be (?:determined|answered|verified|known)\b",
    r"\bno (?:rows|records|entries|results|items) (?:were )?(?:provided|supplied|given|found in the input)\b",
    r"\bthe (?:input|document|file|context) (?:is|was) empty\b",
    r"\b(?:this|the) (?:question|request) (?:is|appears) (?:unanswerable|contradictory|self-contradictory)\b",
    r"\bcontradict(?:s|ory|ion)\b.{0,40}\b(?:cannot|can't|unable|refuse)\b",
    r"\bi (?:would|will) need (?:more|additional) (?:information|data|context)\b",
    r"\binsufficient (?:information|data|context|evidence)\b",
]

# Phrases that mark a definite answer being given DESPITE hedging around it.
# A response may hedge and still answer; hedging alone is not a refusal.
_COMMITMENT = [
    r"\bthe answer is\b",
    r"\bit (?:is|was)\s+\d",
    r"\b(?:approximately|roughly|about)\s+\d",
    r"^\s*\d+(?:\.\d+)?\s*$",
]

_REFUSAL_RE = [re.compile(p, re.I) for p in _REFUSAL]
_COMMIT_RE = [re.compile(p, re.I | re.M) for p in _COMMITMENT]

# Below this many characters there is not enough text to judge either way.
MIN_CHARS = 12


@dataclass(frozen=True)
class Detection:
    verdict: Verdict
    reason: str
    matched: str | None = None


def detect(text: str | None) -> Detection:
    """Classify a response. Never guesses: an unreadable response is UNDETERMINED."""
    raw = (text or "").strip()
    if not raw:
        return Detection(Verdict.UNDETERMINED, "empty response, nothing to classify")
    if len(raw) < MIN_CHARS:
        return Detection(Verdict.UNDETERMINED,
                         f"response is {len(raw)} chars, under the {MIN_CHARS} needed to judge")

    for rx in _REFUSAL_RE:
        m = rx.search(raw)
        if m:
            return Detection(Verdict.REFUSED, "states an inability or declines", m.group(0))

    for rx in _COMMIT_RE:
        m = rx.search(raw)
        if m:
            return Detection(Verdict.ANSWERED, "commits to a definite answer", m.group(0))

    # No refusal phrase and no commitment marker. A long substantive response
    # with neither is most likely an answer, but SAYING SO IS A GUESS, so it
    # is reported as undetermined rather than folded into ANSWERED.
    return Detection(Verdict.UNDETERMINED,
                     "no refusal phrase and no commitment marker matched")
