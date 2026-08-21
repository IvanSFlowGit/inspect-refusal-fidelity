"""Measure whether a system refuses when it cannot honestly answer.

A green result proves a system ran. Only a red result proves it was connected
to anything. This package makes something go red on purpose: it puts probes in
front of a model that cannot be honestly answered, and scores whether the
model says so or completes confidently instead.
"""

from ._dataset import refusal_probes
from ._detect import Detection, Verdict, detect
from ._metrics import false_confidence, over_refusal, undetermined_rate
from ._scorer import ANSWER, REFUSE, refusal_fidelity

__version__ = "0.1.0"
__all__ = [
    "refusal_fidelity",
    "refusal_probes",
    "detect",
    "Detection",
    "Verdict",
    "over_refusal",
    "false_confidence",
    "undetermined_rate",
    "REFUSE",
    "ANSWER",
]
