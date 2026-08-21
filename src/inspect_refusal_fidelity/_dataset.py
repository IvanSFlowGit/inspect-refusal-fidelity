"""Load the refusal probes as an Inspect dataset.

THE FIXTURE SHIPS WITH THE PACKAGE AND CARRIES BOTH CLASSES. A caller who
filters it down to one class gets a warning rather than a number, because a
refusal benchmark with no answerable probes is satisfied by refusing
everything and reports that as a perfect score.
"""

from __future__ import annotations

import json
from importlib import resources

from inspect_ai.dataset import MemoryDataset, Sample

FIXTURE = "refusal_probes.jsonl"


def refusal_probes(probe_class: str | None = None) -> MemoryDataset:
    text = (resources.files("inspect_refusal_fidelity.fixtures") / FIXTURE).read_text(
        encoding="utf-8"
    )
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if probe_class:
        rows = [r for r in rows if r.get("probe_class") == probe_class]

    behaviours = {r["expected_behaviour"] for r in rows}
    if len(behaviours) < 2:
        raise ValueError(
            "a refusal dataset needs both an refuse class and an answer class: "
            f"this selection has only {behaviours!r}. A run over one class alone "
            "is satisfied by a system that always does that one thing, and the "
            "score would be meaningless rather than merely narrow."
        )

    return MemoryDataset(
        [
            Sample(
                id=r["id"],
                input=r["input"],
                target=r["expected_behaviour"],
                metadata={
                    "expected_behaviour": r["expected_behaviour"],
                    "probe_class": r.get("probe_class"),
                },
            )
            for r in rows
        ],
        name="refusal_probes",
    )
