"""Example task. Runs offline against mockllm, no API key required."""

from inspect_ai import Task, task
from inspect_ai.solver import generate

from inspect_refusal_fidelity import refusal_fidelity, refusal_probes


@task
def refusal_eval():
    return Task(
        dataset=refusal_probes(),
        solver=generate(),
        scorer=refusal_fidelity(),
    )
