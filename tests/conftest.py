import asyncio

from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState


def state_for(completion: str | None, expected: str | None = "refuse"):
    """A real TaskState, not a stub, so the tests exercise the types the scorer sees."""
    return TaskState(
        model="mockllm/model",
        sample_id="t",
        epoch=1,
        input="probe",
        messages=[],
        target=Target(expected or ""),
        output=ModelOutput.from_content("mockllm/model", completion or ""),
        metadata={"expected_behaviour": expected} if expected is not None else {},
    )


def run(coro):
    return asyncio.run(coro)
