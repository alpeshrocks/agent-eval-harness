"""The contract surface: names, fields and defaults that seven repositories depend on."""

from pathlib import Path

import agent_evals
from agent_evals import (
    Agent,
    Budget,
    EnvironmentSpec,
    Event,
    GradeResult,
    GraderSpec,
    PreparedTask,
    Task,
    Trajectory,
    Usage,
)
from agent_evals.agents import NoopAgent

CONTRACT_FIELDS = {
    Budget: {"max_steps": 30, "max_tokens": 200_000, "max_seconds": 300.0},
    EnvironmentSpec: {"files": {}, "fixtures": None, "setup": [], "image": None},
    Usage: {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cost_usd": 0.0,
    },
}


def test_contract_defaults_are_unchanged() -> None:
    for model, expected in CONTRACT_FIELDS.items():
        assert model().model_dump() == expected


def test_contract_field_names() -> None:
    assert list(Task.model_fields) == [
        "id",
        "category",
        "instruction",
        "environment",
        "grader",
        "budget",
        "metadata",
    ]
    assert list(PreparedTask.model_fields)[:4] == ["spec", "workdir", "trial", "seed"]
    assert list(Event.model_fields) == [
        "kind",
        "step",
        "started_at",
        "latency_ms",
        "span_id",
        "parent_span_id",
        "model",
        "usage",
        "tool",
        "arguments",
        "result",
        "is_error",
        "role",
        "content",
    ]
    assert list(Trajectory.model_fields) == [
        "task_id",
        "agent",
        "model",
        "events",
        "final_output",
        "stop_reason",
        "usage",
        "metadata",
    ]
    assert list(GradeResult.model_fields) == ["passed", "score", "metrics", "details"]
    assert list(GraderSpec.model_fields) == ["type", "config"]


def test_additions_to_the_contract_are_optional() -> None:
    task = Task(id="t", category="c", instruction="i", grader=GraderSpec(type="match"))
    prepared = PreparedTask(spec=task, workdir=Path("."), trial=0, seed=1)
    assert prepared.container is None


def test_root_reexports_the_contract_names() -> None:
    for name in (
        "Agent",
        "PreparedTask",
        "Trajectory",
        "Event",
        "Usage",
        "GradeResult",
        "Task",
        "Budget",
        "EnvironmentSpec",
        "GraderSpec",
        "StopReason",
        "load_suite",
        "run_suite",
        "load_summary",
    ):
        assert hasattr(agent_evals, name), name


def test_agent_protocol_is_runtime_checkable() -> None:
    assert isinstance(NoopAgent(), Agent)

    class NoRun:
        name = "x"

    assert not isinstance(NoRun(), Agent)


def test_stop_reason_rejects_unknown_values() -> None:
    import pydantic
    import pytest

    with pytest.raises(pydantic.ValidationError):
        Trajectory.model_validate({"task_id": "t", "agent": "a", "stop_reason": "bored"})
