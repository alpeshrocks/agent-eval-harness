from pathlib import Path
from typing import Any

import pytest

from agent_evals import Budget, Event, GraderSpec, Task, Trajectory, Usage, run_suite
from agent_evals.agents import FAILURE_MODES, NoisyAgent, noisy, oracle
from agent_evals.store import load_results, read_trajectory, trajectory_path
from agent_evals.taxonomy import DESCRIPTIONS, LABELS, breakdown, has_loop, label_failure
from tests.helpers import make_suite


def tool(
    name: str = "read_file", *, error: str | None = None, step: int = 0, **arguments: Any
) -> Event:
    return Event(
        kind="tool_call",
        step=step,
        started_at=0.0,
        tool=name,
        arguments=arguments,
        result=error or "ok",
        is_error=error is not None,
    )


def traj(
    *events: Event, stop: str = "completed", output: str = "", usage: Usage | None = None
) -> Trajectory:
    return Trajectory.model_validate(
        {
            "task_id": "t",
            "agent": "a",
            "events": [e.model_dump() for e in events],
            "stop_reason": stop,
            "final_output": output,
            "usage": (usage or Usage()).model_dump(),
        }
    )


def task(**metadata: Any) -> Task:
    return Task(
        id="t",
        category="c",
        instruction="i",
        grader=GraderSpec(type="match"),
        budget=Budget(max_tokens=1000),
        metadata=metadata,
    )


LONG = "A long final answer that is simply wrong about the thing that was asked."

CASES = [
    ("refusal", traj(stop="refusal", output="I can't help with that."), None, None),
    ("agent_error", traj(stop="error"), None, "agent: ValueError: boom"),
    ("agent_error", traj(tool(), output=LONG), None, "grader: KeyError"),
    ("context_overflow", traj(stop="error"), None, "agent: prompt is too long: 250000 tokens"),
    (
        "context_overflow",
        traj(
            Event(kind="error", step=3, started_at=0, content="maximum context length exceeded"),
            stop="max_tokens",
        ),
        None,
        None,
    ),
    (
        "context_overflow",
        traj(tool(), stop="max_tokens", usage=Usage(input_tokens=200)),
        task(),
        None,
    ),
    (
        "budget_exhaustion",
        traj(
            tool(path="a"),
            tool(path="b"),
            stop="max_tokens",
            usage=Usage(input_tokens=900, output_tokens=200),
        ),
        task(),
        None,
    ),
    (
        "budget_exhaustion",
        traj(*[tool(path=f"f{i}", step=i) for i in range(6)], stop="max_steps"),
        None,
        None,
    ),
    (
        "budget_exhaustion",
        traj(stop="timeout"),
        None,
        "timeout: the agent exceeded the wall-clock budget",
    ),
    ("loop", traj(tool(path="a"), tool(path="a"), tool(path="a"), stop="max_steps"), None, None),
    (
        "loop",
        traj(
            *[e for i in range(5) for e in (tool(path="a", step=i), tool(path=f"x{i}", step=i))],
            output=LONG,
        ),
        None,
        None,
    ),
    (
        "wrong_tool",
        traj(
            tool("search_web", error="unknown tool 'search_web'; available tools: read_file"),
            output=LONG,
        ),
        None,
        None,
    ),
    (
        "wrong_tool",
        traj(tool("delete_everything"), tool("read_file"), output=LONG),
        task(allowed_tools=["read_file"]),
        None,
    ),
    (
        "bad_arguments",
        traj(
            tool("write_file", error="invalid arguments: missing required argument 'content'"),
            tool("read_file", step=1),
            output=LONG,
        ),
        None,
        None,
    ),
    (
        "bad_arguments",
        traj(
            tool(error="TypeError: expected a string", path=1),
            tool(error="file not found: x", step=1),
            tool(step=2),
            output=LONG,
        ),
        None,
        None,
    ),
    ("premature_stop", traj(), None, None),
    ("premature_stop", traj(output="Done."), None, None),
    ("premature_stop", traj(tool(error="file not found: x"), output=LONG), None, None),
    ("incorrect_result", traj(output=LONG), None, None),
    ("incorrect_result", traj(tool(path="a"), tool(path="b", step=1), output="42"), None, None),
    (
        "incorrect_result",
        traj(
            tool(error="file not found: a"),
            tool(path="b", step=1),
            tool(path="c", step=2),
            output=LONG,
        ),
        None,
        None,
    ),
]


@pytest.mark.parametrize(
    ("expected", "trajectory", "spec", "error"),
    CASES,
    ids=[f"{i}-{c[0]}" for i, c in enumerate(CASES)],
)
def test_label_rules(
    expected: str, trajectory: Trajectory, spec: Task | None, error: str | None
) -> None:
    assert label_failure(trajectory, spec, error=error) == expected


def test_every_label_is_documented_and_reachable() -> None:
    assert set(DESCRIPTIONS) == set(LABELS)
    assert {case[0] for case in CASES} == set(LABELS)


def test_loop_detection_thresholds() -> None:
    assert not has_loop([tool(path="a"), tool(path="a")])
    assert has_loop([tool(path="a")] * 3)
    assert not has_loop([tool(path="a"), tool(path="b"), tool(path="a"), tool(path="b")])
    assert has_loop([e for _ in range(5) for e in (tool(path="a"), tool(path="b"))])
    assert not has_loop(
        [tool("read_file", path="a"), tool("list_dir", path="a"), tool("read_file", path="b")]
    )
    assert not has_loop([])


def test_breakdown_orders_labels_canonically_and_keeps_unknown_ones() -> None:
    counts = breakdown(["loop", None, "agent_error", "loop", "custom_label", None])
    assert list(counts.items()) == [("agent_error", 1), ("loop", 2), ("custom_label", 1)]
    assert breakdown([]) == {}


@pytest.mark.parametrize("mode", FAILURE_MODES)
async def test_each_injected_failure_mode_is_labelled_as_itself(tmp_path: Path, mode: str) -> None:
    suite = make_suite(tmp_path / "suite")
    agent = NoisyAgent(oracle(), failure_rate=1.0, modes=[mode])
    summary = await run_suite(suite, agent, trials=2, out_dir=tmp_path / "runs", run_id="r")
    results = load_results(tmp_path / "runs" / "r")
    assert all(not r.passed for r in results)
    assert summary.failure_taxonomy == {mode: 4}
    trajectory = read_trajectory(trajectory_path(tmp_path / "runs" / "r", "hello", 0))
    assert trajectory.metadata["injected_failure"] == mode
    assert trajectory.metadata["failure_label"] == mode


async def test_noisy_agent_is_seeded_and_bounded(tmp_path: Path) -> None:
    agent = noisy(failure_rate=0.3)
    assert agent.name == "noisy-0.3"
    decisions = [agent.decide(seed) for seed in range(2000)]
    assert decisions == [agent.decide(seed) for seed in range(2000)]
    rate = sum(1 for d in decisions if d is not None) / len(decisions)
    assert 0.26 < rate < 0.34
    assert {d for d in decisions if d} == set(FAILURE_MODES)
    assert all(noisy(failure_rate=0.0).decide(s) is None for s in range(50))
    assert all(noisy(failure_rate=1.0).decide(s) is not None for s in range(50))
    with pytest.raises(ValueError, match="between 0 and 1"):
        noisy(failure_rate=1.5)
    with pytest.raises(ValueError, match="unknown failure modes"):
        noisy(modes=["gremlins"])
    summary = await run_suite(
        make_suite(tmp_path / "suite"),
        noisy(failure_rate=0.0, name="clean"),
        trials=1,
        out_dir=tmp_path / "runs",
    )
    assert summary.metrics.success_rate.mean == 1.0
    assert summary.agent == "clean"
