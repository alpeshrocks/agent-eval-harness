import json
from pathlib import Path

import pytest

from agent_evals import Event, Trajectory, Usage
from agent_evals.store import (
    RunMeta,
    RunStore,
    TrialResult,
    read_trajectory,
    trajectory_path,
    write_trajectory,
)
from agent_evals.summary import MetricSummary, Summary, cost_per_success, metric_seed, summarise
from agent_evals.trace import (
    assign_spans,
    count_events,
    fill_usage_and_cost,
    span_id_for,
    trace_id_for,
)


def meta(**overrides: object) -> RunMeta:
    base = {
        "run_id": "r",
        "suite": "s",
        "agent": "a",
        "seed": 0,
        "trials": 2,
        "tasks": ["t1", "t2"],
        "harness_version": "0.1.0",
        "started": "2026-12-16T00:00:00+00:00",
    }
    return RunMeta.model_validate({**base, **overrides})


def row(task: str, trial: int, passed: bool, **overrides: object) -> TrialResult:
    base = {"task_id": task, "trial": trial, "category": "c", "seed": 1, "passed": passed}
    return TrialResult.model_validate({**base, **overrides})


def test_trajectory_file_is_a_header_line_then_one_event_per_line(tmp_path: Path) -> None:
    trajectory = Trajectory(
        task_id="t",
        agent="a",
        model="m",
        final_output="done\nwith newline",
        stop_reason="max_steps",
        usage=Usage(input_tokens=3, output_tokens=4, cost_usd=0.5),
        metadata={"k": "v"},
        events=[
            Event(
                kind="model_call",
                step=0,
                started_at=1.0,
                latency_ms=2.0,
                model="m",
                usage=Usage(input_tokens=3),
            ),
            Event(
                kind="tool_call",
                step=0,
                started_at=1.1,
                tool="read",
                arguments={"p": "é"},
                result="r",
                is_error=True,
            ),
            Event(kind="message", step=1, started_at=1.2, role="assistant", content="hi"),
        ],
    )
    path = tmp_path / "x" / "0.jsonl"
    write_trajectory(path, trajectory)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert "events" not in json.loads(lines[0])
    assert json.loads(lines[2])["arguments"] == {"p": "é"}
    assert "tool" not in json.loads(lines[1])  # None fields are omitted from event lines
    assert read_trajectory(path) == trajectory
    assert not path.with_suffix(".jsonl.tmp").exists()
    (tmp_path / "empty.jsonl").write_text("")
    with pytest.raises(ValueError, match="empty"):
        read_trajectory(tmp_path / "empty.jsonl")


def test_store_round_trip_and_completed_keys(tmp_path: Path) -> None:
    result = row(
        "t1",
        0,
        True,
        score=0.75,
        metrics={"m": 1.5},
        details={"checks": [1]},
        usage={"input_tokens": 10, "cost_usd": 0.25},
        latency_ms=12.5,
        steps=3,
        tool_calls=4,
        tool_errors=1,
        stop_reason="max_steps",
        model="m",
        error=None,
        failure_label=None,
        started_at=5.0,
    )
    with RunStore(tmp_path / "run") as store:
        store.insert(result)
        store.insert(row("t1", 1, False, error="agent: X", failure_label="agent_error"))
        store.insert(row("t1", 1, False, error="agent: Y", failure_label="agent_error"))
        store.write_meta(meta())
        assert store.completed() == {("t1", 0), ("t1", 1)}
        loaded = store.results()
        assert loaded[0] == result
        assert loaded[1].error == "agent: Y"
        assert store.read_meta().tasks == ["t1", "t2"]
    assert trajectory_path(tmp_path, "a/b", 2) == tmp_path / "trajectories" / "a_b" / "2.jsonl"
    with pytest.raises(FileNotFoundError):
        RunStore.open_existing(tmp_path / "nowhere")


def test_summary_statistics() -> None:
    results = [
        row("t1", 0, True, steps=2, tool_calls=4, tool_errors=1, latency_ms=10, metrics={"m": 1.0}),
        row(
            "t1",
            1,
            False,
            steps=4,
            tool_calls=4,
            tool_errors=1,
            latency_ms=20,
            failure_label="loop",
            stop_reason="max_steps",
        ),
        row("t2", 0, True, steps=6, latency_ms=30, category="d", metrics={"m": 0.0}),
        row(
            "t2",
            1,
            False,
            steps=8,
            latency_ms=40,
            category="d",
            error="agent: boom",
            failure_label="agent_error",
            stop_reason="error",
        ),
    ]
    summary = summarise(meta(), results)
    assert summary.metrics.success_rate.mean == 0.5
    assert summary.metrics.success_rate.n == 4
    assert summary.metrics.steps_per_task.mean == 5.0
    assert summary.metrics.steps_per_task.ci_low < 5.0 < summary.metrics.steps_per_task.ci_high
    assert summary.metrics.tool_error_rate.mean == 0.25
    assert summary.metrics.tool_error_rate.n == 8
    assert summary.metrics.latency_ms.p50 == 25.0
    assert summary.extra_metrics["m"].n == 2
    assert summary.by_category["c"].success_rate.n == 2
    assert summary.counts.model_dump() == {
        "expected": 4,
        "completed": 4,
        "passed": 2,
        "failed": 2,
        "errored": 1,
    }
    assert summary.failure_taxonomy == {"agent_error": 1, "loop": 1}
    assert summary.stop_reasons == {"completed": 2, "error": 1, "max_steps": 1}
    assert summarise(meta(), results) == summary


def test_summary_of_an_empty_run_is_all_zeros() -> None:
    summary = summarise(meta(), [])
    assert summary.metrics.success_rate == MetricSummary()
    assert summary.metrics.latency_ms.p99 == 0.0
    assert summary.counts.completed == 0


def test_summary_reads_like_a_mapping_and_like_an_object() -> None:
    summary = summarise(meta(), [row("t1", 0, True)])
    assert summary["metrics"]["success_rate"]["mean"] == summary.metrics.success_rate.mean == 1.0
    assert summary.metrics["latency_ms"]["p50"] == 0.0
    assert "metrics" in summary
    assert "nope" not in summary
    assert summary.get("nope", 3) == 3
    assert summary.get("suite") == "s"
    assert set(summary.metrics.success_rate.keys()) == {"mean", "ci_low", "ci_high", "n"}
    assert dict(summary.metrics.success_rate)["n"] == 1
    with pytest.raises(KeyError):
        summary["nope"]
    assert (
        Summary.model_validate(json.loads(json.dumps(summary.model_dump(mode="json")))) == summary
    )


def test_cost_per_success_counts_failed_spend_and_handles_no_success() -> None:
    results = [
        row("t", 0, True, usage={"cost_usd": 0.10}),
        row("t", 1, False, usage={"cost_usd": 0.30}),
        row("t", 2, True, usage={"cost_usd": 0.20}),
        row("t", 3, True, usage={"cost_usd": 0.20}),
    ]
    metric = cost_per_success(results, seed=1)
    assert metric.mean == pytest.approx(0.8 / 3)
    assert metric.n == 3
    assert metric.ci_low <= metric.mean <= metric.ci_high
    assert cost_per_success(results[1:2], seed=1) == MetricSummary()
    free = cost_per_success([row("t", 0, True)], seed=1)
    assert (free.mean, free.n) == (0.0, 1)


def test_metric_seeds_differ_by_name_and_run_seed() -> None:
    assert metric_seed(0, "a") != metric_seed(0, "b")
    assert metric_seed(0, "a") != metric_seed(1, "a")
    assert metric_seed(0, "a") == metric_seed(0, "a")


def test_span_assignment_keeps_adapter_ids_and_parents_tools_to_model_calls() -> None:
    trace = trace_id_for("run", "task", 0)
    assert len(trace) == 32
    assert len(span_id_for(trace, "x")) == 16
    assert trace != trace_id_for("run", "task", 1)
    trajectory = Trajectory(
        task_id="t",
        agent="a",
        events=[
            Event(kind="message", step=0, started_at=0, role="user", content="go"),
            Event(kind="model_call", step=0, started_at=0, span_id="aaaaaaaaaaaaaaaa"),
            Event(kind="tool_call", step=0, started_at=0, tool="x"),
            Event(
                kind="tool_call", step=0, started_at=0, tool="y", parent_span_id="bbbbbbbbbbbbbbbb"
            ),
            Event(kind="model_call", step=1, started_at=0),
            Event(kind="tool_call", step=1, started_at=0, tool="z"),
            Event(kind="error", step=2, started_at=0, content="boom"),
        ],
    )
    assign_spans(trajectory, trace)
    root = trajectory.metadata["root_span_id"]
    message, first, tool_x, tool_y, second, tool_z, error = trajectory.events
    assert message.parent_span_id == root
    assert first.span_id == "aaaaaaaaaaaaaaaa"
    assert first.parent_span_id == root
    assert tool_x.parent_span_id == "aaaaaaaaaaaaaaaa"
    assert tool_y.parent_span_id == "bbbbbbbbbbbbbbbb"
    assert tool_z.parent_span_id == second.span_id
    assert error.parent_span_id == root
    assert len({e.span_id for e in trajectory.events}) == 7
    assert count_events(trajectory).steps == 2
    assert count_events(trajectory).tool_calls == 3


def test_usage_and_cost_filling() -> None:
    from_events = Trajectory(
        task_id="t",
        agent="a",
        model="claude-sonnet-5-5",
        events=[
            Event(
                kind="model_call",
                step=0,
                started_at=0,
                usage=Usage(input_tokens=1000, output_tokens=100),
            ),
            Event(
                kind="model_call",
                step=1,
                started_at=0,
                model="claude-haiku-5-5",
                usage=Usage(
                    input_tokens=1000,
                    output_tokens=100,
                    cache_read_tokens=10_000,
                    cache_write_tokens=1000,
                ),
            ),
        ],
    )
    fill_usage_and_cost(from_events)
    assert from_events.usage.input_tokens == 2000
    sonnet = (1000 * 2.0 + 100 * 10.0) / 1e6
    haiku = (1000 * 0.10 + 100 * 0.50 + 10_000 * 0.01 + 1000 * 0.125) / 1e6
    assert from_events.usage.cost_usd == pytest.approx(sonnet + haiku)
    assert "unpriced_model" not in from_events.metadata

    reported = Trajectory(
        task_id="t", agent="a", model="claude-opus-5-5", usage=Usage(input_tokens=10, cost_usd=9.0)
    )
    fill_usage_and_cost(reported)
    assert reported.usage.cost_usd == 9.0

    dated = Trajectory(
        task_id="t",
        agent="a",
        model="claude-opus-5-5-20261101",
        usage=Usage(input_tokens=1_000_000),
    )
    fill_usage_and_cost(dated)
    assert dated.usage.cost_usd == pytest.approx(4.0)

    unknown = Trajectory(task_id="t", agent="a", usage=Usage(input_tokens=10))
    fill_usage_and_cost(unknown)
    assert unknown.usage.cost_usd == 0.0
    assert unknown.metadata["unpriced_model"] == "unknown"
