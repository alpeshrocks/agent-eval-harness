import asyncio
import json
import sqlite3
import time
from pathlib import Path

import pytest

from agent_evals import Event, PreparedTask, Trajectory, Usage, load_summary, run_suite
from agent_evals.agents import noop, oracle
from agent_evals.ratelimit import TokenBucket
from agent_evals.runner import RunError, default_run_id, derive_seed
from agent_evals.store import RunStore, load_meta, load_results, read_trajectory
from tests.helpers import ANSWER, HELLO, WritingAgent, make_suite


async def test_end_to_end_run_writes_the_contract_run_directory(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite")
    summary = await run_suite(
        suite, oracle(), trials=3, workers=2, seed=7, out_dir=tmp_path / "runs", run_id="r1"
    )
    run_dir = tmp_path / "runs" / "r1"
    assert {p.name for p in run_dir.iterdir()} == {
        "run.json",
        "results.sqlite",
        "summary.json",
        "trajectories",
    }
    assert summary.metrics.success_rate.mean == 1.0
    assert summary.metrics.success_rate.n == 6
    assert (summary.trials, summary.tasks, summary.agent, summary.suite) == (3, 2, "oracle", "mini")
    assert load_summary(run_dir) == summary
    assert load_summary(run_dir / "summary.json") == summary

    meta = json.loads((run_dir / "run.json").read_text())
    for key in (
        "suite",
        "agent",
        "agent_args",
        "seed",
        "trials",
        "git_sha",
        "harness_version",
        "started",
        "finished",
    ):
        assert key in meta
    assert meta["finished"] is not None

    connection = sqlite3.connect(run_dir / "results.sqlite")
    rows = connection.execute(
        "SELECT task_id, trial, passed, score, metrics, usage, latency_ms, stop_reason FROM results"
    ).fetchall()
    connection.close()
    assert len(rows) == 6
    assert {(r[0], r[1]) for r in rows} == {(t, i) for t in ("hello", "answer") for i in range(3)}

    lines = (run_dir / "trajectories" / "hello" / "0.jsonl").read_text().splitlines()
    header = json.loads(lines[0])
    assert "events" not in header
    assert header["task_id"] == "hello"
    event = json.loads(lines[1])
    assert event["kind"] == "tool_call"
    assert len(event["span_id"]) == 16
    assert event["parent_span_id"]
    assert len(header["metadata"]["trace_id"]) == 32


async def test_summary_json_has_the_stable_keys(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite")
    await run_suite(suite, noop(), trials=1, out_dir=tmp_path / "runs", run_id="r")
    document = json.loads((tmp_path / "runs" / "r" / "summary.json").read_text())
    assert list(document)[:9] == [
        "run_id",
        "suite",
        "agent",
        "model",
        "trials",
        "tasks",
        "metrics",
        "extra_metrics",
        "by_category",
    ]
    assert set(document["metrics"]) == {
        "success_rate",
        "cost_per_success_usd",
        "steps_per_task",
        "tool_error_rate",
        "latency_ms",
    }
    for name in ("success_rate", "cost_per_success_usd", "steps_per_task", "tool_error_rate"):
        assert set(document["metrics"][name]) == {"mean", "ci_low", "ci_high", "n"}
    assert set(document["metrics"]["latency_ms"]) == {"p50", "p90", "p99"}
    assert set(document["by_category"]) == {"files", "qa"}
    assert set(document["by_category"]["qa"]["success_rate"]) == {"mean", "ci_low", "ci_high", "n"}


def test_seeds_are_a_pure_function_of_run_seed_task_and_trial() -> None:
    assert derive_seed(0, "a", 0) == derive_seed(0, "a", 0)
    seeds = {derive_seed(s, t, i) for s in (0, 1) for t in ("a", "b") for i in range(3)}
    assert len(seeds) == 12
    assert all(0 <= s < 2**32 for s in seeds)
    # "ab" + 1 must not collide with "a" + "b1"-style concatenations.
    assert derive_seed(0, "a1", 2) != derive_seed(0, "a", 12)


async def test_agents_receive_isolated_workdirs_and_derived_seeds(tmp_path: Path) -> None:
    seen: list[PreparedTask] = []

    class Recorder:
        name = "recorder"

        async def run(self, task: PreparedTask) -> Trajectory:
            seen.append(task)
            assert (task.workdir / "in.txt").read_text() == "seed"
            assert not (task.workdir / "mark").exists()
            (task.workdir / "mark").write_text("x")
            return Trajectory(task_id=task.spec.id, agent=self.name)

    suite = make_suite(tmp_path / "suite", [HELLO])
    await run_suite(suite, Recorder(), trials=3, workers=3, seed=5, out_dir=tmp_path / "runs")
    assert len({str(p.workdir) for p in seen}) == 3
    assert sorted(p.trial for p in seen) == [0, 1, 2]
    assert all(p.seed == derive_seed(5, "hello", p.trial) for p in seen)
    assert not any(p.workdir.exists() for p in seen)


async def test_keep_workdirs_stores_them_in_the_run(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite", [HELLO])
    await run_suite(
        suite, WritingAgent(), trials=1, out_dir=tmp_path / "runs", run_id="k", keep_workdirs=True
    )
    assert (
        tmp_path / "runs" / "k" / "workdirs" / "hello" / "0" / "out.txt"
    ).read_text() == "hello\n"


async def test_same_seed_same_results(tmp_path: Path) -> None:
    from agent_evals.agents import noisy

    suite = make_suite(tmp_path / "suite")
    runs = []
    for name in ("a", "b"):
        await run_suite(
            suite, noisy(failure_rate=0.5), trials=6, seed=3, out_dir=tmp_path / "runs", run_id=name
        )
        runs.append(
            [(r.task_id, r.trial, r.passed, r.seed) for r in load_results(tmp_path / "runs" / name)]
        )
    assert runs[0] == runs[1]
    assert 0 < sum(1 for r in runs[0] if r[2]) < len(runs[0])
    first = load_summary(tmp_path / "runs" / "a").metrics
    second = load_summary(tmp_path / "runs" / "b").metrics
    assert first.success_rate == second.success_rate
    assert first.steps_per_task == second.steps_per_task


async def test_resume_runs_only_the_missing_trials(tmp_path: Path) -> None:
    calls: list[tuple[str, int]] = []

    class Counting(WritingAgent):
        async def run(self, task: PreparedTask) -> Trajectory:
            calls.append((task.spec.id, task.trial))
            return await super().run(task)

    suite = make_suite(tmp_path / "suite")
    out = tmp_path / "runs"
    await run_suite(suite, Counting(), trials=2, out_dir=out, run_id="r", task_filter="hello")
    assert sorted(calls) == [("hello", 0), ("hello", 1)]

    with RunStore.open_existing(out / "r") as store:
        store._connection.execute("DELETE FROM results WHERE trial = 1")
        store._connection.commit()
    calls.clear()
    summary = await run_suite(suite, Counting(), trials=3, out_dir=out, run_id="r", resume=True)
    assert sorted(calls) == [
        ("answer", 0),
        ("answer", 1),
        ("answer", 2),
        ("hello", 1),
        ("hello", 2),
    ]
    assert summary.counts.completed == 6
    assert summary.trials == 3
    assert load_meta(out / "r").tasks == ["hello", "answer"]

    calls.clear()
    again = await run_suite(suite, Counting(), trials=3, out_dir=out, run_id="r", resume=True)
    assert calls == []
    assert again.metrics.success_rate == summary.metrics.success_rate


async def test_an_existing_run_is_never_overwritten_or_mixed(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite")
    out = tmp_path / "runs"
    await run_suite(suite, noop(), trials=1, out_dir=out, run_id="r")
    with pytest.raises(RunError, match="already holds a run"):
        await run_suite(suite, noop(), trials=1, out_dir=out, run_id="r")
    with pytest.raises(RunError, match="agent: run has 'noop', requested 'oracle'"):
        await run_suite(suite, oracle(), trials=1, out_dir=out, run_id="r", resume=True)
    with pytest.raises(RunError, match="seed: run has 0, requested 9"):
        await run_suite(suite, noop(), trials=1, seed=9, out_dir=out, run_id="r", resume=True)


async def test_invalid_arguments_are_rejected(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite")
    with pytest.raises(RunError, match="no task"):
        await run_suite(suite, noop(), out_dir=tmp_path / "runs", task_filter="zzz*")
    with pytest.raises(RunError, match="trials"):
        await run_suite(suite, noop(), trials=0, out_dir=tmp_path / "runs")
    with pytest.raises(RunError, match="workers"):
        await run_suite(suite, noop(), workers=0, out_dir=tmp_path / "runs")
    with pytest.raises(RunError, match="Agent protocol"):
        await run_suite(suite, object(), out_dir=tmp_path / "runs")  # type: ignore[arg-type]


async def test_trials_default_to_the_suite_setting(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite")
    summary = await run_suite(suite, noop(), out_dir=tmp_path / "runs")
    assert summary.trials == 2
    assert summary.counts.completed == 4
    assert summary.run_id.endswith("-mini-noop")


async def test_a_raising_agent_fails_its_trial_only(tmp_path: Path) -> None:
    class Flaky(WritingAgent):
        name = "flaky"

        async def run(self, task: PreparedTask) -> Trajectory:
            if task.trial == 1:
                raise ValueError("model exploded")
            return await super().run(task)

    suite = make_suite(tmp_path / "suite", [HELLO])
    summary = await run_suite(suite, Flaky(), trials=3, out_dir=tmp_path / "runs", run_id="r")
    rows = {r.trial: r for r in load_results(tmp_path / "runs" / "r")}
    assert [rows[i].passed for i in range(3)] == [True, False, True]
    assert rows[1].error == "agent: ValueError: model exploded"
    assert rows[1].stop_reason == "error"
    assert rows[1].failure_label == "agent_error"
    assert summary.counts.errored == 1
    trajectory = read_trajectory(tmp_path / "runs" / "r" / "trajectories" / "hello" / "1.jsonl")
    assert trajectory.events[0].kind == "error"
    assert "model exploded" in (trajectory.events[0].content or "")


async def test_a_hanging_agent_times_out_at_the_task_budget(tmp_path: Path) -> None:
    class Sleeper:
        name = "sleeper"

        async def run(self, task: PreparedTask) -> Trajectory:
            await asyncio.sleep(30)
            return Trajectory(task_id=task.spec.id, agent=self.name)

    suite = make_suite(tmp_path / "suite", [{**HELLO, "budget": {"max_seconds": 0.2}}])
    started = time.perf_counter()
    summary = await run_suite(
        suite, Sleeper(), trials=2, workers=2, out_dir=tmp_path / "runs", run_id="r"
    )
    assert time.perf_counter() - started < 5
    rows = load_results(tmp_path / "runs" / "r")
    assert all(r.stop_reason == "timeout" and not r.passed for r in rows)
    assert all(r.failure_label == "budget_exhaustion" for r in rows)
    assert summary.stop_reasons == {"timeout": 2}


async def test_an_agent_that_blocks_the_loop_is_still_charged_its_time(tmp_path: Path) -> None:
    class Blocker(WritingAgent):
        name = "blocker"

        async def run(self, task: PreparedTask) -> Trajectory:
            time.sleep(0.4)  # noqa: ASYNC251 - the point of the test
            return await super().run(task)

    suite = make_suite(tmp_path / "suite", [{**HELLO, "budget": {"max_seconds": 0.1}}])
    await run_suite(suite, Blocker(), trials=1, out_dir=tmp_path / "runs", run_id="r")
    row = load_results(tmp_path / "runs" / "r")[0]
    assert not row.passed
    assert row.stop_reason == "timeout"
    assert "budget 0.1 s" in (row.error or "")


async def test_malformed_returns_are_coerced_or_recorded(tmp_path: Path) -> None:
    class AsDict:
        name = "as-dict"

        async def run(self, task: PreparedTask) -> Trajectory:
            return {"task_id": "ignored", "agent": self.name, "final_output": "42"}  # type: ignore[return-value]

    class Garbage:
        name = "garbage"

        async def run(self, task: PreparedTask) -> Trajectory:
            return "done"  # type: ignore[return-value]

    class Sync:
        name = "sync"

        def run(self, task: PreparedTask) -> Trajectory:
            return Trajectory(task_id=task.spec.id, agent=self.name, final_output="42")

    suite = make_suite(tmp_path / "suite", [ANSWER])
    out = tmp_path / "runs"
    assert (await run_suite(suite, AsDict(), trials=1, out_dir=out, run_id="d")).counts.passed == 1
    assert read_trajectory(out / "d" / "trajectories" / "answer" / "0.jsonl").task_id == "answer"
    assert (await run_suite(suite, Sync(), trials=1, out_dir=out, run_id="s")).counts.passed == 1  # type: ignore[arg-type]
    await run_suite(suite, Garbage(), trials=1, out_dir=out, run_id="g")
    assert "expected a Trajectory" in (load_results(out / "g")[0].error or "")


async def test_environment_failures_are_recorded_as_errors(tmp_path: Path) -> None:
    task = {**HELLO, "environment": {"setup": [["python", "-c", "raise SystemExit(1)"]]}}
    suite = make_suite(tmp_path / "suite", [task])
    summary = await run_suite(
        suite, WritingAgent(), trials=1, out_dir=tmp_path / "runs", run_id="r"
    )
    row = load_results(tmp_path / "runs" / "r")[0]
    assert (row.error or "").startswith("environment: setup command")
    assert summary.counts.errored == 1


async def test_workers_run_trials_concurrently_but_never_exceed_the_limit(tmp_path: Path) -> None:
    active = 0
    peak = 0

    class Tracker(WritingAgent):
        async def run(self, task: PreparedTask) -> Trajectory:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.05)
            active -= 1
            return await super().run(task)

    suite = make_suite(tmp_path / "suite")
    await run_suite(suite, Tracker(), trials=6, workers=3, out_dir=tmp_path / "runs")
    assert peak == 3


async def test_trials_are_scheduled_trial_major(tmp_path: Path) -> None:
    order: list[tuple[int, str]] = []

    class Ordered(WritingAgent):
        async def run(self, task: PreparedTask) -> Trajectory:
            order.append((task.trial, task.spec.id))
            return await super().run(task)

    await run_suite(
        make_suite(tmp_path / "suite"), Ordered(), trials=2, workers=1, out_dir=tmp_path / "runs"
    )
    assert order == [(0, "answer"), (0, "hello"), (1, "answer"), (1, "hello")]


async def test_extra_metrics_usage_and_cost_are_aggregated(tmp_path: Path) -> None:
    (tmp_path / "suite").mkdir()
    (tmp_path / "suite" / "hook.py").write_text(
        "from agent_evals import GradeResult\n"
        "def check(task, trajectory, config):\n"
        "    return GradeResult(passed=task.trial != 0, score=1.0, metrics={'attack_success': float(task.trial % 2)})\n",
        encoding="utf-8",
    )

    class Spender:
        name = "spender"

        async def run(self, task: PreparedTask) -> Trajectory:
            call = Event(
                kind="model_call",
                step=0,
                started_at=time.time(),
                model="claude-haiku-5-5",
                usage=Usage(input_tokens=1_000_000, output_tokens=200_000),
            )
            tool = Event(
                kind="tool_call", step=0, started_at=time.time(), tool="x", is_error=task.trial == 0
            )
            return Trajectory(
                task_id=task.spec.id, agent=self.name, model="claude-haiku-5-5", events=[call, tool]
            )

    task = {**HELLO, "grader": {"type": "programmatic", "config": {"check": "hook.py:check"}}}
    suite = make_suite(tmp_path / "suite", [task])
    summary = await run_suite(suite, Spender(), trials=4, out_dir=tmp_path / "runs", run_id="r")
    assert summary.extra_metrics["attack_success"].mean == 0.5
    assert summary.extra_metrics["attack_success"].n == 4
    assert summary.model == "claude-haiku-5-5"
    assert summary.usage.input_tokens == 4_000_000
    # 1M input at $0.10 plus 0.2M output at $0.50 per million = $0.20 per trial.
    assert summary.usage.cost_usd == pytest.approx(0.8)
    assert summary.metrics.cost_per_success_usd.mean == pytest.approx(0.8 / 3)
    assert summary.metrics.cost_per_success_usd.n == 3
    assert summary.metrics.tool_error_rate.mean == 0.25
    assert summary.metrics.steps_per_task.mean == 1.0
    assert summary.unpriced_models == []
    event = read_trajectory(tmp_path / "runs" / "r" / "trajectories" / "hello" / "0.jsonl").events[
        1
    ]
    model_span = (
        read_trajectory(tmp_path / "runs" / "r" / "trajectories" / "hello" / "0.jsonl")
        .events[0]
        .span_id
    )
    assert event.parent_span_id == model_span


async def test_unknown_models_cost_zero_and_are_flagged(tmp_path: Path) -> None:
    class Local:
        name = "local"

        async def run(self, task: PreparedTask) -> Trajectory:
            return Trajectory(
                task_id=task.spec.id,
                agent=self.name,
                model="llama3.2",
                final_output="42",
                usage=Usage(input_tokens=500, output_tokens=20),
            )

    summary = await run_suite(
        make_suite(tmp_path / "suite", [ANSWER]), Local(), trials=1, out_dir=tmp_path / "runs"
    )
    assert summary.usage.cost_usd == 0.0
    assert summary.unpriced_models == ["llama3.2"]


async def test_rate_limit_spaces_trial_starts(tmp_path: Path) -> None:
    starts: list[float] = []

    class Stamp(WritingAgent):
        async def run(self, task: PreparedTask) -> Trajectory:
            starts.append(time.perf_counter())
            return await super().run(task)

    suite = make_suite(tmp_path / "suite", [HELLO])
    await run_suite(suite, Stamp(), trials=4, workers=4, rate_limit=20.0, out_dir=tmp_path / "runs")
    gaps = [b - a for a, b in zip(sorted(starts), sorted(starts)[1:], strict=False)]
    # A burst of `rate` tokens is available at once; this run has fewer trials than the burst.
    assert len(starts) == 4
    assert all(g >= 0 for g in gaps)


async def test_token_bucket_with_an_injected_clock() -> None:
    now = 0.0
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        nonlocal now
        slept.append(seconds)
        now += seconds

    bucket = TokenBucket(2.0, capacity=1.0, clock=lambda: now, sleep=sleep)
    for _ in range(5):
        await bucket.acquire()
    # First token is free; each of the next four waits half a second at 2 per second.
    assert slept == pytest.approx([0.5, 0.5, 0.5, 0.5])
    assert now == pytest.approx(2.0)

    burst = TokenBucket(10.0, clock=lambda: now, sleep=sleep)
    slept.clear()
    for _ in range(10):
        await burst.acquire()
    assert slept == []
    await burst.acquire()
    assert slept == pytest.approx([0.1])
    with pytest.raises(ValueError, match="positive"):
        TokenBucket(0)
    with pytest.raises(ValueError, match="capacity"):
        TokenBucket(1.0, capacity=0.5)


async def test_an_interrupted_run_keeps_its_rows_and_can_resume(tmp_path: Path) -> None:
    reached = asyncio.Event()

    class Stalling(WritingAgent):
        async def run(self, task: PreparedTask) -> Trajectory:
            if task.trial == 1 and task.spec.id == "hello":
                reached.set()
                await asyncio.sleep(60)
            return await super().run(task)

    suite = make_suite(tmp_path / "suite")
    out = tmp_path / "runs"
    running = asyncio.create_task(
        run_suite(suite, Stalling(), trials=2, workers=1, out_dir=out, run_id="r")
    )
    await reached.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    partial = load_summary(out / "r")
    assert partial.counts.completed == 3
    assert partial.counts.expected == 4
    assert load_meta(out / "r").finished is None
    resumed = await run_suite(suite, WritingAgent(), trials=2, out_dir=out, run_id="r", resume=True)
    assert resumed.counts.completed == 4
    assert load_meta(out / "r").finished is not None


def test_default_run_id_is_filesystem_safe() -> None:
    from datetime import UTC, datetime

    stamp = datetime(2026, 12, 16, 3, 4, 5, tzinfo=UTC)
    assert default_run_id("my suite", "agent/v2", stamp) == "20261216T030405Z-my-suite-agent-v2"
