"""Asynchronous runner: tasks x trials through an agent, graded and stored.

One trial is one unit of failure. Whatever goes wrong inside it (the
environment cannot be built, the agent raises, hangs or returns something that
is not a trajectory, the grader breaks) becomes a failed row with a recorded
reason, and the run carries on.
"""

import asyncio
import contextlib
import hashlib
import inspect
import logging
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_evals import __version__
from agent_evals.environment import (
    CommandRunner,
    EnvironmentSetupError,
    TrialEnvironment,
    container_name,
    open_environment,
    resolve_fixtures,
    run_command,
)
from agent_evals.graders import grade
from agent_evals.graders.rubric import Judge
from agent_evals.ratelimit import TokenBucket
from agent_evals.store import RunMeta, RunStore, TrialResult
from agent_evals.suite import Suite, safe_name
from agent_evals.summary import Summary, summarise, write_summary
from agent_evals.taxonomy import label_failure
from agent_evals.trace import assign_spans, count_events, fill_usage_and_cost, trace_id_for
from agent_evals.types import Agent, Event, GradeResult, PreparedTask, Task, Trajectory

logger = logging.getLogger(__name__)


class RunError(RuntimeError):
    """The run could not start (existing directory, incompatible resume, empty selection)."""


def _portable_path(path: Path) -> str:
    """Relative to the working directory when possible, so run.json carries no home directory."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def derive_seed(run_seed: int, task_id: str, trial: int) -> int:
    """Seed for one trial: a pure function of the run seed, task identifier and trial index.

    32 bits so that it is accepted by every common generator, NumPy included.
    """
    digest = hashlib.sha256(f"{run_seed}\x00{task_id}\x00{trial}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def default_run_id(suite: str, agent: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{suite}-{agent}").strip("-")
    return f"{stamp}-{slug}"


def git_sha(cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() or None if completed.returncode == 0 else None


def coerce_trajectory(value: Any) -> Trajectory:
    """Accept a ``Trajectory``, a look-alike model from another package, or a mapping."""
    if isinstance(value, Trajectory):
        return value
    if isinstance(value, Mapping):
        return Trajectory.model_validate(dict(value))
    if hasattr(value, "model_dump"):
        return Trajectory.model_validate(value.model_dump())
    raise TypeError(f"agent returned {type(value).__name__}; expected a Trajectory")


def _failure_trajectory(
    task: Task, agent_name: str, stop_reason: str, message: str, started_at: float
) -> Trajectory:
    return Trajectory.model_validate(
        {
            "task_id": task.id,
            "agent": agent_name,
            "stop_reason": stop_reason,
            "events": [
                Event(kind="error", step=0, started_at=started_at, content=message).model_dump()
            ],
        }
    )


@dataclass
class _Context:
    suite: Suite
    agent: Agent
    agent_name: str
    run_id: str
    run_seed: int
    run_dir: Path
    store: RunStore
    judge: Judge | None
    limiter: TokenBucket | None
    keep_workdirs: bool
    use_docker: bool
    command_runner: CommandRunner
    on_result: Callable[[TrialResult], None] | None


async def _invoke_agent(agent: Agent, prepared: PreparedTask, limit_seconds: float) -> Trajectory:
    outcome: Any = agent.run(prepared)
    if inspect.isawaitable(outcome):
        outcome = await asyncio.wait_for(outcome, timeout=limit_seconds)
    return coerce_trajectory(outcome)


async def _run_trial(ctx: _Context, task: Task, trial: int) -> TrialResult:
    seed = derive_seed(ctx.run_seed, task.id, trial)
    if ctx.limiter is not None:
        await ctx.limiter.acquire()
    if ctx.keep_workdirs:
        workdir = ctx.run_dir / "workdirs" / safe_name(task.id) / str(trial)
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="evals-")).resolve()

    started_at = time.time()
    environment: TrialEnvironment | None = None
    error: str | None = None
    grade_result: GradeResult | None = None
    latency_ms = 0.0
    try:
        try:
            source = ctx.suite.sources.get(task.id)
            fixtures = resolve_fixtures(task.environment, source, ctx.suite.root)
            environment = await asyncio.to_thread(
                open_environment,
                task,
                workdir,
                fixtures_dir=fixtures,
                container=container_name(ctx.run_id, task.id, trial),
                use_docker=ctx.use_docker,
                runner=ctx.command_runner,
            )
        except (EnvironmentSetupError, OSError) as exc:
            error = f"environment: {exc}"
            trajectory = _failure_trajectory(task, ctx.agent_name, "error", error, started_at)
        else:
            prepared = PreparedTask(
                spec=task, workdir=workdir, trial=trial, seed=seed, container=environment.container
            )
            limit = task.budget.max_seconds
            started_at = time.time()
            clock_start = time.perf_counter()
            try:
                trajectory = await _invoke_agent(ctx.agent, prepared, limit)
            except TimeoutError:
                error = f"timeout: the agent exceeded the wall-clock budget of {limit:g} s"
                trajectory = _failure_trajectory(task, ctx.agent_name, "timeout", error, started_at)
            except Exception as exc:
                logger.warning("agent failed on %s trial %d: %r", task.id, trial, exc)
                error = f"agent: {type(exc).__name__}: {exc}"
                trajectory = _failure_trajectory(task, ctx.agent_name, "error", error, started_at)
            latency_ms = (time.perf_counter() - clock_start) * 1000.0
            if error is None and latency_ms > limit * 1000.0:
                # An adapter that blocks the event loop cannot be cancelled in
                # flight, so the budget is applied to the measured duration too.
                error = f"timeout: the agent took {latency_ms / 1000.0:.1f} s, budget {limit:g} s"
                trajectory.stop_reason = "timeout"
            if error is None:
                grade_result = await grade(
                    prepared,
                    trajectory,
                    judge=ctx.judge,
                    base_dirs=tuple(
                        p for p in (source.parent if source else None, ctx.suite.root) if p
                    ),
                    runner=ctx.command_runner,
                )
    finally:
        if environment is not None:
            await asyncio.to_thread(environment.close)
        if not ctx.keep_workdirs:
            shutil.rmtree(workdir, ignore_errors=True)

    trajectory.task_id = task.id
    trajectory.metadata.setdefault("trial", trial)
    trajectory.metadata.setdefault("seed", seed)
    assign_spans(trajectory, trace_id_for(ctx.run_id, task.id, trial))
    fill_usage_and_cost(trajectory)
    if grade_result is None:
        grade_result = GradeResult(passed=False, details={"error": error})
    elif "grader_error" in grade_result.details:
        error = f"grader: {grade_result.details['grader_error']}"
    details = dict(grade_result.details)
    if "unpriced_model" in trajectory.metadata:
        details["unpriced_model"] = trajectory.metadata["unpriced_model"]
    counts = count_events(trajectory)
    label = None if grade_result.passed else label_failure(trajectory, task, error=error)
    if label is not None:
        trajectory.metadata["failure_label"] = label
    ctx.store.write_trajectory(trajectory, trial)
    result = TrialResult(
        task_id=task.id,
        trial=trial,
        category=task.category,
        seed=seed,
        passed=grade_result.passed,
        score=grade_result.score,
        metrics=grade_result.metrics,
        details=details,
        usage=trajectory.usage,
        latency_ms=latency_ms,
        steps=counts.steps,
        tool_calls=counts.tool_calls,
        tool_errors=counts.tool_errors,
        stop_reason=trajectory.stop_reason,
        model=trajectory.model,
        error=error,
        failure_label=label,
        started_at=started_at,
    )
    ctx.store.insert(result)
    if ctx.on_result is not None:
        ctx.on_result(result)
    return result


def _check_resume(existing: RunMeta, suite: Suite, agent_name: str, seed: int) -> None:
    mismatches = [
        f"{field}: run has {old!r}, requested {new!r}"
        for field, old, new in (
            ("suite", existing.suite, suite.name),
            ("agent", existing.agent, agent_name),
            ("seed", existing.seed, seed),
        )
        if old != new
    ]
    if mismatches:
        raise RunError(
            "cannot resume a run with a different configuration: " + "; ".join(mismatches)
        )


async def run_suite(
    suite: Suite,
    agent: Agent,
    trials: int | None = None,
    workers: int = 4,
    seed: int = 0,
    out_dir: Path | str = Path("runs"),
    run_id: str | None = None,
    *,
    resume: bool = False,
    rate_limit: float | None = None,
    task_filter: str | None = None,
    agent_spec: str | None = None,
    agent_args: Mapping[str, Any] | None = None,
    judge: Judge | None = None,
    keep_workdirs: bool = False,
    use_docker: bool = True,
    on_result: Callable[[TrialResult], None] | None = None,
    command_runner: CommandRunner = run_command,
) -> Summary:
    """Run every selected task ``trials`` times and return the summary written to disk.

    With ``resume=True`` and an existing run directory, only the missing
    ``(task, trial)`` keys are executed; the summary always covers every stored
    row. ``trials`` defaults to the suite's own default.
    """
    if not hasattr(agent, "run"):
        raise RunError(
            f"{type(agent).__name__} does not satisfy the Agent protocol (no run method)"
        )
    agent_name = str(getattr(agent, "name", type(agent).__name__))
    n_trials = trials if trials is not None else suite.trials
    if n_trials < 1:
        raise RunError("trials must be at least 1")
    if workers < 1:
        raise RunError("workers must be at least 1")
    tasks = suite.select(task_filter)
    if not tasks:
        raise RunError(f"no task in suite {suite.name!r} matches filter {task_filter!r}")

    identifier = run_id or default_run_id(suite.name, agent_name)
    run_dir = Path(out_dir) / identifier
    exists = (run_dir / "results.sqlite").is_file()
    if exists and not resume:
        raise RunError(
            f"{run_dir} already holds a run; pass --resume to continue it or choose a new id"
        )

    store = RunStore(run_dir)
    try:
        if exists and (run_dir / "run.json").is_file():
            previous = store.read_meta()
            _check_resume(previous, suite, agent_name, seed)
            task_ids = list(dict.fromkeys([*previous.tasks, *(t.id for t in tasks)]))
            meta = previous.model_copy(
                update={
                    "trials": max(previous.trials, n_trials),
                    "tasks": task_ids,
                    "finished": None,
                }
            )
        else:
            meta = RunMeta(
                run_id=identifier,
                suite=suite.name,
                suite_path=_portable_path(suite.root),
                agent=agent_name,
                agent_spec=agent_spec,
                agent_args=dict(agent_args or {}),
                seed=seed,
                trials=n_trials,
                tasks=[t.id for t in tasks],
                task_filter=task_filter,
                workers=workers,
                rate_limit=rate_limit,
                git_sha=git_sha(),
                harness_version=__version__,
                started=datetime.now(UTC).isoformat(timespec="seconds"),
            )
        store.write_meta(meta)

        done = store.completed()
        queue: asyncio.Queue[tuple[Task, int]] = asyncio.Queue()
        # Trial-major order: an interrupted run has covered every task evenly.
        for trial in range(n_trials):
            for task in tasks:
                if (task.id, trial) not in done:
                    queue.put_nowait((task, trial))

        ctx = _Context(
            suite=suite,
            agent=agent,
            agent_name=agent_name,
            run_id=identifier,
            run_seed=seed,
            run_dir=run_dir,
            store=store,
            judge=judge,
            limiter=TokenBucket(rate_limit) if rate_limit else None,
            keep_workdirs=keep_workdirs,
            use_docker=use_docker,
            command_runner=command_runner,
            on_result=on_result,
        )

        async def worker() -> None:
            while True:
                try:
                    task, trial = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                await _run_trial(ctx, task, trial)

        pending = [
            asyncio.create_task(worker()) for _ in range(min(workers, max(1, queue.qsize())))
        ]
        finished_cleanly = False
        try:
            await asyncio.gather(*pending)
            finished_cleanly = True
        finally:
            for item in pending:
                item.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.gather(*pending, return_exceptions=True)
            if finished_cleanly:
                meta = meta.model_copy(
                    update={"finished": datetime.now(UTC).isoformat(timespec="seconds")}
                )
                store.write_meta(meta)
            # Written even when interrupted, so a partial run is still reportable.
            summary = summarise(meta, store.results())
            write_summary(run_dir, summary)
        return summary
    finally:
        store.close()
