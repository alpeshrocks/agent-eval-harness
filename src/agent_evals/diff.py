"""Compare two runs: which tasks flipped, and is the change larger than the noise?

Tasks are the unit of comparison. Trials of one task are correlated, so deltas
are estimated with a paired bootstrap over tasks rather than by pooling trials,
which would overstate the evidence.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agent_evals.stats import mcnemar_exact, newcombe_delta, paired_bootstrap_delta, wilson_interval
from agent_evals.store import RunMeta, TrialResult, load_meta, load_results
from agent_evals.summary import metric_seed

PASS_THRESHOLD = 0.5  # a task "passes" when a strict majority of its trials pass


class TaskDelta(BaseModel):
    task_id: str
    category: str
    passes_a: int
    trials_a: int
    passes_b: int
    trials_b: int

    @property
    def rate_a(self) -> float:
        return self.passes_a / self.trials_a if self.trials_a else 0.0

    @property
    def rate_b(self) -> float:
        return self.passes_b / self.trials_b if self.trials_b else 0.0


class MetricDelta(BaseModel):
    name: str
    a: float
    b: float
    delta: float
    ci_low: float | None = None
    ci_high: float | None = None
    method: Literal["paired_bootstrap", "newcombe", "point"] = "point"

    @property
    def significant(self) -> bool | None:
        """True when the 95 percent interval excludes zero; None without an interval."""
        if self.ci_low is None or self.ci_high is None:
            return None
        return self.ci_low > 0.0 or self.ci_high < 0.0


class RunDiff(BaseModel):
    run_a: str
    run_b: str
    agent_a: str
    agent_b: str
    tasks_compared: int
    only_in_a: list[str] = Field(default_factory=list)
    only_in_b: list[str] = Field(default_factory=list)
    pass_to_fail: list[TaskDelta] = Field(default_factory=list)
    fail_to_pass: list[TaskDelta] = Field(default_factory=list)
    changed: list[TaskDelta] = Field(default_factory=list)  # rate moved without a flip
    metrics: list[MetricDelta] = Field(default_factory=list)
    mcnemar_p: float = 1.0
    significance_note: str = ""

    def metric(self, name: str) -> MetricDelta:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(name)


def _by_task(results: Sequence[TrialResult]) -> dict[str, list[TrialResult]]:
    grouped: dict[str, list[TrialResult]] = defaultdict(list)
    for result in results:
        grouped[result.task_id].append(result)
    return grouped


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _paired(
    name: str,
    tasks: Sequence[str],
    a: dict[str, list[TrialResult]],
    b: dict[str, list[TrialResult]],
    value: Callable[[TrialResult], float | None],
    seed: int,
) -> MetricDelta | None:
    pairs: list[tuple[float, float]] = []
    for task_id in tasks:
        values_a = [v for v in (value(r) for r in a[task_id]) if v is not None]
        values_b = [v for v in (value(r) for r in b[task_id]) if v is not None]
        if values_a and values_b:
            pairs.append((_mean(values_a), _mean(values_b)))
    if not pairs:
        return None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    interval = paired_bootstrap_delta(xs, ys, seed=metric_seed(seed, f"diff:{name}"))
    return MetricDelta(
        name=name,
        a=_mean(xs),
        b=_mean(ys),
        delta=interval.mean,
        ci_low=interval.ci_low,
        ci_high=interval.ci_high,
        method="paired_bootstrap",
    )


def _extra_metric(name: str) -> Callable[[TrialResult], float | None]:
    return lambda result: result.metrics.get(name)


def _note(success: MetricDelta, flips_down: int, flips_up: int, p_value: float, tasks: int) -> str:
    direction = "higher" if success.delta > 0 else "lower"
    points = abs(success.delta) * 100
    interval = f"[{(success.ci_low or 0.0) * 100:+.1f}, {(success.ci_high or 0.0) * 100:+.1f}]"
    if success.delta == 0.0 and flips_down == flips_up == 0:
        return f"No difference in success rate across {tasks} shared tasks."
    if success.significant:
        verdict = (
            f"Run B is {points:.1f} points {direction} in success rate (95% interval {interval} "
            "points, paired bootstrap over tasks). The interval excludes zero, so the change is "
            "unlikely to be noise at this sample size."
        )
    else:
        verdict = (
            f"Run B is {points:.1f} points {direction} in success rate, but the 95% interval "
            f"{interval} points includes zero: the change is not distinguishable from noise with "
            f"{tasks} tasks. Add trials or tasks before acting on it."
        )
    return (
        f"{verdict} Majority-vote flips: {flips_down} pass to fail, {flips_up} fail to pass "
        f"(exact McNemar p = {p_value:.3g})."
    )


def diff_results(
    meta_a: RunMeta,
    results_a: Sequence[TrialResult],
    meta_b: RunMeta,
    results_b: Sequence[TrialResult],
    *,
    seed: int = 0,
) -> RunDiff:
    """Compare run B (candidate) with run A (baseline) on the tasks they share."""
    a, b = _by_task(results_a), _by_task(results_b)
    shared = sorted(set(a) & set(b))
    diff = RunDiff(
        run_a=meta_a.run_id,
        run_b=meta_b.run_id,
        agent_a=meta_a.agent,
        agent_b=meta_b.agent,
        tasks_compared=len(shared),
        only_in_a=sorted(set(a) - set(b)),
        only_in_b=sorted(set(b) - set(a)),
    )
    for task_id in shared:
        delta = TaskDelta(
            task_id=task_id,
            category=a[task_id][0].category,
            passes_a=sum(1 for r in a[task_id] if r.passed),
            trials_a=len(a[task_id]),
            passes_b=sum(1 for r in b[task_id] if r.passed),
            trials_b=len(b[task_id]),
        )
        passed_a, passed_b = delta.rate_a > PASS_THRESHOLD, delta.rate_b > PASS_THRESHOLD
        if passed_a and not passed_b:
            diff.pass_to_fail.append(delta)
        elif passed_b and not passed_a:
            diff.fail_to_pass.append(delta)
        elif delta.rate_a != delta.rate_b:
            diff.changed.append(delta)
    diff.mcnemar_p = mcnemar_exact(len(diff.fail_to_pass), len(diff.pass_to_fail))

    extractors: list[tuple[str, Callable[[TrialResult], float | None]]] = [
        ("success_rate", lambda r: 1.0 if r.passed else 0.0),
        ("score", lambda r: r.score),
        ("steps_per_task", lambda r: float(r.steps)),
        ("cost_usd_per_trial", lambda r: r.usage.cost_usd),
        ("latency_ms", lambda r: r.latency_ms),
    ]
    extra_names = sorted(
        {name for r in results_a for name in r.metrics}
        & {name for r in results_b for name in r.metrics}
    )
    extractors.extend((name, _extra_metric(name)) for name in extra_names)
    for name, extractor in extractors:
        metric = _paired(name, shared, a, b, extractor, seed)
        if metric is not None:
            diff.metrics.append(metric)

    shared_set = set(shared)
    rows_a = [r for r in results_a if r.task_id in shared_set]
    rows_b = [r for r in results_b if r.task_id in shared_set]
    tools_a = wilson_interval(sum(r.tool_errors for r in rows_a), sum(r.tool_calls for r in rows_a))
    tools_b = wilson_interval(sum(r.tool_errors for r in rows_b), sum(r.tool_calls for r in rows_b))
    if tools_a.n and tools_b.n:
        pooled = newcombe_delta(tools_a, tools_b)
        diff.metrics.append(
            MetricDelta(
                name="tool_error_rate",
                a=tools_a.mean,
                b=tools_b.mean,
                delta=pooled.mean,
                ci_low=pooled.ci_low,
                ci_high=pooled.ci_high,
                method="newcombe",
            )
        )
    wins_a, wins_b = sum(1 for r in rows_a if r.passed), sum(1 for r in rows_b if r.passed)
    if wins_a and wins_b:
        cost_a = sum(r.usage.cost_usd for r in rows_a) / wins_a
        cost_b = sum(r.usage.cost_usd for r in rows_b) / wins_b
        diff.metrics.append(
            MetricDelta(name="cost_per_success_usd", a=cost_a, b=cost_b, delta=cost_b - cost_a)
        )

    if shared:
        diff.significance_note = _note(
            diff.metric("success_rate"),
            len(diff.pass_to_fail),
            len(diff.fail_to_pass),
            diff.mcnemar_p,
            len(shared),
        )
    else:
        diff.significance_note = "The runs share no tasks, so nothing can be compared."
    return diff


def diff_runs(run_a: Path, run_b: Path, *, seed: int = 0) -> RunDiff:
    return diff_results(
        load_meta(run_a), load_results(run_a), load_meta(run_b), load_results(run_b), seed=seed
    )


def _fmt(value: float, name: str) -> str:
    if name in ("success_rate", "tool_error_rate", "score"):
        return f"{value * 100:.1f}%"
    if "cost" in name:
        return f"${value:.4f}"
    return f"{value:.2f}"


def _fmt_delta(metric: MetricDelta) -> str:
    rate = metric.name in ("success_rate", "tool_error_rate", "score")
    scale, unit = (100.0, " pts") if rate else (1.0, "")
    text = f"{metric.delta * scale:+.2f}{unit}"
    if metric.ci_low is not None and metric.ci_high is not None:
        text += f" [{metric.ci_low * scale:+.2f}, {metric.ci_high * scale:+.2f}]"
    return text


def render_diff_markdown(diff: RunDiff) -> str:
    lines = [
        f"# Run comparison: `{diff.run_a}` -> `{diff.run_b}`",
        "",
        f"Baseline (A): `{diff.run_a}` (agent `{diff.agent_a}`). "
        f"Candidate (B): `{diff.run_b}` (agent `{diff.agent_b}`). "
        f"Tasks compared: {diff.tasks_compared}.",
        "",
        diff.significance_note,
        "",
        "## Metric deltas (B minus A)",
        "",
        "| Metric | A | B | Delta [95% interval] | Significant |",
        "| --- | --- | --- | --- | --- |",
    ]
    for metric in diff.metrics:
        verdict = {True: "yes", False: "no", None: "n/a"}[metric.significant]
        lines.append(
            f"| {metric.name} | {_fmt(metric.a, metric.name)} | {_fmt(metric.b, metric.name)} | "
            f"{_fmt_delta(metric)} | {verdict} |"
        )
    for title, deltas in (
        ("Pass to fail (regressions)", diff.pass_to_fail),
        ("Fail to pass (fixes)", diff.fail_to_pass),
        ("Pass rate changed without a flip", diff.changed),
    ):
        lines += ["", f"## {title}: {len(deltas)}", ""]
        if deltas:
            lines += ["| Task | Category | A passed | B passed |", "| --- | --- | --- | --- |"]
            lines += [
                f"| {d.task_id} | {d.category} | {d.passes_a}/{d.trials_a} "
                f"| {d.passes_b}/{d.trials_b} |"
                for d in deltas
            ]
        else:
            lines.append("None.")
    if diff.only_in_a or diff.only_in_b:
        lines += [
            "",
            "## Tasks not compared",
            "",
            f"- Only in A: {', '.join(diff.only_in_a) or 'none'}",
            f"- Only in B: {', '.join(diff.only_in_b) or 'none'}",
        ]
    return "\n".join(lines) + "\n"
