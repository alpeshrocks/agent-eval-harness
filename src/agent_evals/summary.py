"""Aggregate per-trial results into the ``summary.json`` of the contract.

The summary is a pure function of the stored results and the run seed: rates
get a Wilson score interval, continuous metrics a seeded percentile bootstrap.
"""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent_evals.stats import (
    Interval,
    bootstrap_mean,
    bootstrap_statistic,
    percentile,
    wilson_interval,
)
from agent_evals.store import RunMeta, TrialResult
from agent_evals.taxonomy import breakdown
from agent_evals.trace import add_usage
from agent_evals.types import Usage


class _Record(BaseModel):
    """Model that can also be read like the JSON object it serialises to.

    Consumers of the contract only saw the JSON shape of ``summary.json``, so
    ``summary["metrics"]["success_rate"]["mean"]`` and
    ``summary.metrics.success_rate.mean`` are both supported.
    """

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in type(self).model_fields

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default) if key in type(self).model_fields else default

    def keys(self) -> Iterator[str]:
        return iter(type(self).model_fields)


class MetricSummary(_Record):
    mean: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    n: int = 0

    @classmethod
    def from_interval(cls, interval: Interval) -> "MetricSummary":
        return cls(
            mean=interval.mean, ci_low=interval.ci_low, ci_high=interval.ci_high, n=interval.n
        )


class LatencySummary(_Record):
    p50: float = 0.0
    p90: float = 0.0
    p99: float = 0.0


class Metrics(_Record):
    success_rate: MetricSummary = Field(default_factory=MetricSummary)
    cost_per_success_usd: MetricSummary = Field(default_factory=MetricSummary)
    steps_per_task: MetricSummary = Field(default_factory=MetricSummary)
    tool_error_rate: MetricSummary = Field(default_factory=MetricSummary)
    latency_ms: LatencySummary = Field(default_factory=LatencySummary)


class CategorySummary(_Record):
    success_rate: MetricSummary = Field(default_factory=MetricSummary)


class Counts(_Record):
    expected: int = 0  # tasks x trials requested
    completed: int = 0
    passed: int = 0
    failed: int = 0
    errored: int = 0  # subset of failed: harness, environment or agent errors


class Summary(_Record):
    run_id: str
    suite: str
    agent: str
    model: str | None = None
    trials: int
    tasks: int
    metrics: Metrics = Field(default_factory=Metrics)
    extra_metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    by_category: dict[str, CategorySummary] = Field(default_factory=dict)
    # Additions to contract v1 (all optional for readers):
    counts: Counts = Field(default_factory=Counts)
    usage: Usage = Field(default_factory=Usage)
    failure_taxonomy: dict[str, int] = Field(default_factory=dict)
    stop_reasons: dict[str, int] = Field(default_factory=dict)
    unpriced_models: list[str] = Field(default_factory=list)
    seed: int = 0
    harness_version: str = ""


def metric_seed(run_seed: int, name: str) -> int:
    """A stable per-metric seed, so adding a metric never shifts another metric's interval."""
    digest = hashlib.sha256(f"{run_seed}\x00{name}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def cost_per_success(results: Sequence[TrialResult], seed: int) -> MetricSummary:
    """Total spend divided by the number of successes, failures included in the spend.

    ``n`` is the number of successes. With no successes the quantity is
    undefined and is reported as zeros with ``n == 0``.
    """
    successes = sum(1 for r in results if r.passed)
    total = sum(r.usage.cost_usd for r in results)
    if successes == 0:
        return MetricSummary()
    mean = total / successes
    if total == 0.0:
        return MetricSummary(mean=0.0, ci_low=0.0, ci_high=0.0, n=successes)
    costs = [r.usage.cost_usd for r in results]
    passed = [1 if r.passed else 0 for r in results]

    def ratio(indices: Sequence[int]) -> float | None:
        wins = sum(passed[i] for i in indices)
        return sum(costs[i] for i in indices) / wins if wins else None

    bounds = bootstrap_statistic(len(results), ratio, seed=seed)
    low, high = bounds if bounds is not None else (mean, mean)
    return MetricSummary(mean=mean, ci_low=low, ci_high=high, n=successes)


def summarise(meta: RunMeta, results: Sequence[TrialResult]) -> Summary:
    """Build the summary for a run from its per-trial rows."""
    seed = meta.seed
    passed = sum(1 for r in results if r.passed)
    errored = sum(1 for r in results if r.error)
    tool_calls = sum(r.tool_calls for r in results)
    tool_errors = sum(r.tool_errors for r in results)
    latencies = [r.latency_ms for r in results]

    metrics = Metrics(
        success_rate=MetricSummary.from_interval(wilson_interval(passed, len(results))),
        cost_per_success_usd=cost_per_success(results, metric_seed(seed, "cost_per_success_usd")),
        steps_per_task=MetricSummary.from_interval(
            bootstrap_mean(
                [float(r.steps) for r in results], seed=metric_seed(seed, "steps_per_task")
            )
        ),
        tool_error_rate=MetricSummary.from_interval(wilson_interval(tool_errors, tool_calls)),
        latency_ms=LatencySummary(
            p50=percentile(latencies, 50),
            p90=percentile(latencies, 90),
            p99=percentile(latencies, 99),
        ),
    )

    extra_values: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for name, value in result.metrics.items():
            extra_values[name].append(float(value))
    extra = {
        name: MetricSummary.from_interval(
            bootstrap_mean(values, seed=metric_seed(seed, f"extra:{name}"))
        )
        for name, values in sorted(extra_values.items())
    }

    by_category: dict[str, list[TrialResult]] = defaultdict(list)
    for result in results:
        by_category[result.category].append(result)
    categories = {
        category: CategorySummary(
            success_rate=MetricSummary.from_interval(
                wilson_interval(sum(1 for r in rows if r.passed), len(rows))
            )
        )
        for category, rows in sorted(by_category.items())
    }

    usage = Usage()
    for result in results:
        usage = add_usage(usage, result.usage)
    models = Counter(r.model for r in results if r.model)
    unpriced = sorted(
        {str(r.details["unpriced_model"]) for r in results if r.details.get("unpriced_model")}
    )
    return Summary(
        run_id=meta.run_id,
        suite=meta.suite,
        agent=meta.agent,
        model=models.most_common(1)[0][0] if models else None,
        trials=meta.trials,
        tasks=len(meta.tasks),
        metrics=metrics,
        extra_metrics=extra,
        by_category=categories,
        counts=Counts(
            expected=len(meta.tasks) * meta.trials,
            completed=len(results),
            passed=passed,
            failed=len(results) - passed,
            errored=errored,
        ),
        usage=usage,
        failure_taxonomy=breakdown([r.failure_label for r in results if not r.passed]),
        stop_reasons=dict(sorted(Counter(r.stop_reason for r in results).items())),
        unpriced_models=unpriced,
        seed=seed,
        harness_version=meta.harness_version,
    )


def write_summary(run_dir: Path, summary: Summary) -> Path:
    path = run_dir / "summary.json"
    path.write_text(json.dumps(summary.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return path


def load_summary(path: Path | str) -> Summary:
    """Read ``summary.json`` given either the file or its run directory."""
    target = Path(path)
    if target.is_dir():
        target = target / "summary.json"
    return Summary.model_validate_json(target.read_text(encoding="utf-8"))
