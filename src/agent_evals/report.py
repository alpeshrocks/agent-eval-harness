"""Markdown and JSON reports for one run, and a comparison table across runs."""

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_evals.store import RunMeta, TrialResult, load_meta, load_results
from agent_evals.summary import MetricSummary, Summary, summarise
from agent_evals.taxonomy import DESCRIPTIONS

BAR_WIDTH = 30


def load_run(run_dir: Path) -> tuple[RunMeta, list[TrialResult], Summary]:
    """Read a run directory and recompute its summary from the stored rows.

    Recomputing (rather than trusting ``summary.json``) means a report on an
    interrupted run is still correct.
    """
    meta = load_meta(run_dir)
    results = load_results(run_dir)
    return meta, results, summarise(meta, results)


def pct(metric: MetricSummary) -> str:
    return f"{metric.mean * 100:.1f}% [{metric.ci_low * 100:.1f}, {metric.ci_high * 100:.1f}]"


def num(metric: MetricSummary, digits: int = 2) -> str:
    return f"{metric.mean:.{digits}f} [{metric.ci_low:.{digits}f}, {metric.ci_high:.{digits}f}]"


def cost(metric: MetricSummary) -> str:
    if metric.n == 0:
        return "n/a (no successes)"
    return f"${metric.mean:.4f} [{metric.ci_low:.4f}, {metric.ci_high:.4f}]"


def bar(count: int, total: int, width: int = BAR_WIDTH) -> str:
    filled = round(width * count / total) if total else 0
    return "#" * filled + "." * (width - filled)


def task_rows(results: Sequence[TrialResult]) -> list[dict[str, Any]]:
    grouped: dict[str, list[TrialResult]] = defaultdict(list)
    for result in results:
        grouped[result.task_id].append(result)
    rows: list[dict[str, Any]] = []
    for task_id, trials in sorted(grouped.items()):
        n = len(trials)
        rows.append(
            {
                "task_id": task_id,
                "category": trials[0].category,
                "passed": sum(1 for t in trials if t.passed),
                "trials": n,
                "score": sum(t.score for t in trials) / n,
                "steps": sum(t.steps for t in trials) / n,
                "latency_ms": sum(t.latency_ms for t in trials) / n,
                "cost_usd": sum(t.usage.cost_usd for t in trials),
                "labels": sorted({t.failure_label for t in trials if t.failure_label}),
            }
        )
    return rows


def render_markdown(meta: RunMeta, results: Sequence[TrialResult], summary: Summary) -> str:
    m = summary.metrics
    counts = summary.counts
    lines = [
        f"# Evaluation report: `{summary.run_id}`",
        "",
        f"- Suite: `{summary.suite}` ({summary.tasks} tasks, {summary.trials} trials each)",
        f"- Agent: `{summary.agent}`" + (f" (`{meta.agent_spec}`)" if meta.agent_spec else ""),
        f"- Model: {f'`{summary.model}`' if summary.model else 'none reported'}",
        f"- Seed: {meta.seed}; harness {meta.harness_version}; git {meta.git_sha or 'n/a'}",
        f"- Trials: {counts.completed} of {counts.expected} completed, {counts.passed} passed, "
        f"{counts.failed} failed ({counts.errored} with an agent, environment or grader error)",
    ]
    if counts.completed < counts.expected:
        lines.append("- **Incomplete run**: resume it with `evals run ... --resume`.")
    if summary.unpriced_models:
        lines.append(
            "- **Unpriced models** (cost counted as zero): " + ", ".join(summary.unpriced_models)
        )
    lines += [
        "",
        "## Metrics",
        "",
        "Rates: 95% Wilson score interval. Other metrics: 95% percentile bootstrap, "
        "2,000 seeded resamples.",
        "",
        "| Metric | Value [95% interval] | n |",
        "| --- | --- | --- |",
        f"| Success rate | {pct(m.success_rate)} | {m.success_rate.n} |",
        f"| Cost per success (USD) | {cost(m.cost_per_success_usd)} | {m.cost_per_success_usd.n} |",
        f"| Steps per task | {num(m.steps_per_task)} | {m.steps_per_task.n} |",
        f"| Tool-call error rate | {pct(m.tool_error_rate)} | {m.tool_error_rate.n} |",
        f"| Latency p50 / p90 / p99 (ms) | {m.latency_ms.p50:.1f} / {m.latency_ms.p90:.1f} / "
        f"{m.latency_ms.p99:.1f} | {counts.completed} |",
    ]
    for name, metric in summary.extra_metrics.items():
        lines.append(f"| {name} (extra) | {num(metric, 3)} | {metric.n} |")
    usage = summary.usage
    lines += [
        "",
        f"Tokens: {usage.input_tokens} input, {usage.output_tokens} output, "
        f"{usage.cache_read_tokens} cache read, {usage.cache_write_tokens} cache write. "
        f"Total cost: ${usage.cost_usd:.4f}.",
        "",
        "## Success rate by category",
        "",
        "| Category | Success rate [95% interval] | n |",
        "| --- | --- | --- |",
    ]
    for category, entry in summary.by_category.items():
        lines.append(f"| {category} | {pct(entry.success_rate)} | {entry.success_rate.n} |")
    lines += ["", "## Failure taxonomy", ""]
    if summary.failure_taxonomy:
        total = sum(summary.failure_taxonomy.values())
        lines += [
            f"Heuristic label for each of the {total} failed trials.",
            "",
            "| Label | Trials | Share | |",
            "| --- | --- | --- | --- |",
        ]
        for label, count in summary.failure_taxonomy.items():
            lines.append(
                f"| {label} | {count} | {count / total * 100:.1f}% | `{bar(count, total)}` |"
            )
        lines.append("")
        for label in summary.failure_taxonomy:
            description = DESCRIPTIONS.get(label)  # type: ignore[call-overload]
            if description:
                lines.append(f"- `{label}`: {description}")
    else:
        lines.append("No failed trials.")
    lines += ["", "## Stop reasons", "", "| Stop reason | Trials |", "| --- | --- |"]
    lines += [f"| {reason} | {count} |" for reason, count in summary.stop_reasons.items()]
    lines += [
        "",
        "## Tasks",
        "",
        "| Task | Category | Passed | Mean score | Mean steps | Mean latency (ms) "
        "| Failure labels |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in task_rows(results):
        lines.append(
            f"| {row['task_id']} | {row['category']} | {row['passed']}/{row['trials']} | "
            f"{row['score']:.2f} | {row['steps']:.1f} | {row['latency_ms']:.1f} | "
            f"{', '.join(row['labels'])} |"
        )
    return "\n".join(lines) + "\n"


def render_json(meta: RunMeta, results: Sequence[TrialResult], summary: Summary) -> str:
    document = {
        "run": meta.model_dump(mode="json"),
        "summary": summary.model_dump(mode="json"),
        "tasks": task_rows(results),
    }
    return json.dumps(document, indent=2) + "\n"


def render_comparison(summaries: Sequence[Summary]) -> str:
    """One row per run, for the README-style comparison table."""
    lines = [
        "| Run | Agent | Model | Tasks x trials | Success rate [95% CI] | Cost per success | "
        "Steps per task [95% CI] | Tool error rate [95% CI] | Latency p50 / p90 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for summary in summaries:
        m = summary.metrics
        lines.append(
            f"| `{summary.run_id}` | {summary.agent} | {summary.model or '-'} | "
            f"{summary.tasks} x {summary.trials} | {pct(m.success_rate)} | "
            f"{cost(m.cost_per_success_usd)} | {num(m.steps_per_task)} | "
            f"{pct(m.tool_error_rate)} | "
            f"{m.latency_ms.p50:.0f} / {m.latency_ms.p90:.0f} |"
        )
    categories = sorted({c for s in summaries for c in s.by_category})
    if categories:
        lines += [
            "",
            "| Run | " + " | ".join(categories) + " |",
            "| --- | " + " | ".join("---" for _ in categories) + " |",
        ]
        for summary in summaries:
            cells = [
                pct(summary.by_category[c].success_rate) if c in summary.by_category else "-"
                for c in categories
            ]
            lines.append(f"| `{summary.run_id}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
