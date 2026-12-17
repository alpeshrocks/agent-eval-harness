"""The ``evals`` command line."""

import asyncio
import json
import logging
import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from agent_evals import __version__
from agent_evals.diff import diff_runs, render_diff_markdown
from agent_evals.gate import gate_runs, render_gate
from agent_evals.graders.rubric import DEFAULT_JUDGE_MODEL, DEFAULT_PASS_THRESHOLD
from agent_evals.html_report import render_html
from agent_evals.imports import ensure_on_path
from agent_evals.judge_validation import load_labels, render_validation, validate_judge
from agent_evals.loaders.humaneval import HumanEvalFormatError, load_humaneval, write_suite
from agent_evals.loading import LoadError, load_agent, load_judge, parse_agent_args
from agent_evals.report import load_run, pct, render_comparison, render_json, render_markdown
from agent_evals.runner import RunError, run_suite
from agent_evals.store import TrialResult
from agent_evals.suite import SuiteError, load_suite, validate_suite
from agent_evals.summary import Summary

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Run agents against task suites, score them with confidence intervals, compare runs.",
)

SuiteOption = Annotated[
    Path, typer.Option("--suite", help="Suite directory (suite.yaml, tasks/, fixtures/).")
]


class ReportFormat(StrEnum):
    md = "md"
    html = "html"
    json = "json"


class DiffFormat(StrEnum):
    md = "md"
    json = "json"


def _fail(message: str, code: int = 2) -> typer.Exit:
    typer.secho(message, fg=typer.colors.RED, err=True)
    return typer.Exit(code)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"agent-eval-harness {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log at INFO level.")] = False,
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    # A console script does not put the working directory on sys.path, and
    # adapters and custom checks usually live there.
    ensure_on_path(Path.cwd())
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _load_suite_or_exit(path: Path) -> Any:
    try:
        return load_suite(path)
    except SuiteError as exc:
        raise _fail(str(exc), 1) from exc


def _emit(text: str, out: Path | None) -> None:
    if out is None:
        typer.echo(text, nl=not text.endswith("\n"))
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {out}")


@app.command("validate")
def validate(suite: SuiteOption) -> None:
    """Check a suite and report every problem found."""
    report = validate_suite(suite)
    for warning in report.warnings:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW)
    for error in report.errors:
        typer.secho(f"error: {error}", fg=typer.colors.RED)
    if not report.ok or report.suite is None:
        typer.echo(
            f"{suite}: invalid ({len(report.errors)} errors, {len(report.warnings)} warnings)"
        )
        raise typer.Exit(1)
    loaded = report.suite
    categories = sorted({t.category for t in loaded.tasks})
    typer.echo(
        f"{suite}: valid. Suite {loaded.name!r}: {len(loaded.tasks)} tasks in "
        f"{len(categories)} categories, default trials {loaded.trials}, "
        f"{len(report.warnings)} warnings."
    )


@app.command("list-tasks")
def list_tasks(
    suite: SuiteOption,
    filter_: Annotated[
        str | None, typer.Option("--filter", help="Glob on task id or category.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """List the tasks of a suite."""
    loaded = _load_suite_or_exit(suite)
    tasks = loaded.select(filter_)
    if as_json:
        rows = [
            {
                "id": t.id,
                "category": t.category,
                "grader": t.grader.type,
                "budget": t.budget.model_dump(),
                "image": t.environment.image,
            }
            for t in tasks
        ]
        typer.echo(json.dumps(rows, indent=2))
        return
    width = max([2, *(len(t.id) for t in tasks)])
    cat_width = max([8, *(len(t.category) for t in tasks)])
    typer.echo(f"{'ID':<{width}}  {'CATEGORY':<{cat_width}}  {'GRADER':<12}  STEPS  SECONDS")
    for task in tasks:
        typer.echo(
            f"{task.id:<{width}}  {task.category:<{cat_width}}  {task.grader.type:<12}  "
            f"{task.budget.max_steps:>5}  {task.budget.max_seconds:>7g}"
        )
    typer.echo(f"{len(tasks)} tasks")


def _print_summary(summary: Summary, run_dir: Path) -> None:
    m = summary.metrics
    c = summary.counts
    typer.echo("")
    typer.echo(f"run          {summary.run_id}")
    typer.echo(f"suite        {summary.suite} ({summary.tasks} tasks x {summary.trials} trials)")
    typer.echo(f"agent        {summary.agent}" + (f" ({summary.model})" if summary.model else ""))
    typer.echo(
        f"trials       {c.completed}/{c.expected} completed, {c.passed} passed, {c.errored} errored"
    )
    typer.echo(f"success      {pct(m.success_rate)}")
    if m.cost_per_success_usd.n:
        typer.echo(f"cost/success ${m.cost_per_success_usd.mean:.4f}")
    typer.echo(f"steps/task   {m.steps_per_task.mean:.2f}")
    typer.echo(f"tool errors  {pct(m.tool_error_rate)}")
    typer.echo(f"latency      p50 {m.latency_ms.p50:.0f} ms, p90 {m.latency_ms.p90:.0f} ms")
    for name, metric in summary.extra_metrics.items():
        typer.echo(f"{name:<12} {metric.mean:.3f} [{metric.ci_low:.3f}, {metric.ci_high:.3f}]")
    for category, entry in summary.by_category.items():
        typer.echo(f"  {category:<24} {pct(entry.success_rate)}")
    if summary.failure_taxonomy:
        labels = ", ".join(f"{k}={v}" for k, v in summary.failure_taxonomy.items())
        typer.echo(f"failures     {labels}")
    if summary.unpriced_models:
        typer.echo(f"unpriced     {', '.join(summary.unpriced_models)} (cost counted as zero)")
    typer.echo(f"run dir      {run_dir}")


@app.command("run")
def run(
    suite: SuiteOption,
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            help="Agent factory: package.module:factory, path/file.py:factory, or a built-in name.",
        ),
    ],
    agent_arg: Annotated[
        list[str] | None,
        typer.Option(
            "--agent-arg", help="Factory keyword argument key=value (value parsed as JSON)."
        ),
    ] = None,
    trials: Annotated[
        int | None, typer.Option("--trials", min=1, help="Trials per task (default: suite).")
    ] = None,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Concurrent trials.")] = 4,
    seed: Annotated[int, typer.Option("--seed", help="Run seed.")] = 0,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Run identifier.")] = None,
    out: Annotated[
        Path, typer.Option("--out", help="Directory that holds run directories.")
    ] = Path("runs"),
    resume: Annotated[
        bool,
        typer.Option("--resume", help="Continue an existing run; only missing trials execute."),
    ] = False,
    rate_limit: Annotated[
        float | None, typer.Option("--rate-limit", min=0.001, help="Trial starts per second.")
    ] = None,
    filter_: Annotated[
        str | None, typer.Option("--filter", help="Glob on task id or category.")
    ] = None,
    judge: Annotated[
        str | None,
        typer.Option("--judge", help="Rubric judge: keyword, anthropic or package.module:factory."),
    ] = None,
    keep_workdirs: Annotated[
        bool,
        typer.Option("--keep-workdirs", help="Keep each trial's working directory in the run."),
    ] = False,
    ignore_images: Annotated[
        bool, typer.Option("--ignore-images", help="Run Docker tasks in a local directory instead.")
    ] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="No per-trial lines.")] = False,
) -> None:
    """Run an agent on a suite and write a run directory."""
    loaded = _load_suite_or_exit(suite)
    try:
        arguments = parse_agent_args(agent_arg or [])
        instance = load_agent(agent, arguments)
        judge_instance = load_judge(judge)
    except LoadError as exc:
        raise _fail(str(exc)) from exc

    selected = loaded.select(filter_)
    total = len(selected) * (trials if trials is not None else loaded.trials)
    done = 0

    def on_result(result: TrialResult) -> None:
        nonlocal done
        done += 1
        if quiet:
            return
        status = "PASS" if result.passed else "FAIL"
        note = f"  {result.failure_label}" if result.failure_label else ""
        typer.echo(
            f"[{done:>{len(str(total))}}] {status}  {result.task_id}  trial {result.trial}  "
            f"{result.latency_ms:.0f} ms{note}"
        )

    try:
        summary = asyncio.run(
            run_suite(
                loaded,
                instance,
                trials=trials,
                workers=workers,
                seed=seed,
                out_dir=out,
                run_id=run_id,
                resume=resume,
                rate_limit=rate_limit,
                task_filter=filter_,
                agent_spec=agent,
                agent_args=arguments,
                judge=judge_instance,
                keep_workdirs=keep_workdirs,
                use_docker=not ignore_images,
                on_result=on_result,
            )
        )
    except RunError as exc:
        raise _fail(str(exc)) from exc
    _print_summary(summary, out / summary.run_id)


def _require_run(run_dir: Path) -> Path:
    if not (run_dir / "results.sqlite").is_file() or not (run_dir / "run.json").is_file():
        raise _fail(f"{run_dir} is not a run directory (run.json and results.sqlite expected)")
    return run_dir


@app.command("report")
def report(
    run_dir: Annotated[Path, typer.Argument(help="Run directory.")],
    format_: Annotated[
        ReportFormat, typer.Option("--format", help="Output format.")
    ] = ReportFormat.md,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output file (default: stdout; RUN_DIR/report.html for html)."),
    ] = None,
) -> None:
    """Render a report for one run."""
    meta, results, summary = load_run(_require_run(run_dir))
    if format_ is ReportFormat.md:
        _emit(render_markdown(meta, results, summary), out)
    elif format_ is ReportFormat.json:
        _emit(render_json(meta, results, summary), out)
    else:
        _emit(render_html(run_dir, meta, results, summary), out or run_dir / "report.html")


@app.command("diff")
def diff(
    run_a: Annotated[Path, typer.Argument(help="Baseline run directory.")],
    run_b: Annotated[Path, typer.Argument(help="Candidate run directory.")],
    format_: Annotated[DiffFormat, typer.Option("--format", help="Output format.")] = DiffFormat.md,
    out: Annotated[
        Path | None, typer.Option("--out", help="Output file (default: stdout).")
    ] = None,
) -> None:
    """List tasks that flipped between two runs and the metric deltas with intervals."""
    result = diff_runs(_require_run(run_a), _require_run(run_b))
    if format_ is DiffFormat.json:
        _emit(json.dumps(result.model_dump(mode="json"), indent=2) + "\n", out)
    else:
        _emit(render_diff_markdown(result), out)


@app.command("compare")
def compare(
    run_dirs: Annotated[list[Path], typer.Argument(help="Two or more run directories.")],
    out: Annotated[
        Path | None, typer.Option("--out", help="Output file (default: stdout).")
    ] = None,
) -> None:
    """Print one comparison table (with intervals) across several runs."""
    summaries = [load_run(_require_run(run_dir))[2] for run_dir in run_dirs]
    _emit(render_comparison(summaries), out)


@app.command("gate")
def gate(
    baseline: Annotated[Path, typer.Option("--baseline", help="Baseline run directory.")],
    candidate: Annotated[Path, typer.Option("--candidate", help="Candidate run directory.")],
    max_drop: Annotated[
        float,
        typer.Option(
            "--max-drop", min=0.0, max=1.0, help="Allowed drop in success rate (0.05 = 5 points)."
        ),
    ],
    significant_only: Annotated[
        bool,
        typer.Option(
            "--significant-only", help="Fail only when the drop's interval excludes zero."
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Exit 1 when the candidate's success rate drops more than --max-drop below the baseline."""
    result, comparison = gate_runs(
        _require_run(baseline), _require_run(candidate), max_drop, significant_only=significant_only
    )
    typer.echo(
        json.dumps(result.model_dump(mode="json"), indent=2) if as_json else render_gate(result),
        nl=as_json,
    )
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(f"```text\n{render_gate(result)}```\n\n{render_diff_markdown(comparison)}")
    if not result.passed:
        raise typer.Exit(1)


@app.command("judge-validate")
def judge_validate(
    labels: Annotated[
        Path, typer.Option("--labels", help="JSON Lines file of hand-labelled samples.")
    ],
    judge: Annotated[
        str, typer.Option("--judge", help="keyword, anthropic or package.module:factory.")
    ] = "keyword",
    judge_model: Annotated[
        str, typer.Option("--judge-model", help="Model identifier passed to the judge.")
    ] = DEFAULT_JUDGE_MODEL,
    pass_threshold: Annotated[
        float,
        typer.Option("--pass-threshold", min=0.0, max=1.0, help="Score at which the judge passes."),
    ] = DEFAULT_PASS_THRESHOLD,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    out: Annotated[
        Path | None, typer.Option("--out", help="Output file (default: stdout).")
    ] = None,
) -> None:
    """Measure agreement (Cohen's kappa) between a judge and hand-labelled verdicts."""
    try:
        samples = load_labels(labels)
        judge_instance = load_judge(judge)
    except (LoadError, ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc
    assert judge_instance is not None
    result = asyncio.run(
        validate_judge(
            samples, judge_instance, judge_model=judge_model, pass_threshold=pass_threshold
        )
    )
    text = (
        json.dumps(result.model_dump(mode="json"), indent=2) + "\n"
        if as_json
        else render_validation(result)
    )
    _emit(text, out)


@app.command("import-humaneval")
def import_humaneval(
    source: Annotated[Path, typer.Argument(help="HumanEval-format .jsonl or .jsonl.gz file.")],
    out: Annotated[Path, typer.Option("--out", help="Suite directory to create.")],
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Convert the first N problems.")
    ] = None,
    image: Annotated[
        str | None, typer.Option("--image", help="Docker image for the tasks (recommended).")
    ] = None,
) -> None:
    """Convert a HumanEval-format file into a suite directory."""
    try:
        tasks = load_humaneval(source, limit=limit, image=image)
    except (HumanEvalFormatError, OSError) as exc:
        raise _fail(str(exc)) from exc
    write_suite(tasks, out)
    typer.echo(f"wrote {len(tasks)} tasks to {out}")
