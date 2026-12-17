"""CI gate: fail when a candidate run's success rate drops too far below a baseline."""

from pathlib import Path

from pydantic import BaseModel

from agent_evals.diff import RunDiff, diff_runs


class GateResult(BaseModel):
    passed: bool
    baseline: str
    candidate: str
    baseline_rate: float
    candidate_rate: float
    drop: float  # baseline minus candidate; positive means the candidate is worse
    max_drop: float
    ci_low: float | None  # 95 percent interval of the drop
    ci_high: float | None
    significant: bool
    tasks_compared: int
    reason: str


def evaluate_gate(diff: RunDiff, max_drop: float, *, significant_only: bool = False) -> GateResult:
    """Apply the threshold to a run comparison.

    The default rule is the point estimate: fail when the drop exceeds
    ``max_drop``. With ``significant_only`` the gate also requires the paired
    interval of the drop to exclude zero, which trades missed regressions for
    fewer false alarms on small suites.
    """
    if max_drop < 0:
        raise ValueError("max_drop must not be negative")
    if diff.tasks_compared == 0:
        return GateResult(
            passed=False,
            baseline=diff.run_a,
            candidate=diff.run_b,
            baseline_rate=0.0,
            candidate_rate=0.0,
            drop=0.0,
            max_drop=max_drop,
            ci_low=None,
            ci_high=None,
            significant=False,
            tasks_compared=0,
            reason="the runs share no tasks, so the gate cannot be evaluated",
        )
    success = diff.metric("success_rate")
    drop = -success.delta
    significant = bool(success.significant)
    exceeded = drop > max_drop + 1e-12
    failed = exceeded and (significant or not significant_only)
    if not exceeded:
        reason = f"drop of {drop * 100:.1f} points is within the allowed {max_drop * 100:.1f}"
    elif failed:
        reason = f"drop of {drop * 100:.1f} points exceeds the allowed {max_drop * 100:.1f}"
    else:
        reason = (
            f"drop of {drop * 100:.1f} points exceeds the allowed {max_drop * 100:.1f}, but its "
            "interval includes zero and --significant-only is set"
        )
    return GateResult(
        passed=not failed,
        baseline=diff.run_a,
        candidate=diff.run_b,
        baseline_rate=success.a,
        candidate_rate=success.b,
        drop=drop,
        max_drop=max_drop,
        ci_low=None if success.ci_high is None else -success.ci_high,
        ci_high=None if success.ci_low is None else -success.ci_low,
        significant=significant,
        tasks_compared=diff.tasks_compared,
        reason=reason,
    )


def gate_runs(
    baseline: Path, candidate: Path, max_drop: float, *, significant_only: bool = False
) -> tuple[GateResult, RunDiff]:
    diff = diff_runs(baseline, candidate)
    return evaluate_gate(diff, max_drop, significant_only=significant_only), diff


def render_gate(result: GateResult) -> str:
    interval = (
        f" (95% interval {result.ci_low * 100:+.1f} to {result.ci_high * 100:+.1f} points)"
        if result.ci_low is not None and result.ci_high is not None
        else ""
    )
    return (
        f"gate: {'PASS' if result.passed else 'FAIL'}\n"
        f"baseline  {result.baseline}: {result.baseline_rate * 100:.1f}%\n"
        f"candidate {result.candidate}: {result.candidate_rate * 100:.1f}%\n"
        f"drop      {result.drop * 100:+.1f} points{interval}, "
        f"allowed {result.max_drop * 100:.1f}\n"
        f"reason    {result.reason}\n"
    )
