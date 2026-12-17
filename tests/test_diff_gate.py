import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_evals import run_suite
from agent_evals.agents import noisy, noop, oracle
from agent_evals.cli import app
from agent_evals.diff import diff_results, diff_runs, render_diff_markdown
from agent_evals.gate import evaluate_gate, gate_runs, render_gate
from agent_evals.store import RunMeta, TrialResult
from tests.helpers import ANSWER, HELLO, make_suite

runner = CliRunner()


def meta(run_id: str, agent: str = "a") -> RunMeta:
    return RunMeta(run_id=run_id, suite="s", agent=agent, harness_version="0", started="now")


def rows(outcomes: dict[str, list[bool]], **extra: object) -> list[TrialResult]:
    return [
        TrialResult.model_validate(
            {
                "task_id": task,
                "trial": i,
                "category": "c",
                "seed": i,
                "passed": passed,
                "score": float(passed),
                **extra,
            }
        )
        for task, trials in outcomes.items()
        for i, passed in enumerate(trials)
    ]


def test_flips_use_a_strict_majority_of_trials() -> None:
    a = rows(
        {
            "t1": [True, True, True],
            "t2": [False, False, True],
            "t3": [True, True, False],
            "t4": [True, False],
            "t5": [True],
        }
    )
    b = rows(
        {
            "t1": [False, False, True],
            "t2": [True, True, True],
            "t3": [True, True, True],
            "t4": [True, True],
            "t6": [True],
        }
    )
    diff = diff_results(meta("A"), a, meta("B"), b)
    assert [d.task_id for d in diff.pass_to_fail] == ["t1"]
    # t4 at 1/2 is not a strict majority, so 1/2 -> 2/2 is a fail-to-pass flip.
    assert [d.task_id for d in diff.fail_to_pass] == ["t2", "t4"]
    assert [d.task_id for d in diff.changed] == ["t3"]
    assert (diff.only_in_a, diff.only_in_b) == (["t5"], ["t6"])
    assert diff.tasks_compared == 4
    flip = diff.pass_to_fail[0]
    assert (flip.passes_a, flip.trials_a, flip.passes_b, flip.trials_b) == (3, 3, 1, 3)
    assert flip.rate_b == pytest.approx(1 / 3)


def test_metric_deltas_carry_paired_intervals_and_a_significance_flag() -> None:
    tasks = [f"t{i}" for i in range(20)]
    a = rows(
        {t: [True] * 4 for t in tasks},
        steps=4,
        latency_ms=100.0,
        metrics={"quality": 0.9},
        tool_calls=10,
        tool_errors=1,
    )
    worse = {t: [i >= 8] * 4 for i, t in enumerate(tasks)}
    b = rows(
        worse,
        steps=6,
        latency_ms=100.0,
        metrics={"quality": 0.5, "only_b": 1.0},
        tool_calls=10,
        tool_errors=4,
    )
    diff = diff_results(meta("A"), a, meta("B"), b)
    success = diff.metric("success_rate")
    assert (success.a, success.b, success.delta) == (1.0, 0.6, pytest.approx(-0.4))
    assert success.ci_low is not None
    assert success.ci_high is not None
    assert success.ci_low < -0.4 < success.ci_high < 0
    assert success.significant is True
    assert success.method == "paired_bootstrap"
    assert diff.metric("steps_per_task").delta == 2.0
    assert diff.metric("latency_ms").significant is False
    assert diff.metric("quality").delta == pytest.approx(-0.4)
    with pytest.raises(KeyError):
        diff.metric("only_b")
    tools = diff.metric("tool_error_rate")
    assert (tools.a, tools.b, tools.method) == (0.1, 0.4, "newcombe")
    assert tools.significant is True
    assert len(diff.pass_to_fail) == 8
    assert diff.mcnemar_p == pytest.approx(2 * 0.5**8)
    assert "excludes zero" in diff.significance_note
    assert "8 pass to fail, 0 fail to pass" in diff.significance_note
    assert diff_results(meta("A"), a, meta("B"), b) == diff  # seeded, so reproducible


def test_small_changes_are_reported_as_noise() -> None:
    tasks = [f"t{i}" for i in range(10)]
    a = rows({t: [True, True, False] for t in tasks})
    b = rows(
        {
            t: (
                [True, True, True]
                if i < 2
                else [True, False, True]
                if i < 9
                else [False, False, True]
            )
            for i, t in enumerate(tasks)
        }
    )
    diff = diff_results(meta("A"), a, meta("B"), b)
    success = diff.metric("success_rate")
    assert success.significant is False
    assert "not distinguishable from noise" in diff.significance_note
    identical = diff_results(meta("A"), a, meta("B"), a)
    assert identical.significance_note.startswith("No difference")
    assert identical.mcnemar_p == 1.0
    nothing = diff_results(meta("A"), a, meta("B"), rows({"z": [True]}))
    assert nothing.tasks_compared == 0
    assert "share no tasks" in nothing.significance_note


def test_cost_per_success_delta_is_a_point_estimate() -> None:
    a = rows({"t": [True, True]}, usage={"cost_usd": 0.10})
    b = rows({"t": [True, False]}, usage={"cost_usd": 0.10})
    cost = diff_results(meta("A"), a, meta("B"), b).metric("cost_per_success_usd")
    assert (cost.a, cost.b, cost.delta) == (
        pytest.approx(0.10),
        pytest.approx(0.20),
        pytest.approx(0.10),
    )
    assert cost.significant is None
    assert cost.method == "point"


def test_markdown_rendering_lists_flips_and_metrics() -> None:
    a = rows({"t1": [True, True], "t2": [False, False]})
    b = rows({"t1": [False, False], "t2": [False, False], "t9": [True]})
    text = render_diff_markdown(diff_results(meta("A", "old"), a, meta("B", "new"), b))
    assert "# Run comparison: `A` -> `B`" in text
    assert "agent `old`" in text
    assert "| success_rate | 50.0% | 0.0% | -50.00 pts [" in text
    assert "## Pass to fail (regressions): 1" in text
    assert "| t1 | c | 2/2 | 0/2 |" in text
    assert "## Fail to pass (fixes): 0\n\nNone." in text
    assert "- Only in B: t9" in text


def test_gate_thresholds() -> None:
    tasks = [f"t{i}" for i in range(20)]
    base = rows({t: [True] * 3 for t in tasks})
    small_drop = rows({t: [i >= 1] * 3 for i, t in enumerate(tasks)})
    big_drop = rows({t: [i >= 8] * 3 for i, t in enumerate(tasks)})

    def run(candidate: list[TrialResult], max_drop: float, **kwargs: bool):
        return evaluate_gate(
            diff_results(meta("base"), base, meta("cand"), candidate), max_drop, **kwargs
        )

    ok = run(small_drop, 0.10)
    assert ok.passed
    assert ok.drop == pytest.approx(0.05)
    assert "within the allowed" in ok.reason
    assert not run(small_drop, 0.02).passed
    lenient = run(small_drop, 0.02, significant_only=True)
    assert lenient.passed
    assert "--significant-only" in lenient.reason
    failed = run(big_drop, 0.10, significant_only=True)
    assert not failed.passed
    assert failed.significant
    assert failed.ci_low is not None
    assert failed.ci_high is not None
    assert 0 < failed.ci_low < failed.drop < failed.ci_high
    assert run(base, 0.0).passed
    improved = evaluate_gate(diff_results(meta("b"), big_drop, meta("c"), base), 0.0)
    assert improved.passed
    assert improved.drop == pytest.approx(-0.4)
    disjoint = evaluate_gate(diff_results(meta("b"), base, meta("c"), rows({"z": [True]})), 0.5)
    assert not disjoint.passed
    assert "share no tasks" in disjoint.reason
    with pytest.raises(ValueError, match="negative"):
        run(base, -0.1)
    assert render_gate(failed).startswith("gate: FAIL\n")
    assert "95% interval" in render_gate(failed)


async def test_diff_and_gate_on_real_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = [{**HELLO, "id": f"hello-{i}"} for i in range(6)] + [
        {**ANSWER, "id": f"answer-{i}"} for i in range(6)
    ]
    suite = make_suite(tmp_path / "suite", tasks)
    out = tmp_path / "runs"
    await run_suite(suite, oracle(), trials=3, out_dir=out, run_id="base")
    await run_suite(suite, noisy(failure_rate=0.5), trials=3, out_dir=out, run_id="noisy")
    await run_suite(suite, noop(), trials=3, out_dir=out, run_id="noop")

    diff = diff_runs(out / "base", out / "noisy")
    assert diff.tasks_compared == 12
    assert diff.metric("success_rate").delta < 0
    assert diff.fail_to_pass == []
    assert all(d.passes_a == 3 for d in diff.pass_to_fail + diff.changed)

    result, _ = gate_runs(out / "base", out / "noop", 0.05)
    assert not result.passed
    assert result.drop == 1.0

    summary_file = tmp_path / "step-summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    failing = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(out / "base"),
            "--candidate",
            str(out / "noop"),
            "--max-drop",
            "0.05",
        ],
    )
    assert failing.exit_code == 1
    assert "gate: FAIL" in failing.output
    assert "## Pass to fail (regressions): 12" in summary_file.read_text()
    passing = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(out / "base"),
            "--candidate",
            str(out / "base"),
            "--max-drop",
            "0",
            "--json",
        ],
    )
    assert passing.exit_code == 0
    assert json.loads(passing.output)["passed"] is True
