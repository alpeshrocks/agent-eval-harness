"""The starter suite: every task is solvable, and none is passable by doing nothing."""

from collections import Counter
from pathlib import Path

import pytest

from agent_evals import Suite, load_suite, run_suite, validate_suite
from agent_evals.agents import noop, oracle
from agent_evals.store import load_results

SUITE_DIR = Path(__file__).resolve().parents[1] / "suites" / "starter"


@pytest.fixture(scope="module")
def suite() -> Suite:
    return load_suite(SUITE_DIR)


def test_suite_is_valid_without_warnings() -> None:
    report = validate_suite(SUITE_DIR)
    assert report.errors == []
    assert report.warnings == []


def test_suite_shape(suite: Suite) -> None:
    assert suite.name == "starter"
    assert suite.trials == 5
    assert len(suite.tasks) == 36
    assert Counter(t.category for t in suite.tasks) == {
        "file_manipulation": 12,
        "data_analysis": 12,
        "multi_tool": 12,
    }
    for task in suite.tasks:
        assert task.grader.type == "programmatic", task.id
        assert isinstance(task.metadata.get("solution"), list), task.id
        assert task.metadata["solution"], task.id
        assert task.metadata.get("difficulty") in {"easy", "medium", "hard"}, task.id
        assert len(task.instruction) > 60, task.id
        assert (task.budget.max_steps, task.budget.max_seconds) == (20, 120), task.id
    assert len({t.instruction for t in suite.tasks}) == 36


def test_suite_exercises_every_environment_and_grader_feature(suite: Suite) -> None:
    assert any(t.environment.fixtures for t in suite.tasks)
    assert sum(1 for t in suite.tasks if t.environment.setup) >= 2
    assert any("check" in t.grader.config for t in suite.tasks)
    used = Counter(
        check["type"] for t in suite.tasks for check in t.grader.config.get("checks", [])
    )
    for check_type in (
        "file_exists",
        "file_absent",
        "file_contains",
        "file_equals",
        "json_equals",
        "command_exits_zero",
        "sqlite_query",
        "output_matches",
    ):
        assert used[check_type] >= 1, check_type


async def test_oracle_passes_every_task(suite: Suite, tmp_path: Path) -> None:
    summary = await run_suite(
        suite, oracle(), trials=1, workers=4, out_dir=tmp_path, run_id="oracle"
    )
    failed = [
        (r.task_id, r.error or r.details) for r in load_results(tmp_path / "oracle") if not r.passed
    ]
    assert failed == []
    assert summary.metrics.success_rate.mean == 1.0
    assert summary.metrics.tool_error_rate.mean == 0.0
    assert summary.counts.errored == 0
    assert all(r.steps <= 5 for r in load_results(tmp_path / "oracle"))


async def test_noop_passes_no_task(suite: Suite, tmp_path: Path) -> None:
    summary = await run_suite(suite, noop(), trials=1, workers=4, out_dir=tmp_path, run_id="noop")
    passed = [r.task_id for r in load_results(tmp_path / "noop") if r.passed]
    assert passed == []
    assert summary.metrics.success_rate.mean == 0.0
    assert summary.counts.errored == 0
    assert summary.failure_taxonomy == {"premature_stop": 36}
