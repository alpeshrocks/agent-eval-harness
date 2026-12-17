"""Acceptance test: a new agent is evaluated by writing one adapter file."""

import ast
from pathlib import Path

from typer.testing import CliRunner

from agent_evals import Agent, load_summary
from agent_evals.cli import app
from agent_evals.loading import load_agent
from agent_evals.store import load_results

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "examples" / "adapter.py"
runner = CliRunner()


def test_the_adapter_is_one_small_file_that_imports_only_public_names() -> None:
    source = ADAPTER.read_text(encoding="utf-8")
    code_lines = [line for line in source.split('"""', 2)[2].splitlines() if line.strip()]
    assert len(code_lines) <= 30
    imported = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)]
    assert [node.module for node in imported] == ["agent_evals"]
    assert isinstance(load_agent(f"{ADAPTER}:ShoutAgent"), Agent)


def test_the_readme_shows_the_adapter_file_verbatim() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert ADAPTER.read_text(encoding="utf-8").strip() in readme


def test_one_command_evaluates_the_adapter(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--suite", str(ROOT / "examples" / "suite"),
            "--agent", f"{ADAPTER}:ShoutAgent",
            "--trials", "2",
            "--out", str(tmp_path),
            "--run-id", "example",
            "--quiet",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    summary = load_summary(tmp_path / "example")
    assert summary.agent == "shout"
    assert summary.metrics.success_rate.mean == 4 / 6
    assert summary.failure_taxonomy == {"incorrect_result": 2}
    failed = {r.task_id for r in load_results(tmp_path / "example") if not r.passed}
    assert failed == {"reverse-file"}
