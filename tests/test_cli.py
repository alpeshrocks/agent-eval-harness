import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_evals import __version__
from agent_evals.cli import app
from agent_evals.loading import LoadError, load_agent, load_judge, parse_agent_args
from tests.helpers import HELLO, write_suite

runner = CliRunner()

ADAPTER = """
from agent_evals import PreparedTask, Trajectory


class Fixed:
    def __init__(self, answer: object = "42", name: str = "fixed") -> None:
        self.name = name
        self.answer = str(answer)  # --agent-arg answer=42 arrives as a JSON number

    async def run(self, task: PreparedTask) -> Trajectory:
        (task.workdir / "out.txt").write_text("hello", encoding="utf-8")
        return Trajectory(task_id=task.spec.id, agent=self.name, final_output=self.answer)


def make_agent(**kwargs):
    return Fixed(**kwargs)


INSTANCE = Fixed(name="instance")
NOT_AN_AGENT = object()
"""


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    return write_suite(tmp_path / "suite")


def invoke(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, list(args))
    return result.exit_code, result.output


def test_version() -> None:
    code, output = invoke("--version")
    assert code == 0
    assert __version__ in output


def test_validate_reports_success_and_every_error(suite: Path, tmp_path: Path) -> None:
    code, output = invoke("validate", "--suite", str(suite))
    assert code == 0
    assert "valid. Suite 'mini': 2 tasks in 2 categories" in output

    (suite / "tasks" / "bad.yaml").write_text("id: bad\ncategory: c\n", encoding="utf-8")
    (suite / "tasks" / "warn.yaml").write_text(
        "id: w\ncategory: c\ninstruction: i\nspeed: fast\ngrader: {type: match, config: {expected: x}}\n",
        encoding="utf-8",
    )
    code, output = invoke("validate", "--suite", str(suite))
    assert code == 1
    assert "error: tasks/bad.yaml: instruction" in output
    assert "error: tasks/bad.yaml: grader" in output
    assert "warning: tasks/warn.yaml: unknown key 'speed'" in output
    assert "invalid (2 errors, 1 warnings)" in output


def test_list_tasks_text_json_and_filter(suite: Path) -> None:
    code, output = invoke("list-tasks", "--suite", str(suite))
    assert code == 0
    assert "hello" in output
    assert "programmatic" in output
    assert "2 tasks" in output
    code, output = invoke("list-tasks", "--suite", str(suite), "--filter", "qa", "--json")
    assert [row["id"] for row in json.loads(output)] == ["answer"]


def test_run_report_and_diff_round_trip(suite: Path, tmp_path: Path) -> None:
    out = tmp_path / "runs"
    code, output = invoke(
        "run",
        "--suite",
        str(suite),
        "--agent",
        "oracle",
        "--trials",
        "2",
        "--workers",
        "2",
        "--seed",
        "1",
        "--run-id",
        "a",
        "--out",
        str(out),
    )
    assert code == 0, output
    assert "PASS  hello  trial 0" in output
    assert "success      100.0% [51.0, 100.0]" in output
    code, output = invoke(
        "run",
        "--suite",
        str(suite),
        "--agent",
        "noop",
        "--trials",
        "2",
        "--run-id",
        "b",
        "--out",
        str(out),
        "--quiet",
        "--rate-limit",
        "100",
    )
    assert code == 0
    assert "PASS" not in output
    assert "FAIL" not in output
    assert "failures     premature_stop=4" in output

    code, markdown = invoke("report", str(out / "a"))
    assert code == 0
    assert "| Success rate | 100.0% [51.0, 100.0] | 4 |" in markdown
    assert "## Success rate by category" in markdown
    code, as_json = invoke("report", str(out / "b"), "--format", "json")
    document = json.loads(as_json)
    assert document["summary"]["metrics"]["success_rate"]["mean"] == 0.0
    assert document["tasks"][0]["labels"] == ["premature_stop"]
    target = tmp_path / "report.md"
    code, output = invoke("report", str(out / "a"), "--out", str(target))
    assert target.read_text().startswith("# Evaluation report: `a`")
    code, output = invoke("report", str(out / "a"), "--format", "html")
    assert code == 0
    assert (out / "a" / "report.html").read_text().startswith("<!DOCTYPE html>")

    code, output = invoke("diff", str(out / "a"), str(out / "b"))
    assert code == 0
    assert "## Pass to fail (regressions): 2" in output
    assert "| hello | files | 2/2 | 0/2 |" in output
    code, output = invoke("diff", str(out / "a"), str(out / "b"), "--format", "json")
    assert len(json.loads(output)["pass_to_fail"]) == 2

    code, output = invoke("compare", str(out / "a"), str(out / "b"))
    assert code == 0
    assert "| `a` | oracle |" in output
    assert "| `b` | noop |" in output


def test_run_resume_and_existing_run_errors(suite: Path, tmp_path: Path) -> None:
    out = str(tmp_path / "runs")
    base = ["run", "--suite", str(suite), "--agent", "noop", "--run-id", "r", "--out", out, "-q"]
    assert invoke(*base, "--trials", "1")[0] == 0
    code, output = invoke(*base, "--trials", "1")
    assert code == 2
    assert "already holds a run" in output
    code, output = invoke(*base, "--trials", "3", "--resume")
    assert code == 0
    assert "trials       6/6 completed" in output


def test_run_with_an_adapter_file_and_agent_args(suite: Path, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "adapter.py").write_text(ADAPTER, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    code, output = invoke(
        "run",
        "--suite",
        str(suite),
        "--agent",
        "adapter.py:make_agent",
        "--agent-arg",
        "answer=42",
        "--agent-arg",
        "name=custom",
        "--trials",
        "1",
        "--out",
        str(tmp_path / "runs"),
        "--run-id",
        "x",
    )
    assert code == 0, output
    assert "agent        custom" in output
    assert "success      100.0%" in output
    meta = json.loads((tmp_path / "runs" / "x" / "run.json").read_text())
    assert meta["agent_spec"] == "adapter.py:make_agent"
    assert meta["agent_args"] == {"answer": 42, "name": "custom"}


def test_run_with_a_dotted_module_in_the_current_directory(
    suite: Path, tmp_path: Path, monkeypatch
) -> None:
    package = tmp_path / "evals_pkg"
    package.mkdir()
    (package / "adapter.py").write_text(ADAPTER, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    code, output = invoke(
        "run",
        "--suite",
        str(suite),
        "--agent",
        "evals_pkg.adapter:make_agent",
        "--trials",
        "1",
        "--out",
        str(tmp_path / "runs"),
        "-q",
    )
    assert code == 0, output
    assert "agent        fixed" in output


def test_bad_specifications_exit_with_a_clear_message(
    suite: Path, tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "adapter.py").write_text(ADAPTER, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    base = ["run", "--suite", str(suite), "--out", str(tmp_path / "runs")]
    for spec, message in (
        ("no.such.module:make", "cannot import module"),
        ("adapter.py:missing", "has no attribute"),
        ("adapter.py:NOT_AN_AGENT", "does not satisfy the Agent protocol"),
        ("nocolon", "expected 'package.module:name'"),
        ("absent.py:make", "not found"),
    ):
        code, output = invoke(*base, "--agent", spec)
        assert code == 2, spec
        assert message in output, output
    code, output = invoke(*base, "--agent", "noop", "--agent-arg", "novalue")
    assert code == 2
    assert "expects key=value" in output
    code, output = invoke(*base, "--agent", "noop", "--agent-arg", "bogus=1")
    assert code == 2
    assert "rejected its arguments" in output
    code, output = invoke("run", "--suite", str(tmp_path / "missing"), "--agent", "noop")
    assert code == 1
    assert "is not a directory" in output
    code, output = invoke("report", str(tmp_path))
    assert code == 2
    assert "is not a run directory" in output


def test_parse_agent_args_json_then_string() -> None:
    parsed = parse_agent_args(
        ["n=3", "rate=0.5", "flag=true", "name=opus", 'steps=[{"a": 1}]', "url=http://x/y=z"]
    )
    assert parsed == {
        "n": 3,
        "rate": 0.5,
        "flag": True,
        "name": "opus",
        "steps": [{"a": 1}],
        "url": "http://x/y=z",
    }
    with pytest.raises(LoadError):
        parse_agent_args(["=x"])


def test_load_agent_accepts_factories_classes_and_instances(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "adapter.py").write_text(ADAPTER, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert load_agent("adapter.py:make_agent", {"name": "f"}).name == "f"
    assert load_agent("adapter.py:Fixed", {"name": "c"}).name == "c"
    assert load_agent("adapter.py:INSTANCE").name == "instance"
    with pytest.raises(LoadError, match="takes no arguments"):
        load_agent("adapter.py:INSTANCE", {"name": "x"})
    assert load_agent("noisy", {"failure_rate": 0.25}).name == "noisy-0.25"


def test_load_judge(tmp_path: Path, monkeypatch) -> None:
    from agent_evals.graders.rubric import KeywordJudge

    assert load_judge(None) is None
    assert isinstance(load_judge("keyword"), KeywordJudge)
    assert isinstance(load_judge("agent_evals.graders.rubric:KeywordJudge"), KeywordJudge)
    assert type(load_judge("anthropic")).__name__ == "AnthropicJudge"
    with pytest.raises(LoadError, match="no judge"):
        load_judge("agent_evals.agents:noop")


def test_rubric_suite_runs_offline_with_the_keyword_judge(tmp_path: Path) -> None:
    task = {
        **HELLO,
        "id": "essay",
        "grader": {
            "type": "rubric",
            "config": {"rubric": "- says 'hello'", "pass_threshold": 0.75},
        },
        "metadata": {"solution": [{"final_output": "hello there"}]},
    }
    suite = write_suite(tmp_path / "suite", [task])
    out = str(tmp_path / "runs")
    code, output = invoke(
        "run", "--suite", str(suite), "--agent", "oracle", "--judge", "keyword", "--out", out, "-q"
    )
    assert code == 0
    assert "success      100.0%" in output
    assert "judge_score  1.000" in output
    code, output = invoke(
        "run", "--suite", str(suite), "--agent", "oracle", "--out", out, "-q", "--run-id", "nojudge"
    )
    assert "success      0.0%" in output
    assert "2 errored" in output
