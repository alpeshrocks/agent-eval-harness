import gzip
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_evals import Event, PreparedTask, Trajectory, load_suite, run_suite
from agent_evals.agents import noop, oracle
from agent_evals.cli import app
from agent_evals.html_report import MAX_FIELD_CHARS, build_payload, embed_json, render_html
from agent_evals.loaders import load_humaneval, write_suite
from agent_evals.loaders.humaneval import HumanEvalFormatError, check_program, read_records
from agent_evals.report import load_run
from agent_evals.store import load_results
from tests.helpers import make_suite

SAMPLE = Path(__file__).parent / "fixtures" / "humaneval_sample.jsonl"
runner = CliRunner()
HOSTILE = "</script><script>alert('xss')</script><img src=x onerror=alert(1)> & \u2028"


class HostileAgent:
    """Returns output that would break out of a naive HTML report."""

    name = "hostile"

    async def run(self, task: PreparedTask) -> Trajectory:
        events = [
            Event(kind="model_call", step=0, started_at=1.0, model="m"),
            Event(
                kind="tool_call",
                step=0,
                started_at=1.0,
                tool="read_file",
                arguments={"path": HOSTILE},
                result="x" * (MAX_FIELD_CHARS + 500),
            ),
            Event(kind="message", step=0, started_at=1.0, role="assistant", content=HOSTILE),
        ]
        return Trajectory(
            task_id=task.spec.id, agent=self.name, events=events, final_output=HOSTILE
        )


def embedded_data(html: str) -> dict:
    match = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.DOTALL)
    assert match is not None
    return json.loads(match.group(1))


async def test_html_report_is_self_contained_and_escapes_untrusted_output(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite")
    await run_suite(suite, HostileAgent(), trials=2, out_dir=tmp_path / "runs", run_id="</title>r")
    run_dir = tmp_path / "runs" / "</title>r"
    meta, results, summary = load_run(run_dir)
    html = render_html(run_dir, meta, results, summary)

    assert html.startswith("<!DOCTYPE html>")
    assert "<title>Evaluation report: &lt;/title&gt;r</title>" in html
    # No external resource of any kind: the file must work offline and from file://.
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", html)
    assert "@import" not in html
    assert html.count("<script") == 2
    assert html.count("</script>") == 2
    assert "alert('xss')" not in html.replace("\\u003c", "<").split('id="data">')[0]
    assert "<img src=x" not in html
    assert "innerHTML" not in html

    data = embedded_data(html)
    assert data["summary"]["run_id"] == "</title>r"
    trial = data["trials"]["hello"][0]
    assert trial["final_output"] == HOSTILE
    assert trial["events"][2]["content"] == HOSTILE
    assert json.loads(trial["events"][1]["arguments"]) == {"path": HOSTILE}
    assert trial["events"][1]["result"].endswith("[truncated 500 characters]")
    assert len(trial["events"][0]["span_id"]) == 16
    assert set(data["labels"]) >= {"loop", "premature_stop"}
    assert len(data["tasks"]) == 2
    assert len(data["trials"]["answer"]) == 2


def test_embed_json_cannot_close_the_script_element() -> None:
    text = embed_json({"a": "</script>", "b": "<!--", "c": "&amp;", "d": "\u2028\u2029"})
    assert "<" not in text
    assert ">" not in text
    assert "&" not in text
    assert "\u2028" not in text
    assert json.loads(text) == {"a": "</script>", "b": "<!--", "c": "&amp;", "d": "\u2028\u2029"}


async def test_html_payload_tolerates_missing_trajectory_files(tmp_path: Path) -> None:
    suite = make_suite(tmp_path / "suite")
    await run_suite(suite, noop(), trials=1, out_dir=tmp_path / "runs", run_id="r")
    run_dir = tmp_path / "runs" / "r"
    (run_dir / "trajectories" / "hello" / "0.jsonl").unlink()
    meta, results, summary = load_run(run_dir)
    payload = build_payload(run_dir, meta, results, summary)
    assert payload["trials"]["hello"][0]["events"] == []
    assert payload["trials"]["hello"][0]["failure_label"] == "premature_stop"


def test_humaneval_records_become_tasks() -> None:
    tasks = load_humaneval(SAMPLE)
    assert [t.id for t in tasks] == ["Synthetic-0", "Synthetic-1", "Synthetic-2"]
    first = tasks[0]
    assert first.category == "humaneval"
    assert first.metadata["source_id"] == "Synthetic/0"
    assert first.metadata["entry_point"] == "add_one"
    assert first.environment.files == {"solution.py": read_records(SAMPLE)[0]["prompt"]}
    assert "`add_one`" in first.instruction
    check = first.grader.config["checks"][0]
    assert check["argv"][:2] == ["python", "-c"]
    # Same assembly as the reference harness: candidate, then test, then check(entry_point).
    assert check["argv"][2].endswith("    assert candidate(-1) == 0\n\ncheck(add_one)\n")
    assert "def check(candidate):" in check_program(read_records(SAMPLE)[1])
    assert "assert candidate" not in json.dumps(first.environment.files)  # tests stay hidden
    assert len(load_humaneval(SAMPLE, limit=2)) == 2
    assert (
        load_humaneval(SAMPLE, image="python:3.12-slim")[0].environment.image == "python:3.12-slim"
    )


async def test_converted_suite_is_solved_by_the_canonical_solution_only(tmp_path: Path) -> None:
    suite_dir = write_suite(load_humaneval(SAMPLE), tmp_path / "suite")
    suite = load_suite(suite_dir)
    assert len(suite.tasks) == 3
    solved = await run_suite(suite, oracle(), trials=1, out_dir=tmp_path / "runs", run_id="oracle")
    assert solved.metrics.success_rate.mean == 1.0
    unsolved = await run_suite(suite, noop(), trials=1, out_dir=tmp_path / "runs", run_id="noop")
    assert unsolved.metrics.success_rate.mean == 0.0
    details = load_results(tmp_path / "runs" / "noop")[0].details
    assert details["checks"][0]["passed"] is False


def test_humaneval_gzip_and_malformed_input(tmp_path: Path) -> None:
    packed = tmp_path / "HumanEval.jsonl.gz"
    with gzip.open(packed, "wt", encoding="utf-8") as handle:
        handle.write(SAMPLE.read_text(encoding="utf-8"))
    assert len(load_humaneval(packed)) == 3
    for content, message in (
        (
            '{"task_id": "x/0", "prompt": "p"}\n',
            "missing or non-string keys: canonical_solution, test, entry_point",
        ),
        ("not json\n", "not valid JSON"),
        ("[1, 2]\n", "expected a JSON object"),
        (
            SAMPLE.read_text().splitlines()[0] * 1
            + "\n"
            + SAMPLE.read_text().splitlines()[0]
            + "\n",
            "duplicate task_id",
        ),
    ):
        bad = tmp_path / "bad.jsonl"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(HumanEvalFormatError, match=message):
            load_humaneval(bad)


def test_cli_import_humaneval(tmp_path: Path) -> None:
    out = tmp_path / "suite"
    result = runner.invoke(
        app, ["import-humaneval", str(SAMPLE), "--out", str(out), "--limit", "2"]
    )
    assert result.exit_code == 0
    assert "wrote 2 tasks" in result.output
    assert runner.invoke(app, ["validate", "--suite", str(out)]).exit_code == 0
    missing = runner.invoke(
        app, ["import-humaneval", str(tmp_path / "none.jsonl"), "--out", str(out)]
    )
    assert missing.exit_code == 2
