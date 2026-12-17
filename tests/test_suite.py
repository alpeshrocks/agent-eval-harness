from pathlib import Path

import pytest
import yaml

from agent_evals import SuiteError, load_suite, validate_suite
from agent_evals.suite import safe_name
from tests.helpers import ANSWER, HELLO, write_suite


def test_load_suite_reads_tasks_and_defaults(tmp_path: Path) -> None:
    suite = load_suite(write_suite(tmp_path))
    assert suite.name == "mini"
    assert suite.trials == 2
    assert [t.id for t in suite.tasks] == ["answer", "hello"]
    assert suite.sources["hello"].name == "hello.yaml"
    assert suite.task("hello").environment.files == {"in.txt": "seed"}
    with pytest.raises(KeyError):
        suite.task("missing")


@pytest.mark.parametrize(
    "document",
    [
        {"name": "s", "budget": {"max_steps": 7}, "trials": 3},
        {"name": "s", "default_budget": {"max_steps": 7}, "default_trials": 3},
        {"name": "s", "defaults": {"budget": {"max_steps": 7}, "trials": 3}},
    ],
)
def test_suite_defaults_accept_the_plausible_spellings(tmp_path: Path, document: dict) -> None:
    suite = load_suite(write_suite(tmp_path, suite=document))
    assert suite.trials == 3
    assert suite.budget.max_steps == 7
    assert all(t.budget.max_steps == 7 for t in suite.tasks)
    assert suite.budget.max_tokens == 200_000


def test_task_budget_overrides_suite_default_field_by_field(tmp_path: Path) -> None:
    task = {**HELLO, "budget": {"max_seconds": 5}}
    suite = load_suite(
        write_suite(tmp_path, [task], {"name": "s", "budget": {"max_steps": 9, "max_seconds": 60}})
    )
    assert suite.tasks[0].budget.max_seconds == 5
    assert suite.tasks[0].budget.max_steps == 9


def test_suite_name_defaults_to_the_directory(tmp_path: Path) -> None:
    root = write_suite(tmp_path / "my-suite", suite={})
    assert load_suite(root).name == "my-suite"
    assert load_suite(root).trials == 1


def test_json_task_files_are_accepted(tmp_path: Path) -> None:
    import json

    root = write_suite(tmp_path, [HELLO])
    (root / "tasks" / "answer.json").write_text(json.dumps(ANSWER), encoding="utf-8")
    assert [t.id for t in load_suite(root).tasks] == ["answer", "hello"]


def test_every_problem_is_reported_in_one_pass(tmp_path: Path) -> None:
    root = write_suite(tmp_path)
    tasks = root / "tasks"
    (tasks / "dup.yaml").write_text(yaml.safe_dump({**HELLO}), encoding="utf-8")
    (tasks / "nograder.yaml").write_text(
        yaml.safe_dump({"id": "x", "category": "c", "instruction": "i"}), encoding="utf-8"
    )
    (tasks / "badgrader.yaml").write_text(
        yaml.safe_dump(
            {"id": "y", "category": "c", "instruction": "i", "grader": {"type": "vibes"}}
        ),
        encoding="utf-8",
    )
    (tasks / "broken.yaml").write_text("id: [unclosed", encoding="utf-8")
    (tasks / "escape.yaml").write_text(
        yaml.safe_dump(
            {
                **ANSWER,
                "id": "escape",
                "environment": {"files": {"../evil.txt": "x"}, "fixtures": "nowhere"},
                "budget": {"max_steps": 0},
            }
        ),
        encoding="utf-8",
    )
    report = validate_suite(root)
    text = "\n".join(report.errors)
    assert "duplicate task id 'hello'" in text
    assert "nograder.yaml: grader" in text
    assert "badgrader.yaml: grader.type" in text
    assert "broken.yaml: cannot parse" in text
    assert "must be a relative path inside the workdir" in text
    assert "fixtures: directory 'nowhere' not found" in text
    assert "budget values must be positive" in text
    with pytest.raises(SuiteError) as raised:
        load_suite(root)
    assert len(raised.value.problems) == len(report.errors)


def test_missing_pieces_are_errors(tmp_path: Path) -> None:
    assert "is not a directory" in validate_suite(tmp_path / "absent").errors[0]
    (tmp_path / "empty").mkdir()
    errors = validate_suite(tmp_path / "empty").errors
    assert any("suite.yaml is missing" in e for e in errors)
    assert any("no task files" in e for e in errors)


def test_unknown_keys_warn_but_do_not_fail(tmp_path: Path) -> None:
    task = {**HELLO, "difficulty": "easy", "budget": {"max_stepz": 3}}
    report = validate_suite(write_suite(tmp_path, [task]))
    assert report.ok
    assert any("unknown key 'difficulty'" in w for w in report.warnings)
    assert any("budget: unknown key 'max_stepz'" in w for w in report.warnings)


def test_grader_configuration_is_checked(tmp_path: Path) -> None:
    tasks = [
        {**HELLO, "id": "a", "grader": {"type": "programmatic", "config": {}}},
        {**HELLO, "id": "b", "grader": {"type": "match", "config": {"mode": "telepathy"}}},
        {**HELLO, "id": "c", "grader": {"type": "rubric", "config": {"pass_threshold": 3}}},
        {
            **HELLO,
            "id": "d",
            "grader": {"type": "programmatic", "config": {"check": "no.such.module:fn"}},
        },
        {
            **HELLO,
            "id": "e",
            "grader": {"type": "programmatic", "config": {"checks": [{"type": "teleport"}]}},
        },
    ]
    errors = "\n".join(validate_suite(write_suite(tmp_path, tasks)).errors)
    assert "needs config.check" in errors
    assert "unknown match mode 'telepathy'" in errors
    assert "needs config.rubric" in errors
    assert "pass_threshold must be a number between 0 and 1" in errors
    assert "cannot import module 'no.such.module'" in errors
    assert "cannot tell which check this is" in errors


def test_fixtures_resolve_from_the_task_file_or_the_suite_root(tmp_path: Path) -> None:
    root = write_suite(tmp_path, [{**HELLO, "environment": {"fixtures": "fixtures/data"}}])
    (root / "fixtures" / "data").mkdir(parents=True)
    assert validate_suite(root).ok
    root2 = write_suite(tmp_path / "b", [{**HELLO, "environment": {"fixtures": "../fixtures/d"}}])
    (root2 / "fixtures" / "d").mkdir(parents=True)
    assert validate_suite(root2).ok


def test_select_matches_id_or_category_globs(tmp_path: Path) -> None:
    suite = load_suite(write_suite(tmp_path))
    assert [t.id for t in suite.select("he*")] == ["hello"]
    assert [t.id for t in suite.select("qa")] == ["answer"]
    assert len(suite.select(None)) == 2
    assert suite.select("zzz") == []


def test_safe_name_is_identity_for_conventional_ids_and_collisions_are_errors(
    tmp_path: Path,
) -> None:
    assert safe_name("fm-01_rename.v2") == "fm-01_rename.v2"
    assert safe_name("HumanEval/0") == "HumanEval_0"
    assert safe_name("..") == "_"
    tasks = [{**HELLO, "id": "a/b"}, {**ANSWER, "id": "a_b"}]
    root = tmp_path / "s"
    (root / "tasks").mkdir(parents=True)
    (root / "suite.yaml").write_text("name: s\n", encoding="utf-8")
    for index, task in enumerate(tasks):
        (root / "tasks" / f"{index}.yaml").write_text(yaml.safe_dump(task), encoding="utf-8")
    assert any("collides with" in e for e in validate_suite(root).errors)


def test_custom_check_module_is_found_beside_the_suite_from_any_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer keeps evals/adapter.py next to evals/suites/ and names it evals_x.adapter."""
    repo = tmp_path / "repo"
    package = repo / "evals_x"
    task = {
        **HELLO,
        "grader": {"type": "programmatic", "config": {"check": "evals_x.adapter:check"}},
    }
    root = write_suite(package / "suites" / "demo", [task])
    (package / "adapter.py").write_text(
        "def check(task, trajectory, config):\n    return True\n", encoding="utf-8"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.syspath_prepend(str(elsewhere))  # so the test leaves sys.path as it found it
    assert validate_suite(root).errors == []
