import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from agent_evals import GraderSpec, PreparedTask, Task, Trajectory
from agent_evals.graders.checks import (
    CheckConfigError,
    parse_check,
    run_check,
    validate_checks,
    values_equal,
)


@pytest.fixture
def prepared(tmp_path: Path) -> PreparedTask:
    (tmp_path / "out.txt").write_text("Hello World\nline two\n", encoding="utf-8")
    (tmp_path / "data.json").write_text(
        json.dumps({"total": 10.5, "items": [1, 2, 3], "nested": {"ok": True, "name": "x"}}),
        encoding="utf-8",
    )
    (tmp_path / "ok.py").write_text("print('fine')\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("raise SystemExit(2)\n", encoding="utf-8")
    connection = sqlite3.connect(tmp_path / "db.sqlite")
    connection.execute("CREATE TABLE users (name TEXT, age INTEGER)")
    connection.executemany("INSERT INTO users VALUES (?, ?)", [("ann", 30), ("bob", 41)])
    connection.commit()
    connection.close()
    task = Task(id="t", category="c", instruction="i", grader=GraderSpec(type="programmatic"))
    return PreparedTask(spec=task, workdir=tmp_path, trial=0, seed=0)


def outcome(prepared: PreparedTask, entry: Any, output: str = "") -> bool:
    trajectory = Trajectory(task_id="t", agent="a", final_output=output)
    return run_check(parse_check(entry), prepared, trajectory).passed


PASSING: list[Any] = [
    {"type": "file_exists", "path": "out.txt"},
    {"type": "file_absent", "path": "nope.txt"},
    {"type": "file_contains", "path": "out.txt", "text": "Hello"},
    {"type": "file_contains", "path": "out.txt", "text": ["Hello", "line two"]},
    {"type": "file_contains", "path": "out.txt", "text": "hello world", "case_sensitive": False},
    {"type": "file_contains", "path": "out.txt", "pattern": r"^line \w+$"},
    {"type": "file_equals", "path": "out.txt", "expected": "Hello World\nline two"},
    {"type": "json_equals", "path": "data.json", "pointer": "total", "expected": 10.5},
    {"type": "json_equals", "path": "data.json", "pointer": "items.1", "expected": 2},
    {
        "type": "json_equals",
        "path": "data.json",
        "pointer": "nested",
        "expected": {"ok": True, "name": "x"},
    },
    {
        "type": "json_equals",
        "path": "data.json",
        "pointer": "total",
        "expected": 10.4,
        "tolerance": 0.2,
    },
    {"type": "command_exits_zero", "argv": ["python", "ok.py"]},
    {"type": "command_exits_zero", "argv": ["python", "ok.py"], "stdout_contains": "fine"},
    {"type": "command_exits_zero", "argv": ["python", "bad.py"], "expect_exit": 2},
    {
        "type": "sqlite_query",
        "database": "db.sqlite",
        "query": "SELECT COUNT(*) FROM users",
        "expected": 2,
    },
    {
        "type": "sqlite_query",
        "database": "db.sqlite",
        "query": "SELECT name FROM users ORDER BY age",
        "expected": ["ann", "bob"],
    },
    {
        "type": "sqlite_query",
        "database": "db.sqlite",
        "query": "SELECT name, age FROM users ORDER BY age",
        "expected": [["ann", 30], ["bob", 41]],
    },
    {"type": "file_exists", "path": "nope.txt", "negate": True},
]

FAILING: list[Any] = [
    {"type": "file_exists", "path": "nope.txt"},
    {"type": "file_absent", "path": "out.txt"},
    {"type": "file_contains", "path": "out.txt", "text": "hello"},
    {"type": "file_contains", "path": "nope.txt", "text": "x"},
    {"type": "file_equals", "path": "out.txt", "expected": "Hello"},
    {"type": "file_equals", "path": "out.txt", "expected": "Hello World\nline two", "strip": False},
    {"type": "json_equals", "path": "data.json", "pointer": "total", "expected": 11},
    {"type": "json_equals", "path": "data.json", "pointer": "missing.key", "expected": 1},
    {"type": "json_equals", "path": "out.txt", "expected": {}},
    {"type": "json_equals", "path": "data.json", "pointer": "nested.ok", "expected": 1},
    {"type": "command_exits_zero", "argv": ["python", "bad.py"]},
    {"type": "command_exits_zero", "argv": ["python", "ok.py"], "stdout_contains": "absent"},
    {
        "type": "command_exits_zero",
        "argv": ["python", "-c", "import time; time.sleep(5)"],
        "timeout": 0.2,
    },
    {
        "type": "sqlite_query",
        "database": "db.sqlite",
        "query": "SELECT COUNT(*) FROM users",
        "expected": 3,
    },
    {"type": "sqlite_query", "database": "db.sqlite", "query": "SELECT * FROM nope", "expected": 0},
    {"type": "sqlite_query", "database": "none.sqlite", "query": "SELECT 1", "expected": 1},
    {"type": "file_exists", "path": "../outside.txt"},
    {"type": "file_contains", "path": "out.txt"},
]


@pytest.mark.parametrize("entry", PASSING, ids=lambda e: json.dumps(e)[:60])
def test_checks_that_pass(prepared: PreparedTask, entry: Any) -> None:
    assert outcome(prepared, entry)


@pytest.mark.parametrize("entry", FAILING, ids=lambda e: json.dumps(e)[:60])
def test_checks_that_fail(prepared: PreparedTask, entry: Any) -> None:
    assert not outcome(prepared, entry)


@pytest.mark.parametrize(
    ("entry", "expected_type", "expected_params"),
    [
        ({"type": "file_exists", "path": "a"}, "file_exists", {"path": "a"}),
        ({"kind": "exists", "file": "a"}, "file_exists", {"file": "a"}),
        ({"check": "file_exists", "path": "a"}, "file_exists", {"path": "a"}),
        ({"file_exists": "a"}, "file_exists", {"path": "a"}),
        ({"file_exists": {"path": "a"}}, "file_exists", {"path": "a"}),
        ({"file_contains": "a", "text": "x"}, "file_contains", {"path": "a", "text": "x"}),
        ({"file_contains": "a", "contains": "x"}, "file_contains", {"path": "a", "contains": "x"}),
        ({"contains": "x", "path": "a"}, "file_contains", {"path": "a", "text": "x"}),
        ({"equals": "x", "path": "a"}, "file_equals", {"path": "a", "expected": "x"}),
        ({"command": ["true"]}, "command_exits_zero", {"argv": ["true"]}),
        ({"type": "command", "command": ["true"]}, "command_exits_zero", {"command": ["true"]}),
        ({"sqlite_query": "SELECT 1", "db": "d", "expected": 1}, "sqlite_query", None),
        ({"type": "JSON_EQUALS", "path": "a", "expected": 1}, "json_equals", None),
        ("file_exists", "file_exists", {}),
    ],
)
def test_check_entries_are_normalised(entry: Any, expected_type: str, expected_params: Any) -> None:
    spec = parse_check(entry)
    assert spec.type == expected_type
    if expected_params is not None:
        assert dict(spec.params) == expected_params


def test_shorthand_checks_run(prepared: PreparedTask) -> None:
    assert outcome(prepared, {"file_exists": "out.txt"})
    assert outcome(prepared, {"contains": "Hello", "path": "out.txt"})
    assert outcome(prepared, {"command": "python ok.py"})
    assert outcome(
        prepared,
        {
            "sqlite_query": "SELECT age FROM users WHERE name='bob'",
            "db": "db.sqlite",
            "expected": 41,
        },
    )


def test_output_checks(prepared: PreparedTask) -> None:
    assert outcome(prepared, {"type": "output_contains", "text": "42"}, "The answer is 42.")
    assert not outcome(prepared, {"type": "output_contains", "text": "42"}, "")
    assert outcome(prepared, {"type": "output_equals", "expected": "42"}, " 42\n")
    assert not outcome(prepared, {"type": "output_equals", "expected": "42"}, "42!")
    assert outcome(prepared, {"type": "output_matches", "pattern": r"\b4\d\b"}, "about 42")
    assert not outcome(prepared, {"type": "output_matches", "pattern": "("}, "x")
    assert outcome(prepared, {"type": "json_equals", "expected": {"a": 1}}, '{"a": 1}')


def test_unparseable_entries_raise_and_are_listed_by_validation() -> None:
    for entry in [{"path": "a"}, 7, {"file_exists": "a", "file_equals": "b"}, {"type": "teleport"}]:
        with pytest.raises(CheckConfigError):
            parse_check(entry)
    problems = validate_checks([{"type": "file_exists", "path": "a"}, {"bogus": 1}, {"command": 5}])
    assert len(problems) == 2
    assert problems[0].startswith("checks[1]")
    assert problems[1].startswith("checks[2]")


def test_sqlite_check_cannot_modify_the_database(prepared: PreparedTask) -> None:
    entry = {
        "type": "sqlite_query",
        "database": "db.sqlite",
        "query": "DELETE FROM users",
        "expected": [],
    }
    assert not outcome(prepared, entry)
    assert outcome(
        prepared, {"sqlite_query": "SELECT COUNT(*) FROM users", "db": "db.sqlite", "expected": 2}
    )


def test_values_equal_is_strict_about_booleans_and_tolerant_about_floats() -> None:
    assert values_equal(1.0000001, 1.0, 1e-3)
    assert not values_equal(1.1, 1.0, 1e-3)
    assert values_equal(3, 3.0, 0.0)
    assert not values_equal(True, 1, 0.0)
    assert not values_equal(1, True, 0.0)
    assert values_equal({"a": [1, 2.0]}, {"a": [1, 2]}, 0.0)
    assert not values_equal({"a": 1}, {"a": 1, "b": 2}, 0.0)
    assert not values_equal([1, 2], [1, 2, 3], 0.0)
    assert values_equal("x", "x", 0.0)
    assert values_equal(None, None, 0.0)
