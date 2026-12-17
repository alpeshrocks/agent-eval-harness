"""Built-in programmatic checks on the final state of a trial.

The contract names the checks but not the shape of their configuration, and
sibling repositories wrote task files before this module existed. Parsing is
therefore deliberately tolerant: one canonical form is documented
(``{type: file_exists, path: out.txt}``) and the plausible alternatives are
normalised onto it instead of being rejected.
"""

import json
import math
import re
import shlex
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agent_evals.environment import CommandRunner, exec_in_task, run_command, safe_join
from agent_evals.types import PreparedTask, Trajectory

DEFAULT_COMMAND_TIMEOUT = 60.0
_MISSING: Any = object()


class CheckConfigError(ValueError):
    """A check entry in a task file is malformed."""


@dataclass(frozen=True)
class CheckOutcome:
    name: str
    passed: bool
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {"check": self.name, "passed": self.passed, "message": self.message}


@dataclass(frozen=True)
class CheckSpec:
    type: str
    params: Mapping[str, Any]
    label: str
    negate: bool = False


CheckFunction = Callable[[PreparedTask, Trajectory, Mapping[str, Any], CommandRunner], CheckOutcome]

_TYPE_ALIASES: dict[str, str] = {
    "file_exists": "file_exists",
    "exists": "file_exists",
    "path_exists": "file_exists",
    "file_absent": "file_absent",
    "file_not_exists": "file_absent",
    "file_contains": "file_contains",
    "contains": "file_contains",
    "file_equals": "file_equals",
    "equals": "file_equals",
    "json_equals": "json_equals",
    "json": "json_equals",
    "command_exits_zero": "command_exits_zero",
    "command_exit_zero": "command_exits_zero",
    "command_succeeds": "command_exits_zero",
    "command": "command_exits_zero",
    "exits_zero": "command_exits_zero",
    "exit_zero": "command_exits_zero",
    "sqlite_query": "sqlite_query",
    "sqlite_query_result": "sqlite_query",
    "sqlite": "sqlite_query",
    "output_contains": "output_contains",
    "output_equals": "output_equals",
    "output_matches": "output_matches",
}
_TYPE_KEYS = ("type", "kind", "check")
_PRIMARY_PARAM: dict[str, str] = {
    "file_exists": "path",
    "file_absent": "path",
    "file_contains": "path",
    "file_equals": "path",
    "json_equals": "path",
    "command_exits_zero": "argv",
    "sqlite_query": "query",
    "output_contains": "text",
    "output_equals": "expected",
    "output_matches": "pattern",
}


def _pick(params: Mapping[str, Any], *names: str, default: Any = _MISSING) -> Any:
    for name in names:
        if name in params:
            return params[name]
    if default is _MISSING:
        raise CheckConfigError(f"missing parameter: one of {', '.join(names)}")
    return default


def parse_check(entry: Any) -> CheckSpec:
    """Normalise one entry of ``config.checks`` into a ``CheckSpec``."""
    if isinstance(entry, str):
        entry = {"type": entry}
    if not isinstance(entry, Mapping):
        raise CheckConfigError(f"a check must be a mapping, got {type(entry).__name__}")
    params: dict[str, Any] = dict(entry)
    raw_type: str | None = None
    for key in _TYPE_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value.lower() in _TYPE_ALIASES:
            raw_type = value.lower()
            del params[key]
            break
    if raw_type is None:
        named = [k for k in params if isinstance(k, str) and k.lower() in _TYPE_ALIASES]
        # ``contains`` and ``equals`` double as parameter names; prefer the
        # unambiguous key when an entry such as {file_contains: a, contains: b} has both.
        if len(named) > 1:
            named = [k for k in named if k.lower() not in {"contains", "equals", "json", "command"}]
        if len(named) != 1:
            raise CheckConfigError(
                f"cannot tell which check this is: {dict(entry)!r}; "
                "use {type: <check>, ...} with one of " + ", ".join(sorted(set(_PRIMARY_PARAM)))
            )
        raw_type = named[0].lower()
        value = params.pop(named[0])
        if isinstance(value, Mapping):
            params = {**value, **params}
        else:
            # {contains: "x", path: p} names the needle, not the file.
            shorthand = {"contains": "text", "equals": "expected"}
            primary = shorthand.get(raw_type, _PRIMARY_PARAM[_TYPE_ALIASES[raw_type]])
            params.setdefault(primary, value)
    check_type = _TYPE_ALIASES[raw_type]
    negate = bool(params.pop("negate", False))
    label = str(params.pop("label", None) or params.pop("description", None) or "") or check_type
    return CheckSpec(check_type, params, label, negate)


def _read(task: PreparedTask, params: Mapping[str, Any]) -> tuple[str, str | None]:
    """Return ``(relative path, text or None when the file is unreadable)``."""
    relative = str(_pick(params, "path", "file", "filename"))
    try:
        target = safe_join(task.workdir, relative)
    except ValueError as exc:
        raise CheckConfigError(str(exc)) from exc
    if not target.is_file():
        return relative, None
    return relative, target.read_text(encoding="utf-8", errors="replace")


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list | tuple) else [value]


def values_equal(actual: Any, expected: Any, tolerance: float) -> bool:
    """Deep equality with an absolute tolerance on numbers (booleans stay exact)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, int | float) and isinstance(actual, int | float):
        if isinstance(expected, int) and isinstance(actual, int):
            return actual == expected
        return math.isclose(actual, expected, rel_tol=0.0, abs_tol=max(tolerance, 1e-12))
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return expected.keys() == actual.keys() and all(
            values_equal(actual[k], expected[k], tolerance) for k in expected
        )
    if isinstance(expected, list | tuple) and isinstance(actual, list | tuple):
        return len(expected) == len(actual) and all(
            values_equal(a, e, tolerance) for a, e in zip(actual, expected, strict=True)
        )
    return bool(actual == expected)


def _lookup(document: Any, pointer: str) -> Any:
    """Follow a dotted path (``a.b.0``) into a JSON document."""
    current = document
    for part in (p for p in pointer.split(".") if p):
        if isinstance(current, Mapping):
            if part not in current:
                raise KeyError(pointer)
            current = current[part]
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError) as exc:
                raise KeyError(pointer) from exc
        else:
            raise KeyError(pointer)
    return current


def _shorten(value: Any, limit: int = 200) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


def _file_exists(
    task: PreparedTask, _traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    relative = str(_pick(params, "path", "file", "filename"))
    try:
        exists = safe_join(task.workdir, relative).exists()
    except ValueError as exc:
        raise CheckConfigError(str(exc)) from exc
    return CheckOutcome("file_exists", exists, f"{relative} {'exists' if exists else 'is missing'}")


def _file_absent(
    task: PreparedTask, traj: Trajectory, params: Mapping[str, Any], run: CommandRunner
) -> CheckOutcome:
    inner = _file_exists(task, traj, params, run)
    return CheckOutcome("file_absent", not inner.passed, inner.message)


def _file_contains(
    task: PreparedTask, _traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    relative, text = _read(task, params)
    if text is None:
        return CheckOutcome("file_contains", False, f"{relative} is missing")
    pattern = _pick(params, "pattern", default=None)
    use_regex = bool(params.get("regex", False)) or pattern is not None
    needles = _as_list(
        pattern
        if pattern is not None
        else _pick(params, "text", "contains", "substring", "value", "expected", "needle")
    )
    case_sensitive = bool(params.get("case_sensitive", True))
    haystack = text if case_sensitive else text.lower()
    missing: list[str] = []
    for needle in needles:
        needle_text = str(needle)
        if use_regex:
            flags = re.MULTILINE | (0 if case_sensitive else re.IGNORECASE)
            found = re.search(needle_text, text, flags) is not None
        else:
            found = (needle_text if case_sensitive else needle_text.lower()) in haystack
        if not found:
            missing.append(needle_text)
    if missing:
        return CheckOutcome("file_contains", False, f"{relative} lacks {_shorten(missing)}")
    return CheckOutcome("file_contains", True, f"{relative} contains the expected text")


def _file_equals(
    task: PreparedTask, _traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    relative, text = _read(task, params)
    if text is None:
        return CheckOutcome("file_equals", False, f"{relative} is missing")
    expected = str(_pick(params, "expected", "content", "text", "equals", "value"))
    if bool(params.get("normalize_newlines", True)):
        # csv.writer and Windows tools emit CRLF; that is rarely what a task is about.
        text, expected = text.replace("\r\n", "\n"), expected.replace("\r\n", "\n")
    if bool(params.get("strip", True)):
        text, expected = text.strip(), expected.strip()
    if text == expected:
        return CheckOutcome("file_equals", True, f"{relative} matches")
    return CheckOutcome(
        "file_equals",
        False,
        f"{relative} differs: got {_shorten(text)!r}, want {_shorten(expected)!r}",
    )


def _json_equals(
    task: PreparedTask, traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    if any(k in params for k in ("path", "file", "filename")):
        source, text = _read(task, params)
        if text is None:
            return CheckOutcome("json_equals", False, f"{source} is missing")
    else:
        source, text = "final output", traj.final_output
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        return CheckOutcome("json_equals", False, f"{source} is not valid JSON: {exc}")
    pointer = str(_pick(params, "pointer", "key", "field", default=""))
    try:
        actual = _lookup(document, pointer)
    except KeyError:
        return CheckOutcome("json_equals", False, f"{source} has no value at {pointer!r}")
    expected = _pick(params, "expected", "value", "equals", "json")
    tolerance = float(params.get("tolerance", 0.0))
    where = f"{source} at {pointer!r}" if pointer else source
    if values_equal(actual, expected, tolerance):
        return CheckOutcome("json_equals", True, f"{where} matches")
    return CheckOutcome(
        "json_equals", False, f"{where}: got {_shorten(actual)}, want {_shorten(expected)}"
    )


def command_argv(params: Mapping[str, Any]) -> list[str]:
    raw = _pick(params, "argv", "command", "cmd", "args", "run")
    if isinstance(raw, str):
        # Split like a POSIX shell would, but never hand the string to a shell:
        # pipes, redirection and expansion are not interpreted.
        try:
            raw = shlex.split(raw)
        except ValueError as exc:
            raise CheckConfigError(f"cannot split command {raw!r}: {exc}") from exc
    if not isinstance(raw, list | tuple) or not raw or not all(isinstance(a, str) for a in raw):
        raise CheckConfigError(f"command must be a non-empty list of strings, got {raw!r}")
    return list(raw)


def _command_exits_zero(
    task: PreparedTask, _traj: Trajectory, params: Mapping[str, Any], run: CommandRunner
) -> CheckOutcome:
    argv = command_argv(params)
    timeout = float(params.get("timeout", DEFAULT_COMMAND_TIMEOUT))
    expected_exit = int(_pick(params, "expect_exit", "exit_code", default=0))
    result = exec_in_task(task, argv, timeout=timeout, runner=run)
    shown = " ".join(argv)
    if result.timed_out or result.returncode != expected_exit:
        return CheckOutcome("command_exits_zero", False, f"`{shown}` {result.describe(800)}")
    wanted = params.get("stdout_contains")
    if wanted is not None:
        missing = [str(w) for w in _as_list(wanted) if str(w) not in result.stdout]
        if missing:
            return CheckOutcome(
                "command_exits_zero", False, f"`{shown}` output lacks {_shorten(missing)}"
            )
    return CheckOutcome("command_exits_zero", True, f"`{shown}` exited {expected_exit}")


def _sqlite_query(
    task: PreparedTask, _traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    relative = str(_pick(params, "database", "db", "path", "file"))
    query = str(_pick(params, "query", "sql"))
    expected = _pick(params, "expected", "rows", "result", "equals")
    tolerance = float(params.get("tolerance", 0.0))
    try:
        database = safe_join(task.workdir, relative)
    except ValueError as exc:
        raise CheckConfigError(str(exc)) from exc
    if not database.is_file():
        return CheckOutcome("sqlite_query", False, f"{relative} is missing")
    try:
        # Read-only so a check can never repair the state it is meant to inspect.
        connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
        try:
            rows = [list(row) for row in connection.execute(query).fetchall()]
        finally:
            connection.close()
    except sqlite3.Error as exc:
        return CheckOutcome("sqlite_query", False, f"query failed on {relative}: {exc}")
    actual: Any = rows
    if not isinstance(expected, list | tuple):
        actual = rows[0][0] if rows and rows[0] else None
    elif expected and not isinstance(expected[0], list | tuple) and all(len(r) == 1 for r in rows):
        actual = [row[0] for row in rows]
    if values_equal(actual, expected, tolerance):
        return CheckOutcome("sqlite_query", True, f"query on {relative} returned the expected rows")
    return CheckOutcome(
        "sqlite_query",
        False,
        f"query on {relative}: got {_shorten(actual)}, want {_shorten(expected)}",
    )


def _output_contains(
    _task: PreparedTask, traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    needles = [str(n) for n in _as_list(_pick(params, "text", "contains", "value", "expected"))]
    case_sensitive = bool(params.get("case_sensitive", True))
    haystack = traj.final_output if case_sensitive else traj.final_output.lower()
    missing = [n for n in needles if (n if case_sensitive else n.lower()) not in haystack]
    if missing:
        return CheckOutcome("output_contains", False, f"final output lacks {_shorten(missing)}")
    return CheckOutcome("output_contains", True, "final output contains the expected text")


def _output_equals(
    _task: PreparedTask, traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    expected = str(_pick(params, "expected", "text", "value", "equals"))
    actual = traj.final_output
    if bool(params.get("strip", True)):
        actual, expected = actual.strip(), expected.strip()
    if not bool(params.get("case_sensitive", True)):
        actual, expected = actual.lower(), expected.lower()
    if actual == expected:
        return CheckOutcome("output_equals", True, "final output matches")
    return CheckOutcome(
        "output_equals", False, f"final output {_shorten(actual)!r} != {_shorten(expected)!r}"
    )


def _output_matches(
    _task: PreparedTask, traj: Trajectory, params: Mapping[str, Any], _run: CommandRunner
) -> CheckOutcome:
    pattern = str(_pick(params, "pattern", "regex", "expected"))
    flags = re.MULTILINE | (0 if bool(params.get("case_sensitive", True)) else re.IGNORECASE)
    try:
        found = re.search(pattern, traj.final_output, flags) is not None
    except re.error as exc:
        raise CheckConfigError(f"invalid regular expression {pattern!r}: {exc}") from exc
    message = "matches" if found else "does not match"
    return CheckOutcome("output_matches", found, f"final output {message} /{pattern}/")


CHECKS: dict[str, CheckFunction] = {
    "file_exists": _file_exists,
    "file_absent": _file_absent,
    "file_contains": _file_contains,
    "file_equals": _file_equals,
    "json_equals": _json_equals,
    "command_exits_zero": _command_exits_zero,
    "sqlite_query": _sqlite_query,
    "output_contains": _output_contains,
    "output_equals": _output_equals,
    "output_matches": _output_matches,
}


def run_check(
    spec: CheckSpec,
    task: PreparedTask,
    trajectory: Trajectory,
    runner: CommandRunner = run_command,
) -> CheckOutcome:
    """Run one check; a malformed entry fails that check instead of the whole grade."""
    try:
        outcome = CHECKS[spec.type](task, trajectory, spec.params, runner)
    except CheckConfigError as exc:
        return CheckOutcome(spec.label, False, f"invalid check configuration: {exc}")
    passed = (not outcome.passed) if spec.negate else outcome.passed
    message = f"(negated) {outcome.message}" if spec.negate else outcome.message
    return CheckOutcome(spec.label, passed, message)


def validate_checks(entries: Sequence[Any]) -> list[str]:
    """Static problems in ``config.checks``, for ``evals validate``."""
    problems: list[str] = []
    for index, entry in enumerate(entries):
        try:
            spec = parse_check(entry)
            if spec.type == "command_exits_zero":
                command_argv(spec.params)
        except CheckConfigError as exc:
            problems.append(f"checks[{index}]: {exc}")
    return problems
