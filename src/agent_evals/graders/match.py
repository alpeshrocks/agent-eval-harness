"""Match grader: exact, substring, regular-expression or fuzzy comparison of the output."""

import difflib
import re
from collections.abc import Mapping
from typing import Any

from agent_evals.environment import safe_join
from agent_evals.types import GradeResult, PreparedTask, Trajectory

DEFAULT_FUZZY_THRESHOLD = 0.8
_MODE_ALIASES = {
    "exact": "exact",
    "equals": "exact",
    "contains": "contains",
    "substring": "contains",
    "includes": "contains",
    "regex": "regex",
    "pattern": "regex",
    "fuzzy": "fuzzy",
    "similarity": "fuzzy",
}
_EXPECTED_KEYS = ("expected", "target", "answer", "answers", "value", "pattern")


def _mode(config: Mapping[str, Any]) -> str:
    raw = config.get("mode") or config.get("method") or config.get("match")
    if raw is None:
        return "fuzzy" if config.get("fuzzy") or "threshold" in config else "exact"
    return _MODE_ALIASES.get(str(raw).lower(), "")


def _expected(config: Mapping[str, Any]) -> list[str] | None:
    for key in _EXPECTED_KEYS:
        if key in config:
            value = config[key]
            return [str(v) for v in value] if isinstance(value, list) else [str(value)]
    return None


def validate_config(config: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    if not _mode(config):
        raw = config.get("mode") or config.get("method") or config.get("match")
        problems.append(f"unknown match mode {raw!r}; use exact, contains, regex or fuzzy")
    expected = _expected(config)
    if not expected:
        problems.append("match grader needs config.expected (a string or a list of strings)")
    elif _mode(config) == "regex":
        for pattern in expected:
            try:
                re.compile(pattern)
            except re.error as exc:
                problems.append(f"invalid regular expression {pattern!r}: {exc}")
    return problems


def normalise(text: str, *, case_sensitive: bool, collapse_whitespace: bool, strip: bool) -> str:
    if collapse_whitespace:
        text = " ".join(text.split())
    elif strip:
        text = text.strip()
    return text if case_sensitive else text.lower()


def similarity(a: str, b: str) -> float:
    """Ratcliff/Obershelp similarity in [0, 1]; 1.0 means identical."""
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def grade_match(
    task: PreparedTask, trajectory: Trajectory, config: Mapping[str, Any]
) -> GradeResult:
    mode = _mode(config)
    expected = _expected(config)
    if not mode or not expected:
        return GradeResult(
            passed=False, details={"grader_error": "; ".join(validate_config(config))}
        )
    source = config.get("path") or config.get("file")
    if source:
        target = safe_join(task.workdir, str(source))
        if not target.is_file():
            return GradeResult(
                passed=False, details={"mode": mode, "error": f"{source} is missing"}
            )
        actual_raw = target.read_text(encoding="utf-8", errors="replace")
    else:
        actual_raw = trajectory.final_output
    fuzzy = mode == "fuzzy"
    ignore_case = config.get("ignore_case")
    case_sensitive = bool(
        config.get("case_sensitive", not fuzzy) if ignore_case is None else not ignore_case
    )
    collapse = bool(config.get("normalize_whitespace", config.get("normalize", fuzzy)))
    strip = bool(config.get("strip", True))
    actual = normalise(
        actual_raw, case_sensitive=case_sensitive, collapse_whitespace=collapse, strip=strip
    )
    best = 0.0
    for candidate_raw in expected:
        if mode == "regex":
            flags = re.MULTILINE | re.DOTALL | (0 if case_sensitive else re.IGNORECASE)
            score = 1.0 if re.search(candidate_raw, actual_raw, flags) else 0.0
        else:
            candidate = normalise(
                candidate_raw,
                case_sensitive=case_sensitive,
                collapse_whitespace=collapse,
                strip=strip,
            )
            if mode == "exact":
                score = 1.0 if actual == candidate else 0.0
            elif mode == "contains":
                score = 1.0 if candidate in actual else 0.0
            else:
                score = similarity(actual, candidate)
        best = max(best, score)
    threshold = float(config.get("threshold", DEFAULT_FUZZY_THRESHOLD)) if fuzzy else 1.0
    return GradeResult(
        passed=best >= threshold,
        score=best,
        details={"mode": mode, "threshold": threshold, "actual": actual_raw[:500]},
    )
