"""Programmatic grader: built-in checks and the custom ``check`` hook."""

import asyncio
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent_evals.environment import CommandRunner, run_command
from agent_evals.graders.checks import parse_check, run_check, validate_checks
from agent_evals.imports import SpecError, resolve, split_spec
from agent_evals.types import GradeResult, PreparedTask, Trajectory


def _split_config(config: Mapping[str, Any]) -> tuple[str | None, list[Any]]:
    """Return ``(custom hook specification, built-in check entries)``.

    ``check`` is the hook when it is a string; a list or mapping under ``check``
    is read as built-in checks, since that is an easy slip from ``checks``.
    """
    hook: str | None = None
    entries: list[Any] = []
    raw_check = config.get("check")
    if isinstance(raw_check, str):
        hook = raw_check
    elif isinstance(raw_check, list):
        entries.extend(raw_check)
    elif isinstance(raw_check, Mapping):
        entries.append(raw_check)
    raw_checks = config.get("checks")
    if isinstance(raw_checks, list):
        entries.extend(raw_checks)
    elif isinstance(raw_checks, Mapping):
        entries.append(raw_checks)
    return hook, entries


def validate_config(config: Mapping[str, Any], base_dirs: tuple[Path, ...] = ()) -> list[str]:
    hook, entries = _split_config(config)
    problems: list[str] = []
    if hook is None and not entries:
        problems.append("programmatic grader needs config.check (a hook) or config.checks (a list)")
    if hook is not None:
        try:
            split_spec(hook)
            target = resolve(hook, base_dirs=base_dirs)
            if not callable(target):
                problems.append(f"check {hook!r} is not callable")
        except SpecError as exc:
            problems.append(f"check {hook!r}: {exc}")
    problems.extend(validate_checks(entries))
    return problems


def coerce_grade(value: Any) -> GradeResult:
    """Accept what a hook plausibly returns: a ``GradeResult``, a mapping or a boolean."""
    if isinstance(value, GradeResult):
        return value
    if isinstance(value, bool):
        return GradeResult(passed=value, score=1.0 if value else 0.0)
    if isinstance(value, Mapping):
        return GradeResult.model_validate(dict(value))
    if hasattr(value, "model_dump"):
        return GradeResult.model_validate(value.model_dump())
    raise TypeError(f"check returned {type(value).__name__}; expected GradeResult")


def _call_hook(
    hook: str,
    task: PreparedTask,
    trajectory: Trajectory,
    config: Mapping[str, Any],
    base_dirs: tuple[Path, ...],
) -> GradeResult:
    function = resolve(hook, base_dirs=base_dirs)
    value = function(task, trajectory, dict(config))
    if inspect.isawaitable(value):
        # The grader runs in a worker thread, so a private event loop is safe here.
        async def _await(awaitable: Any) -> Any:
            return await awaitable

        value = asyncio.run(_await(value))
    return coerce_grade(value)


def grade_programmatic(
    task: PreparedTask,
    trajectory: Trajectory,
    config: Mapping[str, Any],
    *,
    base_dirs: tuple[Path, ...] = (),
    runner: CommandRunner = run_command,
) -> GradeResult:
    """All checks must pass; the score is the fraction that did.

    When a hook and built-in checks are both present the trial passes only if
    both agree, and the score is the mean of the two parts.
    """
    hook, entries = _split_config(config)
    parts: list[GradeResult] = []
    if hook is not None:
        parts.append(_call_hook(hook, task, trajectory, config, base_dirs))
    if entries:
        outcomes = [run_check(parse_check(e), task, trajectory, runner) for e in entries]
        passed = sum(1 for o in outcomes if o.passed)
        parts.append(
            GradeResult(
                passed=passed == len(outcomes),
                score=passed / len(outcomes),
                details={"checks": [o.as_dict() for o in outcomes]},
            )
        )
    if not parts:
        return GradeResult(
            passed=False, details={"grader_error": "programmatic grader has no check configured"}
        )
    metrics: dict[str, float] = {}
    details: dict[str, Any] = {}
    for part in parts:
        metrics.update(part.metrics)
        details.update(part.details)
    return GradeResult(
        passed=all(p.passed for p in parts),
        score=sum(p.score for p in parts) / len(parts),
        metrics=metrics,
        details=details,
    )
