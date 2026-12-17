"""Suite loading and validation.

A suite is a directory: ``suite.yaml``, ``tasks/*.yaml`` and optional fixtures.
Loading collects every problem before reporting, because fixing a 40-task suite
one error at a time is miserable.
"""

import fnmatch
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from agent_evals.graders import validate_grader
from agent_evals.types import Budget, EnvironmentSpec, GraderSpec, Task

TASK_SUFFIXES = (".yaml", ".yml", ".json")
SUITE_FILES = ("suite.yaml", "suite.yml", "suite.json")


class SuiteError(ValueError):
    """A suite could not be loaded; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("invalid suite:\n" + "\n".join(f"  - {p}" for p in problems))


class Suite(BaseModel):
    name: str
    description: str = ""
    budget: Budget = Field(default_factory=Budget)  # default for tasks that set none
    trials: int = 1  # default number of trials per task
    tasks: list[Task] = Field(default_factory=list)
    root: Path = Path(".")
    sources: dict[str, Path] = Field(default_factory=dict)  # task id -> task file
    metadata: dict[str, Any] = Field(default_factory=dict)

    def task(self, task_id: str) -> Task:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(task_id)

    def select(self, pattern: str | None) -> list[Task]:
        """Tasks whose identifier or category matches a glob; all tasks when ``pattern`` is None."""
        if not pattern:
            return list(self.tasks)
        return [
            t
            for t in self.tasks
            if fnmatch.fnmatchcase(t.id, pattern) or fnmatch.fnmatchcase(t.category, pattern)
        ]


class ValidationReport(BaseModel):
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    suite: Suite | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def safe_name(task_id: str) -> str:
    """Directory name for a task identifier (identity for conventional identifiers)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", task_id).lstrip(".")
    return cleaned or "_"


def _read_document(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)


def _unknown_keys(raw: Mapping[str, Any], model: type[BaseModel], where: str) -> list[str]:
    extra = sorted(str(k) for k in raw if k not in model.model_fields)
    return [f"{where}: unknown key {key!r} is ignored" for key in extra]


def _format_validation_error(exc: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
        for error in exc.errors()
    ]


def _suite_defaults(raw: Mapping[str, Any]) -> tuple[Any, Any]:
    """Default budget and trials, under any of the spellings a suite author might choose."""
    defaults = raw.get("defaults") if isinstance(raw.get("defaults"), Mapping) else {}
    assert isinstance(defaults, Mapping)
    budget = raw.get("budget", raw.get("default_budget", defaults.get("budget")))
    trials = raw.get("trials", raw.get("default_trials", defaults.get("trials")))
    return budget, trials


def _check_task(task: Task, source: Path, root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not task.id.strip():
        errors.append("id must not be empty")
    if not task.instruction.strip():
        errors.append("instruction must not be empty")
    if not task.category.strip():
        errors.append("category must not be empty")
    budget = task.budget
    if budget.max_steps <= 0 or budget.max_tokens <= 0 or budget.max_seconds <= 0:
        errors.append("budget values must be positive")
    for relative in task.environment.files:
        parts = Path(relative).parts
        if not relative or Path(relative).is_absolute() or ".." in parts:
            errors.append(
                f"environment.files: {relative!r} must be a relative path inside the workdir"
            )
    for index, argv in enumerate(task.environment.setup):
        if not argv:
            errors.append(f"environment.setup[{index}] is an empty command")
    fixtures = task.environment.fixtures
    if fixtures is not None and not any(
        (base / fixtures).is_dir() for base in (source.parent, root)
    ):
        errors.append(f"environment.fixtures: directory {fixtures!r} not found")
    errors.extend(f"grader: {p}" for p in validate_grader(task.grader, (source.parent, root)))
    return errors, warnings


def validate_suite(path: Path) -> ValidationReport:
    """Load a suite and report every error and warning found."""
    report = ValidationReport()
    root = Path(path)
    if not root.is_dir():
        report.errors.append(f"{root} is not a directory")
        return report
    suite_file = next((root / name for name in SUITE_FILES if (root / name).is_file()), None)
    raw_suite: Mapping[str, Any] = {}
    if suite_file is None:
        report.errors.append(f"{root}: suite.yaml is missing")
    else:
        try:
            loaded = _read_document(suite_file)
        except (yaml.YAMLError, json.JSONDecodeError) as exc:
            report.errors.append(f"{suite_file.name}: cannot parse: {exc}")
            loaded = {}
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, Mapping):
            report.errors.append(f"{suite_file.name}: expected a mapping at the top level")
        else:
            raw_suite = loaded

    raw_budget, raw_trials = _suite_defaults(raw_suite)
    default_budget = Budget()
    if raw_budget is not None:
        try:
            default_budget = Budget.model_validate(raw_budget)
        except ValidationError as exc:
            report.errors.extend(f"suite budget: {m}" for m in _format_validation_error(exc))
    trials = 1
    if raw_trials is not None:
        if isinstance(raw_trials, int) and not isinstance(raw_trials, bool) and raw_trials >= 1:
            trials = raw_trials
        else:
            report.errors.append(f"suite trials must be a positive integer, got {raw_trials!r}")

    tasks_dir = root / "tasks"
    task_files = (
        sorted(p for p in tasks_dir.rglob("*") if p.is_file() and p.suffix in TASK_SUFFIXES)
        if tasks_dir.is_dir()
        else []
    )
    if not task_files:
        report.errors.append(f"{root}: no task files found under tasks/")

    tasks: list[Task] = []
    sources: dict[str, Path] = {}
    seen_names: dict[str, str] = {}
    for task_file in task_files:
        where = str(task_file.relative_to(root))
        try:
            raw = _read_document(task_file)
        except (yaml.YAMLError, json.JSONDecodeError) as exc:
            report.errors.append(f"{where}: cannot parse: {exc}")
            continue
        if not isinstance(raw, Mapping):
            report.errors.append(f"{where}: expected a mapping at the top level")
            continue
        data = dict(raw)
        # Suite defaults fill in budget fields the task leaves unset.
        task_budget = data.get("budget")
        if task_budget is None:
            data["budget"] = default_budget.model_dump()
        elif isinstance(task_budget, Mapping):
            data["budget"] = {**default_budget.model_dump(), **task_budget}
        try:
            task = Task.model_validate(data)
        except ValidationError as exc:
            report.errors.extend(f"{where}: {m}" for m in _format_validation_error(exc))
            continue
        report.warnings.extend(_unknown_keys(raw, Task, where))
        for key, model in (
            ("environment", EnvironmentSpec),
            ("grader", GraderSpec),
            ("budget", Budget),
        ):
            section = raw.get(key)
            if isinstance(section, Mapping):
                report.warnings.extend(_unknown_keys(section, model, f"{where}: {key}"))
        errors, warnings = _check_task(task, task_file, root)
        report.errors.extend(f"{where}: {e}" for e in errors)
        report.warnings.extend(f"{where}: {w}" for w in warnings)
        name = safe_name(task.id)
        if task.id in sources:
            report.errors.append(
                f"{where}: duplicate task id {task.id!r} (also in "
                f"{sources[task.id].relative_to(root)})"
            )
            continue
        if name in seen_names:
            report.errors.append(
                f"{where}: task id {task.id!r} collides with {seen_names[name]!r} on disk"
            )
            continue
        seen_names[name] = task.id
        sources[task.id] = task_file
        tasks.append(task)

    known = {
        "name",
        "description",
        "budget",
        "default_budget",
        "trials",
        "default_trials",
        "defaults",
    }
    report.suite = Suite(
        name=str(raw_suite.get("name") or root.resolve().name),
        description=str(raw_suite.get("description") or ""),
        budget=default_budget,
        trials=trials,
        tasks=tasks,
        root=root.resolve(),
        sources=sources,
        metadata={str(k): v for k, v in raw_suite.items() if k not in known},
    )
    return report


def load_suite(path: Path | str) -> Suite:
    """Load and validate a suite directory; raise ``SuiteError`` listing every problem."""
    report = validate_suite(Path(path))
    if report.errors or report.suite is None:
        raise SuiteError(report.errors)
    return report.suite
