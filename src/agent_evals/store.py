"""Run directory: ``run.json``, ``results.sqlite`` and trajectory files.

SQLite is the source of truth for a run. Each trial is committed as soon as it
is graded, so a crashed or interrupted run loses at most the trials in flight
and ``--resume`` can tell exactly which ``(task, trial)`` keys are missing.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent_evals.suite import safe_name
from agent_evals.types import Event, StopReason, Trajectory, Usage

SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    task_id       TEXT    NOT NULL,
    trial         INTEGER NOT NULL,
    category      TEXT    NOT NULL,
    seed          INTEGER NOT NULL,
    passed        INTEGER NOT NULL,
    score         REAL    NOT NULL,
    metrics       TEXT    NOT NULL,
    details       TEXT    NOT NULL,
    usage         TEXT    NOT NULL,
    cost_usd      REAL    NOT NULL,
    latency_ms    REAL    NOT NULL,
    steps         INTEGER NOT NULL,
    tool_calls    INTEGER NOT NULL,
    tool_errors   INTEGER NOT NULL,
    stop_reason   TEXT    NOT NULL,
    model         TEXT,
    error         TEXT,
    failure_label TEXT,
    started_at    REAL    NOT NULL,
    PRIMARY KEY (task_id, trial)
)
"""
_COLUMNS = (
    "task_id, trial, category, seed, passed, score, metrics, details, usage, cost_usd, "
    "latency_ms, steps, tool_calls, tool_errors, stop_reason, model, error, failure_label, "
    "started_at"
)


class TrialResult(BaseModel):
    """One row of ``results.sqlite``: the outcome of one trial of one task."""

    task_id: str
    trial: int
    category: str
    seed: int
    passed: bool
    score: float = 0.0
    metrics: dict[str, float] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    stop_reason: StopReason = "completed"
    model: str | None = None
    error: str | None = None  # set when the harness, environment or agent failed, not the task
    failure_label: str | None = None
    started_at: float = 0.0


class RunMeta(BaseModel):
    """Content of ``run.json``."""

    run_id: str
    suite: str
    suite_path: str | None = None
    agent: str
    agent_spec: str | None = None
    agent_args: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    trials: int = 1
    tasks: list[str] = Field(default_factory=list)
    task_filter: str | None = None
    workers: int = 1
    rate_limit: float | None = None
    git_sha: str | None = None
    harness_version: str
    started: str
    finished: str | None = None


def trajectory_path(run_dir: Path, task_id: str, trial: int) -> Path:
    return run_dir / "trajectories" / safe_name(task_id) / f"{trial}.jsonl"


def write_trajectory(path: Path, trajectory: Trajectory) -> None:
    """Header line (the trajectory without its events), then one event per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = trajectory.model_dump(mode="json", exclude={"events"})
    lines = [json.dumps(header, ensure_ascii=False)]
    lines.extend(
        json.dumps(event.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
        for event in trajectory.events
    )
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_trajectory(path: Path) -> Trajectory:
    # Split on "\n" only: str.splitlines also breaks on U+2028 and friends, which may
    # legitimately appear inside a JSON string written by an agent.
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if not lines:
        raise ValueError(f"{path} is empty")
    trajectory = Trajectory.model_validate(json.loads(lines[0]))
    trajectory.events = [Event.model_validate(json.loads(line)) for line in lines[1:]]
    return trajectory


class RunStore:
    """Reads and writes one run directory."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(run_dir / "results.sqlite")
        self._connection.execute(SCHEMA)
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @classmethod
    def open_existing(cls, run_dir: Path) -> "RunStore":
        if not (run_dir / "results.sqlite").is_file():
            raise FileNotFoundError(f"{run_dir} is not a run directory (results.sqlite is missing)")
        return cls(run_dir)

    def write_meta(self, meta: RunMeta) -> None:
        (self.run_dir / "run.json").write_text(
            json.dumps(meta.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
        )

    def read_meta(self) -> RunMeta:
        return RunMeta.model_validate_json((self.run_dir / "run.json").read_text(encoding="utf-8"))

    def insert(self, result: TrialResult) -> None:
        self._connection.execute(
            f"INSERT OR REPLACE INTO results ({_COLUMNS}) "  # noqa: S608 - constant column list
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                result.task_id,
                result.trial,
                result.category,
                result.seed,
                int(result.passed),
                result.score,
                json.dumps(result.metrics, sort_keys=True),
                json.dumps(result.details, default=str),
                json.dumps(result.usage.model_dump(mode="json")),
                result.usage.cost_usd,
                result.latency_ms,
                result.steps,
                result.tool_calls,
                result.tool_errors,
                result.stop_reason,
                result.model,
                result.error,
                result.failure_label,
                result.started_at,
            ),
        )
        self._connection.commit()

    def completed(self) -> set[tuple[str, int]]:
        rows = self._connection.execute("SELECT task_id, trial FROM results").fetchall()
        return {(str(task_id), int(trial)) for task_id, trial in rows}

    def results(self) -> list[TrialResult]:
        cursor = self._connection.execute(
            f"SELECT {_COLUMNS} FROM results ORDER BY task_id, trial"  # noqa: S608
        )
        results: list[TrialResult] = []
        for row in cursor.fetchall():
            results.append(
                TrialResult(
                    task_id=row[0],
                    trial=row[1],
                    category=row[2],
                    seed=row[3],
                    passed=bool(row[4]),
                    score=row[5],
                    metrics=json.loads(row[6]),
                    details=json.loads(row[7]),
                    usage=Usage.model_validate(json.loads(row[8])),
                    latency_ms=row[10],
                    steps=row[11],
                    tool_calls=row[12],
                    tool_errors=row[13],
                    stop_reason=row[14],
                    model=row[15],
                    error=row[16],
                    failure_label=row[17],
                    started_at=row[18],
                )
            )
        return results

    def write_trajectory(self, trajectory: Trajectory, trial: int) -> Path:
        path = trajectory_path(self.run_dir, trajectory.task_id, trial)
        write_trajectory(path, trajectory)
        return path

    def read_trajectory(self, task_id: str, trial: int) -> Trajectory:
        return read_trajectory(trajectory_path(self.run_dir, task_id, trial))


def load_results(run_dir: Path) -> list[TrialResult]:
    with RunStore.open_existing(run_dir) as store:
        return store.results()


def load_meta(run_dir: Path) -> RunMeta:
    return RunMeta.model_validate_json((run_dir / "run.json").read_text(encoding="utf-8"))
