"""Graders: turn a finished trial into a ``GradeResult``."""

import asyncio
from pathlib import Path

from agent_evals.environment import CommandRunner, run_command
from agent_evals.graders.match import grade_match
from agent_evals.graders.match import validate_config as _validate_match
from agent_evals.graders.programmatic import grade_programmatic
from agent_evals.graders.programmatic import validate_config as _validate_programmatic
from agent_evals.graders.rubric import Judge, grade_rubric
from agent_evals.graders.rubric import validate_config as _validate_rubric
from agent_evals.types import GradeResult, GraderSpec, PreparedTask, Trajectory

__all__ = ["grade", "validate_grader"]


def validate_grader(spec: GraderSpec, base_dirs: tuple[Path, ...] = ()) -> list[str]:
    """Static problems in a grader's configuration, for ``evals validate``."""
    if spec.type == "programmatic":
        return _validate_programmatic(spec.config, base_dirs)
    if spec.type == "match":
        return _validate_match(spec.config)
    return _validate_rubric(spec.config)


async def grade(
    task: PreparedTask,
    trajectory: Trajectory,
    *,
    judge: Judge | None = None,
    base_dirs: tuple[Path, ...] = (),
    runner: CommandRunner = run_command,
) -> GradeResult:
    """Grade one trial. Never raises: a broken grader is a failed trial with a recorded reason.

    Programmatic and match graders touch the file system and may spawn
    processes, so they run in a worker thread and do not stall other trials.
    """
    spec = task.spec.grader
    try:
        if spec.type == "programmatic":
            result = await asyncio.to_thread(
                grade_programmatic,
                task,
                trajectory,
                spec.config,
                base_dirs=base_dirs,
                runner=runner,
            )
        elif spec.type == "match":
            result = await asyncio.to_thread(grade_match, task, trajectory, spec.config)
        else:
            result = await grade_rubric(task, trajectory, spec.config, judge)
    except Exception as exc:
        return GradeResult(passed=False, details={"grader_error": f"{type(exc).__name__}: {exc}"})
    score = min(1.0, max(0.0, result.score))
    if result.passed and score == 0.0:
        # A hook that sets only ``passed`` should still read as a full score.
        score = 1.0
    return result.model_copy(update={"score": score})
