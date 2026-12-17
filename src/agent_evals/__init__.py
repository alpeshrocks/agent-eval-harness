"""Agent evaluation harness.

The names re-exported here are the public interface fixed by the portfolio
integration contract (version 1). Additions are allowed; renames and removals
are not.
"""

__version__ = "0.1.0"

from agent_evals.environment import exec_in_task
from agent_evals.runner import run_suite
from agent_evals.suite import Suite, SuiteError, load_suite, validate_suite
from agent_evals.summary import MetricSummary, Summary, load_summary
from agent_evals.types import (
    Agent,
    Budget,
    EnvironmentSpec,
    Event,
    GradeResult,
    GraderSpec,
    PreparedTask,
    StopReason,
    Task,
    Trajectory,
    Usage,
)

__all__ = [
    "Agent",
    "Budget",
    "EnvironmentSpec",
    "Event",
    "GradeResult",
    "GraderSpec",
    "MetricSummary",
    "PreparedTask",
    "StopReason",
    "Suite",
    "SuiteError",
    "Summary",
    "Task",
    "Trajectory",
    "Usage",
    "__version__",
    "exec_in_task",
    "load_suite",
    "load_summary",
    "run_suite",
    "validate_suite",
]
