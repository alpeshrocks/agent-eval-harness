"""Heuristic failure taxonomy: one label per failed trial.

The labeller reads only the trajectory and the grade, never the task's
reference solution, so the same rules apply to any agent. The rules are ordered
from most to least specific and the first match wins; ``incorrect_result`` is
what is left when the agent ran normally and was simply wrong.
"""

import itertools
import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from agent_evals.trace import total_tokens
from agent_evals.types import Event, Task, Trajectory

FailureLabel = Literal[
    "agent_error",
    "refusal",
    "context_overflow",
    "budget_exhaustion",
    "loop",
    "wrong_tool",
    "bad_arguments",
    "premature_stop",
    "incorrect_result",
]

LABELS: tuple[FailureLabel, ...] = (
    "agent_error",
    "refusal",
    "context_overflow",
    "budget_exhaustion",
    "loop",
    "wrong_tool",
    "bad_arguments",
    "premature_stop",
    "incorrect_result",
)

DESCRIPTIONS: dict[FailureLabel, str] = {
    "agent_error": "the agent raised, or the environment could not be prepared",
    "refusal": "the model declined the task",
    "context_overflow": "the context window was exceeded",
    "budget_exhaustion": "the step, token or wall-clock budget ran out",
    "loop": "the same tool call was repeated without progress",
    "wrong_tool": "a tool that does not exist (or is not allowed for the task) was called",
    "bad_arguments": "tool calls failed on missing or invalid arguments",
    "premature_stop": "the agent stopped before doing meaningful work",
    "incorrect_result": "the agent finished normally with a wrong result",
}

LOOP_CONSECUTIVE = 3
LOOP_TOTAL = 5
_OVERFLOW = re.compile(
    r"context (?:window|length)|prompt is too long|maximum context|too many tokens|context_length",
    re.IGNORECASE,
)
_UNKNOWN_TOOL = re.compile(
    r"unknown tool|no such tool|tool not found|not a valid tool|unrecognized tool|"
    r"tool .{0,60} (?:does not exist|is not available|not found)",
    re.IGNORECASE,
)
_BAD_ARGUMENTS = re.compile(
    r"missing (?:required )?(?:argument|parameter|field|key)|"
    r"invalid (?:argument|parameter|input|json)|"
    r"unexpected (?:keyword )?argument|validation error|required property|must be (?:a|an) |"
    r"typeerror|expected (?:a|an) |malformed",
    re.IGNORECASE,
)


def _signature(event: Event) -> str:
    return f"{event.tool}\x00{json.dumps(event.arguments or {}, sort_keys=True, default=str)}"


def has_loop(tool_events: Sequence[Event]) -> bool:
    """True for three identical consecutive tool calls, or five identical calls overall."""
    signatures = [_signature(e) for e in tool_events]
    run = 1
    for previous, current in itertools.pairwise(signatures):
        run = run + 1 if previous == current else 1
        if run >= LOOP_CONSECUTIVE:
            return True
    return any(count >= LOOP_TOTAL for count in Counter(signatures).values())


def label_failure(
    trajectory: Trajectory, task: Task | None = None, *, error: str | None = None
) -> FailureLabel:
    """Assign one label to a failed trial. Call only for trials that did not pass."""
    tools = [e for e in trajectory.events if e.kind == "tool_call"]
    error_text = " ".join(
        [error or ""]
        + [e.content or "" for e in trajectory.events if e.kind == "error"]
        + [e.result or "" for e in tools if e.is_error]
    )
    if trajectory.stop_reason == "refusal":
        return "refusal"
    if _OVERFLOW.search(error_text):
        return "context_overflow"
    if trajectory.stop_reason == "timeout":
        return "budget_exhaustion"
    if trajectory.stop_reason == "error" or error:
        return "agent_error"
    if has_loop(tools):
        return "loop"
    if trajectory.stop_reason in ("max_steps", "max_tokens", "timeout"):
        if (
            trajectory.stop_reason == "max_tokens"
            and task is not None
            and total_tokens(trajectory.usage) < task.budget.max_tokens
        ):
            # The model hit its output cap on one turn, not the task's budget.
            return "context_overflow"
        return "budget_exhaustion"
    failed_tools = [e for e in tools if e.is_error]
    allowed = task.metadata.get("allowed_tools") if task is not None else None
    if any(_UNKNOWN_TOOL.search(e.result or "") for e in failed_tools) or (
        isinstance(allowed, list) and any(e.tool not in allowed for e in tools)
    ):
        return "wrong_tool"
    if failed_tools:
        bad = [e for e in failed_tools if _BAD_ARGUMENTS.search(e.result or "")]
        if len(bad) * 2 >= len(failed_tools):
            return "bad_arguments"
    if not tools and len(trajectory.final_output.strip()) < 20:
        return "premature_stop"
    counts_steps = {e.step for e in trajectory.events if e.kind in ("model_call", "tool_call")}
    if tools and len(counts_steps) <= 1 and all(e.is_error for e in tools):
        # One step, nothing but failed calls, then a final answer anyway.
        return "premature_stop"
    return "incorrect_result"


def breakdown(labels: Sequence[str | None]) -> dict[str, int]:
    """Counts per label, in the canonical order, omitting labels that never occur."""
    counts = Counter(label for label in labels if label)
    ordered: dict[str, int] = {label: counts[label] for label in LABELS if counts.get(label)}
    ordered.update({k: v for k, v in sorted(counts.items()) if k not in ordered})
    return ordered
