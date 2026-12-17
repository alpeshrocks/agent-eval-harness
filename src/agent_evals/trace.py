"""Trajectory post-processing: span identifiers, usage totals and cost.

Adapters differ in how much they record. The harness fills the gaps the same
way for every agent so that runs are comparable: OpenTelemetry-style span
identifiers on every event, usage summed from model calls when the adapter left
the total empty, and cost from the pricing table when the adapter reported none.
"""

import hashlib
from dataclasses import dataclass

from agent_evals.pricing import cost_usd
from agent_evals.types import Trajectory, Usage


def trace_id_for(run_id: str, task_id: str, trial: int) -> str:
    """32 hexadecimal characters, the width of an OpenTelemetry trace identifier."""
    return hashlib.sha256(f"{run_id}\x00{task_id}\x00{trial}".encode()).hexdigest()[:32]


def span_id_for(trace_id: str, label: str) -> str:
    """16 hexadecimal characters, the width of an OpenTelemetry span identifier."""
    return hashlib.sha256(f"{trace_id}\x00{label}".encode()).hexdigest()[:16]


def add_usage(total: Usage, part: Usage) -> Usage:
    return Usage(
        input_tokens=total.input_tokens + part.input_tokens,
        output_tokens=total.output_tokens + part.output_tokens,
        cache_read_tokens=total.cache_read_tokens + part.cache_read_tokens,
        cache_write_tokens=total.cache_write_tokens + part.cache_write_tokens,
        cost_usd=total.cost_usd + part.cost_usd,
    )


def total_tokens(usage: Usage) -> int:
    return (
        usage.input_tokens
        + usage.output_tokens
        + usage.cache_read_tokens
        + usage.cache_write_tokens
    )


def assign_spans(trajectory: Trajectory, trace_id: str) -> None:
    """Give every event a span, parented to the model call that requested it.

    Identifiers an adapter already set are kept. A tool call hangs off the most
    recent model call; everything else hangs off the trial's root span.
    """
    root = span_id_for(trace_id, "root")
    trajectory.metadata.setdefault("trace_id", trace_id)
    trajectory.metadata.setdefault("root_span_id", root)
    current_model_span: str | None = None
    for index, event in enumerate(trajectory.events):
        if event.span_id is None:
            event.span_id = span_id_for(trace_id, f"event-{index}")
        if event.kind == "model_call":
            current_model_span = event.span_id
            if event.parent_span_id is None:
                event.parent_span_id = root
        elif event.parent_span_id is None:
            is_tool = event.kind == "tool_call" and current_model_span is not None
            event.parent_span_id = current_model_span if is_tool else root


def fill_usage_and_cost(trajectory: Trajectory) -> None:
    """Complete ``trajectory.usage`` from events and the pricing table.

    Sets ``metadata["unpriced_model"]`` when tokens were used by a model that is
    not in the pricing table, so the report can flag a cost that reads as zero.
    """
    event_usages = [
        (e.model or trajectory.model, e.usage)
        for e in trajectory.events
        if e.kind == "model_call" and e.usage is not None
    ]
    usage = trajectory.usage
    if total_tokens(usage) == 0 and usage.cost_usd == 0.0 and event_usages:
        for _, part in event_usages:
            usage = add_usage(usage, part)
    if usage.cost_usd == 0.0 and total_tokens(usage) > 0:
        priced: float | None
        if event_usages:
            costs = [cost_usd(model, part) for model, part in event_usages]
            priced = (
                None if any(c is None for c in costs) else sum(c for c in costs if c is not None)
            )
        else:
            priced = cost_usd(trajectory.model, usage)
        if priced is None:
            trajectory.metadata["unpriced_model"] = trajectory.model or "unknown"
        else:
            usage = usage.model_copy(update={"cost_usd": priced})
    trajectory.usage = usage


@dataclass(frozen=True)
class TrajectoryCounts:
    steps: int
    tool_calls: int
    tool_errors: int


def count_events(trajectory: Trajectory) -> TrajectoryCounts:
    """Steps are distinct step indices among model and tool calls.

    Counting indices rather than model calls keeps the figure meaningful for
    scripted agents, which call tools without calling a model.
    """
    steps = {e.step for e in trajectory.events if e.kind in ("model_call", "tool_call")}
    tools = [e for e in trajectory.events if e.kind == "tool_call"]
    return TrajectoryCounts(len(steps), len(tools), sum(1 for e in tools if e.is_error))
