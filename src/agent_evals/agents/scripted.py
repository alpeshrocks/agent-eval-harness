"""Scripted agents: replay a fixed list of tool calls.

``ScriptedAgent`` with explicit steps is a deterministic stand-in for a model.
Without steps it replays ``task.metadata["solution"]``; under the name
``oracle`` that proves a task is solvable and that its grader can pass.
"""

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any

from agent_evals.agents.tools import Toolbox
from agent_evals.environment import CommandRunner, run_command
from agent_evals.trace import span_id_for
from agent_evals.types import Event, PreparedTask, StopReason, Trajectory

SOLUTION_KEY = "solution"


class ScriptedAgent:
    """Executes ``steps`` in order.

    A step is ``{"tool": name, "arguments": {...}}`` or ``{"final_output": text}``.
    Each tool step counts against ``budget.max_steps`` exactly as a model-driven
    step would.
    """

    def __init__(
        self,
        steps: Sequence[Mapping[str, Any]] | None = None,
        name: str = "scripted",
        *,
        runner: CommandRunner = run_command,
    ) -> None:
        self.name = name
        self._steps = list(steps) if steps is not None else None
        self._runner = runner

    async def run(self, task: PreparedTask) -> Trajectory:
        trajectory = Trajectory(task_id=task.spec.id, agent=self.name)
        steps = self._steps if self._steps is not None else task.spec.metadata.get(SOLUTION_KEY)
        if not isinstance(steps, list):
            return self._fail(trajectory, f"task has no metadata.{SOLUTION_KEY} list to replay")
        toolbox = Toolbox(task, runner=self._runner)
        deadline = time.monotonic() + task.spec.budget.max_seconds
        root = span_id_for(f"{self.name}:{task.spec.id}:{task.trial}:{task.seed}", "root")
        stop: StopReason = "completed"
        used = 0
        for index, step in enumerate(steps):
            if not isinstance(step, Mapping):
                return self._fail(trajectory, f"step {index} is not a mapping")
            if "final_output" in step or "output" in step:
                trajectory.final_output = str(step.get("final_output", step.get("output", "")))
                continue
            tool = step.get("tool")
            if not isinstance(tool, str):
                return self._fail(trajectory, f"step {index} has neither 'tool' nor 'final_output'")
            if used >= task.spec.budget.max_steps:
                stop = "max_steps"
                break
            if time.monotonic() >= deadline:
                stop = "timeout"
                break
            started = time.time()
            clock = time.perf_counter()
            arguments = step.get("arguments", {})
            result = await asyncio.to_thread(toolbox.call, tool, arguments)
            trajectory.events.append(
                Event(
                    kind="tool_call",
                    step=used,
                    started_at=started,
                    latency_ms=(time.perf_counter() - clock) * 1000.0,
                    span_id=span_id_for(root, f"tool-{index}"),
                    parent_span_id=root,
                    tool=tool,
                    arguments=dict(arguments) if isinstance(arguments, Mapping) else None,
                    result=result.content,
                    is_error=result.is_error,
                )
            )
            used += 1
        trajectory.stop_reason = stop
        trajectory.metadata["root_span_id"] = root
        return trajectory

    @staticmethod
    def _fail(trajectory: Trajectory, message: str) -> Trajectory:
        trajectory.events.append(
            Event(kind="error", step=0, started_at=time.time(), content=message)
        )
        trajectory.stop_reason = "error"
        return trajectory
