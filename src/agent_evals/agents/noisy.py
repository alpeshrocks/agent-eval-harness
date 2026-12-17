"""A seeded unreliable agent, for exercising intervals, diffs and the failure taxonomy.

``NoisyAgent`` wraps another agent. On a seeded fraction of trials it does not
delegate and instead acts out one of several failure modes, each of which
leaves the kind of trajectory a real agent leaves when it fails that way. The
decision depends only on the trial seed, so a run is reproducible and two runs
with different failure rates are comparable task by task.
"""

import asyncio
import random
import time
from collections.abc import Mapping, Sequence
from typing import Any

from agent_evals.agents.tools import Toolbox
from agent_evals.types import Agent, Event, PreparedTask, StopReason, Trajectory

FAILURE_MODES: tuple[str, ...] = (
    "premature_stop",
    "loop",
    "bad_arguments",
    "wrong_tool",
    "budget_exhaustion",
    "context_overflow",
    "incorrect_result",
)


class NoisyAgent:
    def __init__(
        self,
        inner: Agent,
        failure_rate: float,
        modes: Sequence[str] | None = None,
        name: str | None = None,
    ) -> None:
        if not 0.0 <= failure_rate <= 1.0:
            raise ValueError(f"failure_rate must be between 0 and 1, got {failure_rate}")
        self.modes = tuple(modes) if modes else FAILURE_MODES
        unknown = sorted(set(self.modes) - set(FAILURE_MODES))
        if unknown:
            raise ValueError(f"unknown failure modes: {', '.join(unknown)}")
        self.inner = inner
        self.failure_rate = failure_rate
        self.name = name or f"noisy-{failure_rate:g}"

    def decide(self, seed: int) -> str | None:
        """The failure mode for a trial seed, or ``None`` when the trial is delegated."""
        rng = random.Random(f"noisy:{seed}")  # noqa: S311 - simulation, not cryptography
        if rng.random() >= self.failure_rate:
            return None
        return rng.choice(self.modes)

    async def run(self, task: PreparedTask) -> Trajectory:
        mode = self.decide(task.seed)
        if mode is None:
            trajectory = await self.inner.run(task)
            trajectory.agent = self.name
            return trajectory
        trajectory = Trajectory(task_id=task.spec.id, agent=self.name)
        trajectory.metadata["injected_failure"] = mode
        toolbox = Toolbox(task)
        max_steps = task.spec.budget.max_steps
        if mode == "premature_stop":
            trajectory.final_output = ""
        elif mode == "loop":
            for _ in range(max_steps):
                await self._call(trajectory, toolbox, "list_dir", {"path": "."})
            trajectory.stop_reason = "max_steps"
        elif mode == "bad_arguments":
            await self._call(trajectory, toolbox, "write_file", {"path": "result.txt"})
            await self._call(trajectory, toolbox, "write_file", {"content": "done"})
            trajectory.final_output = "I wrote the result."
        elif mode == "wrong_tool":
            await self._call(
                trajectory, toolbox, "search_web", {"query": task.spec.instruction[:40]}
            )
            trajectory.final_output = "I could not find the answer online."
        elif mode == "budget_exhaustion":
            for step in range(max_steps):
                await self._call(trajectory, toolbox, "run_python", {"code": f"print({step} ** 2)"})
            trajectory.stop_reason = "max_steps"
        elif mode == "context_overflow":
            await self._call(trajectory, toolbox, "list_dir", {"path": "."})
            self._error(trajectory, "prompt is too long: context window exceeded", "max_tokens")
        else:
            await self._call(trajectory, toolbox, "list_dir", {"path": "."})
            trajectory.final_output = (
                "The task is complete. The requested result is: not determined."
            )
        return trajectory

    @staticmethod
    async def _call(
        trajectory: Trajectory, toolbox: Toolbox, tool: str, arguments: Mapping[str, Any]
    ) -> None:
        started = time.time()
        clock = time.perf_counter()
        result = await asyncio.to_thread(toolbox.call, tool, arguments)
        trajectory.events.append(
            Event(
                kind="tool_call",
                step=sum(1 for e in trajectory.events if e.kind == "tool_call"),
                started_at=started,
                latency_ms=(time.perf_counter() - clock) * 1000.0,
                tool=tool,
                arguments=dict(arguments),
                result=result.content,
                is_error=result.is_error,
            )
        )

    @staticmethod
    def _error(trajectory: Trajectory, message: str, stop: StopReason) -> None:
        trajectory.events.append(
            Event(
                kind="error", step=len(trajectory.events), started_at=time.time(), content=message
            )
        )
        trajectory.stop_reason = stop
