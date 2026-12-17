"""A minimal hand-written tool-loop agent.

It exists to exercise the harness against real models with as little machinery
as possible: one loop, four tools, three budgets. Each way the loop can end maps
to exactly one ``stop_reason``, so budget enforcement is visible in every
trajectory.
"""

import asyncio
import time

from agent_evals.agents.providers.base import (
    ModelTurn,
    Provider,
    ProviderError,
    ToolCall,
    ToolOutcome,
)
from agent_evals.agents.tools import TOOL_SCHEMAS, Toolbox
from agent_evals.environment import CommandRunner, run_command
from agent_evals.trace import add_usage, span_id_for, total_tokens
from agent_evals.types import Event, PreparedTask, StopReason, Trajectory, Usage

SYSTEM_PROMPT = """\
You are an autonomous agent completing one task inside a working directory.

Use the tools to inspect files, run Python and write results. All paths are \
relative to the working directory. The task is graded on the final state of \
the directory and on your final answer, so create exactly the files the task \
asks for, with exactly the requested names and formats.

Work in small verified steps: look before you write, and check your output \
after writing it. You have a limited budget of steps, so do not repeat a call \
that already succeeded.

When the task is complete, reply with your final answer and no tool call. If \
the task asks a question, the final answer is the answer alone."""


class LLMAgent:
    def __init__(
        self,
        provider: Provider,
        name: str | None = None,
        *,
        runner: CommandRunner = run_command,
    ) -> None:
        self.provider = provider
        self.name = name or f"llm-{provider.model}"
        self.model = provider.model
        self._runner = runner

    async def run(self, task: PreparedTask) -> Trajectory:
        budget = task.spec.budget
        trajectory = Trajectory(task_id=task.spec.id, agent=self.name, model=self.provider.model)
        toolbox = Toolbox(task, runner=self._runner)
        conversation = self.provider.start(SYSTEM_PROMPT, TOOL_SCHEMAS, task.spec.instruction)
        root = span_id_for(f"{self.name}:{task.spec.id}:{task.trial}:{task.seed}", "root")
        deadline = time.monotonic() + budget.max_seconds
        usage = Usage()
        last_text = ""
        stop: StopReason = "max_steps"

        for step in range(budget.max_steps):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop = "timeout"
                break
            started = time.time()
            clock = time.perf_counter()
            try:
                turn = await asyncio.wait_for(conversation.next_turn(), timeout=remaining)
            except TimeoutError:
                self._error(trajectory, step, "model call exceeded the wall-clock budget")
                stop = "timeout"
                break
            except ProviderError as exc:
                self._error(trajectory, step, str(exc))
                stop = "max_tokens" if exc.context_overflow else "error"
                break
            model_span = span_id_for(root, f"model-{step}")
            trajectory.events.append(
                Event(
                    kind="model_call",
                    step=step,
                    started_at=started,
                    latency_ms=(time.perf_counter() - clock) * 1000.0,
                    span_id=model_span,
                    parent_span_id=root,
                    model=turn.model,
                    usage=turn.usage,
                )
            )
            usage = add_usage(usage, turn.usage)
            if turn.text:
                last_text = turn.text
                trajectory.events.append(
                    Event(
                        kind="message",
                        step=step,
                        started_at=time.time(),
                        span_id=span_id_for(root, f"message-{step}"),
                        parent_span_id=model_span,
                        role="assistant",
                        content=turn.text,
                    )
                )
            ended = self._ending(turn)
            if ended is not None:
                stop = ended
                break
            if turn.finish == "pause":
                continue  # a paused server-side turn is resumed by sending the history again
            outcomes = [
                await self._execute(trajectory, toolbox, call, step, index, model_span, root)
                for index, call in enumerate(turn.tool_calls)
            ]
            conversation.add_tool_results(outcomes)
            if total_tokens(usage) >= budget.max_tokens:
                # The calls already decided were executed; there is no budget for another turn.
                stop = "max_tokens"
                break

        trajectory.usage = usage
        trajectory.final_output = last_text
        trajectory.stop_reason = stop
        trajectory.metadata.update({"root_span_id": root, "tokens_used": total_tokens(usage)})
        return trajectory

    @staticmethod
    def _ending(turn: ModelTurn) -> StopReason | None:
        """The stop reason this turn forces, or ``None`` when the loop should continue."""
        if turn.finish == "refusal":
            return "refusal"
        if turn.finish in ("max_tokens", "context_overflow"):
            return "max_tokens"
        if turn.finish == "pause":
            return None
        if not turn.tool_calls:
            return "completed"
        return None

    async def _execute(
        self,
        trajectory: Trajectory,
        toolbox: Toolbox,
        call: ToolCall,
        step: int,
        index: int,
        model_span: str,
        root: str,
    ) -> ToolOutcome:
        started = time.time()
        clock = time.perf_counter()
        if call.parse_error is not None:
            content, is_error = f"invalid arguments: {call.parse_error}", True
        else:
            result = await asyncio.to_thread(toolbox.call, call.name, call.arguments)
            content, is_error = result.content, result.is_error
        trajectory.events.append(
            Event(
                kind="tool_call",
                step=step,
                started_at=started,
                latency_ms=(time.perf_counter() - clock) * 1000.0,
                span_id=span_id_for(root, f"tool-{step}-{index}"),
                parent_span_id=model_span,
                tool=call.name,
                arguments=call.arguments,
                result=content,
                is_error=is_error,
            )
        )
        return ToolOutcome(call.id, call.name, content, is_error)

    @staticmethod
    def _error(trajectory: Trajectory, step: int, message: str) -> None:
        trajectory.events.append(
            Event(kind="error", step=step, started_at=time.time(), content=message)
        )
