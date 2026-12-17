"""The tool loop, driven by a scripted provider: budgets, stop reasons and events."""

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from agent_evals import Budget, GraderSpec, PreparedTask, Task, Usage
from agent_evals.agents import LLMAgent, llm
from agent_evals.agents.providers import ModelTurn, ProviderError, ToolCall, ToolOutcome
from agent_evals.agents.tools import TOOL_NAMES, ToolSchema
from agent_evals.taxonomy import label_failure

MODEL = "claude-haiku-5-5"


def turn(
    text: str = "", *calls: ToolCall, finish: str | None = None, tokens: int = 100
) -> ModelTurn:
    return ModelTurn(
        text=text,
        tool_calls=tuple(calls),
        usage=Usage(input_tokens=tokens, output_tokens=tokens // 10),
        model=MODEL,
        finish=finish or ("tool_use" if calls else "end"),  # type: ignore[arg-type]
    )


def call(name: str, index: int = 0, **arguments: object) -> ToolCall:
    return ToolCall(id=f"call_{name}_{index}", name=name, arguments=dict(arguments))


class ScriptedProvider:
    """Plays back turns; records what the loop sent."""

    model = MODEL

    def __init__(self, turns: Sequence[ModelTurn | Exception], delay: float = 0.0) -> None:
        self.turns = list(turns)
        self.delay = delay
        self.results: list[list[ToolOutcome]] = []
        self.started_with: tuple[str, Sequence[ToolSchema], str] | None = None
        self.requests = 0

    def start(
        self, system: str, tools: Sequence[ToolSchema], user_message: str
    ) -> "ScriptedProvider":
        self.started_with = (system, tools, user_message)
        return self

    async def next_turn(self) -> ModelTurn:
        self.requests += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        item = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if isinstance(item, Exception):
            raise item
        return item

    def add_tool_results(self, outcomes: Sequence[ToolOutcome]) -> None:
        self.results.append(list(outcomes))


def prepared(tmp_path: Path, **budget: float) -> PreparedTask:
    (tmp_path / "numbers.txt").write_text("1\n2\n3\n", encoding="utf-8")
    task = Task(
        id="sum",
        category="c",
        instruction="Sum the numbers in numbers.txt and write the total to total.txt.",
        grader=GraderSpec(type="match"),
        budget=Budget.model_validate(budget),
    )
    return PreparedTask(spec=task, workdir=tmp_path, trial=0, seed=4)


async def test_completed_run_records_every_model_and_tool_call(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            turn("Reading the input.", call("read_file", path="numbers.txt")),
            turn(
                "",
                call("run_python", code="print(sum(int(x) for x in open('numbers.txt')))"),
                call("write_file", path="total.txt", content="6"),
            ),
            turn("The total is 6."),
        ]
    )
    trajectory = await LLMAgent(provider).run(prepared(tmp_path))
    assert trajectory.stop_reason == "completed"
    assert trajectory.final_output == "The total is 6."
    assert (tmp_path / "total.txt").read_text() == "6"
    assert trajectory.agent == f"llm-{MODEL}"
    assert trajectory.model == MODEL
    assert [e.kind for e in trajectory.events] == [
        "model_call",
        "message",
        "tool_call",
        "model_call",
        "tool_call",
        "tool_call",
        "model_call",
        "message",
    ]
    assert trajectory.usage.input_tokens == 300
    assert trajectory.usage.output_tokens == 30
    assert trajectory.usage.cost_usd == 0.0  # priced later by the harness from the model name

    system, tools, user = provider.started_with or ("", [], "")
    assert "working directory" in system
    assert [t.name for t in tools] == list(TOOL_NAMES)
    assert user.startswith("Sum the numbers")
    # All results of one turn go back together, in call order, with matching ids.
    assert [[o.call_id for o in batch] for batch in provider.results] == [
        ["call_read_file_0"],
        ["call_run_python_0", "call_write_file_0"],
    ]
    assert provider.results[0][0].content == "1\n2\n3\n"
    assert "exit code 0\nstdout:\n6" in provider.results[1][0].content

    model_calls = [e for e in trajectory.events if e.kind == "model_call"]
    tool_calls = [e for e in trajectory.events if e.kind == "tool_call"]
    assert [e.step for e in model_calls] == [0, 1, 2]
    assert [e.step for e in tool_calls] == [0, 1, 1]
    assert tool_calls[0].parent_span_id == model_calls[0].span_id
    assert tool_calls[2].parent_span_id == model_calls[1].span_id
    assert all(e.parent_span_id == trajectory.metadata["root_span_id"] for e in model_calls)
    assert len({e.span_id for e in trajectory.events}) == len(trajectory.events)
    assert all(e.usage is not None and e.model == MODEL for e in model_calls)


async def test_step_budget_stops_the_loop_with_max_steps(tmp_path: Path) -> None:
    provider = ScriptedProvider([turn("still looking", call("list_dir", path="."))])
    trajectory = await LLMAgent(provider).run(prepared(tmp_path, max_steps=4))
    assert trajectory.stop_reason == "max_steps"
    assert provider.requests == 4
    assert sum(1 for e in trajectory.events if e.kind == "tool_call") == 4
    assert trajectory.final_output == "still looking"
    assert label_failure(trajectory) == "loop"


async def test_token_budget_stops_the_loop_with_max_tokens(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            turn("", call("write_file", index=i, path=f"f{i}.txt", content="x"), tokens=1000)
            for i in range(9)
        ]
    )
    task = prepared(tmp_path, max_tokens=2500)
    trajectory = await LLMAgent(provider).run(task)
    assert trajectory.stop_reason == "max_tokens"
    # 1100 tokens per turn: the budget is crossed on the third turn, whose call still runs.
    assert provider.requests == 3
    assert trajectory.metadata["tokens_used"] == 3300
    assert (tmp_path / "f2.txt").exists()
    assert not (tmp_path / "f3.txt").exists()
    assert label_failure(trajectory, task.spec) == "budget_exhaustion"


async def test_wall_clock_budget_stops_the_loop_with_timeout(tmp_path: Path) -> None:
    slow = ScriptedProvider([turn("", call("list_dir", path="."))], delay=0.15)
    trajectory = await LLMAgent(slow).run(prepared(tmp_path, max_seconds=0.4))
    assert trajectory.stop_reason == "timeout"
    assert 1 <= slow.requests <= 4
    stuck = ScriptedProvider([turn("never arrives")], delay=5)
    trajectory = await LLMAgent(stuck).run(prepared(tmp_path, max_seconds=0.1))
    assert trajectory.stop_reason == "timeout"
    assert trajectory.events[-1].kind == "error"
    assert "wall-clock budget" in (trajectory.events[-1].content or "")


@pytest.mark.parametrize(
    ("finish", "expected"),
    [("refusal", "refusal"), ("max_tokens", "max_tokens"), ("context_overflow", "max_tokens")],
)
async def test_model_stop_conditions_map_to_stop_reasons(
    tmp_path: Path, finish: str, expected: str
) -> None:
    provider = ScriptedProvider([turn("partial", finish=finish)])
    trajectory = await LLMAgent(provider).run(prepared(tmp_path))
    assert trajectory.stop_reason == expected
    assert provider.requests == 1


async def test_provider_errors_end_the_run_and_are_recorded(tmp_path: Path) -> None:
    broken = ScriptedProvider([ProviderError("HTTP 500: upstream down")])
    trajectory = await LLMAgent(broken).run(prepared(tmp_path))
    assert trajectory.stop_reason == "error"
    assert trajectory.events[-1].content == "HTTP 500: upstream down"
    assert label_failure(trajectory) == "agent_error"

    overflow = ScriptedProvider(
        [
            turn("", call("list_dir", path=".")),
            ProviderError("prompt is too long", context_overflow=True),
        ]
    )
    trajectory = await LLMAgent(overflow).run(prepared(tmp_path))
    assert trajectory.stop_reason == "max_tokens"
    assert label_failure(trajectory) == "context_overflow"


async def test_tool_errors_are_returned_to_the_model_not_raised(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            turn(
                "",
                call("fetch_url", url="http://example.invalid"),
                call("write_file", path="a.txt"),
                call("read_file", path="../../etc/passwd"),
                ToolCall("bad", "write_file", {}, parse_error="arguments are not valid JSON"),
            ),
            turn("giving up"),
        ]
    )
    trajectory = await LLMAgent(provider).run(prepared(tmp_path))
    results = provider.results[0]
    assert all(o.is_error for o in results)
    assert "unknown tool 'fetch_url'" in results[0].content
    assert "missing required argument 'content'" in results[1].content
    assert "escapes the working directory" in results[2].content
    assert results[3].content == "invalid arguments: arguments are not valid JSON"
    assert trajectory.stop_reason == "completed"
    assert sum(1 for e in trajectory.events if e.kind == "tool_call" and e.is_error) == 4
    assert label_failure(trajectory) == "wrong_tool"


async def test_a_paused_turn_is_resumed_without_tool_results(tmp_path: Path) -> None:
    provider = ScriptedProvider([turn("", finish="pause"), turn("done")])
    trajectory = await LLMAgent(provider).run(prepared(tmp_path))
    assert trajectory.stop_reason == "completed"
    assert provider.requests == 2
    assert provider.results == []


def test_factory_builds_both_providers_without_credentials() -> None:
    claude = llm()
    assert claude.name == "llm-claude-opus-5-5"
    assert claude.model == "claude-opus-5-5"
    assert llm(model="claude-haiku-5-5", effort="low", name="h").name == "h"
    local = llm(provider="openai", model="qwen2.5-coder:7b", base_url="http://localhost:11434/v1")
    assert local.name == "llm-qwen2.5-coder:7b"
    with pytest.raises(ValueError, match="needs model"):
        llm(provider="openai")
    with pytest.raises(ValueError, match="unknown provider"):
        llm(provider="carrier-pigeon")
