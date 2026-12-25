# Integration contract (v1, frozen)

This document is the single source of truth for how the eight repositories connect.
`agent-eval-harness` implements it exactly. Every other repository codes against it.
The rule for changes is additive only: new optional fields are allowed, renames and
removals are not.

## 1. Repository map

| # | Folder / repository | Python package | CLI | Role in the system |
| --- | --- | --- | --- | --- |
| 1 | `agent-eval-harness` | `agent_evals` | `evals` | The spine: runs agents on task suites and scores them |
| 2 | `coding-agent-from-scratch` | `codeagent` | `codeagent` | Common test subject; framework-free agent loop |
| 3 | `fpga-toolchain-mcp` | `fpga_mcp` | `fpga-mcp` | MCP server exposing lint, simulate, synthesise, place-and-route |
| 4 | `durable-agent-orchestrator` | `durable` | `durable` | Crash-safe multi-agent workflow engine with human gates |
| 5 | `pytorch-gpt-tool-calling` | `scratchgpt` | `scratchgpt` | Transformer from scratch plus tool-calling fine-tune |
| 6 | `agentic-rag-ablation-benchmark` | `agentic_rag` | `arag` | Agentic retrieval with a stage-by-stage ablation |
| 7 | `agent-memory-system` | `agent_memory` | `agentmem` | Long-term memory with write, recall and forget policies |
| 8 | `prompt-injection-redteam-guardrails` | `guardbench` | `guardbench` | Prompt-injection evaluation suite and defence matrix |
| - | `agentic-ai-portfolio-overview` | - | - | Profile page, master plan, this contract, shared standards |

The canonical copy of this document lives in `agent-eval-harness/docs/CONTRACT.md`.
All repositories sit side by side in one parent directory. Cross-repository
dependencies are declared as optional and resolved through sibling paths:

```toml
[project.optional-dependencies]
evals = ["agent-eval-harness"]

[tool.uv.sources]
agent-eval-harness = { path = "../agent-eval-harness", editable = true }
```

The core package of every repository must import and pass its own unit tests
without any sibling repository installed.

## 2. Harness public types (`agent_evals.types`)

Pydantic v2 models. Field names and types are frozen.

```python
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from pydantic import BaseModel, Field


class Budget(BaseModel):
    max_steps: int = 30
    max_tokens: int = 200_000  # input + output tokens summed over the run
    max_seconds: float = 300.0  # wall-clock per trial


class EnvironmentSpec(BaseModel):
    files: dict[str, str] = Field(default_factory=dict)  # relative path -> text content
    fixtures: str | None = None  # directory, relative to the task file, copied into workdir
    setup: list[list[str]] = Field(
        default_factory=list
    )  # argv commands run in workdir (never a shell string)
    image: str | None = None  # Docker image; None means a local temporary directory


class GraderSpec(BaseModel):
    type: Literal["programmatic", "match", "rubric"]
    config: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    id: str
    category: str
    instruction: str
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    grader: GraderSpec
    budget: Budget = Field(default_factory=Budget)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PreparedTask(BaseModel):
    spec: Task
    workdir: Path  # materialised, isolated per trial
    trial: int  # 0-based trial index
    seed: int  # derived deterministically from run seed, task id and trial


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0


class Event(BaseModel):
    kind: Literal["model_call", "tool_call", "message", "error"]
    step: int
    started_at: float  # unix seconds
    latency_ms: float = 0.0
    span_id: str | None = None
    parent_span_id: str | None = None
    # kind == "model_call"
    model: str | None = None
    usage: Usage | None = None
    # kind == "tool_call"
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    result: str | None = None
    is_error: bool = False
    # kind in {"message", "error"}
    role: Literal["system", "user", "assistant"] | None = None
    content: str | None = None


StopReason = Literal["completed", "max_steps", "max_tokens", "timeout", "error", "refusal"]


class Trajectory(BaseModel):
    task_id: str
    agent: str
    model: str | None = None
    events: list[Event] = Field(default_factory=list)
    final_output: str = ""
    stop_reason: StopReason = "completed"
    usage: Usage = Field(default_factory=Usage)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GradeResult(BaseModel):
    passed: bool
    score: float = 0.0  # 0.0 to 1.0
    metrics: dict[str, float] = Field(
        default_factory=dict
    )  # extra per-trial metrics, aggregated by the harness
    details: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class Agent(Protocol):
    name: str

    async def run(self, task: PreparedTask) -> Trajectory: ...
```

Everything above is re-exported from the package root, so
`from agent_evals import Agent, PreparedTask, Trajectory, Event, Usage, GradeResult`
always works.

## 3. Extension points

- **Agent factory**: `--agent "package.module:factory"`. The harness imports the
  module, calls `factory(**kwargs)` and expects an object satisfying `Agent`.
  Keyword arguments come from repeated `--agent-arg key=value` flags (values are
  parsed as JSON when possible, otherwise kept as strings).
- **Custom programmatic check**: a task may set
  `grader: {type: programmatic, config: {check: "package.module:function", ...}}`.
  The function signature is
  `def check(task: PreparedTask, trajectory: Trajectory, config: dict[str, Any]) -> GradeResult`.
  Built-in checks are selected with `config.checks: [...]` (file exists, file
  contains, file equals, JSON equals, command exits zero, SQLite query result).
- **Extra metrics**: any key in `GradeResult.metrics` is aggregated across trials
  and tasks as a mean with a bootstrap confidence interval and appears in the
  summary and report. Project 8 uses this for `attack_success`; Project 6 for
  `citation_precision` and `abstained`.
- **Rubric grader**: `config: {rubric: str, judge_model: str, pass_threshold: float}`.
  The judge prompt is fixed and versioned inside the harness.

## 4. Suite layout

```text
<suite>/
  suite.yaml        # name, description, default budget, default trials
  tasks/*.yaml      # one Task per file, validated against the Task model
  fixtures/...      # optional files referenced by EnvironmentSpec.fixtures
```

Each consumer repository keeps its suites under `evals/suites/<name>/` and its
adapter in `evals/adapter.py` (or `src/<package>/evals_adapter.py` when it must be
importable from the installed package).

## 5. CLI

```text
evals validate   --suite DIR
evals list-tasks --suite DIR
evals run        --suite DIR --agent SPEC [--agent-arg k=v]... [--trials N]
                 [--workers N] [--seed N] [--run-id ID] [--out runs/] [--resume]
                 [--rate-limit RPS] [--filter GLOB]
evals report     RUN_DIR [--format md|html|json] [--out FILE]
evals diff       RUN_A RUN_B
```

## 6. Run directory

```text
runs/<run_id>/
  run.json                       # suite, agent spec, args, seed, trials, git SHA, harness version, started/finished
  results.sqlite                 # one row per (task, trial): passed, score, metrics JSON, usage, latency, stop_reason
  trajectories/<task_id>/<trial>.jsonl   # first line: Trajectory header (no events); then one Event per line
  summary.json                   # aggregated metrics, see below
```

`summary.json` (stable keys):

```json
{
  "run_id": "...", "suite": "...", "agent": "...", "model": null,
  "trials": 5, "tasks": 36,
  "metrics": {
    "success_rate": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
    "cost_per_success_usd": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
    "steps_per_task": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
    "tool_error_rate": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
    "latency_ms": {"p50": 0.0, "p90": 0.0, "p99": 0.0}
  },
  "extra_metrics": {"<name>": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}},
  "by_category": {"<category>": {"success_rate": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}}}
}
```

Rates use a Wilson score interval at 95 percent. Continuous metrics use a
percentile bootstrap (2,000 resamples, seeded) at 95 percent.

## 7. Python API

```python
from agent_evals import load_suite, run_suite, load_summary

suite = load_suite(Path("evals/suites/starter"))
summary = await run_suite(
    suite, agent, trials=5, workers=4, seed=0, out_dir=Path("runs"), run_id=None
)
```

`run_suite` returns the same object that is written to `summary.json`.

## 8. Trace format shared outside the harness

Projects 2 and 4 write their own session and run logs as JSON Lines using the
`Event` field names from section 2, so a single viewer (and the future
observability dashboard) can read all three. They do this without importing the
harness: the schema is duplicated as a small local model and converted in the
adapter.

## 9. Model access conventions

- **Offline first**: every repository ships a deterministic scripted or
  rule-based model provider. Tests, demos and all measured results run with no
  network access and no API key.
- **Claude**: the official `anthropic` Python SDK only, with a hand-written
  loop where the project is about the loop. Default model `claude-opus-5-5`;
  judge and worker roles use `claude-haiku-5-5` or `claude-sonnet-5-5`.
- **OpenAI-compatible**: one provider that targets any Chat Completions endpoint
  with `tools`, used for local open-weight models (Ollama, llama.cpp, vLLM) and
  for the endpoint served by Project 5 (`scratchgpt serve`).
- **Cost accounting**: a pricing table keyed by model identifier, in US dollars
  per million tokens (input, output, cache read). Unknown models cost zero and
  are flagged in the report.

| Model | Input | Output | Cache read |
| --- | --- | --- | --- |
| `claude-fable-5-2` | 8.00 | 40.00 | 0.20 |
| `claude-opus-5-5` | 4.00 | 20.00 | 0.20 |
| `claude-sonnet-5-5` | 2.00 | 10.00 | 0.10 |
| `claude-haiku-5-5` | 0.10 | 0.50 | not listed, treated as 0.01 |
