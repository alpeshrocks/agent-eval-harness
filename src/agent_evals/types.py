"""Public types of the harness.

These models are frozen by the portfolio integration contract (version 1):
field names and types never change, and only optional fields are ever added.
Seven other repositories construct and read them, so treat any edit here as a
change to a published interface.
"""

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
    setup: list[list[str]] = Field(default_factory=list)  # argv commands run in workdir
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
    # Addition to contract v1: name of the running container when the task
    # declares a Docker image, so agents and checks can `docker exec` into it.
    container: str | None = None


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
    # extra per-trial metrics, aggregated by the harness
    metrics: dict[str, float] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class Agent(Protocol):
    name: str

    async def run(self, task: PreparedTask) -> Trajectory: ...
