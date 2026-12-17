"""The seam between the tool loop and a model API.

Each provider owns its own message history, because the two wire formats
disagree on how tool calls and results are represented and the Anthropic API
requires assistant content to be sent back unchanged. The loop only sees
``ModelTurn`` values and hands back ``ToolOutcome`` values.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from agent_evals.agents.tools import ToolSchema
from agent_evals.types import Usage

Finish = Literal["end", "tool_use", "max_tokens", "refusal", "pause", "context_overflow"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None  # set when the model's arguments were not a JSON object


@dataclass(frozen=True)
class ToolOutcome:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ModelTurn:
    text: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage
    model: str
    finish: Finish


class ProviderError(RuntimeError):
    """A model request failed in a way the loop cannot recover from."""

    def __init__(self, message: str, *, context_overflow: bool = False) -> None:
        super().__init__(message)
        self.context_overflow = context_overflow


class Conversation(Protocol):
    async def next_turn(self) -> ModelTurn:
        """Send the history and return the model's turn; the turn is appended to the history."""
        ...

    def add_tool_results(self, outcomes: Sequence[ToolOutcome]) -> None:
        """Append the results of every tool call of the last turn, in one message."""
        ...


class Provider(Protocol):
    model: str

    def start(
        self, system: str, tools: Sequence[ToolSchema], user_message: str
    ) -> Conversation: ...
