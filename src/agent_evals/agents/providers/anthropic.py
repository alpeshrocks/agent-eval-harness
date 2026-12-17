"""Anthropic Messages API provider: official SDK, hand-written loop.

Follows the current API conventions: adaptive thinking, no sampling parameters,
``tool_choice`` left at ``auto`` with ``strict`` tool schemas, assistant content
appended unchanged, all tool results of a turn in one user message, and
automatic prompt caching so the growing prefix (tools, system, earlier turns)
is read from cache on each step.
"""

import re
from collections.abc import Sequence
from typing import Any

import anthropic

from agent_evals.agents.providers.base import (
    Conversation,
    Finish,
    ModelTurn,
    ProviderError,
    ToolCall,
    ToolOutcome,
)
from agent_evals.agents.tools import ToolSchema
from agent_evals.graders.anthropic_judge import usage_from_anthropic

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MAX_OUTPUT_TOKENS = 16_000
_OVERFLOW = re.compile(r"prompt is too long|context window|too many tokens", re.IGNORECASE)
_FINISH: dict[str, Finish] = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "pause_turn": "pause",
    "model_context_window_exceeded": "context_overflow",
}


class _AnthropicConversation:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        max_output_tokens: int,
        effort: str | None,
        system: str,
        tools: Sequence[ToolSchema],
        user_message: str,
    ) -> None:
        self._client = client
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._effort = effort
        self._system = system
        # Tool order is fixed by the caller; a stable order keeps the cache prefix stable.
        self._tools: list[dict[str, Any]] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
                "strict": True,
            }
            for tool in tools
        ]
        self._messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]

    async def next_turn(self) -> ModelTurn:
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_output_tokens,
            "system": self._system,
            "tools": self._tools,
            "messages": self._messages,
            "thinking": {"type": "adaptive"},
            "cache_control": {"type": "ephemeral"},
        }
        if self._effort is not None:
            request["output_config"] = {"effort": self._effort}
        try:
            response = await self._client.messages.create(**request)
        except anthropic.BadRequestError as exc:
            raise ProviderError(
                f"bad request: {exc.message}", context_overflow=bool(_OVERFLOW.search(exc.message))
            ) from exc
        except anthropic.AuthenticationError as exc:
            raise ProviderError("authentication failed: check ANTHROPIC_API_KEY") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError(f"rate limited after retries: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"connection error: {exc}") from exc

        # The content goes back exactly as received: thinking blocks carry
        # signatures and tool_use blocks carry the ids the results must match.
        self._messages.append({"role": "assistant", "content": response.content})
        text = "".join(block.text for block in response.content if block.type == "text")
        calls = tuple(
            ToolCall(
                id=block.id,
                name=block.name,
                arguments=dict(block.input) if isinstance(block.input, dict) else {},
                parse_error=None
                if isinstance(block.input, dict)
                else "arguments are not an object",
            )
            for block in response.content
            if block.type == "tool_use"
        )
        finish = _FINISH.get(response.stop_reason or "", "end")
        if calls and finish == "end":
            finish = "tool_use"
        return ModelTurn(
            text=text,
            tool_calls=calls,
            usage=usage_from_anthropic(response.usage, response.model),
            model=response.model,
            finish=finish,
        )

    def add_tool_results(self, outcomes: Sequence[ToolOutcome]) -> None:
        self._messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": outcome.call_id,
                        "content": outcome.content,
                        "is_error": outcome.is_error,
                    }
                    for outcome in outcomes
                ],
            }
        )


class AnthropicProvider:
    """Creates conversations against the Messages API. The client is built on first use."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: anthropic.AsyncAnthropic | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        effort: str | None = None,
    ) -> None:
        self.model = model
        self._client = client
        self._max_output_tokens = max_output_tokens
        self._effort = effort

    def start(self, system: str, tools: Sequence[ToolSchema], user_message: str) -> Conversation:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic()
        return _AnthropicConversation(
            self._client,
            self.model,
            self._max_output_tokens,
            self._effort,
            system,
            tools,
            user_message,
        )
