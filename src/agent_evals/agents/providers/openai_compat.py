"""OpenAI-compatible Chat Completions provider over plain HTTP.

Targets any endpoint that implements ``/chat/completions`` with ``tools``:
Ollama, llama.cpp, vLLM, and the server in the sibling ``scratchgpt``
repository. No SDK is involved, so transient failures are retried here with a
small bounded backoff.
"""

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx

from agent_evals.agents.providers.base import (
    Conversation,
    Finish,
    ModelTurn,
    ProviderError,
    ToolCall,
    ToolOutcome,
)
from agent_evals.agents.tools import ToolSchema
from agent_evals.pricing import cost_usd
from agent_evals.types import Usage

DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint
DEFAULT_TIMEOUT_SECONDS = 300.0
MAX_ATTEMPTS = 3
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_OVERFLOW = re.compile(
    r"context (?:length|window)|maximum context|too many tokens|prompt is too long|context_length",
    re.IGNORECASE,
)
_FINISH: dict[str, Finish] = {
    "stop": "end",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def parse_tool_call(raw: dict[str, Any], index: int) -> ToolCall:
    """Normalise one ``tool_calls`` entry; malformed arguments become a recorded error."""
    function = raw.get("function") or {}
    name = str(function.get("name") or "")
    call_id = str(raw.get("id") or f"call_{index}")
    arguments = function.get("arguments")
    if isinstance(arguments, dict):  # some local servers skip the JSON string encoding
        return ToolCall(call_id, name, arguments)
    try:
        parsed = json.loads(arguments) if arguments else {}
    except (json.JSONDecodeError, TypeError) as exc:
        return ToolCall(call_id, name, {}, parse_error=f"arguments are not valid JSON: {exc}")
    if not isinstance(parsed, dict):
        return ToolCall(call_id, name, {}, parse_error="arguments are not a JSON object")
    return ToolCall(call_id, name, parsed)


def parse_usage(raw: dict[str, Any] | None, model: str) -> Usage:
    raw = raw or {}
    details = raw.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    usage = Usage(
        input_tokens=max(0, int(raw.get("prompt_tokens") or 0) - cached),
        output_tokens=int(raw.get("completion_tokens") or 0),
        cache_read_tokens=cached,
    )
    return usage.model_copy(update={"cost_usd": cost_usd(model, usage) or 0.0})


class _ChatConversation:
    def __init__(
        self,
        provider: "OpenAICompatProvider",
        system: str,
        tools: Sequence[ToolSchema],
        user_message: str,
    ) -> None:
        self._provider = provider
        self._tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in tools
        ]
        self._messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]

    async def next_turn(self) -> ModelTurn:
        payload: dict[str, Any] = {
            "model": self._provider.model,
            "messages": self._messages,
            "tools": self._tools,
        }
        if self._provider.max_output_tokens is not None:
            payload["max_tokens"] = self._provider.max_output_tokens
        body = await self._provider.post(payload)
        choices = body.get("choices") or []
        if not choices:
            raise ProviderError(f"response has no choices: {json.dumps(body)[:300]}")
        message = choices[0].get("message") or {}
        raw_calls = message.get("tool_calls") or []
        calls = tuple(parse_tool_call(raw, index) for index, raw in enumerate(raw_calls))
        text = message.get("content") or ""
        assistant: dict[str, Any] = {"role": "assistant", "content": text}
        if raw_calls:
            # Echo the calls with the ids the results will reference.
            assistant["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, sort_keys=True),
                    },
                }
                for call in calls
            ]
        self._messages.append(assistant)
        model = str(body.get("model") or self._provider.model)
        finish = _FINISH.get(str(choices[0].get("finish_reason") or "stop"), "end")
        if calls and finish == "end":
            finish = "tool_use"
        return ModelTurn(
            text=text if isinstance(text, str) else json.dumps(text),
            tool_calls=calls,
            usage=parse_usage(body.get("usage"), model),
            model=model,
            finish=finish,
        )

    def add_tool_results(self, outcomes: Sequence[ToolOutcome]) -> None:
        for outcome in outcomes:
            content = f"ERROR: {outcome.content}" if outcome.is_error else outcome.content
            self._messages.append(
                {"role": "tool", "tool_call_id": outcome.call_id, "content": content}
            )


class OpenAICompatProvider:
    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        max_output_tokens: int | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.model = model
        self.max_output_tokens = max_output_tokens
        self._base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip(
            "/"
        )
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self._client = client
        self._sleep = sleep

    def start(self, system: str, tools: Sequence[ToolSchema], user_message: str) -> Conversation:
        return _ChatConversation(self, system, tools, user_message)

    async def post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST to ``/chat/completions``, retrying transient failures a bounded number of times."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS)
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        url = f"{self._base_url}/chat/completions"
        failure = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                await self._sleep(0.5 * 2 ** (attempt - 1))
            try:
                response = await self._client.post(url, json=payload, headers=headers)
            except httpx.TransportError as exc:
                failure = f"cannot reach {url}: {type(exc).__name__}: {exc}"
                continue
            if response.status_code in RETRY_STATUS:
                failure = f"HTTP {response.status_code}: {response.text[:300]}"
                continue
            if response.status_code >= 400:
                text = response.text[:500]
                raise ProviderError(
                    f"HTTP {response.status_code}: {text}",
                    context_overflow=bool(_OVERFLOW.search(text)),
                )
            try:
                body = response.json()
            except json.JSONDecodeError as exc:
                raise ProviderError(f"response is not JSON: {response.text[:200]!r}") from exc
            if not isinstance(body, dict):
                raise ProviderError("response is not a JSON object")
            return body
        raise ProviderError(f"gave up after {MAX_ATTEMPTS} attempts: {failure}")
