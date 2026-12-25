"""Standalone OpenAI-compatible Chat Completions agent.

Conforms directly to the frozen Contract v1 :class:`~agent_evals.types.Agent`
protocol and targets any server exposing ``POST /chat/completions`` (such as
``agent-llm-inference-server``, Ollama, ``llama-server``, or vLLM). Accepts an injectable
:class:`httpx.AsyncBaseTransport` for offline testing without network access.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from agent_evals.agents.providers.openai_compat import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SECONDS,
    parse_usage,
)
from agent_evals.trace import span_id_for, total_tokens
from agent_evals.types import Event, PreparedTask, StopReason, Trajectory, Usage

_FINISH_TO_STOP: dict[str, StopReason] = {
    "stop": "completed",
    "length": "max_tokens",
    "content_filter": "refusal",
}


class OpenAICompatAgent:
    """Single-turn agent calling an OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        name: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.name = name or f"openai-compat-{model}"
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._timeout = timeout
        self._transport = transport

    def _build_payload(self, instruction: str) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": instruction})
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        return payload

    def _record_error(
        self,
        trajectory: Trajectory,
        *,
        root: str,
        started: float,
        latency_ms: float,
        message: str,
        stop_reason: StopReason = "error",
    ) -> Trajectory:
        trajectory.events.append(
            Event(
                kind="error",
                step=0,
                started_at=started,
                latency_ms=latency_ms,
                span_id=span_id_for(root, "error-0"),
                parent_span_id=root,
                content=message,
            )
        )
        trajectory.stop_reason = stop_reason
        return trajectory

    async def run(self, task: PreparedTask) -> Trajectory:
        """Send the task instruction to ``/chat/completions`` and record a trajectory."""
        url = f"{self._base_url}/chat/completions"
        root = span_id_for(f"{self.name}:{task.spec.id}:{task.trial}:{task.seed}", "root")
        trajectory = Trajectory(
            task_id=task.spec.id,
            agent=self.name,
            model=self.model,
            metadata={"root_span_id": root, "endpoint": url},
        )
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        payload = self._build_payload(task.spec.instruction)
        request_timeout = min(self._timeout, task.spec.budget.max_seconds)

        started = time.time()
        clock = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=request_timeout
            ) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            return self._record_error(
                trajectory,
                root=root,
                started=started,
                latency_ms=(time.perf_counter() - clock) * 1000.0,
                message=f"request timed out: {type(exc).__name__}: {exc}",
                stop_reason="timeout",
            )
        except httpx.HTTPError as exc:
            return self._record_error(
                trajectory,
                root=root,
                started=started,
                latency_ms=(time.perf_counter() - clock) * 1000.0,
                message=f"cannot reach {url}: {type(exc).__name__}: {exc}",
            )

        latency_ms = (time.perf_counter() - clock) * 1000.0
        if response.status_code >= 400:
            return self._record_error(
                trajectory,
                root=root,
                started=started,
                latency_ms=latency_ms,
                message=f"HTTP {response.status_code}: {response.text[:500]}",
            )

        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            return self._record_error(
                trajectory,
                root=root,
                started=started,
                latency_ms=latency_ms,
                message=f"response is not JSON: {exc}",
            )

        if not isinstance(body, dict):
            return self._record_error(
                trajectory,
                root=root,
                started=started,
                latency_ms=latency_ms,
                message="response is not a JSON object",
            )

        choices = body.get("choices") or []
        if not isinstance(choices, list) or not choices:
            return self._record_error(
                trajectory,
                root=root,
                started=started,
                latency_ms=latency_ms,
                message=f"response has no choices: {json.dumps(body)[:300]}",
            )

        choice_raw = choices[0]
        choice: dict[str, Any] = choice_raw if isinstance(choice_raw, dict) else {}
        message_raw = choice.get("message")
        message: dict[str, Any] = message_raw if isinstance(message_raw, dict) else {}
        raw_content = message.get("content")
        if raw_content is None:
            text = ""
        elif isinstance(raw_content, str):
            text = raw_content
        else:
            text = json.dumps(raw_content)

        model_name = str(body.get("model") or self.model)
        usage: Usage = parse_usage(
            body.get("usage") if isinstance(body.get("usage"), dict) else None, model_name
        )
        finish_raw = str(choice.get("finish_reason") or "stop")
        stop_reason = _FINISH_TO_STOP.get(finish_raw, "completed")
        model_span = span_id_for(root, "model-0")

        trajectory.events.append(
            Event(
                kind="model_call",
                step=0,
                started_at=started,
                latency_ms=latency_ms,
                span_id=model_span,
                parent_span_id=root,
                model=model_name,
                usage=usage,
            )
        )
        if text:
            trajectory.events.append(
                Event(
                    kind="message",
                    step=0,
                    started_at=time.time(),
                    span_id=span_id_for(root, "message-0"),
                    parent_span_id=model_span,
                    role="assistant",
                    content=text,
                )
            )
        trajectory.model = model_name
        trajectory.final_output = text
        trajectory.usage = usage
        trajectory.stop_reason = stop_reason
        trajectory.metadata["tokens_used"] = total_tokens(usage)
        return trajectory
