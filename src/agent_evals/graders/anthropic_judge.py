"""Rubric judge backed by the Anthropic Messages API.

The judge uses structured output (``output_config.format``) so the verdict is
valid JSON by construction, and caches the fixed system prompt, which is the
whole stable prefix of every judge request.
"""

import json
from typing import Any

import anthropic

from agent_evals.graders.rubric import (
    JUDGE_OUTPUT_SCHEMA,
    JUDGE_PROMPT_VERSION,
    JUDGE_SYSTEM_PROMPT,
    JudgeError,
    JudgeRequest,
    JudgeVerdict,
    normalise_score,
    render_user_prompt,
)
from agent_evals.pricing import cost_usd
from agent_evals.types import Usage

JUDGE_MAX_TOKENS = 4096


def usage_from_anthropic(raw: Any, model: str) -> Usage:
    """Map the SDK's usage object onto the harness ``Usage`` and price it."""
    usage = Usage(
        input_tokens=int(getattr(raw, "input_tokens", 0) or 0),
        output_tokens=int(getattr(raw, "output_tokens", 0) or 0),
        cache_read_tokens=int(getattr(raw, "cache_read_input_tokens", 0) or 0),
        cache_write_tokens=int(getattr(raw, "cache_creation_input_tokens", 0) or 0),
    )
    return usage.model_copy(update={"cost_usd": cost_usd(model, usage) or 0.0})


class AnthropicJudge:
    """Grades with a Claude model. The client is created on first use so that
    constructing the judge never needs credentials."""

    def __init__(
        self, client: anthropic.AsyncAnthropic | None = None, *, max_tokens: int = JUDGE_MAX_TOKENS
    ) -> None:
        self._client = client
        self._max_tokens = max_tokens

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic()
        return self._client

    async def judge(self, request: JudgeRequest) -> JudgeVerdict:
        try:
            response = await self._get_client().messages.create(
                model=request.model,
                max_tokens=self._max_tokens,
                system=[
                    {
                        "type": "text",
                        "text": JUDGE_SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": render_user_prompt(request)}],
                output_config={"format": {"type": "json_schema", "schema": JUDGE_OUTPUT_SCHEMA}},
            )
        except anthropic.RateLimitError as exc:
            raise JudgeError(f"judge rate limited after retries: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise JudgeError(f"judge request failed ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise JudgeError(f"judge unreachable: {exc}") from exc

        if response.stop_reason == "refusal":
            raise JudgeError("judge refused to grade this output")
        if response.stop_reason == "max_tokens":
            raise JudgeError("judge verdict was cut off at max_tokens")
        text = next((block.text for block in response.content if block.type == "text"), None)
        if text is None:
            raise JudgeError(f"judge returned no text (stop_reason={response.stop_reason})")
        try:
            verdict = json.loads(text)
            raw_score = int(verdict["score"])
            reasoning = str(verdict.get("reasoning", ""))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise JudgeError(f"judge verdict is not the expected JSON: {text[:200]!r}") from exc
        return JudgeVerdict(
            score=normalise_score(raw_score),
            raw_score=raw_score,
            reasoning=reasoning,
            model=response.model,
            prompt_version=JUDGE_PROMPT_VERSION,
            usage=usage_from_anthropic(response.usage, response.model),
        )
