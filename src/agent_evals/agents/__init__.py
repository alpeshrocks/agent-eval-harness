"""Reference agents and their factories.

Each factory is usable as ``--agent agent_evals.agents:<name>`` (or just
``--agent <name>``). They are measuring instruments for the harness itself, not
models: ``noop`` is the floor, ``oracle`` the ceiling, ``noisy`` a seeded
in-between.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from agent_evals.agents.llm import LLMAgent
from agent_evals.agents.noisy import FAILURE_MODES, NoisyAgent
from agent_evals.agents.noop import NoopAgent
from agent_evals.agents.scripted import ScriptedAgent
from agent_evals.imports import resolve
from agent_evals.types import Agent

__all__ = [
    "BUILTIN_AGENTS",
    "FAILURE_MODES",
    "LLMAgent",
    "NoisyAgent",
    "NoopAgent",
    "ScriptedAgent",
    "llm",
    "noisy",
    "noop",
    "oracle",
    "scripted",
]

BUILTIN_AGENTS: dict[str, str] = {
    "noop": "agent_evals.agents:noop",
    "scripted": "agent_evals.agents:scripted",
    "oracle": "agent_evals.agents:oracle",
    "noisy": "agent_evals.agents:noisy",
    "llm": "agent_evals.agents:llm",
}


def noop(name: str = "noop") -> NoopAgent:
    return NoopAgent(name=name)


def scripted(
    steps: Sequence[Mapping[str, Any]] | None = None, name: str = "scripted"
) -> ScriptedAgent:
    """Replay ``steps`` on every task, or each task's ``metadata.solution`` when omitted."""
    return ScriptedAgent(steps=steps, name=name)


def oracle(name: str = "oracle") -> ScriptedAgent:
    """Replay each task's reference solution (``metadata.solution``)."""
    return ScriptedAgent(steps=None, name=name)


def noisy(
    failure_rate: float = 0.3,
    inner: str = "oracle",
    inner_args: Mapping[str, Any] | None = None,
    modes: Sequence[str] | None = None,
    name: str | None = None,
) -> NoisyAgent:
    """Wrap the agent built by ``inner`` and fail a seeded fraction of trials."""
    factory = resolve(BUILTIN_AGENTS.get(inner, inner))
    wrapped: Agent = factory(**dict(inner_args or {}))
    return NoisyAgent(wrapped, failure_rate, modes=modes, name=name)


def llm(
    provider: str = "anthropic",
    model: str | None = None,
    base_url: str | None = None,
    max_output_tokens: int | None = None,
    effort: str | None = None,
    name: str | None = None,
) -> LLMAgent:
    """Build the reference tool-loop agent.

    ``provider`` is ``anthropic`` (official SDK, key from ``ANTHROPIC_API_KEY``) or
    ``openai`` (any Chat Completions endpoint; ``base_url`` defaults to a local
    Ollama server).
    """
    from agent_evals.agents.providers.anthropic import (
        DEFAULT_MAX_OUTPUT_TOKENS,
        DEFAULT_MODEL,
        AnthropicProvider,
    )
    from agent_evals.agents.providers.openai_compat import OpenAICompatProvider

    if provider == "anthropic":
        limit = max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS
        return LLMAgent(
            AnthropicProvider(model or DEFAULT_MODEL, effort=effort, max_output_tokens=limit),
            name=name,
        )
    if provider in ("openai", "openai-compatible", "ollama"):
        if not model:
            raise ValueError("the openai-compatible provider needs model=<name>")
        return LLMAgent(
            OpenAICompatProvider(model, base_url=base_url, max_output_tokens=max_output_tokens),
            name=name,
        )
    raise ValueError(f"unknown provider {provider!r}; use 'anthropic' or 'openai'")
