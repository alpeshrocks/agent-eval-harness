"""Turn command-line specifications into agent and judge objects."""

import inspect
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_evals.agents import BUILTIN_AGENTS
from agent_evals.graders.rubric import Judge, KeywordJudge
from agent_evals.imports import SpecError, ensure_on_path, resolve
from agent_evals.types import Agent


class LoadError(ValueError):
    """An agent or judge specification could not be turned into an object."""


def parse_agent_args(pairs: Sequence[str]) -> dict[str, Any]:
    """Parse repeated ``key=value`` flags; values are JSON when they parse, strings otherwise."""
    arguments: dict[str, Any] = {}
    for pair in pairs:
        key, separator, raw = pair.partition("=")
        if not separator or not key.strip():
            raise LoadError(f"--agent-arg expects key=value, got {pair!r}")
        try:
            arguments[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            arguments[key.strip()] = raw
    return arguments


def _build(spec: str, arguments: Mapping[str, Any], what: str) -> Any:
    ensure_on_path(Path.cwd())
    try:
        target = resolve(spec, base_dirs=(Path.cwd(),))
    except SpecError as exc:
        raise LoadError(f"cannot load {what} {spec!r}: {exc}") from exc
    if not callable(target) or (not inspect.isclass(target) and hasattr(target, "run")):
        # Already an instance (an agent object exported from a module).
        if arguments:
            raise LoadError(f"{what} {spec!r} is not a factory, so it takes no arguments")
        return target
    try:
        return target(**arguments)
    except TypeError as exc:
        raise LoadError(f"{what} factory {spec!r} rejected its arguments: {exc}") from exc


def load_agent(spec: str, arguments: Mapping[str, Any] | None = None) -> Agent:
    """Import ``spec`` and call it with ``arguments``; the result must satisfy ``Agent``."""
    instance = _build(BUILTIN_AGENTS.get(spec, spec), arguments or {}, "agent")
    if not isinstance(instance, Agent):
        missing = [name for name in ("name", "run") if not hasattr(instance, name)]
        raise LoadError(
            f"{spec!r} produced {type(instance).__name__}, which does not satisfy the Agent "
            f"protocol (missing: {', '.join(missing) or 'nothing; check the signatures'})"
        )
    return instance


def load_judge(spec: str | None) -> Judge | None:
    """Resolve ``--judge``.

    ``None`` leaves rubric tasks without a judge; they then fail with an
    explanatory grader error instead of silently calling a paid API.
    """
    if spec is None:
        return None
    if spec in ("keyword", "fake", "offline"):
        return KeywordJudge()
    if spec == "anthropic":
        from agent_evals.graders.anthropic_judge import AnthropicJudge

        return AnthropicJudge()
    instance = _build(spec, {}, "judge")
    if not isinstance(instance, Judge):
        raise LoadError(f"{spec!r} produced {type(instance).__name__}, which has no judge() method")
    judge: Judge = instance
    return judge
