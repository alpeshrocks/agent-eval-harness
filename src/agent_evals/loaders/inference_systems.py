"""Loader for cross-repo ``inference-contract/v1`` JSONL benchmark records.

Converts validated JSONL rows emitted by ``llm-quantization-lab``,
``llm-inference-benchmark``, and ``llm-kv-cache-compression`` into frozen
Contract v1 :class:`~agent_evals.types.Trajectory` and
:class:`~agent_evals.types.GradeResult` pairs without modifying
``agent_evals.types`` or importing any sibling repository.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_evals.types import GradeResult, Trajectory

SCHEMA_VERSION: Literal["inference-contract/v1"] = "inference-contract/v1"

RepoName = Literal[
    "llm-quantization-lab",
    "llm-inference-benchmark",
    "llm-kv-cache-compression",
]
DeviceKind = Literal["mps", "cpu", "cuda", "simulated"]
BackendKind = Literal["pytorch", "ollama", "llama.cpp", "mlx-lm", "vllm", "fake"]

_LOSS_METRIC_TOKENS = ("perplexity", "ppl", "mse", "mae", "rmse", "kl", "loss", "error")


class InferenceContractError(ValueError):
    """A JSONL record does not conform to ``inference-contract/v1``."""


class HardwareInfo(BaseModel):
    """Host or simulated accelerator metadata attached to a contract record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: DeviceKind
    chip_or_gpu: str
    memory_gb: float = Field(gt=0.0)
    theoretical_bw_gbps: float = Field(gt=0.0)
    load_avg_1m: float = Field(ge=0.0)
    is_simulated: bool


class ModelInfo(BaseModel):
    """Model identity and nominal precision settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    params_m: float = Field(ge=0.0)
    weight_bits: float = Field(gt=0.0)
    kv_bits: float = Field(gt=0.0)
    backend: BackendKind


class RunConfig(BaseModel):
    """Experiment configuration for a single contract record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str = Field(min_length=1)
    calibration_source: str | None = None
    context_len: int = Field(gt=0)
    batch_size: int = Field(default=1, gt=0)
    seed: int = 42
    extra: dict[str, Any] = Field(default_factory=dict)


class QualityMetrics(BaseModel):
    """Optional quality evaluation metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = Field(ge=0)
    perplexity: float | None = None
    json_valid_rate: float | None = None
    tool_arg_exact_rate: float | None = None
    needle_recall: float | None = None


class LatencyMetrics(BaseModel):
    """Optional serving latency and throughput metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ttft_ms_p50: float | None = Field(default=None, ge=0.0)
    ttft_ms_p95: float | None = Field(default=None, ge=0.0)
    tpot_ms_p50: float | None = Field(default=None, ge=0.0)
    tpot_ms_p95: float | None = Field(default=None, ge=0.0)
    prefill_tok_s: float | None = Field(default=None, ge=0.0)
    decode_tok_s: float | None = Field(default=None, ge=0.0)
    goodput_rps: float | None = Field(default=None, ge=0.0)


class MemoryMetrics(BaseModel):
    """Optional memory footprint and bandwidth metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    peak_ram_mb: float | None = Field(default=None, ge=0.0)
    weights_mb: float | None = Field(default=None, ge=0.0)
    kv_bytes_per_token: float | None = Field(default=None, ge=0.0)
    achieved_bw_gbps: float | None = Field(default=None, ge=0.0)
    bw_utilization_pct: float | None = Field(default=None, ge=0.0)


class InferenceContractRecord(BaseModel):
    """Top-level ``inference-contract/v1`` JSONL read model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["inference-contract/v1"]
    run_id: str = Field(min_length=1)
    repo: RepoName
    timestamp_utc: str
    hardware: HardwareInfo
    model: ModelInfo
    config: RunConfig
    quality: QualityMetrics | None = None
    latency: LatencyMetrics | None = None
    memory: MemoryMetrics | None = None

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_iso8601(cls, value: str) -> str:
        normalized = value.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"timestamp_utc must be valid ISO-8601: {value!r}") from exc
        if parsed.tzinfo is None:
            raise ValueError(f"timestamp_utc must include timezone offset or 'Z': {value!r}")
        return value


def _build_task_id(record: InferenceContractRecord) -> str:
    parts = [
        record.run_id,
        record.config.method,
        f"w{record.model.weight_bits:g}",
        f"kv{record.model.kv_bits:g}",
        f"ctx{record.config.context_len}",
        f"b{record.config.batch_size}",
    ]
    if record.config.calibration_source:
        parts.append(record.config.calibration_source)
    return ":".join(parts)


def _is_unit_score_metric(metric_name: str, value: float) -> bool:
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        return False
    lowered = metric_name.lower()
    return not any(token in lowered for token in _LOSS_METRIC_TOKENS)


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _score_and_pass(record: InferenceContractRecord) -> tuple[bool, float]:
    quality = record.quality
    if quality is None:
        return True, 1.0
    if _is_unit_score_metric(quality.metric, quality.value):
        score = _clamp_unit(quality.value)
        return score >= 0.5, score
    for candidate in (
        quality.tool_arg_exact_rate,
        quality.needle_recall,
        quality.json_valid_rate,
    ):
        if candidate is not None and math.isfinite(candidate):
            score = _clamp_unit(candidate)
            return score >= 0.5, score
    passed = math.isfinite(quality.value)
    return passed, (1.0 if passed else 0.0)


def _collect_numeric_fields(model: BaseModel | None, names: tuple[str, ...]) -> dict[str, float]:
    if model is None:
        return {}
    metrics: dict[str, float] = {}
    for name in names:
        value = getattr(model, name)
        if value is not None and not isinstance(value, bool):
            metrics[name] = float(value)
    return metrics


def _build_metrics(record: InferenceContractRecord) -> dict[str, float]:
    metrics: dict[str, float] = {}
    metrics.update(
        _collect_numeric_fields(
            record.quality,
            (
                "perplexity",
                "json_valid_rate",
                "tool_arg_exact_rate",
                "needle_recall",
                "ci_low",
                "ci_high",
                "n",
            ),
        )
    )
    if record.quality is not None and math.isfinite(record.quality.value):
        metrics.setdefault(record.quality.metric, float(record.quality.value))
    metrics.update(
        _collect_numeric_fields(
            record.latency,
            (
                "ttft_ms_p50",
                "ttft_ms_p95",
                "tpot_ms_p50",
                "tpot_ms_p95",
                "prefill_tok_s",
                "decode_tok_s",
                "goodput_rps",
            ),
        )
    )
    metrics.update(
        _collect_numeric_fields(
            record.memory,
            (
                "peak_ram_mb",
                "weights_mb",
                "kv_bytes_per_token",
                "achieved_bw_gbps",
                "bw_utilization_pct",
            ),
        )
    )
    return metrics


def record_to_contract_pair(record: InferenceContractRecord) -> tuple[Trajectory, GradeResult]:
    """Map one validated ``InferenceContractRecord`` into ``(Trajectory, GradeResult)``."""
    passed, score = _score_and_pass(record)
    metadata: dict[str, Any] = {
        "schema_version": record.schema_version,
        "run_id": record.run_id,
        "timestamp_utc": record.timestamp_utc,
        "hardware": record.hardware.model_dump(mode="json"),
        "model": record.model.model_dump(mode="json"),
        "config": record.config.model_dump(mode="json"),
    }
    trajectory = Trajectory(
        task_id=_build_task_id(record),
        agent=record.repo,
        model=record.model.name,
        stop_reason="completed",
        metadata=metadata,
    )
    details: dict[str, Any] = {
        "schema_version": record.schema_version,
        "repo": record.repo,
        "run_id": record.run_id,
        "is_simulated": record.hardware.is_simulated,
    }
    if record.quality is not None:
        details["quality_suite"] = record.quality.suite
        details["quality_metric"] = record.quality.metric
        details["quality_value"] = record.quality.value
        details["quality_n"] = record.quality.n
        if record.quality.ci_low is not None:
            details["ci_low"] = record.quality.ci_low
        if record.quality.ci_high is not None:
            details["ci_high"] = record.quality.ci_high
    grade = GradeResult(
        passed=passed,
        score=score,
        metrics=_build_metrics(record),
        details=details,
    )
    return trajectory, grade


def load_inference_jsonl(path: Path) -> list[tuple[Trajectory, GradeResult]]:
    """Read and strictly validate every ``inference-contract/v1`` line from ``path``."""
    pairs: list[tuple[Trajectory, GradeResult]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                record = InferenceContractRecord.model_validate_json(stripped)
            except (ValidationError, ValueError) as exc:
                raise InferenceContractError(f"{path}:{line_no}: {exc}") from exc
            pairs.append(record_to_contract_pair(record))
    return pairs


def _is_inference_contract_file(path: Path) -> bool:
    """Return True when the first non-empty line declares ``inference-contract/v1``."""
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return False
            return isinstance(parsed, dict) and parsed.get("schema_version") == SCHEMA_VERSION
    return False


def load_inference_dir(directory: Path) -> list[tuple[Trajectory, GradeResult]]:
    """Load all ``inference-contract/v1`` ``*.jsonl`` files in ``directory``.

    Files whose first non-empty line is not a JSON object with
    ``schema_version == "inference-contract/v1"`` (and empty files) are skipped.
    Matching files are validated line-by-line by :func:`load_inference_jsonl`.
    """
    if not directory.is_dir():
        raise NotADirectoryError(f"{directory} is not a directory")
    pairs: list[tuple[Trajectory, GradeResult]] = []
    for path in sorted(directory.glob("*.jsonl")):
        if not path.is_file() or not _is_inference_contract_file(path):
            continue
        pairs.extend(load_inference_jsonl(path))
    return pairs
