"""Tests for the standalone inference-contract/v1 loader and OpenAICompatAgent."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent_evals.agents.openai_compat import OpenAICompatAgent
from agent_evals.loaders.inference_systems import (
    InferenceContractError,
    InferenceContractRecord,
    load_inference_dir,
    load_inference_jsonl,
)
from agent_evals.types import Agent, Budget, GraderSpec, PreparedTask, Task


def _make_record(
    repo: str,
    run_id: str,
    *,
    method: str = "baseline",
    weight_bits: float = 4.0,
    kv_bits: float = 16.0,
    backend: str = "pytorch",
    quality: dict[str, Any] | None = None,
    latency: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "inference-contract/v1",
        "run_id": run_id,
        "repo": repo,
        "timestamp_utc": "2026-12-25T18:00:00+00:00",
        "hardware": {
            "device": "simulated",
            "chip_or_gpu": "Apple M3",
            "memory_gb": 16.0,
            "theoretical_bw_gbps": 100.0,
            "load_avg_1m": 1.25,
            "is_simulated": True,
        },
        "model": {
            "name": "tiny-demo-lm",
            "params_m": 12.5,
            "weight_bits": weight_bits,
            "kv_bits": kv_bits,
            "backend": backend,
        },
        "config": {
            "method": method,
            "calibration_source": "synthetic",
            "context_len": 2048,
            "batch_size": 1,
            "seed": 42,
            "extra": {"note": "synthetic test row"},
        },
        "quality": quality,
        "latency": latency,
        "memory": memory,
    }


def _three_repo_records() -> list[dict[str, Any]]:
    return [
        _make_record(
            "llm-quantization-lab",
            "quant-001",
            method="rtn_group64",
            weight_bits=4.0,
            kv_bits=16.0,
            quality={
                "suite": "cliff-suite/v1",
                "metric": "tool_arg_exact_rate",
                "value": 0.75,
                "ci_low": 0.62,
                "ci_high": 0.86,
                "n": 48,
                "perplexity": 18.4,
                "json_valid_rate": 0.92,
                "tool_arg_exact_rate": 0.75,
                "needle_recall": 0.88,
            },
            memory={"weights_mb": 6.5},
        ),
        _make_record(
            "llm-inference-benchmark",
            "bench-001",
            method="continuous_batching",
            weight_bits=16.0,
            kv_bits=16.0,
            backend="fake",
            latency={
                "ttft_ms_p50": 42.5,
                "ttft_ms_p95": 88.0,
                "tpot_ms_p50": 11.2,
                "tpot_ms_p95": 19.7,
                "prefill_tok_s": 512.0,
                "decode_tok_s": 89.3,
                "goodput_rps": 4.2,
            },
            memory={
                "peak_ram_mb": 1024.0,
                "weights_mb": 25.0,
                "achieved_bw_gbps": 62.5,
                "bw_utilization_pct": 62.5,
            },
        ),
        _make_record(
            "llm-kv-cache-compression",
            "kv-001",
            method="int4_kv_per_group",
            weight_bits=16.0,
            kv_bits=4.0,
            quality={
                "suite": "needle/v1",
                "metric": "needle_recall",
                "value": 0.4,
                "ci_low": None,
                "ci_high": None,
                "n": 20,
                "needle_recall": 0.4,
            },
            memory={"kv_bytes_per_token": 128.0, "peak_ram_mb": 256.0},
        ),
    ]


def test_round_trip_three_repos_into_contract_v1(tmp_path: Path) -> None:
    path = tmp_path / "all_repos.jsonl"
    raw_rows = _three_repo_records()
    path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n\n", encoding="utf-8")

    pairs = load_inference_jsonl(path)
    assert len(pairs) == 3

    # Quantization record
    quant_traj, quant_grade = pairs[0]
    assert quant_traj.agent == "llm-quantization-lab"
    assert quant_traj.model == "tiny-demo-lm"
    assert quant_traj.stop_reason == "completed"
    assert quant_traj.metadata["schema_version"] == "inference-contract/v1"
    assert quant_traj.metadata["run_id"] == "quant-001"
    assert quant_traj.metadata["timestamp_utc"] == "2026-12-25T18:00:00+00:00"
    assert quant_traj.metadata["hardware"]["chip_or_gpu"] == "Apple M3"
    assert quant_traj.metadata["model"]["weight_bits"] == 4.0
    assert quant_traj.metadata["config"]["method"] == "rtn_group64"
    assert quant_grade.passed is True
    assert quant_grade.score == pytest.approx(0.75)
    assert quant_grade.metrics["perplexity"] == pytest.approx(18.4)
    assert quant_grade.metrics["json_valid_rate"] == pytest.approx(0.92)
    assert quant_grade.metrics["tool_arg_exact_rate"] == pytest.approx(0.75)
    assert quant_grade.metrics["needle_recall"] == pytest.approx(0.88)
    assert quant_grade.metrics["weights_mb"] == pytest.approx(6.5)
    assert quant_grade.details["quality_suite"] == "cliff-suite/v1"
    assert quant_grade.details["is_simulated"] is True

    # Inference benchmark record
    bench_traj, bench_grade = pairs[1]
    assert bench_traj.agent == "llm-inference-benchmark"
    assert bench_grade.passed is True
    assert bench_grade.score == 1.0
    for key, expected in {
        "ttft_ms_p50": 42.5,
        "ttft_ms_p95": 88.0,
        "tpot_ms_p50": 11.2,
        "tpot_ms_p95": 19.7,
        "prefill_tok_s": 512.0,
        "decode_tok_s": 89.3,
        "goodput_rps": 4.2,
        "peak_ram_mb": 1024.0,
        "weights_mb": 25.0,
        "achieved_bw_gbps": 62.5,
        "bw_utilization_pct": 62.5,
    }.items():
        assert bench_grade.metrics[key] == pytest.approx(expected)

    # KV cache compression record
    kv_traj, kv_grade = pairs[2]
    assert kv_traj.agent == "llm-kv-cache-compression"
    assert kv_grade.passed is False
    assert kv_grade.score == pytest.approx(0.4)
    assert kv_grade.metrics["needle_recall"] == pytest.approx(0.4)
    assert kv_grade.metrics["kv_bytes_per_token"] == pytest.approx(128.0)
    assert kv_grade.metrics["peak_ram_mb"] == pytest.approx(256.0)
    assert "ttft_ms_p50" not in kv_grade.metrics


def test_loss_metric_does_not_clamp_to_raw_value(tmp_path: Path) -> None:
    record = _make_record(
        "llm-quantization-lab",
        "quant-mse",
        quality={
            "suite": "synthetic-outlier-mse/v1",
            "metric": "output_mse",
            "value": 0.42,
            "n": 64,
        },
    )
    path = tmp_path / "mse.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    [(_, grade)] = load_inference_jsonl(path)
    assert grade.passed is True
    assert grade.score == 1.0
    assert grade.metrics["output_mse"] == pytest.approx(0.42)


def test_load_inference_jsonl_rejects_bad_schema_and_malformed_json(tmp_path: Path) -> None:
    bad_schema = _make_record("llm-quantization-lab", "r1")
    bad_schema["schema_version"] = "inference-contract/v2"
    p1 = tmp_path / "bad_version.jsonl"
    p1.write_text(json.dumps(bad_schema) + "\n", encoding="utf-8")
    with pytest.raises(InferenceContractError, match=r"bad_version\.jsonl:1"):
        load_inference_jsonl(p1)

    p2 = tmp_path / "missing_version.jsonl"
    missing = _make_record("llm-quantization-lab", "r2")
    del missing["schema_version"]
    p2.write_text(json.dumps(missing) + "\n", encoding="utf-8")
    with pytest.raises(InferenceContractError, match=r"missing_version\.jsonl:1"):
        load_inference_jsonl(p2)

    p3 = tmp_path / "malformed.jsonl"
    p3.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(InferenceContractError, match=r"malformed\.jsonl:1"):
        load_inference_jsonl(p3)


def test_load_inference_dir_skips_unrelated_jsonl_and_validates_matching(tmp_path: Path) -> None:
    (tmp_path / "01_contract.jsonl").write_text(
        json.dumps(_three_repo_records()[0]) + "\n", encoding="utf-8"
    )
    (tmp_path / "02_other.jsonl").write_text('{"task_id": "humaneval/0"}\n', encoding="utf-8")
    (tmp_path / "03_broken_text.jsonl").write_text("not json at all\n", encoding="utf-8")
    (tmp_path / "04_empty.jsonl").write_text("\n  \n", encoding="utf-8")
    (tmp_path / "05_contract.jsonl").write_text(
        json.dumps(_three_repo_records()[1]) + "\n", encoding="utf-8"
    )

    pairs = load_inference_dir(tmp_path)
    assert [traj.agent for traj, _ in pairs] == [
        "llm-quantization-lab",
        "llm-inference-benchmark",
    ]

    with pytest.raises(NotADirectoryError):
        load_inference_dir(tmp_path / "01_contract.jsonl")

    # Matching file with a corrupted second line must raise strictly.
    bad = tmp_path / "06_partial_bad.jsonl"
    bad.write_text(
        json.dumps(_three_repo_records()[2]) + "\n" + '{"schema_version": "wrong"}\n',
        encoding="utf-8",
    )
    with pytest.raises(InferenceContractError, match=r"06_partial_bad\.jsonl:2"):
        load_inference_dir(tmp_path)


def test_record_model_validates_timestamp() -> None:
    raw = _make_record("llm-inference-benchmark", "r-ts")
    raw["timestamp_utc"] = "2026-12-25T18:00:00"
    with pytest.raises(ValueError, match="timezone offset"):
        InferenceContractRecord.model_validate(raw)


def _prepared_task(tmp_path: Path) -> PreparedTask:
    task = Task(
        id="bridge-echo",
        category="inference",
        instruction="Reply with pong.",
        grader=GraderSpec(type="match", config={"expected": "pong"}),
        budget=Budget(max_steps=4, max_seconds=10.0),
    )
    return PreparedTask(spec=task, workdir=tmp_path, trial=0, seed=7)


async def test_openai_compat_agent_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "qwen2.5-coder:7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "pong"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 24,
                    "completion_tokens": 6,
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            },
        )

    agent = OpenAICompatAgent(
        "qwen2.5-coder:7b",
        base_url="http://localhost:8080/v1/",
        system_prompt="Be concise.",
        max_tokens=32,
        temperature=0.0,
        transport=httpx.MockTransport(handler),
    )
    assert isinstance(agent, Agent)

    trajectory = await agent.run(_prepared_task(tmp_path))
    assert trajectory.stop_reason == "completed"
    assert trajectory.final_output == "pong"
    assert trajectory.model == "qwen2.5-coder:7b"
    assert trajectory.usage.input_tokens == 20
    assert trajectory.usage.cache_read_tokens == 4
    assert trajectory.usage.output_tokens == 6
    assert trajectory.metadata["tokens_used"] == 30

    model_events = [e for e in trajectory.events if e.kind == "model_call"]
    assert len(model_events) == 1
    assert model_events[0].model == "qwen2.5-coder:7b"
    assert model_events[0].latency_ms >= 0.0
    assert model_events[0].usage is not None
    assert model_events[0].usage.input_tokens == 20
    assert model_events[0].usage.output_tokens == 6

    msg_events = [e for e in trajectory.events if e.kind == "message"]
    assert len(msg_events) == 1
    assert msg_events[0].content == "pong"

    assert len(captured) == 1
    assert str(captured[0].url) == "http://localhost:8080/v1/chat/completions"
    assert "authorization" not in captured[0].headers
    body = json.loads(captured[0].content)
    assert body["model"] == "qwen2.5-coder:7b"
    assert body["max_tokens"] == 32
    assert body["temperature"] == 0.0
    assert body["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Reply with pong."},
    ]


async def test_openai_compat_agent_http_500_and_connect_error(tmp_path: Path) -> None:
    def fail_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal failure")

    agent_500 = OpenAICompatAgent(
        "local-model",
        base_url="http://localhost:8080/v1",
        api_key="sk-test",
        transport=httpx.MockTransport(fail_500),
    )
    traj_500 = await agent_500.run(_prepared_task(tmp_path))
    assert traj_500.stop_reason == "error"
    assert traj_500.final_output == ""
    err_500 = [e for e in traj_500.events if e.kind == "error"]
    assert len(err_500) == 1
    assert "HTTP 500" in (err_500[0].content or "")
    assert err_500[0].latency_ms >= 0.0

    def fail_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    agent_conn = OpenAICompatAgent(
        "local-model",
        base_url="http://localhost:8080/v1",
        transport=httpx.MockTransport(fail_connect),
    )
    traj_conn = await agent_conn.run(_prepared_task(tmp_path))
    assert traj_conn.stop_reason == "error"
    err_conn = [e for e in traj_conn.events if e.kind == "error"]
    assert len(err_conn) == 1
    assert "cannot reach" in (err_conn[0].content or "")


async def test_openai_compat_agent_timeout_and_bad_payload(tmp_path: Path) -> None:
    def fail_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    agent_timeout = OpenAICompatAgent(
        "local-model",
        transport=httpx.MockTransport(fail_timeout),
    )
    traj_timeout = await agent_timeout.run(_prepared_task(tmp_path))
    assert traj_timeout.stop_reason == "timeout"
    assert any(e.kind == "error" for e in traj_timeout.events)

    def bad_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    agent_bad = OpenAICompatAgent("local-model", transport=httpx.MockTransport(bad_json))
    traj_bad = await agent_bad.run(_prepared_task(tmp_path))
    assert traj_bad.stop_reason == "error"
    assert any(e.kind == "error" and "not JSON" in (e.content or "") for e in traj_bad.events)


def test_frozen_types_file_is_unmodified() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        ["git", "diff", "src/agent_evals/types.py"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == ""
