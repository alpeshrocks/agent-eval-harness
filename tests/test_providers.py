"""Both providers and the Anthropic judge against fake HTTP transports (no network)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import httpx
import httpx2
import pytest

from agent_evals import Budget, GraderSpec, PreparedTask, Task, run_suite
from agent_evals.agents import LLMAgent
from agent_evals.agents.providers import ProviderError, ToolOutcome
from agent_evals.agents.providers.anthropic import AnthropicProvider
from agent_evals.agents.providers.openai_compat import (
    OpenAICompatProvider,
    parse_tool_call,
    parse_usage,
)
from agent_evals.agents.tools import TOOL_SCHEMAS
from agent_evals.graders.anthropic_judge import AnthropicJudge
from agent_evals.graders.rubric import JUDGE_SYSTEM_PROMPT, JudgeError, JudgeRequest
from agent_evals.store import load_results
from tests.helpers import HELLO, make_suite

MODEL = "claude-haiku-5-5"


def message(
    content: list[dict[str, Any]], stop_reason: str = "end_turn", **usage: int
) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 50, "output_tokens": 20, **usage},
    }


TEXT = {"type": "text", "text": "The file says hello."}
THINKING = {"type": "thinking", "thinking": "", "signature": "sig-abc"}
TOOL_USE = {
    "type": "tool_use",
    "id": "toolu_01",
    "name": "write_file",
    "input": {"path": "out.txt", "content": "hello"},
}


class FakeAnthropic:
    """An httpx2 transport that replays Messages API responses and records requests."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx2.Headers] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        self.headers.append(request.headers)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, tuple):
            status, body = item
            return httpx2.Response(status, json=body)
        return httpx2.Response(200, json=item)

    def client(self) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=anthropic.DefaultAsyncHttpxClient(
                transport=httpx2.MockTransport(self.handler)
            ),
        )


def api_error(kind: str, text: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": text}}


async def test_anthropic_tool_round_trip_follows_the_api_conventions() -> None:
    fake = FakeAnthropic(
        [
            message([THINKING, TOOL_USE], "tool_use", cache_creation_input_tokens=900),
            message([TEXT], "end_turn", cache_read_input_tokens=900),
        ]
    )
    provider = AnthropicProvider(MODEL, client=fake.client(), effort="low")
    conversation = provider.start("SYSTEM", TOOL_SCHEMAS, "Write hello to out.txt.")

    first = await conversation.next_turn()
    assert first.finish == "tool_use"
    assert first.tool_calls[0].id == "toolu_01"
    assert first.tool_calls[0].arguments == {"path": "out.txt", "content": "hello"}
    assert first.usage.cache_write_tokens == 900
    conversation.add_tool_results(
        [ToolOutcome("toolu_01", "write_file", "wrote 5 characters", False)]
    )
    second = await conversation.next_turn()
    assert (second.finish, second.text) == ("end", "The file says hello.")
    assert second.usage.cache_read_tokens == 900
    # 50 input at $0.10, 20 output at $0.50, 900 cache read at $0.01 per million tokens.
    assert second.usage.cost_usd == pytest.approx((50 * 0.10 + 20 * 0.50 + 900 * 0.01) / 1e6)

    request = fake.requests[0]
    assert request["model"] == MODEL
    assert request["system"] == "SYSTEM"
    assert request["thinking"] == {"type": "adaptive"}
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["output_config"] == {"effort": "low"}
    assert request["max_tokens"] == 16_000
    assert [t["name"] for t in request["tools"]] == [
        "read_file",
        "write_file",
        "list_dir",
        "run_python",
    ]
    assert all(
        t["strict"] is True and t["input_schema"]["additionalProperties"] is False
        for t in request["tools"]
    )
    for forbidden in ("temperature", "top_p", "top_k", "tool_choice", "budget_tokens"):
        assert forbidden not in request
    credentials = fake.headers[0].get("x-api-key") or fake.headers[0].get("authorization", "")
    assert "test-key" in credentials
    assert "anthropic-version" in fake.headers[0]

    history = fake.requests[1]["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "user"]
    # Assistant content is echoed unchanged, thinking signature included.
    assert history[1]["content"][0] == THINKING
    assert history[1]["content"][1] == TOOL_USE
    assert history[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_01",
            "content": "wrote 5 characters",
            "is_error": False,
        }
    ]
    assert fake.requests[1]["tools"] == request["tools"]  # stable prefix for the cache


@pytest.mark.parametrize(
    ("stop_reason", "finish"),
    [
        ("refusal", "refusal"),
        ("max_tokens", "max_tokens"),
        ("pause_turn", "pause"),
        ("model_context_window_exceeded", "context_overflow"),
        ("stop_sequence", "end"),
    ],
)
async def test_anthropic_stop_reasons_are_mapped(stop_reason: str, finish: str) -> None:
    fake = FakeAnthropic([message([TEXT], stop_reason)])
    turn = (
        await AnthropicProvider(MODEL, client=fake.client())
        .start("s", TOOL_SCHEMAS, "u")
        .next_turn()
    )
    assert turn.finish == finish


@pytest.mark.parametrize(
    ("response", "fragment", "overflow"),
    [
        (
            (400, api_error("invalid_request_error", "prompt is too long: 250000 tokens > 200000")),
            "bad request",
            True,
        ),
        (
            (400, api_error("invalid_request_error", "tools.0.strict: unsupported")),
            "bad request",
            False,
        ),
        (
            (401, api_error("authentication_error", "invalid x-api-key")),
            "authentication failed",
            False,
        ),
        ((429, api_error("rate_limit_error", "slow down")), "rate limited", False),
        ((529, api_error("overloaded_error", "overloaded")), "API error 529", False),
        (httpx2.ConnectError("refused"), "connection error", False),
    ],
)
async def test_anthropic_failures_become_provider_errors(
    response: Any, fragment: str, overflow: bool
) -> None:
    fake = FakeAnthropic([response])
    conversation = AnthropicProvider(MODEL, client=fake.client()).start("s", TOOL_SCHEMAS, "u")
    with pytest.raises(ProviderError, match=fragment) as raised:
        await conversation.next_turn()
    assert raised.value.context_overflow is overflow


async def test_harness_run_with_the_anthropic_provider_end_to_end(tmp_path: Path) -> None:
    fake = FakeAnthropic([message([TOOL_USE], "tool_use"), message([TEXT])])

    class Rewinding(LLMAgent):
        async def run(self, task: PreparedTask):  # type: ignore[no-untyped-def]
            fake.responses[:] = [message([TOOL_USE], "tool_use"), message([TEXT])]
            return await super().run(task)

    agent = Rewinding(AnthropicProvider(MODEL, client=fake.client()))
    suite = make_suite(tmp_path / "suite", [HELLO])
    summary = await run_suite(
        suite, agent, trials=2, workers=1, out_dir=tmp_path / "runs", run_id="r"
    )
    assert summary.metrics.success_rate.mean == 1.0
    assert summary.model == MODEL
    assert summary.metrics.steps_per_task.mean == 2.0
    assert summary.usage.input_tokens == 200
    expected_cost = 4 * (50 * 0.10 + 20 * 0.50) / 1e6
    assert summary.usage.cost_usd == pytest.approx(expected_cost)
    assert summary.metrics.cost_per_success_usd.mean == pytest.approx(expected_cost / 2)
    assert summary.unpriced_models == []
    assert load_results(tmp_path / "runs" / "r")[0].stop_reason == "completed"


def verdict(score: int, reasoning: str = "ok") -> dict[str, Any]:
    return message([{"type": "text", "text": json.dumps({"reasoning": reasoning, "score": score})}])


async def test_anthropic_judge_request_and_verdict() -> None:
    fake = FakeAnthropic([verdict(4, "criteria met")])
    judge = AnthropicJudge(fake.client())
    result = await judge.judge(
        JudgeRequest(
            instruction="Summarise.", rubric="- concise", output="Short summary.", model=MODEL
        )
    )
    assert (result.raw_score, result.score, result.reasoning) == (4, 0.75, "criteria met")
    assert result.model == MODEL
    assert result.usage.input_tokens == 50
    request = fake.requests[0]
    assert request["model"] == MODEL
    assert request["system"] == [
        {"type": "text", "text": JUDGE_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
    ]
    schema = request["output_config"]["format"]
    assert schema["type"] == "json_schema"
    assert schema["schema"]["properties"]["score"]["enum"] == [1, 2, 3, 4, 5]
    assert "<rubric>\n- concise\n</rubric>" in request["messages"][0]["content"]
    assert len(request["messages"]) == 1  # no assistant prefill
    assert "temperature" not in request


@pytest.mark.parametrize(
    ("response", "fragment"),
    [
        (message([TEXT], "refusal"), "refused"),
        (message([TEXT], "max_tokens"), "cut off"),
        (message([TEXT]), "not the expected JSON"),
        (message([THINKING]), "no text"),
        (verdict(9), "between 1 and 5"),
        ((500, api_error("api_error", "boom")), "judge request failed"),
        ((429, api_error("rate_limit_error", "slow")), "rate limited"),
        (httpx2.ConnectError("refused"), "unreachable"),
    ],
)
async def test_anthropic_judge_failures(response: Any, fragment: str) -> None:
    judge = AnthropicJudge(FakeAnthropic([response]).client())
    with pytest.raises(JudgeError, match=fragment):
        await judge.judge(JudgeRequest(instruction="i", rubric="r", output="o", model=MODEL))


# --- OpenAI-compatible provider -------------------------------------------------------------


def completion(message_: dict[str, Any], finish: str = "stop", **usage: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "model": "qwen2.5-coder:7b",
        "choices": [
            {"index": 0, "message": {"role": "assistant", **message_}, "finish_reason": finish}
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, **usage},
    }


class FakeChat:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item)

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def provider(self, **kwargs: Any) -> OpenAICompatProvider:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return OpenAICompatProvider("qwen2.5-coder:7b", client=client, sleep=self.sleep, **kwargs)

    def body(self, index: int) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


TOOL_CALL = {
    "id": "call_abc",
    "type": "function",
    "function": {
        "name": "write_file",
        "arguments": json.dumps({"path": "out.txt", "content": "hello"}),
    },
}


async def test_openai_compatible_tool_round_trip() -> None:
    fake = FakeChat(
        [
            completion({"content": None, "tool_calls": [TOOL_CALL]}, "tool_calls"),
            completion({"content": "Done."}, prompt_tokens_details={"cached_tokens": 100}),
        ]
    )
    provider = fake.provider(
        base_url="http://localhost:11434/v1/", api_key="sk-local", max_output_tokens=512
    )
    conversation = provider.start("SYSTEM", TOOL_SCHEMAS, "Write hello.")
    first = await conversation.next_turn()
    assert first.finish == "tool_use"
    assert first.tool_calls[0].arguments == {"path": "out.txt", "content": "hello"}
    assert first.model == "qwen2.5-coder:7b"
    conversation.add_tool_results(
        [
            ToolOutcome("call_abc", "write_file", "wrote 5 characters"),
            ToolOutcome("call_x", "read_file", "missing", True),
        ]
    )
    second = await conversation.next_turn()
    assert (second.finish, second.text) == ("end", "Done.")
    assert (
        second.usage.input_tokens,
        second.usage.cache_read_tokens,
        second.usage.output_tokens,
    ) == (20, 100, 30)
    assert second.usage.cost_usd == 0.0  # not in the pricing table

    assert str(fake.requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert fake.requests[0].headers["authorization"] == "Bearer sk-local"
    request = fake.body(0)
    assert request["model"] == "qwen2.5-coder:7b"
    assert request["max_tokens"] == 512
    assert request["messages"] == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "Write hello."},
    ]
    assert request["tools"][0] == {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": TOOL_SCHEMAS[0].description,
            "parameters": TOOL_SCHEMAS[0].input_schema,
        },
    }
    history = fake.body(1)["messages"]
    assert [m["role"] for m in history] == ["system", "user", "assistant", "tool", "tool"]
    assert history[2]["tool_calls"][0]["id"] == "call_abc"
    assert json.loads(history[2]["tool_calls"][0]["function"]["arguments"]) == {
        "path": "out.txt",
        "content": "hello",
    }
    assert history[3] == {
        "role": "tool",
        "tool_call_id": "call_abc",
        "content": "wrote 5 characters",
    }
    assert history[4]["content"] == "ERROR: missing"


async def test_openai_compatible_sends_no_auth_header_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    fake = FakeChat([completion({"content": "hi"})])
    await fake.provider().start("s", TOOL_SCHEMAS, "u").next_turn()
    assert "authorization" not in fake.requests[0].headers
    assert str(fake.requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert "max_tokens" not in fake.body(0)


def test_tool_call_arguments_are_normalised() -> None:
    as_dict = parse_tool_call({"function": {"name": "f", "arguments": {"a": 1}}}, 3)
    assert (as_dict.id, as_dict.arguments, as_dict.parse_error) == ("call_3", {"a": 1}, None)
    broken = parse_tool_call({"id": "x", "function": {"name": "f", "arguments": '{"a": '}}, 0)
    assert broken.arguments == {}
    assert "not valid JSON" in (broken.parse_error or "")
    not_object = parse_tool_call({"id": "x", "function": {"name": "f", "arguments": "[1, 2]"}}, 0)
    assert not_object.parse_error == "arguments are not a JSON object"
    empty = parse_tool_call({"id": "x", "function": {"name": "f", "arguments": ""}}, 0)
    assert (empty.arguments, empty.parse_error) == ({}, None)
    assert parse_usage(None, "m").input_tokens == 0


@pytest.mark.parametrize(
    ("reason", "finish"), [("length", "max_tokens"), ("content_filter", "refusal"), ("stop", "end")]
)
async def test_openai_compatible_finish_reasons(reason: str, finish: str) -> None:
    fake = FakeChat([completion({"content": "x"}, reason)])
    assert (await fake.provider().start("s", TOOL_SCHEMAS, "u").next_turn()).finish == finish


async def test_openai_compatible_retries_transient_failures_with_backoff() -> None:
    fake = FakeChat(
        [
            httpx.Response(503, text="loading model"),
            httpx.ConnectError("refused"),
            completion({"content": "ok"}),
        ]
    )
    turn = await fake.provider().start("s", TOOL_SCHEMAS, "u").next_turn()
    assert turn.text == "ok"
    assert len(fake.requests) == 3
    assert fake.sleeps == [0.5, 1.0]


@pytest.mark.parametrize(
    ("response", "fragment", "overflow"),
    [
        (httpx.Response(503, text="still loading"), "gave up after 3 attempts: HTTP 503", False),
        (httpx.ConnectError("refused"), "gave up after 3 attempts: cannot reach", False),
        (
            httpx.Response(
                400,
                json={"error": {"message": "This model's maximum context length is 8192 tokens"}},
            ),
            "HTTP 400",
            True,
        ),
        (httpx.Response(404, text="model not found"), "HTTP 404", False),
        (httpx.Response(200, text="<html>proxy</html>"), "not JSON", False),
        (httpx.Response(200, json=[1]), "not a JSON object", False),
        (httpx.Response(200, json={"choices": []}), "no choices", False),
    ],
)
async def test_openai_compatible_failures(response: Any, fragment: str, overflow: bool) -> None:
    fake = FakeChat([response])
    with pytest.raises(ProviderError, match=fragment) as raised:
        await fake.provider().start("s", TOOL_SCHEMAS, "u").next_turn()
    assert raised.value.context_overflow is overflow


async def test_harness_run_with_a_local_model_flags_the_missing_price(tmp_path: Path) -> None:
    responses: Callable[[], list[Any]] = lambda: [  # noqa: E731
        completion({"content": None, "tool_calls": [TOOL_CALL]}, "tool_calls"),
        completion({"content": "Done."}),
    ]
    fake = FakeChat(responses())
    task = Task(
        id="hello",
        category="files",
        instruction="Write hello to out.txt.",
        grader=GraderSpec(
            type="programmatic",
            config={"checks": [{"file_equals": "out.txt", "expected": "hello"}]},
        ),
        budget=Budget(max_steps=5),
    )
    suite = make_suite(tmp_path / "suite", [task.model_dump(mode="json")])
    agent = LLMAgent(fake.provider())
    summary = await run_suite(suite, agent, trials=1, out_dir=tmp_path / "runs")
    assert summary.metrics.success_rate.mean == 1.0
    assert summary.usage.cost_usd == 0.0
    assert summary.unpriced_models == ["qwen2.5-coder:7b"]
