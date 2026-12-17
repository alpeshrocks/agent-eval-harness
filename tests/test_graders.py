from pathlib import Path
from typing import Any

import pytest

from agent_evals import GradeResult, GraderSpec, PreparedTask, Task, Trajectory
from agent_evals.graders import grade
from agent_evals.graders.match import similarity
from agent_evals.graders.rubric import (
    JUDGE_PROMPT_VERSION,
    JUDGE_SYSTEM_PROMPT,
    JudgeRequest,
    JudgeVerdict,
    KeywordJudge,
    normalise_score,
    render_user_prompt,
)

HOOKS = """
from agent_evals import GradeResult

def passes(task, trajectory, config):
    return GradeResult(passed=trajectory.final_output == config["want"], score=0.9, metrics={"extra": 2.0})

def returns_bool(task, trajectory, config):
    return (task.workdir / "made.txt").exists()

def returns_dict(task, trajectory, config):
    return {"passed": True, "score": 0.5, "metrics": {"m": 1.0}}

async def is_async(task, trajectory, config):
    return GradeResult(passed=True, score=1.0)

def explodes(task, trajectory, config):
    raise RuntimeError("kaboom")

def returns_nonsense(task, trajectory, config):
    return 42
"""


def prepare(tmp_path: Path, grader_type: str, config: dict[str, Any]) -> PreparedTask:
    task = Task(
        id="t",
        category="c",
        instruction="Summarise the incident.",
        grader=GraderSpec.model_validate({"type": grader_type, "config": config}),
    )
    return PreparedTask(spec=task, workdir=tmp_path, trial=0, seed=0)


def traj(output: str = "") -> Trajectory:
    return Trajectory(task_id="t", agent="a", final_output=output)


@pytest.fixture
def hooks(tmp_path: Path) -> Path:
    (tmp_path / "hooks.py").write_text(HOOKS, encoding="utf-8")
    return tmp_path


async def test_custom_hook_from_a_file_next_to_the_suite(hooks: Path) -> None:
    task = prepare(hooks, "programmatic", {"check": "hooks.py:passes", "want": "yes"})
    good = await grade(task, traj("yes"), base_dirs=(hooks,))
    assert good.passed
    assert good.score == 0.9
    assert good.metrics == {"extra": 2.0}
    bad = await grade(task, traj("no"), base_dirs=(hooks,))
    assert not bad.passed


async def test_custom_hook_return_values_are_coerced(hooks: Path) -> None:
    as_bool = prepare(hooks, "programmatic", {"check": "hooks.py:returns_bool"})
    assert not (await grade(as_bool, traj(), base_dirs=(hooks,))).passed
    (hooks / "made.txt").write_text("x", encoding="utf-8")
    result = await grade(as_bool, traj(), base_dirs=(hooks,))
    assert result.passed
    assert result.score == 1.0
    as_dict = prepare(hooks, "programmatic", {"check": "hooks.py:returns_dict"})
    assert (await grade(as_dict, traj(), base_dirs=(hooks,))).metrics == {"m": 1.0}
    as_async = prepare(hooks, "programmatic", {"check": "hooks.py:is_async"})
    assert (await grade(as_async, traj(), base_dirs=(hooks,))).passed


async def test_a_broken_grader_fails_the_trial_and_records_why(hooks: Path) -> None:
    for name, message in (
        ("explodes", "RuntimeError: kaboom"),
        ("returns_nonsense", "check returned int"),
        ("missing", "has no attribute"),
    ):
        task = prepare(hooks, "programmatic", {"check": f"hooks.py:{name}"})
        result = await grade(task, traj(), base_dirs=(hooks,))
        assert not result.passed
        assert message in result.details["grader_error"]
    empty = prepare(hooks, "programmatic", {})
    assert "no check configured" in (await grade(empty, traj())).details["grader_error"]


async def test_hook_and_builtin_checks_must_both_pass(hooks: Path) -> None:
    config = {
        "check": "hooks.py:passes",
        "want": "yes",
        "checks": [{"file_exists": "made.txt"}, {"file_exists": "hooks.py"}],
    }
    task = prepare(hooks, "programmatic", config)
    result = await grade(task, traj("yes"), base_dirs=(hooks,))
    assert not result.passed
    assert result.score == pytest.approx((0.9 + 0.5) / 2)
    assert [c["passed"] for c in result.details["checks"]] == [False, True]


async def test_builtin_checks_score_is_the_fraction_passed(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    config = {
        "checks": [
            {"file_exists": "a.txt"},
            {"file_exists": "b.txt"},
            {"contains": "a", "path": "a.txt"},
        ]
    }
    result = await grade(prepare(tmp_path, "programmatic", config), traj())
    assert not result.passed
    assert result.score == pytest.approx(2 / 3)
    as_list_under_check = prepare(tmp_path, "programmatic", {"check": [{"file_exists": "a.txt"}]})
    assert (await grade(as_list_under_check, traj())).passed


@pytest.mark.parametrize(
    ("config", "output", "passed"),
    [
        ({"expected": "42"}, " 42\n", True),
        ({"expected": "42"}, "forty-two", False),
        ({"expected": "Paris"}, "paris", False),
        ({"expected": "Paris", "case_sensitive": False}, "paris", True),
        ({"expected": "Paris", "ignore_case": True}, "PARIS", True),
        ({"expected": ["42", "forty-two"]}, "forty-two", True),
        ({"target": "42"}, "42", True),
        ({"answer": "42", "mode": "contains"}, "It is 42.", True),
        ({"expected": "42", "mode": "contains"}, "It is 41.", False),
        ({"expected": r"^\d{4}-\d{2}-\d{2}$", "mode": "regex"}, "2026-12-16", True),
        ({"expected": r"^\d{4}$", "mode": "regex"}, "20261", False),
        ({"expected": "the quick brown fox", "mode": "fuzzy"}, "The quick  brown fax", True),
        ({"expected": "the quick brown fox", "mode": "fuzzy"}, "something else entirely", False),
        ({"expected": "abcdef", "mode": "fuzzy", "threshold": 0.99}, "abcdeg", False),
        ({"expected": "abcdef", "threshold": 0.5}, "abcxyz", True),
    ],
)
async def test_match_grader(tmp_path: Path, config: dict, output: str, passed: bool) -> None:
    result = await grade(prepare(tmp_path, "match", config), traj(output))
    assert result.passed is passed
    assert 0.0 <= result.score <= 1.0


async def test_match_grader_can_read_a_file(tmp_path: Path) -> None:
    (tmp_path / "answer.txt").write_text("42\n", encoding="utf-8")
    assert (
        await grade(prepare(tmp_path, "match", {"expected": "42", "path": "answer.txt"}), traj())
    ).passed
    missing = await grade(prepare(tmp_path, "match", {"expected": "42", "path": "no.txt"}), traj())
    assert not missing.passed
    bad = await grade(prepare(tmp_path, "match", {"mode": "exact"}), traj("x"))
    assert "needs config.expected" in bad.details["grader_error"]


def test_similarity_bounds() -> None:
    assert similarity("abc", "abc") == 1.0
    assert similarity("abc", "xyz") == 0.0
    assert 0.0 < similarity("kitten", "sitting") < 1.0


RUBRIC = """- Names the root cause as "connection pool exhaustion"
- Gives a concrete remediation step
- States the customer impact"""


async def test_rubric_grader_with_the_offline_judge(tmp_path: Path) -> None:
    task = prepare(
        tmp_path, "rubric", {"rubric": RUBRIC, "judge_model": "x", "pass_threshold": 0.75}
    )
    good = await grade(
        task,
        traj(
            "Root cause: connection pool exhaustion. Remediation: a concrete step is to raise the "
            "pool size. Customer impact: checkout failed for 12 minutes."
        ),
        judge=KeywordJudge(),
    )
    assert good.passed
    assert good.score == 1.0
    assert good.metrics == {"judge_score": 1.0}
    assert good.details["judge"]["prompt_version"] == JUDGE_PROMPT_VERSION
    weak = await grade(task, traj("We restarted the service."), judge=KeywordJudge())
    assert not weak.passed
    assert not (await grade(task, traj(""), judge=KeywordJudge())).passed


async def test_rubric_grader_without_a_judge_explains_itself(tmp_path: Path) -> None:
    task = prepare(tmp_path, "rubric", {"rubric": RUBRIC})
    result = await grade(task, traj("anything"))
    assert not result.passed
    assert "--judge keyword" in result.details["grader_error"]


async def test_rubric_grader_uses_the_injected_judge_and_threshold(tmp_path: Path) -> None:
    seen: list[JudgeRequest] = []

    class Fixed:
        async def judge(self, request: JudgeRequest) -> JudgeVerdict:
            seen.append(request)
            return JudgeVerdict(score=normalise_score(3), raw_score=3, reasoning="half")

    (tmp_path / "report.md").write_text("# Report", encoding="utf-8")
    config = {
        "rubric": RUBRIC,
        "judge_model": "claude-sonnet-5-5",
        "pass_threshold": 0.5,
        "include_files": ["report.md", "absent.md", "../escape"],
    }
    result = await grade(prepare(tmp_path, "rubric", config), traj("out"), judge=Fixed())
    assert result.passed
    assert result.score == 0.5
    assert seen[0].model == "claude-sonnet-5-5"
    assert seen[0].files == {"report.md": "# Report", "absent.md": "(missing)"}
    strict = {**config, "pass_threshold": 0.75}
    assert not (await grade(prepare(tmp_path, "rubric", strict), traj("out"), judge=Fixed())).passed


def test_judge_prompt_is_fixed_and_versioned() -> None:
    import hashlib

    # Editing the prompt without bumping JUDGE_PROMPT_VERSION must fail this test.
    digest = hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode()).hexdigest()[:16]
    assert (JUDGE_PROMPT_VERSION, digest) == ("rubric-judge-v1", PROMPT_DIGEST)
    rendered = render_user_prompt(
        JudgeRequest(instruction="Do X", rubric="- did X", output="", files={"a.txt": "body"})
    )
    assert "<task>\nDo X\n</task>" in rendered
    assert "(the agent produced no final answer)" in rendered
    assert '<file path="a.txt">\nbody\n</file>' in rendered


def test_normalise_score_range() -> None:
    assert [normalise_score(i) for i in range(1, 6)] == [0.0, 0.25, 0.5, 0.75, 1.0]
    from agent_evals.graders.rubric import JudgeError

    with pytest.raises(JudgeError):
        normalise_score(6)


async def test_grade_clamps_scores_and_fills_a_passing_score(hooks: Path) -> None:
    (hooks / "more.py").write_text(
        "from agent_evals import GradeResult\n"
        "def big(t, tr, c):\n    return GradeResult(passed=True, score=7.0)\n"
        "def unset(t, tr, c):\n    return GradeResult(passed=True)\n",
        encoding="utf-8",
    )
    big = await grade(
        prepare(hooks, "programmatic", {"check": "more.py:big"}), traj(), base_dirs=(hooks,)
    )
    assert big.score == 1.0
    unset = await grade(
        prepare(hooks, "programmatic", {"check": "more.py:unset"}), traj(), base_dirs=(hooks,)
    )
    assert unset == GradeResult(passed=True, score=1.0)


PROMPT_DIGEST = "7d6eb95931793fba"
