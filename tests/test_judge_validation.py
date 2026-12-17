import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_evals.cli import app
from agent_evals.graders.rubric import JudgeRequest, JudgeVerdict, KeywordJudge, normalise_score
from agent_evals.judge_validation import (
    LabelledSample,
    interpret_kappa,
    load_labels,
    render_validation,
    validate_judge,
)

LABELS = Path(__file__).resolve().parents[1] / "fixtures" / "judge_validation" / "labels.jsonl"
runner = CliRunner()


class ScriptedJudge:
    """Passes exactly the samples whose output contains the word GOOD."""

    name = "scripted"

    async def judge(self, request: JudgeRequest) -> JudgeVerdict:
        raw = 5 if "GOOD" in request.output else 1
        return JudgeVerdict(score=normalise_score(raw), raw_score=raw, model=request.model)


def sample(index: int, output: str, human_pass: bool) -> LabelledSample:
    return LabelledSample(
        id=f"s{index}", instruction="i", rubric="- r", output=output, human_pass=human_pass
    )


async def test_kappa_and_confusion_matrix_from_known_verdicts() -> None:
    samples = (
        [sample(i, "GOOD", True) for i in range(20)]
        + [sample(20 + i, "GOOD", False) for i in range(5)]
        + [sample(25 + i, "bad", True) for i in range(10)]
        + [sample(35 + i, "bad", False) for i in range(15)]
    )
    result = await validate_judge(samples, ScriptedJudge(), judge_model="m")
    assert (
        result.true_positive,
        result.false_positive,
        result.false_negative,
        result.true_negative,
    ) == (20, 5, 10, 15)
    assert result.agreement == pytest.approx(0.7)
    assert result.kappa == pytest.approx(0.4)
    assert len(result.disagreements) == 15
    assert (result.judge, result.judge_model, result.samples) == ("scripted", "m", 50)
    text = render_validation(result)
    assert "Cohen's kappa: 0.400 (fair agreement)" in text
    assert "| Human pass | 20 | 10 |" in text


async def test_shipped_sample_is_well_formed_and_scores_as_recorded() -> None:
    samples = load_labels(LABELS)
    assert len(samples) == 24
    assert len({s.id for s in samples}) == 24
    assert 8 <= sum(1 for s in samples if s.human_pass) <= 16
    result = await validate_judge(samples, KeywordJudge())
    # The lexical judge is fooled by keyword stuffing and by paraphrase; kappa must show that.
    assert 0.3 < result.kappa < 0.9
    assert result.judge_model == "keyword-judge"
    disagreeing = {d.id for d in result.disagreements}
    assert {"incident-4", "review-6"} <= disagreeing  # keywords without substance
    assert {"incident-2", "sales-6"} <= disagreeing  # substance without keywords


def test_interpret_kappa_bands() -> None:
    assert interpret_kappa(-0.1).startswith("poor")
    assert [interpret_kappa(k) for k in (0.1, 0.3, 0.5, 0.7, 0.9)] == [
        "slight",
        "fair",
        "moderate",
        "substantial",
        "almost perfect",
    ]


def test_label_files_are_validated(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n")
    with pytest.raises(ValueError, match="no labelled samples"):
        load_labels(empty)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "instruction": "i"}) + "\n")
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        load_labels(bad)


def test_cli_judge_validate(tmp_path: Path) -> None:
    result = runner.invoke(app, ["judge-validate", "--labels", str(LABELS)])
    assert result.exit_code == 0
    assert "Cohen's kappa:" in result.output
    out = tmp_path / "kappa.json"
    result = runner.invoke(
        app, ["judge-validate", "--labels", str(LABELS), "--json", "--out", str(out)]
    )
    assert result.exit_code == 0
    document = json.loads(out.read_text())
    assert document["samples"] == 24
    assert -1.0 <= document["kappa"] <= 1.0
    missing = runner.invoke(app, ["judge-validate", "--labels", str(tmp_path / "none.jsonl")])
    assert missing.exit_code == 2
