"""Judge validation: agreement between a rubric judge and hand-labelled verdicts.

A rubric score is only as trustworthy as the judge that produced it. This
module replays a labelled sample through a judge and reports Cohen's kappa,
which corrects raw agreement for the agreement expected by chance.
"""

import json
from pathlib import Path

from pydantic import BaseModel, Field

from agent_evals.graders.rubric import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_PASS_THRESHOLD,
    JUDGE_PROMPT_VERSION,
    Judge,
    JudgeRequest,
)
from agent_evals.stats import cohen_kappa


class LabelledSample(BaseModel):
    id: str
    instruction: str
    rubric: str
    output: str
    human_pass: bool
    note: str = ""


class Disagreement(BaseModel):
    id: str
    human_pass: bool
    judge_pass: bool
    judge_score: float
    note: str = ""


class JudgeValidation(BaseModel):
    samples: int
    kappa: float
    agreement: float
    true_positive: int  # human pass, judge pass
    false_positive: int  # human fail, judge pass
    false_negative: int  # human pass, judge fail
    true_negative: int  # human fail, judge fail
    judge: str
    judge_model: str
    prompt_version: str = JUDGE_PROMPT_VERSION
    pass_threshold: float
    disagreements: list[Disagreement] = Field(default_factory=list)


def load_labels(path: Path) -> list[LabelledSample]:
    """Read a JSON Lines file of labelled samples; blank lines are ignored."""
    samples: list[LabelledSample] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            samples.append(LabelledSample.model_validate(json.loads(line)))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid labelled sample: {exc}") from exc
    if not samples:
        raise ValueError(f"{path} holds no labelled samples")
    return samples


async def validate_judge(
    samples: list[LabelledSample],
    judge: Judge,
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> JudgeValidation:
    human: list[bool] = []
    machine: list[bool] = []
    disagreements: list[Disagreement] = []
    answered_by = judge_model
    for sample in samples:
        verdict = await judge.judge(
            JudgeRequest(
                instruction=sample.instruction,
                rubric=sample.rubric,
                output=sample.output,
                model=judge_model,
            )
        )
        judged = verdict.score >= pass_threshold
        answered_by = verdict.model or answered_by  # what actually answered, not what was asked
        human.append(sample.human_pass)
        machine.append(judged)
        if judged != sample.human_pass:
            disagreements.append(
                Disagreement(
                    id=sample.id,
                    human_pass=sample.human_pass,
                    judge_pass=judged,
                    judge_score=verdict.score,
                    note=sample.note,
                )
            )
    pairs = list(zip(human, machine, strict=True))
    return JudgeValidation(
        samples=len(samples),
        kappa=cohen_kappa(human, machine),
        agreement=sum(1 for h, m in pairs if h == m) / len(pairs),
        true_positive=sum(1 for h, m in pairs if h and m),
        false_positive=sum(1 for h, m in pairs if not h and m),
        false_negative=sum(1 for h, m in pairs if h and not m),
        true_negative=sum(1 for h, m in pairs if not h and not m),
        judge=str(getattr(judge, "name", type(judge).__name__)),
        judge_model=answered_by,
        pass_threshold=pass_threshold,
        disagreements=disagreements,
    )


def interpret_kappa(kappa: float) -> str:
    """Landis and Koch (1977) bands, the usual shorthand for reading kappa."""
    if kappa < 0.0:
        return "poor (worse than chance)"
    for bound, label in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if kappa <= bound:
            return label
    return "almost perfect"


def render_validation(result: JudgeValidation) -> str:
    lines = [
        "# Judge validation",
        "",
        f"- Judge: `{result.judge}` (model `{result.judge_model}`, "
        f"prompt `{result.prompt_version}`)",
        f"- Samples: {result.samples}; pass threshold: {result.pass_threshold:g}",
        f"- Cohen's kappa: {result.kappa:.3f} ({interpret_kappa(result.kappa)} agreement)",
        f"- Raw agreement: {result.agreement * 100:.1f}%",
        "",
        "| | Judge pass | Judge fail |",
        "| --- | --- | --- |",
        f"| Human pass | {result.true_positive} | {result.false_negative} |",
        f"| Human fail | {result.false_positive} | {result.true_negative} |",
        "",
        f"## Disagreements: {len(result.disagreements)}",
        "",
    ]
    if result.disagreements:
        lines += [
            "| Sample | Human | Judge | Judge score | Note |",
            "| --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {d.id} | {'pass' if d.human_pass else 'fail'} | "
            f"{'pass' if d.judge_pass else 'fail'} | {d.judge_score:.2f} | {d.note} |"
            for d in result.disagreements
        ]
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"
