# Judge validation sample

`labels.jsonl` holds 24 synthetic answers to four rubric-graded tasks (six answers each), each
labelled pass or fail by hand against its rubric. The answers were written for this repository;
they contain no real incident, customer or sales data.

The sample is deliberately adversarial for a lexical judge: it includes correct answers that
paraphrase every rubric term, answers that repeat the rubric's keywords without content, and an
answer that mentions each term only to deny it.

```bash
uv run evals judge-validate --labels fixtures/judge_validation/labels.jsonl --judge keyword
```
