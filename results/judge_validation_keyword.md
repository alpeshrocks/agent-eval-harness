# Judge validation

- Judge: `keyword-judge` (model `keyword-judge`, prompt `rubric-judge-v1`)
- Samples: 24; pass threshold: 0.75
- Cohen's kappa: 0.583 (moderate agreement)
- Raw agreement: 79.2%

| | Judge pass | Judge fail |
| --- | --- | --- |
| Human pass | 9 | 2 |
| Human fail | 3 | 10 |

## Disagreements: 5

| Sample | Human | Judge | Judge score | Note |
| --- | --- | --- | --- | --- |
| incident-2 | pass | fail | 0.00 | correct but paraphrased throughout |
| incident-4 | fail | pass | 1.00 | keywords only, no content |
| incident-5 | fail | pass | 0.75 | names the wrong root cause |
| review-6 | fail | pass | 1.00 | mentions every term but denies each problem |
| sales-6 | pass | fail | 0.00 | correct but paraphrased throughout |
