# Run comparison: `ollama-qwen2.5-7b` -> `ollama-llama3.1-8b`

Baseline (A): `ollama-qwen2.5-7b` (agent `llm-qwen2.5:7b`). Candidate (B): `ollama-llama3.1-8b` (agent `llm-llama3.1:8b`). Tasks compared: 36.

Run B is 17.8 points lower in success rate (95% interval [-28.9, -8.9] points, paired bootstrap over tasks). The interval excludes zero, so the change is unlikely to be noise at this sample size. Majority-vote flips: 7 pass to fail, 0 fail to pass (exact McNemar p = 0.0156).

## Metric deltas (B minus A)

| Metric | A | B | Delta [95% interval] | Significant |
| --- | --- | --- | --- | --- |
| success_rate | 21.7% | 3.9% | -17.78 pts [-28.89, -8.89] | yes |
| score | 32.5% | 10.2% | -22.32 pts [-31.30, -13.64] | yes |
| steps_per_task | 4.97 | 2.53 | -2.44 [-3.38, -1.61] | yes |
| cost_usd_per_trial | $0.0000 | $0.0000 | +0.00 [+0.00, +0.00] | no |
| latency_ms | 32008.53 | 21482.72 | -10525.82 [-18311.29, -2602.79] | yes |
| tool_error_rate | 31.1% | 42.5% | +11.42 pts [+5.19, +17.71] | yes |
| cost_per_success_usd | $0.0000 | $0.0000 | +0.00 | n/a |

## Pass to fail (regressions): 7

| Task | Category | A passed | B passed |
| --- | --- | --- | --- |
| da-08-outliers | data_analysis | 4/5 | 0/5 |
| da-09-sqlite-top-customer | data_analysis | 3/5 | 1/5 |
| fm-02-merge-sorted | file_manipulation | 3/5 | 1/5 |
| fm-04-https-rewrite | file_manipulation | 4/5 | 0/5 |
| fm-07-csv-reorder | file_manipulation | 4/5 | 0/5 |
| mt-01-fix-failing-test | multi_tool | 5/5 | 0/5 |
| mt-07-run-then-summarise | multi_tool | 3/5 | 0/5 |

## Fail to pass (fixes): 0

None.

## Pass rate changed without a flip: 10

| Task | Category | A passed | B passed |
| --- | --- | --- | --- |
| da-01-revenue-total | data_analysis | 1/5 | 0/5 |
| da-02-team-means | data_analysis | 1/5 | 0/5 |
| da-04-latency-stats | data_analysis | 0/5 | 2/5 |
| da-11-moving-average | data_analysis | 1/5 | 0/5 |
| fm-03-ini-to-json | file_manipulation | 0/5 | 1/5 |
| fm-10-checksum-manifest | file_manipulation | 1/5 | 0/5 |
| fm-11-normalise-line-endings | file_manipulation | 2/5 | 0/5 |
| fm-12-fill-template | file_manipulation | 2/5 | 0/5 |
| mt-02-implement-slugify | multi_tool | 1/5 | 0/5 |
| mt-06-rename-function | multi_tool | 2/5 | 0/5 |
