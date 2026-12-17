# Run comparison: `noisy-0.1` -> `noisy-0.3`

Baseline (A): `noisy-0.1` (agent `noisy-0.1`). Candidate (B): `noisy-0.3` (agent `noisy-0.3`). Tasks compared: 36.

Run B is 22.8 points lower in success rate (95% interval [-27.2, -18.3] points, paired bootstrap over tasks). The interval excludes zero, so the change is unlikely to be noise at this sample size. Majority-vote flips: 5 pass to fail, 0 fail to pass (exact McNemar p = 0.0625).

## Metric deltas (B minus A)

| Metric | A | B | Delta [95% interval] | Significant |
| --- | --- | --- | --- | --- |
| success_rate | 91.7% | 68.9% | -22.78 pts [-27.24, -18.33] | yes |
| score | 92.5% | 71.6% | -20.85 pts [-25.20, -16.15] | yes |
| steps_per_task | 2.27 | 3.01 | +0.73 [+0.12, +1.46] | yes |
| cost_usd_per_trial | $0.0000 | $0.0000 | +0.00 [+0.00, +0.00] | no |
| latency_ms | 481.87 | 521.55 | +39.68 [-77.12, +175.35] | no |
| tool_error_rate | 0.7% | 3.1% | +2.41 pts [+0.58, +4.30] | yes |
| cost_per_success_usd | $0.0000 | $0.0000 | +0.00 | n/a |

## Pass to fail (regressions): 5

| Task | Category | A passed | B passed |
| --- | --- | --- | --- |
| fm-02-merge-sorted | file_manipulation | 4/5 | 2/5 |
| fm-04-https-rewrite | file_manipulation | 5/5 | 2/5 |
| fm-05-sort-inbox | file_manipulation | 4/5 | 2/5 |
| mt-05-log-triage | multi_tool | 3/5 | 2/5 |
| mt-11-migrate-schema | multi_tool | 4/5 | 2/5 |

## Fail to pass (fixes): 0

None.

## Pass rate changed without a flip: 25

| Task | Category | A passed | B passed |
| --- | --- | --- | --- |
| da-01-revenue-total | data_analysis | 5/5 | 4/5 |
| da-03-top-products | data_analysis | 5/5 | 4/5 |
| da-04-latency-stats | data_analysis | 5/5 | 4/5 |
| da-05-order-status | data_analysis | 5/5 | 4/5 |
| da-06-weekday-counts | data_analysis | 5/5 | 3/5 |
| da-07-join-spend | data_analysis | 5/5 | 3/5 |
| da-08-outliers | data_analysis | 5/5 | 4/5 |
| da-10-word-frequency | data_analysis | 4/5 | 3/5 |
| da-11-moving-average | data_analysis | 5/5 | 4/5 |
| da-12-largest-increase | data_analysis | 5/5 | 3/5 |
| fm-03-ini-to-json | file_manipulation | 4/5 | 3/5 |
| fm-06-line-counts | file_manipulation | 4/5 | 3/5 |
| fm-07-csv-reorder | file_manipulation | 5/5 | 4/5 |
| fm-08-dedupe-lines | file_manipulation | 5/5 | 3/5 |
| fm-09-split-jsonl | file_manipulation | 5/5 | 3/5 |
| fm-10-checksum-manifest | file_manipulation | 5/5 | 4/5 |
| fm-12-fill-template | file_manipulation | 4/5 | 3/5 |
| mt-01-fix-failing-test | multi_tool | 5/5 | 4/5 |
| mt-02-implement-slugify | multi_tool | 5/5 | 3/5 |
| mt-03-config-driven-report | multi_tool | 5/5 | 4/5 |
| mt-04-csv-to-sqlite | multi_tool | 5/5 | 4/5 |
| mt-06-rename-function | multi_tool | 4/5 | 3/5 |
| mt-08-validate-and-quarantine | multi_tool | 5/5 | 4/5 |
| mt-09-install-order | multi_tool | 4/5 | 3/5 |
| mt-10-add-cli-flag | multi_tool | 4/5 | 3/5 |
