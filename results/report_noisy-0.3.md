# Evaluation report: `noisy-0.3`

- Suite: `starter` (36 tasks, 5 trials each)
- Agent: `noisy-0.3` (`noisy`)
- Model: none reported
- Seed: 0; harness 0.1.0; git n/a
- Trials: 180 of 180 completed, 124 passed, 56 failed (0 with an agent, environment or grader error)

## Metrics

Rates: 95% Wilson score interval. Other metrics: 95% percentile bootstrap, 2,000 seeded resamples.

| Metric | Value [95% interval] | n |
| --- | --- | --- |
| Success rate | 68.9% [61.8, 75.2] | 180 |
| Cost per success (USD) | $0.0000 [0.0000, 0.0000] | 124 |
| Steps per task | 3.01 [2.30, 3.75] | 180 |
| Tool-call error rate | 3.1% [2.0, 5.0] | 541 |
| Latency p50 / p90 / p99 (ms) | 319.3 / 862.1 / 6225.7 | 180 |

Tokens: 0 input, 0 output, 0 cache read, 0 cache write. Total cost: $0.0000.

## Success rate by category

| Category | Success rate [95% interval] | n |
| --- | --- | --- |
| data_analysis | 76.7% [64.6, 85.6] | 60 |
| file_manipulation | 61.7% [49.0, 72.9] | 60 |
| multi_tool | 68.3% [55.8, 78.7] | 60 |

## Failure taxonomy

Heuristic label for each of the 56 failed trials.

| Label | Trials | Share | |
| --- | --- | --- | --- |
| context_overflow | 11 | 19.6% | `######........................` |
| budget_exhaustion | 7 | 12.5% | `####..........................` |
| loop | 7 | 12.5% | `####..........................` |
| wrong_tool | 5 | 8.9% | `###...........................` |
| bad_arguments | 6 | 10.7% | `###...........................` |
| premature_stop | 14 | 25.0% | `########......................` |
| incorrect_result | 6 | 10.7% | `###...........................` |

- `context_overflow`: the context window was exceeded
- `budget_exhaustion`: the step, token or wall-clock budget ran out
- `loop`: the same tool call was repeated without progress
- `wrong_tool`: a tool that does not exist (or is not allowed for the task) was called
- `bad_arguments`: tool calls failed on missing or invalid arguments
- `premature_stop`: the agent stopped before doing meaningful work
- `incorrect_result`: the agent finished normally with a wrong result

## Stop reasons

| Stop reason | Trials |
| --- | --- |
| completed | 155 |
| max_steps | 14 |
| max_tokens | 11 |

## Tasks

| Task | Category | Passed | Mean score | Mean steps | Mean latency (ms) | Failure labels |
| --- | --- | --- | --- | --- | --- | --- |
| da-01-revenue-total | data_analysis | 4/5 | 0.80 | 4.8 | 269.3 | loop |
| da-02-team-means | data_analysis | 5/5 | 1.00 | 1.0 | 406.5 |  |
| da-03-top-products | data_analysis | 4/5 | 0.80 | 0.8 | 248.0 | premature_stop |
| da-04-latency-stats | data_analysis | 4/5 | 0.80 | 0.8 | 387.9 | premature_stop |
| da-05-order-status | data_analysis | 4/5 | 0.80 | 0.8 | 160.3 | premature_stop |
| da-06-weekday-counts | data_analysis | 3/5 | 0.60 | 0.8 | 327.0 | premature_stop, wrong_tool |
| da-07-join-spend | data_analysis | 3/5 | 0.60 | 2.0 | 255.5 | incorrect_result, premature_stop |
| da-08-outliers | data_analysis | 4/5 | 0.80 | 1.2 | 508.7 | bad_arguments |
| da-09-sqlite-top-customer | data_analysis | 5/5 | 1.00 | 1.0 | 313.1 |  |
| da-10-word-frequency | data_analysis | 3/5 | 0.60 | 1.2 | 254.8 | bad_arguments, wrong_tool |
| da-11-moving-average | data_analysis | 4/5 | 0.80 | 1.0 | 265.0 | context_overflow |
| da-12-largest-increase | data_analysis | 3/5 | 0.60 | 1.2 | 254.4 | bad_arguments, context_overflow |
| fm-01-rename-extension | file_manipulation | 4/5 | 0.82 | 5.6 | 912.8 | budget_exhaustion |
| fm-02-merge-sorted | file_manipulation | 2/5 | 0.40 | 1.0 | 195.4 | bad_arguments, incorrect_result, premature_stop |
| fm-03-ini-to-json | file_manipulation | 3/5 | 0.60 | 9.2 | 1606.3 | budget_exhaustion, loop |
| fm-04-https-rewrite | file_manipulation | 2/5 | 0.52 | 8.6 | 1059.8 | budget_exhaustion, context_overflow, loop |
| fm-05-sort-inbox | file_manipulation | 2/5 | 0.40 | 9.0 | 1563.4 | budget_exhaustion, incorrect_result, loop |
| fm-06-line-counts | file_manipulation | 3/5 | 0.60 | 0.8 | 351.3 | context_overflow, premature_stop |
| fm-07-csv-reorder | file_manipulation | 4/5 | 0.80 | 5.6 | 1404.9 | budget_exhaustion |
| fm-08-dedupe-lines | file_manipulation | 3/5 | 0.60 | 0.8 | 203.0 | incorrect_result, premature_stop |
| fm-09-split-jsonl | file_manipulation | 3/5 | 0.70 | 4.8 | 253.3 | incorrect_result, loop |
| fm-10-checksum-manifest | file_manipulation | 4/5 | 0.80 | 1.0 | 356.6 | context_overflow |
| fm-11-normalise-line-endings | file_manipulation | 4/5 | 0.80 | 0.8 | 314.0 | premature_stop |
| fm-12-fill-template | file_manipulation | 3/5 | 0.60 | 9.8 | 285.7 | loop |
| mt-01-fix-failing-test | multi_tool | 4/5 | 0.87 | 3.4 | 390.4 | wrong_tool |
| mt-02-implement-slugify | multi_tool | 3/5 | 0.60 | 1.8 | 124.9 | premature_stop |
| mt-03-config-driven-report | multi_tool | 4/5 | 0.80 | 2.6 | 283.1 | wrong_tool |
| mt-04-csv-to-sqlite | multi_tool | 4/5 | 0.80 | 2.6 | 571.8 | context_overflow |
| mt-05-log-triage | multi_tool | 2/5 | 0.40 | 1.8 | 272.4 | bad_arguments, context_overflow |
| mt-06-rename-function | multi_tool | 3/5 | 0.68 | 2.8 | 621.5 | context_overflow, incorrect_result |
| mt-07-run-then-summarise | multi_tool | 5/5 | 1.00 | 3.0 | 595.4 |  |
| mt-08-validate-and-quarantine | multi_tool | 4/5 | 0.80 | 1.6 | 340.0 | premature_stop |
| mt-09-install-order | multi_tool | 3/5 | 0.60 | 1.6 | 125.8 | context_overflow |
| mt-10-add-cli-flag | multi_tool | 3/5 | 0.80 | 5.8 | 1529.1 | budget_exhaustion, premature_stop |
| mt-11-migrate-schema | multi_tool | 2/5 | 0.80 | 1.2 | 258.6 | context_overflow, premature_stop, wrong_tool |
| mt-12-reconcile | multi_tool | 4/5 | 0.80 | 6.4 | 1505.5 | budget_exhaustion |
