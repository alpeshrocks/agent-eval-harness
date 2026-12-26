# Evaluation report: `ollama-qwen2.5-7b`

- Suite: `starter` (36 tasks, 5 trials each)
- Agent: `llm-qwen2.5:7b` (`llm`)
- Model: `qwen2.5:7b`
- Seed: 0; harness 0.1.0; git ece497efc2b5ce3394c6f13d8b7aa7cf5cf8ea2e
- Trials: 180 of 180 completed, 39 passed, 141 failed (7 with an agent, environment or grader error)
- **Unpriced models** (cost counted as zero): qwen2.5:7b

## Metrics

Rates: 95% Wilson score interval. Other metrics: 95% percentile bootstrap, 2,000 seeded resamples.

| Metric | Value [95% interval] | n |
| --- | --- | --- |
| Success rate | 21.7% [16.3, 28.2] | 180 |
| Cost per success (USD) | $0.0000 [0.0000, 0.0000] | 39 |
| Steps per task | 4.97 [4.51, 5.47] | 180 |
| Tool-call error rate | 31.1% [28.1, 34.3] | 845 |
| Latency p50 / p90 / p99 (ms) | 20866.6 / 80430.3 / 120008.5 | 180 |

Tokens: 73394 input, 80961 output, 780354 cache read, 0 cache write. Total cost: $0.0000.

## Success rate by category

| Category | Success rate [95% interval] | n |
| --- | --- | --- |
| data_analysis | 16.7% [9.3, 28.0] | 60 |
| file_manipulation | 30.0% [19.9, 42.5] | 60 |
| multi_tool | 18.3% [10.6, 29.9] | 60 |

## Failure taxonomy

Heuristic label for each of the 141 failed trials.

| Label | Trials | Share | |
| --- | --- | --- | --- |
| budget_exhaustion | 7 | 5.0% | `#.............................` |
| loop | 6 | 4.3% | `#.............................` |
| bad_arguments | 1 | 0.7% | `..............................` |
| premature_stop | 5 | 3.5% | `#.............................` |
| incorrect_result | 122 | 86.5% | `##########################....` |

- `budget_exhaustion`: the step, token or wall-clock budget ran out
- `loop`: the same tool call was repeated without progress
- `bad_arguments`: tool calls failed on missing or invalid arguments
- `premature_stop`: the agent stopped before doing meaningful work
- `incorrect_result`: the agent finished normally with a wrong result

## Stop reasons

| Stop reason | Trials |
| --- | --- |
| completed | 173 |
| timeout | 7 |

## Tasks

| Task | Category | Passed | Mean score | Mean steps | Mean latency (ms) | Failure labels |
| --- | --- | --- | --- | --- | --- | --- |
| da-01-revenue-total | data_analysis | 1/5 | 0.20 | 4.4 | 52982.7 | budget_exhaustion, incorrect_result |
| da-02-team-means | data_analysis | 1/5 | 0.20 | 5.8 | 57866.7 | budget_exhaustion, incorrect_result, loop |
| da-03-top-products | data_analysis | 0/5 | 0.00 | 5.2 | 61024.9 | budget_exhaustion, incorrect_result, loop |
| da-04-latency-stats | data_analysis | 0/5 | 0.00 | 3.2 | 34908.2 | budget_exhaustion, incorrect_result |
| da-05-order-status | data_analysis | 0/5 | 0.00 | 5.8 | 39685.8 | incorrect_result, loop |
| da-06-weekday-counts | data_analysis | 0/5 | 0.00 | 6.4 | 65479.4 | incorrect_result, loop |
| da-07-join-spend | data_analysis | 0/5 | 0.00 | 4.0 | 64142.0 | budget_exhaustion, incorrect_result |
| da-08-outliers | data_analysis | 4/5 | 0.80 | 5.0 | 35329.9 | incorrect_result |
| da-09-sqlite-top-customer | data_analysis | 3/5 | 0.60 | 2.0 | 14645.3 | premature_stop |
| da-10-word-frequency | data_analysis | 0/5 | 0.00 | 4.8 | 18568.3 | incorrect_result |
| da-11-moving-average | data_analysis | 1/5 | 0.20 | 3.6 | 21604.2 | incorrect_result |
| da-12-largest-increase | data_analysis | 0/5 | 0.10 | 3.6 | 16262.7 | incorrect_result |
| fm-01-rename-extension | file_manipulation | 0/5 | 0.20 | 3.2 | 11064.5 | incorrect_result |
| fm-02-merge-sorted | file_manipulation | 3/5 | 0.60 | 4.4 | 23281.4 | incorrect_result |
| fm-03-ini-to-json | file_manipulation | 0/5 | 0.00 | 3.0 | 11044.1 | incorrect_result |
| fm-04-https-rewrite | file_manipulation | 4/5 | 0.96 | 9.8 | 33035.3 | incorrect_result |
| fm-05-sort-inbox | file_manipulation | 0/5 | 0.16 | 2.6 | 58484.2 | budget_exhaustion, incorrect_result |
| fm-06-line-counts | file_manipulation | 0/5 | 0.00 | 6.2 | 21315.5 | incorrect_result |
| fm-07-csv-reorder | file_manipulation | 4/5 | 0.80 | 3.8 | 12446.9 | incorrect_result |
| fm-08-dedupe-lines | file_manipulation | 1/5 | 0.40 | 3.6 | 40850.5 | incorrect_result |
| fm-09-split-jsonl | file_manipulation | 1/5 | 0.40 | 11.0 | 63732.3 | incorrect_result |
| fm-10-checksum-manifest | file_manipulation | 1/5 | 0.20 | 5.0 | 28119.8 | incorrect_result, loop |
| fm-11-normalise-line-endings | file_manipulation | 2/5 | 0.40 | 5.4 | 24444.6 | incorrect_result |
| fm-12-fill-template | file_manipulation | 2/5 | 0.40 | 3.2 | 11130.6 | incorrect_result |
| mt-01-fix-failing-test | multi_tool | 5/5 | 1.00 | 6.2 | 30133.1 |  |
| mt-02-implement-slugify | multi_tool | 1/5 | 0.20 | 2.2 | 8642.4 | incorrect_result, premature_stop |
| mt-03-config-driven-report | multi_tool | 0/5 | 0.00 | 5.8 | 27752.3 | incorrect_result |
| mt-04-csv-to-sqlite | multi_tool | 0/5 | 0.64 | 3.8 | 26396.2 | bad_arguments, incorrect_result |
| mt-05-log-triage | multi_tool | 0/5 | 0.30 | 4.4 | 36523.6 | incorrect_result, loop |
| mt-06-rename-function | multi_tool | 2/5 | 0.64 | 10.0 | 38423.0 | incorrect_result |
| mt-07-run-then-summarise | multi_tool | 3/5 | 0.80 | 8.6 | 47834.2 | incorrect_result |
| mt-08-validate-and-quarantine | multi_tool | 0/5 | 0.46 | 12.0 | 30757.1 | incorrect_result |
| mt-09-install-order | multi_tool | 0/5 | 0.00 | 2.2 | 4165.8 | incorrect_result |
| mt-10-add-cli-flag | multi_tool | 0/5 | 0.50 | 2.8 | 20468.5 | incorrect_result, premature_stop |
| mt-11-migrate-schema | multi_tool | 0/5 | 0.53 | 3.0 | 33648.0 | incorrect_result |
| mt-12-reconcile | multi_tool | 0/5 | 0.00 | 3.0 | 26113.3 | incorrect_result |
