# Evaluation report: `ollama-llama3.1-8b`

- Suite: `starter` (36 tasks, 5 trials each)
- Agent: `llm-llama3.1:8b` (`llm`)
- Model: `llama3.1:8b`
- Seed: 0; harness 0.1.0; git ece497efc2b5ce3394c6f13d8b7aa7cf5cf8ea2e
- Trials: 180 of 180 completed, 7 passed, 173 failed (10 with an agent, environment or grader error)
- **Unpriced models** (cost counted as zero): llama3.1:8b

## Metrics

Rates: 95% Wilson score interval. Other metrics: 95% percentile bootstrap, 2,000 seeded resamples.

| Metric | Value [95% interval] | n |
| --- | --- | --- |
| Success rate | 3.9% [1.9, 7.8] | 180 |
| Cost per success (USD) | $0.0000 [0.0000, 0.0000] | 7 |
| Steps per task | 2.53 [2.26, 2.81] | 180 |
| Tool-call error rate | 42.5% [37.2, 48.1] | 315 |
| Latency p50 / p90 / p99 (ms) | 9566.1 / 57848.8 / 120005.0 | 180 |

Tokens: 45069 input, 34993 output, 228158 cache read, 0 cache write. Total cost: $0.0000.

## Success rate by category

| Category | Success rate [95% interval] | n |
| --- | --- | --- |
| data_analysis | 5.0% [1.7, 13.7] | 60 |
| file_manipulation | 6.7% [2.6, 15.9] | 60 |
| multi_tool | 0.0% [0.0, 6.0] | 60 |

## Failure taxonomy

Heuristic label for each of the 173 failed trials.

| Label | Trials | Share | |
| --- | --- | --- | --- |
| budget_exhaustion | 10 | 5.8% | `##............................` |
| loop | 3 | 1.7% | `#.............................` |
| bad_arguments | 7 | 4.0% | `#.............................` |
| incorrect_result | 153 | 88.4% | `###########################...` |

- `budget_exhaustion`: the step, token or wall-clock budget ran out
- `loop`: the same tool call was repeated without progress
- `bad_arguments`: tool calls failed on missing or invalid arguments
- `incorrect_result`: the agent finished normally with a wrong result

## Stop reasons

| Stop reason | Trials |
| --- | --- |
| completed | 170 |
| timeout | 10 |

## Tasks

| Task | Category | Passed | Mean score | Mean steps | Mean latency (ms) | Failure labels |
| --- | --- | --- | --- | --- | --- | --- |
| da-01-revenue-total | data_analysis | 0/5 | 0.00 | 2.6 | 31768.7 | incorrect_result |
| da-02-team-means | data_analysis | 0/5 | 0.00 | 2.4 | 30234.5 | incorrect_result |
| da-03-top-products | data_analysis | 0/5 | 0.00 | 2.8 | 25105.0 | incorrect_result |
| da-04-latency-stats | data_analysis | 2/5 | 0.40 | 1.8 | 26426.6 | incorrect_result |
| da-05-order-status | data_analysis | 0/5 | 0.00 | 2.0 | 5930.8 | bad_arguments, incorrect_result |
| da-06-weekday-counts | data_analysis | 0/5 | 0.00 | 2.4 | 40286.0 | budget_exhaustion, incorrect_result |
| da-07-join-spend | data_analysis | 0/5 | 0.00 | 2.0 | 10921.7 | incorrect_result |
| da-08-outliers | data_analysis | 0/5 | 0.00 | 1.6 | 12533.5 | incorrect_result |
| da-09-sqlite-top-customer | data_analysis | 1/5 | 0.20 | 2.4 | 15142.2 | bad_arguments, incorrect_result |
| da-10-word-frequency | data_analysis | 0/5 | 0.00 | 3.2 | 18253.8 | incorrect_result, loop |
| da-11-moving-average | data_analysis | 0/5 | 0.00 | 7.0 | 65889.2 | budget_exhaustion, incorrect_result, loop |
| da-12-largest-increase | data_analysis | 0/5 | 0.10 | 4.4 | 40435.1 | incorrect_result |
| fm-01-rename-extension | file_manipulation | 0/5 | 0.12 | 2.6 | 3214.6 | incorrect_result |
| fm-02-merge-sorted | file_manipulation | 1/5 | 0.20 | 2.8 | 9102.2 | incorrect_result |
| fm-03-ini-to-json | file_manipulation | 1/5 | 0.20 | 2.4 | 14473.1 | incorrect_result |
| fm-04-https-rewrite | file_manipulation | 0/5 | 0.28 | 2.4 | 5240.7 | incorrect_result |
| fm-05-sort-inbox | file_manipulation | 0/5 | 0.00 | 2.0 | 2807.0 | incorrect_result |
| fm-06-line-counts | file_manipulation | 0/5 | 0.00 | 2.6 | 8808.7 | incorrect_result |
| fm-07-csv-reorder | file_manipulation | 0/5 | 0.00 | 2.2 | 9428.3 | incorrect_result |
| fm-08-dedupe-lines | file_manipulation | 1/5 | 0.20 | 2.4 | 31188.8 | budget_exhaustion, incorrect_result |
| fm-09-split-jsonl | file_manipulation | 1/5 | 0.45 | 3.0 | 42240.2 | incorrect_result |
| fm-10-checksum-manifest | file_manipulation | 0/5 | 0.00 | 2.2 | 10114.2 | incorrect_result |
| fm-11-normalise-line-endings | file_manipulation | 0/5 | 0.00 | 2.6 | 6279.5 | incorrect_result |
| fm-12-fill-template | file_manipulation | 0/5 | 0.00 | 2.0 | 8499.7 | bad_arguments, incorrect_result |
| mt-01-fix-failing-test | multi_tool | 0/5 | 0.40 | 2.6 | 17883.3 | incorrect_result |
| mt-02-implement-slugify | multi_tool | 0/5 | 0.00 | 1.4 | 6117.1 | incorrect_result |
| mt-03-config-driven-report | multi_tool | 0/5 | 0.00 | 5.0 | 9926.5 | bad_arguments, incorrect_result |
| mt-04-csv-to-sqlite | multi_tool | 0/5 | 0.12 | 3.6 | 29553.7 | incorrect_result, loop |
| mt-05-log-triage | multi_tool | 0/5 | 0.00 | 2.2 | 4790.8 | incorrect_result |
| mt-06-rename-function | multi_tool | 0/5 | 0.08 | 2.0 | 61903.8 | budget_exhaustion, incorrect_result |
| mt-07-run-then-summarise | multi_tool | 0/5 | 0.20 | 2.6 | 15405.5 | incorrect_result |
| mt-08-validate-and-quarantine | multi_tool | 0/5 | 0.00 | 2.0 | 2844.8 | incorrect_result |
| mt-09-install-order | multi_tool | 0/5 | 0.00 | 1.8 | 28959.5 | bad_arguments, budget_exhaustion, incorrect_result |
| mt-10-add-cli-flag | multi_tool | 0/5 | 0.30 | 2.0 | 7497.3 | incorrect_result |
| mt-11-migrate-schema | multi_tool | 0/5 | 0.40 | 1.4 | 36873.5 | budget_exhaustion, incorrect_result |
| mt-12-reconcile | multi_tool | 0/5 | 0.00 | 0.6 | 77298.0 | budget_exhaustion, incorrect_result |
