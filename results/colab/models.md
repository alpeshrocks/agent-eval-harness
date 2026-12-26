| Run | Agent | Model | Tasks x trials | Success rate [95% CI] | Cost per success | Steps per task [95% CI] | Tool error rate [95% CI] | Latency p50 / p90 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ollama-qwen2.5-7b` | llm-qwen2.5:7b | qwen2.5:7b | 36 x 5 | 21.7% [16.3, 28.2] | $0.0000 [0.0000, 0.0000] | 4.97 [4.51, 5.47] | 31.1% [28.1, 34.3] | 20867 / 80430 |
| `ollama-llama3.1-8b` | llm-llama3.1:8b | llama3.1:8b | 36 x 5 | 3.9% [1.9, 7.8] | $0.0000 [0.0000, 0.0000] | 2.53 [2.26, 2.81] | 42.5% [37.2, 48.1] | 9566 / 57849 |

| Run | data_analysis | file_manipulation | multi_tool |
| --- | --- | --- | --- |
| `ollama-qwen2.5-7b` | 16.7% [9.3, 28.0] | 30.0% [19.9, 42.5] | 18.3% [10.6, 29.9] |
| `ollama-llama3.1-8b` | 5.0% [1.7, 13.7] | 6.7% [2.6, 15.9] | 0.0% [0.0, 6.0] |
