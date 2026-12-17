| Run | Trials | Injected failures | Injected but passed | Failed trials | Label equals injected mode |
| --- | --- | --- | --- | --- | --- |
| `noisy-0.1` | 180 | 15 | 0 | 15 | 15 of 15 |
| `noisy-0.3` | 180 | 56 | 0 | 56 | 56 of 56 |
| `noisy-0.5` | 180 | 96 | 0 | 96 | 96 of 96 |

| Injected mode | Assigned label | Trials |
| --- | --- | --- |
| bad_arguments | bad_arguments | 19 |
| budget_exhaustion | budget_exhaustion | 23 |
| context_overflow | context_overflow | 30 |
| incorrect_result | incorrect_result | 24 |
| loop | loop | 20 |
| premature_stop | premature_stop | 37 |
| wrong_tool | wrong_tool | 14 |
