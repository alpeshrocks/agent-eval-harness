# Design notes

This document records the alternatives that were considered, the trade-offs that
were accepted, and what would change with more time. The behaviour itself is
specified in [SPEC.md](SPEC.md).

## 1. Guiding constraints

- **Seven other repositories code against this one.** The public types and the
  five contract commands were frozen before anything else was built. Every later
  feature is an addition: an optional field (`PreparedTask.container`), extra keys
  in `summary.json`, or a new command.
- **Everything measured must run offline.** No key and no container daemon were
  available during the build, so the model and Docker paths are exercised through
  fake transports and a fake command runner, and all reported numbers come from
  deterministic reference agents.
- **A reported number needs an interval.** A success rate without one cannot
  support a decision about whether a change helped.

## 2. Decisions and the alternatives considered

### 2.1 Agent interface: one protocol, not a framework

| Option | Verdict |
| --- | --- |
| A structural protocol: `name` and `async run(PreparedTask) -> Trajectory` | **Chosen.** An existing agent is wrapped in one file; the harness imports nothing from the agent's framework. |
| Base class with lifecycle hooks (`setup`, `step`, `teardown`) | Rejected. It forces the harness's loop on agents that already have their own. |
| Harness-owned model and tool abstraction that agents must use | Rejected. It gives the harness token counts for free, but every agent in the portfolio would have to be rewritten against it. |

Cost of the choice: the harness trusts what the adapter reports. Usage that an
adapter does not record is invisible, and an adapter that blocks the event loop
defeats concurrency. Two mitigations exist: usage and cost are filled in from the
`model_call` events when the trajectory total is empty, and the wall-clock budget
is applied a second time after the agent returns.

### 2.2 Grading: declarative checks first, code second, a judge last

Built-in checks (`file_equals`, `json_equals`, `command_exits_zero`,
`sqlite_query`, and the final-output checks) cover the starter suite almost
entirely; one of the 36 tasks needs a custom hook (a topological order has many
valid answers). Declarative checks are validated at load time, so a misspelt
check fails `evals validate` instead of failing 180 trials.

The rubric grader exists for outputs that cannot be checked mechanically. Its
prompt is a module constant with a version string, and a test pins the digest of
the prompt so that an edit cannot go unnoticed. The judge is injected, so the
offline `KeywordJudge` and the `AnthropicJudge` share one code path. Judge cost is
recorded in the grade details and is deliberately excluded from the agent's cost
per success: the two answer different questions.

### 2.3 Statistics

| Quantity | Method | Why |
| --- | --- | --- |
| Success rate, tool-error rate | Wilson score interval | Behaves at 0 and 1, where the normal approximation collapses to a zero-width interval. The oracle's 100 percent would otherwise be reported as certain. |
| Steps, score, latency, extra metrics | Percentile bootstrap, 2,000 resamples, seeded from the run seed and the metric name | No distributional assumption; reproducible to the last digit. |
| Cost per success | Bootstrap of the ratio (total cost over successes), resampling trials | The quantity is a ratio of sums, not a mean of per-trial values. |
| Run-to-run delta | Paired bootstrap over tasks | Trials of one task are correlated, and the two runs share tasks. Resampling tasks respects both. |
| Flips | Strict majority of trials, with an exact McNemar test | A task at two of five is not "passing". |

Alternatives rejected: the normal (Wald) interval, for the reason above; a
Bayesian Beta posterior, because it needs a prior that every reader would have to
accept; a t-test on per-trial deltas, because it ignores the pairing by task.

Known weakness: the Wilson interval on the headline success rate pools all trials
as if they were independent. With repeated trials of the same task they are not,
so that interval is somewhat too narrow. The diff does not have this weakness.
The honest fix is a task-clustered interval on the headline as well; see section 4.

The statistics module uses only the standard library. NumPy would be faster, but
the harness is a dependency of seven other projects and a heavy transitive
dependency is a cost paid by all of them.

### 2.4 Storage: SQLite for results, JSON Lines for trajectories

One row per `(task, trial)` is committed when the trial finishes, so a crash
loses at most the trials in flight and `--resume` is a set difference. Resuming
refuses a run whose suite, agent or seed differs, because a summary mixing two
configurations would be wrong without looking wrong.

Trajectories are a header line followed by one event per line. They stay readable
with standard tools and can be streamed. A single JSON document per run was
rejected because it must be rewritten on every trial; a single SQLite table for
events was rejected because the sibling projects and their owners read
trajectories by eye.

### 2.5 Runner: asyncio workers, trial-major order

Trials are queued trial by trial across all tasks, so an interrupted run has
roughly equal coverage of every task rather than five trials of the first few.
The rate limit is a token bucket on trial starts. It does not know about tokens
per minute; provider rate limits are left to the SDK's own retries.

The seed of a trial is derived from the run seed, the task identifier and the
trial index with SHA-256, so it does not depend on worker scheduling, on the
`--filter` in use, or on whether the run was resumed.

A trial that times out or raises is recorded as failed and is not graded. Grading
a half-finished working directory could pass by accident.

### 2.6 Environments

The default environment is a fresh temporary directory per trial. It is isolation
by convention: the reference tools confine paths to that directory, but
`run_python` runs arbitrary code with the user's privileges. Tasks that set
`environment.image` get a container per trial with the working directory
bind-mounted at `/workspace` and networking off unless `EVALS_DOCKER_NETWORK`
says otherwise. Checks and setup commands are argument vectors everywhere; no
string is ever passed to a shell.

### 2.7 Failure taxonomy as ordered rules

Each failed trial receives one label from nine, by rules ordered from most to
least specific. A model-based labeller would generalise better, but it costs
money on every failed trial and its labels would not be reproducible. The rules
read only the trajectory and the grade, never the reference solution. They are
heuristics: the thresholds (three identical consecutive calls, five identical
calls overall) are judgement calls, and `incorrect_result` is simply what remains.

### 2.8 Reports

The HTML report is one file with the data embedded as JSON and rendered with
`textContent`. Agent output is untrusted, so the embedding escapes `<`, `>`, `&`
and the Unicode line separators, and a test feeds a script-injection payload
through a real run. No chart library is used; a library would mean either a
network request or several hundred kilobytes of vendored code.

### 2.9 Leniency at the boundary

The contract leaves details open (the exact shape of a built-in check, the name
of the default-budget key). Since seven projects were written against the
contract at the same time, the loader accepts the plausible spellings, reports
unknown keys as warnings rather than errors, and documents one canonical form.
The price is a larger loader and the possibility that a typo is accepted as an
alias; `evals validate` prints warnings to keep that visible.

## 3. Trade-offs accepted

- **The `anthropic` package is a core dependency**, not an extra. Installing the
  harness for an offline project pulls in an SDK it does not call. An extra would
  be cleaner; a single install line for seven consumers was judged more valuable.
- **`max_tokens` budget enforcement is post hoc per step** in the reference `llm`
  agent: the step that crosses the budget completes, its tool calls are answered,
  and then the agent stops with `stop_reason = "max_tokens"`. A budget is
  therefore exceeded by at most one model call.
- **Unknown models cost zero** and are listed under `unpriced_models`. Guessing a
  price would produce a confident, wrong cost per success.
- **Latency is wall-clock time on the machine that ran the trial.** It is not
  comparable between runs made under different load; section 5 of the README
  documents a case observed in this build.
- **The starter suite is small and solvable by a script.** It validates the
  harness; it is not a benchmark of anything.

## 4. What would change with more time

1. A task-clustered bootstrap for the headline success-rate interval, replacing
   the pooled Wilson interval when trials per task exceed one.
2. Streaming trajectories to disk during the trial, so a timed-out trial keeps
   its partial trace. At present the adapter returns the trajectory at the end,
   and a timed-out trial has only a synthetic error event.
3. A sequential test in `evals gate` that stops adding trials once the decision
   is clear, instead of a fixed trial count.
4. Token-aware rate limiting (tokens per minute) alongside trial starts.
5. A container backend that does not need a daemon on the host, and a
   network-policy option richer than on or off.
6. Validation of the Anthropic judge against the hand-labelled sample, which
   needs API access; only the offline keyword judge has been validated.
7. Export of trajectories as OpenTelemetry spans over OTLP. The span and trace
   identifiers already follow that model; only the exporter is missing.
8. Moving `anthropic` to an optional extra once the consuming projects pin it
   themselves.
