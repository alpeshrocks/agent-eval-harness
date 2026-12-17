# Specification: agent evaluation harness

## 1. Purpose

A command-line tool (`evals`) and library (`agent_evals`) that runs any agent
against a suite of tasks, scores the outcome, and tracks regressions across
model, prompt and code versions. It is the spine of an eight-repository
portfolio: every other repository reports its results through it, so its public
surface is frozen by [docs/CONTRACT.md](docs/CONTRACT.md) (version 1).

It treats agent quality as a measurement problem: repeated trials, confidence
intervals on every reported figure, cost per successful task, and a run-to-run
diff that says whether a change is larger than the noise.

## 2. Scope

In scope:

- A task format, an agent adapter protocol, three grader types, trajectory
  capture, repeated trials with statistics, parallel and resumable execution,
  reports and run comparison.
- Reference agents (no-op, scripted oracle, seeded noisy wrapper, a minimal
  tool-loop agent for Anthropic and OpenAI-compatible endpoints).
- A starter suite of 36 hand-written tasks in three categories.
- Stretch: failure taxonomy, judge validation, a CI gate, a single-file HTML
  report, and one loader for a public benchmark format.

Out of scope:

- A general agent framework. The built-in `llm` agent exists to exercise the
  harness, not to compete with the agents in the sibling repositories.
- Hosted dashboards, distributed execution and a results service.
- Sandboxing stronger than a per-trial directory (local) or a container
  (Docker). The local environment is isolation by convention, not a security
  boundary.

## 3. Functional requirements

| ID | Requirement |
| --- | --- |
| F1 | **Task format.** A task is a YAML or JSON document validated against the `Task` model: `id`, `category`, `instruction`, `environment` (inline files, fixture directory, argv setup commands, optional Docker image), `grader`, `budget` (steps, tokens, wall-clock seconds) and free-form `metadata`. |
| F2 | **Suite layout.** `suite.yaml` (name, description, default budget, default trials), `tasks/*.yaml`, optional `fixtures/`. `evals validate` reports every problem in one pass. |
| F3 | **Agent adapter.** One protocol: `name: str` and `async run(task: PreparedTask) -> Trajectory`. Agents are loaded from a `package.module:factory` or `path/file.py:factory` specification with `--agent-arg key=value` keyword arguments. |
| F4 | **Environment.** Each trial gets an isolated working directory populated from inline files and fixtures, with setup commands run as argument vectors. When `image` is set, the directory is bind-mounted into a container that lives for the trial. |
| F5 | **Programmatic grader.** Built-in checks (file exists, file contains, file equals, JSON equals, command exits zero, SQLite query result, final-output checks) and a custom hook `check(task, trajectory, config) -> GradeResult`. |
| F6 | **Match grader.** Exact, case-insensitive, substring, regular-expression or fuzzy comparison of the final output (or a file) with one or more expected values. |
| F7 | **Rubric grader.** A fixed, versioned judge prompt; an injectable judge (Anthropic implementation and a deterministic offline judge); `pass_threshold` on a 0 to 1 score. |
| F8 | **Trajectory capture.** Every model call, tool call, message and error is an `Event` with token usage, latency and span identifiers, written as JSON Lines: a header line followed by one event per line. |
| F9 | **Metrics.** Success rate, cost per successful task, steps per task, tool-call error rate, latency percentiles, any extra metric returned by a grader, and success rate by category. |
| F10 | **Repeated trials and intervals.** Rates carry a 95 percent Wilson score interval; continuous metrics carry a seeded 2,000-resample percentile bootstrap interval. |
| F11 | **Parallel execution.** Concurrent workers, a token-bucket rate limit on trial starts, a per-trial wall-clock timeout taken from the task budget, and seeds derived deterministically from the run seed, task identifier and trial index. |
| F12 | **Resumable runs.** Results are committed per trial, keyed by `(task, trial)`; `--resume` runs only the missing keys and refuses a run whose configuration differs. |
| F13 | **Run directory.** `run.json`, `results.sqlite`, `trajectories/<task>/<trial>.jsonl`, `summary.json` with the stable keys of the contract. |
| F14 | **Reports.** `evals report` in Markdown, JSON or a single self-contained HTML file with a trajectory viewer. |
| F15 | **Run comparison.** `evals diff` lists tasks that flipped from pass to fail and the reverse, per-metric deltas with paired bootstrap intervals, and a significance note. |
| F16 | **Reference agents.** `noop`, `scripted`, `oracle`, `noisy` and `llm` (tools: read file, write file, list directory, run Python) with budget enforcement visible in `stop_reason`. |
| F17 | **Starter suite.** 36 tasks, 12 per category, each with a programmatic grader and a scripted reference solution. The oracle passes all, the no-op agent none. |
| F18 | **Failure taxonomy (stretch).** A heuristic labeller assigns each failed trial one of: wrong tool, bad arguments, loop, premature stop, context overflow, budget exhaustion, agent error, refusal, incorrect result. |
| F19 | **Judge validation (stretch).** `evals judge-validate` compares judge verdicts with a hand-labelled file and reports Cohen's kappa. |
| F20 | **CI gate (stretch).** `evals gate --baseline RUN --candidate RUN --max-drop X` exits non-zero on a regression; a reusable GitHub Actions workflow wraps it. |
| F21 | **Public benchmark loader (stretch).** HumanEval JSON Lines records are converted into `Task` objects without downloading the dataset. |

## 4. Non-functional requirements

| ID | Requirement |
| --- | --- |
| N1 | **Frozen contract.** Every name and type in sections 2 to 7 of the contract exists exactly; later changes are additive only. |
| N2 | **Offline by default.** Tests, the demo and all measured results need no network and no key. |
| N3 | **Determinism.** With the same seed and a deterministic agent, two runs produce identical per-trial outcomes and identical intervals. |
| N4 | **Robustness.** An agent that raises, hangs or returns a malformed trajectory fails its own trial only; the run continues and the failure is recorded. |
| N5 | **Safety.** No shell strings: every command is an argument vector. Paths written by the harness or by the reference agents are confined to the trial directory. |
| N6 | **Quality gates.** `ruff check`, `ruff format --check`, `mypy --strict` over `src/`, and `pytest` all pass. |
| N7 | **Small surface.** A new agent is evaluated by writing one adapter file of about 20 lines. |

## 5. Interfaces

### 5.1 Command line

```text
evals validate   --suite DIR
evals list-tasks --suite DIR
evals run        --suite DIR --agent SPEC [--agent-arg k=v]... [--trials N]
                 [--workers N] [--seed N] [--run-id ID] [--out runs/] [--resume]
                 [--rate-limit RPS] [--filter GLOB]
                 [--judge SPEC] [--keep-workdirs] [--ignore-images]
evals report     RUN_DIR [--format md|html|json] [--out FILE]
evals diff       RUN_A RUN_B [--format md|json] [--out FILE]
evals compare    RUN_DIR RUN_DIR... [--out FILE]
evals gate       --baseline RUN --candidate RUN --max-drop X [--significant-only]
evals judge-validate --labels FILE [--judge SPEC] [--judge-model M] [--out FILE]
evals import-humaneval FILE --out SUITE_DIR [--limit N]
```

The first five commands and their options are the contract; the remainder are
additions.

### 5.2 Python

```python
from agent_evals import load_suite, run_suite, load_summary

suite = load_suite(Path("suites/starter"))
summary = await run_suite(
    suite, agent, trials=5, workers=4, seed=0, out_dir=Path("runs"), run_id=None
)
```

### 5.3 Extension points

- Agent factory: `--agent "package.module:factory"`.
- Custom check: `grader: {type: programmatic, config: {check: "package.module:function"}}`.
- Extra metrics: any key in `GradeResult.metrics`.
- Judge: `--judge "package.module:factory"` returning an object with
  `async judge(request) -> JudgeVerdict`.

## 6. Data models

- Contract types in `agent_evals.types`: `Budget`, `EnvironmentSpec`,
  `GraderSpec`, `Task`, `PreparedTask`, `Usage`, `Event`, `StopReason`,
  `Trajectory`, `GradeResult`, `Agent`.
- `Suite`: name, description, default budget, default trials, tasks, root.
- `TrialResult`: one row of `results.sqlite`.
- `Summary`, `MetricSummary`, `LatencySummary`: the content of `summary.json`.
- `RunDiff`: flips, per-task deltas, per-metric deltas, significance.

## 7. Acceptance tests mapped to "Done when"

| "Done when" clause | Acceptance test |
| --- | --- |
| A new agent can be evaluated by writing one adapter file | `tests/test_adapter_example.py` loads the adapter shown in the README (`examples/adapter.py`) through `--agent` and completes a run without any change to the harness. |
| A full run reproduces from a single command | `make results` regenerates every artefact in `results/`; `tests/test_runner.py::test_same_seed_same_results` asserts that two runs with one seed agree trial by trial. |
| The README shows a comparison table with confidence intervals | `results/reference_agents.md` is produced by `evals compare` over five reference-agent runs and is quoted verbatim in the README. |
| Starter suite of 30 to 50 self-written tasks in three categories | `tests/test_starter_suite.py` asserts 36 tasks, 12 per category, the oracle passing all and the no-op agent passing none. |
| Results for three models and one open-weight model | Implemented and unit tested against fake transports; reported as "not yet run" with the exact commands, because the build has no API key. |
