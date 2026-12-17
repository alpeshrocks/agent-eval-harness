# Execution plan: agent evaluation harness

Milestones are ordered. Milestone 2 is the contract surface that seven sibling
builds depend on, so it is finished and signalled (`.contract-ready`) before any
other feature is started.

| # | Milestone | Deliverables | Verification command | Status |
| --- | --- | --- | --- | --- |
| 0 | Specification and plan | `SPEC.md`, `EXECUTION_PLAN.md` | Files present | Done |
| 1 | Scaffold | `pyproject.toml` (hatchling, `src/` layout, Python 3.12), ruff, mypy strict, pytest, Makefile, CI workflow, Dockerfile, pre-commit, licence | `uv sync` | Done. The Dockerfile was not built (no Docker daemon) and the CI workflow was not executed (nothing is pushed); both were written and checked for syntax only. |
| 2 | Contract surface | Types, suite loader and validation, environment materialisation, three graders with built-in checks and the custom hook, async runner (workers, rate limit, timeout, seeds, resume), run directory, summary statistics, `validate`, `list-tasks`, `run`, `report`, `diff`, `noop` and `scripted` agents | `uv run pytest` and a real `uv run evals run` on a small suite; then `.contract-ready` is written | Done. `.contract-ready` written on 2026-12-16; no contract name or type was changed afterwards. Additions: optional `PreparedTask.container`, extra keys in `summary.json`, extra commands and options. |
| 3 | Reference agents | `oracle`, `noisy`, `llm` with Anthropic and OpenAI-compatible providers tested against fake transports | `uv run pytest tests/test_llm_agent.py tests/test_providers.py tests/test_taxonomy.py` | Done. Not run against a live API (no key). |
| 4 | Starter suite | 36 tasks with graders and reference solutions | `uv run pytest tests/test_starter_suite.py` | Done. Oracle passes 36 of 36, no-op passes none. |
| 5 | Rubric judge | Versioned judge prompt, Anthropic judge, deterministic offline judge | `uv run pytest tests/test_graders.py tests/test_providers.py` | Done. The Anthropic judge is tested against a fake transport only. |
| 6 | Docker environments | Container per trial with bind-mounted working directory | `uv run pytest -m docker` (skips without a daemon) | Implemented and tested through a fake command runner. The one test that needs a daemon was skipped in this build, so the path is unverified against real Docker. |
| 7 | Diff and gate | Flips, paired intervals, significance note, `evals gate`, reusable workflow | `uv run pytest tests/test_diff_gate.py` | Done. The reusable workflow has not been executed on GitHub. |
| 8 | Stretch features | Failure taxonomy, judge validation (Cohen's kappa), HTML report, HumanEval loader | `uv run pytest tests/test_taxonomy.py tests/test_judge_validation.py tests/test_html_and_humaneval.py` | Done. The HTML report's script was checked by hand in a browser, not by an automated browser test. The HumanEval loader was tested on a synthetic fixture; the dataset was not downloaded. |
| 9 | Measured results | Five reference-agent runs, comparison table, diff example, taxonomy breakdown, judge validation, demo transcript | `make results && make demo` | Done. All figures come from reference agents; no model was evaluated. |
| 10 | Documentation | `README.md`, `DESIGN.md`, final status in this file | `make check` | Done. Final gates: `uv run ruff check .` passed; `uv run ruff format --check .` passed; `uv run mypy` found no issues in 38 source files; `uv run pytest` gave 332 passed, 1 skipped (`docker`). |

Not done, and listed in the README roadmap rather than stubbed: results for the
three Claude models and an open-weight model (no API key in the build), a
task-clustered interval for the headline success rate, validation of the Anthropic
judge, streaming of partial trajectories, token-aware rate limiting, an
OpenTelemetry exporter, and a sequential stopping rule for the gate.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Sibling builds guess details that the contract leaves open (suite keys, built-in check shapes) | Accept the plausible spellings at load time, document one canonical form, and never reject an unknown key |
| An adapter blocks the event loop, so concurrency and timeouts do not apply | The runner also applies the wall-clock budget after the agent returns; the limitation is documented |
| Intervals computed over pooled trials understate variance when trials of one task are correlated | `evals diff` uses a task-level paired bootstrap; the limitation of the Wilson interval is stated in the README |
| No API key and no Docker daemon in the build environment | Provider and container code paths are tested through fake transports and a fake command runner; tests that need the real dependency are marked and skip |
| A grader or agent failure takes down a long run | Every trial is isolated in a try/except boundary, committed to SQLite on completion, and the run is resumable |
| Results that read as model claims | Every measured table is captioned "reference agents, not models"; model figures live in a projected section |
