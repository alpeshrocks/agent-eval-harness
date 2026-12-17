.PHONY: setup lint format typecheck test check results demo docker-build clean

SUITE := suites/starter
RUNS := results/runs
TRIALS := 5
SEED := 0
RUN = uv run evals run --suite $(SUITE) --trials $(TRIALS) --seed $(SEED) --out $(RUNS) --quiet

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

# Regenerates every measured number quoted in README.md. Offline: reference agents only.
results:
	rm -rf $(RUNS)
	mkdir -p results
	$(RUN) --agent oracle --run-id oracle
	$(RUN) --agent noop --run-id noop
	$(RUN) --agent noisy --agent-arg failure_rate=0.1 --run-id noisy-0.1
	$(RUN) --agent noisy --agent-arg failure_rate=0.3 --run-id noisy-0.3
	$(RUN) --agent noisy --agent-arg failure_rate=0.5 --run-id noisy-0.5
	uv run evals compare $(RUNS)/oracle $(RUNS)/noisy-0.1 $(RUNS)/noisy-0.3 $(RUNS)/noisy-0.5 $(RUNS)/noop --out results/reference_agents.md
	uv run evals report $(RUNS)/noisy-0.3 --format md --out results/report_noisy-0.3.md
	uv run evals report $(RUNS)/noisy-0.3 --format html --out results/report_noisy-0.3.html
	uv run evals diff $(RUNS)/noisy-0.1 $(RUNS)/noisy-0.3 --out results/diff_noisy-0.1_vs_noisy-0.3.md
	uv run evals diff $(RUNS)/noisy-0.1 $(RUNS)/noisy-0.3 --format json --out results/diff_noisy-0.1_vs_noisy-0.3.json
	uv run evals gate --baseline $(RUNS)/oracle --candidate $(RUNS)/noisy-0.1 --max-drop 0.05 > results/gate_oracle_vs_noisy-0.1.txt; test $$? -le 1
	uv run evals judge-validate --labels fixtures/judge_validation/labels.jsonl --judge keyword --out results/judge_validation_keyword.md
	uv run evals judge-validate --labels fixtures/judge_validation/labels.jsonl --judge keyword --json --out results/judge_validation_keyword.json
	uv run python scripts/taxonomy_agreement.py $(RUNS)/noisy-0.1 $(RUNS)/noisy-0.3 $(RUNS)/noisy-0.5 > results/taxonomy_agreement.md
	uv run python scripts/environment_info.py > results/environment.txt

# The transcript in docs/demo.txt is the captured output of this target.
demo:
	@mkdir -p docs
	@sh scripts/demo.sh 2>&1 | tee docs/demo.txt

docker-build:
	docker build -t agent-eval-harness .

clean:
	rm -rf runs .pytest_cache .mypy_cache .ruff_cache dist
