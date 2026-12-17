#!/bin/sh
# Offline demo: validate the starter suite, run two reference agents, compare them.
# Every command is echoed before it runs; nothing here calls a model or the network.
set -eu

OUT="runs/demo"
rm -rf "$OUT"

run() {
    printf '\n$ %s\n' "$*"
    "$@"
}

run uv run evals validate --suite suites/starter
run uv run evals list-tasks --suite suites/starter --filter 'mt-0[1-4]*'
run uv run evals run --suite suites/starter --agent oracle --trials 3 --out "$OUT" --run-id baseline --quiet
run uv run evals run --suite suites/starter --agent noisy --agent-arg failure_rate=0.3 --trials 3 --out "$OUT" --run-id candidate --quiet
run uv run evals diff "$OUT/baseline" "$OUT/candidate"
printf '\n$ %s\n' "uv run evals gate --baseline $OUT/baseline --candidate $OUT/candidate --max-drop 0.05"
uv run evals gate --baseline "$OUT/baseline" --candidate "$OUT/candidate" --max-drop 0.05 || printf '(exit status %s)\n' "$?"
run uv run evals run --suite examples/suite --agent examples/adapter.py:ShoutAgent --out "$OUT" --run-id adapter
