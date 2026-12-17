"""Compare the failure taxonomy with the failure modes the noisy agent injected.

The noisy agent records the mode it injected in ``trajectory.metadata``; the
labeller never reads that field. Usage:

    uv run python scripts/taxonomy_agreement.py RUN_DIR [RUN_DIR ...]
"""

import sys
from collections import Counter
from pathlib import Path

from agent_evals.store import load_results, read_trajectory, trajectory_path


def main(run_dirs: list[Path]) -> None:
    lines = [
        "| Run | Trials | Injected failures | Injected but passed | Failed trials "
        "| Label equals injected mode |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    confusion: Counter[tuple[str, str]] = Counter()
    for run_dir in run_dirs:
        results = load_results(run_dir)
        injected = passed_anyway = failed = agree = 0
        for result in results:
            trajectory = read_trajectory(trajectory_path(run_dir, result.task_id, result.trial))
            mode = trajectory.metadata.get("injected_failure")
            injected += mode is not None
            passed_anyway += mode is not None and result.passed
            if not result.passed:
                failed += 1
                agree += mode == result.failure_label
                confusion[(str(mode), str(result.failure_label))] += 1
        lines.append(
            f"| `{run_dir.name}` | {len(results)} | {injected} | {passed_anyway} | {failed} "
            f"| {agree} of {failed} |"
        )
    lines += ["", "| Injected mode | Assigned label | Trials |", "| --- | --- | --- |"]
    lines += [f"| {mode} | {label} | {n} |" for (mode, label), n in sorted(confusion.items())]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main([Path(argument) for argument in sys.argv[1:]])
