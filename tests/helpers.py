"""Builders shared by the tests."""

from pathlib import Path
from typing import Any

import yaml

from agent_evals import PreparedTask, Suite, Trajectory, load_suite

HELLO: dict[str, Any] = {
    "id": "hello",
    "category": "files",
    "instruction": "Write the word hello to out.txt.",
    "environment": {"files": {"in.txt": "seed"}},
    "grader": {
        "type": "programmatic",
        "config": {"checks": [{"type": "file_equals", "path": "out.txt", "expected": "hello"}]},
    },
    "metadata": {
        "solution": [{"tool": "write_file", "arguments": {"path": "out.txt", "content": "hello\n"}}]
    },
}
ANSWER: dict[str, Any] = {
    "id": "answer",
    "category": "qa",
    "instruction": "What is 6 times 7? Answer with the number only.",
    "grader": {"type": "match", "config": {"expected": "42"}},
    "metadata": {"solution": [{"final_output": "42"}]},
}


def write_suite(
    root: Path,
    tasks: list[dict[str, Any]] | None = None,
    suite: dict[str, Any] | None = None,
) -> Path:
    """Write a suite directory and return its path."""
    (root / "tasks").mkdir(parents=True, exist_ok=True)
    document = (
        {"name": "mini", "description": "test suite", "trials": 2} if suite is None else suite
    )
    (root / "suite.yaml").write_text(yaml.safe_dump(document), encoding="utf-8")
    for task in tasks if tasks is not None else [HELLO, ANSWER]:
        (root / "tasks" / f"{task['id']}.yaml").write_text(yaml.safe_dump(task), encoding="utf-8")
    return root


def make_suite(root: Path, tasks: list[dict[str, Any]] | None = None, **suite: Any) -> Suite:
    return load_suite(write_suite(root, tasks, suite or None))


class WritingAgent:
    """Solves ``hello`` by writing the file; answers 42 to everything."""

    name = "writer"

    async def run(self, task: PreparedTask) -> Trajectory:
        (task.workdir / "out.txt").write_text("hello\n", encoding="utf-8")
        return Trajectory(task_id=task.spec.id, agent=self.name, final_output="42")
