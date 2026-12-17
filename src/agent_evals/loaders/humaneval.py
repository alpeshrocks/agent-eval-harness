"""Loader for the HumanEval problem format (Chen et al., 2021).

Each record of the public JSON Lines file has the keys ``task_id``, ``prompt``,
``canonical_solution``, ``test`` and ``entry_point``. The reference harness
(``openai/human-eval``, MIT licence) scores a completion by executing
``prompt + completion + "\\n" + test + "\\n" + "check(<entry_point>)"``.

Here the model is an agent rather than a completion endpoint, so the prompt is
placed in ``solution.py`` for the agent to finish, and the same test program is
run by a ``command_exits_zero`` check: the file is executed, then the test and
the ``check`` call run in the same namespace. The tests stay in the grader and
are never written to the working directory.

This module only converts the format. It does not download the dataset, and
results are comparable with published completion-style figures only as far as
"an agent that may run code" is comparable with "one completion".
"""

import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from agent_evals.types import Budget, EnvironmentSpec, GraderSpec, Task

REQUIRED_KEYS = ("task_id", "prompt", "canonical_solution", "test", "entry_point")
SOLUTION_FILE = "solution.py"
DEFAULT_TEST_TIMEOUT = 30.0

INSTRUCTION = """\
The file `{file}` contains the signature and docstring of the Python function `{entry_point}`.
Complete the file so that the function behaves as its docstring specifies. Keep the function
name and signature, keep any imports and helper definitions already in the file, and use only
the standard library. The result is checked by hidden tests that import nothing but this file.
"""


class HumanEvalFormatError(ValueError):
    """A record does not match the HumanEval problem format."""


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read ``.jsonl`` or ``.jsonl.gz`` and validate the keys of every record."""
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HumanEvalFormatError(f"{path}:{number}: not valid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise HumanEvalFormatError(f"{path}:{number}: expected a JSON object")
            missing = [key for key in REQUIRED_KEYS if not isinstance(record.get(key), str)]
            if missing:
                raise HumanEvalFormatError(
                    f"{path}:{number}: missing or non-string keys: {', '.join(missing)}"
                )
            records.append(record)
    return records


def check_program(record: dict[str, Any]) -> str:
    """The program the reference harness runs, with the candidate read from the solution file."""
    return (
        f"exec(compile(open({SOLUTION_FILE!r}).read(), {SOLUTION_FILE!r}, 'exec'))\n"
        f"{record['test']}\n"
        f"check({record['entry_point']})\n"
    )


def to_task(
    record: dict[str, Any],
    *,
    image: str | None = None,
    budget: Budget | None = None,
    test_timeout: float = DEFAULT_TEST_TIMEOUT,
) -> Task:
    source_id = record["task_id"]
    return Task(
        id=source_id.replace("/", "-"),
        category="humaneval",
        instruction=INSTRUCTION.format(file=SOLUTION_FILE, entry_point=record["entry_point"]),
        environment=EnvironmentSpec(files={SOLUTION_FILE: record["prompt"]}, image=image),
        grader=GraderSpec(
            type="programmatic",
            config={
                "checks": [
                    {
                        "type": "command_exits_zero",
                        "argv": ["python", "-c", check_program(record)],
                        "timeout": test_timeout,
                    }
                ]
            },
        ),
        budget=budget or Budget(),
        metadata={
            "source": "HumanEval",
            "source_id": source_id,
            "entry_point": record["entry_point"],
            "solution": [
                {
                    "tool": "write_file",
                    "arguments": {
                        "path": SOLUTION_FILE,
                        "content": record["prompt"] + record["canonical_solution"],
                    },
                }
            ],
        },
    )


def load_humaneval(
    path: Path | str,
    *,
    limit: int | None = None,
    image: str | None = None,
    budget: Budget | None = None,
) -> list[Task]:
    """Convert a HumanEval-format file into tasks, in file order."""
    records = read_records(Path(path))
    if limit is not None:
        records = records[:limit]
    tasks = [to_task(record, image=image, budget=budget) for record in records]
    identifiers = [task.id for task in tasks]
    if len(set(identifiers)) != len(identifiers):
        raise HumanEvalFormatError(f"{path}: duplicate task_id values")
    return tasks


def write_suite(
    tasks: Sequence[Task],
    out_dir: Path,
    *,
    name: str = "humaneval",
    description: str = "Tasks converted from the HumanEval problem format.",
    trials: int = 1,
) -> Path:
    """Write tasks as a suite directory that ``evals run --suite`` accepts."""
    (out_dir / "tasks").mkdir(parents=True, exist_ok=True)
    suite = {"name": name, "description": description, "trials": trials}
    (out_dir / "suite.yaml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    for task in tasks:
        document = task.model_dump(mode="json", exclude_defaults=True)
        (out_dir / "tasks" / f"{task.id}.yaml").write_text(
            yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    return out_dir
