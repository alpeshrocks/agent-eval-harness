"""Custom programmatic checks for the starter suite.

Referenced from task files as ``check: "checks.py:<function>"``. A custom check
is the right tool when more than one final state is correct, which a fixed
expected value cannot express.
"""

import json
from typing import Any

from agent_evals import GradeResult, PreparedTask, Trajectory


def topological_order(
    task: PreparedTask, trajectory: Trajectory, config: dict[str, Any]
) -> GradeResult:
    """Pass when ``install_order.txt`` lists every package once, after all of its dependencies."""
    graph: dict[str, list[str]] = json.loads(
        (task.workdir / "deps.json").read_text(encoding="utf-8")
    )
    order_file = task.workdir / "install_order.txt"
    if not order_file.is_file():
        return GradeResult(passed=False, details={"reason": "install_order.txt is missing"})
    order = [
        line.strip() for line in order_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if sorted(order) != sorted(graph):
        return GradeResult(
            passed=False,
            details={"reason": "the file must list every package exactly once", "got": order},
        )
    position = {name: index for index, name in enumerate(order)}
    violations = [
        f"{package} before {dependency}"
        for package, dependencies in graph.items()
        for dependency in dependencies
        if position[dependency] > position[package]
    ]
    edges = sum(len(dependencies) for dependencies in graph.values())
    return GradeResult(
        passed=not violations,
        score=1.0 - len(violations) / edges if edges else 1.0,
        details={"violations": violations},
    )
