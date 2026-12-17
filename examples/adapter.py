"""A complete adapter: the only file needed to evaluate a new agent with this harness.

Run it with:
    uv run evals run --suite examples/suite --agent examples/adapter.py:ShoutAgent --trials 3
"""

import time

from agent_evals import Event, PreparedTask, Trajectory


def shout(text: str) -> str:
    """Stands in for the agent under test: a function, a service client, a framework graph."""
    return text.strip().upper()


class ShoutAgent:
    name = "shout"

    async def run(self, task: PreparedTask) -> Trajectory:
        started = time.time()
        source = task.workdir / "input.txt"
        answer = shout(source.read_text()) if source.exists() else ""
        (task.workdir / "output.txt").write_text(answer + "\n")
        step = Event(
            kind="tool_call",
            step=0,
            started_at=started,
            latency_ms=(time.time() - started) * 1000,
            tool="write_file",
            arguments={"path": "output.txt"},
            result=f"wrote {len(answer)} characters",
        )
        return Trajectory(task_id=task.spec.id, agent=self.name, events=[step], final_output=answer)
