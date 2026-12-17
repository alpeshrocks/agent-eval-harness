"""The floor: an agent that does nothing."""

from agent_evals.types import PreparedTask, Trajectory


class NoopAgent:
    """Returns immediately with an empty answer.

    Its success rate is the lower bound for a suite. Any task it passes has a
    grader that does not actually require work, which the starter-suite test
    checks for.
    """

    def __init__(self, name: str = "noop") -> None:
        self.name = name

    async def run(self, task: PreparedTask) -> Trajectory:
        return Trajectory(task_id=task.spec.id, agent=self.name)
