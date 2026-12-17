"""Print the conditions under which the measured results were produced."""

import platform
import sys
from importlib.metadata import version

import agent_evals


def main() -> None:
    lines = [
        f"harness: agent-eval-harness {agent_evals.__version__}",
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.system()} {platform.release()} {platform.machine()}",
        f"processor: {platform.processor() or 'unknown'}",
        f"pydantic: {version('pydantic')}",
        "agents: built-in reference agents (oracle, noop, noisy); no model was called",
        "suite: suites/starter, 36 tasks, 5 trials, seed 0, 4 workers, local environments",
    ]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
