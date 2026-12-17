"""Task environments: an isolated working directory per trial, optionally in Docker.

The agent always sees a host directory (``PreparedTask.workdir``). When a task
declares an image, that directory is bind-mounted at ``/workspace`` in a
container that lives for the trial, and setup commands, command checks and the
reference agents' ``run_python`` tool execute inside it. Keeping the directory
on the host means file checks and trajectory capture are identical in both
modes.
"""

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agent_evals.types import EnvironmentSpec, PreparedTask, Task

SETUP_TIMEOUT_SECONDS = 300.0
OUTPUT_LIMIT_CHARS = 100_000
CONTAINER_WORKDIR = "/workspace"
_PYTHON_ALIASES = frozenset({"python", "python3"})


class EnvironmentSetupError(RuntimeError):
    """The environment for a trial could not be prepared."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def describe(self, limit: int = 2000) -> str:
        """Short human-readable account of a failure, for grader details."""
        status = "timed out" if self.timed_out else f"exit code {self.returncode}"
        tail = (self.stderr or self.stdout).strip()[-limit:]
        return f"{status}: {tail}" if tail else status


class CommandRunner(Protocol):
    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        timeout: float,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult: ...


def _clip(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT_CHARS:
        return text
    return text[:OUTPUT_LIMIT_CHARS] + f"\n[truncated {len(text) - OUTPUT_LIMIT_CHARS} characters]"


def run_command(
    argv: Sequence[str],
    *,
    cwd: Path | None,
    timeout: float,
    env: Mapping[str, str] | None = None,
) -> CommandResult:
    """Run an argument vector, never a shell string, and kill its whole process group on timeout."""
    if not argv:
        return CommandResult(127, "", "empty command")
    try:
        process = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except OSError as exc:
        return CommandResult(127, "", f"cannot execute {argv[0]!r}: {exc}")
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        return CommandResult(-9, _clip(stdout), _clip(stderr), timed_out=True)
    return CommandResult(process.returncode, _clip(stdout), _clip(stderr))


def local_argv(argv: Sequence[str]) -> list[str]:
    """Map ``python`` and ``python3`` to the interpreter running the harness.

    Suites say ``python`` so that they are portable; on the host that name may
    be missing or may be a different interpreter from the one the harness and
    its dependencies were installed into.
    """
    command = list(argv)
    if command and command[0] in _PYTHON_ALIASES:
        command[0] = sys.executable
    return command


def local_env() -> dict[str, str]:
    env = dict(os.environ)
    interpreter_dir = str(Path(sys.executable).parent)
    env["PATH"] = interpreter_dir + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def safe_join(root: Path, relative: str) -> Path:
    """Resolve ``relative`` under ``root`` and refuse anything that escapes it."""
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"path must be relative and non-empty: {relative!r}")
    root_resolved = root.resolve()
    target = (root_resolved / relative).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ValueError(f"path escapes the working directory: {relative!r}")
    return target


def resolve_fixtures(
    spec: EnvironmentSpec, task_file: Path | None, suite_root: Path | None
) -> Path | None:
    """Locate the fixture directory.

    The contract says "relative to the task file". The suite root is accepted as
    a fallback because ``fixtures/<name>`` is the natural thing to write when the
    suite layout already has a top-level ``fixtures/`` directory.
    """
    if spec.fixtures is None:
        return None
    bases = [p for p in (task_file.parent if task_file else None, suite_root) if p is not None]
    for base in bases:
        candidate = (base / spec.fixtures).resolve()
        if candidate.is_dir():
            return candidate
    searched = ", ".join(str(b) for b in bases) or "no base directory"
    raise EnvironmentSetupError(f"fixtures directory {spec.fixtures!r} not found under {searched}")


def materialise_files(spec: EnvironmentSpec, workdir: Path, fixtures_dir: Path | None) -> None:
    """Copy fixtures, then write inline files (inline files win on conflict)."""
    workdir.mkdir(parents=True, exist_ok=True)
    if fixtures_dir is not None:
        shutil.copytree(fixtures_dir, workdir, dirs_exist_ok=True, symlinks=False)
    for relative, content in spec.files.items():
        try:
            target = safe_join(workdir, relative)
        except ValueError as exc:
            raise EnvironmentSetupError(str(exc)) from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def container_name(run_id: str, task_id: str, trial: int) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", f"{run_id}-{task_id}-{trial}").strip("-.")
    return f"evals-{slug}"[:120]


def docker_available(runner: CommandRunner = run_command) -> bool:
    if shutil.which("docker") is None:
        return False
    return runner(["docker", "info", "--format", "{{.ServerVersion}}"], cwd=None, timeout=15).ok


def docker_run_argv(image: str, name: str, workdir: Path) -> list[str]:
    network = os.environ.get("EVALS_DOCKER_NETWORK", "none")
    return [
        "docker",
        "run",
        "--detach",
        "--rm",
        "--name",
        name,
        "--network",
        network,
        "--volume",
        f"{workdir.resolve()}:{CONTAINER_WORKDIR}",
        "--workdir",
        CONTAINER_WORKDIR,
        "--entrypoint",
        "sleep",
        image,
        "infinity",
    ]


def docker_exec_argv(name: str, argv: Sequence[str]) -> list[str]:
    return ["docker", "exec", "--workdir", CONTAINER_WORKDIR, name, *argv]


def exec_in(
    workdir: Path,
    container: str | None,
    argv: Sequence[str],
    *,
    timeout: float,
    runner: CommandRunner = run_command,
) -> CommandResult:
    """Run a command in the trial environment, local or containerised."""
    if container is not None:
        return runner(docker_exec_argv(container, argv), cwd=None, timeout=timeout)
    return runner(local_argv(argv), cwd=workdir, timeout=timeout, env=local_env())


def exec_in_task(
    task: PreparedTask,
    argv: Sequence[str],
    *,
    timeout: float,
    runner: CommandRunner = run_command,
) -> CommandResult:
    """Public helper for agents and custom checks: run ``argv`` where the task lives."""
    return exec_in(task.workdir, task.container, argv, timeout=timeout, runner=runner)


class TrialEnvironment:
    """A prepared working directory, plus its container when the task uses one."""

    def __init__(self, workdir: Path, container: str | None, runner: CommandRunner) -> None:
        self.workdir = workdir
        self.container = container
        self._runner = runner

    def exec(self, argv: Sequence[str], *, timeout: float) -> CommandResult:
        return exec_in(self.workdir, self.container, argv, timeout=timeout, runner=self._runner)

    def close(self) -> None:
        if self.container is not None:
            self._runner(["docker", "rm", "--force", self.container], cwd=None, timeout=60)
            self.container = None


def open_environment(
    task: Task,
    workdir: Path,
    *,
    fixtures_dir: Path | None = None,
    container: str | None = None,
    use_docker: bool = True,
    runner: CommandRunner = run_command,
) -> TrialEnvironment:
    """Materialise files, start the container if one is declared, and run setup commands.

    Raises ``EnvironmentSetupError`` with the failing command's output; a
    half-built environment is torn down before the error propagates.
    """
    materialise_files(task.environment, workdir, fixtures_dir)
    image = task.environment.image if use_docker else None
    started: str | None = None
    if image is not None:
        if container is None:
            raise EnvironmentSetupError("a container name is required for a task with an image")
        if not docker_available(runner):
            raise EnvironmentSetupError(
                f"task {task.id!r} needs Docker image {image!r} but no Docker daemon is reachable; "
                "start Docker or pass --ignore-images to run in a local directory"
            )
        result = runner(docker_run_argv(image, container, workdir), cwd=None, timeout=300)
        if not result.ok:
            raise EnvironmentSetupError(f"docker run failed for {image!r}: {result.describe()}")
        started = container
    environment = TrialEnvironment(workdir, started, runner)
    for argv in task.environment.setup:
        result = environment.exec(argv, timeout=SETUP_TIMEOUT_SECONDS)
        if not result.ok:
            environment.close()
            raise EnvironmentSetupError(f"setup command {argv!r} failed: {result.describe()}")
    return environment
