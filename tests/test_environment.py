import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from agent_evals import EnvironmentSpec, GraderSpec, PreparedTask, Task, exec_in_task
from agent_evals.environment import (
    CommandResult,
    EnvironmentSetupError,
    container_name,
    docker_available,
    docker_exec_argv,
    local_argv,
    materialise_files,
    open_environment,
    resolve_fixtures,
    run_command,
    safe_join,
)


def make_task(**environment: object) -> Task:
    return Task(
        id="t",
        category="c",
        instruction="i",
        environment=EnvironmentSpec.model_validate(environment),
        grader=GraderSpec(type="match", config={"expected": "x"}),
    )


class FakeRunner:
    """Records argument vectors and answers from a script."""

    def __init__(self, results: Mapping[str, CommandResult] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.results = dict(results or {})

    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        timeout: float,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        self.calls.append(list(argv))
        key = " ".join(argv[:2])
        return self.results.get(key, CommandResult(0, "", ""))


def test_materialise_copies_fixtures_then_inline_files(tmp_path: Path) -> None:
    fixtures = tmp_path / "fx"
    (fixtures / "sub").mkdir(parents=True)
    (fixtures / "sub" / "a.txt").write_text("fixture", encoding="utf-8")
    (fixtures / "b.txt").write_text("fixture", encoding="utf-8")
    spec = EnvironmentSpec(files={"b.txt": "inline", "deep/c.txt": "c"})
    workdir = tmp_path / "w"
    materialise_files(spec, workdir, fixtures)
    assert (workdir / "sub" / "a.txt").read_text() == "fixture"
    assert (workdir / "b.txt").read_text() == "inline"
    assert (workdir / "deep" / "c.txt").read_text() == "c"


@pytest.mark.parametrize("bad", ["../x", "/etc/passwd", "a/../../x", ""])
def test_paths_cannot_escape_the_workdir(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="path"):
        safe_join(tmp_path, bad)
    with pytest.raises(EnvironmentSetupError):
        materialise_files(EnvironmentSpec(files={bad: "x"}), tmp_path / "w", None)


def test_safe_join_refuses_symlink_escapes(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    workdir = tmp_path / "w"
    workdir.mkdir()
    (workdir / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        safe_join(workdir, "link/secret.txt")
    assert safe_join(workdir, "ok/file.txt") == workdir.resolve() / "ok" / "file.txt"


def test_resolve_fixtures_prefers_the_task_file_directory(tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    (suite / "tasks" / "fx").mkdir(parents=True)
    (suite / "fx").mkdir()
    spec = EnvironmentSpec(fixtures="fx")
    task_file = suite / "tasks" / "t.yaml"
    assert resolve_fixtures(spec, task_file, suite) == (suite / "tasks" / "fx").resolve()
    shutil.rmtree(suite / "tasks" / "fx")
    assert resolve_fixtures(spec, task_file, suite) == (suite / "fx").resolve()
    assert resolve_fixtures(EnvironmentSpec(), task_file, suite) is None
    with pytest.raises(EnvironmentSetupError, match="not found"):
        resolve_fixtures(EnvironmentSpec(fixtures="nope"), task_file, suite)


def test_setup_commands_run_in_the_workdir_as_argv(tmp_path: Path) -> None:
    code = "import pathlib; pathlib.Path('made.txt').write_text('by setup')"
    task = make_task(files={"a.txt": "a"}, setup=[["python", "-c", code]])
    environment = open_environment(task, tmp_path / "w")
    assert (tmp_path / "w" / "made.txt").read_text() == "by setup"
    assert environment.container is None
    environment.close()


def test_failing_setup_raises_with_the_command_output(tmp_path: Path) -> None:
    task = make_task(setup=[["python", "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]])
    with pytest.raises(EnvironmentSetupError, match=r"exit code 3: boom"):
        open_environment(task, tmp_path / "w")


def test_run_command_reports_missing_binaries_and_timeouts(tmp_path: Path) -> None:
    missing = run_command(["definitely-not-a-binary-xyz"], cwd=tmp_path, timeout=5)
    assert missing.returncode == 127
    assert not missing.ok
    assert run_command([], cwd=tmp_path, timeout=5).returncode == 127
    slow = run_command(
        [sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, timeout=0.3
    )
    assert slow.timed_out
    assert not slow.ok
    assert "timed out" in slow.describe()


def test_python_alias_maps_to_the_running_interpreter() -> None:
    assert local_argv(["python", "-V"]) == [sys.executable, "-V"]
    assert local_argv(["python3", "x.py"])[0] == sys.executable
    assert local_argv(["git", "status"]) == ["git", "status"]


def test_exec_in_task_runs_locally_or_in_the_container(tmp_path: Path) -> None:
    task = make_task()
    local = PreparedTask(spec=task, workdir=tmp_path, trial=0, seed=0)
    result = exec_in_task(local, ["python", "-c", "import os; print(os.getcwd())"], timeout=20)
    assert Path(result.stdout.strip()).resolve() == tmp_path.resolve()

    runner = FakeRunner()
    contained = PreparedTask(spec=task, workdir=tmp_path, trial=0, seed=0, container="evals-x")
    exec_in_task(contained, ["python", "-c", "print(1)"], timeout=20, runner=runner)
    assert runner.calls == [docker_exec_argv("evals-x", ["python", "-c", "print(1)"])]
    assert runner.calls[0][:5] == ["docker", "exec", "--workdir", "/workspace", "evals-x"]


def test_docker_environment_lifecycle_with_a_fake_daemon(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/docker")
    runner = FakeRunner()
    task = make_task(image="python:3.12-slim", files={"a.txt": "a"}, setup=[["python", "-V"]])
    environment = open_environment(task, tmp_path / "w", container="evals-run-t-0", runner=runner)
    assert environment.container == "evals-run-t-0"
    assert (tmp_path / "w" / "a.txt").exists()
    info, run, setup = runner.calls
    assert info[:2] == ["docker", "info"]
    assert run[:2] == ["docker", "run"]
    assert f"{(tmp_path / 'w').resolve()}:/workspace" in run
    assert run[run.index("--network") + 1] == "none"
    assert run[-2:] == ["python:3.12-slim", "infinity"]
    assert setup == ["docker", "exec", "--workdir", "/workspace", "evals-run-t-0", "python", "-V"]
    environment.close()
    assert runner.calls[-1] == ["docker", "rm", "--force", "evals-run-t-0"]
    environment.close()
    assert len(runner.calls) == 4


def test_docker_failures_are_setup_errors(tmp_path: Path, monkeypatch) -> None:
    task = make_task(image="python:3.12-slim", setup=[["false"]])
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(EnvironmentSetupError, match="no Docker daemon is reachable"):
        open_environment(task, tmp_path / "a", container="c", runner=FakeRunner())

    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/docker")
    failing_run = FakeRunner({"docker run": CommandResult(125, "", "pull access denied")})
    with pytest.raises(EnvironmentSetupError, match="pull access denied"):
        open_environment(task, tmp_path / "b", container="c", runner=failing_run)

    failing_setup = FakeRunner({"docker exec": CommandResult(1, "", "nope")})
    with pytest.raises(EnvironmentSetupError, match="setup command"):
        open_environment(task, tmp_path / "c", container="c", runner=failing_setup)
    assert failing_setup.calls[-1][:2] == ["docker", "rm"]


def test_ignore_images_falls_back_to_a_local_directory(tmp_path: Path) -> None:
    task = make_task(image="python:3.12-slim", files={"a.txt": "a"})
    environment = open_environment(task, tmp_path / "w", use_docker=False, runner=FakeRunner())
    assert environment.container is None


def test_container_names_are_docker_safe() -> None:
    name = container_name("2026 run/1", "Human Eval/0", 3)
    assert name == "evals-2026-run-1-Human-Eval-0-3"
    assert len(container_name("r" * 200, "t", 0)) <= 120


@pytest.mark.docker
def test_real_container_round_trip(tmp_path: Path) -> None:
    if not docker_available():
        pytest.skip("no Docker daemon is reachable")
    task = make_task(
        image="python:3.12-slim",
        files={"in.txt": "41"},
        setup=[["python", "-c", "open('out.txt','w').write(str(int(open('in.txt').read())+1))"]],
    )
    environment = open_environment(task, tmp_path / "w", container=container_name("pytest", "t", 0))
    try:
        assert (tmp_path / "w" / "out.txt").read_text() == "42"
        assert environment.exec(["cat", "out.txt"], timeout=30).stdout == "42"
    finally:
        environment.close()
