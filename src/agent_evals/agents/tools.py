"""The four tools shared by the reference agents, confined to the trial directory.

Failures are returned as data (``ToolResult.is_error``), never raised: a model
has to be able to read the error and try again, and the trajectory has to
record it.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from agent_evals.environment import CommandRunner, exec_in_task, run_command, safe_join
from agent_evals.types import PreparedTask

MAX_RESULT_CHARS = 20_000
DEFAULT_PYTHON_TIMEOUT = 60.0


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolSchema:
    name: str
    description: str
    input_schema: dict[str, Any]


def _object(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


TOOL_SCHEMAS: tuple[ToolSchema, ...] = (
    ToolSchema(
        "read_file",
        "Read a UTF-8 text file from the working directory. Use it before editing a file and "
        "to inspect inputs. The path is relative to the working directory.",
        _object({"path": {"type": "string", "description": "Relative file path"}}, ["path"]),
    ),
    ToolSchema(
        "write_file",
        "Create or overwrite a UTF-8 text file in the working directory. Parent directories "
        "are created. The whole content is replaced, so include everything the file should hold.",
        _object(
            {
                "path": {"type": "string", "description": "Relative file path"},
                "content": {"type": "string", "description": "Full new content of the file"},
            },
            ["path", "content"],
        ),
    ),
    ToolSchema(
        "list_dir",
        "List the entries of a directory in the working directory. Directories end with '/'. "
        "Use '.' for the working directory itself.",
        _object({"path": {"type": "string", "description": "Relative directory path"}}, ["path"]),
    ),
    ToolSchema(
        "run_python",
        "Run Python source code with the working directory as the current directory and "
        "return its exit code, standard output and standard error. Only the standard library "
        "is guaranteed. Use it to compute, transform files, query SQLite or run tests.",
        _object(
            {"code": {"type": "string", "description": "Python source code to execute"}}, ["code"]
        ),
    ),
)
TOOL_NAMES: tuple[str, ...] = tuple(schema.name for schema in TOOL_SCHEMAS)


def _clip(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + f"\n[truncated {len(text) - MAX_RESULT_CHARS} characters]"


class Toolbox:
    """Executes tool calls for one trial."""

    def __init__(
        self,
        task: PreparedTask,
        *,
        runner: CommandRunner = run_command,
        python_timeout: float = DEFAULT_PYTHON_TIMEOUT,
    ) -> None:
        self._task = task
        self._runner = runner
        self._python_timeout = python_timeout
        self._handlers: dict[str, Callable[[Mapping[str, Any]], ToolResult]] = {
            "read_file": self._read_file,
            "write_file": self._write_file,
            "list_dir": self._list_dir,
            "run_python": self._run_python,
        }

    def call(self, name: str, arguments: Mapping[str, Any] | None) -> ToolResult:
        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult(
                f"unknown tool {name!r}; available tools: {', '.join(TOOL_NAMES)}", True
            )
        if not isinstance(arguments, Mapping):
            return ToolResult("invalid arguments: expected a JSON object", True)
        schema = next(s for s in TOOL_SCHEMAS if s.name == name).input_schema
        for key in schema["required"]:
            if key not in arguments:
                return ToolResult(f"invalid arguments: missing required argument {key!r}", True)
            if not isinstance(arguments[key], str):
                return ToolResult(f"invalid arguments: {key!r} must be a string", True)
        unexpected = sorted(set(arguments) - set(schema["properties"]))
        if unexpected:
            return ToolResult(f"invalid arguments: unexpected argument {unexpected[0]!r}", True)
        try:
            return handler(arguments)
        except ValueError as exc:  # path confinement
            return ToolResult(f"invalid arguments: {exc}", True)
        except OSError as exc:
            return ToolResult(f"{type(exc).__name__}: {exc.strerror or exc}", True)

    def _read_file(self, arguments: Mapping[str, Any]) -> ToolResult:
        target = safe_join(self._task.workdir, arguments["path"])
        if not target.is_file():
            return ToolResult(f"file not found: {arguments['path']}", True)
        return ToolResult(_clip(target.read_text(encoding="utf-8", errors="replace")))

    def _write_file(self, arguments: Mapping[str, Any]) -> ToolResult:
        target = safe_join(self._task.workdir, arguments["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(arguments["content"], encoding="utf-8")
        return ToolResult(f"wrote {len(arguments['content'])} characters to {arguments['path']}")

    def _list_dir(self, arguments: Mapping[str, Any]) -> ToolResult:
        relative = arguments["path"]
        target = (
            self._task.workdir.resolve()
            if relative in (".", "")
            else safe_join(self._task.workdir, relative)
        )
        if not target.is_dir():
            return ToolResult(f"directory not found: {relative}", True)
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return ToolResult("\n".join(entries) if entries else "(empty directory)")

    def _run_python(self, arguments: Mapping[str, Any]) -> ToolResult:
        result = exec_in_task(
            self._task,
            ["python", "-c", arguments["code"]],
            timeout=self._python_timeout,
            runner=self._runner,
        )
        status = "timed out" if result.timed_out else f"exit code {result.returncode}"
        parts = [status]
        if result.stdout:
            parts.append("stdout:\n" + result.stdout.rstrip())
        if result.stderr:
            parts.append("stderr:\n" + result.stderr.rstrip())
        return ToolResult(_clip("\n".join(parts)), not result.ok)
