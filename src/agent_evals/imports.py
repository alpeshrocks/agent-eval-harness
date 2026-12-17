"""Resolve ``package.module:attribute`` and ``path/file.py:attribute`` specifications.

Agents, custom checks and judges all arrive as strings on the command line or in
task files. They are resolved in one place so the rules (and the error messages)
are the same everywhere.
"""

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any


class SpecError(ValueError):
    """A specification string could not be parsed or resolved."""


def ensure_on_path(directory: Path) -> None:
    """Make ``directory`` importable.

    A console script does not put the current directory on ``sys.path``, yet
    consumer repositories keep their adapter in ``evals/adapter.py`` and refer to
    it as ``evals.adapter:factory``.
    """
    text = str(directory.resolve())
    if text not in sys.path:
        sys.path.insert(0, text)


def split_spec(spec: str) -> tuple[str, str]:
    module, sep, attribute = spec.rpartition(":")
    if not sep or not module or not attribute:
        raise SpecError(f"expected 'package.module:name' or 'path/file.py:name', got {spec!r}")
    return module, attribute


def _load_file(path: Path) -> Any:
    name = "agent_evals_dyn_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if name in sys.modules:
        return sys.modules[name]
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise SpecError(f"cannot load a module from {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    try:
        module_spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _import_dotted(name: str, base_dirs: tuple[Path, ...]) -> Any:
    """Import ``name``, looking for its top-level package beside the suite when needed.

    Consumer repositories keep ``evals/adapter.py`` next to ``evals/suites/``
    and refer to it as ``evals.adapter``. That only imports when the repository
    root is on ``sys.path``, which is not the case for a console script or a
    run started from another directory. So on failure the current directory and
    every ancestor of the suite are searched for the top-level package.
    """
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as first:
        top = name.split(".", 1)[0]
        if first.name not in (top, name):
            raise  # the module was found; one of its own imports is missing
        starts = [Path.cwd(), *base_dirs]
        candidates = [d for start in starts for d in (start.resolve(), *start.resolve().parents)]
        for directory in dict.fromkeys(candidates):
            if (directory / top).is_dir() or (directory / f"{top}.py").is_file():
                ensure_on_path(directory)
                importlib.invalidate_caches()
                try:
                    return importlib.import_module(name)
                except ModuleNotFoundError:
                    continue
        raise


def resolve(spec: str, *, base_dirs: tuple[Path, ...] = ()) -> Any:
    """Return the object named by ``spec``.

    A module part that ends in ``.py`` is loaded from a file, looked up relative
    to each of ``base_dirs`` and then the current directory. Anything else is
    imported as a dotted module name.
    """
    module_part, attribute = split_spec(spec)
    module: Any
    if module_part.endswith(".py"):
        candidates = [Path(module_part)] if Path(module_part).is_absolute() else []
        candidates += [base / module_part for base in base_dirs]
        candidates.append(Path.cwd() / module_part)
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise SpecError(f"file {module_part!r} not found for specification {spec!r}")
        module = _load_file(found.resolve())
    else:
        try:
            module = _import_dotted(module_part, base_dirs)
        except ImportError as exc:
            raise SpecError(f"cannot import module {module_part!r}: {exc}") from exc
    target = module
    for part in attribute.split("."):
        try:
            target = getattr(target, part)
        except AttributeError as exc:
            raise SpecError(f"module {module_part!r} has no attribute {attribute!r}") from exc
    return target
