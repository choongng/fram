"""The TUI holds its session as a `SessionClient`, never as the session itself.

The exit test of the in-process half of P3 (dev-notes/design/disaggregation.md,
section 12): no module of `tau_coding/tui` imports `tau_coding.session`. A
frontend that does can only run beside its session; one that does not runs the
same against a session in another process.

The check reads the syntax tree, so an import inside a function or under
`TYPE_CHECKING` counts too. It does not follow `importlib.import_module`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
FORBIDDEN = "tau_coding.session"
#: The session's classes, whichever module of `tau_coding` hands them out.
FORBIDDEN_NAMES = frozenset({"CodingSession", "CodingSessionConfig"})


def _package_of(importer: str, *, is_package: bool, level: int) -> str:
    """Return the package a relative import of `level` dots starts from."""
    parts = importer.split(".")
    if not is_package:
        parts = parts[:-1]
    return ".".join(parts[: len(parts) - (level - 1)])


def _session_imports(
    source: str, importer: str = "tau_coding.tui.app", *, is_package: bool = False
) -> list[int]:
    """Return the lines of `source` that import the session or its classes.

    `importer` is the dotted name of the module `source` is, which a relative
    import is resolved against.
    """
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                package = _package_of(importer, is_package=is_package, level=node.level)
                module = f"{package}.{module}" if module else package
            names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            if module == "tau_coding" or module.startswith("tau_coding."):
                # A re-export hands out the same class under another module's
                # name, and a star takes whatever the module has.
                reexported = {alias.name for alias in node.names} & (FORBIDDEN_NAMES | {"*"})
                if reexported & FORBIDDEN_NAMES or (reexported and module == "tau_coding"):
                    names.append(FORBIDDEN)
        else:
            continue
        if any(name == FORBIDDEN or name.startswith(FORBIDDEN + ".") for name in names):
            lines.append(node.lineno)
    return lines


def test_the_tui_package_does_not_import_the_session_module() -> None:
    found = {}
    for path in sorted((SRC / "tau_coding" / "tui").rglob("*.py")):
        relative = path.relative_to(SRC)
        is_package = path.name == "__init__.py"
        parts = relative.parent.parts if is_package else relative.with_suffix("").parts
        lines = _session_imports(
            path.read_text(encoding="utf-8"), ".".join(parts), is_package=is_package
        )
        if lines:
            found[relative.as_posix()] = lines
    assert found == {}, f"The TUI reaches its session through SessionClient: {found}"


@pytest.mark.parametrize(
    "source",
    [
        "import tau_coding.session",
        "import tau_coding.session as s",
        "from tau_coding.session import CodingSession",
        "from tau_coding import session",
        "from .. import session",
        "from ..session import CodingSession",
        "from ..session import ModelChoice",
        "from tau_coding import CodingSession",
        "from tau_coding import CodingSessionConfig as Config",
        "from .. import CodingSession",
        "from tau_coding.cli import CodingSession",
        "from tau_coding import *",
        "def f():\n    from tau_coding.session import CodingSession",
        "if TYPE_CHECKING:\n    from tau_coding.session import CodingSession",
    ],
)
def test_the_check_sees_each_way_of_importing_it(source: str) -> None:
    assert _session_imports(source)


def test_a_relative_import_is_resolved_against_the_module_that_makes_it() -> None:
    assert _session_imports("from ...session import x", "tau_coding.tui.themes.dark")
    assert _session_imports("from ...session import x", "tau_coding.tui.themes", is_package=True)
    assert (
        _session_imports("from ..session import x", "tau_coding.tui.themes", is_package=True) == []
    )
    assert _session_imports("from .session import x", "tau_coding.tui", is_package=False)
    assert _session_imports("from .session import x", "tau_coding.tui", is_package=True) == []


@pytest.mark.parametrize(
    "source",
    [
        "from tau_coding.session_client import SessionClient",
        "from tau_coding.session_types import ModelChoice",
        "import tau_coding.session_state",
        "from tau_coding import session_manager",
        "from . import session",
        "from .session import x",
        "from tau_coding import TauResourcePaths",
        "from somewhere_else import CodingSession",
    ],
)
def test_the_check_passes_the_modules_beside_it(source: str) -> None:
    assert _session_imports(source) == []
