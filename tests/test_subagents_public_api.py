"""The vendored tau-subagents extension uses only Tau's public API.

It is the largest extension Tau ships, and the one other extensions copy from.
What it reaches into, they will too, and a change inside Tau then breaks them.
So it imports Tau only through what the extensions guide documents:

- the names in `__all__` of `tau_coding.extensions`;
- the names in `__all__` of `tau_agent`, `tau_ai` and `tau_exec`, and of the
  `tau_agent` submodules that `tau_agent.__all__` lists (`tau_agent.messages`,
  `tau_agent.tools` and so on);
- `CodingSession` and `CodingSessionConfig` from `tau_coding`, which the
  guide shows an extension building a child session with.

`EXCEPTIONS` names the few imports that stay outside it, and why, and
`PRIVATE_ACCESS` the private attributes it reads on objects not its own.
"""

from __future__ import annotations

import ast
import importlib
from collections import Counter
from pathlib import Path
from types import ModuleType

import tau_agent

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "vendor" / "tau-subagents" / "src" / "tau_subagents"

PUBLIC_PACKAGES = ("tau_coding.extensions", "tau_agent", "tau_ai", "tau_exec")
PUBLIC_SUBMODULES = tuple(
    f"tau_agent.{name}"
    for name in tau_agent.__all__
    if isinstance(getattr(tau_agent, name), ModuleType)
)
TAU_CODING_NAMES = frozenset({"CodingSession", "CodingSessionConfig"})

# Modules of tau-subagents, as paths under the package, and the non-public Tau
# modules each may import.
EXCEPTIONS: dict[str, frozenset[str]] = {
    # The background jobs the `jobs` tool lists and the `tau-job` runner keeps
    # are the same files Tau's own local job runner writes; the extension reads
    # and writes that store, so it shares its layout rather than copying it.
    # Making it public would freeze an on-disk format still changing.
    "jobs.py": frozenset({"tau_exec.local_job_store"}),
    "job_run.py": frozenset({"tau_exec.local_jobs"}),
    # The agent strip and conversation viewer are Textual widgets drawn in
    # Tau's own TUI, styled by its theme and keys and reusing its transcript
    # view. The TUI is one frontend among several and has no extension API.
    "ui/controller.py": frozenset({"tau_coding.tui.config"}),
    "ui/strip.py": frozenset({"tau_coding.tui.config"}),
    "ui/viewer.py": frozenset(
        {"tau_coding.tui.config", "tau_coding.tui.state", "tau_coding.tui.widgets"}
    ),
}


# Private attributes read on an object other than `self` or `cls`, as
# (module, expression): the number of times each appears. A new one, or one
# more of these, fails the test, as does one that is gone.
PRIVATE_ACCESS: dict[tuple[str, str], int] = {
    # tau-subagents' own manager, from the function that builds it.
    ("extension.py", "manager._get_settings"): 1,
    ("extension.py", "manager._notify_sources"): 1,
}


def _public_names(module_name: str) -> frozenset[str]:
    module = importlib.import_module(module_name)
    names = getattr(module, "__all__", None)
    if names is None:
        names = [name for name in vars(module) if not name.startswith("_")]
    return frozenset(names)


PUBLIC: dict[str, frozenset[str]] = {
    **{name: _public_names(name) for name in (*PUBLIC_PACKAGES, *PUBLIC_SUBMODULES)},
    "tau_coding": TAU_CODING_NAMES,
}


def tau_imports(source: str) -> set[tuple[str, str | None]]:
    """Return each Tau import in a module's source, as (module, name).

    `import tau_x.y` and `importlib.import_module("tau_x.y")` give name None.
    Relative imports are the package's own.
    """
    found: set[tuple[str, str | None]] = set()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and _called_name(node.func) == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith("tau_")
        ):
            found.add((node.args[0].value, None))
        elif isinstance(node, ast.Import):
            found.update(
                (alias.name, None) for alias in node.names if alias.name.startswith("tau_")
            )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module is not None
            and node.module.startswith("tau_")
        ):
            found.update((node.module, alias.name) for alias in node.names)
    return found


def _called_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def private_access(source: str) -> Counter[str]:
    """Count each private attribute read on an object other than self or cls.

    The expression is the attribute and what it is read on, such as
    `session._harness`. Dunder names are not private.
    """
    found: Counter[str] = Counter()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and not (isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"})
        ):
            found[ast.unparse(node)] += 1
    return found


def non_public(
    imports: set[tuple[str, str | None]], allowed_modules: frozenset[str] = frozenset()
) -> list[str]:
    """Return the imports outside the public API, as `module` or `module.name`."""
    offending: list[str] = []
    for module, name in sorted(imports, key=lambda pair: (pair[0], pair[1] or "")):
        if module in allowed_modules or module.startswith("tau_subagents"):
            continue
        if name is None:
            if module not in PUBLIC or module == "tau_coding":
                offending.append(module)
        elif name not in PUBLIC.get(module, frozenset()):
            offending.append(f"{module}.{name}")
    return offending


def test_tau_subagents_imports_only_the_public_api() -> None:
    modules = sorted(PACKAGE_DIR.rglob("*.py"))
    assert modules, f"found no modules under {PACKAGE_DIR}"

    offenders = {}
    for path in modules:
        relative = path.relative_to(PACKAGE_DIR).as_posix()
        imports = tau_imports(path.read_text(encoding="utf-8"))
        if found := non_public(imports, EXCEPTIONS.get(relative, frozenset())):
            offenders[relative] = found

    assert offenders == {}


def test_tau_subagents_reads_only_the_known_private_attributes() -> None:
    found: dict[tuple[str, str], int] = {}
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        relative = path.relative_to(PACKAGE_DIR).as_posix()
        for expression, count in private_access(path.read_text(encoding="utf-8")).items():
            found[(relative, expression)] = count

    assert found == PRIVATE_ACCESS


def test_each_exception_is_still_needed() -> None:
    # An exception the extension no longer uses would let the next one in
    # unnoticed.
    unused = {}
    for relative, allowed in EXCEPTIONS.items():
        imported = {
            module
            for module, _ in tau_imports((PACKAGE_DIR / relative).read_text(encoding="utf-8"))
        }
        if stale := allowed - imported:
            unused[relative] = sorted(stale)

    assert unused == {}


def test_each_allowed_tau_coding_name_is_still_imported() -> None:
    # The names the extension may import from `tau_coding` itself are listed
    # by hand, so one it stops importing would stay allowed unnoticed.
    imported = {
        name
        for path in PACKAGE_DIR.rglob("*.py")
        for module, name in tau_imports(path.read_text(encoding="utf-8"))
        if module == "tau_coding"
    }

    assert sorted(TAU_CODING_NAMES - imported) == []


def test_the_scan_sees_each_form_of_import() -> None:
    source = (
        "import tau_coding.session\n"
        "from tau_coding.provider_runtime import create_model_provider\n"
        "from tau_coding import CodingSession, load_provider_settings\n"
        "def later():\n"
        "    from tau_exec.local_jobs import spawn\n"
        "if TYPE_CHECKING:\n"
        "    from tau_coding.tui.config import TuiTheme\n"
        "from tau_coding.extensions import LoopAPI\n"
        "from tau_agent.messages import TextContent\n"
        "from tau_exec import Workspace\n"
        "from . import prompts\n"
        "import tau_agent\n"
        "import os\n"
        "importlib.import_module('tau_coding.tui.app')\n"
        "import_module('tau_agent.messages')\n"
    )

    assert non_public(tau_imports(source)) == [
        "tau_coding.load_provider_settings",
        "tau_coding.provider_runtime.create_model_provider",
        "tau_coding.session",
        "tau_coding.tui.app",
        "tau_coding.tui.config.TuiTheme",
        "tau_exec.local_jobs.spawn",
    ]


def test_the_scan_counts_private_attributes_read_on_other_objects() -> None:
    source = (
        "session._harness.config.tools = [t for t in session._harness.config.tools]\n"
        "self._runs\n"
        "cls._registry\n"
        "type(x).__name__\n"
        "manager._get_settings().x\n"
    )

    assert private_access(source) == Counter({"session._harness": 2, "manager._get_settings": 1})
