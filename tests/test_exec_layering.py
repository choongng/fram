"""`tau_exec` sits below the rest of Tau and imports none of it.

The package is meant to run on an executor, away from the loop: in another
process, later in a container. Anything it imported from `tau_coding`,
`tau_agent` or `tau_ai` would have to travel with it, and so would any
third-party package it has not declared.

Two checks, because each misses something. Reading the source finds an import
inside a function that has not run. Importing the modules in a fresh interpreter
finds one made by a call, which the source scan cannot see.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import tau_exec

PACKAGE_DIR = Path(tau_exec.__file__).resolve().parent

# Third-party packages `tau_exec` may import, by the name they are imported
# under. Pillow (`PIL`) is there for `tau_exec.image_processing`: the `read`
# tool shrinks an image where the file is, so the bytes that travel to the loop
# are the ones a model is sent.
# `tau_exec.remote` serves a workspace over `tau_wire`, which sits below this
# package, imports nothing of Tau, and brings `cbor2` (`_cbor2` is its
# compiled half).
DECLARED_DEPENDENCIES: frozenset[str] = frozenset({"PIL", "cbor2", "_cbor2"})
ALLOWED_ROOTS = sys.stdlib_module_names | DECLARED_DEPENDENCIES | {"tau_exec", "tau_wire"}
# The kernel script is copied into the workspace and run by the workspace's own
# Python, which must have IPython; Tau never imports these where it runs, and
# imports them only inside the functions the kernel calls.
KERNEL_ONLY: dict[str, frozenset[str]] = {
    "ipython_kernel.py": frozenset({"IPython", "traitlets"}),
}


def imported_roots(source: str) -> set[str]:
    """Return the top-level name of every absolute import in a module's source."""
    roots: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            roots.add(node.module.split(".")[0])
    return roots


def test_tau_exec_imports_only_the_standard_library_its_dependencies_and_itself() -> None:
    modules = sorted(PACKAGE_DIR.rglob("*.py"))
    assert modules, "found no modules under tau_exec"

    offenders = {
        path.relative_to(PACKAGE_DIR).as_posix(): sorted(foreign)
        for path in modules
        if (
            foreign := imported_roots(path.read_text(encoding="utf-8"))
            - ALLOWED_ROOTS
            - KERNEL_ONLY.get(path.relative_to(PACKAGE_DIR).as_posix(), frozenset())
        )
    }

    assert offenders == {}


def test_the_scan_sees_each_form_of_import() -> None:
    source = (
        "import tau_coding.tools\n"
        "from tau_agent.messages import TextContent\n"
        "def later():\n"
        "    import httpx2\n"
        "from . import workspace\n"
        "from tau_exec.workspace import Workspace\n"
        "import os.path\n"
    )

    assert imported_roots(source) - ALLOWED_ROOTS == {"tau_coding", "tau_agent", "httpx2"}


def loaded_roots(module_names: list[str], *, search_path: Path | None = None) -> set[str]:
    """Import modules in a fresh interpreter and return the roots that loaded.

    Only what the imports themselves brought in is counted, not what the
    interpreter had loaded to start up.
    """
    probe = (
        "import importlib, json, sys\n"
        "names, search_path = json.loads(sys.argv[1])\n"
        "if search_path is not None:\n"
        "    sys.path.insert(0, search_path)\n"
        "before = set(sys.modules)\n"
        "for name in names:\n"
        "    importlib.import_module(name)\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in set(sys.modules) - before})))\n"
    )
    arguments = json.dumps([module_names, None if search_path is None else str(search_path)])

    loaded = subprocess.run(
        [sys.executable, "-c", probe, arguments], capture_output=True, text=True, check=True
    )

    return set(json.loads(loaded.stdout))


def test_importing_all_of_tau_exec_loads_only_what_it_may() -> None:
    # The scan above reads `import` statements. This sees what they, and any
    # `importlib.import_module` or `__import__` call run at import time, load.
    names = sorted(
        path.relative_to(PACKAGE_DIR.parent).with_suffix("").as_posix().replace("/", ".")
        for path in PACKAGE_DIR.rglob("*.py")
        if path.name != "__init__.py"
    )

    roots = loaded_roots(["tau_exec", *names])

    assert "tau_exec" in roots
    assert roots - ALLOWED_ROOTS == set()


def test_the_probe_sees_an_import_made_by_a_call(tmp_path: Path) -> None:
    (tmp_path / "sneaky_module.py").write_text(
        'import importlib\nimportlib.import_module("tau_agent")\n__import__("tau_ai")\n',
        encoding="utf-8",
    )

    roots = loaded_roots(["sneaky_module"], search_path=tmp_path)

    assert {"tau_agent", "tau_ai"} <= roots - ALLOWED_ROOTS
