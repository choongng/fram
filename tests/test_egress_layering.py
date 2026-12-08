"""`tau_egress` is the standard library alone, and imports nothing of Tau.

It runs as a process of its own with an empty environment, apart from Tau and
the credentials Tau holds, and on an exit host where nothing else of Tau's is.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import tau_egress
from test_exec_layering import imported_roots

PACKAGE_DIR = Path(tau_egress.__file__).resolve().parent


def test_tau_egress_imports_only_the_standard_library_and_itself() -> None:
    modules = sorted(PACKAGE_DIR.rglob("*.py"))
    assert len(modules) > 3
    allowed = sys.stdlib_module_names | {"tau_egress"}
    offenders = {
        path.name: sorted(foreign)
        for path in modules
        if (foreign := imported_roots(path.read_text(encoding="utf-8")) - allowed)
    }
    assert offenders == {}


def test_importing_every_module_loads_nothing_else() -> None:
    names = sorted(f"tau_egress.{path.stem}" for path in PACKAGE_DIR.glob("[!_]*.py"))
    # Less what the interpreter loaded before it (a `sitecustomize`, say).
    script = (
        "import sys\n"
        "before = {m.split('.')[0] for m in sys.modules}\n"
        "import importlib, json\n"
        f"for name in {names!r}: importlib.import_module(name)\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in sys.modules} - before)))\n"
    )
    ran = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, check=True
    )
    loaded = set(json.loads(ran.stdout)) - sys.stdlib_module_names - {"tau_egress"}
    assert {name for name in loaded if not name.startswith("_")} == set()
