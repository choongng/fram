"""`tau_wire` is the bottom layer: it imports nothing else of Tau's.

A supervisor or an in-sandbox tool must be able to use the wire alone, so the
package may import the standard library, `cbor2`, and itself. The two checks
are those of `test_exec_layering.py`: one reads the source, one imports the
modules in a fresh interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import tau_wire
from test_exec_layering import imported_roots, loaded_roots

PACKAGE_DIR = Path(tau_wire.__file__).resolve().parent
ALLOWED_ROOTS = sys.stdlib_module_names | {"cbor2", "tau_wire"}
# What `cbor2` itself loads is its own affair.
CBOR2_INTERNALS = {"_cbor2"}


def test_tau_wire_imports_only_the_standard_library_cbor2_and_itself() -> None:
    modules = sorted(PACKAGE_DIR.rglob("*.py"))
    assert modules, "found no modules under tau_wire"

    offenders = {
        path.relative_to(PACKAGE_DIR).as_posix(): sorted(foreign)
        for path in modules
        if (foreign := imported_roots(path.read_text(encoding="utf-8")) - ALLOWED_ROOTS)
    }

    assert offenders == {}


def test_importing_all_of_tau_wire_loads_only_what_it_may() -> None:
    names = sorted(
        path.relative_to(PACKAGE_DIR.parent).with_suffix("").as_posix().replace("/", ".")
        for path in PACKAGE_DIR.rglob("*.py")
        if path.name != "__init__.py"
    )

    roots = loaded_roots(["tau_wire", *names])

    assert "tau_wire" in roots
    assert roots - ALLOWED_ROOTS - CBOR2_INTERNALS == set()
