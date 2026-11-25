"""Finding the extensions in a directory, wherever that directory is read.

The loop finds the extensions in the user's directory and in an explicit
path; the executor process finds a project's, in the workspace (see
`tau_exec.extension_host`). Both find them by the same rules, which live
here so that the two cannot drift apart:

- a ``.py`` file is an extension named for its stem;
- a directory whose ``pyproject.toml`` lists entry files under
  ``[tool.tau] extensions`` holds those extensions, each loaded as a package;
- any other directory with an ``extension.py`` is one extension, named for
  the directory and loaded as a package;
- a name that starts with ``_`` or ``.`` is skipped.

What is found is not imported here.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True, slots=True)
class FoundExtension:
    """An extension's entry file, and the directory it is a package of, if any."""

    name: str
    path: Path
    package_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class DiscoveryProblem:
    """Something wrong with a directory's extensions that did not stop the rest."""

    path: Path
    message: str
    severity: Severity = "warning"


def discover_in_directory(
    directory: Path, problems: list[DiscoveryProblem]
) -> Iterator[FoundExtension]:
    """Yield the extensions in `directory`, in name order, and note its problems."""
    if not directory.is_dir():
        return
    for path in sorted(directory.iterdir(), key=lambda item: item.name):
        if path.name.startswith(("_", ".")):
            continue
        if path.is_file() and path.suffix == ".py":
            yield FoundExtension(name=path.stem, path=path)
        elif path.is_dir():
            declared = manifest_entries(path, problems)
            if declared:
                yield from declared
                continue
            entry_file = path / "extension.py"
            if entry_file.is_file():
                yield FoundExtension(name=path.name, path=entry_file, package_dir=path)


def manifest_entries(directory: Path, problems: list[DiscoveryProblem]) -> list[FoundExtension]:
    """Resolve entry files declared in `<dir>/pyproject.toml` under `[tool.tau]`.

    Pi's loader resolves a directory's `package.json` `pi.extensions` field
    before falling back to the `index.ts` convention ("complex packages must
    use package.json manifest"); `tool.tau.extensions` is the Python-shaped
    equivalent. An empty result means "no usable manifest" and callers fall
    back to the `extension.py` convention.
    """
    manifest = directory / "pyproject.toml"
    if not manifest.is_file():
        return []
    try:
        with manifest.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        problems.append(DiscoveryProblem(manifest, f"could not parse pyproject.toml: {exc}"))
        return []
    tool_table = data.get("tool")
    tau_table = tool_table.get("tau") if isinstance(tool_table, dict) else None
    declared = tau_table.get("extensions") if isinstance(tau_table, dict) else None
    if declared is None:
        return []
    if not isinstance(declared, list) or not all(isinstance(item, str) for item in declared):
        problems.append(
            DiscoveryProblem(
                manifest, "`tool.tau.extensions` must be a list of file paths", "error"
            )
        )
        return []
    entries: list[FoundExtension] = []
    for item in declared:
        entry_file = directory / item
        if not entry_file.is_file():
            problems.append(
                DiscoveryProblem(
                    manifest, f"declared extension entry does not exist: {item}", "error"
                )
            )
            continue
        # Manifest entries always load as packages: the manifest exists to
        # point at structured layouts (e.g. src/<pkg>/extension.py), where
        # sibling modules must stay reachable through relative imports.
        name = entry_file.parent.name if entry_file.stem == "extension" else entry_file.stem
        entries.append(FoundExtension(name=name, path=entry_file, package_dir=entry_file.parent))
    return entries


__all__ = [
    "DiscoveryProblem",
    "FoundExtension",
    "discover_in_directory",
    "manifest_entries",
]
