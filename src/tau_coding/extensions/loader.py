"""Extension discovery and module loading."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import EntryPoint, entry_points
from importlib.util import module_from_spec, spec_from_file_location
from inspect import iscoroutinefunction
from pathlib import Path
from types import ModuleType
from typing import Literal

from tau_coding.extension_settings import read_extension_switches
from tau_coding.resources import ResourceDiagnostic, TauResourcePaths
from tau_exec.extension_discovery import (
    DiscoveryProblem,
    discover_in_directory,
    manifest_entries,
)

# An extension module defines one entry point for each place its code runs. A
# module may define any of the three; each is called with that place's API.
LOOP_ENTRY_ATTRIBUTE = "setup_loop"
EXECUTOR_ENTRY_ATTRIBUTE = "setup_executor"
FRONTEND_ENTRY_ATTRIBUTE = "setup_frontend"
ENTRY_ATTRIBUTES = (EXECUTOR_ENTRY_ATTRIBUTE, LOOP_ENTRY_ATTRIBUTE, FRONTEND_ENTRY_ATTRIBUTE)
# An extension loaded from a file names the files beside it, other than its
# Python source, that its `setup_executor` reads: patterns relative to its
# directory, sent with the source to an executor process in a sandbox.
EXECUTOR_FILES_ATTRIBUTE = "EXECUTOR_FILES"
_MODULE_NAME_PREFIX = "tau_extension"
# Installed distributions declare extensions under this entry-point group, each
# naming the module that defines the entry points: `name = "package.module"`.
PACKAGE_EXTENSION_GROUP = "tau_coding.extensions"
#: Package extensions that are installed but off until the user switches them on.
OPTIONAL_PACKAGE_EXTENSION_GROUP = "tau_coding.optional_extensions"
# The published extensions guide, which has the section on porting `setup()`.
EXTENSIONS_GUIDE_URL = "https://twotimespi.dev/guides/extensions/"
# Said to the author of an extension written for the single `setup()` entry
# point, which is gone.
PORTING_MESSAGE = (
    "`setup()` is no longer an entry point, and the extensions guide has a section"
    f" on porting one: {EXTENSIONS_GUIDE_URL}"
)
# Said of a module with none of the entry points, whatever else it defines.
NO_ENTRY_POINT_MESSAGE = (
    "extension defines no entry point: it needs at least one of `setup_loop(api)`,"
    " `setup_executor(api)` and `setup_frontend(api)`. A helper file that is not"
    f" an extension is skipped when its name starts with `_`. {PORTING_MESSAGE}"
)
# Names `tau_coding.extensions` exported for `setup()` and no longer has. An
# extension written for `setup()` fails on importing one before the loader can
# look for its entry points.
REMOVED_API_NAMES = ("ExtensionAPI", "BuiltInExtensionSetup", "BuiltInExtensionContextSetup")


def removed_name_error(module: str, name: str) -> ImportError:
    """Return the error for asking `module` for a name that went with `setup()`."""
    return ImportError(
        f"cannot import name {name!r} from {module!r}: it was removed with `setup()`."
        f" {PORTING_MESSAGE}",
        name=module,
    )


# Comma-separated package extension names to skip.
DISABLE_PACKAGE_EXTENSIONS_ENV = "TAU_DISABLE_PACKAGE_EXTENSIONS"

_load_counter = 0


ExtensionSource = Literal["built-in", "user", "explicit", "project", "package"]

#: The sources whose extensions the user can switch off: the ones that load at
#: every launch without being asked for.
SWITCHABLE_EXTENSION_SOURCES: frozenset[ExtensionSource] = frozenset({"user", "package"})


@dataclass(frozen=True, slots=True)
class DiscoveredExtension:
    """A discovered extension before loading.

    Filesystem extensions have an entry file `path`. Package extensions have no
    file of their own; they carry the installed `entry_point` instead.
    """

    name: str
    path: Path | None
    package_dir: Path | None = None
    source_id: str | None = None
    source: ExtensionSource = "explicit"
    entry_point: EntryPoint | None = None
    on_by_default: bool = True
    """False for a package extension declared in `OPTIONAL_PACKAGE_EXTENSION_GROUP`."""


@dataclass(frozen=True, slots=True)
class LoadedExtension:
    """A successfully imported extension module and its entry point."""

    name: str
    path: Path | None
    source_id: str
    source: ExtensionSource = "explicit"
    hidden: bool = False
    setup_loop: Callable[..., object] | None = None
    setup_executor: Callable[..., object] | None = None
    setup_frontend: Callable[..., object] | None = None
    package_dir: Path | None = None
    """The directory a package extension's entry file was imported as, if any."""
    executor_files: tuple[str, ...] = ()
    """Its `EXECUTOR_FILES`: patterns, relative to its directory, of files to send."""


@dataclass(frozen=True, slots=True)
class ExtensionSourceMetadata:
    """Non-executable provenance retained for one active extension source."""

    name: str
    source_id: str
    source: ExtensionSource
    hidden: bool
    path: Path | None


@dataclass(frozen=True, slots=True)
class ExtensionLoadResult:
    """Loaded extensions plus non-fatal discovery/load diagnostics."""

    extensions: tuple[LoadedExtension, ...]
    diagnostics: tuple[ResourceDiagnostic, ...]


def extension_dirs(
    paths: TauResourcePaths,
    *,
    include_project_dir: bool = False,
    include_user_dir: bool = True,
) -> tuple[Path, ...]:
    """Return extension directories in load order (project first, then user).

    Unlike skills precedence, extension ordering follows Pi's rule: earlier
    directories win name conflicts, so project extensions shadow user ones.
    Project extensions are opt-in (`--project-extensions`) until Tau has a
    project trust store, because they execute at session startup.
    """
    dirs: list[Path] = []
    if include_project_dir and paths.project_dir is not None and paths.project_resources_enabled:
        dirs.append(paths.project_dir / "extensions")
    if include_user_dir:
        dirs.append(paths.root / "extensions")
    return tuple(_dedupe(dirs))


def discover_extensions(
    paths: TauResourcePaths,
    *,
    extra_paths: Sequence[Path] = (),
    include_resource_dirs: bool = True,
    include_project_dir: bool = False,
    include_user_dir: bool = True,
    include_packages: bool = True,
    switched_off: Collection[str] = (),
    switched_on: Collection[str] | None = None,
) -> tuple[tuple[DiscoveredExtension, ...], tuple[ResourceDiagnostic, ...]]:
    """Discover extension entry files and installed package extensions.

    Discovery covers project and user extension directories, explicitly passed
    paths (files or directories), then extensions that installed distributions
    declare in the `tau_coding.extensions` entry-point group. Explicit paths
    always load, even when `include_resource_dirs` is False (the
    `--no-extensions` escape hatch). Package extensions count as user resources:
    they need `include_resource_dirs` and `include_user_dir`. They come last, so
    a same-named extension from a directory or `-e` path shadows the installed
    one, which is how a working copy of an installed extension is developed.

    A user or package extension named in `switched_off` is left out before it
    claims its name, so a same-named extension from another source still loads.
    Given `switched_on`, an extension off by default is left out the same way
    unless named in it; without it, as when listing what can be switched, it
    is kept.
    """
    discovered: list[DiscoveredExtension] = []
    diagnostics: list[ResourceDiagnostic] = []
    seen_paths: set[Path] = set()
    seen_names: set[str] = set()

    def add(entry: DiscoveredExtension) -> None:
        resolved = entry.path.resolve() if entry.path is not None else None
        if resolved in seen_paths:
            return
        if entry.source in SWITCHABLE_EXTENSION_SOURCES and (
            entry.name in switched_off
            or (
                switched_on is not None
                and not entry.on_by_default
                and entry.name not in switched_on
            )
        ):
            return
        if entry.name in seen_names:
            diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=entry.name,
                    path=entry.path,
                    message="duplicate extension name ignored (first-loaded wins)",
                )
            )
            return
        seen_names.add(entry.name)
        if resolved is None:
            assert entry.entry_point is not None
            source_id = f"package:{entry.entry_point.value}"
        else:
            seen_paths.add(resolved)
            source_id = f"extension:{resolved.as_uri()}"
        discovered.append(replace(entry, source_id=source_id))

    if include_resource_dirs:
        directories: list[tuple[Path, ExtensionSource]] = []
        user_directory = paths.root / "extensions"
        project_directory = project_extension_dir(paths) if include_project_dir else None
        if project_directory is not None:
            directories.append((project_directory, "project"))
        if include_user_dir:
            directories.append((user_directory, "user"))
        seen_directories: set[Path] = set()
        for directory, source in directories:
            resolved_directory = directory.expanduser().resolve()
            if resolved_directory in seen_directories:
                continue
            seen_directories.add(resolved_directory)
            for entry in _discover_in_dir(directory, diagnostics, source=source):
                add(entry)

    for path in extra_paths:
        expanded = path.expanduser()
        if expanded.is_dir():
            manifest_entries = _manifest_entries(expanded, diagnostics)
            if manifest_entries:
                for entry in manifest_entries:
                    add(entry)
                continue
            entry_file = expanded / "extension.py"
            if entry_file.is_file():
                add(
                    DiscoveredExtension(
                        name=expanded.name,
                        path=entry_file,
                        package_dir=expanded,
                        source="explicit",
                    )
                )
                continue
            found_any = False
            for entry in _discover_in_dir(expanded, diagnostics, source="explicit"):
                found_any = True
                add(entry)
            if not found_any:
                diagnostics.append(
                    ResourceDiagnostic(
                        kind="extension",
                        path=expanded,
                        message="no extensions found in explicit extension path",
                    )
                )
        elif expanded.is_file():
            add(DiscoveredExtension(name=expanded.stem, path=expanded, source="explicit"))
        else:
            diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    path=expanded,
                    message="explicit extension path does not exist",
                    severity="error",
                )
            )

    if include_resource_dirs and include_user_dir and include_packages:
        for entry in _discover_packages():
            add(entry)

    return tuple(discovered), tuple(diagnostics)


def project_extension_dir(paths: TauResourcePaths) -> Path | None:
    """Return the directory a project's extensions are in, or None if it has none here.

    Run from the home directory, the project's directory is the user's own.
    Its extensions are the user's, with all three entry points, and are never
    loaded as a project's.
    """
    if paths.project_dir is None or not paths.project_resources_enabled:
        return None
    directory = paths.project_dir / "extensions"
    if _same_directory(directory, paths.root / "extensions"):
        return None
    return directory


def load_extensions(
    paths: TauResourcePaths,
    *,
    extra_paths: Sequence[Path] = (),
    include_resource_dirs: bool = True,
    include_project_dir: bool = False,
    include_user_dir: bool = True,
) -> ExtensionLoadResult:
    """Discover and import extensions, isolating per-extension failures.

    A user or package extension the user switched off (see
    `tau_coding.extension_settings`) is not imported.
    """
    switches = read_extension_switches(paths.root)
    discovered, diagnostics = discover_extensions(
        paths,
        extra_paths=extra_paths,
        include_resource_dirs=include_resource_dirs,
        include_project_dir=include_project_dir,
        include_user_dir=include_user_dir,
        switched_off=switches.disabled,
        switched_on=switches.enabled,
    )
    # Discovery freezes every source before any import. Extension code may
    # mutate entry or parent symlinks during import/setup, but ownership stays
    # tied to the canonical source selected by the host.
    loaded: list[LoadedExtension] = []
    all_diagnostics = list(diagnostics)
    for entry in discovered:
        source_id = entry.source_id
        if source_id is None:  # defensive: discovery always assigns it
            raise RuntimeError(f"extension source identity was not frozen: {entry.path}")
        if entry.entry_point is not None:
            extension, entry_diagnostics = _load_package_extension(
                entry, entry.entry_point, source_id=source_id
            )
        else:
            extension, entry_diagnostics = _load_extension(entry, source_id=source_id)
        all_diagnostics.extend(entry_diagnostics)
        if extension is not None:
            loaded.append(extension)
    return ExtensionLoadResult(
        extensions=tuple(loaded),
        diagnostics=tuple(all_diagnostics),
    )


def _discover_packages() -> Iterator[DiscoveredExtension]:
    """Yield the installed package extensions, skipping disabled names.

    Both groups are yielded in one order, by name; an entry of the optional
    group is marked off by default.
    """
    disabled = {
        name.strip()
        for name in os.environ.get(DISABLE_PACKAGE_EXTENSIONS_ENV, "").split(",")
        if name.strip()
    }
    declared = [
        (entry_point, group == PACKAGE_EXTENSION_GROUP)
        for group in (PACKAGE_EXTENSION_GROUP, OPTIONAL_PACKAGE_EXTENSION_GROUP)
        for entry_point in entry_points(group=group)
    ]
    for entry_point, on_by_default in sorted(declared, key=lambda pair: pair[0].name):
        if entry_point.name in disabled:
            continue
        yield DiscoveredExtension(
            name=entry_point.name,
            path=None,
            source="package",
            entry_point=entry_point,
            on_by_default=on_by_default,
        )


def _same_directory(first: Path, second: Path) -> bool:
    return first.expanduser().resolve() == second.expanduser().resolve()


def _discover_in_dir(
    directory: Path,
    diagnostics: list[ResourceDiagnostic],
    *,
    source: ExtensionSource,
) -> Iterator[DiscoveredExtension]:
    problems: list[DiscoveryProblem] = []
    for found in discover_in_directory(directory, problems):
        # Each problem is told in the order it was found among the extensions.
        diagnostics.extend(_problem_diagnostic(problem) for problem in problems)
        problems.clear()
        yield DiscoveredExtension(
            name=found.name, path=found.path, package_dir=found.package_dir, source=source
        )
    diagnostics.extend(_problem_diagnostic(problem) for problem in problems)


def _manifest_entries(
    directory: Path, diagnostics: list[ResourceDiagnostic]
) -> list[DiscoveredExtension]:
    """Resolve entry files declared in `<dir>/pyproject.toml` (see `manifest_entries`)."""
    problems: list[DiscoveryProblem] = []
    found = manifest_entries(directory, problems)
    diagnostics.extend(_problem_diagnostic(problem) for problem in problems)
    return [
        DiscoveredExtension(name=entry.name, path=entry.path, package_dir=entry.package_dir)
        for entry in found
    ]


def _problem_diagnostic(problem: DiscoveryProblem) -> ResourceDiagnostic:
    return ResourceDiagnostic(
        kind="extension", path=problem.path, message=problem.message, severity=problem.severity
    )


def _load_extension(
    entry: DiscoveredExtension,
    *,
    source_id: str,
) -> tuple[LoadedExtension | None, list[ResourceDiagnostic]]:
    global _load_counter
    assert entry.path is not None
    _load_counter += 1
    module_name = f"{_MODULE_NAME_PREFIX}_{_slugify(entry.name)}_{_load_counter}"

    # Directory extensions load as real packages so sibling modules are
    # reachable with relative imports and stay namespaced in sys.modules.
    search_locations = [str(entry.package_dir)] if entry.package_dir is not None else None
    spec = spec_from_file_location(
        module_name,
        entry.path,
        submodule_search_locations=search_locations,
    )
    if spec is None or spec.loader is None:
        return None, [_error_diagnostic(entry, f"could not create an import spec for {entry.path}")]

    module = module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException as exc:  # noqa: BLE001 - extensions are an isolation boundary
        del sys.modules[module_name]
        return None, [
            _error_diagnostic(entry, f"failed to import extension: {_import_failure(exc)}")
        ]

    entry_points = _module_entry_points(module)
    if isinstance(entry_points, str):
        del sys.modules[module_name]
        return None, [_error_diagnostic(entry, entry_points)]
    executor_files = _module_executor_files(module)
    if isinstance(executor_files, str):
        del sys.modules[module_name]
        return None, [_error_diagnostic(entry, executor_files)]

    loaded = _loaded(entry, entry_points, source_id=source_id, path=entry.path)
    return replace(loaded, executor_files=executor_files), []


def _import_failure(exc: BaseException) -> str:
    """Describe a failed import, saying so when it is the mark of a `setup()` extension."""
    if (
        isinstance(exc, ImportError)
        and (exc.name or "").startswith("tau_coding")
        and any(f"'{name}'" in str(exc) for name in REMOVED_API_NAMES)
    ):
        # `tau_coding.extensions` words the error itself; one of its
        # submodules raises Python's own, which says nothing of porting.
        if PORTING_MESSAGE in str(exc):
            return str(exc)
        return str(removed_name_error(exc.name or "tau_coding.extensions", _missing_name(exc)))
    return repr(exc)


def _missing_name(exc: ImportError) -> str:
    return next(name for name in REMOVED_API_NAMES if f"'{name}'" in str(exc))


def _load_package_extension(
    entry: DiscoveredExtension,
    entry_point: EntryPoint,
    *,
    source_id: str,
) -> tuple[LoadedExtension | None, list[ResourceDiagnostic]]:
    """Import an installed extension from its entry point.

    The entry point names the module that defines `setup_loop`,
    `setup_executor` and `setup_frontend`; one that names anything else, a
    function for instance, is refused. The module imports under its own package
    name, like any installed package, so reload does not re-import it (see
    `unload_extension_modules`).
    """
    try:
        loaded = entry_point.load()
    except BaseException as exc:  # noqa: BLE001 - extensions are an isolation boundary
        return None, [
            _error_diagnostic(
                entry, f"failed to import {entry_point.value}: {_import_failure(exc)}"
            )
        ]
    if not isinstance(loaded, ModuleType):
        return None, [
            _error_diagnostic(
                entry,
                f'package entry point `{entry_point.name} = "{entry_point.value}"` names'
                f" a {type(loaded).__name__}, not a module: declare"
                f' `{entry_point.name} = "{entry_point.module}"`, the module that defines'
                " the extension's entry points",
            )
        ]
    entry_points = _module_entry_points(loaded)
    if isinstance(entry_points, str):
        return None, [_error_diagnostic(entry, entry_points)]
    return _loaded(entry, entry_points, source_id=source_id, path=None), []


def _loaded(
    entry: DiscoveredExtension,
    entry_points: dict[str, Callable[..., object]],
    *,
    source_id: str,
    path: Path | None,
) -> LoadedExtension:
    return LoadedExtension(
        name=entry.name,
        path=path,
        source_id=source_id,
        source=entry.source,
        setup_loop=entry_points.get(LOOP_ENTRY_ATTRIBUTE),
        setup_executor=entry_points.get(EXECUTOR_ENTRY_ATTRIBUTE),
        setup_frontend=entry_points.get(FRONTEND_ENTRY_ATTRIBUTE),
        package_dir=entry.package_dir if path is not None else None,
    )


def _module_entry_points(module: ModuleType) -> dict[str, Callable[..., object]] | str:
    """Return the entry points `module` defines by name, or why it has none usable."""
    found: dict[str, Callable[..., object]] = {}
    for attribute in ENTRY_ATTRIBUTES:
        candidate = getattr(module, attribute, None)
        if candidate is None:
            continue
        checked = _checked_entry_point(
            candidate, attribute, missing=f"`{attribute}` must be a function"
        )
        if isinstance(checked, str):
            return checked
        found[attribute] = checked
    return found or NO_ENTRY_POINT_MESSAGE


def _module_executor_files(module: ModuleType) -> tuple[str, ...] | str:
    """Return `module`'s `EXECUTOR_FILES`, or why they cannot be used.

    Each is a glob pattern under the extension's directory, so one that is
    absolute, climbs out with `..` or names nothing (`.`) is refused.
    """
    declared = getattr(module, EXECUTOR_FILES_ATTRIBUTE, ())
    if isinstance(declared, str) or not isinstance(declared, (list, tuple)):
        return f"`{EXECUTOR_FILES_ATTRIBUTE}` must be a list of patterns"
    patterns: list[str] = []
    for pattern in declared:
        if not isinstance(pattern, str) or not pattern.strip():
            return f"`{EXECUTOR_FILES_ATTRIBUTE}` must be a list of patterns"
        parts = [part for part in pattern.split("/") if part not in ("", ".")]
        if pattern.startswith("/") or ".." in parts or not parts or "\\" in pattern:
            return (
                f"`{EXECUTOR_FILES_ATTRIBUTE}` pattern {pattern!r} must be relative"
                " to the extension's directory and stay inside it"
            )
        patterns.append(pattern)
    return tuple(patterns)


def _checked_entry_point(
    candidate: object, attribute: str, *, missing: str
) -> Callable[..., object] | str:
    """Return `candidate` if it can be an extension entry point, else why it cannot."""
    if not callable(candidate):
        return missing
    if iscoroutinefunction(candidate):
        return f"`{attribute}` must be a sync function (async setup is not supported)"
    return candidate


def unload_extension_modules() -> int:
    """Remove previously imported extension modules from `sys.modules`.

    Used by reload so re-discovered extensions import fresh module objects.
    Returns the number of modules removed.
    """
    stale = [name for name in sys.modules if name.startswith(f"{_MODULE_NAME_PREFIX}_")]
    for name in stale:
        del sys.modules[name]
    return len(stale)


def _error_diagnostic(entry: DiscoveredExtension, message: str) -> ResourceDiagnostic:
    return ResourceDiagnostic(
        kind="extension",
        name=entry.name,
        path=entry.path,
        message=message,
        severity="error",
    )


def _slugify(name: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in name).lower()


def _dedupe(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    deduped: list[Path] = []
    for path in paths:
        resolved = path.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(resolved)
    return deduped
