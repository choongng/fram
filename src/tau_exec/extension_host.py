"""Extensions' `setup_executor`, run in the daemon that holds the workspace.

An extension's `setup_executor(api)` publishes tools that act on the
workspace, so it runs where the workspace is. With the workspace in a
`tau-exec` daemon, that is the daemon: the loop asks it to load each
extension, and offers the model a proxy for each tool the extension
published.

How the daemon finds an extension's code
----------------------------------------

The loop names it in an `ExtensionRequest`, in one of two ways:

- by module: a built-in or an installed package's extension is importable
  here, as it is in the loop, because the daemon runs in the loop's own
  environment. The request names the module and the function.
- by shipping its source: an extension from the user's directory or an
  explicit path was loaded from a file, under a module name nothing else can
  import. The loop sends the files, and the daemon writes them to a
  directory of its own and imports them from there.

Either way, what the extension imports must be importable here. The daemon
runs in Tau's own environment, so an extension may import what Tau has and
what was installed beside it, and nothing else: there is no environment of an
extension's own. An extension that will not import is reported, and the
report says where its imports are looked for; it is not fatal.

A project's extensions
----------------------

A project's extensions are code in the workspace, so the loop never reads or
imports them. It names their directory in `ExtensionGeneration.load_project`,
and the daemon finds them there by the loop's own rules
(`tau_exec.extension_discovery`), imports each, and calls its
`setup_executor` and nothing else. It reports which entry points each module
defines, so that the loop can say which were not called.

Generations
-----------

Each load of a session's extensions is a generation: `ExecutorHost.extensions`
starts one, with an executor of its own over the host's workspace. Its tools
are published there and nowhere else. Letting go of the generation, which the
loop does when it reloads or ends, forgets its modules and deletes the
source shipped to it.

An extension's `setup_executor` gets an `ExecutorExtensionAPI`, which offers
what the in-process API does: `name` and `register_tool`.
"""

from __future__ import annotations

import importlib
import itertools
import logging
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from importlib.util import module_from_spec, spec_from_file_location
from inspect import iscoroutinefunction
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol

from tau_exec.executor import LocalExecutor, ToolExecute, ToolPrepare, ToolSpec
from tau_exec.extension_discovery import DiscoveryProblem, discover_in_directory
from tau_exec.remote_executor import ExecutorCalls, ExecutorServer
from tau_exec.workspace import Workspace
from tau_wire import InterfaceSpec, interface

_log = logging.getLogger(__name__)

SHIPPED_SOURCE_BYTES = 8 * 1024 * 1024
"""The most source the loop sends for one extension."""

ENTRY_POINT = "setup_executor"
ENTRY_POINTS = ("setup_executor", "setup_loop", "setup_frontend")
"""The entry points an extension module may define, of which only one runs here."""

IMPORTS_NOTE = (
    "; the executor process imports from the Python environment it runs in, so what"
    " an extension imports must be installed there"
)
"""Added to the report of an import that failed for want of a module.

It does not name the program: this text reaches the user as it is, in Tau or in
a distribution of it under another name.
"""

_MODULE_PREFIX = "tau_exec_extension"
_generations = itertools.count(1)

Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True, slots=True)
class ShippedFile:
    """One file of an extension's source, at its path under the extension's root."""

    path: str
    data: bytes


@dataclass(frozen=True, slots=True)
class ExtensionRequest:
    """Which extension to load, and where its `setup_executor` is.

    Either `module` and `attribute` name an importable function, or `files`
    are the extension's source and `entry` the one of them to import. With
    `package`, the files are imported as a package rooted where they were
    written, so that the entry's relative imports reach its siblings.
    """

    name: str
    source_id: str
    module: str | None = None
    attribute: str | None = None
    files: tuple[ShippedFile, ...] = ()
    entry: str | None = None
    package: bool = False


@dataclass(frozen=True, slots=True)
class ExtensionNote:
    """Something the loop should tell the user about an extension."""

    message: str
    severity: Severity = "warning"


@dataclass(frozen=True, slots=True)
class ExtensionOutcome:
    """What came of loading one extension here.

    `tools` are the names it published. `unloadable` says why its code could
    not be imported, and `failed` is the `repr` of what its `setup_executor`
    raised; either way it published nothing.
    """

    tools: tuple[str, ...] = ()
    unloadable: str | None = None
    failed: str | None = None
    notes: tuple[ExtensionNote, ...] = ()


@dataclass(frozen=True, slots=True)
class ProjectExtension:
    """One of a project's extensions, as the daemon found and loaded it.

    `entry_points` are those its module defines, empty when it could not be
    imported; only `setup_executor` was called.
    """

    name: str
    source_id: str
    path: str
    entry_points: tuple[str, ...]
    outcome: ExtensionOutcome


@dataclass(frozen=True, slots=True)
class ProjectProblem:
    """Something wrong with a project's extension directory."""

    path: str
    message: str
    severity: Severity = "warning"
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ProjectExtensions:
    """What came of loading a project's extensions here."""

    extensions: tuple[ProjectExtension, ...] = ()
    problems: tuple[ProjectProblem, ...] = ()


class ExtensionGenerationCalls(Protocol):
    """One load of a session's extensions in the daemon."""

    async def load(self, request: ExtensionRequest) -> ExtensionOutcome: ...

    async def load_project(self, directory: str) -> ProjectExtensions:
        """Find the extensions in `directory`, of the workspace, and load each here."""
        ...

    async def executor(self) -> ExecutorCalls: ...

    async def aclose(self) -> None:
        """Forget this generation's modules and the source shipped to it."""
        ...


EXTENSION_GENERATION: InterfaceSpec[ExtensionGenerationCalls] = interface(
    ExtensionGenerationCalls,
    methods=("load", "load_project", "executor", "aclose"),
    name="ExtensionGeneration",
)


class ExecutorExtensionAPI:
    """The object an extension's `setup_executor(api)` is called with, in the daemon.

    It offers what the in-process `ExecutorAPI` does. A tool is registered
    while `setup_executor` runs; once it has returned, the loop has been told
    which tools there are, and a later one would not be offered.
    """

    def __init__(self, name: str, executor: LocalExecutor) -> None:
        self._name = name
        self._executor = executor
        self._open = True
        self.tools: list[tuple[str, ToolExecute]] = []
        self.notes: list[ExtensionNote] = []

    def __getattr__(self, name: str) -> object:
        raise AttributeError(
            f"setup_executor has no attribute {name!r}: it runs in the executor process,"
            " where only `name` and `register_tool` are offered"
        )

    @property
    def name(self) -> str:
        """Return this extension's name."""
        return self._name

    def register_tool(
        self,
        spec: ToolSpec,
        execute: ToolExecute,
        *,
        prepare_arguments: ToolPrepare | None = None,
    ) -> None:
        """Publish a tool that acts on the workspace (first per name wins)."""
        if not self._open:
            raise RuntimeError(
                f"tool `{spec.name}` registered after setup_executor returned; register"
                " every tool while it runs"
            )
        spec = replace(spec, has_prepare=prepare_arguments is not None)
        try:
            self._executor.register_tool(spec, execute, prepare_arguments=prepare_arguments)
        except ValueError as exc:
            self.notes.append(ExtensionNote(f"tool `{spec.name}` not registered: {exc}"))
            return
        self.tools.append((spec.name, execute))

    def close(self) -> None:
        self._open = False

    def withdraw(self) -> None:
        """Take back every tool this extension published."""
        for name, execute in self.tools:
            self._executor.unregister_tool(name, execute)
        self.tools.clear()


class _Unloadable(Exception):
    """An extension's code could not be found or imported here."""


@dataclass
class ExtensionGeneration:
    """Loads extensions into an executor of their own, over one workspace."""

    workspace: Workspace
    token_key: bytes | None = None
    number: int = field(default_factory=lambda: next(_generations))
    _count: int = 0
    _directory: Path | None = None
    _modules: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._executor = LocalExecutor(self.workspace)
        self._server = ExecutorServer(self._executor, token_key=self.token_key)

    async def executor(self) -> ExecutorServer:
        return self._server

    async def load(self, request: ExtensionRequest) -> ExtensionOutcome:
        try:
            setup = self._import(request)
        except _Unloadable as exc:
            _log.warning("extension %s could not be loaded: %s", request.name, exc)
            return ExtensionOutcome(unloadable=str(exc))
        return self._set_up(request.name, setup)

    async def load_project(self, directory: str) -> ProjectExtensions:
        problems: list[DiscoveryProblem] = []
        named: list[ProjectProblem] = []
        loaded: list[ProjectExtension] = []
        seen_names: set[str] = set()
        seen_paths: set[Path] = set()
        for found in discover_in_directory(Path(directory), problems):
            resolved = found.path.resolve()
            if resolved in seen_paths:
                continue
            if found.name in seen_names:
                named.append(
                    ProjectProblem(
                        str(found.path),
                        "duplicate extension name ignored (first-loaded wins)",
                        name=found.name,
                    )
                )
                continue
            seen_names.add(found.name)
            seen_paths.add(resolved)
            loaded.append(self._load_found(found.name, found.path, found.package_dir, resolved))
        return ProjectExtensions(
            extensions=tuple(loaded),
            problems=tuple(
                ProjectProblem(str(problem.path), problem.message, problem.severity)
                for problem in problems
            )
            + tuple(named),
        )

    def _load_found(
        self, name: str, path: Path, package_dir: Path | None, resolved: Path
    ) -> ProjectExtension:
        def project(entry_points: tuple[str, ...], outcome: ExtensionOutcome) -> ProjectExtension:
            return ProjectExtension(
                name=name,
                source_id=f"extension:{resolved.as_uri()}",
                path=str(path),
                entry_points=entry_points,
                outcome=outcome,
            )

        try:
            module = self._import_path(name, path, package_dir)
            defined: list[str] = []
            for attribute in ENTRY_POINTS:
                candidate = getattr(module, attribute, None)
                if candidate is not None:
                    _entry_point(candidate, attribute, entry=attribute)
                    defined.append(attribute)
        except _Unloadable as exc:
            _log.warning("project extension %s could not be loaded: %s", name, exc)
            return project((), ExtensionOutcome(unloadable=str(exc)))
        setup = getattr(module, ENTRY_POINT, None)
        if setup is None:
            return project(tuple(defined), ExtensionOutcome())
        return project(tuple(defined), self._set_up(name, setup))

    def _set_up(self, name: str, setup: Callable[..., object]) -> ExtensionOutcome:
        api = ExecutorExtensionAPI(name, self._executor)
        try:
            setup(api)
        except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
            _log.warning("setup_executor of extension %s failed", name, exc_info=True)
            api.withdraw()
            return ExtensionOutcome(failed=repr(exc), notes=tuple(api.notes))
        finally:
            api.close()
        return ExtensionOutcome(tools=tuple(name for name, _ in api.tools), notes=tuple(api.notes))

    async def aclose(self) -> None:
        for name in self._modules:
            sys.modules.pop(name, None)
        self._modules.clear()
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None

    def _import(self, request: ExtensionRequest) -> Callable[..., object]:
        if request.module is not None:
            return self._import_module(request.module, request.attribute or ENTRY_POINT)
        if request.entry is None:
            raise _Unloadable("the request names neither a module nor an entry file")
        module = self._import_files(request)
        return _entry_point(getattr(module, ENTRY_POINT, None), ENTRY_POINT)

    def _import_module(self, name: str, attribute: str) -> Callable[..., object]:
        try:
            found: Any = importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 - extensions are an isolation boundary
            raise _Unloadable(f"failed to import {name}: {exc!r}{_imports_note(exc)}") from exc
        for part in attribute.split("."):
            found = getattr(found, part, None)
        return _entry_point(found, f"{name}:{attribute}")

    def _import_files(self, request: ExtensionRequest) -> Any:
        self._count += 1
        root = self._root() / str(self._count)
        size = 0
        for shipped in request.files:
            relative = _relative(shipped.path)
            size += len(shipped.data)
            if size > SHIPPED_SOURCE_BYTES:
                raise _Unloadable(f"its source is over {SHIPPED_SOURCE_BYTES} bytes")
            target = root.joinpath(*relative.parts)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(shipped.data)
            except OSError as exc:
                raise _Unloadable(f"its source could not be written here: {exc}") from exc
        entry = root.joinpath(*_relative(request.entry or "").parts)
        return self._import_path(request.name, entry, root if request.package else None)

    def _import_path(self, name: str, entry: Path, package_dir: Path | None) -> Any:
        """Import the file `entry`, as a package rooted at `package_dir` if one is given."""
        self._count += 1
        slug = "".join(char if char.isalnum() else "_" for char in name).lower()
        module_name = f"{_MODULE_PREFIX}_{self.number}_{self._count}_{slug}"
        spec = spec_from_file_location(
            module_name,
            entry,
            submodule_search_locations=[str(package_dir)] if package_dir is not None else None,
        )
        if spec is None or spec.loader is None:
            raise _Unloadable(f"could not create an import spec for {entry}")
        module = module_from_spec(spec)
        sys.modules[module_name] = module
        self._modules.append(module_name)
        try:
            spec.loader.exec_module(module)
        except BaseException as exc:  # noqa: BLE001 - extensions are an isolation boundary
            raise _Unloadable(f"failed to import extension: {exc!r}{_imports_note(exc)}") from exc
        return module

    def _root(self) -> Path:
        if self._directory is None:
            try:
                self._directory = Path(tempfile.mkdtemp(prefix="tau-exec-extensions-"))
            except OSError as exc:
                raise _Unloadable(f"no directory could be made for its source: {exc}") from exc
        return self._directory


def _relative(path: str) -> PurePosixPath:
    """`path` as a relative path that stays under the directory it is joined to."""
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise _Unloadable(f"a shipped file has a path outside the extension: {path!r}")
    return relative


def _entry_point(
    candidate: object, where: str, *, entry: str = ENTRY_POINT
) -> Callable[..., object]:
    if candidate is None:
        raise _Unloadable(f"{where} defines no `{entry}`")
    if not callable(candidate):
        raise _Unloadable(f"`{entry}` must be a function")
    if iscoroutinefunction(candidate):
        raise _Unloadable(f"`{entry}` must be a sync function (async setup is not supported)")
    return candidate


def _imports_note(exc: BaseException) -> str:
    """Where a module that could not be found was looked for, if it was one."""
    return IMPORTS_NOTE if isinstance(exc, ImportError) else ""


__all__ = [
    "EXTENSION_GENERATION",
    "SHIPPED_SOURCE_BYTES",
    "ExecutorExtensionAPI",
    "ExtensionGeneration",
    "ExtensionGenerationCalls",
    "ExtensionNote",
    "ExtensionOutcome",
    "ExtensionRequest",
    "ProjectExtension",
    "ProjectExtensions",
    "ProjectProblem",
    "ShippedFile",
]
