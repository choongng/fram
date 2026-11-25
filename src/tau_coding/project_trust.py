"""Project-input trust policy, detection, persistence, and coordination.

Project trust controls ambient project resources. It is deliberately not a
filesystem, process, network, tool, model, or prompt-injection sandbox.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import IO, Literal

from tau_coding.context import PROJECT_MARKERS
from tau_coding.paths import TauPaths
from tau_coding.prompt_templates import is_prompt_template_candidate
from tau_coding.resource_files import (
    HostReader,
    ResourceEntry,
    ResourceReader,
    WorkspaceReader,
    run_host,
)
from tau_exec import Workspace, WorkspaceInfo

TrustDefault = Literal["ask", "always", "never"]
TrustDecision = Literal["trusted", "untrusted"]
TrustOverride = Literal["approve", "decline"]
TrustScope = Literal["exact", "parent", "run"]
TrustSource = Literal["override", "empty", "extension", "saved", "default", "ui"]
TrustChoice = Literal["trust-exact", "trust-parent", "trust-run", "decline-exact", "decline-run"]

_RESOURCE_CATEGORIES = (
    "context",
    "extensions",
    "prompts",
    "settings",
    "skills",
    "system-prompts",
    "themes",
)


class ProjectTrustError(RuntimeError):
    """A trust path, store, or persistence operation failed safely."""


@dataclass(frozen=True, slots=True)
class CanonicalProjectPath:
    """A project's directory, canonical in the place that holds it."""

    value: Path
    workspace: str = ""
    """Empty for a directory among the host's files. Otherwise the ID of the
    workspace whose directory this is: the same path in another workspace, or
    on the host, is another project."""


@dataclass(frozen=True, slots=True)
class ProtectedResourceSummary:
    """Bounded metadata-only summary of protected project inputs."""

    cwd: CanonicalProjectPath
    categories: tuple[str, ...]
    counts: Mapping[str, int]
    sample_paths: tuple[Path, ...] = ()

    @property
    def total(self) -> int:
        return sum(self.counts.values())


@dataclass(frozen=True, slots=True)
class SavedTrustEntry:
    """A validated saved exact or inherited decision."""

    path: CanonicalProjectPath
    decision: TrustDecision


@dataclass(frozen=True, slots=True)
class ProjectTrustRequest:
    """Frontend-neutral request for an interactive trust decision."""

    cwd: CanonicalProjectPath
    resources: ProtectedResourceSummary
    inherited_entry: SavedTrustEntry | None
    choices: tuple[TrustChoice, ...] = (
        "trust-exact",
        "trust-parent",
        "trust-run",
        "decline-exact",
        "decline-run",
    )


@dataclass(frozen=True, slots=True)
class ProjectTrustResolution:
    """Completed decision for one canonical cwd."""

    trusted: bool
    source: TrustSource
    saved_path: CanonicalProjectPath | None = None
    diagnostics: tuple[str, ...] = ()
    had_candidates: bool = True
    cancelled: bool = False
    # True when staged preparation deferred the durable trust-store write.
    needs_persistence: bool = False


@dataclass(frozen=True, slots=True)
class ExtensionTrustResult:
    """Result returned by an eligible pre-trust extension."""

    decision: Literal["approve", "decline", "defer"] = "defer"
    remember: bool = False


@dataclass(frozen=True, slots=True)
class ProjectTrustEvent:
    """Content-free payload sent to eligible pre-trust extensions."""

    cwd: Path
    mode: Literal["interactive", "headless"]
    has_ui: bool
    categories: tuple[str, ...]
    counts: Mapping[str, int]
    type: Literal["project_trust"] = "project_trust"


TrustPrompt = Callable[[ProjectTrustRequest], Awaitable[TrustChoice | None]]
ExtensionDecider = Callable[[ProjectTrustEvent], Awaitable[ExtensionTrustResult | None]]


def _darwin_filesystem_path(path: Path) -> Path:
    """Return macOS's case-preserving path for an existing filesystem object."""
    import fcntl

    descriptor = os.open(path, os.O_RDONLY)
    try:
        raw = fcntl.fcntl(descriptor, 50, b"\0" * 1024)  # F_GETPATH / MAXPATHLEN
    finally:
        os.close(descriptor)
    value = raw.split(b"\0", 1)[0]
    if not value:
        raise OSError(f"Could not determine filesystem casing for {path}")
    return Path(os.fsdecode(value))


def canonicalize_project_path(path: Path, *, base: Path | None = None) -> CanonicalProjectPath:
    """Strictly canonicalize an existing destination cwd."""
    expanded = path.expanduser()
    if not expanded.is_absolute():
        if base is None:
            raise ProjectTrustError("A base directory is required for a relative project cwd")
        expanded = base.expanduser() / expanded
    try:
        resolved = expanded.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ProjectTrustError(f"Could not canonicalize project cwd {expanded}: {exc}") from exc
    if not resolved.is_dir():
        raise ProjectTrustError(f"Project cwd is not a directory: {resolved}")
    try:
        if sys.platform == "win32":
            resolved = Path(os.path.normcase(str(resolved)))
        elif sys.platform == "darwin":
            # normcase() is a no-op on Darwin. F_GETPATH asks the mounted
            # filesystem for its case-preserving spelling, so aliases on a
            # case-insensitive volume share a key without collapsing distinct
            # paths on a case-sensitive volume.
            resolved = _darwin_filesystem_path(resolved)
    except (OSError, UnicodeError) as exc:
        raise ProjectTrustError(
            f"Could not canonicalize project cwd casing {resolved}: {exc}"
        ) from exc
    return CanonicalProjectPath(resolved)


def workspace_project_path(info: WorkspaceInfo) -> CanonicalProjectPath:
    """Return the project path a workspace's root stands for.

    A workspace in this process, or in one beside it, holds the host's files.
    Its root is then a host directory, named the way `canonicalize_project_path`
    names one: links followed, so that a link inside a trusted directory does
    not pass for it, and a decision saved for the directory applies however the
    root was spelled.

    Any other workspace is not asked where its links lead, and its root is
    tidied by its spelling alone. So is a root the host cannot find, which is
    then no directory of the host's and shares none of its saved decisions.
    """
    if info.placement in ("in_process", "local_process"):
        # The root goes in as it was given. Tidying its spelling first would
        # drop a `..` after a link, and name a directory the link never led to.
        with suppress(ProjectTrustError):
            return canonicalize_project_path(Path(info.root))
    spelled = Path(os.path.normpath(info.root))
    if sys.platform == "win32":
        spelled = Path(os.path.normcase(str(spelled)))
    return CanonicalProjectPath(spelled, info.workspace_id)


class _Listings:
    """The directory listings one detection asks for, each asked for once."""

    def __init__(self, reader: ResourceReader) -> None:
        self._reader = reader
        self._listed: dict[PurePath, dict[str, ResourceEntry] | None | OSError] = {}

    async def entries(self, directory: PurePath) -> dict[str, ResourceEntry] | None:
        """Return a directory's entries by name, or ``None`` when it is not one."""
        if directory not in self._listed:
            try:
                listed = await self._reader.list_dir(directory)
            except OSError as error:
                self._listed[directory] = error
            else:
                self._listed[directory] = (
                    None if listed is None else {entry.name: entry for entry in listed}
                )
        found = self._listed[directory]
        if isinstance(found, OSError):
            raise found
        return found


def _is_candidate(entry: ResourceEntry | None) -> bool:
    # A link counts wherever it leads: what it names may change after the check.
    return entry is not None and (entry.is_file or entry.is_link)


class ProtectedResourceDetector:
    """Detect protected candidates using names and file metadata only."""

    def __init__(self, *, project_dirname: str, max_sample_paths: int = 12) -> None:
        self.max_sample_paths = max_sample_paths
        # The project folder the loaders read; see TauPaths.project_dirname. It
        # is always passed, so that this looks in the folder they read from.
        self.project_dirname = project_dirname

    def detect(self, cwd: CanonicalProjectPath) -> ProtectedResourceSummary:
        """Detect a host directory's protected inputs."""
        return run_host(self.detect_in(cwd, HostReader()))

    async def detect_in(
        self, cwd: CanonicalProjectPath, reader: ResourceReader
    ) -> ProtectedResourceSummary:
        """Detect the protected inputs of the directory `reader` reaches."""
        root = reader.path(cwd.value)
        listings = _Listings(reader)
        project = self.project_dirname
        found: dict[str, list[Path]] = {category: [] for category in _RESOURCE_CATEGORIES}
        # Project settings are not supported by a Tau loader, so they cannot
        # trigger trust until that loader exists.
        for namespace in (project, ".agents"):
            await self._skills(found, listings, root / namespace / "skills")
            await self._named(
                found,
                listings,
                "prompts",
                root / namespace / "prompts",
                lambda name: name.endswith(".md") and is_prompt_template_candidate(Path(name)),
            )
        await self._named(
            found,
            listings,
            "themes",
            root / project / "themes",
            lambda name: name.endswith(".json"),
        )
        await self._file(found, listings, "system-prompts", root / project / "SYSTEM.md")
        await self._file(found, listings, "system-prompts", root / project / "APPEND_SYSTEM.md")
        await self._context(found, listings, reader, root)
        await self._extensions(found, listings, root / project / "extensions")
        counts = {
            category: len(found[category]) for category in _RESOURCE_CATEGORIES if found[category]
        }
        samples = tuple(path for category in _RESOURCE_CATEGORIES for path in found[category])[
            : self.max_sample_paths
        ]
        return ProtectedResourceSummary(
            cwd=cwd,
            categories=tuple(counts),
            counts=counts,
            sample_paths=samples,
        )

    async def _file(
        self, found: dict[str, list[Path]], listings: _Listings, category: str, path: PurePath
    ) -> None:
        try:
            entries = await listings.entries(path.parent)
        except OSError:
            # What cannot be looked at is taken to be there.
            found[category].append(Path(path))
            return
        if entries is not None and _is_candidate(entries.get(path.name)):
            found[category].append(Path(path))

    async def _named(
        self,
        found: dict[str, list[Path]],
        listings: _Listings,
        category: str,
        directory: PurePath,
        wanted: Callable[[str], bool],
    ) -> None:
        try:
            entries = await listings.entries(directory)
        except OSError:
            # An unreadable protected directory is itself a meaningful trigger.
            found[category].append(Path(directory))
            return
        found[category].extend(
            Path(directory / name)
            for name, entry in (entries or {}).items()
            if wanted(name) and _is_candidate(entry)
        )

    async def _skills(
        self, found: dict[str, list[Path]], listings: _Listings, directory: PurePath
    ) -> None:
        try:
            entries = await listings.entries(directory)
        except OSError:
            found["skills"].append(Path(directory))
            return
        for name, entry in (entries or {}).items():
            if not entry.is_dir:
                continue
            try:
                inside = await listings.entries(directory / name)
            except OSError:
                continue
            if inside is not None and _is_candidate(inside.get("SKILL.md")):
                found["skills"].append(Path(directory / name / "SKILL.md"))

    async def _context(
        self,
        found: dict[str, list[Path]],
        listings: _Listings,
        reader: ResourceReader,
        cwd: PurePath,
    ) -> None:
        # Match current Tau discovery: nearest project marker through cwd, then
        # cwd-local namespace context files.
        project_root = cwd
        for candidate in (cwd, *cwd.parents):
            if any(await reader.exists([candidate / marker for marker in PROJECT_MARKERS])):
                project_root = candidate
                break
        try:
            relative = cwd.relative_to(project_root)
        except ValueError:
            relative = PurePath()
        current = project_root
        await self._file(found, listings, "context", current / "AGENTS.md")
        for part in relative.parts:
            current /= part
            await self._file(found, listings, "context", current / "AGENTS.md")
        project = self.project_dirname
        await self._file(found, listings, "context", cwd / project / "AGENTS.md")
        await self._file(found, listings, "context", cwd / ".agents" / "AGENTS.md")

    async def _extensions(
        self, found: dict[str, list[Path]], listings: _Listings, directory: PurePath
    ) -> None:
        try:
            entries = await listings.entries(directory)
        except OSError:
            found["extensions"].append(Path(directory))
            return
        for name, entry in (entries or {}).items():
            if name.startswith((".", "_")):
                continue
            if name.endswith(".py") and _is_candidate(entry):
                found["extensions"].append(Path(directory / name))
            elif entry.is_dir:
                for candidate in ("extension.py", "pyproject.toml"):
                    await self._file(found, listings, "extensions", directory / name / candidate)


class ProjectTrustStore:
    """Versioned, locked, atomically replaced trust decision store."""

    def __init__(self, paths: TauPaths | None = None) -> None:
        self.paths = paths or TauPaths()
        self.path = self.paths.home / "trust.json"
        self.lock_path = self.paths.home / "trust.json.lock"
        self.pending_path = self.paths.home / "trust.json.pending"

    def nearest(self, cwd: CanonicalProjectPath) -> SavedTrustEntry | None:
        if cwd.workspace:
            # The store holds decisions about the host's own directories.
            return None
        decisions = self.read()
        current = cwd.value
        while True:
            decision = decisions.get(current)
            if decision is not None:
                return SavedTrustEntry(CanonicalProjectPath(current), decision)
            if current.parent == current:
                return None
            current = current.parent

    def read(self) -> dict[Path, TrustDecision]:
        with self._locked():
            return self._read_unlocked()

    def set(self, path: CanonicalProjectPath, decision: TrustDecision) -> None:
        _require_host_path(path)
        with self._locked():
            decisions = self._read_unlocked()
            decisions[path.value] = decision
            self._write_unlocked(decisions)

    def trust_parent(self, cwd: CanonicalProjectPath) -> CanonicalProjectPath:
        _require_host_path(cwd)
        parent = CanonicalProjectPath(cwd.value.parent)
        with self._locked():
            decisions = self._read_unlocked()
            decisions.pop(cwd.value, None)
            decisions[parent.value] = "trusted"
            self._write_unlocked(decisions)
        return parent

    def remove(self, path: CanonicalProjectPath) -> None:
        _require_host_path(path)
        with self._locked():
            decisions = self._read_unlocked()
            decisions.pop(path.value, None)
            self._write_unlocked(decisions)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        try:
            self.paths.home.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self.lock_path.open("a+b") as handle:
                os.chmod(self.lock_path, 0o600)
                _lock(handle)
                try:
                    yield
                finally:
                    _unlock(handle)
        except ProjectTrustError:
            raise
        except OSError as exc:
            raise ProjectTrustError(
                f"Could not lock project trust store {self.path}: {exc}"
            ) from exc

    def _read_unlocked(self) -> dict[Path, TrustDecision]:
        # A pending journal means an update did not reach its commit point.
        # Ordinary reads must never guess whether the interrupted operation was
        # a grant or a revocation: either direction could resurrect trust.
        # Recovery is attempted only by the writer that observed its own
        # failure; a journal left by a crash remains visibly fail-closed.
        if self.pending_path.exists():
            raise ProjectTrustError(
                f"Project trust store {self.path} has an incomplete update; "
                f"pending journal requires explicit recovery: {self.pending_path}"
            )
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectTrustError(
                f"Could not read project trust store {self.path}: {exc}"
            ) from exc
        if not isinstance(payload, dict) or set(payload) != {"version", "decisions"}:
            raise ProjectTrustError(f"Malformed project trust store {self.path}: unknown schema")
        if payload["version"] != 1 or not isinstance(payload["decisions"], list):
            raise ProjectTrustError(f"Unsupported or malformed project trust store {self.path}")
        result: dict[Path, TrustDecision] = {}
        for raw in payload["decisions"]:
            if not isinstance(raw, dict) or set(raw) != {"path", "decision"}:
                raise ProjectTrustError(f"Malformed decision in project trust store {self.path}")
            raw_path = raw["path"]
            decision = raw["decision"]
            if not isinstance(raw_path, str) or decision not in {"trusted", "untrusted"}:
                raise ProjectTrustError(f"Malformed decision in project trust store {self.path}")
            candidate = Path(raw_path)
            if not candidate.is_absolute() or Path(os.path.normpath(raw_path)) != candidate:
                raise ProjectTrustError(f"Noncanonical path in project trust store {self.path}")
            normalized = Path(os.path.normcase(raw_path)) if sys.platform == "win32" else candidate
            if sys.platform == "darwin" and candidate.exists():
                try:
                    normalized = _darwin_filesystem_path(candidate)
                except (OSError, UnicodeError) as exc:
                    raise ProjectTrustError(
                        f"Could not validate path casing in project trust store {self.path}: {exc}"
                    ) from exc
                if normalized != candidate:
                    raise ProjectTrustError(
                        f"Noncanonical path casing in project trust store {self.path}: {candidate}"
                    )
            if normalized in result:
                raise ProjectTrustError(f"Duplicate path in project trust store {self.path}")
            result[normalized] = decision
        return result

    def _write_unlocked(self, decisions: Mapping[Path, TrustDecision]) -> None:
        payload = {
            "version": 1,
            "decisions": [
                {"path": str(path), "decision": decision}
                for path, decision in sorted(decisions.items(), key=lambda item: str(item[0]))
            ],
        }
        data = (json.dumps(payload, indent=2) + "\n").encode()
        prior_bytes = self.path.read_bytes() if self.path.exists() else None

        # Persist a fail-closed undo journal before touching trust.json. Readers
        # reject the store while this marker exists, so even failed recovery can
        # never expose a newly granting destination.
        journal = (b"present\n" + prior_bytes) if prior_bytes is not None else b"absent\n"
        try:
            self._atomic_replace(self.pending_path, journal, prefix=".trust-pending-")
            self._atomic_replace(self.path, data, prefix=".trust-")
        except OSError as exc:
            recovery_error = self._recover_unlocked()
            detail = f"; recovery failed: {recovery_error}" if recovery_error else ""
            raise ProjectTrustError(
                f"Could not write project trust store {self.path}: {exc}{detail}"
            ) from exc

        # The destination and its directory entry are durable. Failure to clear
        # the journal is still a failed update and must restore the prior state.
        try:
            self.pending_path.unlink()
        except OSError as exc:
            recovery_error = self._recover_unlocked()
            detail = f"; recovery failed: {recovery_error}" if recovery_error else ""
            raise ProjectTrustError(
                f"Could not commit project trust store {self.path}: {exc}{detail}"
            ) from exc
        # Journal cleanup is not part of the data commit. If this fsync fails,
        # either the deletion persists (the durable destination grants) or the
        # journal reappears after a crash (reads fail closed).
        with suppress(OSError):
            _fsync_directory(self.paths.home)

    def _atomic_replace(self, destination: Path, data: bytes, *, prefix: str) -> None:
        fd = -1
        temporary: Path | None = None
        try:
            fd, raw = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=self.paths.home)
            temporary = Path(raw)
            os.chmod(temporary, 0o600)
            with os.fdopen(fd, "wb") as handle:
                fd = -1
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            temporary = None
            _fsync_directory(self.paths.home)
        finally:
            if fd >= 0:
                os.close(fd)
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    def _recover_unlocked(self) -> OSError | None:
        """Restore the journaled state; retain the marker on every failure."""
        if not self.pending_path.exists():
            return None
        try:
            journal = self.pending_path.read_bytes()
            marker, separator, prior_bytes = journal.partition(b"\n")
            if not separator or marker not in {b"present", b"absent"}:
                raise OSError("malformed project trust recovery journal")
            if marker == b"present":
                self._atomic_replace(self.path, prior_bytes, prefix=".trust-rollback-")
            else:
                self.path.unlink(missing_ok=True)
                _fsync_directory(self.paths.home)
            self.pending_path.unlink()
            with suppress(OSError):
                _fsync_directory(self.paths.home)
        except OSError as exc:
            return exc
        return None


def _require_host_path(path: CanonicalProjectPath) -> None:
    if path.workspace:
        raise ProjectTrustError(
            f"A project trust decision for {path.value} in workspace {path.workspace} "
            "cannot be saved: the store holds host directories only"
        )


class ProjectTrustCoordinator:
    """Resolve and cache trust outcomes per canonical cwd for one invocation."""

    def __init__(
        self, store: ProjectTrustStore, detector: ProtectedResourceDetector | None = None
    ) -> None:
        self.store = store
        self.detector = detector or ProtectedResourceDetector(
            project_dirname=store.paths.project_dirname
        )
        self._cache: dict[CanonicalProjectPath, ProjectTrustResolution] = {}

    async def resolve(
        self,
        cwd: Path,
        *,
        override: TrustOverride | None = None,
        default: TrustDefault = "ask",
        interactive: bool = False,
        prompt: TrustPrompt | None = None,
        extension_deciders: Sequence[ExtensionDecider] = (),
        refresh: bool = False,
        cache_result: bool = True,
        persist: bool = True,
    ) -> tuple[ProtectedResourceSummary, ProjectTrustResolution]:
        """Resolve trust for a directory of the host."""
        canonical = canonicalize_project_path(cwd, base=Path.cwd())
        return await self._resolve(
            self.detector.detect(canonical),
            override=override,
            default=default,
            interactive=interactive,
            prompt=prompt,
            extension_deciders=extension_deciders,
            refresh=refresh,
            cache_result=cache_result,
            persist=persist,
        )

    async def resolve_workspace(
        self,
        workspace: Workspace,
        *,
        override: TrustOverride | None = None,
        default: TrustDefault = "ask",
        interactive: bool = False,
        prompt: TrustPrompt | None = None,
        extension_deciders: Sequence[ExtensionDecider] = (),
        refresh: bool = False,
        cache_result: bool = True,
        persist: bool = True,
    ) -> tuple[ProtectedResourceSummary, ProjectTrustResolution]:
        """Resolve trust for the project at a workspace's root.

        The project is looked at through the workspace. A workspace that holds
        the host's files shares the host's saved decisions. For any other, a
        decision lasts for this run and is never saved: the store has no key
        for a directory that is not the host's.
        """
        info = await workspace.info()
        summary = await self.detector.detect_in(
            workspace_project_path(info), WorkspaceReader(workspace, info)
        )
        return await self._resolve(
            summary,
            override=override,
            default=default,
            interactive=interactive,
            prompt=prompt,
            extension_deciders=extension_deciders,
            refresh=refresh,
            cache_result=cache_result,
            persist=persist,
        )

    async def _resolve(
        self,
        summary: ProtectedResourceSummary,
        *,
        override: TrustOverride | None,
        default: TrustDefault,
        interactive: bool,
        prompt: TrustPrompt | None,
        extension_deciders: Sequence[ExtensionDecider],
        refresh: bool,
        cache_result: bool,
        persist: bool,
    ) -> tuple[ProtectedResourceSummary, ProjectTrustResolution]:
        canonical = summary.cwd
        # Only a host directory's decision can be saved.
        saveable = not canonical.workspace

        def finish(result: ProjectTrustResolution) -> ProjectTrustResolution:
            if cache_result:
                self._cache[canonical] = result
            return result

        cached = self._cache.get(canonical)
        if cached is not None and cached.had_candidates:
            return summary, cached
        if cached is not None and not refresh and not summary.categories:
            return summary, cached
        diagnostics: list[str] = []
        if override is not None:
            result = ProjectTrustResolution(
                trusted=override == "approve",
                source="override",
                had_candidates=bool(summary.categories),
            )
            return summary, finish(result)
        if not summary.categories:
            result = ProjectTrustResolution(trusted=True, source="empty", had_candidates=False)
            return summary, finish(result)

        event = ProjectTrustEvent(
            cwd=canonical.value,
            mode="interactive" if interactive else "headless",
            has_ui=interactive and prompt is not None,
            categories=summary.categories,
            counts=summary.counts,
        )
        for decide in extension_deciders:
            try:
                extension_result = await decide(event)
            except Exception as exc:  # noqa: BLE001 - extensions safely defer on errors
                diagnostics.append(f"project_trust extension failed: {type(exc).__name__}: {exc}")
                continue
            if extension_result is None or extension_result.decision == "defer":
                continue
            trusted = extension_result.decision == "approve"
            saved_path: CanonicalProjectPath | None = None
            needs_persistence = False
            if extension_result.remember and saveable:
                saved_path = canonical
                if persist:
                    try:
                        self.store.set(canonical, "trusted" if trusted else "untrusted")
                    except ProjectTrustError as exc:
                        diagnostics.append(str(exc))
                        trusted = False
                        saved_path = None
                else:
                    needs_persistence = True
            result = ProjectTrustResolution(
                trusted=trusted,
                source="extension",
                saved_path=saved_path,
                diagnostics=tuple(diagnostics),
                needs_persistence=needs_persistence,
            )
            return summary, finish(result)

        inherited: SavedTrustEntry | None = None
        store_failed = False
        try:
            inherited = self.store.nearest(canonical)
        except ProjectTrustError as exc:
            store_failed = True
            diagnostics.append(str(exc))
        if inherited is not None:
            result = ProjectTrustResolution(
                trusted=inherited.decision == "trusted",
                source="saved",
                saved_path=inherited.path,
                diagnostics=tuple(diagnostics),
            )
            return summary, finish(result)
        if default != "ask":
            result = ProjectTrustResolution(
                trusted=default == "always" and not store_failed,
                source="default",
                diagnostics=tuple(diagnostics),
            )
            return summary, finish(result)
        if not interactive or prompt is None:
            result = ProjectTrustResolution(
                trusted=False, source="default", diagnostics=tuple(diagnostics)
            )
            return summary, finish(result)

        request = ProjectTrustRequest(canonical, summary, inherited)
        if not saveable:
            request = ProjectTrustRequest(
                canonical, summary, inherited, choices=("trust-run", "decline-run")
            )
        choice = await prompt(request)
        trusted = choice in {"trust-exact", "trust-parent", "trust-run"}
        saved_path = None
        needs_persistence = False
        try:
            if not saveable:
                # A frontend that offered a saved choice anyway gets the run's.
                pass
            elif choice == "trust-exact":
                saved_path = canonical
                if persist:
                    self.store.set(canonical, "trusted")
                else:
                    needs_persistence = True
            elif choice == "trust-parent":
                saved_path = CanonicalProjectPath(canonical.value.parent)
                if persist:
                    saved_path = self.store.trust_parent(canonical)
                else:
                    needs_persistence = True
            elif choice == "decline-exact":
                saved_path = canonical
                if persist:
                    self.store.set(canonical, "untrusted")
                else:
                    needs_persistence = True
        except ProjectTrustError as exc:
            diagnostics.append(str(exc))
            trusted = False
            saved_path = None
        result = ProjectTrustResolution(
            trusted=trusted,
            source="ui",
            saved_path=saved_path,
            diagnostics=tuple(diagnostics),
            cancelled=choice is None,
            needs_persistence=needs_persistence,
        )
        return summary, finish(result)

    def commit(self, cwd: CanonicalProjectPath, result: ProjectTrustResolution) -> None:
        """Publish a staged resolution after its candidate is adopted."""
        if result.needs_persistence and result.saved_path is not None:
            # A store failure cannot undo an already adopted run.  The write is
            # intentionally fail-closed: the next process asks again rather
            # than accidentally treating an uncommitted grant as durable.
            with suppress(ProjectTrustError):
                self.store.set(
                    result.saved_path,
                    "trusted" if result.trusted else "untrusted",
                )
        self._cache[cwd] = result


def format_trust_diagnostic(
    summary: ProtectedResourceSummary, resolution: ProjectTrustResolution
) -> str:
    """Return one bounded, content-free decision diagnostic."""
    categories = (
        ", ".join(f"{category}={summary.counts[category]}" for category in summary.categories)
        or "none"
    )
    scope = f" via {resolution.saved_path.value}" if resolution.saved_path is not None else ""
    outcome = "trusted" if resolution.trusted else "untrusted"
    return (
        f"Project inputs for {summary.cwd.value}: {outcome} "
        f"(source={resolution.source}{scope}; {categories}). "
        "Project trust is an input-loading guard, not a sandbox."
    )


def _lock(handle: IO[bytes]) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    except OSError as exc:
        raise ProjectTrustError(f"Could not acquire project trust lock: {exc}") from exc


def _unlock(handle: IO[bytes]) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
