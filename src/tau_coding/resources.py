"""Markdown resource path and frontmatter helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from tau_agent.types import JSONValue
from tau_coding.paths import TauPaths
from tau_coding.resource_files import (
    HostReader,
    ResourceDir,
    ResourceReader,
    WorkspaceReader,
    run_host,
    unique_dirs,
)
from tau_exec import Workspace


class ResourceError(ValueError):
    """Raised when Tau resources are invalid or cannot be expanded."""


@dataclass(frozen=True, slots=True)
class SystemPromptResources:
    """Discovered Tau-native system-prompt file contents and sources."""

    custom_prompt: str | None = None
    custom_prompt_path: Path | None = None
    append_prompt: str | None = None
    append_prompts: tuple[str, ...] = ()
    append_prompt_paths: tuple[Path, ...] = ()
    diagnostics: tuple[ResourceDiagnostic, ...] = ()


@dataclass(frozen=True, slots=True)
class ResourceDiagnostic:
    """A non-fatal resource discovery problem or precedence note."""

    kind: str
    message: str
    path: Path | None = None
    name: str | None = None
    severity: str = "warning"

    def format(self) -> str:
        """Return a concise human-readable diagnostic line."""
        parts = [self.severity, self.kind]
        if self.name is not None:
            parts.append(self.name)
        label = " ".join(parts)
        if self.path is None:
            return f"{label}: {self.message}"
        return f"{label}: {self.message} ({self.path})"


@dataclass(frozen=True, slots=True)
class ThemeFile:
    """One TUI theme file as it was read: its text, or why it has none.

    Reading is apart from parsing because the two happen in different places.
    A session reads the files, the user's on its host and the project's
    through its workspace; the frontend that draws with them parses them.
    """

    path: Path
    text: str | None
    error: str | None = None


async def read_theme_files(directories: Sequence[ResourceDir]) -> tuple[ThemeFile, ...]:
    """Read the ``*.json`` files of theme directories given in increasing precedence.

    The files come back highest precedence first, and by name within a
    directory, which is the order a theme of one name is chosen in. A directory
    that is not there has none.
    """
    files: list[ThemeFile] = []
    for directory in reversed(list(directories)):
        entries = await directory.reader.list_dir(directory.path)
        if entries is None:
            continue
        paths = [directory.path / entry.name for entry in entries if entry.name.endswith(".json")]
        texts = await directory.reader.read_texts(paths)
        for path, text in zip(paths, texts, strict=True):
            if text is None:
                # Gone between the listing and the read.
                continue
            if isinstance(text, str):
                files.append(ThemeFile(Path(path), text))
            else:
                files.append(ThemeFile(Path(path), None, str(text)))
    return tuple(files)


@dataclass(frozen=True, slots=True)
class ProjectResources:
    """Where a project keeps its resources, and the reader that reaches them.

    A session's project is in its workspace, so these are paths of the machine
    the workspace is on, read through it. `project_resources` builds one.
    """

    reader: ResourceReader
    root: PurePath
    dirname: str

    @property
    def tau_dir(self) -> PurePath:
        """Return the project's own resource directory (``.tau`` by default)."""
        return self.root / self.dirname

    @property
    def agents_dir(self) -> PurePath:
        """Return the project's `.agents` directory."""
        return self.root / ".agents"

    @property
    def skills_dirs(self) -> tuple[PurePath, ...]:
        """Return the project's skill directories in increasing precedence."""
        return (self.tau_dir / "skills", self.agents_dir / "skills")

    @property
    def prompts_dirs(self) -> tuple[PurePath, ...]:
        """Return the project's prompt directories in increasing precedence."""
        return (self.tau_dir / "prompts", self.agents_dir / "prompts")

    @property
    def themes_dir(self) -> PurePath:
        """Return the project's TUI theme directory."""
        return self.tau_dir / "themes"


async def project_resources(workspace: Workspace, *, dirname: str) -> ProjectResources:
    """Return the resource locations of the project at a workspace's root.

    `dirname` is the project's own resource folder (``.tau`` by default). It is
    the caller's to give, and is the name project trust checked: see
    `TauResourcePaths.project_dirname`.
    """
    info = await workspace.info()
    reader = WorkspaceReader(workspace, info)
    # The project is the directory a link at the root leads to: it is the one
    # project trust looked at, and its parents are where instructions are found.
    root = reader.path(reader.identity(reader.path(info.root)))
    return ProjectResources(reader=reader, root=root, dirname=dirname)


@dataclass(frozen=True, slots=True)
class TauResourcePaths:
    """Host locations for Tau markdown resources.

    By default Tau loads Tau-native resources from the configured Tau home and
    `.agents` resources from the user home directory. Both are on the machine
    the loop runs on.

    A session reads its project's resources from its workspace, located by a
    `ProjectResources`. `cwd` serves the loaders that take no workspace
    (`load_skills` and its like): given one, they read project-local `.tau` (or
    `TAU_PROJECT_DIRNAME`) and `.agents` resources from that host directory.
    """

    root: Path = field(default_factory=lambda: TauPaths().home)
    cwd: Path | None = None
    agents_root: Path | None = field(default_factory=lambda: Path.home() / ".agents")
    paths: TauPaths | None = None
    project_resources_enabled: bool = True

    @property
    def skills_dir(self) -> Path:
        """Return the primary Tau skills directory."""
        return self.root / "skills"

    @property
    def prompts_dir(self) -> Path:
        """Return the primary Tau prompt templates directory."""
        return self.root / "prompts"

    @property
    def system_prompt_path(self) -> Path:
        """Return the user-level replacement system-prompt file."""
        return self.root / "SYSTEM.md"

    @property
    def append_system_prompt_path(self) -> Path:
        """Return the user-level appended system-prompt file."""
        return self.root / "APPEND_SYSTEM.md"

    @property
    def skills_dirs(self) -> tuple[Path, ...]:
        """Return skill directories in increasing precedence order.

        Only the ``skills`` subdirectory of an ``.agents`` root is scanned,
        never the root ``.agents`` directory itself (which may contain
        ``README.md``, ``AGENTS.md``, etc.).
        """
        paths = self._paths()
        dirs = [self.skills_dir]
        if self.agents_root is not None:
            dirs.append(self.agents_root / "skills")
        if self.cwd is not None and self.project_resources_enabled:
            dirs.extend(
                [
                    paths.project_skills_dir(self.cwd),
                    paths.project_agents_skills_dir(self.cwd),
                ]
            )
        return tuple(_dedupe_paths(dirs))

    @property
    def themes_dirs(self) -> tuple[Path, ...]:
        """Return TUI theme directories in increasing precedence order.

        Themes are Tau-specific, so unlike skills and prompts no ``.agents``
        directories are scanned.
        """
        paths = self._paths()
        dirs = [self.root / "themes"]
        if self.cwd is not None and self.project_resources_enabled:
            dirs.append(paths.project_themes_dir(self.cwd))
        return tuple(_dedupe_paths(dirs))

    @property
    def prompts_dirs(self) -> tuple[Path, ...]:
        """Return prompt template directories in increasing precedence order."""
        paths = self._paths()
        dirs = [self.prompts_dir]
        if self.agents_root is not None:
            dirs.append(self.agents_root / "prompts")
        if self.cwd is not None and self.project_resources_enabled:
            dirs.extend(
                [
                    paths.project_prompts_dir(self.cwd),
                    paths.project_agents_prompts_dir(self.cwd),
                ]
            )
        return tuple(_dedupe_paths(dirs))

    @property
    def project_dir(self) -> Path | None:
        """Return the project-local Tau resource directory, if there is a cwd."""
        if self.cwd is None:
            return None
        return self._paths().project_tau_dir(self.cwd)

    @property
    def user_skills_dirs(self) -> tuple[Path, ...]:
        """Return the user's skill directories in increasing precedence order."""
        dirs = [self.skills_dir]
        if self.agents_root is not None:
            dirs.append(self.agents_root / "skills")
        return tuple(dirs)

    @property
    def user_prompts_dirs(self) -> tuple[Path, ...]:
        """Return the user's prompt directories in increasing precedence order."""
        dirs = [self.prompts_dir]
        if self.agents_root is not None:
            dirs.append(self.agents_root / "prompts")
        return tuple(dirs)

    def host_project(self) -> ProjectResources | None:
        """Return the project at `cwd` on this machine, when one is to be read."""
        if self.cwd is None or not self.project_resources_enabled:
            return None
        return ProjectResources(
            reader=HostReader(),
            root=self.cwd.expanduser(),
            dirname=self.project_dirname,
        )

    @property
    def project_dirname(self) -> str:
        """Return the name of a project's own resource folder (``.tau`` by default).

        Project trust checks the folder of this name, so a project is read by
        this name and no other.
        """
        return self._paths().project_dirname

    @property
    def home_paths(self) -> TauPaths:
        """The home these paths name: `paths` when given, else one at `root`.

        Everything a session keeps in its home (credentials, provider settings,
        catalogs, logs) is read and written here. With the defaults that is
        `TauPaths()`, the home `TAU_HOME` names.
        """
        return self._paths()

    def _paths(self) -> TauPaths:
        agents_home = self.agents_root or Path.home() / ".agents"
        return self.paths or TauPaths(home=self.root, agents_home=agents_home)


def ordered_resource_dirs(
    user_dirs: tuple[Path, ...],
    project_dirs: tuple[PurePath, ...],
    project: ProjectResources | None,
    *,
    first: tuple[Path, ...] = (),
) -> list[ResourceDir]:
    """Return resource directories in increasing precedence, each one once.

    The user's come before the project's, so a project resource overrides a
    user resource of the same name. `first` holds directories that everything
    else overrides.
    """
    host = HostReader()
    directories = [ResourceDir(host, host.path(path)) for path in (*first, *user_dirs)]
    if project is not None:
        directories.extend(ResourceDir(project.reader, path) for path in project_dirs)
    return unique_dirs(directories)


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    deduped: list[Path] = []
    for path in paths:
        resolved = path.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(resolved)
    return deduped


def discover_system_prompt_resources(
    paths: TauResourcePaths,
    *,
    custom_prompt_explicit: bool = False,
    enabled: bool = True,
) -> SystemPromptResources:
    """Discover a precedence-selected base and cumulative append prompt files."""
    return run_host(
        read_system_prompt_resources(
            paths,
            paths.host_project(),
            custom_prompt_explicit=custom_prompt_explicit,
            enabled=enabled,
        )
    )


async def read_system_prompt_resources(
    paths: TauResourcePaths,
    project: ProjectResources | None,
    *,
    custom_prompt_explicit: bool = False,
    enabled: bool = True,
) -> SystemPromptResources:
    """Read the system-prompt files of the user and of a project.

    The user's are read from the host and the project's through its reader.
    `discover_system_prompt_resources` is the same for a project on the host.
    """
    if not enabled:
        return SystemPromptResources()

    host = HostReader()
    user_dir = ResourceDir(host, host.path(paths.root))
    project_dir = None if project is None else ResourceDir(project.reader, project.tau_dir)
    diagnostics: list[ResourceDiagnostic] = []
    custom_prompt, custom_path = await _discover_system_prompt_file(
        [("project", project_dir), ("user", user_dir)],
        filename="SYSTEM.md",
        label="replacement",
        explicit=custom_prompt_explicit,
        diagnostics=diagnostics,
    )
    append_prompts, append_paths = await _discover_append_system_prompt_files(
        [("user", user_dir), ("project", project_dir)],
        diagnostics=diagnostics,
    )
    return SystemPromptResources(
        custom_prompt=custom_prompt,
        custom_prompt_path=custom_path,
        append_prompt="\n\n".join(append_prompts) if append_prompts else None,
        append_prompts=append_prompts,
        append_prompt_paths=append_paths,
        diagnostics=tuple(diagnostics),
    )


async def _existing_files(
    scoped_dirs: list[tuple[str, ResourceDir | None]],
    filename: str,
    *,
    described_as: str,
) -> list[tuple[str, ResourceDir]]:
    """Return `filename` in each directory where it exists, as a `ResourceDir`."""
    existing: list[tuple[str, ResourceDir]] = []
    for scope, directory in scoped_dirs:
        if directory is None:
            continue
        candidate = ResourceDir(directory.reader, directory.path / filename)
        try:
            (exists,) = await candidate.reader.exists([candidate.path])
        except OSError as exc:
            raise ResourceError(
                f"Could not inspect {described_as} file {candidate.path}: {exc}"
            ) from exc
        if exists:
            existing.append((scope, candidate))
    return existing


async def _read_prompt_file(candidate: ResourceDir, *, described_as: str) -> str:
    (content,) = await candidate.reader.read_texts([candidate.path])
    if isinstance(content, str):
        return content
    reason = "it is no longer there" if content is None else str(content)
    raise ResourceError(
        f"Could not read {described_as} file {candidate.path} as UTF-8: {reason}"
    ) from (content if isinstance(content, Exception) else None)


async def _discover_system_prompt_file(
    scoped_dirs: list[tuple[str, ResourceDir | None]],
    *,
    filename: str,
    label: str,
    explicit: bool,
    diagnostics: list[ResourceDiagnostic],
) -> tuple[str | None, Path | None]:
    existing = await _existing_files(scoped_dirs, filename, described_as=f"{label} system prompt")

    if explicit:
        for _scope, candidate in existing:
            diagnostics.append(
                ResourceDiagnostic(
                    kind="system-prompt",
                    name=label,
                    path=Path(candidate.path),
                    severity="info",
                    message="ignored because an explicit startup value takes precedence",
                )
            )
        return None, None
    if not existing:
        return None, None

    selected_scope, selected = existing[0]
    selected_path = Path(selected.path)
    content = await _read_prompt_file(selected, described_as=f"{label} system prompt")

    diagnostics.append(
        ResourceDiagnostic(
            kind="system-prompt",
            name=label,
            path=selected_path,
            severity="info",
            message=f"selected {selected_scope} system prompt file",
        )
    )
    for _scope, candidate in existing[1:]:
        diagnostics.append(
            ResourceDiagnostic(
                kind="system-prompt",
                name=label,
                path=Path(candidate.path),
                message=f"shadowed by higher-precedence file {selected_path}",
            )
        )
    return content, selected_path


async def _discover_append_system_prompt_files(
    scoped_dirs: list[tuple[str, ResourceDir | None]],
    *,
    diagnostics: list[ResourceDiagnostic],
) -> tuple[tuple[str, ...], tuple[Path, ...]]:
    """Read every append file in broad-to-specific order."""
    contents: list[str] = []
    selected_paths: list[Path] = []
    seen: set[tuple[str, str]] = set()
    existing = await _existing_files(
        scoped_dirs, "APPEND_SYSTEM.md", described_as="append system prompt"
    )
    for scope, candidate in existing:
        if candidate.key in seen:
            continue
        seen.add(candidate.key)
        path = Path(candidate.path)
        contents.append(await _read_prompt_file(candidate, described_as="append system prompt"))
        selected_paths.append(path)
        diagnostics.append(
            ResourceDiagnostic(
                kind="system-prompt",
                name="append",
                path=path,
                severity="info",
                message=f"selected {scope} system prompt file",
            )
        )

    return tuple(contents), tuple(selected_paths)


def resource_paths_with_cwd(
    paths: TauResourcePaths | None,
    cwd: Path,
) -> TauResourcePaths:
    """Return resource paths with a cwd available for project-local discovery."""
    if paths is None:
        return TauResourcePaths(cwd=cwd)
    # A resource plan is destination-bound. Replacement/resume callers may
    # supply a plan created for the source session, but only its user/global
    # roots and feature flags are reusable.
    return TauResourcePaths(
        root=paths.root,
        cwd=cwd,
        agents_root=paths.agents_root,
        paths=paths.paths,
        project_resources_enabled=paths.project_resources_enabled,
    )


def resource_paths_with_project_trust(
    paths: TauResourcePaths,
    *,
    trusted: bool,
) -> TauResourcePaths:
    """Return a coherent global-only or global-plus-project resource plan."""
    return TauResourcePaths(
        root=paths.root,
        cwd=paths.cwd,
        agents_root=paths.agents_root,
        paths=paths.paths,
        project_resources_enabled=trusted,
    )


def parse_markdown_resource(text: str) -> tuple[dict[str, str], str]:
    """Parse minimal YAML-like frontmatter from a markdown resource.

    Only simple `key: value` pairs are supported. This keeps resource parsing
    dependency-free and avoids evaluating arbitrary code.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized

    end = normalized.find("\n---", 4)
    if end == -1:
        return {}, normalized

    raw_frontmatter = normalized[4:end]
    body = normalized[end + len("\n---") :]
    if body.startswith("\n"):
        body = body[1:]

    metadata: dict[str, str] = {}
    for line in raw_frontmatter.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition(":")
        if not separator:
            continue
        metadata[key.strip()] = value.strip().strip("\"'")
    return metadata, body


def derive_description(content: str) -> str | None:
    """Derive a short description from markdown content."""
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or None
        return stripped
    return None


def metadata_to_json(metadata: dict[str, str]) -> dict[str, JSONValue]:
    """Convert string metadata into JSON-like values."""
    return dict(metadata)
