"""Project instruction discovery for Tau coding sessions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PurePath

from tau_coding.resource_files import HostReader, ResourceDir, ResourceReader, run_host
from tau_coding.resources import ProjectResources, ResourceDiagnostic, TauResourcePaths
from tau_coding.system_prompt import ProjectContextFile

PROJECT_MARKERS = (".git", "pyproject.toml", "uv.lock", "setup.py", "package.json")


def discover_project_context(
    paths: TauResourcePaths | None = None,
) -> tuple[ProjectContextFile, ...]:
    """Discover project instruction files for system prompt context."""
    context_files, _diagnostics = discover_project_context_with_diagnostics(paths)
    return context_files


def discover_project_context_with_diagnostics(
    paths: TauResourcePaths | None = None,
) -> tuple[tuple[ProjectContextFile, ...], tuple[ResourceDiagnostic, ...]]:
    """Discover project instruction files and return non-fatal diagnostics."""
    resource_paths = paths or TauResourcePaths()
    project = resource_paths.host_project()
    if project is not None:
        project = replace(project, root=Path(project.root).resolve())
    return run_host(read_project_context(resource_paths, project))


async def read_project_context(
    paths: TauResourcePaths,
    project: ProjectResources | None,
) -> tuple[tuple[ProjectContextFile, ...], tuple[ResourceDiagnostic, ...]]:
    """Read the user's instruction files from the host and a project's through its reader.

    `discover_project_context_with_diagnostics` is the same for a project on
    the host.
    """
    context_files: list[ProjectContextFile] = []
    diagnostics: list[ResourceDiagnostic] = []
    seen: set[tuple[str, str]] = set()
    seen_texts: set[str] = set()
    for reader, candidates in await _context_file_candidates(paths, project):
        texts = await reader.read_texts(candidates)
        for path, text in zip(candidates, texts, strict=True):
            if text is None or isinstance(text, IsADirectoryError):
                continue
            candidate = ResourceDir(reader, path)
            if candidate.key in seen:
                continue
            seen.add(candidate.key)
            shown = Path(reader.identity(path))
            if isinstance(text, OSError):
                diagnostics.append(
                    ResourceDiagnostic(
                        kind="context",
                        path=shown,
                        message=f"could not read context file: {text}",
                    )
                )
                continue
            if isinstance(text, Exception):
                raise text
            # Two names for one file cannot be told apart by their paths here,
            # and the same instructions twice help nobody.
            if not reader.resolves_links and text in seen_texts:
                continue
            seen_texts.add(text)
            context_files.append(
                ProjectContextFile(path=str(shown), content=text, origin=reader.origin)
            )
    return tuple(context_files), tuple(diagnostics)


async def _context_file_candidates(
    paths: TauResourcePaths,
    project: ProjectResources | None,
) -> list[tuple[ResourceReader, list[PurePath]]]:
    host = HostReader()
    user: list[PurePath] = [host.path(paths.root) / "AGENTS.md"]
    if paths.agents_root is not None:
        user.append(host.path(paths.agents_root) / "AGENTS.md")
    candidates: list[tuple[ResourceReader, list[PurePath]]] = [(host, user)]

    if project is not None:
        project_root = await _find_project_root(project)
        candidates.append(
            (
                project.reader,
                [
                    *_ancestor_agents_files(project_root, project.root),
                    project.tau_dir / "AGENTS.md",
                    project.agents_dir / "AGENTS.md",
                ],
            )
        )
    return candidates


async def _find_project_root(project: ProjectResources) -> PurePath:
    for path in (project.root, *project.root.parents):
        if any(await project.reader.exists([path / marker for marker in PROJECT_MARKERS])):
            return path
    return project.root


def _ancestor_agents_files(project_root: PurePath, cwd: PurePath) -> list[PurePath]:
    try:
        relative = cwd.relative_to(project_root)
    except ValueError:
        return [cwd / "AGENTS.md"]

    paths = [project_root / "AGENTS.md"]
    current = project_root
    for part in relative.parts:
        current = current / part
        paths.append(current / "AGENTS.md")
    return paths
