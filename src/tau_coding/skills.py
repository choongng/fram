"""Markdown skill loading and expansion."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from tau_coding.path_map import PathMap
from tau_coding.resource_files import HostReader, ResourceDir, ResourceOrigin, run_host
from tau_coding.resources import (
    ProjectResources,
    ResourceDiagnostic,
    ResourceError,
    TauResourcePaths,
    derive_description,
    ordered_resource_dirs,
    parse_markdown_resource,
)


@dataclass(frozen=True, slots=True)
class Skill:
    """A markdown skill resource."""

    name: str
    path: Path
    content: str
    description: str | None = None
    disable_model_invocation: bool = False
    workspace_path: Path | None = None
    """Where the session's executor reads the file, when not at `path`.

    Set for a skill that exists only on the loop's host, by the session's
    `PathMap`. A skill of the project is already named by its workspace path.
    """
    origin: ResourceOrigin = "host"
    """Where `path` is: on the loop's host, or in the session's workspace."""

    @property
    def model_path(self) -> Path:
        """The path the model is told to open: the executor's name for the file."""
        return self.workspace_path or self.path


def is_skill_candidate(path: Path) -> bool:
    """Return whether an entry is a loader-eligible ``*/SKILL.md`` candidate."""
    return path.name == "SKILL.md" and (path.is_file() or path.is_symlink())


@dataclass(frozen=True, slots=True)
class SkillInvocation:
    """Parsed expanded skill invocation message."""

    name: str
    location: str
    content: str
    additional_instructions: str | None = None


def load_skills(
    paths: TauResourcePaths | None = None,
    *,
    extra_skill_dirs: Sequence[Path] = (),
) -> list[Skill]:
    """Load markdown skills from Tau and `.agents` resource directories.

    Resource directories are loaded in increasing precedence order, so project
    resources override user resources with the same skill name. Duplicate names
    within the same directory remain invalid.

    ``extra_skill_dirs`` are skills directories contributed by extensions; see
    ``LoopAPI.register_skill_dir``. They load first, so the built-in
    directories win.
    """
    resource_paths = paths or TauResourcePaths()
    skills_by_name: dict[str, Skill] = {}

    for skills_dir in _ordered_skill_dirs(
        resource_paths, resource_paths.host_project(), extra_skill_dirs
    ):
        skills, diagnostics = run_host(_load_skills_from_dir_with_diagnostics(skills_dir))
        for diagnostic in diagnostics:
            # Bare-.md migration hints are informational — the file is skipped,
            # but that is not an error. Only fatal problems raise here; the full
            # diagnostic stream is available through ``load_skills_with_diagnostics``.
            if diagnostic.severity == "info":
                continue
            raise ResourceError(diagnostic.message)
        for skill in skills:
            skills_by_name[skill.name] = skill

    return sorted(skills_by_name.values(), key=lambda skill: skill.name)


def load_skills_with_diagnostics(
    paths: TauResourcePaths | None = None,
    *,
    extra_skill_dirs: Sequence[Path] = (),
) -> tuple[list[Skill], list[ResourceDiagnostic]]:
    """Load skills and return non-fatal discovery diagnostics.

    Resource directories are loaded in increasing precedence order. Higher
    precedence resources replace lower precedence resources with the same name,
    and that replacement is reported as a diagnostic. ``extra_skill_dirs`` load
    first (lowest precedence); see :func:`load_skills`.
    """
    resource_paths = paths or TauResourcePaths()
    return run_host(
        read_skills(
            resource_paths, resource_paths.host_project(), extra_skill_dirs=extra_skill_dirs
        )
    )


async def read_skills(
    paths: TauResourcePaths,
    project: ProjectResources | None,
    *,
    extra_skill_dirs: Sequence[Path] = (),
    path_map: PathMap | None = None,
) -> tuple[list[Skill], list[ResourceDiagnostic]]:
    """Read the user's skills from the host and a project's through its reader.

    `load_skills_with_diagnostics` is the same for a project on the host. With
    a `path_map`, each skill read from the host is given the path the executor
    reads it under.
    """
    skills_by_name: dict[str, Skill] = {}
    diagnostics: list[ResourceDiagnostic] = []

    for skills_dir in _ordered_skill_dirs(paths, project, extra_skill_dirs):
        skills, directory_diagnostics = await _load_skills_from_dir_with_diagnostics(skills_dir)
        if path_map is not None and isinstance(skills_dir.reader, HostReader):
            skills = [with_workspace_path(skill, path_map) for skill in skills]
        diagnostics.extend(directory_diagnostics)
        for skill in skills:
            previous = skills_by_name.get(skill.name)
            if previous is not None:
                diagnostics.append(
                    ResourceDiagnostic(
                        kind="skill",
                        name=skill.name,
                        path=skill.path,
                        message=f"overrides lower-precedence resource at {previous.path}",
                    )
                )
            skills_by_name[skill.name] = skill

    return sorted(skills_by_name.values(), key=lambda skill: skill.name), diagnostics


def expand_skill_command(
    text: str, skills: Sequence[Skill], *, host_files_unreadable: bool = False
) -> str | None:
    """Expand `/skill:name` prompt text, or return None for non-skill text.

    With `host_files_unreadable`, as in a sandboxed session, a skill on the
    loop's host is named `user:<name>`, not by its path, and the model is told
    that the files it refers to cannot be read.
    """
    stripped = text.strip()
    if not stripped.startswith("/skill:"):
        return None

    command_and_request = stripped.split(maxsplit=1)
    command = command_and_request[0]
    request = command_and_request[1] if len(command_and_request) > 1 else None
    name = command.removeprefix("/skill:").strip()
    if not name:
        raise ResourceError("Skill command must include a skill name")

    skill_by_name = {skill.name: skill for skill in skills}
    skill = skill_by_name.get(name)
    if skill is None:
        raise ResourceError(f"Unknown skill: {name}")

    additional_instructions = request.strip() if request is not None else None
    return format_skill_invocation(
        skill,
        additional_instructions,
        unreadable=host_files_unreadable and skill.origin == "host",
    )


def format_skill_invocation(
    skill: Skill,
    additional_instructions: str | None = None,
    *,
    unreadable: bool = False,
) -> str:
    """Format a full skill invocation prompt.

    An `unreadable` skill's files are not where the model's tools can read
    them: it is named `user:<name>`, and the text says its references cannot be
    opened, rather than giving a path.
    """
    if unreadable:
        location = f"user:{skill.name}"
        references = (
            "This skill's files are not in the workspace: files it refers to"
            " cannot be read, so work from this text alone."
        )
    else:
        location = str(skill.model_path)
        references = f"References are relative to {skill.model_path.parent}."
    skill_block = (
        f'<skill name="{skill.name}" location="{location}">\n'
        f"{references}\n\n"
        f"{skill.content.strip()}\n"
        "</skill>"
    )
    if additional_instructions and additional_instructions.strip():
        return f"{skill_block}\n\n{additional_instructions.strip()}"
    return skill_block


def parse_skill_invocation(text: str) -> SkillInvocation | None:
    """Parse Tau's expanded skill invocation message format."""
    match = re.match(
        r'^<skill name="([^"]+)" location="([^"]+)">\n([\s\S]*?)\n</skill>(?:\n\n([\s\S]+))?$',
        text,
    )
    if match is None:
        return None
    name, location, content, additional_instructions = match.groups()
    return SkillInvocation(
        name=name,
        location=location,
        content=content,
        additional_instructions=additional_instructions,
    )


def build_skill_index(skills: Sequence[Skill]) -> str:
    """Build a concise index of available skills for future system prompt assembly."""
    visible_skills = [skill for skill in skills if not skill.disable_model_invocation]
    if not visible_skills:
        return "Available skills: none"
    lines = ["Available skills:"]
    for skill in sorted(visible_skills, key=lambda item: item.name):
        description = skill.description or "No description"
        lines.append(f"- {skill.name}: {description}")
    return "\n".join(lines)


def _ordered_skill_dirs(
    resource_paths: TauResourcePaths,
    project: ProjectResources | None,
    extra_skill_dirs: Sequence[Path],
) -> list[ResourceDir]:
    """Return skill directories in increasing precedence order.

    ``extra_skill_dirs`` (for example skills contributed by an extension that
    loads a plugin tree) are placed first so the built-in user and project
    skill directories override same-named skills from a plugin. Duplicate
    directories collapse to their first occurrence.
    """
    return ordered_resource_dirs(
        resource_paths.user_skills_dirs,
        () if project is None else project.skills_dirs,
        project,
        first=tuple(extra_skill_dirs),
    )


async def _load_skills_from_dir_with_diagnostics(
    skills_dir: ResourceDir,
) -> tuple[list[Skill], list[ResourceDiagnostic]]:
    entries = await skills_dir.reader.list_dir(skills_dir.path)
    if entries is None:
        return [], []

    # Tau follows the Agent Skills spec everywhere: a skill is a directory
    # containing a ``SKILL.md`` file. Bare ``*.md`` files at the root of a
    # skills directory are not skills and are surfaced as a diagnostic that
    # tells the user how to migrate. This intentionally diverges from Pi,
    # which keeps a permissive "any .md is a skill" path in its own
    # ``.pi/skills/`` and ``~/.pi/agent/skills/`` folders purely for
    # backward compatibility. See ADR 0003.
    directory = Path(skills_dir.path)
    candidates = [entry.name for entry in entries if entry.is_dir]
    texts = dict(
        zip(
            candidates,
            await skills_dir.reader.read_texts(
                [skills_dir.path / name / "SKILL.md" for name in candidates]
            ),
            strict=True,
        )
    )
    skills: list[Skill] = []
    diagnostics: list[ResourceDiagnostic] = []
    for entry in entries:
        path = directory / entry.name
        if entry.is_dir:
            name = entry.name
            skill_path = path / "SKILL.md"
            text = texts[name]
            if text is None:
                continue
        elif entry.is_file and path.suffix.lower() == ".md":
            if path.name.upper() == "AGENTS.MD":
                continue
            diagnostics.append(
                ResourceDiagnostic(
                    kind="skill",
                    name=path.stem,
                    path=path,
                    message=(
                        "bare .md files are no longer treated as skills; "
                        f"move it to {(path.parent / path.stem / 'SKILL.md')}"
                    ),
                    severity="info",
                )
            )
            continue
        else:
            continue

        if isinstance(text, Exception):
            diagnostics.append(
                ResourceDiagnostic(
                    kind="skill",
                    name=name,
                    path=skill_path,
                    message=f"could not read skill: {text}",
                    severity="error",
                )
            )
            continue
        skills.append(_build_skill(name, skill_path, text, skills_dir.reader.origin))
    return skills, diagnostics


def with_workspace_path(skill: Skill, path_map: PathMap) -> Skill:
    """Return `skill` named, to the model, by the path the executor reads it under."""
    mapped = Path(path_map.to_workspace(skill.path))
    return skill if mapped == skill.path else replace(skill, workspace_path=mapped)


def _build_skill(name: str, path: Path, raw: str, origin: ResourceOrigin = "host") -> Skill:
    metadata, content = parse_markdown_resource(raw)
    description = metadata.get("description") or derive_description(content)
    disable_model_invocation = (
        metadata.get("disable-model-invocation", "").strip().lower() == "true"
    )
    return Skill(
        name=name,
        path=path,
        content=content,
        description=description,
        disable_model_invocation=disable_model_invocation,
        origin=origin,
    )
