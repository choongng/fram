"""Markdown prompt template loading and rendering."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from tau_coding.resource_files import ResourceDir, ResourceOrigin, run_host
from tau_coding.resources import (
    ProjectResources,
    ResourceDiagnostic,
    ResourceError,
    TauResourcePaths,
    derive_description,
    ordered_resource_dirs,
    parse_markdown_resource,
)

_TEMPLATE_VARIABLE_RE = re.compile(r"{{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*}}")
_PROMPT_ARGUMENT_RE = re.compile(
    r"\$\{(\d+|ARGUMENTS|@):-([^}]*)\}|\$\{@:(\d+)(?::(\d+))?\}|\$(ARGUMENTS|@|\d+)"
)
_ARGUMENT_TEMPLATE_VARIABLES = {"arguments", "args"}
_RESERVED_TEMPLATE_NAMES = frozenset({"prompts", "skills", "tools", "reload"})


def is_prompt_template_candidate(path: Path) -> bool:
    """Return whether a directory entry is eligible for prompt loading."""
    return path.suffix.lower() == ".md" and path.stem.casefold() not in _RESERVED_TEMPLATE_NAMES


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A markdown prompt template resource."""

    name: str
    path: Path
    content: str
    description: str | None = None
    origin: ResourceOrigin = "host"
    """Where `path` is: on the loop's host, or in the session's workspace."""


def load_prompt_templates(paths: TauResourcePaths | None = None) -> list[PromptTemplate]:
    """Load markdown prompt templates from Tau and `.agents` resource directories."""
    resource_paths = paths or TauResourcePaths()
    templates_by_name: dict[str, PromptTemplate] = {}
    for prompts_dir in _ordered_prompt_dirs(resource_paths, resource_paths.host_project()):
        templates, diagnostics = run_host(
            _load_prompt_templates_from_dir_with_diagnostics(prompts_dir)
        )
        if diagnostics:
            raise ResourceError(diagnostics[0].message)
        for template in templates:
            templates_by_name[template.name] = template
    return sorted(templates_by_name.values(), key=lambda template: template.name)


def load_prompt_templates_with_diagnostics(
    paths: TauResourcePaths | None = None,
) -> tuple[list[PromptTemplate], list[ResourceDiagnostic]]:
    """Load prompt templates and return non-fatal discovery diagnostics."""
    resource_paths = paths or TauResourcePaths()
    return run_host(read_prompt_templates(resource_paths, resource_paths.host_project()))


async def read_prompt_templates(
    paths: TauResourcePaths,
    project: ProjectResources | None,
) -> tuple[list[PromptTemplate], list[ResourceDiagnostic]]:
    """Read the user's templates from the host and a project's through its reader.

    `load_prompt_templates_with_diagnostics` is the same for a project on the
    host.
    """
    templates_by_name: dict[str, PromptTemplate] = {}
    diagnostics: list[ResourceDiagnostic] = []
    for prompts_dir in _ordered_prompt_dirs(paths, project):
        templates, directory_diagnostics = await _load_prompt_templates_from_dir_with_diagnostics(
            prompts_dir
        )
        diagnostics.extend(directory_diagnostics)
        for template in templates:
            previous = templates_by_name.get(template.name)
            if previous is not None:
                diagnostics.append(
                    ResourceDiagnostic(
                        kind="prompt",
                        name=template.name,
                        path=template.path,
                        message=f"overrides lower-precedence resource at {previous.path}",
                    )
                )
            templates_by_name[template.name] = template
    return sorted(templates_by_name.values(), key=lambda template: template.name), diagnostics


def _ordered_prompt_dirs(
    paths: TauResourcePaths, project: ProjectResources | None
) -> list[ResourceDir]:
    return ordered_resource_dirs(
        paths.user_prompts_dirs, () if project is None else project.prompts_dirs, project
    )


def parse_prompt_template_arguments(text: str) -> list[str]:
    """Parse prompt invocation arguments using Pi's simple quote rules."""
    arguments: list[str] = []
    current: list[str] = []
    quote: str | None = None

    for character in text:
        if quote is not None:
            if character == quote:
                quote = None
            else:
                current.append(character)
        elif character in {"'", '"'}:
            quote = character
        elif character.isspace():
            if current:
                arguments.append("".join(current))
                current = []
        else:
            current.append(character)

    if current:
        arguments.append("".join(current))
    return arguments


def substitute_prompt_template_args(content: str, arguments: Sequence[str]) -> str:
    """Substitute Pi-compatible positional and aggregate prompt arguments."""
    all_arguments = " ".join(arguments)

    def replace(match: re.Match[str]) -> str:
        default_target = match.group(1)
        if default_target is not None:
            default_value = match.group(2) or ""
            if default_target in {"@", "ARGUMENTS"}:
                value = all_arguments
            else:
                index = int(default_target) - 1
                value = arguments[index] if 0 <= index < len(arguments) else ""
            return value or default_value

        slice_start = match.group(3)
        if slice_start is not None:
            start = max(int(slice_start) - 1, 0)
            slice_length = match.group(4)
            if slice_length is None:
                return " ".join(arguments[start:])
            return " ".join(arguments[start : start + int(slice_length)])

        simple = match.group(5) or ""
        if simple in {"@", "ARGUMENTS"}:
            return all_arguments
        index = int(simple) - 1
        return arguments[index] if 0 <= index < len(arguments) else ""

    return _PROMPT_ARGUMENT_RE.sub(replace, content)


def render_prompt_template(
    template: PromptTemplate,
    variables: Mapping[str, str],
    *,
    missing: str | None = None,
) -> str:
    """Render a prompt template using `{{ variable }}` placeholders.

    By default, missing variables raise `ResourceError`. Callers that treat
    templates as user-facing shortcuts can pass `missing` to render absent
    variables as a fallback string instead.
    """

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        value = variables.get(name)
        if value is None:
            if missing is None:
                raise ResourceError(f"Missing prompt template variable: {name}")
            return missing
        return value

    return _TEMPLATE_VARIABLE_RE.sub(replace, template.content)


def expand_prompt_template_command(
    text: str,
    templates: Sequence[PromptTemplate],
) -> str | None:
    """Expand `/name [arguments]` text with a loaded prompt template.

    Template names are matched by markdown filename stem. Invocation arguments use
    Pi-compatible `$1`, `$2`, `$@`, and `$ARGUMENTS` placeholders, including default
    values and simple slices. Legacy `{{ arguments }}` and `{{ args }}` placeholders
    remain supported. If a template has no argument placeholder, arguments are
    appended after a blank line.
    """
    stripped = text.strip()
    if not stripped.startswith("/") or stripped.startswith("//") or stripped.startswith("/skill:"):
        return None

    name, args = _parse_prompt_template_command(stripped)
    if not name:
        return None

    template = _find_prompt_template(name, templates)
    if template is None:
        return None

    arguments = parse_prompt_template_arguments(args)
    argument_text = " ".join(arguments)
    rendered = substitute_prompt_template_args(template.content, arguments)
    rendered = render_prompt_template(
        replace(template, content=rendered),
        {"arguments": argument_text, "args": argument_text},
        missing="",
    )
    if arguments and not _template_references_arguments(template.content):
        return f"{rendered.rstrip()}\n\n{args}"
    return rendered


def _template_references_arguments(content: str) -> bool:
    return bool(_PROMPT_ARGUMENT_RE.search(content)) or any(
        match.group(1) in _ARGUMENT_TEMPLATE_VARIABLES
        for match in _TEMPLATE_VARIABLE_RE.finditer(content)
    )


def _find_prompt_template(
    name: str,
    templates: Sequence[PromptTemplate],
) -> PromptTemplate | None:
    normalized_name = name.strip().removeprefix("/").lower()
    for template in templates:
        if template.name.lower() == normalized_name:
            return template
    return None


def _parse_prompt_template_command(text: str) -> tuple[str, str]:
    match = re.match(r"^/([^\s]+)(?:\s+([\s\S]*))?$", text)
    if match is None:
        return "", ""
    return match.group(1).lower(), (match.group(2) or "").strip()


async def _load_prompt_templates_from_dir_with_diagnostics(
    prompts_dir: ResourceDir,
) -> tuple[list[PromptTemplate], list[ResourceDiagnostic]]:
    entries = await prompts_dir.reader.list_dir(prompts_dir.path)
    if entries is None:
        return [], []

    directory = Path(prompts_dir.path)
    templates: list[PromptTemplate] = []
    diagnostics: list[ResourceDiagnostic] = []
    wanted: list[Path] = []
    for entry in entries:
        path = directory / entry.name
        if not entry.name.endswith(".md"):
            continue
        name = path.stem
        if not is_prompt_template_candidate(path):
            diagnostics.append(
                ResourceDiagnostic(
                    kind="prompt",
                    name=name,
                    path=path,
                    message=(
                        f"prompt template name is reserved by the built-in /{name.casefold()} "
                        "command; template ignored"
                    ),
                )
            )
            continue
        wanted.append(path)

    texts = await prompts_dir.reader.read_texts([prompts_dir.path / path.name for path in wanted])
    for path, text in zip(wanted, texts, strict=True):
        name = path.stem
        if isinstance(text, str):
            templates.append(_build_prompt_template(name, path, text, prompts_dir.reader.origin))
            continue
        reason = "it is no longer there" if text is None else str(text)
        diagnostics.append(
            ResourceDiagnostic(
                kind="prompt",
                name=name,
                path=path,
                message=f"could not read prompt template: {reason}",
                severity="error",
            )
        )
    return templates, diagnostics


def _build_prompt_template(
    name: str, path: Path, raw: str, origin: ResourceOrigin = "host"
) -> PromptTemplate:
    metadata, content = parse_markdown_resource(raw)
    description = metadata.get("description") or derive_description(content)
    return PromptTemplate(
        name=name, path=path, content=content, description=description, origin=origin
    )
