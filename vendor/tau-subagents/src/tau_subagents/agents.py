"""Agent type definitions for the subagents extension.

Agent types are markdown files with frontmatter, mirroring pi-subagents:

    .tau/agents/<name>.md          project agent types (win on conflicts),
                                   read through the project's workspace
    ~/.tau/agents/<name>.md        user agent types, on this machine

(`TAU_HOME` moves `~/.tau` and `TAU_PROJECT_DIRNAME` renames the project
`.tau`, as they do for Tau.)

The filename is the type name, the body is the subagent's system prompt, and
frontmatter supports `description`, `tools` (comma-separated allow-list of
built-in tool names, or `*`), `model`, `thinking` (a Tau thinking level),
`max_turns`, `skills`, `prompt_mode` (`replace` or `append`), `memory`
(`user`, `project`, or `local`), and `isolation` (`worktree`).

Children discover skills natively through Tau's own machinery by default.
`skills: <csv>` additionally preloads the named skills' bodies into the
system prompt; `skills: true`/`*`/`all` pins resource discovery (skills and
project context files) to the parent cwd, which only matters under worktree
isolation; `skills: none`/`false` disables skill discovery entirely.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tau_coding.resources import parse_markdown_resource
from tau_coding.thinking import THINKING_LEVELS
from tau_exec import Workspace

from .paths import project_tau_dirname, tau_home

# "fork" is reserved: a file of that name would silently turn forks into
# ordinary subagents (fork-ness is not a frontmatter feature).
RESERVED_TYPE = "fork"
# An agent file is a prompt. One longer than this is not loaded.
AGENT_FILE_MAX_BYTES = 1_000_000


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    """One spawnable subagent type."""

    name: str
    description: str
    system_prompt: str | None = None
    tools: tuple[str, ...] | None = None
    model: str | None = None
    thinking: str | None = None
    max_turns: int | None = None
    skills: tuple[str, ...] | bool | None = None
    prompt_mode: str = "replace"
    memory: str | None = None
    isolation: str | None = None
    inherit_context: bool | None = None
    # Built-in only (not parseable from frontmatter): fork-ness overrides
    # tools, model, thinking, and the whole prompt assembly, so a .md file
    # declaring it would have every other key silently ignored.
    fork: bool = False


DEFAULT_AGENT_TYPES: tuple[AgentDefinition, ...] = (
    AgentDefinition(
        name="general",
        description=(
            "General-purpose agent with the full coding toolset for research and"
            " multi-step tasks; does the work itself."
        ),
    ),
    AgentDefinition(
        name="fork",
        description=(
            "Continues this conversation: starts with its full message history"
            " (tool calls and results included), system prompt, tools, and"
            " model. Provider, model, thinking, and isolated are fixed to the"
            " parent's."
        ),
        fork=True,
    ),
    AgentDefinition(
        name="explore",
        description="Read-only agent for searching and summarizing code without editing.",
        tools=("read", "bash"),
        system_prompt=(
            "You are a read-only exploration agent. Investigate the codebase and"
            " report findings. Never modify files; use bash only for read-only"
            " commands such as ls, grep, find, and git log."
        ),
    ),
)


async def load_agent_definitions(
    workspace: Workspace, home: Path | None = None
) -> dict[str, AgentDefinition]:
    """Load agent types: built-in defaults, then user files, then project files.

    The user's files are in the Tau home, on this machine. The project's are
    files of the project, listed and read through its workspace.
    """
    definitions = await asyncio.to_thread(load_user_agent_definitions, home)
    definitions.update(await load_project_agent_definitions(workspace))
    return definitions


def load_user_agent_definitions(home: Path | None = None) -> dict[str, AgentDefinition]:
    """The built-in agent types and the user's: all there is without a project."""
    definitions = {definition.name: definition for definition in DEFAULT_AGENT_TYPES}
    agents_dir = tau_home(home) / "agents"
    if not agents_dir.is_dir():
        return definitions
    for path in sorted(agents_dir.glob("*.md")):
        if path.stem == RESERVED_TYPE:
            continue
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        definitions[path.stem] = parse_agent_definition(path.stem, raw, str(path))
    return definitions


async def load_project_agent_definitions(workspace: Workspace) -> dict[str, AgentDefinition]:
    """The agent types the project defines, by name."""
    agents_dir = f"{project_tau_dirname()}/agents"
    # A project that cannot be read defines no types. A remote workspace fails
    # in more ways than a file does (a lost connection, an error on the far
    # side), and each is a project that cannot be read.
    try:
        entries = await workspace.list_dir(agents_dir)
    except Exception:
        return {}
    # A link is read like the file it names, as a glob of the folder read it.
    paths = sorted(
        entry.path
        for entry in entries
        if entry.kind in ("file", "symlink")
        and entry.path.endswith(".md")
        and _stem(entry.path) != RESERVED_TYPE
    )
    if not paths:
        return {}
    try:
        chunks = await workspace.read_files(paths, max_bytes_each=AGENT_FILE_MAX_BYTES)
    except Exception:
        return {}
    definitions: dict[str, AgentDefinition] = {}
    for path, chunk in zip(paths, chunks, strict=True):
        # A prompt cut short would run as if it were whole, so it is left out.
        if chunk is None or not chunk.eof:
            continue
        try:
            raw = chunk.data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        definitions[_stem(path)] = parse_agent_definition(_stem(path), raw, path)
    return definitions


def _stem(path: str) -> str:
    return PurePosixPath(path).stem


def format_agent_type_list(definitions: dict[str, AgentDefinition]) -> str:
    """Format agent types for tool descriptions and the /agents command."""
    lines = []
    for name in sorted(definitions):
        definition = definitions[name]
        lines.append(f"- {name}: {definition.description}")
    return "\n".join(lines)


def parse_agent_definition(name: str, raw: str, source: str) -> AgentDefinition:
    """Read one agent type from the text of its file."""
    metadata, body = parse_markdown_resource(raw)
    tools = _parse_tools(metadata.get("tools"))
    return AgentDefinition(
        name=name,
        description=metadata.get("description") or f"Custom agent type from {source}",
        system_prompt=body.strip() or None,
        tools=tools,
        model=metadata.get("model") or None,
        thinking=(
            metadata.get("thinking")
            if metadata.get("thinking") in THINKING_LEVELS
            else None
        ),
        max_turns=_parse_max_turns(metadata.get("max_turns")),
        skills=_parse_skills(metadata.get("skills")),
        prompt_mode="append" if metadata.get("prompt_mode") == "append" else "replace",
        memory=(
            metadata.get("memory")
            if metadata.get("memory") in ("user", "project", "local")
            else None
        ),
        isolation="worktree" if metadata.get("isolation") == "worktree" else None,
        inherit_context=_parse_bool(metadata.get("inherit_context")),
    )


def _parse_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    stripped = str(raw).strip().lower()
    if stripped in ("true", "yes", "1"):
        return True
    if stripped in ("false", "no", "0"):
        return False
    return None


def _parse_tools(raw: str | None) -> tuple[str, ...] | None:
    if raw is None or raw.strip() in ("", "*", "all"):
        return None
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_skills(raw: str | None) -> tuple[str, ...] | bool | None:
    """Parse `skills:` into four states.

    None = omitted (Tau's native discovery, default); tuple = named preload;
    True (`true`/`*`/`all`) = pin discovery to the parent cwd; False
    (`none`/`false`) = disable skill discovery.
    """
    if raw is None:
        return None
    stripped = raw.strip().lower()
    if stripped == "":
        return None
    if stripped in ("none", "false"):
        return False
    if stripped in ("*", "all", "true"):
        return True
    return tuple(part.strip() for part in raw.split(",") if part.strip()) or None


def _parse_max_turns(raw: str | None) -> int | None:
    """Parse a non-negative int turn limit (0 = unlimited); invalid → None."""
    if raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None
