"""Per-agent persistent memory, ported from pi-subagents.

Agent types opt in with frontmatter `memory: user|project|local`, mapping to:

    user      ~/.tau/agent-memory/<name>/         on this machine
    project   .tau/agent-memory/<name>/           in the project's workspace
    local     .tau/agent-memory-local/<name>/     in the project's workspace

(`TAU_HOME` moves `~/.tau` and `TAU_PROJECT_DIRNAME` renames the project
`.tau`, as they do for Tau.)

The agent maintains its memory with the ordinary read/write/edit tools; a
prompt block injected at spawn describes the directory and shows the first
200 lines of MEMORY.md. Agents whose toolset cannot write get a read-only
variant. The user-scope directory is created for an agent that can write; a
project one appears with the first file the agent writes into it.
"""

from __future__ import annotations

import asyncio
import codecs
import re
from pathlib import Path, PurePosixPath

from tau_exec import Workspace

from .paths import project_tau_dirname, tau_home

MEMORY_SCOPES = ("user", "project", "local")
# MEMORY.md is an index of at most 200 lines; no more of it than this is read.
MEMORY_MAX_BYTES = 1_000_000
MAX_MEMORY_LINES = 200
MEMORY_TRUNCATION_SUFFIX = "\n... (truncated at 200 lines)"
MEMORY_CUT_SUFFIX = "\n... (truncated: the file is longer than was read)"

MEMORY_INSTRUCTIONS = (
    "## Memory instructions\n"
    "- MEMORY.md is your index. Keep it under 200 lines.\n"
    "- Store detailed memories in separate files in the memory directory and"
    " link them from MEMORY.md.\n"
    "- Start each memory file with frontmatter: name, description, and type"
    " (user|feedback|project|reference).\n"
    "- Update or remove outdated memories when you encounter them.\n"
    "- Maintain these files with the read/write/edit tools."
)

_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def is_valid_agent_name(name: str) -> bool:
    """Return True when name is safe to use as a memory directory component."""
    return len(name) <= 128 and _NAME_PATTERN.match(name) is not None


def user_memory_dir(agent_name: str, home: Path | None = None) -> Path | None:
    """The user-scope memory directory of an agent type, on this machine.

    None for a name that is no directory name, or a directory that is a link.
    """
    if not is_valid_agent_name(agent_name):
        return None
    memory_dir = tau_home(home) / "agent-memory" / agent_name
    if memory_dir.is_symlink():
        return None
    return memory_dir


def project_memory_path(scope: str, agent_name: str) -> str | None:
    """The memory directory of a project or local scope, from the project's root.

    A path of the workspace, for the workspace to resolve. None for another
    scope or a name that is no directory name.
    """
    if scope not in ("project", "local") or not is_valid_agent_name(agent_name):
        return None
    folder = "agent-memory" if scope == "project" else "agent-memory-local"
    return f"{project_tau_dirname()}/{folder}/{agent_name}"


def read_memory_file(memory_dir: Path) -> str | None:
    """Read MEMORY.md capped at MAX_MEMORY_LINES; None when absent/unreadable."""
    try:
        raw = (memory_dir / "MEMORY.md").read_bytes()
    except OSError:
        return None
    return cap_memory_text(raw)


def cap_memory_text(raw: bytes, *, whole: bool = True) -> str | None:
    """The text of a MEMORY.md capped at MAX_MEMORY_LINES; None when not text.

    `whole` is False when `raw` is only the start of the file. Its end may
    then fall inside a character, which is no fault of the text: the part
    of a character is dropped, and what is left is marked as cut short.
    """
    try:
        if whole:
            text = raw.decode("utf-8")
        else:
            # Not final, so a sequence that only lacks its end is held back
            # and one that is wrong is still an error.
            text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=False)
    except UnicodeDecodeError:
        return None
    lines = text.splitlines()
    if len(lines) > MAX_MEMORY_LINES:
        return "\n".join(lines[:MAX_MEMORY_LINES]) + MEMORY_TRUNCATION_SUFFIX
    return text if whole else text + MEMORY_CUT_SUFFIX


def build_memory_block(
    memory_dir: Path | str, scope: str, existing: str | None
) -> str:
    """Build the read-write memory prompt block."""
    header = (
        "# Agent Memory\n\n"
        f"You have a persistent memory directory at: {memory_dir}/\n"
        f"Memory scope: {scope}\n\n"
        "This memory persists across sessions. Use it to build up knowledge"
        " over time."
    )
    if existing:
        current = f"\n\n## Current MEMORY.md\n{existing}"
    else:
        current = (
            f"\n\nNo MEMORY.md exists yet. Create one at {memory_dir}/MEMORY.md"
            " to start building persistent memory."
        )
    return f"{header}{current}\n\n{MEMORY_INSTRUCTIONS}"


def build_read_only_memory_block(
    memory_dir: Path | str, scope: str, existing: str | None
) -> str:
    """Build the read-only memory prompt block."""
    header = (
        "# Agent Memory (read-only)\n\n"
        f"Memory directory: {memory_dir}/\n"
        f"Memory scope: {scope}\n\n"
        "You have read-only access to this memory; do not modify it."
    )
    if existing:
        return f"{header}\n\n## Current MEMORY.md\n{existing}"
    return f"{header}\n\nNo memory is available yet."


async def prepare_memory(
    agent_name: str,
    scope: str,
    workspace: Workspace,
    *,
    read_write: bool,
    home: Path | None = None,
) -> str | None:
    """Resolve and render the memory block for one spawn.

    User-scope memory is the user's, in the Tau home on this machine. Project
    and local memory are files of the project, read through its workspace.
    """
    if scope == "user":
        return await asyncio.to_thread(
            _prepare_user_memory, agent_name, read_write, home
        )
    return await _prepare_project_memory(agent_name, scope, workspace, read_write)


def _prepare_user_memory(
    agent_name: str, read_write: bool, home: Path | None
) -> str | None:
    memory_dir = user_memory_dir(agent_name, home)
    if memory_dir is None:
        return None
    if read_write:
        try:
            memory_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        if memory_dir.is_symlink():
            return None
        existing = read_memory_file(memory_dir)
        return build_memory_block(memory_dir, "user", existing)
    existing = read_memory_file(memory_dir)
    return build_read_only_memory_block(memory_dir, "user", existing)


async def _prepare_project_memory(
    agent_name: str, scope: str, workspace: Workspace, read_write: bool
) -> str | None:
    relative = project_memory_path(scope, agent_name)
    if relative is None:
        return None
    try:
        if await _is_link(workspace, relative):
            return None
        root = (await workspace.info()).root
        (chunk,) = await workspace.read_files(
            [f"{relative}/MEMORY.md"], max_bytes_each=MEMORY_MAX_BYTES
        )
    except (OSError, ValueError):
        return None
    existing = (
        None if chunk is None else cap_memory_text(chunk.data, whole=chunk.eof)
    )
    # The agent is told the whole path: it may run in a fork of the project,
    # and its memory is the project's, not the fork's.
    memory_dir = f"{root.rstrip('/')}/{relative}"
    # Nothing is created here. The write tool makes the folders above a file,
    # so the directory appears with the first memory the agent keeps.
    if read_write:
        return build_memory_block(memory_dir, scope, existing)
    return build_read_only_memory_block(memory_dir, scope, existing)


async def _is_link(workspace: Workspace, relative: str) -> bool:
    """Whether a memory directory is a symbolic link, and so not trusted."""
    parent, _, name = relative.rpartition("/")
    try:
        entries = await workspace.list_dir(parent)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return any(
        entry.kind == "symlink" and PurePosixPath(entry.path).name == name
        for entry in entries
    )
