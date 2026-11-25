"""Child system prompt assembly for subagents, ported from pi-subagents.

Two modes, selected by agent frontmatter `prompt_mode`:

- `replace` (default): the agent body becomes the child's base prompt
  (`custom_system_prompt`), with any preloaded skill sections appended.
- `append`: the parent session's full system prompt is kept verbatim as a
  byte-identical prefix, followed by pi's sub-agent bridge, the sub-agent
  role, an `<active_agent/>` tag, an environment block, the agent body
  wrapped in `<agent_instructions>`, and skill sections. The result is a
  full system prompt override.

Every child is told it is a sub-agent (`sub_agent_role`), in either mode and
also when it has no prompt of its own and runs on Tau's default one. Without
that, a child reads its task as a request from a person and may hand it to
another agent, as its parent did.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from tau_coding import TauResourcePaths
from tau_coding.resources import ResourceError, project_resources
from tau_coding.skills import Skill, format_skill_invocation, read_skills
from tau_exec import ExecSpec, Workspace, run

from .paths import tau_home

if TYPE_CHECKING:
    from .agents import AgentDefinition

GIT_TIMEOUT_SECONDS = 5

SUB_AGENT_BRIDGE = """<sub_agent_context>
You are operating as a sub-agent invoked to handle a specific task.
- Use the read tool instead of cat/head/tail
- Use the edit tool instead of sed/awk
- Use the write tool instead of echo/heredoc
- Use the find tool instead of bash find/ls for file search
- Use the grep tool instead of bash grep/rg for content search
- Make independent tool calls in parallel
- Use absolute file paths
- Do not use emojis
- Be concise but complete
</sub_agent_context>"""

# Kept short and first-person-plain: small models follow it, and it is paid
# for on every child request.
_ROLE_DO_THE_WORK = (
    "You are a sub-agent. Another agent gave you this task to do, not to pass on.\n"
    "Do the work yourself with your own tools, then report what you found or did."
)
_ROLE_WHEN_TO_SPAWN = (
    "Do not hand your task, or a reworded copy of it, to another agent. Spawn an\n"
    "agent only for a clearly separate piece of work that can run alongside yours,\n"
    "and never when you could do it with a few tool calls."
)
_ROLE_NO_AGENT_TOOL = "You have no agent tool; ignore any mention of one."
_ROLE_SECTION = re.compile(
    r"(?:\n\n)?<sub_agent_role>\n.*?\n</sub_agent_role>", re.DOTALL
)


def sub_agent_role(*, can_spawn: bool, agent_listed: bool = False) -> str:
    """The section telling a child it is a delegate and must do its own task.

    A child that has no `agent` tool is not told when to use one. Its prompt
    can still name the tool, where the prompt was written before the tool
    was taken away; `agent_listed` says so, and the section then says the
    tool is not there.
    """
    lines = [_ROLE_DO_THE_WORK]
    if can_spawn:
        lines.append(_ROLE_WHEN_TO_SPAWN)
    elif agent_listed:
        lines.append(_ROLE_NO_AGENT_TOOL)
    body = "\n".join(lines)
    return f"<sub_agent_role>\n{body}\n</sub_agent_role>"


PARENT_CONTEXT_HEADER = """# Parent Conversation Context
The following is the conversation history from the parent session that spawned you.
Use this context to understand what has been discussed and decided so far.

"""

PARENT_CONTEXT_FOOTER = """

---
# Your Task (below)
"""


def build_parent_context(transcript: object) -> str:
    """Text digest of the parent conversation (pi's buildParentContext).

    Keeps user and assistant text turns; drops tool results (too verbose for
    context, matching pi). Tau folds compaction summaries into user messages
    during replay, so they appear as [User] turns rather than pi's [Summary]
    framing. Returns "" when there is nothing to inherit.
    """
    parts: list[str] = []
    for message in transcript or ():  # type: ignore[union-attr]
        role = getattr(message, "role", None)
        if role not in ("user", "assistant"):
            continue
        # Pi-protocol messages carry block content; `.text` joins the text
        # blocks (and is a plain-str passthrough on user messages).
        text = getattr(message, "text", None)
        if not isinstance(text, str):
            continue
        text = text.strip()
        if text:
            label = "User" if role == "user" else "Assistant"
            parts.append(f"[{label}]: {text}")
    if not parts:
        return ""
    return PARENT_CONTEXT_HEADER + "\n\n".join(parts) + PARENT_CONTEXT_FOOTER


async def load_available_skills(
    workspace: Workspace, home: Path | None = None
) -> list[Skill]:
    """Load the skills a session in `workspace` sees.

    The user's are read from the Tau home on this machine and the project's
    (`.tau/skills`, which override the user's) through the workspace.
    """
    paths = user_resource_paths(home)
    project = await project_resources(workspace, dirname=paths.project_dirname)
    skills, diagnostics = await read_skills(paths, project)
    for diagnostic in diagnostics:
        if diagnostic.severity == "error":
            raise ResourceError(diagnostic.message)
    return skills


def user_resource_paths(home: Path | None = None) -> TauResourcePaths:
    """The user's resource folders; a project's are read through a workspace."""
    return TauResourcePaths(root=tau_home(home))


async def resolve_skill_blocks(
    names: tuple[str, ...] | None, workspace: Workspace, home: Path | None = None
) -> list[tuple[str, str]]:
    """Resolve named skills to (name, block) pairs; missing → placeholder."""
    if not names:
        return []
    try:
        available = {
            skill.name: skill for skill in await load_available_skills(workspace, home)
        }
    except Exception:  # noqa: BLE001 - unreadable skill dirs degrade to placeholders
        available = {}
    blocks: list[tuple[str, str]] = []
    for name in names:
        skill = available.get(name)
        if skill is None:
            blocks.append((name, f'(Skill "{name}" not found)'))
        else:
            blocks.append((name, format_skill_invocation(skill)))
    return blocks


def build_child_system_prompt(
    definition: AgentDefinition,
    *,
    parent_prompt: str | None,
    environment: str,
    skill_blocks: list[tuple[str, str]],
    memory_block: str | None = None,
    role: str | None = None,
) -> str | None:
    """Assemble the child system prompt for one agent definition.

    Append mode (with a parent prompt available) returns a full system prompt
    override incorporating `environment` (from `detect_environment`) and
    `role` (from `sub_agent_role`). The parent can be a sub-agent too, whose
    prompt has a bridge and a role of its own; those are taken out, so the
    child has one of each, and the role is the one for its own depth.
    Otherwise returns a base prompt for
    `custom_system_prompt`, or None to keep the default coding prompt; `role`
    is not in it, because there may be no base prompt to put it in. The
    caller passes it as `append_system_prompt`, which Tau adds after either
    base. Extras follow pi's order: memory block first, then skill sections.
    """
    if definition.prompt_mode == "append" and parent_prompt:
        custom_section = ""
        if definition.system_prompt:
            custom_section = (
                "\n\n<agent_instructions>\n"
                f"{definition.system_prompt}\n"
                "</agent_instructions>"
            )
        extras: list[str] = []
        if memory_block:
            extras.append(memory_block)
        extras.extend(
            f"\n# Preloaded Skill: {name}\n{block}" for name, block in skill_blocks
        )
        extras_suffix = "\n\n" + "\n".join(extras) if extras else ""
        role_section = f"{role}\n\n" if role else ""
        prefix = _ROLE_SECTION.sub("", parent_prompt)
        prefix = prefix.replace(f"\n\n{SUB_AGENT_BRIDGE}", "")
        return (
            f"{prefix}\n\n{SUB_AGENT_BRIDGE}\n\n{role_section}"
            f'<active_agent name="{definition.name}"/>\n\n'
            f"{environment}{custom_section}{extras_suffix}"
        )
    parts: list[str] = []
    if definition.system_prompt:
        parts.append(definition.system_prompt)
    if memory_block:
        parts.append(memory_block)
    parts.extend(f"# Preloaded Skill: {name}\n{block}" for name, block in skill_blocks)
    return "\n\n".join(parts) if parts else None


async def detect_environment(workspace: Workspace) -> str:
    """Build the append-mode environment block for the workspace a child acts on."""
    info = await workspace.info()
    return (
        "# Environment\n"
        f"Working directory: {info.root}\n"
        f"{await _git_status_line(workspace)}\n"
        f"Platform: {info.platform}"
    )


# A workspace hands back what a command printed as one stream. Git warns on
# standard error (an unsafe directory, a deprecated setting), and a warning
# read as the answer made a repository look like none, or named a branch after
# the warning. So standard error is sent nowhere before git starts.
_QUIET_GIT = ("sh", "-c", 'exec git "$@" 2>/dev/null', "git")
_QUIET_GIT_WINDOWS = ("cmd", "/d", "/c", "git")


async def _git(workspace: Workspace, *arguments: str) -> str | None:
    """Return what a git command printed in the workspace, or None if it failed.

    Only its standard output: see `_QUIET_GIT`.
    """
    try:
        if (await workspace.info()).platform == "win32":
            argv = (*_QUIET_GIT_WINDOWS, *arguments, "2>NUL")
        else:
            argv = (*_QUIET_GIT, *arguments)
        output, status = await run(
            workspace, ExecSpec(argv=argv, timeout=GIT_TIMEOUT_SECONDS)
        )
    except Exception:  # noqa: BLE001 - no git there, or the workspace failed
        return None
    if status.exit_code != 0:
        return None
    return output.decode("utf-8", errors="replace").strip()


async def _git_status_line(workspace: Workspace) -> str:
    if await _git(workspace, "rev-parse", "--is-inside-work-tree") != "true":
        return "Not a git repository"
    name = await _git(workspace, "branch", "--show-current")
    if name and len(name.split()) == 1:
        return f"Git repository: yes\nBranch: {name}"
    return "Git repository: yes"
