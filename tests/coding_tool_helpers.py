"""The built-in workspace tools over a local directory, for tests that need the set."""

from __future__ import annotations

from pathlib import Path

from tau_agent.tools import AgentTool
from tau_coding.tools import (
    bash_default_timeout_seconds,
    create_bash_tool,
    create_edit_tool,
    create_read_tool,
    create_write_tool,
)


def local_coding_tools(
    cwd: str | Path | None = None, *, shell_command_prefix: str | None = None
) -> list[AgentTool]:
    """Return `read`, `write`, `edit` and `bash` rooted at `cwd`, as a session orders them."""
    return [
        create_read_tool(cwd=cwd),
        create_write_tool(cwd=cwd),
        create_edit_tool(cwd=cwd),
        create_bash_tool(
            cwd=cwd,
            shell_command_prefix=shell_command_prefix,
            default_timeout=bash_default_timeout_seconds(),
        ),
    ]
