"""Publish the built-in workspace tools on an executor.

The tools themselves live in their own modules (`tau_exec.read_tool` and the
rest). This module is where an executor is given them, each wrapped so that a
call whose arguments never parsed is refused with an explanation.
"""

from __future__ import annotations

from tau_exec.executor import LocalExecutor
from tau_exec.read_tool import READ_TOOL_SPEC, read
from tau_exec.tool_args import refusing_cut_off_arguments


def register_read_tool(executor: LocalExecutor) -> None:
    """Publish `read` on `executor`."""
    executor.register_tool(READ_TOOL_SPEC, refusing_cut_off_arguments(READ_TOOL_SPEC, read))


__all__ = ["register_read_tool"]
