"""Publish the built-in workspace tools on an executor.

The tools themselves live in their own modules (`tau_exec.read_tool` and the
rest). This module is where an executor is given them, each wrapped so that a
call whose arguments never parsed is refused with an explanation.
"""

from __future__ import annotations

from tau_exec.edit_tool import EDIT_TOOL_SPEC, edit, prepare_edit_arguments
from tau_exec.executor import LocalExecutor
from tau_exec.read_tool import READ_TOOL_SPEC, read
from tau_exec.tool_args import refusing_cut_off_arguments
from tau_exec.write_tool import WRITE_TOOL_SPEC, write


def register_read_tool(executor: LocalExecutor) -> None:
    """Publish `read` on `executor`."""
    executor.register_tool(READ_TOOL_SPEC, refusing_cut_off_arguments(READ_TOOL_SPEC, read))


def register_write_tool(executor: LocalExecutor) -> None:
    """Publish `write` on `executor`."""
    executor.register_tool(WRITE_TOOL_SPEC, refusing_cut_off_arguments(WRITE_TOOL_SPEC, write))


def register_edit_tool(executor: LocalExecutor) -> None:
    """Publish `edit` on `executor`."""
    executor.register_tool(
        EDIT_TOOL_SPEC,
        refusing_cut_off_arguments(EDIT_TOOL_SPEC, edit),
        prepare_arguments=prepare_edit_arguments,
    )


__all__ = ["register_edit_tool", "register_read_tool", "register_write_tool"]
