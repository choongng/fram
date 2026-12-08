"""Publish the built-in workspace tools on an executor.

The tools themselves live in their own modules (`tau_exec.read_tool` and the
rest). This module is where an executor is given them, each wrapped so that a
call whose arguments never parsed is refused with an explanation.
"""

from __future__ import annotations

from functools import partial

from tau_exec.bash_tool import (
    DEFAULT_BASH_TIMEOUT_SECONDS,
    bash_tool,
    bash_tool_spec,
    described_as_bash,
)
from tau_exec.edit_tool import EDIT_TOOL_SPEC, edit, prepare_edit_arguments
from tau_exec.executor import LocalExecutor, ToolSpec
from tau_exec.read_tool import READ_TOOL_SPEC, read
from tau_exec.tool_args import refusing_cut_off_arguments
from tau_exec.write_tool import WRITE_TOOL_SPEC, write


def register_read_tool(executor: LocalExecutor, *, lists_refs: bool = False) -> None:
    """Publish `read` on `executor`; `lists_refs` as `register_builtin_tools` says."""
    run = partial(read, lists_refs=True) if lists_refs else read
    executor.register_tool(READ_TOOL_SPEC, refusing_cut_off_arguments(READ_TOOL_SPEC, run))


def register_write_tool(executor: LocalExecutor, *, lists_refs: bool = False) -> None:
    """Publish `write` on `executor`; `lists_refs` as `register_builtin_tools` says."""
    run = partial(write, lists_refs=True) if lists_refs else write
    executor.register_tool(WRITE_TOOL_SPEC, refusing_cut_off_arguments(WRITE_TOOL_SPEC, run))


def register_edit_tool(executor: LocalExecutor, *, lists_refs: bool = False) -> None:
    """Publish `edit` on `executor`; `lists_refs` as `register_builtin_tools` says."""
    run = partial(edit, lists_refs=True) if lists_refs else edit
    executor.register_tool(
        EDIT_TOOL_SPEC,
        refusing_cut_off_arguments(EDIT_TOOL_SPEC, run),
        prepare_arguments=prepare_edit_arguments,
    )


async def register_bash_tool(
    executor: LocalExecutor,
    *,
    shell_command_prefix: str | None = None,
    default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS,
) -> ToolSpec:
    """Publish `bash` on `executor` and return its spec.

    The spec is worded for the shell the executor's workspace runs commands
    under, which is why the workspace is asked first.
    """
    info = await (await executor.workspace()).info()
    spec = bash_tool_spec(runs_bash=described_as_bash(info), default_timeout=default_timeout)
    execute = bash_tool(shell_command_prefix=shell_command_prefix, default_timeout=default_timeout)
    executor.register_tool(spec, refusing_cut_off_arguments(spec, execute))
    return spec


async def register_builtin_tools(
    executor: LocalExecutor,
    *,
    shell_command_prefix: str | None = None,
    bash_default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS,
    lists_refs: bool = False,
) -> None:
    """Publish `read`, `write`, `edit` and `bash` on `executor`, in that order.

    With `lists_refs`, `read`, `write` and `edit` list the file they touched
    in their `details`, for a session that keeps a ref table
    (`tau_exec.file_refs`); without it they list nothing and do no extra work.
    """
    register_read_tool(executor, lists_refs=lists_refs)
    register_write_tool(executor, lists_refs=lists_refs)
    register_edit_tool(executor, lists_refs=lists_refs)
    await register_bash_tool(
        executor,
        shell_command_prefix=shell_command_prefix,
        default_timeout=bash_default_timeout,
    )


__all__ = [
    "register_bash_tool",
    "register_builtin_tools",
    "register_edit_tool",
    "register_read_tool",
    "register_write_tool",
]
