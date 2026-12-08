"""Constructors for Tau's built-in workspace tools, and what sessions tell them.

The tools themselves live in `tau_exec` (`read_tool`, `write_tool`, `edit_tool`
and `bash_tool`) and run on an executor. Each `create_*_tool` function here
returns the `AgentTool` for one of them over a local directory: an executor of
its own, with the tool published on it, behind a proxy the agent loop can call.
A coding session builds its tools the same way over its own workspace.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from tau_agent.tools import AgentTool
from tau_coding.tool_proxy import DEFAULT_MODEL_HINTS, executor_tool_proxy
from tau_exec import LocalExecutor, LocalWorkspace, ModelHints, Workspace
from tau_exec.bash_tool import (
    DEFAULT_BASH_TIMEOUT_SECONDS as DEFAULT_BASH_TIMEOUT_SECONDS,
)
from tau_exec.bash_tool import (
    NO_OUTPUT as NO_OUTPUT,
)
from tau_exec.bash_tool import bash_tool, bash_tool_spec
from tau_exec.builtin_tools import register_edit_tool, register_read_tool, register_write_tool
from tau_exec.edit_tool import EDIT_TOOL_SPEC
from tau_exec.errors import ToolInputError as ToolInputError
from tau_exec.local_process import resolve_shell
from tau_exec.read_tool import READ_TOOL_SPEC
from tau_exec.text_output import (
    DEFAULT_MAX_OUTPUT_BYTES as DEFAULT_MAX_OUTPUT_BYTES,
)
from tau_exec.text_output import (
    DEFAULT_MAX_OUTPUT_LINES as DEFAULT_MAX_OUTPUT_LINES,
)
from tau_exec.text_output import (
    TruncationResult as TruncationResult,
)
from tau_exec.text_output import (
    append_status_block as append_status_block,
)
from tau_exec.text_output import (
    format_size as format_size,
)
from tau_exec.text_output import (
    truncate_anchored_rows as truncate_anchored_rows,
)
from tau_exec.tool_args import refusing_cut_off_arguments
from tau_exec.write_tool import WRITE_TOOL_SPEC

#: Environment variable that overrides `DEFAULT_BASH_TIMEOUT_SECONDS` for the
#: `bash` tool a session builds, so one session can run with a different bound
#: without changing anyone else's.
BASH_TIMEOUT_ENV_VAR = "TAU_BASH_TIMEOUT_SECONDS"


#: What a tool built by a `create_*_tool` function is told about the model
#: unless its caller says otherwise. No output is large enough for the executor
#: to keep a copy of: nothing here cuts the result, so the caller has it whole,
#: and nothing closes the workspace the tool made, so the copy would be left
#: behind in the temporary directory.
STANDALONE_MODEL_HINTS = replace(DEFAULT_MODEL_HINTS, keep_copy_over_bytes=sys.maxsize)


@dataclass(slots=True)
class ImageSupportState:
    """Mutable active-model image capability shared with built-in tools."""

    supported: bool | None = None


def bash_default_timeout_seconds() -> float:
    """Return the bash default timeout: `TAU_BASH_TIMEOUT_SECONDS` if set, else 600 s.

    An unset, empty, non-numeric or non-positive value falls back to
    `DEFAULT_BASH_TIMEOUT_SECONDS` rather than unbounding or breaking the tool.
    """
    raw = os.environ.get(BASH_TIMEOUT_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_BASH_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_BASH_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_BASH_TIMEOUT_SECONDS


def create_read_tool(
    *,
    cwd: str | Path | None = None,
    workspace: Workspace | None = None,
    image_support: ImageSupportState | None = None,
    lists_refs: bool = False,
) -> AgentTool:
    """Create an `AgentTool` for reading UTF-8 text files and supported images.

    The tool is `tau_exec.read_tool`, published on an executor of its own over
    `workspace`, or over a local workspace rooted at `cwd` (the process's
    working directory when that is left out too). `image_support` says, at each
    call, whether the model takes images; left out, it is taken to. With
    `lists_refs`, a result lists the lines it showed as a ref
    (`tau_exec.file_refs`), for a session that keeps a ref table.
    """
    executor = LocalExecutor(_workspace(cwd, workspace))
    register_read_tool(executor, lists_refs=lists_refs)
    return executor_tool_proxy(
        executor,
        READ_TOOL_SPEC,
        hints=lambda: model_hints_for(
            image_support=image_support,
            keep_copy_over_bytes=STANDALONE_MODEL_HINTS.keep_copy_over_bytes,
        ),
    )


def create_write_tool(
    *,
    cwd: str | Path | None = None,
    workspace: Workspace | None = None,
    lists_refs: bool = False,
) -> AgentTool:
    """Create an `AgentTool` for creating or overwriting UTF-8 text files.

    The tool is `tau_exec.write_tool`, over `workspace` or a local workspace
    rooted at `cwd`, as `create_read_tool` describes; with `lists_refs`, a
    result lists the file as it now is as a ref.
    """
    executor = LocalExecutor(_workspace(cwd, workspace))
    register_write_tool(executor, lists_refs=lists_refs)
    return executor_tool_proxy(executor, WRITE_TOOL_SPEC, hints=lambda: STANDALONE_MODEL_HINTS)


def create_edit_tool(
    *,
    cwd: str | Path | None = None,
    workspace: Workspace | None = None,
    lists_refs: bool = False,
) -> AgentTool:
    """Create an `AgentTool` for exact, validated text replacement in one file.

    The tool is `tau_exec.edit_tool`, over `workspace` or a local workspace
    rooted at `cwd`, as `create_read_tool` describes; with `lists_refs`, a
    result lists the file as it now is as a ref.
    """
    executor = LocalExecutor(_workspace(cwd, workspace))
    register_edit_tool(executor, lists_refs=lists_refs)
    return executor_tool_proxy(executor, EDIT_TOOL_SPEC, hints=lambda: STANDALONE_MODEL_HINTS)


def _workspace(cwd: str | Path | None, workspace: Workspace | None) -> Workspace:
    if workspace is not None:
        return workspace
    return LocalWorkspace(Path.cwd() if cwd is None else cwd)


def model_hints_for(
    *,
    image_support: ImageSupportState | None = None,
    keep_copy_over_bytes: int = DEFAULT_MODEL_HINTS.keep_copy_over_bytes,
) -> ModelHints:
    """Return what a tool call is told about a model with this image support.

    A model whose image support is unknown is taken to accept images. No
    provider reports a size limit for one image, so none is passed and the
    executor's own limit applies.
    """
    return ModelHints(
        accepts_images=image_support is None or image_support.supported is not False,
        max_image_bytes=None,
        keep_copy_over_bytes=keep_copy_over_bytes,
    )


def create_bash_tool(
    *,
    cwd: str | Path | None = None,
    workspace: Workspace | None = None,
    shell_command_prefix: str | None = None,
    default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS,
    hints: Callable[[], ModelHints] = lambda: STANDALONE_MODEL_HINTS,
    env: Callable[[], Mapping[str, str]] = dict,
    asks_for_description: bool = True,
) -> AgentTool:
    """Create an `AgentTool` for executing shell commands with captured output.

    The tool is `tau_exec.bash_tool`, over `workspace` or a local workspace
    rooted at `cwd`, as `create_read_tool` describes. It is worded for the
    shell this machine runs commands under, so a `workspace` passed in should
    be one on this machine. `tau_exec.builtin_tools.register_bash_tool` asks
    the workspace instead. `hints` says, at each call, what the tool is told
    about the model. Left out, the executor keeps no copy of a large output
    (see `STANDALONE_MODEL_HINTS`); a session passes its own. `env`, read at
    each call too, is added to the environment of the commands.
    `asks_for_description` is passed on to `tau_exec.bash_tool`.
    """
    executor = LocalExecutor(_workspace(cwd, workspace))
    _shell, is_bash = resolve_shell()
    spec = bash_tool_spec(
        runs_bash=is_bash or sys.platform == "win32", default_timeout=default_timeout
    )
    execute = bash_tool(
        shell_command_prefix=shell_command_prefix,
        default_timeout=default_timeout,
        asks_for_description=asks_for_description,
    )
    executor.register_tool(spec, refusing_cut_off_arguments(spec, execute))
    return executor_tool_proxy(executor, spec, hints=hints, env=env)
