"""Built-in filesystem and shell tools for Tau coding sessions.

The module exposes factory functions that create provider-neutral `AgentTool`
objects plus richer `ToolDefinition` objects for callers that need prompt
metadata and JSON schemas. The tools operate relative to a configurable working
directory, return structured `AgentToolResult` values, and keep local
filesystem/shell behavior outside the reusable `tau_agent` package.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any

from tau_agent.messages import TextContent
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    AsyncToolArgumentPreparer,
    ToolArgumentPreparer,
    ToolCancellationToken,
    ToolOutputWindow,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_coding.tool_proxy import DEFAULT_MODEL_HINTS, executor_tool_proxy
from tau_exec import LocalExecutor, LocalWorkspace, ModelHints, Workspace
from tau_exec.builtin_tools import register_read_tool
from tau_exec.edits import (
    apply_edits_to_normalized_content,
    detect_line_ending,
    file_lock,
    generate_diff_string,
    generate_unified_patch,
    normalize_to_lf,
    restore_line_endings,
    strip_bom,
)
from tau_exec.errors import ToolInputError as ToolInputError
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
from tau_exec.tool_args import cut_off_arguments_error, optional_float_arg, str_arg

#: Seconds a model-issued bash command may run when the call names no timeout.
#: Long enough for a test suite or a build; short enough that a command that
#: never ends hands control back instead of holding the turn forever.
DEFAULT_BASH_TIMEOUT_SECONDS = 600.0
#: Environment variable that overrides `DEFAULT_BASH_TIMEOUT_SECONDS` for the
#: tools `create_coding_tools` builds, so one session can run with a different
#: bound without changing anyone else's.
BASH_TIMEOUT_ENV_VAR = "TAU_BASH_TIMEOUT_SECONDS"
#: What `bash` returns for a command that printed nothing.
NO_OUTPUT = "(no output)"


def _resolve_posix_shell() -> tuple[str | None, bool]:
    """Return the shell the bash tool runs on POSIX and whether it is bash.

    The tool is named and described as bash, so models write bashisms such as
    `${PIPESTATUS[0]}` or `[[ ... ]]`. `create_subprocess_shell` defaults to
    `/bin/sh`, which is dash on Debian-family systems and rejects them. Bash is
    therefore resolved from `PATH`; only when it is absent does the tool fall
    back to the system shell (`None` lets Python choose it, usually `/bin/sh`)
    and say so in its description.
    """
    bash = shutil.which("bash")
    if bash is not None:
        return bash, True
    return None, False


@dataclass(slots=True)
class ImageSupportState:
    """Mutable active-model image capability shared with built-in tools."""

    supported: bool | None = None


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Complete definition for a coding tool before provider conversion.

    A definition contains the tool name, user-facing description, prompt
    metadata, JSON input schema, and async executor. `to_agent_tool()` converts
    it into the smaller `AgentTool` type consumed by the provider-neutral agent
    loop while preserving prompt metadata for clients that render tool guidance.
    """

    name: str
    description: str
    prompt_snippet: str
    prompt_guidelines: tuple[str, ...]
    input_schema: Mapping[str, JSONValue]
    executor: Callable[
        [Mapping[str, JSONValue], ToolCancellationToken | None], Awaitable[AgentToolResult]
    ]
    changes_workspace: bool = False
    prepare_arguments: ToolArgumentPreparer | AsyncToolArgumentPreparer | None = None
    output_window: ToolOutputWindow = "ends"

    def to_agent_tool(self) -> AgentTool:
        """Convert the coding definition to the Pi-compatible core tool."""

        async def execute(
            tool_call_id: str,
            arguments: Mapping[str, JSONValue],
            signal: ToolCancellationToken | None = None,
            on_update: ToolUpdateCallback | None = None,
        ) -> AgentToolResult:
            del tool_call_id, on_update
            if set(arguments) == {"_raw_arguments"}:
                required = self.input_schema.get("required")
                raise ToolInputError(
                    cut_off_arguments_error(
                        self.name,
                        str(arguments["_raw_arguments"]),
                        [key for key in required if isinstance(key, str)]
                        if isinstance(required, list)
                        else (),
                    )
                )
            return await self.executor(arguments, signal)

        return AgentTool(
            name=self.name,
            label=self.name,
            description=self.description,
            parameters=self.input_schema,
            execute_fn=execute,
            prompt_snippet=self.prompt_snippet,
            prompt_guidelines=self.prompt_guidelines,
            changes_workspace=self.changes_workspace,
            prepare_arguments=self.prepare_arguments,
            output_window=self.output_window,
        )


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


def create_coding_tools(
    *,
    cwd: str | Path | None = None,
    shell_command_prefix: str | None = None,
    image_support: ImageSupportState | None = None,
) -> list[AgentTool]:
    """Create the default coding-tool set for a local project.

    The returned tools are ordered as `read`, `write`, `edit`, and `bash`.
    Relative paths used with those tools are resolved against `cwd`; when `cwd`
    is omitted, the process current working directory at factory-call time is
    used. The tools share per-path write/edit locks within this process so
    concurrent mutations of the same file do not interleave. When configured,
    `shell_command_prefix` is prepended to every bash tool command. The bash
    tool's default timeout is `bash_default_timeout_seconds()`.
    """
    root = Path.cwd() if cwd is None else Path(cwd)
    return [
        create_read_tool(cwd=root, image_support=image_support),
        create_write_tool(cwd=root),
        create_edit_tool(cwd=root),
        create_bash_tool(
            cwd=root,
            shell_command_prefix=shell_command_prefix,
            default_timeout=bash_default_timeout_seconds(),
        ),
    ]


def create_read_tool(
    *,
    cwd: str | Path | None = None,
    workspace: Workspace | None = None,
    image_support: ImageSupportState | None = None,
) -> AgentTool:
    """Create an `AgentTool` for reading UTF-8 text files and supported images.

    The tool is `tau_exec.read_tool`, published on an executor of its own over
    `workspace`, or over a local workspace rooted at `cwd` (the process's
    working directory when that is left out too). `image_support` says, at each
    call, whether the model takes images; left out, it is taken to.
    """
    executor = LocalExecutor(workspace or LocalWorkspace(Path.cwd() if cwd is None else cwd))
    register_read_tool(executor)
    return executor_tool_proxy(
        executor, READ_TOOL_SPEC, hints=lambda: model_hints_for(image_support=image_support)
    )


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


def create_write_tool_definition(*, cwd: str | Path | None = None) -> ToolDefinition:
    """Create a definition for the `write` tool.

    The tool writes the supplied string `content` to `path`, resolving relative
    paths against `cwd`. Parent directories are created automatically and any
    existing file is overwritten. Writes use UTF-8 text encoding and are guarded
    by a per-path async lock so multiple writes/edits to the same resolved file
    are serialized within this process.

    The executor raises `ToolInputError` when `path` or `content` has the wrong
    type. Successful results include the resolved path and number of characters
    written in `data`.
    """
    root = Path.cwd() if cwd is None else Path(cwd)

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        del signal
        path = _path_arg(arguments, "path", cwd=root)
        content = str_arg(arguments, "content")

        async with file_lock(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

        return AgentToolResult(
            content=[TextContent(text=f"Successfully wrote to {path}.")],
            details={"path": str(path), "characters": len(content)},
        )

    return ToolDefinition(
        name="write",
        description=(
            "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. "
            "Automatically creates parent directories."
        ),
        prompt_snippet="Create or overwrite files",
        prompt_guidelines=("Use write only for new files or complete rewrites.",),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write"},
                "content": {"type": "string", "description": "Content to write to the file"},
            },
            "required": ["path", "content"],
        },
        executor=execute,
        changes_workspace=True,
    )


def create_write_tool(*, cwd: str | Path | None = None) -> AgentTool:
    """Create an `AgentTool` for creating or overwriting UTF-8 text files."""
    return create_write_tool_definition(cwd=cwd).to_agent_tool()


def create_edit_tool_definition(*, cwd: str | Path | None = None) -> ToolDefinition:
    """Create a definition for the `edit` tool.

    The tool applies one or more exact text replacements to a single UTF-8 file
    resolved relative to `cwd`. Each edit item contains `oldText` and `newText`.
    Every `oldText` must be non-empty, must occur exactly once in the original
    file, and must not overlap another edit span. All replacements are validated
    before writing, so the file is left unchanged if any edit fails.

    File content and edit text are normalized to LF for matching, then the
    original file's dominant line ending is restored after replacement. UTF-8
    byte-order marks are preserved. The executor also accepts legacy top-level
    `oldText`/`newText` arguments and JSON-string `edits` values by normalizing
    them into the canonical edits list. An `oldText` that does not match but was
    copied from `read` output with its row prefixes on every line is retried
    without them (`_without_row_prefixes`).

    Successful results include the resolved path, edit count, an ndiff-style
    diff, a unified patch, and the first changed line in `data`.
    """
    root = Path.cwd() if cwd is None else Path(cwd)

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        del signal
        prepared = _prepare_edit_arguments(arguments)
        path = _path_arg(prepared, "path", cwd=root)
        edits = _edits_arg(prepared)

        if not path.exists():
            raise ToolInputError(f"Could not edit file: {path}. File not found.")
        if path.is_dir():
            raise ToolInputError(f"Could not edit file: {path}. Path is a directory.")

        async with file_lock(path):
            raw_content = path.read_text(encoding="utf-8")
            bom, content = strip_bom(raw_content)
            original_ending = detect_line_ending(content)
            normalized = normalize_to_lf(content)
            base_content, new_content = apply_edits_to_normalized_content(
                normalized, edits, str(path)
            )
            final_content = bom + restore_line_endings(new_content, original_ending)
            path.write_text(final_content, encoding="utf-8")

        diff_text, first_changed_line = generate_diff_string(base_content, new_content)
        patch = generate_unified_patch(str(path), base_content, new_content)
        return AgentToolResult(
            content=[TextContent(text=f"Successfully replaced {len(edits)} block(s) in {path}.")],
            details={
                "path": str(path),
                "edits": len(edits),
                "diff": diff_text,
                "patch": patch,
                "first_changed_line": first_changed_line,
            },
        )

    return ToolDefinition(
        name="edit",
        description=(
            "Edit a single file using exact text replacement. Every edits[].oldText must match "
            "a unique, non-overlapping region of the original file. If two changes affect the "
            "same block or nearby lines, merge them into one edit instead of emitting overlapping "
            "edits. Do not include large unchanged regions just to connect distant changes."
        ),
        prompt_snippet=(
            "Make precise file edits with exact text replacement, including multiple disjoint "
            "edits in one call"
        ),
        prompt_guidelines=(
            "Use edit for precise changes (edits[].oldText must match exactly)",
            "When changing multiple separate locations in one file, use one edit call with "
            "multiple entries in edits[] instead of multiple edit calls",
            "Each edits[].oldText is matched against the original file, not after earlier "
            "edits are applied. Do not emit overlapping or nested edits. Merge nearby "
            "changes into one edit.",
            "Keep edits[].oldText as small as possible while still being unique in the file. "
            "Do not pad with large unchanged regions.",
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to edit"},
                "edits": {
                    "type": "array",
                    "description": "One or more targeted replacements.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {"type": "string"},
                            "newText": {"type": "string"},
                        },
                        "required": ["oldText", "newText"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["path", "edits"],
            "additionalProperties": False,
        },
        executor=execute,
        changes_workspace=True,
        prepare_arguments=_prepare_edit_arguments,
    )


def create_edit_tool(*, cwd: str | Path | None = None) -> AgentTool:
    """Create an `AgentTool` for exact, validated text replacement in one file."""
    return create_edit_tool_definition(cwd=cwd).to_agent_tool()


def create_bash_tool_definition(
    *,
    cwd: str | Path | None = None,
    shell_command_prefix: str | None = None,
    default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS,
) -> ToolDefinition:
    """Create a definition for the `bash` tool.

    On POSIX the tool runs a command under bash (or the system shell when bash
    is absent; see `_resolve_posix_shell`), and on Windows under `cmd.exe`,
    with `cwd` as the subprocess working directory. It disconnects stdin and
    combines stdout and stderr into one UTF-8 decoded output stream.
    Disconnecting stdin keeps interactive programs from competing with Tau for
    terminal input. The optional `timeout` argument must be positive when
    supplied; without it the command gets `default_timeout` seconds, and `None`
    there leaves it unbounded. On timeout, POSIX commands are started in a new
    session and the entire process group is killed so shell children from
    pipelines or compound commands do not continue running; non-POSIX platforms
    fall back to killing the direct subprocess.

    Output is returned whole; a coding session windows an oversized result and
    saves the full text (see `tau_coding.tool_buffers`). Successful and failed
    command results both include exit code, timeout state and duration.
    """
    root = Path.cwd() if cwd is None else Path(cwd)
    prefix = shell_command_prefix.strip() if shell_command_prefix else None
    if default_timeout is not None and default_timeout <= 0:
        raise ValueError("default_timeout must be greater than 0")
    if os.name == "posix":
        shell_executable, runs_bash = _resolve_posix_shell()
    else:
        # Windows runs `cmd.exe` as before; only POSIX resolves bash.
        shell_executable, runs_bash = None, True

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        command = str_arg(arguments, "command")
        shell_command = _prefixed_shell_command(command, prefix)
        timeout = optional_float_arg(arguments, "timeout")
        if timeout is not None and timeout <= 0:
            raise ToolInputError("timeout must be greater than 0")
        timeout_defaulted = timeout is None and default_timeout is not None
        if timeout is None:
            timeout = default_timeout
        if signal is not None and signal.is_cancelled():
            raise ToolInputError("Command cancelled")

        start = monotonic()
        if os.name == "posix":
            process = await asyncio.create_subprocess_shell(
                shell_command,
                cwd=root,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                executable=shell_executable,
            )
        else:
            process = await asyncio.create_subprocess_shell(
                shell_command,
                cwd=root,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        output_bytes, _stderr, timed_out, cancelled = await _communicate_with_cancellation(
            process,
            timeout=timeout,
            signal=signal,
        )

        # Not cut here: the session buffers any oversized tool result, this one
        # included, and keeps the whole of it in a file the model can page.
        output_text = output_bytes.decode(errors="replace") or NO_OUTPUT

        exit_code = process.returncode
        status: str | None = None
        if timed_out:
            status = (
                f"Command timed out after {timeout:g} seconds" if timeout else "Command timed out"
            )
            if timeout_defaulted:
                status += (
                    " (the default; pass a larger `timeout` if the command"
                    " is expected to run longer)"
                )
        elif cancelled:
            status = "Command cancelled"
        elif exit_code not in (0, None):
            status = f"Command exited with code {exit_code}"
        if status:
            output_text = append_status_block(output_text, status)

        return AgentToolResult(
            content=[TextContent(text=output_text)],
            details={
                "command": command,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "timeout_seconds": timeout,
                "cancelled": cancelled,
                "duration_seconds": round(monotonic() - start, 3),
                "shell_command_prefix_applied": prefix is not None,
            },
        )

    return ToolDefinition(
        name="bash",
        description=(
            (
                "Execute a bash command in the current working directory. "
                if runs_bash
                else "Execute a shell command in the current working directory. It runs "
                "under the system shell, not bash, so avoid bash-only syntax. "
            )
            + "Returns stdout and stderr. "
            "In a session, long output is shortened to its end and the full output is saved "
            "to a file named in the result. Optionally provide a timeout in seconds"
            + (
                f"; without one the command is killed after {default_timeout:g} seconds."
                if default_timeout is not None
                else "."
            )
        ),
        prompt_snippet=(
            "Execute bash commands (ls, grep, find, etc.)"
            if runs_bash
            else "Execute shell commands (ls, grep, find, etc.)"
        ),
        prompt_guidelines=(
            "When using bash, include a brief present-participle description of the "
            "command's purpose (for example, 'Running tests').",
        ),
        input_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Bash command to execute"
                    if runs_bash
                    else "Shell command to execute",
                },
                "description": {
                    "type": "string",
                    "description": (
                        "Brief present-participle summary of the command's purpose, such as "
                        "'Running tests' or 'Validating and committing changes'"
                    ),
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        f"Timeout in seconds (optional, default {default_timeout:g})"
                        if default_timeout is not None
                        else "Timeout in seconds (optional, no default timeout)"
                    ),
                },
            },
            # `description` only labels the call, so a call without it still runs.
            "required": ["command"],
        },
        executor=execute,
    )


def create_bash_tool(
    *,
    cwd: str | Path | None = None,
    shell_command_prefix: str | None = None,
    default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS,
) -> AgentTool:
    """Create an `AgentTool` for executing shell commands with captured output."""
    return create_bash_tool_definition(
        cwd=cwd,
        shell_command_prefix=shell_command_prefix,
        default_timeout=default_timeout,
    ).to_agent_tool()


def _prefixed_shell_command(command: str, prefix: str | None) -> str:
    """Return a shell command with an opt-in setup prefix applied."""
    if prefix is None:
        return command
    return f"{prefix}\n{command}"


async def _communicate_with_cancellation(
    process: asyncio.subprocess.Process,
    *,
    timeout: float | None,
    signal: ToolCancellationToken | None,
) -> tuple[bytes, bytes | None, bool, bool]:
    communicate = asyncio.create_task(process.communicate())
    cancel_watch: asyncio.Task[None] | None = None
    try:
        wait_for: set[asyncio.Task[Any]] = {communicate}
        if signal is not None:
            cancel_watch = asyncio.create_task(_wait_for_cancel(signal))
            wait_for.add(cancel_watch)

        done, _pending = await asyncio.wait(
            wait_for,
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if communicate in done:
            output_bytes, stderr = communicate.result()
            return output_bytes, stderr, False, False

        cancelled = cancel_watch is not None and cancel_watch in done
        _kill_process_tree(process)
        try:
            output_bytes, stderr = await communicate
        except asyncio.CancelledError:
            output_bytes = b""
            stderr_result: bytes | None = None
        else:
            stderr_result = stderr
        return output_bytes, stderr_result, not cancelled, cancelled
    except asyncio.CancelledError:
        _kill_process_tree(process)
        if not communicate.done():
            communicate.cancel()
        raise
    finally:
        if cancel_watch is not None:
            cancel_watch.cancel()


async def _wait_for_cancel(signal: ToolCancellationToken) -> None:
    while not signal.is_cancelled():
        await asyncio.sleep(0.05)


def _path_arg(arguments: Mapping[str, JSONValue], name: str, *, cwd: Path) -> Path:
    value = str_arg(arguments, name)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = cwd / path
    return path


def _prepare_edit_arguments(arguments: object) -> Mapping[str, JSONValue]:
    prepared: dict[str, JSONValue] = dict(arguments) if isinstance(arguments, Mapping) else {}
    edits_value = prepared.get("edits")
    if isinstance(edits_value, str):
        try:
            parsed = json.loads(edits_value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            prepared["edits"] = parsed

    old_text = prepared.get("oldText")
    new_text = prepared.get("newText")
    if isinstance(old_text, str) and isinstance(new_text, str):
        edits = prepared.get("edits")
        edit_list = edits if isinstance(edits, list) else []
        prepared["edits"] = [*edit_list, {"oldText": old_text, "newText": new_text}]
        prepared.pop("oldText", None)
        prepared.pop("newText", None)
    _hoist_shared_edit_path(prepared)
    # Refused here rather than in the tool: the loop checks prepared arguments
    # against the schema before the tool runs, and its generic "missing
    # required" would not show where `path` goes.
    if "path" not in prepared:
        raise ToolInputError(_edit_without_path_error(prepared))
    edits = prepared.get("edits")
    if isinstance(edits, list):
        prepared["edits"] = [
            {key: value for key, value in item.items() if key != "path"}
            if isinstance(item, dict)
            else item
            for item in edits
        ]
    return prepared


#: The edit call's form, as the refusals of a misplaced `path` spell it out.
EDIT_FORM_EXAMPLE = '{"path": "%s", "edits": [{"oldText": "...", "newText": "..."}]}'


def _hoist_shared_edit_path(prepared: dict[str, JSONValue]) -> None:
    """Move a `path` every edit object shares to the top level, where it belongs.

    Only a call with no top-level `path`, whose edits are all objects naming the
    same one file, is changed.
    """
    edits = prepared.get("edits")
    if "path" in prepared or not isinstance(edits, list) or not edits:
        return
    if not all(isinstance(item, dict) for item in edits):
        return
    paths = {item.get("path") for item in edits if isinstance(item, dict)}
    if len(paths) != 1:
        return
    (shared,) = paths
    if not isinstance(shared, str) or not shared:
        return
    prepared["path"] = shared
    prepared["edits"] = [
        {key: value for key, value in item.items() if key != "path"}
        for item in edits
        if isinstance(item, dict)
    ]


def _edit_without_path_error(prepared: Mapping[str, JSONValue]) -> str:
    """Why an edit call has no top-level `path`, and the form that has one.

    A bare "`path` is missing" doesn't show where it goes when the path was sent
    inside `edits`, so the model tends to resend the same call.
    """
    edits = prepared.get("edits")
    items = edits if isinstance(edits, list) else []
    strays = [item for item in items if not isinstance(item, dict)]
    named = [item.get("path") for item in items if isinstance(item, dict) and "path" in item]
    if strays:
        shown = ", ".join(f"`{json.dumps(item)}`" for item in strays[:4])
        problem = (
            f"`edits` holds {len(strays)} value(s) that are not oldText/newText objects "
            f"({shown}), and the call has no top-level `path`"
        )
    elif len(set(map(str, named))) > 1:
        problem = "the edits name different files in `path`; one edit call changes one file"
    else:
        carried = ", ".join(f"`{key}`" for key in prepared) or "no arguments"
        problem = f"`path` is missing: the call carried {carried}"
    guess = next((item for item in strays if isinstance(item, str)), None)
    if guess is None:
        guess = next((item for item in named if isinstance(item, str)), "path/to/file")
    example = EDIT_FORM_EXAMPLE % guess.replace('"', '\\"')
    return (
        f"{problem}; nothing was run. Put `path` at the top level, once, beside an "
        f"`edits` list holding only oldText/newText objects: {example}"
    )


def _edits_arg(arguments: Mapping[str, JSONValue]) -> list[dict[str, str]]:
    value = arguments.get("edits")
    if not isinstance(value, list) or not value:
        raise ToolInputError(
            "Edit tool input is invalid. edits must contain at least one replacement."
        )

    edits: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ToolInputError(f"edits[{index}] must be an object")
        old_text = item.get("oldText")
        new_text = item.get("newText")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ToolInputError(
                f"edits[{index}].oldText and edits[{index}].newText must be strings"
            )
        edits.append({"oldText": old_text, "newText": new_text})
    return edits


def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
    if os.name == "posix":
        # `getattr` keeps mypy happy on the Windows stubs (see issue #513).
        killpg = getattr(os, "killpg")  # noqa: B009
        sigkill = getattr(signal, "SIGKILL")  # noqa: B009
        try:
            killpg(process.pid, sigkill)
        except ProcessLookupError:
            return
    else:
        try:
            process.kill()
        except ProcessLookupError:
            return
