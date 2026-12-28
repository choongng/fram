"""The `bash` tool: run a shell command in the workspace and return its output.

The command runs through `Workspace.exec`, under the shell the workspace
resolved: bash where there is one, the system shell otherwise, and `cmd.exe`
on Windows. Standard input is disconnected, which keeps an interactive program
from competing with a frontend for the terminal, and standard output and
standard error come back as one stream, decoded as UTF-8 as it arrives.

The optional `timeout` argument must be positive. Without it the command gets
the tool's default, and a default of `None` leaves it unbounded. A command that
runs out of time is killed with everything it started, and so is one whose
call is cancelled; either way the result carries what was printed until then,
followed by a line that says what happened.

Output is returned whole. Shortening an oversized result for the model, and
saving the whole of it, is the loop's business.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
from collections.abc import Mapping
from time import monotonic

from tau_exec.errors import ToolInputError
from tau_exec.executor import (
    CancelSignal,
    JSONValue,
    TextPart,
    ToolCallContext,
    ToolExecute,
    ToolOutcome,
    ToolSpec,
)
from tau_exec.text_output import append_status_block
from tau_exec.tool_args import optional_float_arg, str_arg
from tau_exec.workspace import ExecSpec, ExecStatus, Workspace, WorkspaceInfo

#: Seconds a model-issued bash command may run when the call names no timeout.
#: Long enough for a test suite or a build; short enough that a command that
#: never ends hands control back instead of holding the turn forever.
DEFAULT_BASH_TIMEOUT_SECONDS = 600.0
#: What `bash` returns for a command that printed nothing.
NO_OUTPUT = "(no output)"


def described_as_bash(info: WorkspaceInfo) -> bool:
    """Return whether the tool tells the model its commands run under bash.

    It does wherever bash was found. On Windows it does too, though commands
    run under `cmd.exe` there, because that is how the tool has always been
    worded on Windows.
    """
    return info.shell_is_bash or info.platform == "win32"


def _timeout_sentence(default_timeout: float | None) -> str:
    if default_timeout is None:
        return "Optionally provide a timeout in seconds."
    return (
        "Optionally provide a timeout in seconds; without one the command is killed"
        f" after {default_timeout:g} seconds."
    )


def _timeout_text(default_timeout: float | None) -> str:
    if default_timeout is None:
        return "Timeout in seconds (optional, no default timeout)"
    return f"Timeout in seconds (optional, default {default_timeout:g})"


def restate_default_timeout(
    description: str, parameters: Mapping[str, JSONValue], default_timeout: float
) -> tuple[str, Mapping[str, JSONValue]]:
    """Reword a `bash_tool_spec` description and parameters for another default.

    For a tool whose calls are given `default_timeout` before they reach the
    executor's: the text then names the default the model actually gets. Text
    that is not this module's is returned as it is.
    """
    for old in (None, *_named_defaults(description)):
        sentence = _timeout_sentence(old)
        if description.endswith(sentence):
            description = description[: -len(sentence)] + _timeout_sentence(default_timeout)
            break
    properties = parameters.get("properties")
    timeout = properties.get("timeout") if isinstance(properties, Mapping) else None
    if isinstance(properties, Mapping) and isinstance(timeout, Mapping):
        restated: dict[str, JSONValue] = {**timeout, "description": _timeout_text(default_timeout)}
        parameters = {**parameters, "properties": {**properties, "timeout": restated}}
    return description, parameters


def _named_defaults(description: str) -> tuple[float, ...]:
    """The default a description's last sentence names, if it names one."""
    _, found, rest = description.rpartition(" after ")
    number, found_unit, _ = rest.partition(" seconds.")
    try:
        return (float(number),) if found and found_unit else ()
    except ValueError:
        return ()


def bash_tool_spec(
    *, runs_bash: bool = True, default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS
) -> ToolSpec:
    """Return the spec of a `bash` tool with this shell and default timeout."""
    return ToolSpec(
        name="bash",
        label="bash",
        description=(
            (
                "Execute a bash command in the current working directory. "
                if runs_bash
                else "Execute a shell command in the current working directory. It runs "
                "under the system shell, not bash, so avoid bash-only syntax. "
            )
            + "Returns stdout and stderr. "
            "In a session, long output keeps its start and end, with the middle cut, and the "
            "full output is saved to a file named in the result. "
            + _timeout_sentence(default_timeout)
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
        parameters={
            "type": "object",
            # `description` comes first: a model tends to write arguments in
            # the order they are listed, and one that writes `command` first
            # often ends the call without the label.
            "properties": {
                "description": {
                    "type": "string",
                    "description": (
                        "Brief present-participle summary of the command's purpose, such as "
                        "'Running tests' or 'Validating and committing changes'"
                    ),
                },
                "command": {
                    "type": "string",
                    "description": "Bash command to execute"
                    if runs_bash
                    else "Shell command to execute",
                },
                "timeout": {"type": "number", "description": _timeout_text(default_timeout)},
            },
            # `description` only labels the call, so a call without it still runs.
            "required": ["command"],
        },
    )


def bash_tool(
    *,
    shell_command_prefix: str | None = None,
    default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS,
    asks_for_description: bool = True,
) -> ToolExecute:
    """Return the function that runs one `bash` call.

    `shell_command_prefix`, when given, is put on a line of its own before
    every command. A call that names no timeout gets `default_timeout`.
    With `asks_for_description`, a call that gives no `description` still
    runs, and its result ends with `MISSING_DESCRIPTION_NOTE`. Pass False
    where a person, not a model, writes the calls.
    """
    prefix = shell_command_prefix.strip() if shell_command_prefix else None
    if default_timeout is not None and default_timeout <= 0:
        raise ValueError("default_timeout must be greater than 0")

    async def bash(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        command = str_arg(arguments, "command")
        shell_command = command if prefix is None else f"{prefix}\n{command}"
        timeout = optional_float_arg(arguments, "timeout")
        if timeout is not None and timeout <= 0:
            raise ToolInputError("timeout must be greater than 0")
        timeout_defaulted = timeout is None and default_timeout is not None
        if timeout is None:
            timeout = default_timeout
        if ctx.cancel.is_set():
            raise ToolInputError("Command cancelled")

        start = monotonic()
        output, status, cancelled = await _run(
            ctx.workspace,
            ExecSpec(command=shell_command, env=ctx.env or None, timeout=timeout),
            ctx.cancel,
        )
        # A cancelled command was killed by this call, not by its timeout.
        timed_out = status.timed_out and not cancelled
        text = output or NO_OUTPUT
        note = end_note(
            status.exit_code,
            timed_out=timed_out,
            cancelled=cancelled,
            timeout=timeout,
            timeout_defaulted=timeout_defaulted,
        )
        if note:
            text = append_status_block(text, note)
        description = arguments.get("description")
        if asks_for_description and not (isinstance(description, str) and description.strip()):
            # A model copies its own earlier calls, so one call without a
            # description is usually followed by a session of them.
            text = append_status_block(text, MISSING_DESCRIPTION_NOTE)

        return ToolOutcome(
            content=[TextPart(text)],
            is_error=timed_out or cancelled or status.exit_code != 0,
            details={
                "command": command,
                "exit_code": status.exit_code,
                "timed_out": timed_out,
                "timeout_seconds": timeout,
                "cancelled": cancelled,
                "duration_seconds": round(monotonic() - start, 3),
                "shell_command_prefix_applied": prefix is not None,
            },
        )

    return bash


#: Put after the output of a model's call that gave no `description`.
MISSING_DESCRIPTION_NOTE = (
    "Note: this call had no `description`. Give every bash call a brief "
    "present-participle `description`, such as 'Running tests'."
)


def end_note(
    exit_code: int | None,
    *,
    timed_out: bool,
    cancelled: bool = False,
    timeout: float | None = None,
    timeout_defaulted: bool = False,
) -> str | None:
    """The line put after a command's output to say how it ended, or None for a
    command that exited 0."""
    if timed_out:
        note = f"Command timed out after {timeout:g} seconds" if timeout else "Command timed out"
        if timeout_defaulted:
            note += (
                " (the default; pass a larger `timeout` if the command is expected to run longer)"
            )
        return note
    if cancelled:
        return "Command cancelled"
    if exit_code not in (0, None):
        return f"Command exited with code {exit_code}"
    return None


async def _run(
    workspace: Workspace, spec: ExecSpec, cancel: CancelSignal
) -> tuple[str, ExecStatus, bool]:
    """Run a command to its end, or until `cancel` is set.

    Returns what it printed, how it ended, and whether it was cancelled. A
    command that is cancelled is killed, and what it had printed is kept.
    Cancelling the task that awaits this kills the command too.
    """
    sink = _TextSink()
    process = await workspace.exec(spec, sink)
    finished = asyncio.ensure_future(process.wait())
    cancel_asked = asyncio.ensure_future(cancel.wait())
    try:
        await asyncio.wait({finished, cancel_asked}, return_when=asyncio.FIRST_COMPLETED)
        cancelled = not finished.done()
        if cancelled:
            await process.kill()
        status = await finished
    finally:
        cancel_asked.cancel()
        if not finished.done():
            # Giving up on the wait is what stops the command.
            finished.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await finished
    return sink.text(), status, cancelled


class _TextSink:
    """Collects a command's output as text, decoding it as it arrives.

    A chunk can end in the middle of a character. The decoder keeps the bytes
    of an unfinished one until the rest arrives, and a byte that is not UTF-8
    becomes the replacement character.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._parts: list[str] = []

    async def put(self, item: bytes) -> None:
        self._parts.append(self._decoder.decode(item))

    async def end(self, error: str | None = None) -> None:
        del error
        self._parts.append(self._decoder.decode(b"", final=True))

    def text(self) -> str:
        return "".join(self._parts)


__all__ = [
    "DEFAULT_BASH_TIMEOUT_SECONDS",
    "MISSING_DESCRIPTION_NOTE",
    "NO_OUTPUT",
    "bash_tool",
    "bash_tool_spec",
    "described_as_bash",
    "end_note",
]
