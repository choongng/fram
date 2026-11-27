"""The executor's own copy of a large tool output.

A loop shows the model a window of an oversized result and tells it where the
whole of it is, so the model can page through the rest with `read` or search
it with a command. Both of those run on the executor, so the place named has
to be a path there. That is the copy made here: the full text of the output,
under the workspace's state directory, in `KEPT_OUTPUT_DIR`.

Whether an output is large is the loop's call, passed with each call as
`ModelHints.keep_copy_over_bytes`. A tool that already knows where its output
can be read again says so itself by setting `ToolOutcome.kept_at`, as `read`
does with the file it read, and no copy is made.
"""

from __future__ import annotations

import re
from dataclasses import replace
from itertools import count
from pathlib import PurePosixPath, PureWindowsPath

from tau_exec.executor import TextPart, ToolCallContext, ToolOutcome
from tau_exec.workspace import Workspace, WsPath

#: The directory, under a workspace's state directory, that holds kept outputs.
KEPT_OUTPUT_DIR = "outputs"

_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def output_file_name(tool_name: str, tool_call_id: str) -> str:
    """The file a tool call's output is saved as, derived from the call alone."""
    tool = _UNSAFE_NAME_CHARS.sub("_", tool_name).strip("._") or "tool"
    call = _UNSAFE_NAME_CHARS.sub("_", tool_call_id).strip("._") or "call"
    return f"{tool}-{call}.txt"


def output_text(outcome: ToolOutcome) -> str:
    """The text of an outcome as it is saved: its text parts, one to a line."""
    return "\n".join(part.text for part in outcome.content if isinstance(part, TextPart))


async def keeping_large_output(
    tool_name: str, outcome: ToolOutcome, ctx: ToolCallContext
) -> ToolOutcome:
    """Return `outcome` naming a kept copy of its text, if the text is large.

    A copy that cannot be written is gone without: the outcome is returned as
    it came, and the loop falls back on a copy of its own.
    """
    if outcome.kept_at is not None:
        return outcome
    data = output_text(outcome).encode("utf-8", "replace")
    if len(data) <= ctx.hints.keep_copy_over_bytes:
        return outcome
    try:
        path = await keep_text(ctx.workspace, output_file_name(tool_name, ctx.tool_call_id), data)
    except OSError:
        return outcome
    return replace(outcome, kept_at=path)


async def keep_text(workspace: Workspace, file_name: str, data: bytes) -> WsPath:
    """Write `data` as `file_name` under the workspace's kept-output directory.

    Returns the path written, a path on the executor. A file already there is
    left alone, and the copy goes beside it with a number added: some providers
    reuse short call ids, and the marker of an earlier result must keep pointing
    at the output it named. Raises `OSError` when it cannot be written.
    """
    info = await workspace.info()
    flavour = PureWindowsPath if info.platform == "win32" else PurePosixPath
    directory = flavour(info.state_dir) / KEPT_OUTPUT_DIR
    name = flavour(file_name)
    path = str(directory / name)
    for number in count(2):
        if await workspace.stat(path) is None:
            break
        path = str(directory / f"{name.stem}-{number}{name.suffix}")
    return (await workspace.write_file(path, data)).path


__all__ = [
    "KEPT_OUTPUT_DIR",
    "keep_text",
    "keeping_large_output",
    "output_file_name",
    "output_text",
]
