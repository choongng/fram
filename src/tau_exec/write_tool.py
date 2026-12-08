"""The `write` tool: create a file, or replace one, with the text given.

Parent directories are made as needed. The text is written as UTF-8, with the
line endings of the platform the workspace is on, as writing a text file there
would give it. Writes and edits of one path are serialised by the workspace.

The tool raises `ToolInputError` when `path` or `content` is missing or is not
a string.
"""

from __future__ import annotations

import errno
from collections.abc import Mapping

from tau_exec.executor import JSONValue, TextPart, ToolCallContext, ToolOutcome, ToolSpec
from tau_exec.file_refs import file_refs
from tau_exec.tool_args import str_arg

WRITE_TOOL_SPEC = ToolSpec(
    name="write",
    label="write",
    description=(
        "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. "
        "Automatically creates parent directories."
    ),
    prompt_snippet="Create or overwrite files",
    prompt_guidelines=("Use write only for new files or complete rewrites.",),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write"},
            "content": {"type": "string", "description": "Content to write to the file"},
        },
        "required": ["path", "content"],
    },
    changes_workspace=True,
    # A write cannot be stopped part-way, so a call is left to say what it did.
    abort_on_cancel=False,
)


async def write(
    arguments: Mapping[str, object], ctx: ToolCallContext, *, lists_refs: bool = False
) -> ToolOutcome:
    """Run one `write` call against the calling session's workspace."""
    raw_path = str_arg(arguments, "path")
    content = str_arg(arguments, "content")
    info = await ctx.workspace.info()
    # What writing in text mode on that platform does to a newline.
    text = content.replace("\n", "\r\n") if info.platform == "win32" else content
    try:
        written = await ctx.workspace.write_file(raw_path, text.encode("utf-8"))
    except NotADirectoryError as error:
        if error.errno is not None:
            raise
        # The workspace's own report that a file stands where a parent
        # directory is needed. The model is told as the filesystem tells it.
        raise FileExistsError(errno.EEXIST, "File exists", str(error)) from error
    details: dict[str, JSONValue] = {"path": written.path, "characters": len(content)}
    if lists_refs:
        # The file as written, listed as a ref to attach.
        details.update(file_refs(info.root, written.path, content))
    return ToolOutcome(
        content=[TextPart(f"Successfully wrote to {written.path}.")], details=details
    )


__all__ = ["WRITE_TOOL_SPEC", "write"]
