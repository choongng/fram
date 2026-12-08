"""The `read` tool: a text file as anchored rows, or an image ready for a model.

Text is decoded as UTF-8 and may be sliced with a 1-indexed `offset` and a
`limit`, both counted in file lines. Each line is returned as anchored rows,
`N#hhh| text`, with a long line wrapped into `N.k| ` rows (see
`tau_exec.line_anchors`). The text is cut at `DEFAULT_MAX_OUTPUT_LINES` lines or
`DEFAULT_MAX_OUTPUT_BYTES` bytes, whichever comes first, and a note says how to
continue.

An image (`jpg`, `png`, `gif`, `webp`, `bmp`) is recognised from the file's
bytes, then validated and resized or converted here, where the file is, so the
bytes that leave the executor are the ones a model is sent. Whether the model
takes images at all comes with each call, in its `ModelHints`.

The tool raises `ToolInputError` for arguments it cannot honour, a missing
file, a directory, and an offset past the end of the file.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Mapping

from tau_exec.errors import ToolInputError
from tau_exec.executor import (
    ImagePart,
    JSONValue,
    TextPart,
    ToolCallContext,
    ToolOutcome,
    ToolSpec,
)
from tau_exec.file_refs import file_refs
from tau_exec.image_processing import (
    DEFAULT_MAX_SOURCE_IMAGE_BYTES,
    ImageProcessingFailure,
    ProcessedImage,
    detect_image_family_mime_type,
    detect_supported_image_mime_type,
    process_image,
    unsupported_image_reason,
)
from tau_exec.line_anchors import WRAP_WIDTH, line_rows
from tau_exec.text_output import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_OUTPUT_LINES,
    format_size,
    truncate_anchored_rows,
)
from tau_exec.tool_args import optional_int_arg, resolve_path, str_arg
from tau_exec.workspace import WsPath

#: How much of a file over the image size limit is read to tell whether it is
#: an image, before any of the rest is.
IMAGE_SNIFF_BYTES = 64 * 1024

READ_TOOL_SPEC = ToolSpec(
    name="read",
    label="read",
    description=(
        "Read the contents of a file. Supports text files and images "
        "(jpg, png, gif, webp, bmp). "
        "Images are sent to vision-capable models as attachments. For text files, output is "
        "truncated to "
        f"{DEFAULT_MAX_OUTPUT_LINES} lines or {DEFAULT_MAX_OUTPUT_BYTES // 1024}KB "
        "(whichever is hit first). Use offset/limit for large files. When you need the "
        "full file, continue with offset until complete. Each text line is shown as "
        "`N#hhh| text`: N is its line number in the file and hhh a short hash of the "
        "line, so `N#hhh` names the line. A line over "
        f"{WRAP_WIDTH} characters is wrapped, its further rows numbered `N.2| `, `N.3| ` "
        "and so on. These prefixes are not file content; offset and limit count file lines."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read"},
            "offset": {"type": "integer", "description": "Line number to start reading from"},
            "limit": {"type": "integer", "description": "Maximum number of lines to read"},
        },
        "required": ["path"],
    },
    prompt_snippet="Read file contents",
    prompt_guidelines=("Use read to examine files instead of cat or sed.",),
    # A file starts with what a reader needs first, and the cut note sends
    # the model on from there by offset.
    output_window="head",
    # A read is quick, and what it returns is worth more than the wait.
)


async def read(
    arguments: Mapping[str, object], ctx: ToolCallContext, *, lists_refs: bool = False
) -> ToolOutcome:
    """Run one `read` call against the calling session's workspace."""
    workspace = ctx.workspace
    raw_path = str_arg(arguments, "path")
    offset = optional_int_arg(arguments, "offset")
    limit = optional_int_arg(arguments, "limit")

    if offset is not None and offset < 0:
        raise ToolInputError("offset must be at least 0")
    if limit is not None and limit < 1:
        raise ToolInputError("limit must be at least 1")
    found = await workspace.stat(raw_path)
    if found is None or found.kind == "symlink":
        # A link that leads nowhere is not a file to read either.
        raise ToolInputError(f"File not found: {await resolve_path(workspace, raw_path)}")
    path = found.path
    if found.kind == "dir":
        raise ToolInputError(f"Path is a directory: {path}")
    if found.size > DEFAULT_MAX_SOURCE_IMAGE_BYTES:
        prefix = (await workspace.read_file(path, limit=IMAGE_SNIFF_BYTES)).data
        image_family = detect_image_family_mime_type(prefix)
        if image_family is not None:
            reason = unsupported_image_reason(prefix) or (
                f"source is {format_size(found.size)}, exceeding the "
                f"{format_size(DEFAULT_MAX_SOURCE_IMAGE_BYTES)} processing limit"
            )
            return _omitted_image(path, image_family, found.size, reason)

    data = (await workspace.read_file(path)).data
    unsupported_reason = unsupported_image_reason(data)
    if unsupported_reason is not None:
        image_family = detect_image_family_mime_type(data)
        assert image_family is not None
        return _omitted_image(path, image_family, len(data), unsupported_reason)

    source_mime_type = detect_supported_image_mime_type(data)
    if source_mime_type is not None:
        return await _image(path, data, source_mime_type, ctx)
    root: str | None = None
    if lists_refs:
        # What is shown is listed, as a ref to attach. A workspace that cannot
        # say its root only leaves it unlisted: the file is still shown.
        try:
            root = (await workspace.info()).root
        except Exception:
            root = None
    return _text(path, raw_path, data, offset, limit, root)


async def _image(
    path: str, data: bytes, source_mime_type: str, ctx: ToolCallContext
) -> ToolOutcome:
    if not ctx.hints.accepts_images:
        return _omitted_image(
            path,
            source_mime_type,
            len(data),
            "current model does not support image input. Image contents are "
            "unavailable; do not infer or describe them. Ask the user to switch "
            "to a vision-capable model",
        )
    processed = await asyncio.to_thread(_process, data, source_mime_type, ctx.hints.max_image_bytes)
    details: dict[str, JSONValue] = {
        "path": path,
        "source_mime_type": source_mime_type,
        "bytes": len(data),
    }
    if isinstance(processed, ImageProcessingFailure):
        return ToolOutcome(
            content=[
                TextPart(
                    f"Read image file [{source_mime_type}]\n[Image omitted: {processed.message}.]"
                )
            ],
            details=details,
        )
    details.update(
        {
            "mime_type": processed.mime_type,
            "processed_bytes": len(processed.data),
            "width": processed.width,
            "height": processed.height,
        }
    )
    note_lines = "".join(f"\n[{note}]" for note in processed.notes)
    return ToolOutcome(
        content=[
            TextPart(f"Read image file [{processed.mime_type}]{note_lines}"),
            ImagePart(
                data=base64.b64encode(processed.data).decode("ascii"),
                mime_type=processed.mime_type,
            ),
        ],
        details=details,
    )


def _process(
    data: bytes, source_mime_type: str, max_bytes: int | None
) -> ProcessedImage | ImageProcessingFailure:
    """Shrink an image to the model's limit, or to this module's own when it names none."""
    if max_bytes is None:
        return process_image(data, source_mime_type)
    return process_image(data, source_mime_type, max_bytes=max_bytes)


def _omitted_image(path: str, source_mime_type: str, source_bytes: int, reason: str) -> ToolOutcome:
    return ToolOutcome(
        content=[TextPart(f"Read image file [{source_mime_type}]\n[Image omitted: {reason}.]")],
        details={"path": path, "source_mime_type": source_mime_type, "bytes": source_bytes},
    )


def _text(
    path: str,
    raw_path: str,
    data: bytes,
    offset: int | None,
    limit: int | None,
    root: str | None,
) -> ToolOutcome:
    text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    all_lines = text.split("\n")
    if len(all_lines) > 1 and all_lines[-1] == "":
        # A final newline ends the last line; it does not start another.
        all_lines.pop()
    start_line = 0 if offset is None or offset == 0 else offset - 1
    if start_line >= len(all_lines):
        raise ToolInputError(
            f"Offset {offset} is beyond end of file ({len(all_lines)} lines total)"
        )

    user_limited_lines: int | None = None
    if limit is not None:
        end_line = min(start_line + limit, len(all_lines))
        user_limited_lines = end_line - start_line
    else:
        end_line = len(all_lines)

    start_display = start_line + 1
    truncation = truncate_anchored_rows(
        all_lines[start_line:end_line] if text else [], first_line=start_display
    )
    details: dict[str, JSONValue] = {"path": path, "truncation": truncation.to_json()}
    if root is not None and text and not truncation.first_line_exceeds_limit:
        end_shown = start_line + truncation.output_lines
        shown = "\n".join(all_lines[start_line:end_shown]) + "\n"
        whole = start_line == 0 and end_shown == len(all_lines)
        lines = "" if whole else f"lines {start_display}-{end_shown}"
        details.update(file_refs(root, path, shown, lines=lines))

    if truncation.first_line_exceeds_limit:
        rows = "\n".join(line_rows(start_display, all_lines[start_line]))
        first_line_size = format_size(len(rows.encode()))
        output = (
            f"[Line {start_display} is {first_line_size}, exceeds "
            f"{format_size(DEFAULT_MAX_OUTPUT_BYTES)} limit. Use bash: sed -n "
            f"'{start_display}p' {raw_path} | head -c {DEFAULT_MAX_OUTPUT_BYTES}]"
        )
    elif truncation.truncated:
        end_display = start_display + truncation.output_lines - 1
        next_offset = end_display + 1
        output = truncation.content
        if truncation.truncated_by == "lines":
            output += (
                f"\n\n[Showing lines {start_display}-{end_display} of {len(all_lines)}. "
                f"Use offset={next_offset} to continue.]"
            )
        else:
            output += (
                f"\n\n[Showing lines {start_display}-{end_display} of {len(all_lines)} "
                f"({format_size(DEFAULT_MAX_OUTPUT_BYTES)} limit). "
                f"Use offset={next_offset} to continue.]"
            )
    elif user_limited_lines is not None and start_line + user_limited_lines < len(all_lines):
        remaining = len(all_lines) - (start_line + user_limited_lines)
        next_offset = start_line + user_limited_lines + 1
        output = (
            f"{truncation.content}\n\n[{remaining} more lines in file. "
            f"Use offset={next_offset} to continue.]"
        )
    else:
        output = truncation.content

    # The file is where the rest of it is, so no copy of this output is kept.
    return ToolOutcome(content=[TextPart(output)], details=details, kept_at=WsPath(path))


__all__ = ["IMAGE_SNIFF_BYTES", "READ_TOOL_SPEC", "read"]
