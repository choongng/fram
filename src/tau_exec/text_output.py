"""Sizes, limits and markers of the text the built-in tools return."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from tau_exec.executor import JSONValue
from tau_exec.line_anchors import line_rows

DEFAULT_MAX_OUTPUT_BYTES = 50 * 1024
DEFAULT_MAX_OUTPUT_LINES = 2_000


@dataclass(frozen=True, slots=True)
class TruncationResult:
    """Metadata describing how a tool output was shortened.

    `content` contains the returned slice. The remaining fields record whether
    truncation happened, whether the line or byte limit was responsible, the
    total size of the original output, the size of the returned output, and
    edge cases such as partial-line output or a first line that is too large to
    display safely.
    """

    content: str
    truncated: bool
    truncated_by: str | None
    total_lines: int
    total_bytes: int
    output_lines: int
    output_bytes: int
    first_line_exceeds_limit: bool
    max_lines: int
    max_bytes: int

    def to_json(self) -> dict[str, JSONValue]:
        return asdict(self)


def format_size(bytes_count: int) -> str:
    if bytes_count < 1024:
        return f"{bytes_count}B"
    if bytes_count < 1024 * 1024:
        return f"{bytes_count / 1024:.1f}KB"
    return f"{bytes_count / (1024 * 1024):.1f}MB"


def append_status_block(text: str, status: str) -> str:
    """Append command status text after a blank line when output already exists."""
    return f"{text}\n\n{status}" if text else status


def truncate_anchored_rows(
    lines: list[str],
    *,
    first_line: int = 1,
    max_lines: int = DEFAULT_MAX_OUTPUT_LINES,
    max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> TruncationResult:
    """`lines` as anchored rows (see `tau_exec.line_anchors`), cut at a limit.

    The cut always falls between file lines, never inside a wrapped one, so
    `output_lines` and `total_lines` count file lines, not rows; `max_bytes`
    counts the rows as shown, prefixes included.
    """
    rendered = ["\n".join(line_rows(number, line)) for number, line in enumerate(lines, first_line)]
    total_lines = len(rendered)
    content = "\n".join(rendered)
    total_bytes = len(content.encode())
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return _truncation_result(
            content, False, None, total_lines, total_bytes, total_lines, total_bytes
        )
    if rendered and len(rendered[0].encode()) > max_bytes:
        return _truncation_result(
            "", True, "bytes", total_lines, total_bytes, 0, 0, first_line=True
        )
    output_lines: list[str] = []
    output_bytes = 0
    truncated_by = "lines"
    for index, block in enumerate(rendered[:max_lines]):
        block_bytes = len(block.encode()) + (1 if index > 0 else 0)
        if output_bytes + block_bytes > max_bytes:
            truncated_by = "bytes"
            break
        output_lines.append(block)
        output_bytes += block_bytes
    output = "\n".join(output_lines)
    return _truncation_result(
        output,
        True,
        truncated_by,
        total_lines,
        total_bytes,
        len(output_lines),
        len(output.encode()),
    )


def _truncation_result(
    content: str,
    truncated: bool,
    truncated_by: str | None,
    total_lines: int,
    total_bytes: int,
    output_lines: int,
    output_bytes: int,
    *,
    first_line: bool = False,
) -> TruncationResult:
    return TruncationResult(
        content=content,
        truncated=truncated,
        truncated_by=truncated_by,
        total_lines=total_lines,
        total_bytes=total_bytes,
        output_lines=output_lines,
        output_bytes=output_bytes,
        first_line_exceeds_limit=first_line,
        max_lines=DEFAULT_MAX_OUTPUT_LINES,
        max_bytes=DEFAULT_MAX_OUTPUT_BYTES,
    )


__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_MAX_OUTPUT_LINES",
    "TruncationResult",
    "append_status_block",
    "format_size",
    "truncate_anchored_rows",
]
