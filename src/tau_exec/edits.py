"""Exact-text edits to a file: matching, replacing, and showing what changed.

The pure half of the `edit` tool. `edit_content` takes a file's text and a list
of replacements and returns the text to write with a description of the change;
it touches no file, so every `Workspace` implementation applies edits the same
way. `file_lock` serialises the read-modify-write of one path within a process.
"""

from __future__ import annotations

import asyncio
import difflib
from collections.abc import Sequence
from pathlib import Path

from tau_exec.errors import ToolInputError
from tau_exec.line_anchors import strip_row_prefixes
from tau_exec.workspace import EditResult, TextEdit, WsPath

UTF8_BOM = "\ufeff"
_file_locks: dict[Path, asyncio.Lock] = {}


def edit_content(raw_content: str, edits: Sequence[TextEdit], path: str) -> tuple[str, EditResult]:
    """Apply `edits` to a file's text and return the text to write and the result.

    A leading byte-order mark is kept, and so are the line endings of the text
    as given: text that has ``\\r\\n`` endings comes back with them. A caller
    that read the file in Python's text mode never passes such text, though:
    that read has already turned every ``\\r\\n`` and lone ``\\r`` into
    ``\\n``, and the text-mode write that follows puts the platform's line
    ending on every line. So through `Workspace.edit_file`, as through the
    `edit` tool, a file with Windows line endings is written back with Unix
    ones everywhere but on Windows.

    `path` is used only to name the file in error messages and in the patch.
    Raises
    `ToolInputError` when an edit's old text is empty, missing or ambiguous,
    when two edits overlap, or when nothing would change.
    """
    bom, content = strip_bom(raw_content)
    original_ending = detect_line_ending(content)
    normalized = normalize_to_lf(content)
    base_content, new_content = apply_edits_to_normalized_content(
        normalized,
        [{"oldText": edit.old_text, "newText": edit.new_text} for edit in edits],
        path,
    )
    final_content = bom + restore_line_endings(new_content, original_ending)
    diff_text, first_changed_line = generate_diff_string(base_content, new_content)
    patch = generate_unified_patch(path, base_content, new_content)
    return final_content, EditResult(
        path=WsPath(path), diff=diff_text, patch=patch, first_changed_line=first_changed_line
    )


def detect_line_ending(content: str) -> str:
    crlf_index = content.find("\r\n")
    lf_index = content.find("\n")
    if lf_index == -1 or crlf_index == -1:
        return "\n"
    return "\r\n" if crlf_index < lf_index else "\n"


def normalize_to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def restore_line_endings(text: str, ending: str) -> str:
    return text.replace("\n", "\r\n") if ending == "\r\n" else text


def apply_edits_to_normalized_content(
    normalized_content: str,
    edits: list[dict[str, str]],
    path: str,
) -> tuple[str, str]:
    normalized_edits = [
        {"oldText": normalize_to_lf(edit["oldText"]), "newText": normalize_to_lf(edit["newText"])}
        for edit in edits
    ]
    for index, edit in enumerate(normalized_edits):
        if not edit["oldText"]:
            raise ToolInputError(_empty_old_text_error(path, index, len(normalized_edits)))

    matches: list[tuple[int, int, str]] = []
    for index, edit in enumerate(normalized_edits):
        old_text = edit["oldText"]
        occurrences = _count_occurrences(normalized_content, old_text)
        if occurrences == 0:
            stripped = _without_row_prefixes(edit, normalized_content)
            if stripped is None:
                raise ToolInputError(_not_found_error(path, index, len(normalized_edits)))
            edit = stripped
            old_text = edit["oldText"]
            occurrences = _count_occurrences(normalized_content, old_text)
        if occurrences > 1:
            raise ToolInputError(_duplicate_error(path, index, len(normalized_edits), occurrences))
        start = normalized_content.index(old_text)
        matches.append((start, start + len(old_text), edit["newText"]))

    _validate_non_overlapping(matches)
    new_content = normalized_content
    for start, end, new_text in sorted(matches, reverse=True):
        new_content = f"{new_content[:start]}{new_text}{new_content[end:]}"
    if new_content == normalized_content:
        raise ToolInputError(_no_change_error(path, len(normalized_edits)))
    return normalized_content, new_content


def _without_row_prefixes(edit: dict[str, str], content: str) -> dict[str, str] | None:
    """`edit` with the `read` row prefixes taken off its old text, if that matches.

    A model often copies an edit's old text from `read` output with the row
    prefixes (`12#3fa| `, `12.2| `) still on. When every line of the old text
    carries one and the text without them occurs in `content`, the edit is
    retried without them; the new text loses its prefixes only when every one
    of its lines carries one too, so new text that merely starts like a row is
    written as given.
    """
    old_text = strip_row_prefixes(edit["oldText"])
    if not old_text or _count_occurrences(content, old_text) == 0:
        return None
    new_text = strip_row_prefixes(edit["newText"]) if edit["newText"] else None
    return {"oldText": old_text, "newText": edit["newText"] if new_text is None else new_text}


def generate_diff_string(old: str, new: str) -> tuple[str, int | None]:
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    diff = "\n".join(difflib.ndiff(old_lines, new_lines))
    first_changed_line: int | None = None
    new_line_number = 0
    for line in difflib.ndiff(old_lines, new_lines):
        if line.startswith("  "):
            new_line_number += 1
        elif line.startswith("+"):
            new_line_number += 1
            if first_changed_line is None:
                first_changed_line = new_line_number
        elif line.startswith("-") and first_changed_line is None:
            first_changed_line = max(new_line_number + 1, 1)
    return diff, first_changed_line


def generate_unified_patch(path: str, old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=path,
            tofile=path,
        )
    )


def _validate_non_overlapping(spans: list[tuple[int, int, str]]) -> None:
    previous_end = -1
    for start, end, _new_text in sorted(spans):
        if start < previous_end:
            raise ToolInputError("Edits must not overlap")
        previous_end = end


def _count_occurrences(content: str, text: str) -> int:
    # Overlapping matches count too: "  }\n  }" occurs twice in three closing braces,
    # and an edit that cannot say which one it means is not unique.
    count = 0
    start = 0
    while True:
        index = content.find(text, start)
        if index == -1:
            return count
        count += 1
        start = index + 1


def strip_bom(content: str) -> tuple[str, str]:
    return (UTF8_BOM, content[1:]) if content.startswith(UTF8_BOM) else ("", content)


def _not_found_error(path: str, edit_index: int, total_edits: int) -> str:
    if total_edits == 1:
        return (
            f"Could not find the exact text in {path}. The old text must match exactly "
            "including all whitespace and newlines."
        )
    return (
        f"Could not find edits[{edit_index}] in {path}. The oldText must match exactly "
        "including all whitespace and newlines."
    )


def _duplicate_error(path: str, edit_index: int, total_edits: int, occurrences: int) -> str:
    if total_edits == 1:
        return (
            f"Found {occurrences} occurrences of the text in {path}. The text must be unique. "
            "Please provide more context to make it unique."
        )
    return (
        f"Found {occurrences} occurrences of edits[{edit_index}] in {path}. "
        "Each oldText must be unique. Please provide more context to make it unique."
    )


def _empty_old_text_error(path: str, edit_index: int, total_edits: int) -> str:
    if total_edits == 1:
        return f"oldText must not be empty in {path}."
    return f"edits[{edit_index}].oldText must not be empty in {path}."


def _no_change_error(path: str, total_edits: int) -> str:
    if total_edits == 1:
        return (
            f"No changes made to {path}. The replacement produced identical content. "
            "This might indicate an issue with special characters or the text not existing "
            "as expected."
        )
    return f"No changes made to {path}. The replacements produced identical content."


class _FileLockContext:
    def __init__(self, path: Path) -> None:
        self._path = path.resolve()
        self._lock: asyncio.Lock | None = None

    async def __aenter__(self) -> None:
        lock = _file_locks.setdefault(self._path, asyncio.Lock())
        self._lock = lock
        await lock.acquire()

    async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        if self._lock is not None:
            self._lock.release()


def file_lock(path: Path) -> _FileLockContext:
    return _FileLockContext(path)


__all__ = [
    "UTF8_BOM",
    "apply_edits_to_normalized_content",
    "detect_line_ending",
    "edit_content",
    "file_lock",
    "generate_diff_string",
    "generate_unified_patch",
    "normalize_to_lf",
    "restore_line_endings",
    "strip_bom",
]
