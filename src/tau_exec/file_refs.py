"""A file as a ref: what `read`, `write` and `edit` list in their `details`.

A session may keep a table of what its tools showed it and let a tool attach
from it by id (`tau_agent.refs`); a frontend or an extension wires that up, and
asks for the listing when it registers the tools (`lists_refs`): without it the
tools list nothing and do no extra work. With it, they list the file they
touched (`read`: the lines it showed), as it now is, by its path relative to
the workspace root, in the shape `tau_agent.refs.ref_details` makes, so such a
table can take it. This package does not import `tau_agent`, so the shape is
written here, and a test holds the two together.

The text is cut just past what a ref keeps, so the table still knows it was
cut, and a transcript does not keep a large file twice.

The root check is on the path as written: a link under the root to a file
outside it is listed. That gives the session nothing it was not shown, since
the tool showed it the file; the sandbox around the workspace is the boundary.
"""

from __future__ import annotations

import codecs
import ntpath
import posixpath

from tau_exec.executor import JSONValue

REFS = "refs"
"""The `details` key a ref table reads (`tau_agent.refs.REFS`)."""
TEXT_CHARS = 2000
"""What a ref keeps of a text (`tau_agent.refs.TEXT_CHARS`)."""
HEAD_BYTES = 4 * (TEXT_CHARS + 1)
"""Enough of a file's start to hold more characters than a ref keeps."""


def file_refs(
    root: str, path: str, data: bytes | str, *, whole: bool = True, lines: str = ""
) -> dict[str, JSONValue]:
    """`details` to merge that list the file at `path`, whose contents are
    `data` (or only their start, when not `whole`), by its path under `root`,
    and by `path` itself, which must be absolute. `lines` says which lines
    `data` is, when it is not the whole file. Empty when it is not under
    `root`, is not UTF-8 text, or holds nothing but blanks."""
    name = _under(root, path)
    if name is None:
        return {}
    if isinstance(data, bytes):
        try:
            # A start cut mid-character keeps the whole characters before it.
            text = codecs.getincrementaldecoder("utf-8")().decode(data, final=whole)
        except UnicodeDecodeError:
            return {}
    else:
        text = data
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return {}
    item: dict[str, JSONValue] = {
        "ref": name,
        "title": f"{name} ({lines})" if lines else name,
        "text": text[: TEXT_CHARS + 1],
        "code": True,
        "path": path,
    }
    return {REFS: [item]}


def _under(root: str, path: str) -> str | None:
    """`path` relative to `root`, with `/` between its parts, or None. The
    root's own separator is the only one: on POSIX a `\\` is part of a name."""
    paths = posixpath if root.startswith("/") else ntpath
    root, path = paths.normpath(root), paths.normpath(path)
    if not paths.isabs(path):
        return None
    name = paths.relpath(path, root) if _same_drive(paths, root, path) else ""
    if name in ("", ".") or name == ".." or name.startswith(".." + paths.sep):
        return None
    return name.replace(paths.sep, "/")


def _same_drive(paths: object, root: str, path: str) -> bool:
    if paths is not ntpath:
        return True
    return ntpath.splitdrive(root)[0].lower() == ntpath.splitdrive(path)[0].lower()


__all__ = ["HEAD_BYTES", "REFS", "TEXT_CHARS", "file_refs"]
