"""A person's workspace: a directory their own scope may read and write files in.

The owner lists it in the correlation table (`workspace = "~/robot/fram"`), and
the host offers its tools only to a run whose audience is that person alone. It
must be a dedicated clone: writing files is running code later, through a test,
a build file, a hook or an agent's instructions, and in a clone of its own
nothing the robot writes runs until its person pulls it and looks.

Every path any tool reaches goes through `ConfinedWorkspace.path`, which
resolves it and refuses one outside the root or through a `.git` directory.
Writes also refuse a file named `HEAD`, or one in a directory holding one, so
the tools cannot assemble a bare repository whose config git would run. There
is no shell: a shell cannot be confined this way.

Resolve-then-use is sound only while nothing makes a symlink in the workspace
during a run. These tools cannot; a person working in the clone at the same
time could, which is one more reason it must be dedicated. A write goes to a
new file beside its target and is renamed over it, so it never follows a
symlink or a hard link, and a failed one leaves the old file whole. A read
refuses a file with more than one link.

See `dev-notes/design/adapters-workspace.md`.
"""

from __future__ import annotations

import contextlib
import os
import stat
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from tau_agent.messages import TextContent
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
    ToolReportedError,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_coding.tool_proxy import tool_result
from tau_exec.adapters import text_outcome

MAX_READ_BYTES = 256 * 1024
"""The most of a file `ws_read` returns."""
MAX_LIST = 500
"""The most entries `ws_list` returns."""
MAX_EDIT_BYTES = 1024 * 1024
"""The largest file `ws_edit` edits."""


class WorkspaceRefused(PermissionError):
    """A workspace, or a path in one, the host will not use."""


def _is_git(part: str) -> bool:
    # Trailing dots and spaces, and the short name, alias `.git` on some
    # filesystems.
    return part.lower().rstrip(" .") in {".git", "git~1"}


def _is_head(name: str) -> bool:
    return name.lower().rstrip(" .") == "head"


class ConfinedWorkspace:
    """A directory, and the only paths a tool may reach in it."""

    def __init__(self, root: Path, *, forbidden: Iterable[Path] = ()) -> None:
        try:
            resolved = root.expanduser().resolve(strict=True)
        except OSError as error:
            raise WorkspaceRefused(f"workspace {root} does not exist") from error
        if not resolved.is_dir():
            raise WorkspaceRefused(f"workspace {root} is not a directory")
        if any(_is_git(part) for part in resolved.parts):
            raise WorkspaceRefused(f"workspace {root} is inside a .git directory")
        for path in forbidden:
            other = path.expanduser().resolve()
            if resolved.is_relative_to(other) or other.is_relative_to(resolved):
                raise WorkspaceRefused(f"workspace {root} overlaps {other}")
        self.root = resolved

    def path(self, relative: str) -> Path:
        """`relative`, resolved, if it stays in the root and out of `.git`."""
        if not relative or "\0" in relative:
            raise WorkspaceRefused("a path must be a non-empty string")
        given = Path(relative)
        if given.is_absolute():
            raise WorkspaceRefused(f"{relative!r} is absolute; paths are relative to the workspace")
        resolved = (self.root / given).resolve()
        if not resolved.is_relative_to(self.root):
            raise WorkspaceRefused(f"{relative!r} is outside the workspace")
        inside = resolved.relative_to(self.root).parts
        if any(_is_git(part) for part in (*given.parts, *inside)):
            raise WorkspaceRefused(f"{relative!r} is in a .git directory")
        return resolved

    def read(self, relative: str) -> str:
        path = self.path(relative)
        fd = _open_regular(path, os.O_RDONLY)
        with os.fdopen(fd, "rb") as file:
            data = file.read(MAX_READ_BYTES + 1)
        text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
        if len(data) > MAX_READ_BYTES:
            text += f"\n[truncated at {MAX_READ_BYTES} bytes]"
        return text

    def _writable(self, relative: str) -> Path:
        if relative.endswith(("/", "\\")):
            raise WorkspaceRefused(f"{relative!r} names a directory, not a file")
        path = self.path(relative)
        if path == self.root:
            raise WorkspaceRefused("cannot write the workspace itself")
        # Git takes a directory holding `HEAD`, `objects` and `refs` for a
        # repository, and runs commands its `config` names.
        if _is_head(path.name) or any(
            os.path.lexists(directory / "HEAD")
            for directory in (path.parent, *path.parent.parents)
            if directory.is_relative_to(self.root)
        ):
            raise WorkspaceRefused(f"{relative!r} could make a git repository")
        return path

    def write(self, relative: str, text: str) -> None:
        data = text.encode("utf-8")
        path = self._writable(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The parents were made inside the root; check again before writing.
        path = self._writable(relative)
        mode = 0o644
        try:
            existing = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(existing.st_mode):
                raise WorkspaceRefused(f"{path.name!r} is not a regular file")
            mode = stat.S_IMODE(existing.st_mode)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
            os.chmod(temporary, mode)
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    def edit(self, relative: str, old: str, new: str) -> None:
        if not old:
            raise WorkspaceRefused("old text must not be empty")
        path = self.path(relative)
        fd = _open_regular(path, os.O_RDONLY)
        with os.fdopen(fd, "rb") as file:
            data = file.read(MAX_EDIT_BYTES + 1)
        if len(data) > MAX_EDIT_BYTES:
            raise WorkspaceRefused(f"{relative!r} is over {MAX_EDIT_BYTES} bytes")
        text = data.decode("utf-8")
        count = _occurrences(text, old)
        if count != 1:
            raise WorkspaceRefused(f"old text occurs {count} times in {relative!r}, not once")
        self.write(relative, text.replace(old, new, 1))

    def list(self, relative: str = ".") -> list[str]:
        path = self.root if relative in {"", "."} else self.path(relative)
        if not path.is_dir():
            raise WorkspaceRefused(f"{relative!r} is not a directory")
        names: list[str] = []
        for entry in sorted(path.iterdir()):
            if _is_git(entry.name):
                continue
            names.append(entry.name + ("/" if entry.is_dir() and not entry.is_symlink() else ""))
            if len(names) == MAX_LIST:
                names.append(f"[stopped at {MAX_LIST} entries]")
                break
        return names


def _occurrences(text: str, old: str) -> int:
    """How often `old` occurs in `text`, overlapping matches included: in three
    closing braces "}\\n}" occurs twice, and an edit cannot say which it means.

    Past one the count is the larger of two and the non-overlapping count: two
    finds settle uniqueness in linear time, where walking every overlapping
    match is quadratic in a repetitive file."""
    first = text.find(old)
    if first == -1:
        return 0
    if text.find(old, first + 1) == -1:
        return 1
    return max(2, text.count(old))


def _open_regular(path: Path, flags: int) -> int:
    """Open `path` without following a symlink, if it is a regular file."""
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
    except OSError as error:
        raise WorkspaceRefused(f"cannot open {path.name!r}: {error.strerror}") from error
    status = os.fstat(fd)
    if not stat.S_ISREG(status.st_mode) or status.st_nlink > 1:
        os.close(fd)
        raise WorkspaceRefused(f"{path.name!r} is not a regular file with one link")
    os.set_blocking(fd, True)
    return fd


def _string(arguments: Mapping[str, JSONValue], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str):
        raise WorkspaceRefused(f"{name} must be a string")
    return value


def _tool(
    name: str,
    description: str,
    properties: dict[str, JSONValue],
    run: Callable[[Mapping[str, JSONValue]], str],
) -> AgentTool:
    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> AgentToolResult:
        del tool_call_id, signal, on_update
        try:
            text = run(arguments)
        except WorkspaceRefused as error:
            message = str(error)
        except UnicodeError:
            message = "the text is not valid UTF-8"
        except OSError as error:
            # Its own message would name paths outside the workspace.
            message = f"{name} failed: {error.strerror or type(error).__name__}"
        except (RuntimeError, ValueError):
            message = "that path cannot be used"
        else:
            return AgentToolResult(content=[TextContent(text=text)])
        raise ToolReportedError(tool_result(text_outcome(message, is_error=True)))

    return AgentTool(
        name=name,
        label=name.replace("_", " "),
        description=description,
        parameters={"type": "object", "properties": properties, "required": list(properties)},
        execute_fn=execute,
    )


def workspace_tools(workspace: ConfinedWorkspace) -> list[AgentTool]:
    """`ws_read`, `ws_write`, `ws_edit` and `ws_list`, on `workspace` alone."""
    path: dict[str, JSONValue] = {
        "type": "string",
        "description": "A path relative to the workspace.",
    }
    text: dict[str, JSONValue] = {"type": "string"}

    def read(arguments: Mapping[str, JSONValue]) -> str:
        return workspace.read(_string(arguments, "path"))

    def write(arguments: Mapping[str, JSONValue]) -> str:
        workspace.write(_string(arguments, "path"), _string(arguments, "text"))
        return "written"

    def edit(arguments: Mapping[str, JSONValue]) -> str:
        workspace.edit(
            _string(arguments, "path"), _string(arguments, "old"), _string(arguments, "new")
        )
        return "edited"

    def listing(arguments: Mapping[str, JSONValue]) -> str:
        return "\n".join(workspace.list(_string(arguments, "path"))) or "(empty)"

    return [
        _tool("ws_read", "Read a file in the workspace.", {"path": path}, read),
        _tool(
            "ws_write",
            "Write a file in the workspace, replacing it.",
            {"path": path, "text": text},
            write,
        ),
        _tool(
            "ws_edit",
            "Replace the one occurrence of `old` with `new` in a workspace file.",
            {"path": path, "old": text, "new": text},
            edit,
        ),
        _tool("ws_list", "List a directory of the workspace.", {"path": path}, listing),
    ]


__all__ = [
    "MAX_EDIT_BYTES",
    "MAX_LIST",
    "MAX_READ_BYTES",
    "ConfinedWorkspace",
    "WorkspaceRefused",
    "workspace_tools",
]
