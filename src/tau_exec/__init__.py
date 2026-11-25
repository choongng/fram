"""Where tools act: the workspace interface and its implementations.

This package sits below `tau_coding` and imports nothing from it, from
`tau_agent` or from `tau_ai`. It holds the `Workspace` interface, the plain data
that crosses it, `LocalWorkspace` for a directory on this machine, and (in
`tau_exec.testing`) an in-memory workspace for tests. `tau_exec.line_anchors`
is the row format `read` prints, which the loop parses too.
"""

from tau_exec.errors import ToolInputError
from tau_exec.local import LocalWorkspace
from tau_exec.workspace import (
    EditResult,
    ExecSpec,
    ExecStatus,
    FileChunk,
    FileKind,
    FileStat,
    KillHow,
    ListSink,
    OutputStreamError,
    Placement,
    Process,
    Sink,
    TextEdit,
    Workspace,
    WorkspaceInfo,
    WsPath,
    run,
)

__all__ = [
    "EditResult",
    "ExecSpec",
    "ExecStatus",
    "FileChunk",
    "FileKind",
    "FileStat",
    "KillHow",
    "ListSink",
    "LocalWorkspace",
    "OutputStreamError",
    "Placement",
    "Process",
    "Sink",
    "TextEdit",
    "ToolInputError",
    "Workspace",
    "WorkspaceInfo",
    "WsPath",
    "run",
]
