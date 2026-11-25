"""Where tools act: the workspace interface and its implementations.

This package sits below `tau_coding` and imports nothing from it, from
`tau_agent` or from `tau_ai`. It holds the `Workspace` interface, the plain data
that crosses it, and (in `tau_exec.testing`) an in-memory workspace for tests.
"""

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
    "OutputStreamError",
    "Placement",
    "Process",
    "Sink",
    "TextEdit",
    "Workspace",
    "WorkspaceInfo",
    "WsPath",
    "run",
]
