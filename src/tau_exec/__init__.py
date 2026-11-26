"""Where tools act: the workspace interface and its implementations.

This package sits below `tau_coding` and imports nothing from it, from
`tau_agent` or from `tau_ai`. It holds the `Workspace` interface, the plain data
that crosses it, `LocalWorkspace` for a directory on this machine, and (in
`tau_exec.testing`) an in-memory workspace for tests. `tau_exec.line_anchors`
is the row format `read` prints, which the loop parses too.

`Executor` is what a loop talks to: it publishes tools as `ToolSpec`s and runs
them against a workspace handle passed with each call. `LocalExecutor` is the
in-process one.
"""

from tau_exec.errors import ToolInputError
from tau_exec.executor import (
    CancelSignal,
    Executor,
    ImagePart,
    JSONValue,
    LocalExecutor,
    ModelHints,
    TextPart,
    ToolCallContext,
    ToolOutcome,
    ToolSpec,
    UnknownToolError,
)
from tau_exec.local import LocalWorkspace
from tau_exec.workspace import (
    EditResult,
    ExecSpec,
    ExecStatus,
    FileChangedError,
    FileChunk,
    FileKind,
    FileStat,
    ForkDiscardedError,
    ForkedWorkspace,
    ForkKind,
    ForkNotSavedError,
    ForkResult,
    ForkUnavailableError,
    Job,
    JobInfo,
    JobNotFoundError,
    JobSpec,
    JobStatus,
    JobsUnavailableError,
    KillHow,
    ListSink,
    OutputStreamError,
    Placement,
    Process,
    Sink,
    TextEdit,
    Workspace,
    WorkspaceClosedError,
    WorkspaceInfo,
    WsPath,
    run,
    run_split,
)

__all__ = [
    "CancelSignal",
    "EditResult",
    "ExecSpec",
    "ExecStatus",
    "Executor",
    "FileChunk",
    "FileKind",
    "FileStat",
    "ForkDiscardedError",
    "ForkKind",
    "ForkNotSavedError",
    "ForkResult",
    "FileChangedError",
    "ForkUnavailableError",
    "ForkedWorkspace",
    "Job",
    "JobInfo",
    "JobSpec",
    "JobStatus",
    "JobNotFoundError",
    "JobsUnavailableError",
    "ImagePart",
    "JSONValue",
    "KillHow",
    "ListSink",
    "LocalExecutor",
    "LocalWorkspace",
    "ModelHints",
    "OutputStreamError",
    "WorkspaceClosedError",
    "Placement",
    "Process",
    "Sink",
    "TextEdit",
    "TextPart",
    "ToolCallContext",
    "ToolInputError",
    "ToolOutcome",
    "ToolSpec",
    "UnknownToolError",
    "Workspace",
    "WorkspaceInfo",
    "WsPath",
    "run",
    "run_split",
]
