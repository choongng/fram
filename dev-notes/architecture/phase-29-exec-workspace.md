---
title: "Phase 29: the tau_exec package"
---

Phase 29 adds a fourth package, `tau_exec`, below `tau_coding`. It holds the
interface through which tools reach files and processes, and one implementation
of it for a directory on this machine. Nothing uses it yet: the built-in tools
still run as before. This is the first step of the disaggregation design
([design doc](../design/disaggregation.md), sections 6.2 and 6.3).

## Why it exists

Today a tool like `read` or `bash` calls `pathlib` and `asyncio.subprocess`
directly, so the loop that decides what to do and the code that touches the
machine have to be one process. The design separates them. For that, every
effect a tool has must go through one narrow interface that can later be served
from another process or a sandbox.

```text
tau_ai      provider/model streaming layer
tau_agent   portable agent harness
tau_exec    workspace and executor interfaces, local implementation   (new)
tau_coding  CLI app, resources, extensions, TUI integration
```

`tau_exec` imports nothing from the other three and needs only the standard
library. `tests/test_exec_layering.py` enforces this twice: it scans the
package's import statements, and it imports every module in a fresh interpreter
and checks what that loaded.

## What was added

| Module | Contents |
| --- | --- |
| `tau_exec.workspace` | The `Workspace` protocol, the plain data that crosses it (`FileStat`, `FileChunk`, `TextEdit`, `EditResult`, `ExecSpec`, `ExecStatus`), `Sink`, `Process`, and the `run` helper |
| `tau_exec.local` | `LocalWorkspace`: a directory on this machine |
| `tau_exec.local_process` | Shell resolution and the process handle behind `LocalWorkspace.exec` |
| `tau_exec.edits` | The pure text-edit code and the per-path lock, moved from `tau_coding.tools` |
| `tau_exec.line_anchors` | The row format `read` prints, moved from `tau_coding` |
| `tau_exec.executor` | `ToolSpec`, `ToolOutcome`, `ToolCallContext`, `ModelHints`, the `Executor` protocol, and `LocalExecutor` |
| `tau_exec.testing` | `FakeWorkspace`: an in-memory workspace with scripted commands |

### Workspace

A `Workspace` is a set of async methods over plain data: `stat`, `read_file`,
`read_files`, `write_file`, `edit_file`, `list_dir`, `glob`, `which`, `exec` and
`info`. Paths are strings (`WsPath`). A relative path is joined to the workspace
root, and `~` means the workspace's home. The workspace applies no path policy
of its own; that stays with the caller. A `..` in a path is kept and followed by
the executor, as the kernel follows it, so the paths that come back are not
tidied either.

Errors are the built-in ones a local file call would raise (`FileNotFoundError`,
`IsADirectoryError`, `NotADirectoryError`, `ValueError`), and `edit_file` raises
`ToolInputError` with the message the `edit` tool shows today. `edit_file` reads
the file's bytes and writes without newline translation, as the tool does, so a
file with Windows line endings keeps them: the ending of its first line is
written on every line. A write or an edit whose caller is cancelled still lands,
since the thread doing it cannot be stopped; the path stays locked until it has,
so the next change waits for it.

`exec` returns a `Process` as soon as the command has started. Output goes to
the caller's `Sink` in chunks, with stderr merged into stdout. A timeout, or
cancelling the task that awaits `Process.wait()`, kills the whole process tree.
The timeout bounds the command and not the sink: a sink that is slow to take the
output delays `wait()` without making the command count as timed out. A process
that has left the command's process group survives the kill; its output is
waited for half a second and then given up on. The sink's latency is excluded
from the timeout only while the output waiting for it fits a buffer of sixteen
chunks; past that a slow sink can push a command over its timeout, and output
still undelivered half a second after a kill is dropped. The sink is ended
exactly once: with an error when following the command itself failed, and
without one otherwise, even when output was dropped after a kill. `exec` on a
workspace that has been closed raises `RuntimeError`. `run(workspace, spec)` is
the short form that collects the output and waits.

### Executor

An `Executor` publishes tools as `ToolSpec`s and runs them by name. The
workspace is not fixed when a tool is registered: it arrives with each call in a
`ToolCallContext`, so one set of tools serves a session, its children and their
forks. `LocalExecutor` starts empty, and `register_tool` adds a tool; a name
already taken raises `ValueError`. `unregister_tool(name, execute)` withdraws a
tool, and only for the caller that holds the function it was registered with, so
that whoever loads a source of tools can take back a half-registered one. The
built-in tools will register there in a later phase.

A tool that ran and has a failure to report returns
`ToolOutcome(is_error=True)`. It raises `ToolInputError` for arguments it cannot
honour, and anything else only for a bug. `ToolCallContext.cancel` is a
`CancelSignal` the caller sets to ask a tool to stop and return what it has;
cancelling the awaiting task stops the tool without an outcome.

### An awaitable `prepare_arguments`

A tool that runs on the far side of an executor has its argument preparer there
too, so asking it is a call that has to be awaited.
`AgentTool.prepare_arguments` may now return an awaitable, and the loop awaits
it before checking the arguments. A plain function is called as before. An abort
while the preparer is pending ends the call with "Operation aborted" and cancels
the preparer. A preparer that fails, or whose own wait is cancelled, refuses the
call with an error the model sees; cancelling the run itself still cancels it.

## Notes for the phase that moves the tools

- The `write` and `edit` tools take `tau_exec.edits.file_lock` themselves, and
  `LocalWorkspace.write_file` and `edit_file` take the same lock for the same
  path. The lock is not reentrant. A tool that is switched to call the workspace
  must drop its own `async with file_lock(...)` in the same change, or it will
  wait for itself for ever.
- The sink of `exec` carries the bytes as they were read from the pipe, and a
  chunk can end in the middle of a UTF-8 character. The `bash` tool must decode
  with an incremental decoder (`codecs.getincrementaldecoder("utf-8")`), not
  chunk by chunk.
- `WorkspaceInfo.shell_is_bash` is false on Windows, where commands run under
  `cmd.exe`. The `bash` tool's description says "bash" there today; it keeps
  that wording by its own choice, not by reading this field.
- `tau_coding.line_anchors` remains as a module that re-exports
  `tau_exec.line_anchors`, for code outside this repository that imports it.

## How it maps to Pi

Pi's coding tools take an `operations` object so that a tool can be pointed at a
remote machine. `Workspace` is that idea made into one interface shared by every
tool, and `Executor` is the tool registry placed on the far side of it.

## How to test or use it

`tests/test_exec_workspace_conformance.py` runs one suite against both
`FakeWorkspace` and `LocalWorkspace`, so the fake cannot drift from the real
one. A new implementation joins by adding a factory to `SUBJECTS`.

```python
from tau_exec import ExecSpec, run
from tau_exec.testing import FakeWorkspace

workspace = FakeWorkspace({"notes.txt": "hello\n"})
workspace.script("wc -l notes.txt", output=b"1 notes.txt\n")

chunk = await workspace.read_file("notes.txt")
output, status = await run(workspace, ExecSpec(command="wc -l notes.txt"))
```

```bash
uv run pytest tests/test_exec_*.py
```
