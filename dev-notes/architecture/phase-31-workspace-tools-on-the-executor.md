---
title: "Phase 31: the workspace tools move onto the executor"
---

Phase 31 moves `read`, `write`, `edit` and `bash` out of `tau_coding` and onto
the executor. They are now tools that an executor publishes, written against the
`Workspace` interface, and a coding session reaches them through proxies, the
same way it reaches a tool an extension registers in `setup_executor`. This is
the first half of part 3 of step P0a of the disaggregation design ([design
doc](../design/disaggregation.md)). The [phase 29
note](phase-29-exec-workspace.md) describes the workspace and executor
interfaces this builds on.

## Why it exists

The design puts the files and the commands in one place, the executor, and the
conversation with the model in another, the loop. Until this phase the four
built-in tools opened files and started subprocesses themselves, in the loop's
process, so they could only ever act on the machine the loop ran on.

After it, nothing in a tool names a local file or starts a process. Each one
asks the workspace handle that arrives with the call. A session whose workspace
is somewhere else needs a different `Workspace`, and no change to the tools.

Nothing the model or the user sees was meant to change, and one thing did: see
[Output saving](#output-saving). What changed for code that imports Tau is
listed under [Breaking changes](#breaking-changes-for-the-next-release).

## What was added

```text
tau_exec/read_tool.py       read, over Workspace.stat and read_file
tau_exec/write_tool.py      write, over Workspace.write_file
tau_exec/edit_tool.py       edit, over Workspace.edit_file
tau_exec/bash_tool.py       bash, over Workspace.exec
tau_exec/builtin_tools.py   register_*_tool: publish them on a LocalExecutor
tau_exec/kept_output.py     the executor's copy of a large output
tau_exec/tool_args.py       argument checks and path naming the tools share
tau_exec/text_output.py     truncation and the status block
tau_exec/image_processing.py  moved from tau_coding; Pillow is now a
                              dependency of tau_exec
```

On the session side:

- `CodingSessionConfig.executor` and `.workspace` say where a session's tools
  run and which workspace handle its calls carry. With neither, the session
  makes a `LocalWorkspace` over its directory and a `LocalExecutor` with the
  four tools on it.
- A session given an executor offers the model whatever that executor publishes.
- `ctx.workspace` gives an extension the session's workspace.
- Each call carries `ModelHints`: whether the model takes images, and the size
  over which an output is worth the executor keeping a copy of.

## Decisions the design left open

These are the choices made where the design said nothing. Each is the simplest
one that kept today's behaviour.

**A session closes only a workspace it made.** One passed in
`CodingSessionConfig.workspace`, or handed out by a passed executor, is the
caller's. Resuming another session builds that session's own workspace and
closes the outgoing one if the session owned it. A reload keeps it.

**Extension tools keep their own executor and borrow the session's workspace.**
Tools from `setup_executor` stay on the extension runtime's `LocalExecutor`.
Each call is bound to the workspace and the hints of the session that makes it.

**Model hints arrive late.** Tools are built before the session exists, so the
proxies hold a `LateModelHints` that the session binds itself to.
`accepts_images` is true unless the model is known not to take images.
`max_image_bytes` is `None`, because no provider reports one.
`keep_copy_over_bytes` is the session's inline limit, so a copy exists whenever
the loop would cut the result. That limit is counted in characters and the field
in bytes. A character is at least one byte, so the copy is made for every result
the loop cuts, and for some non-ASCII results that it leaves whole.

**A session passed a workspace will not resume a session of another directory.**
Resuming builds the resumed session's own workspace only when the session made
its workspace itself. A workspace or executor the host passed cannot be rebuilt
for another directory, so `resume` raises a `ValueError` that names both
directories when the record's `cwd` is not the directory this session was
configured with. The handle's root is not what is compared: a workspace on
another machine has a root that is no path on this one.

**The built-in tools still raise.** They raise `ToolInputError` and plain
exceptions, as before, and do not return `ToolOutcome(is_error=True)`. That
keeps every error message the model sees word for word the same.

**Paths are named by the workspace.** A tool shows the model the path
`Workspace.stat` reports. For a file that does not exist it joins the path to
the workspace's root or home without asking the filesystem, and asks the
workspace where `~name` is for another user's home. A user the workspace does
not know gives `Could not determine home directory.`, the text `Path.expanduser`
gave. `LocalWorkspace` raises it as a `FileNotFoundError` where the old tools
let a `RuntimeError` through; the model sees the same words. A path with a NUL
byte in it is a file that was not found, as before.

**A relative `cwd=` is shown absolute.** `create_read_tool(cwd="../project")`
used to name files as `../project/a.txt`. A `LocalWorkspace` makes its root
absolute when it is built, so the same call now names
`/where/the/process/is/../project/a.txt`. Restoring the old form would mean the
workspace remembering how its root was spelled. No session passes a relative
directory, so this was left.

**A file that is not a regular file is read in a thread.** A `read` of a FIFO
with no writer used to block the whole process. It now blocks one thread of the
workspace, and the loop stays responsive. The call still does not return until
something writes to the FIFO, but it can be cancelled: `read` may be abandoned
(below), and the call ends as `Operation aborted`.

**`write` and `edit` refuse what is not a regular file.** A write to a pipe
nobody reads never returns, and neither tool is abandoned once begun. So
`LocalWorkspace` looks first: `write` fails with
`[Errno 22] Not a regular file: '<path>'` and `edit` with
`Could not edit file: <path>. Not a regular file.` The old tools would write to
a device such as `/dev/null`; a command does that now. A link that leads back to
itself is still `File not found` to `edit`.

**`write` translates line endings by the workspace's platform**, not the loop's.

**`bash` is worded for the workspace's shell.** The description says "bash"
where the workspace found bash, and on Windows, as it always has. A cancelled
command is killed and its output so far returned with `Command cancelled`. The
timeout is the workspace's (`ExecSpec.timeout`). Output is decoded as it
arrives, with a decoder that holds a character split across two chunks.

**`shell_command_prefix` belongs to whoever builds the executor.** A session
applies it to the `bash` it publishes itself. An executor passed in
`CodingSessionConfig.executor` was given its own.

**The per-tool constructors stay.** `create_read_tool(cwd=)` and its three
siblings remain, each a few lines over a `LocalExecutor`. `create_coding_tools`,
`ToolDefinition`, `ReadOperations` and the `create_*_tool_definition` functions
are gone. The tests that want the whole set build it in
`tests/coding_tool_helpers.py`. Nothing closes the workspace such a constructor
makes, so its tool is told that no output is large enough to keep a copy of
(`STANDALONE_MODEL_HINTS`) and leaves nothing in the temporary directory.

**A cancelled `write` or `edit` finishes.** The proxy gives a cancelled call a
grace period to answer and then ends it as `Operation aborted`. That is wrong
for a tool whose work cannot be stopped part way: the file would change after
the model was told the call was aborted. `ToolSpec.abort_on_cancel` says whether
the proxy may do it. It is false for these two, which ignore the signal as they
always did, and the proxy waits for their real result. `read` changes nothing,
so it may be abandoned, which is what lets a read that cannot finish be
cancelled. It used to ignore the signal too; a read quick enough to finish
within the grace period still returns its result. `LocalWorkspace.write_file`
and `edit_file` likewise hold the file's lock until the write has landed, even
when the task that asked is cancelled, so an edit queued behind a cancelled one
sees its change.

**That wait has an end.** A tool that is left to finish and never does, an
extension's for instance, would otherwise hold a cancelled run for ever. The
proxy logs a warning after `UNABORTABLE_WARN_SECONDS` (5) and stops waiting
after `UNABORTABLE_WAIT_SECONDS` (30). The call then ends as an error that says
the tool had not finished and may still complete.

**The grace period covers a kill.** For a tool that may be abandoned, the proxy
waits `2 * KILL_GRACE_SECONDS + 0.5` seconds, 1.5 at present. A cancelled `bash`
kills its process group and then waits up to `KILL_GRACE_SECONDS` twice, for the
process and for a pipe an escaped child still holds, before it returns the
output so far. A shorter wait lost that output. The cost is that a tool that
ignores its signal altogether is now abandoned after 1.5 seconds, and at the
latest 3, where it was 0.5 and 1. That was accepted and not tuned per tool.

**The tool-call guard asks the workspace which programs exist.** The guard
refuses a `bash` command that runs one of the session's tools by name, unless
the name is also a program. That is a question about the machine the command
runs on, so the session asks `Workspace.which` and hands the answer to the
guard. The guard itself stays synchronous and leaves alone a name nobody has
looked up. It remembers for the session a name that was found, and asks again
each time about one that was not, since a program can be installed. If the
workspace cannot be asked, the failure is logged and the guard goes by the last
answer.

## Output saving

A cut result carries a marker that tells the model where the whole output is.
The model opens that file with `read` or searches it with a command, and both
run on the executor. So the marker has to name a path on the executor.

- `LocalExecutor` keeps a copy of any output larger than `keep_copy_over_bytes`
  in `<state_dir>/outputs/<tool>-<call-id>.txt` and names it in
  `ToolOutcome.kept_at`. A tool that already knows where its output can be read
  again sets `kept_at` itself. `read` sets it to the file it read, and no copy
  is made.
- The proxy carries `kept_at` to the loop on `AgentToolResult`, where it is
  never serialized.
- The loop saves every result beside the session log, a read's too, and its
  marker names `kept_at` when there is one. Windowing stays in the loop.
- The `history` tool and the compaction index do not name the saved copy of a
  `read`, so neither shows the model anything it did not show before.
- A `tool_result` hook that replaces a result's content clears `kept_at`. The
  executor's copy holds the text the hook took out, and a marker that named it
  would hand a redacted output back to the model.

Three choices here were not in the design:

**The session's own workspace keeps its state beside the session file**, in
`<session>.exec`. The default, a directory under the system's temporary
directory, would not outlast a reboot, and the paths in a resumed transcript
would point at nothing. The cost is that a large output of a local session is
written twice, once in `<session>.outputs` and once in `<session>.exec/outputs`.

**The state directory is private.** `LocalWorkspace` creates it with mode
`0700`. A temporary one is removed when the workspace is closed.

**The model sees a different path.** For a local session, the marker of an
oversized `bash` result used to name `<session>.outputs/bash-<id>.txt`. It now
names `<session>.exec/outputs/bash-<id>.txt`. The wording around the path is
unchanged, and so is a read's marker.

## Breaking changes for the next release

For code that imports Tau:

- `tau_coding.create_coding_tools` is removed. Build the four tools with
  `create_read_tool`, `create_write_tool`, `create_edit_tool` and
  `create_bash_tool`, or let a `CodingSession` build them.
- `tau_coding.ToolDefinition` and the functions that returned one are removed:
  `create_read_tool_definition`, `create_write_tool_definition`,
  `create_edit_tool_definition` and `create_bash_tool_definition`. A tool is now
  described by a `tau_exec.ToolSpec` that an executor publishes.
- `tau_coding.ReadOperations` is removed, and `create_read_tool` no longer takes
  `operations=`. Pass a `Workspace` in its place.
- `create_read_tool(cwd=)` and its siblings name files by absolute path when
  `cwd` is relative.
- `write` and `edit` refuse a path that is neither a regular file nor, for
  `write`, missing: a pipe, a socket or a device such as `/dev/null`.

For users and for anything that reads a session's files:

- The marker of an oversized `bash` result names
  `<session>.exec/outputs/bash-<call-id>.txt`, where it named
  `<session>.outputs/bash-<call-id>.txt`. The old file is still written.
- Each session with a session file now has a `<session>.exec` directory beside
  it, mode `0700`, holding the workspace's state. Whatever copies, archives or
  removes a session with its `.outputs` directory should treat `.exec` the same
  way.
- A successful `read` is saved in `<session>.outputs` like any other result.

## How it maps to Pi

Pi's tools take an `operations` object so that a host can replace the filesystem
and the shell under them. `Workspace` is that object for Tau, one for all four
tools, and the tools' text is unchanged from the Pi-compatible forms the [phase
5 note](phase-5-coding-tools.md) describes.

## How to test it

```bash
uv run pytest tests/test_builtin_tool_parity.py tests/test_exec_bash_tool.py \
  tests/test_exec_kept_output.py tests/test_session_workspace.py \
  tests/test_tool_output_files.py tests/test_prompt_snapshot.py -q
```

`tests/test_builtin_tool_parity.py` was written against the old tools before any
of them moved, and pins their text, details and error messages. Those tests pass
unchanged on the new ones. `tests/test_prompt_snapshot.py` pins the system
prompt, the tool descriptions and the schemas.
