# `exec` for a workspace port: unset, stderr apart, contained, scratch

## What was added

Four opt-in additions to `Workspace.exec`. A caller that sets none of them, the
`bash` tool included, gets exactly what it got before.

- `ExecSpec.unset: tuple[str, ...] = ()`: names taken out of the executor's
  environment before `env` is added. A name in both is set, to its `env` value.
  A plain string is refused, since it would be read as a sequence of one-letter
  names; any other sequence is kept as a tuple.
- `exec(spec, output, *, stderr=None)`: given a sink, standard error arrives
  there as a stream of its own and `output` carries standard output alone.
  `None` keeps the merge. `run_split(workspace, spec)` returns
  `(stdout, stderr, status)`; `run` is unchanged.
- `ExecSpec.contained: bool = False`: kill what is left of the command's process
  group as soon as the command exits, not only on a timeout or a kill.
- `ExecSpec.scratch: bool = False`: a fresh directory under
  `<state_dir>/scratch/`, set as `TMPDIR`, removed when the command ends however
  it ends (exit, timeout, kill, cancelled wait), and when it fails to start or
  the `exec` call is cancelled while the directory is being made.

`tau_coding.extensions` now re-exports `Workspace`, `ExecSpec`, `ExecStatus`,
`Process`, `Sink`, `ListSink`, `OutputStreamError`, `run` and `run_split`, so an
extension can call `context.workspace.exec` without importing `tau_exec`.

## Why

An extension may send every process it starts in a project through a swappable
process port: a `run`, and a `run_tree` that also kills what a command leaves in
its process group and gives it a `TMPDIR` of its own. Such a contract wants
stdout and stderr apart and environment removals as well as additions. An
extension implements that port over `context.workspace.exec`, which could do
none of this before.

## How it works

The environment is composed in one place, `local_process.command_env`: this
process's environment, then `TMPDIR` for a scratch directory, then `unset`, then
`env`. That is the order a local `run_tree` port would use, so unsetting
`TMPDIR` removes the scratch directory from the environment here too.

With a stderr sink the subprocess gets a second pipe. `LocalProcess` reads and
pumps each pipe to its sink exactly as it did the one, under one reading task
and one pumping task, so the timeout, kill grace and buffer bound are unchanged.
Both sinks are ended once, with the same error when there is one.

Over the wire the second stream needs no new mechanism. A sink is already a
capability that `tau_wire` streams to with credit, and an optional sink
parameter (`Sink[bytes] | None`) is already supported. `RemoteWorkspace.exec`
passes a second `_Relay` as `stderr`, `WorkspaceServer.exec` wraps it in a
`_PiecewiseSink` as it does `output`, and `RemoteProcess.wait` waits for every
relay to end and raises the first failure.

Containment: in Python 3.12 `asyncio.subprocess.Process.wait` returns only once
the pipes have closed, so a background child holding the output would hold the
call open. A contained command is therefore watched for its own exit
(`returncode`, polled every `EXIT_POLL_SECONDS`). At that exit the group is sent
`SIGKILL`, and the output gets the same `KILL_GRACE_SECONDS` a kill gives it.
From then the timeout no longer applies: the command ended in time, so a child
that left the group and holds the pipe is cut off after the grace without
`timed_out`. Where the output ended at the same moment as the exit, before the
exit was seen, the group is swept once after the loop instead, for children that
had sent their output elsewhere. It is never signalled twice: after the reaping,
a group with no member left has a number that may be given out again, the window
the kill path already accepts. The status does not count this as a kill: the
command ended by itself. A port that runs processes itself may instead wait for
the pipes, kill at its timeout, and also find processes that left the group by a
token in their environment. The workspace reaches the group only, so a port over
it finds no such leaked processes.

Scratch directories are named `exec-<pid>-<random>` after the executor process
that made them. That process removes each one when its command ends, but a
process that dies first leaves its directories behind. So the first scratch
directory a workspace makes clears those whose process is no longer alive. Age
is no guide, since a state directory a caller names can be shared by several
executors at once, and a live one's command may be running for hours. Liveness
is `os.kill(pid, 0)`, as for jobs: a recycled pid keeps a stale directory, and
never loses a live one. Only on POSIX.

## How it maps to Pi

Pi's `bash` tool merges the streams and kills the tree on abort or timeout. The
additions keep that default and add, behind the same `Workspace` seam, what a
caller other than the model needs. The agent harness is untouched: this is the
executor layer.

## How to test

```sh
uv run pytest -q tests/test_exec_workspace_conformance.py -k "unset or stderr or contained or scratch or both_sinks or children"
uv run pytest -q tests/test_extension_workspace_exec.py
```

The conformance cases run against the local workspace, the same served over both
kinds of connection, and the `local_process` daemon. The fake answers the
`unset` and stderr cases from its script (`FakeExecResult.stderr`) and skips the
ones about real processes.
