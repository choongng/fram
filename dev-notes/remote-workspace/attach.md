# Attaching to an executor the host did not start

The other half of step 4 of the remote-workspace plan
(`dev-notes/design/remote-workspace.md`, section 8, and RW8). A remote
workspace's `tau-exec` runs in a sandbox the host never forks: the host reaches
it over a link a bridge carries. Until now the launcher could only make a socket
pair and start the daemon itself.

## What was added

- **`tau_exec.launcher.attach(open_executor, options, ...)`** opens a workspace
  in an executor reached another way and returns the same
  `LocalProcessWorkspace` a launched daemon gives. `open_executor` returns a
  `Link` and an `ExecutorPeer`; it is called again whenever the executor is
  found to have ended, exactly as a dead daemon is started again, under the same
  restart limit. Anything it raises is a `LaunchError`, and on a relaunch counts
  against that limit, so an unreachable executor cannot loop.
- **`ExecutorPeer`**, the launcher's view of the executor: its name, its pid if
  it is a process of the host's, whether it is known to have ended, how it
  ended, and how to stop it. The daemon process (`_Daemon`) is one; the remote
  placement's will stand for an allocation. `stop` may be called more than once,
  and what it raises is logged, so a peer that cannot be stopped never hides why
  a start failed.
- **`vouched=` and `connection_options=`** pass the host's word on the workspace
  (see [hostile-executor](hostile-executor.md)) and the wire caps for a peer
  that is not trusted.
- `WorkspaceRestart.pid` and the `workspace_restarted` event's `pid` may be
  null: an attached executor has no pid on this host.

## How it maps to Pi

Pi has no executor process. This keeps Tau's split (the harness talks to an
executor through the wire, whoever started it), so the remote placement adds a
way to reach an executor and nothing to the agent loop.

## Testing

`tests/test_exec_attach.py` serves `tau_exec.daemon`'s acceptor in-process over
socket pairs, with a test peer the test ends when it likes: a call cut off by
the executor's end, an executor known to have ended, one that never answers, one
that cannot be reached again, and a peer whose `stop` raises.

```bash
uv run pytest tests/test_exec_attach.py
```

## Still open

- A dropped connection counts as the executor's end, and `stop` is then called:
  nothing resumes a link yet (RW8, step 6).
- The session records any `LocalProcessWorkspace` it owns as `local_process`
  placement, which it would remake by launching a daemon. The `nomad` placement
  (step 9) records its own.
