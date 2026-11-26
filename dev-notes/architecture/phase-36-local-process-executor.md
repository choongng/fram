---
title: "Phase 36: the workspace in a process of its own"
---

Phase 36 builds step P2a of the disaggregation design ([design
doc](../design/disaggregation.md), section 12): a `tau-exec` daemon that holds a
session's workspace and the executor over it, started by the session, and spoken
to over the wire of [phase 35](phase-35-the-wire.md). It is the first time the
loop and its tools are in different processes.

## Why it exists

Since phase 31 every tool acts on a `Workspace` and is run by an `Executor`, and
phase 35 made both reachable over a connection. Nothing yet put them anywhere
but the loop's own process. This phase does, on the same machine, so that the
machinery the container and remote placements will need (a daemon, a launcher,
extension code running where the workspace is) is exercised by daily use before
anything harder depends on it. A bonus, measured below, is that work which holds
the GIL no longer stalls the loop, and with it the TUI.

## What was added

```text
tau_exec/daemon.py              tau-exec: serves a workspace, an executor,
                                and extension generations over the wire
tau_exec/launcher.py            launch_local_process, LocalProcessWorkspace,
                                ExecutorProcessGone, LaunchError
tau_exec/extension_host.py      ExtensionGeneration: setup_executor in the
                                daemon, a project's extensions found there
tau_exec/extension_discovery.py the rules that find extensions in a folder,
                                shared by the loop's loader and the daemon
tau_coding/workspace_placement.py  --workspace, WorkspaceDescriptor, the key
```

- **The daemon.** `tau-exec --fd N` serves one connection on an inherited socket
  and exits when it ends; `tau-exec --socket PATH` listens on a Unix socket made
  for this user alone, refusing a path where another daemon answers. SIGTERM
  closes its workspaces, ending their commands, before it exits. Its root,
  `Daemon.open(options)`, makes a `LocalWorkspace` where the loop says and a
  `LocalExecutor` over it with the built-in tools. Both distributions install it
  as a console script.
- **The launcher.** `launch_local_process` makes a socketpair, starts the daemon
  as this interpreter (`sys.executable -m tau_exec.daemon`) in a session of its
  own, shakes hands with the exact version match of phase 35, and returns a
  `LocalProcessWorkspace`: a `RemoteWorkspace` with the executor on its
  `executor` attribute. Closing it asks the daemon to stop what runs in the
  workspace, waits at most five seconds for that, closes the connection, and
  waits for the daemon to exit, killing it by its own PID if it does not. The
  daemon's log, `~/.tau/logs/tau-exec.log`, is made 0600 and moved aside to
  `tau-exec.log.1` at a launch once past 5 MB.
- **Placement.** `CodingSessionConfig.workspace_placement`, the `--workspace`
  option and the `workspacePlacement` setting choose `in_process` or
  `local_process`. The setting defaults to `local_process`;
  `CodingSessionConfig` keeps `in_process`, so a library caller or a test that
  builds a session directly gets the simple path. A session that cannot start
  the daemon runs the workspace in process and adds a `workspace` warning saying
  why.
- **Extensions.** An extension's `setup_executor` runs in the daemon, in a
  generation that a reload or the session's end lets go of. A built-in or
  installed extension is imported there by module; one from the user's folder or
  an explicit path is shipped as source. A project's extensions are found and
  imported by the daemon alone; the loop never reads them.
- **The session index** records each session's `WorkspaceDescriptor` (placement
  and root). The record's `cwd` is the session's label, which
  `CodingSession.workspace_label` and `ExtensionContext.workspace_label` give.
- **The token key.** A daemon signs the tokens of persisted jobs. Every daemon a
  session starts is given the same key, `~/.tau/tau-exec.key` (mode 0600, made
  once, atomically), so a job persisted under one Tau run is reclaimed under the
  next, as it is in process. A key file that is a symbolic link, that others can
  read, or that is the wrong length is not used; the run gets a key of its own
  and a `workspace` warning, which print and RPC modes write to stderr and the
  TUI shows at startup.

## When the daemon dies

The daemon never outlives the loop: it exits when its connection ends. The other
way round, the call in flight when the daemon goes raises `ExecutorProcessGone`,
whose message says how it ended (its exit status or signal) and where its log
is. The agent loop turns that into a tool error, so the turn ends normally and
the session goes on. That call is not made again, since it may have taken
effect.

The next call starts a new daemon. `LocalProcessWorkspace` holds one incarnation
(the daemon, its connection, the workspace and executor opened in it) and,
finding it dead, swaps in a fresh one under a lock. The workspace object the
session holds stays the same: its `stub`, which a tool call names, is read from
the current incarnation at each call. Each open extension generation replays the
`setup_executor` loads and project directories it had loaded, so extension tools
come back too. Persisted jobs outlive the daemon, and the new one reclaims them
with the shared token key.

The reason is a sandbox with a memory limit: there, and under the kernel's OOM
killer in ordinary development, losing the daemon is an expected event, and it
should cost one tool call, not the session. A daemon that keeps dying is let go:
after `RESTART_LIMIT` (3) restarts within `RESTART_WINDOW_SECONDS` (ten
minutes), every call says it is gone and why.

## Measurements

`uv run python scripts/bench_workspace_placement.py --rounds 20`, on a 16-core
Linux machine, with a session over a scratch folder. The large file is 100,000
lines, 5.1 MB. Times are milliseconds; "stall" is the longest the event loop
went without running a 1 ms ticker during the operation, which is the longest a
TUI sharing the loop would have frozen.

| operation | in process: median | stall | local process: median | stall |
| --- | ---: | ---: | ---: | ---: |
| `read` tool, one line | 0.20 | 0.16 | 0.47 | 0.34 |
| `workspace.stat` | 0.06 | 0.15 | 0.13 | 0.09 |
| `edit` tool, large file | 367 | 86 | 209 | 2.2 |
| `read` tool, large file | 311 | 317 | 316 | 1.0 |
| `read_file`, large file | 0.72 | 0.68 | 9.9 | 1.6 |

What it shows:

- A small call costs about 0.1 to 0.3 ms more across the socket, which no
  model-driven session will notice.
- The large `read` tool call takes as long either way, but in process it holds
  the event loop for all of it: about a third of a second frozen. In the daemon
  the loop stalls for a millisecond.
- The large edit is faster in the daemon, and stalls the loop for 2 ms instead
  of 86. The in-process edit shares its process with the ticker and the session;
  the daemon's does not.
- Moving 5 MB of bytes across costs about 9 ms of encoding and copying, against
  a thread-pool read in process. It does not stall the loop.

The design's expectation holds: fewer long stalls during large edits and reads,
a small fixed cost on every small call. Starting the daemon costs about 80 ms.
The `workspacePlacement` setting now defaults to `local_process`, which starts
the exit criterion below.

## How it maps to Pi

Pi has no executor process: its tools run in the agent's own Node process. This
is Tau's own step, towards running the tools somewhere other than the loop. The
separation Pi does have, between the agent harness and the coding session around
it, is unchanged: the daemon serves `tau_exec` interfaces only, and imports
neither `tau_agent` nor `tau_coding`.

## How to test or use it

```bash
tau                                        # the daemon, by default
tau --workspace in-process                 # one session without it
# or, in ~/.tau/settings.json: {"workspacePlacement": "in-process"}

uv run pytest tests/test_exec_daemon.py tests/test_exec_launcher.py
uv run pytest tests/test_session_placement.py tests/test_session_in_both_placements.py
uv run pytest tests/test_extension_executor_process.py
uv run pytest tests/test_exec_workspace_conformance.py -k process
uv run python scripts/bench_workspace_placement.py
```

The workspace conformance suite runs against a real daemon (the `process`
subject), and `test_session_in_both_placements.py` runs a session's tools,
turns, resources and extensions in both placements. It also kills the daemon
under a turn, checks that the next turn runs in its replacement, and that
extension tools are loaded there again, and soaks three long sessions, checking
that no child process or descriptor is left behind. The daemon's log is
`~/.tau/logs/tau-exec.log`.

## What is left

- The exit criterion: a week of daily use with `local_process` as the default,
  which began when the setting's default changed.
- Resuming a session uses the current placement, not the one it recorded.
- `CodingSessionConfig.cwd`, `SessionInfoEntry`, the TUI and the vendored
  subagents' child sessions still treat the label as a host path (10.1 row 31).
- A shipped extension is sent as source: a single-file extension gets its own
  file and nothing beside it, so one that opens a sibling file does not find it
  in the daemon (make it a package directory). Files of a package that are not
  regular files, or cannot be read, are left out, with a warning.
- An extension environment of its own, needed once the daemon runs where Tau's
  environment is not (14, item 2; P2b).
