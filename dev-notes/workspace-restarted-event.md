# The `workspace_restarted` event

## What was added

- `LocalProcessWorkspace.add_restart_listener(listener)` in `tau_exec.launcher`.
  After each daemon it starts in place of a dead one, it calls every listener
  with a `WorkspaceRestart`: `ended` (how the old daemon ended, as
  `describe_exit` says it), `pid` (the new daemon's, or None for an executor
  attached rather than started), `restarts` (the count, this one included) and
  `reload_problems` (what the extension generations could not load again, which
  before was only logged). It returns a function that removes the listener. A
  listener that raises is logged and does not fail the call.
- `WorkspaceRestartedEvent` in `tau_coding.events`, a member of
  `SessionOwnEvent` beside `PromptCacheMissEvent`, with the same four fields and
  a `status_text`. `workspace_restarted` is in `AGENT_EVENT_TYPES`, so an
  extension subscribes with `api.on("workspace_restarted", handler)`.
- `CodingSession` listens to its workspace when it is a `LocalProcessWorkspace`.
  On a restart it shows `status_text` as a warning through the UI bridge, which
  the TUI shows as a notice and print mode writes to stderr, and it dispatches
  the event to the extensions.

## Why

A daemon that dies takes with it whatever it held for the session: commands,
watches, jobs not persisted, and an extension's own state in it (a persisted job
is reclaimed by the new daemon). The tool call that found it dead fails or goes
on in the new one, and until now nothing told the user or the extensions that it
had happened. An extension that keeps state tied to the daemon needs to know,
for example to drop a snapshot taken in the old daemon or to read the
repository's HEAD again. The user needs to know too, so the TUI announces it.

## How it works

The restart runs in `LocalProcessWorkspace._live`, under `_restart_lock`, in
whatever task made the call that found the daemon dead. That task may be a tool
call, or a call an extension's thread handed to the loop with
`asyncio.run_coroutine_threadsafe`. Listeners are plain functions, called there
once the new daemon is current and its extensions have been loaded again, so
they must return at once. They are called in a `finally`: a call cancelled while
the extensions reload still has its restart told, with the problems found before
the cancel, and the cancel goes on.

The session's listener shows the notice, which is synchronous, and schedules
`ExtensionRuntime.emit_event(event)` as a task on the running loop with
`create_task`. It does not await it: a handler that waited for the call that
triggered the restart, or made a call that needed the lock, would otherwise
deadlock, and the call would wait on extension code it never asked for. The
handlers start when that call first waits, and run alongside it from then on, so
a handler cannot assume the call has returned.

The session keeps the tasks, and waits for them before each `session_shutdown`
of a runtime: at close (after it has stopped listening), at a reload, and before
a `/new` or `/resume` adopts a replacement. A restart reported just before
reaches the outgoing extensions before they shut down. That wait has no time
limit, as `session_shutdown` handlers have none. On adoption the replacement's
listener is removed and the session listens to the workspace it adopted instead.

Remote workspaces, over RPC, never start a daemon again: a daemon gone there is
a disconnect. They send nothing, and no event stands for a disconnect.

The notice reaches frontends through the UI bridge rather than a run's event
stream, since a restart can happen outside a run (a `!` command, for one) and
the bridge is how the session already reports such things, as it does a request
waiting for a provider slot.

## How it maps to Pi

Pi has no executor daemon, so it has no such event. The event follows Pi's other
session events: a typed payload with a `type`, dispatched to extension handlers
that subscribe by name.

## How to test it

```bash
uv run pytest tests/test_exec_launcher.py -k "restart or listener or reload or generation"
uv run pytest tests/test_session_in_both_placements.py -k "restart or closed or new_session"
uv run pytest tests/test_extensions.py -k workspace_restarted
```

The session tests kill the daemon and have an extension's handler wait until the
call that restarted it has returned, once from the loop and once from a worker
thread. Were the event awaited under the lock, both would time out. Others hold
a handler until after the session closes, reloads or starts a new session, and
check it finished before `session_shutdown`.
