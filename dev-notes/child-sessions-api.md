# Child sessions: a public API for an extension's workers

## What was added

`LoopAPI` has two methods for an extension to run a worker session of its own:

- `await tau.start_child(spec)` loads a new `CodingSession` from a `ChildSpec`
  and starts its run;
- `await tau.resume_child(child_id, prompt)` loads a child again from its
  session file and runs it on a new prompt.

Both return a `ChildHandle`. The code is in `tau_coding/child_sessions.py`.
`LoopAPI` hands the call to `ExtensionRuntime`, then to `CodingSession`, then to
`ChildSessions`. `session.py` has only the wiring: the registry, two delegating
methods, the shutdown hook, and the per-session settings described below.

### `ChildSpec`

A frozen dataclass of plain data:

| Field | Meaning |
|---|---|
| `prompt` | the first user message |
| `append_system_prompt` | appended to the child's system prompt |
| `provider`, `model`, `thinking` | default to the parent's |
| `max_turns` | the turn budget, ending with a report turn |
| `allowed_tool_names` | filters the child's final tool list |
| `cwd` | a workspace of the child's own over that directory |
| `fork` | `"worktree"`: a git worktree of the parent's workspace |
| `data` | a JSON object, read as `tau.launch_data` |
| `tool_env` | tool env added over what the child inherits |
| `bash_timeout` | default seconds for a `bash` call naming none |
| `reasoning_guard` | `"on"`, `"off"` or a budget in characters |
| `session_start` | send `session_start("child")` to the child's extensions |

Without `cwd` or `fork`, the child acts on the parent's workspace through the
parent's executor. The two exclude each other. `__post_init__` refuses anything
that is not plain data: `data` that does not survive `json.dumps`, a `tool_env`
that is not strings to strings, a guard setting that does not parse.

### `ChildHandle`

- `id`: the child's session id, which is also what `resume_child` takes.
- `events`: the child's events in order, as an async iterator that ends when the
  run ends. They are what `CodingSession.prompt` yields, all pydantic wire
  models. They are kept in a buffer of `CHILD_EVENT_BUFFER` (1000) events from
  the start of the run, so a reader that starts late misses nothing. When the
  buffer is full the oldest event is dropped and counted in `dropped_events`.
  The child never waits for a reader, and an unread buffer cannot grow past the
  limit. There is one stream: an event one iteration takes, another does not
  see.
- `steer(text)`: queues a steering message through `queue_steering_message`. It
  returns False once the run has ended.
- `cancel()`: cooperative. The child stops at its next turn or tool boundary,
  and its result is `"aborted"`. A tool running in the executor has its cancel
  signal set. `bash` kills its command, and a tool that does not answer within
  `tool_proxy.CANCEL_GRACE_SECONDS` is abandoned. `write` and `edit` are left to
  finish.
- `wait()`: returns a `ChildResult`, with the final assistant text, the stop
  reason, the usage summed over the run, the session path, an error string, and
  for a worktree child the ref its changes were saved on, and the
  `dropped_events` count. Cancelling the caller of `wait` does not cancel the
  child, and closing the parent never makes `wait` raise `CancelledError`.

### What a child's extensions can know

The child loads the extensions its parent loads. They are told what they need
through `ChildLaunch`, which `CodingSessionConfig.child_launch` carries to the
child's `ExtensionRuntime`. It is there when `setup_loop` runs, before the
session is bound:

- `tau.launch_data` is a fresh copy of `ChildSpec.data`, or None in a session
  that is not a child. It is one free-form object for all the child's
  extensions. By convention an extension keeps its part under its own name.
- `tau.context.parent_session_id` is the parent's session id.
- Tool env is layered. The child inherits the parent's `set_tool_env` values as
  they were when it loaded. What the child's own extensions set goes over them,
  and `ChildSpec.tool_env` goes over both.
- `bash_timeout` and `reasoning_guard` used to come only from the process env
  (`TAU_BASH_TIMEOUT_SECONDS`, `TAU_REASONING_GUARD`). They are now settings
  each session has: `CodingSessionConfig.bash_timeout` (new) and
  `reasoning_guard` (existing). A child that names neither takes its parent's.
  The executor is shared, so the timeout is not set there. The session's `bash`
  proxy adds it to a call that names none. The proxy's description and its
  `timeout` parameter are reworded to name it
  (`tau_exec.bash_tool.restate_default_timeout`).
- With `session_start=True`, the child's extensions get `session_start` with the
  new reason `"child"` before the run begins, each time the child is started or
  resumed. Without it they get none, as a child built by hand gets none today.
- `current_child_load()`, from `tau_coding.extensions`, returns a
  `ChildLoad(parent_session_id, child_id)` while the running task is the one
  that loads that child, and None anywhere else. `start_child` and
  `resume_child` load each child in a task of its own, which ends with the load,
  and the child's `setup_loop` runs in it. So an extension that binds a context
  variable there, from `setup_loop`, reaches what the load starts and nothing
  after it. A task the load task starts gets None, as does a session an
  extension builds itself with `CodingSession.load`. The load task's name is
  private and may change, so do not match it.
- A child saves no provider settings. It loads with
  `CodingSessionConfig(persist_provider_settings=False)`, because the settings
  it runs with are its parent's merged with model catalogs the parent found
  while it ran. Saved from the child, and with no settings file yet, those
  runtime-only models would be written to the home's `providers.json`. A model
  or thinking choice in the child lasts for its own run.

### Storage

The child's session is a JSONL file, written through `jsonl_session_storage`, as
a top-level session file is. The path is
`<project session dir>/children/<id>.jsonl`, where the id is a `uuid4` hex, as a
top-level session id is. The parent records each child as a `tau:child` custom
entry. The entry holds the id, the path and everything resume needs: provider,
model, settings, `data`, and `tool_env`. The parent's inherited tool env is not
recorded; resume takes it from the parent again. `resume_child` finds the latest
entry for the id, loads the child from its file (the history replays), and runs
the new prompt. It raises `FileNotFoundError` when that file is gone, rather
than starting an empty conversation under the old id.

One id runs once at a time. `start_child` and `resume_child` reserve the id
before their first `await`, and keep it reserved while the child loads and while
it runs. A second `resume_child` of the same id in that time raises
`RuntimeError`, so two resumes gathered together cannot fork the transcript.

### Lifecycle

Children do not outlive their parent. `ChildSessions.aclose()` runs right after
`_drain_restart_emits()` at the three places the parent shuts down: `aclose`,
`/reload`, and adopting a replacement (`/new`, `/resume`). Its steps:

1. It marks the registry closed. From then on `start_child` and `resume_child`
   raise `RuntimeError`, so a `session_shutdown` handler cannot start a child
   that would outlive the parent.
2. It cancels each child still loading. Each load runs as a task of its own, and
   its cleanup closes the child's provider and discards its fork. The caller of
   `start_child` gets `RuntimeError`.
3. It cancels every running child, and waits up to `CHILD_CLOSE_GRACE_SECONDS`
   (10 s) for each to stop by itself.
4. Past the grace it cancels the child's run, but not the child's close. A
   child's run is a task inside the child's task. Closing the child's session,
   then concluding its fork, or discarding it if concluding fails, follows in a
   `finally`. So a waiter gets a `ChildResult`, and the fork is ended even when
   the close raises. The parent waits `CHILD_HARD_CANCEL_SECONDS` (10 s) more,
   then logs and goes on without a child that still has not closed.

All this happens before `session_shutdown` is sent. `/reload` and adopting a
replacement reopen the registry after `session_shutdown`, because the session
goes on. On `/reload`, the handles of cancelled children keep their results, the
old `tau` is retired, and the reloaded extensions can resume any of them by id.

On `/new` and `/resume`, the `session_start` handlers run in the replacement
session, which the parent adopts and then drops. The replacement borrows the
parent's registry while they run (`ChildSessions.rebind`), so a child a handler
starts is the parent's, and closes with it. If a handler fails, the children it
started are closed and the parent stays where it was. The parent's own children
are closed either way: they close before `session_shutdown`, which comes before
the replacement's `session_start`, so a failed `/new` or `/resume` does not
bring them back. Resume them by id.

Several children can run at once, each with its own task and session. A child
whose run raises ends with stop reason `"error"` and the exception's text, and
the parent goes on.

## Why it exists

A worker should be able to run outside the parent's process later, as
[disaggregation](design/disaggregation.md) plans for tools and the loop. Four
things make that possible:

- a worker's scope, role and task are data passed to it;
- the parent sees it only through its events and its final report;
- the parent controls it only by cancel, steer and resume by id;
- its session is a durable file.

Children run in this process for now, and a crash may take the process down, but
nothing that crosses the API is a live object or a callback. `ChildSpec`,
`ChildResult` and the events all serialise, and a `ChildHandle` is a hold on a
run, not on the session. A process boundary could be put behind the same
methods.

tau-subagents builds its children by hand on the seam in
`child-session-seam.md`. This API reuses that seam (`CodingSession.load`,
`allowed_tool_names`, `max_turns`, `trust_override`, `jsonl_session_storage`)
instead of adding a second way to make a session. tau-subagents is unchanged: a
session built without `child_launch` inherits no tool env and has no launch
data.

## How it maps to Pi

Pi's core has no child sessions either: in Pi, subagents are an extension.
tau-subagents is a port of `tintinweb/pi-subagents`. Its `agent`,
`steer_subagent` and `stop_subagent` tools are the start, steer and cancel this
API offers. tau-subagents builds and holds the session itself. Here an extension
gets a handle that carries only plain data, and a session file to come back to.
As in Pi, `AgentHarness` is unchanged, and all of this lives in `tau_coding`,
the coding-agent layer.

## How to use it

```python
from tau_coding.extensions import ChildSpec


async def review(tau, path: str) -> str:
    handle = await tau.start_child(
        ChildSpec(
            prompt=f"Review {path} and report problems.",
            allowed_tool_names=frozenset({"read", "bash"}),
            max_turns=8,
            data={"review": {"path": path}},
        )
    )
    async for event in handle.events:
        ...  # show progress, if anyone is watching
    result = await handle.wait()
    return f"{result.final_text}\n(child {handle.id}, {result.stop_reason})"
```

To test it, `tests/test_child_sessions.py` runs children on a scripted dynamic
provider over a `FakeWorkspace`. A test extension hands the parent's `tau` out
through the event bus.

## Limits

- A worktree-fork child cannot be resumed. Its worktree is concluded when the
  run ends, with the changes saved on a ref (`ChildResult.fork_ref`), and then
  removed. `resume_child` raises `ValueError` for it.
- Child files are found only through the parent's `tau:child` entries.
  `SessionManager` does not index them, so `/resume` does not list them, and a
  child whose parent's file is lost cannot be found by id.
- `resume_child` reads only the `tau:child` entries on the parent's current
  branch. A child started on a branch the parent has since left is not found
  there, and resuming it raises `ValueError`. Its file is still on disk.
- `ChildSpec.data` and `tool_env` are recorded in the parent's session file. Do
  not put secrets in them.
- A child that does not close within both waits is left running when the parent
  goes on. That happens only if its close hangs, or a hook swallows the cancel.
- An explicit `thinking` the model does not offer makes the child fail to load.
  An inherited level is moved to one the model offers.
- Children are in-process: a child that crashes the interpreter takes the parent
  with it.
