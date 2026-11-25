---
title: "Phase 34: extension dialogs over RPC, and `tau serve`"
---

Phase 34 is Track A of the disaggregation design ([design
doc](../design/disaggregation.md), sections 11 and 12): the frontend cut. It has
four steps, A1 to A4. Where a step was built differently from the design,
section 11.8 of the design doc says so.

## A1: the extension UI subprotocol

### What was added

```text
tau_coding/rpc_ui.py   RpcUiBridge: dialogs as request and response records
tau_coding/rpc.py      installs it; reads dialog answers ahead of the queue
```

An RPC session used a `StderrUiBridge`, so an extension's `select`, `confirm`
and `input` returned their cancel defaults and `notify` went to stderr. It now
installs an `RpcUiBridge`. A dialog becomes an `extension_ui_request` record
with a fresh `id` and waits; the client's `extension_ui_response` with that `id`
resolves it. `notify` is a request nobody answers. `has_ui` is `True`.

### Why it exists

Track A ends with several clients attached to one loop, of which one drives.
"Who answers a dialog" is part of "who drives", so the dialogs had to be
protocol records before roles could be given out (design section 11.4).

### How it maps to Pi's design

The records are those of Pi's RPC mode: `extension_ui_request` with `method`,
`title`, `options`, `message`, `placeholder` and a `timeout` in milliseconds;
`extension_ui_response` with `value`, `confirmed` or `cancelled`. Pi's protocol
is not vendored in this repository, so the field names were taken from Pi's
published RPC documentation. Pi also sends `editor`, `setStatus`, `setWidget`,
`setTitle` and `set_editor_text`. Tau's loop-side UI (`LoopUi`) has no call that
would produce them, so they are not implemented.

### One thing the code forced

`RpcServer.run` read a line, dispatched it, and read the next. A dialog raised
while a command is being dispatched (an `input` hook that asks before a turn
starts, a hook that runs during `compact`) would then wait for an answer that
sits unread behind the command that is waiting. Reading and dispatching are now
two tasks. The reader queues commands, which are still dispatched one at a time
and in order, and hands a dialog answer to the bridge directly.

### How to test or use it

`tests/test_rpc_ui.py` covers the bridge alone. In `tests/test_rpc.py`,
`test_rpc_client_answers_an_extension_confirm` is the design's test for this
step: an extension asks from an `input` hook, the client answers, the turn runs.
The wire format is in the [RPC
reference](../../website/content/reference/rpc.md).

## A2: a core, a connection, and numbered events

### What was added

```text
RpcCore        one per session: dispatch, prompt tasks, held prompts, the ring
RpcConnection  one per client: reads lines, dispatches them one at a time
RpcClient      the core's view of a connection: where its records go
RpcServer      --mode rpc: a core with one connection on stdin and stdout
```

`RpcCore.publish` gives each event the next `seq`, starting at 1, and keeps the
latest 4096 encoded events in a ring (`events_after`). A response takes no
number: it carries the `seq` of the last event before it.

### Why it exists

A session that outlives a connection needs somewhere to live that is not a
connection. The numbers are what lets a client that was away say how far it got.

### How to test or use it

`tests/test_rpc_core.py`: the numbers are contiguous across a turn, a stdio
client sees none, the ring holds the latest and forgets the rest. The tests in
`tests/test_rpc.py` did not change in this step.

## A3: `tau serve`

### What was added

```text
tau_coding/rpc_serve.py   the socket, who may connect, the server's lifetime
tau_coding/rpc.py         attach: snapshot and replay; transcript_reset
tau_coding/cli.py         tau serve [--socket] [--token-file] [--linger]
```

`serve_session` binds a Unix socket, runs an `RpcCore`, and gives each accepted
connection an `RpcConnection` with numbered records. `run_serve` is the same
with a `serve_ready` line on stdout and SIGINT, SIGTERM and SIGHUP handled. The
wire format and the rules for a client are in the [RPC
reference](../../website/content/reference/rpc.md).

Stopping has a bound. A run is cancelled cooperatively, and ends at the next
event its provider sends. A provider stalled between two chunks sends none, so
`RpcCore.running` gives the run `RUN_STOP_GRACE_SECONDS` (two seconds) and then
cancels its task. The socket is removed and the listener closed at the start of
shutdown, before the connections are drained, so a client that connects while
the server stops is refused at once instead of waiting on a server that will not
answer.

### Security

- The socket is `0600` in a `0700` directory that Tau owns. A directory that is
  a symlink or belongs to someone else is refused.
- The peer's uid comes from the kernel (`peer_uid`: `SO_PEERCRED`, or
  `LOCAL_PEERCRED`). Another user's connection, or one whose uid cannot be had,
  is closed before anything is read from it.
- `--token-file` writes a token of 256 random bits. The file is made with
  `mkstemp`, which creates it `0600`, and moved into place with `os.replace`, so
  there is no moment at which it exists with a looser mode or half its content.
  The comparison is `hmac.compare_digest`. A connection gets nothing, not even
  events, until its first command has carried the token.
- There is no TCP listener, and a test reads the module's syntax tree to keep it
  so.
- A client that does not read is cut off when its queue is full. The queue is
  bounded by count (twice the ring size, and 1024 more) and by characters
  (`_MAX_QUEUED_CHARS`, twice `MAX_EVENT_RING_CHARS`). The count alone did not
  bound memory, since each `message_update` carries the partial message twice.
- With `--socket` or `--token-file` the parent directory must be the user's and
  writable by nobody else (`require_private_parent`). `/tmp` is refused. A
  group-writable directory passes only if the group is the user's private one:
  the process's group, named as the user, with no members listed.
- One server per socket path: `_Claim` holds an `flock` on `<socket>.lock`. A
  second server is refused before it writes a token or binds. At the end the
  socket and the token file are removed only if they are still this server's.
- No input ends the server. `parse_command` returns an error for whatever
  Python's parser raises (`RecursionError` on deep nesting, `ValueError` on a
  number with thousands of digits), also before the token check. Output is
  encoded as strict JSON and valid UTF-8. An exception in a connection is logged
  and ends that connection only. An `id` that is an array or an object is
  refused, so nothing nested is ever echoed. Whatever a run raises becomes an
  `rpc_error` event, and the server and its clients carry on.
- The ring is bounded by size as well as by count (`MAX_EVENT_RING_CHARS`), and
  each client may have at most 64 commands waiting.

### The snapshot does not come from `session.messages`

During a run, `session.messages` already holds the user message before
`message_end` for it is published, and does not yet hold an assistant message
whose `message_end` has been. A snapshot built from it could not be continued
with events: a message would come twice, or not at all. The core keeps its own
copy during a run, made of the messages before the run and the `message` of each
`message_end` it has published. That is by construction what a client that never
left holds.

### One thing anyio forced

anyio's asyncio backend waits on a socket with a future that the event loop's
reader (or writer) callback completes. Cancelling the waiting task cancels the
future, and the callback is removed only a turn of the loop later. If the socket
becomes ready in between, the callback sets the result of a cancelled future and
raises `InvalidStateError`, which the loop logs as an error. Nothing is lost,
but the server does not do it. To end a connection, or to bring a time limit to
bear on one, it shuts the socket down: the reader sees the end of its input, a
pending send fails, and the connection ends the ordinary way. That is how
`close_all` ends every connection at stop, how a client that has not
authenticated in `_AUTH_TIMEOUT_SECONDS` is dropped, and how one that has not
read what was left for it within `_DRAIN_TIMEOUT_SECONDS` is dropped.

Three cancellations remain, and none of them reaches a task waiting on a
client's socket in the ordinary course. Stopping cancels the accept loop, which
waits on the listening socket: a client that connects at that very moment can
cost one logged error. After `close_all` the server cancels what is left of the
connections, whose sockets are shut by then, so their readers have ended and
their writers' sends fail: what is cancelled is a command still running. An
exception inside a connection cancels the rest of that connection on its way
out.

### How to test or use it

`tests/test_rpc_serve.py` has the security tests and the step's exit test,
`test_a_client_that_drops_in_a_turn_and_attaches_again_converges`. A turn with a
tool call has nine provider events. For each of them the client leaves when its
prompt is accepted, the provider is held just before that event, the client
attaches again, with its `seq` and without, and its transcript at the end is
compared with the session's. `tests/test_rpc_attach.py` covers `attach` on the
core alone.

```bash
tau serve --token-file ~/.tau/serve/token &
# {"type":"serve_ready","socket":"...","wireSocket":"...","tokenFile":"...","sessionId":"...","pid":...}
```

## A4: several clients

### What was added

```text
tau_coding/rpc.py      client ids, the controller, control, control_changed
tau_coding/rpc_ui.py   on_resolved: tells the core when a dialog is done
tau_coding/cli.py      tau serve --detached-dialogs wait|cancel
```

Each `RpcClient` has an id (`c1`, `c2`, ...). The core holds at most one of them
as the controller. `RpcCore.handle` refuses a command from any other client
unless it is in `OBSERVER_COMMANDS`, before it looks at what the command is.
`control` takes the role or gives it up, and `_set_controller` is the one place
where the role changes hands and the `control_changed` event is sent.

### Why it exists

A session behind a socket will have more than one client: a person watching what
an orchestrator drives, a chat bridge beside a terminal. One rule answers who
may change it, and the answer is visible (design section 11.4).

### Dialogs

Only the controller's answer is taken. `detached_dialogs` on the core says what
a dialog does when there is no controller to read an answer from: `cancel`
resolves it as a headless run does, `wait` leaves it open. `RpcServer` uses
`cancel`, which is what `--mode rpc` did when stdin closed. `tau serve` uses
`wait` unless told otherwise.

A client whose input has ended stays connected until the commands it sent are
done. A `prompt` whose input hook asks a question is such a command, so the
client that asked for the turn and left would still be "the controller" while
the question is open. It therefore gives up the role when its input ends
(`control_changed` with the reason `input_ended`), and the next client to
connect becomes the controller. What it had sent is still carried out
(`RpcCore._leaving`). A controller the server cut off goes the same way, with
the reason `disconnect`: once `_SocketLines` has dropped a client its
`read_line` raises `ClientDropped` instead of returning None, so the reader can
tell the two ends of input apart.

Commands are carried out one at a time per connection, not across them, so two
connections can each have a `prompt` waiting to start, both in their input hook.
At most one gets the run. The core's transcript (see A3) is taken once, before
either, and the one that is refused leaves it alone: it is cleared only when no
prompt is starting and none is running (`RpcCore._prompts_starting`).

`abort` cancels waiting dialogs. The connection's reader tells the core of an
`abort` when it reads it (`abort_requested`), because the dispatcher may be
inside the very `prompt` whose dialog is to be broken.

### How to test or use it

`tests/test_rpc_roles.py` covers roles, `control` and dialogs on the core.
`test_two_clients_one_forbidden_command_one_take_over` in
`tests/test_rpc_serve.py` is the design's test for this step, over the socket
and in the middle of a turn.

## Breaking changes for the next release

- **RPC mode sends extension dialogs to the client.** `ui.select`, `ui.confirm`
  and `ui.input` returned their cancel defaults at once in `--mode rpc`. They
  now write an `extension_ui_request` and wait for an `extension_ui_response`. A
  client that does not answer holds the extension until the dialog's timeout,
  and without a timeout until stdin closes.
- **`ui.notify` in RPC mode moved from stderr to stdout**, as an
  `extension_ui_request` with `"method": "notify"`. A client that treats an
  unknown record type as an error must learn this one.
- **RPC commands must be strict JSON.** A line that holds `NaN` or `Infinity`
  was parsed, and now fails with a `parse` response. An `id` that was echoed as
  invalid JSON or invalid UTF-8 (a float that is not finite, half a surrogate
  pair) is echoed as `null` or with `?` in its place. An `id` that is an array
  or an object was echoed, and now fails the command with a `parse` response.
- **`ui.has_ui` is `True` in RPC mode.** An extension that asked only when there
  was a UI now asks.
- **`tau serve` is a command.** `tau serve`, and `tau serve --anything`, no
  longer start a session with that text as the prompt. `tau serve the files`
  still does.
- **`attach` and `control` are RPC commands.** They used to fail with
  `Unknown command`.
- No public Python name was removed. `RpcServer(session, stdin=, stdout=)` and
  `run_rpc_session` are as they were; the attributes of `RpcServer` that began
  with an underscore moved to `RpcCore`.
