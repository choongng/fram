---
title: "Phase 34: extension dialogs over RPC, and `tau serve`"
---

Phase 34 is Track A of the disaggregation design ([design
doc](../design/disaggregation.md), sections 11 and 12): the frontend cut. It has
four steps, A1 to A4, and this note grows with them.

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
with a `serve_ready` line on stdout and SIGINT and SIGTERM handled. The wire
format and the rules for a client are in the [RPC
reference](../../website/content/reference/rpc.md).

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
- A client that does not read is cut off when its queue is full.

### The snapshot does not come from `session.messages`

During a run, `session.messages` already holds the user message before
`message_end` for it is published, and does not yet hold an assistant message
whose `message_end` has been. A snapshot built from it could not be continued
with events: a message would come twice, or not at all. The core keeps its own
copy during a run, made of the messages before the run and the `message` of each
`message_end` it has published. That is by construction what a client that never
left holds.

### One thing anyio forced

Cancelling a task that waits to read from a Unix socket, at the moment the
socket becomes readable, raises `InvalidStateError` in an event-loop callback.
The server therefore never cancels a reader. It shuts the socket down, the
reader sees end of input, and the connection ends the ordinary way.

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
# {"type":"serve_ready","socket":"...","tokenFile":"...","sessionId":"...","pid":...}
```
