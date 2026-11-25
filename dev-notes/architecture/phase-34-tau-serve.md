---
title: "Phase 34: extension dialogs over RPC, and `tau serve`"
---

Phase 34 is Track A of the disaggregation design ([design
doc](../design/disaggregation.md), sections 11 and 12): the frontend cut. It
has four steps, A1 to A4, and this note grows with them.

## A1: the extension UI subprotocol

### What was added

```text
tau_coding/rpc_ui.py   RpcUiBridge: dialogs as request and response records
tau_coding/rpc.py      installs it; reads dialog answers ahead of the queue
```

An RPC session used a `StderrUiBridge`, so an extension's `select`, `confirm`
and `input` returned their cancel defaults and `notify` went to stderr. It now
installs an `RpcUiBridge`. A dialog becomes an `extension_ui_request` record
with a fresh `id` and waits; the client's `extension_ui_response` with that
`id` resolves it. `notify` is a request nobody answers. `has_ui` is `True`.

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
step: an extension asks from an `input` hook, the client answers, the turn
runs. The wire format is in the [RPC reference](../../website/content/reference/rpc.md).
