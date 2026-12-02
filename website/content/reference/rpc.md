---
title: RPC protocol
description: Control Tau as a subprocess with Pi-compatible JSONL commands and events.
---

Run Tau as a headless subprocess:

```bash
tau --mode rpc [--provider NAME] [--model MODEL] [--cwd PATH] [--session ID]
```

RPC mode reads one JSON object per LF-terminated line from stdin and writes responses and
session events as compact JSON lines to stdout. Diagnostics use stderr. Clients may include an
`id`; the corresponding response echoes it. Event records are asynchronous and do not normally
carry request IDs.

```json
{"id":"1","type":"prompt","message":"Inspect this project"}
{"id":"1","type":"response","command":"prompt","success":true}
{"type":"agent_start"}
```

The protocol supports Pi-compatible prompting (`prompt`, `steer`, `follow_up`, `abort`), state
and message inspection, complete Pi-shaped model references, model and thinking cycling,
auto-compaction control, direct shell commands, HTML export, new/resumed sessions, entry cursors,
session statistics and trees, forking, last-assistant lookup, session naming, and command
discovery. Unknown commands and invalid arguments return `success: false` without stopping the
process.

Auto-compaction control has two commands. `set_auto_compaction`
(`"enabled": true|false`) is Pi's on/off switch. `set_auto_compaction_threshold`
is a Tau extension that changes the threshold of a running session: its
`threshold` is a whole token count (`50000`), a percentage of the context window
as a string (`"80%"`), or `"off"`. Values below one token, above the context
window, or outside 1%-100% return `success: false` and leave the setting
unchanged. The next compaction decision uses the new value. `get_state` reports
the effective threshold as `autoCompactionThreshold` (`null` when
auto-compaction is off).

```json
{"id":"t","type":"set_auto_compaction_threshold","threshold":"80%"}
```

`set_reasoning_guard` is a Tau extension that switches the reasoning guard of a
running session. Its `value` is `"on"`, `"off"`, or a whole number of characters
for the per-turn budget. `"off"` also turns off the cut of tool-call arguments
that repeat, which only chat-completions providers have. The next provider
request uses the new value. The response and `get_state` report
`reasoningGuardEnabled` and `reasoningBudgetChars` (`null` when no budget
applies).

```json
{"id":"g","type":"set_reasoning_guard","value":20000}
```

`set_cache_keepalive` and `set_timed_compaction` are Tau extensions that switch
[keepalive and timed
compaction](/guides/context/#keeping-the-prompt-cache-over-an-idle) for the
running session. Each takes a boolean `enabled`. The response and `get_state`
report `cacheKeepaliveEnabled` and `timedCompactionEnabled`.

```json
{"id":"k","type":"set_cache_keepalive","enabled":true}
```

`steer` and `follow_up` queue a message with the run in progress. A run that is
ending, or was aborted, reads its queue no more. A message sent then is held and
gets a run of its own as soon as the current one has settled, with the usual
events. `abort` drops messages that are held this way.

Use `agent_settled`, not `agent_end`, to decide that a run is fully idle: retries, overflow
compaction, or queued continuations can follow `agent_end`.

## Extension dialogs

When an extension calls `ui.select`, `ui.confirm`, `ui.input` or `ui.editor`,
Tau writes an `extension_ui_request` record and the extension waits. The client
answers with an `extension_ui_response` that carries the same `id`. The records
are Pi's.

```json
{"type":"extension_ui_request","id":"9f2c","method":"select","title":"Allow?","options":["Allow","Block"],"timeout":10000}
{"type":"extension_ui_request","id":"41aa","method":"confirm","title":"Clear session?","message":"All messages will be lost.","confirmLabel":"Clear","destructive":true}
{"type":"extension_ui_request","id":"c07e","method":"input","title":"Branch name","placeholder":"feature/..."}
{"type":"extension_ui_request","id":"5d10","method":"editor","title":"Commit message","prefill":"fix: "}
```

```json
{"type":"extension_ui_response","id":"9f2c","value":"Allow"}
{"type":"extension_ui_response","id":"41aa","confirmed":true}
{"type":"extension_ui_response","id":"c07e","cancelled":true}
```

- `select`, `input` and `editor` take a string `value`; `confirm` takes
  `confirmed`. Any of them may be answered with `"cancelled": true`, which the
  extension sees as `None` (`False` for `confirm`).
- A `confirm` may carry `confirmLabel`, the name of its confirming button, and
  `"destructive": true` when confirming removes or overwrites something. Both
  are Tau's additions to Pi's record and are sent only when the extension set
  them. A client that shows them should start on Cancel for a destructive
  confirm; one that does not know them can ignore them.
- `timeout`, when present, is in milliseconds. When it passes, Tau resolves the
  dialog as cancelled on its own; the client should close what it was showing.
  An answer that arrives later is ignored.
- A response gets no `response` record of its own, and an `id` nobody is waiting
  for is ignored.
- A response that does not fit its dialog is refused: a `value` that is not a
  string, a `confirmed` that is not a boolean, or for `select` a `value` that is
  not one of the `options`. It gets a failed `response` with
  `"command": "extension_ui_response"` and the dialog's `id`, and the dialog
  stays open for a correct answer.
- A response is read at once, also while an earlier command is still being
  carried out. A `prompt` whose `input` hook asks a question does not block the
  answer.
- `abort` resolves waiting dialogs as cancelled. Like a response it takes effect
  when it is read, so it also ends a `prompt` that is held by its own dialog.
  Its `response` still comes in its turn.
- When stdin closes, waiting dialogs resolve as cancelled.
- At most 64 commands wait behind the one being carried out. Past that Tau stops
  reading until one is done, and then reads no dialog response and no `abort`
  either. Do not queue more commands than that behind one that may ask.

`ui.notify` arrives as a request with `"method": "notify"`, a `message` and a
`notifyType` of `info`, `warning` or `error`. It needs no answer. Before this,
RPC mode printed notifications on stderr.

Four more requests need no answer either. Each says what the client should show,
and each call of the extension is one record:

```json
{"type":"extension_ui_request","id":"a1","method":"setStatus","statusKey":"lint","statusText":"3 problems"}
{"type":"extension_ui_request","id":"a2","method":"setWidget","widgetKey":"todo","widgetLines":["one","two"],"widgetPlacement":"aboveEditor"}
{"type":"extension_ui_request","id":"a3","method":"setTitle","title":"review"}
{"type":"extension_ui_request","id":"a4","method":"set_editor_text","text":"/commit "}
```

- `setStatus` (`ui.set_status`) sets the status entry `statusKey`. A record with
  no `statusText` removes the entry.
- `setWidget` (`ui.set_widget`) shows lines of text beside the prompt editor,
  `aboveEditor` or `belowEditor`. A record with no `widgetLines` removes the
  widget `widgetKey`.
- `setTitle` (`ui.set_title`) names the client's window or terminal tab.
- `set_editor_text` (`ui.set_editor_text`) replaces the text of the client's
  prompt editor.

A client that attaches later is not sent the statuses, widgets and title that
were set before it attached, beyond what the replay of events holds.

## `tau serve`: a session behind a socket

```bash
tau [--provider NAME] [--model MODEL] [--cwd PATH] [--session ID] serve \
    [--socket PATH] [--token-file PATH] [--linger SECONDS] \
    [--detached-dialogs wait|cancel]
```

`tau serve` loads one session and listens on a Unix socket. Each connection
speaks the protocol above, so a client written for `--mode rpc` works against
the socket unchanged. The difference is the lifetime: the session belongs to the
server, not to a connection. Closing a connection cancels nothing. A turn in
progress runs on, and a client that connects later picks it up.

When the socket is ready, the server prints one line on stdout:

```json
{"type":"serve_ready","socket":"/home/me/.tau/serve/0a1b.sock","wireSocket":"/home/me/.tau/serve/0a1b.sock.wire","tokenFile":null,"sessionId":"0a1b","pid":4242}
```

`wireSocket` is a second socket beside the first, always `<socket>.wire`. It
does not speak this protocol. It is where `tau attach` connects the terminal UI
to the session; see [attaching the TUI](#attaching-the-tui). It has the same
mode and owner checks as the first socket, and is removed with it.

It stops at SIGINT, SIGTERM or SIGHUP, or with `--linger SECONDS` once that long
has passed with no client connected and no run in progress. The time counts from
the last client to connect or disconnect. Stopping removes the socket first, so
that a client connecting meanwhile is refused and not kept waiting, then closes
the connections, cancels a run in progress, closes the session, and removes the
token file. It removes each only if it is still the one this server made. A run
that has not ended two seconds after it was told to stop, because its provider
has stalled between two chunks, is cancelled outright.

One server listens on a socket path. It holds a lock on `<socket>.lock` for as
long as it lives, and a second `tau serve` on the same path fails with
`Another server is already listening on <path>` and touches neither the socket
nor the token file of the first.

### Who may connect

- The socket is a Unix socket with mode `0600`. By default it is
  `serve/<session-id>.sock` under the Tau home, in a directory that Tau creates
  with mode `0700`, or tightens to it. Tau refuses a `serve` directory that is a
  symlink or that belongs to another user.
- The server asks the kernel for the uid of each peer (`SO_PEERCRED` on Linux,
  `LOCAL_PEERCRED` on macOS and the BSDs) and drops a connection from any other
  user before it reads a byte from it. Where the platform cannot say who the
  peer is, the connection is dropped too.
- With `--token-file PATH`, the server writes a fresh random token to that file,
  which is created with mode `0600`, and the first command of every connection
  must carry it as `"token"`. A connection that does not is told so and closed,
  and is sent no event. The first command is carried out as usual, so it can be
  the `attach`.
- There is no TCP listener. For another machine, forward the socket with `ssh`
  (`ssh -L /local/path.sock:/remote/path.sock host`).
- With `--socket PATH` or `--token-file PATH` the directory is yours, and Tau
  does not change its mode. It must belong to you and be writable by nobody
  else, or the server refuses to start: whoever can write to the directory can
  replace the file in it. `/tmp/tau.sock` is therefore refused; make a directory
  of your own (`mktemp -d`) and put the socket there. A directory its group can
  write to is accepted only when that group is your own private one: it is the
  group you run as, it has your user name, and it lists no members. That is what
  a umask of `002` leaves on systems that give each user a group. Otherwise the
  error names the `chmod g-w` that makes the directory usable. A stale socket
  file at the path is replaced; a live one, or a file that is not a socket, is
  an error.
- Nothing a connection sends ends the server or another connection. A line that
  cannot be parsed gets a failed `response`, and a connection that fails in any
  other way is dropped alone.

A client that does not read is not allowed to hold the session up, nor the
server's memory. Each connection has a queue of outgoing records, bounded both
in records and in characters (twice what the event ring holds, room for a whole
replay), and one that overflows it is disconnected. It can connect again and
`attach`.

### Attaching the TUI

```bash
tau attach --socket PATH [--token-file PATH]
```

`tau attach` opens the terminal UI on the session a `tau serve` keeps. `PATH` is
the server's `socket`, as `serve_ready` reports it, and `--token-file` is its
`tokenFile` when it has one. The attaching process loads no provider, tool or
extension: prompts run in the server, and the transcript, the model and the
queue shown are the server's. Leaving the TUI ends the connection and nothing
else. The session, and a turn in progress, stay with the server.

- Attach with the same build of Tau as the server runs. Another build is refused
  when it connects.
- Dialogs, notifications, status entries, widgets and the title that the
  session's extensions set appear in the attached TUI, and one that attaches
  later is given the status entries, widgets and title in force. An extension's
  own renderers, Textual widgets and key bindings do not: they run only in a TUI
  started in the session's own process.
- Several TUIs may attach, beside JSONL clients. Commands that change the
  session (`/resume`, `/model`, `/compact` and the like) are carried out one at
  a time, whoever sent them. A dialog is shown by the TUI that attached last.
  One still waiting for its answer moves to a TUI that attaches, and a dialog
  raised while no TUI is attached is shown to the next one that is, when
  `--detached-dialogs` is `wait`.
- A TUI shows a turn as it streams only when it started that turn. A turn
  another client started appears when it ends.
- JSONL clients are not yet told of what a TUI starts. For a TUI's turn, `/new`,
  `/resume` or `/compact` they are sent no events and no `transcript_reset`, and
  `isStreaming` in `get_state` stays `false` during the turn. A `prompt` without
  `streamingBehavior` sent during a TUI's turn fails, as during any turn.
- If the server stops, the TUI leaves and `tau attach` exits with status 1 and a
  line on standard error. It exits the same way when it cannot connect.
- `/login`, `/login custom` and `/logout` keep the credential and the provider's
  settings in the server's Tau home, not in the attaching process's `TAU_HOME`.
  A subscription login opens its browser on the attaching machine, where the
  browser is, and sends the token it gets to the server to keep.

### `seq`

On a socket, every event carries a `seq`: a whole number that starts at 1 and
goes up by one with each event, with no gaps. A response carries the `seq` of
the last event sent before it and takes no number of its own. `--mode rpc` on
stdio does not send `seq`, so its records are exactly Pi's.

### `attach`

`attach` puts a client where the stream stands. Send it first on every
connection.

```json
{"id":"a","type":"attach"}
{"id":"a","type":"response","command":"attach","success":true,"seq":17,"data":{"mode":"snapshot","seq":17,"stream":"5d0c2e9a41b7f3aa","clientId":"c2","role":"observer","controller":"c1","state":{},"messages":[],"partialMessage":null,"pendingDialogs":[]}}
```

A snapshot holds everything at one `seq`:

| Field | Content |
| --- | --- |
| `seq` | The events that follow are numbered from `seq + 1` |
| `stream` | Names this server's numbering; send it back with `seq` |
| `clientId` | This connection's name, such as `c2` |
| `role` | `controller` or `observer` |
| `controller` | The `clientId` of the controller, or `null` |
| `state` | What `get_state` returns |
| `messages` | What `get_messages` returns: the messages of the current branch |
| `partialMessage` | The assistant message being streamed, as far as it has come, or `null` |
| `pendingDialogs` | The `extension_ui_request` records still waiting for an answer |

A client that was connected before sends the last `seq` it saw and the `stream`
it came from:

```json
{"id":"a","type":"attach","seq":17,"stream":"5d0c2e9a41b7f3aa"}
{"id":"a","type":"response","command":"attach","success":true,"seq":17,"data":{"mode":"replay","seq":17,"stream":"5d0c2e9a41b7f3aa","clientId":"c3","role":"controller","controller":"c3"}}
{"type":"message_update","seq":18}
```

While the server still holds the events after that `seq` (it keeps the latest
4096, or fewer when together they pass 64 million characters of JSON), it
answers with `"mode": "replay"` and sends them again, in order, and then the
live ones. If it no longer holds them, or the `stream` is another server's, it
answers with a snapshot. A client must therefore handle both answers to the same
command.

The rules for a client:

1. On a new connection, send `attach` and ignore every record until its
   response. Events sent before the response are covered by it.
2. On a snapshot, replace what you hold with it. On a replay, keep what you
   hold.
3. From then on, apply each event whose `seq` is one more than the last. Add the
   `message` of each `message_end` to the transcript. `message_start` and
   `message_update` carry the message being streamed, which replaces
   `partialMessage`.
4. On a `transcript_reset` event, send `attach` without a `seq`. The server
   sends it after `new_session`, `switch_session`, `fork` and a compaction
   (`"reason"` says which), because the messages were replaced and not added to.

A client that follows them holds the same transcript as the session, wherever in
a turn it dropped and came back. `transcript_reset` is not one of Pi's events
and is not sent on stdio.

### Several clients

Any number of clients may be connected. Each is sent every event. At most one is
the **controller**, and the others are **observers**.

- The first client to connect is the controller. So is one that connects while
  there is none. `attach` tells a client its `role`.
- An observer may send `attach`, `control`, and the commands that read:
  `get_state`, `get_messages`, `get_available_models`,
  `get_available_thinking_levels`, `get_session_stats`, `get_fork_messages`,
  `get_entries`, `get_tree`, `get_last_assistant_text` and `get_commands`. Any
  other command fails with
  `Only the controller may send <command>; this client is an observer`, and
  changes nothing.
- When the controller disconnects there is no controller. A client that is
  already connected is not promoted: it asks.
- A controller that closes its side of the connection has left, from that
  moment. The commands it had already sent are still carried out, and it is sent
  their responses if it still reads, but the role is free.

```json
{"id":"c","type":"control","action":"take"}
{"id":"c","type":"response","command":"control","success":true,"seq":41,"data":{"clientId":"c2","role":"controller","controller":"c2"}}
```

`control` with `"action": "take"` makes the sender the controller when there is
none. Against a controller that is there it fails, unless the command carries
`"force": true`. `"action": "release"` gives the role up, and fails for a client
that does not hold it. A turn in progress is not disturbed by either.

`control` is carried out when it is read, as a dialog response is, and not in
its turn behind the client's earlier commands. A client whose `prompt` is
waiting for a dialog can therefore take the role back and answer, and a dialog
response sent right behind a `take` is a controller's. The `response` to
`control` can come before the responses to commands sent ahead of it.

Every change is announced to all clients:

```json
{"type":"control_changed","controller":"c2","previous":"c1","reason":"take","seq":41}
```

`reason` is `connect`, `take`, `release`, `input_ended` or `disconnect`, and
`controller` is `null` after the last three. `input_ended` is the usual way for
a controller to go: it closed its connection. `disconnect` is for one the server
dropped: it let too much pile up unread, or the server is stopping. A take that
was forced from a controller that was there carries `"forced": true`; the field
is absent otherwise. A client that connects and becomes the controller is not
sent the event about itself; it reads its role from `attach`.

### Dialogs with several clients

Every client is sent each `extension_ui_request`, and only the controller's
`extension_ui_response` is taken. Another client's gets a failed `response` with
`"command": "extension_ui_response"` and the dialog's `id`. When a dialog
resolves, by an answer, a cancellation or its timeout, all clients are sent

```json
{"type":"extension_ui_resolved","id":"9f2c","seq":44}
```

and should close what they were showing.

That is so while no TUI is attached. Under `tau serve`, a dialog is put to the
TUI that attached last and is not sent to the clients of this protocol, though
notifications, status entries, widgets and the title still are. A dialog comes
back here if that TUI leaves, or its connection is lost, before it answers. See
[attaching the TUI](#attaching-the-tui).

What happens to a dialog while no controller is there to answer is set by
`--detached-dialogs`:

- `wait`, the default: the dialog stays open. It is in `pendingDialogs` of the
  next snapshot, and whoever is the controller then may answer it. A dialog with
  a timeout still ends at its timeout. A dialog without one holds its turn, and
  the server, until somebody answers.
- `cancel`: the dialog resolves at once as cancelled, which is what a headless
  run does, and what `--mode rpc` does when stdin closes.

`control_changed` and `extension_ui_resolved` are not Pi's events, and are not
sent on stdio.

## Framing

Split records only on LF (`\n`). A trailing CR is accepted for CRLF input. Unicode line
separators such as U+2028 and U+2029 are ordinary characters inside JSON strings. Records are
limited to 16 MiB.

A command must be JSON to the letter. `NaN` and `Infinity` are not, and a line
that holds one fails with a `parse` response, as does one nested too deeply to
read. An `id` is a string, a number, a boolean or `null`: a command whose `id`
is an array or an object fails with a `parse` response that echoes no `id`. What
Tau writes is JSON to the letter and valid UTF-8 too: half of a surrogate pair
in an `id` comes back as `?`, and a number too large for a float as `null`.

## Minimal Node/Electron client

```js
import { spawn } from "node:child_process";

const tau = spawn("tau", ["--mode", "rpc"], { stdio: ["pipe", "pipe", "inherit"] });
tau.stdout.setEncoding("utf8");
let buffer = "";
tau.stdout.on("data", chunk => {
  buffer += chunk;
  for (;;) {
    const index = buffer.indexOf("\n");
    if (index < 0) break;
    const line = buffer.slice(0, index);
    buffer = buffer.slice(index + 1);
    console.log(JSON.parse(line));
  }
});
tau.stdin.write(JSON.stringify({ id: "1", type: "prompt", message: "Hello" }) + "\n");
```

RPC and TUI compaction preserve recent entries and return or persist the first pre-existing
retained entry as `firstKeptEntryId`, matching Pi. Session inspection emits modern compactions
in Pi's native shape without Tau's former replacement-id bridge. Older Tau records can lack a
boundary; inspection exposes those honestly as `customType: "tau.compaction"` entries instead
of fabricating Pi compaction metadata. Their legacy id lists remain usable for local replay but
are not added to the RPC wire format. When available, projected compaction and branch-summary
entries include Pi-compatible `usage` data from the request that generated the summary. Legacy
entries and heuristic fallback summaries omit the field.

Session inspection projects persisted `custom_message` entries in Pi wire
shape: `parentId`, `customType`, `content`, `details`, and `display`. Tau's local
session JSONL uses snake_case wrapper fields such as `parent_id` and
`custom_type`; clients should rely on the RPC shape rather than the storage
spelling.

Tau mirrors Pi where its public `CodingSession` has equivalent behavior. Direct `bash` is
supported, but `abort_bash` requires a future cancellable session API. Queue delivery modes,
retry controls, cloning, and image prompts remain
staged compatibility work. See `dev-notes/design/rpc-runtime-interchangeability-plan.md` for the
contract, completed frontend-critical phase, and remaining production phases.
