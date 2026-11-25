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

`steer` and `follow_up` queue a message with the run in progress. A run that is
ending, or was aborted, reads its queue no more. A message sent then is held and
gets a run of its own as soon as the current one has settled, with the usual
events. `abort` drops messages that are held this way.

Use `agent_settled`, not `agent_end`, to decide that a run is fully idle: retries, overflow
compaction, or queued continuations can follow `agent_end`.

## Extension dialogs

When an extension calls `ui.select`, `ui.confirm` or `ui.input`, Tau writes an
`extension_ui_request` record and the extension waits. The client answers with
an `extension_ui_response` that carries the same `id`. The records are Pi's.

```json
{"type":"extension_ui_request","id":"9f2c","method":"select","title":"Allow?","options":["Allow","Block"],"timeout":10000}
{"type":"extension_ui_request","id":"41aa","method":"confirm","title":"Clear session?","message":"All messages will be lost."}
{"type":"extension_ui_request","id":"c07e","method":"input","title":"Branch name","placeholder":"feature/..."}
```

```json
{"type":"extension_ui_response","id":"9f2c","value":"Allow"}
{"type":"extension_ui_response","id":"41aa","confirmed":true}
{"type":"extension_ui_response","id":"c07e","cancelled":true}
```

- `select` and `input` take a string `value`; `confirm` takes `confirmed`. Any
  of them may be answered with `"cancelled": true`, which the extension sees as
  `None` (`False` for `confirm`).
- `timeout`, when present, is in milliseconds. When it passes, Tau resolves the
  dialog as cancelled on its own; the client should close what it was showing.
  An answer that arrives later is ignored.
- A response gets no `response` record of its own, and an `id` nobody is waiting
  for is ignored.
- A response is read at once, also while an earlier command is still being
  carried out. A `prompt` whose `input` hook asks a question does not block the
  answer.
- When stdin closes, waiting dialogs resolve as cancelled.

`ui.notify` arrives as a request with `"method": "notify"`, a `message` and a
`notifyType` of `info`, `warning` or `error`. It needs no answer. Before this,
RPC mode printed notifications on stderr.

Pi's other methods (`editor`, `setStatus`, `setWidget`, `setTitle`,
`set_editor_text`) are not sent: the loop side of a Tau extension has no call
that would produce them.

## Framing

Split records only on LF (`\n`). A trailing CR is accepted for CRLF input. Unicode line
separators such as U+2028 and U+2029 are ordinary characters inside JSON strings. Records are
limited to 16 MiB.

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
