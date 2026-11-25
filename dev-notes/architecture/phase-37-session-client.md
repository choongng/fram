---
title: "Phase 37: `SessionClient`, in the session's process"
---

Phase 37 is the in-process half of P3 of the disaggregation design ([design
doc](../design/disaggregation.md), section 12). P3 ends with a TUI that runs
against a session in another process. This half does everything that needs no
wire: it gives a frontend one object to hold in place of the session, moves the
TUI onto it, and leaves the wire to carry the same calls later. Where it was
built differently from the design, the P3 entry of the design doc says so.

## What was added

```text
tau_coding/session_types.py         plain types that were in session.py
tau_coding/session_client.py        SessionClient, SessionSnapshot, Frontend
tau_coding/session_state.py         SessionState: what a frontend knows
tau_coding/local_session_client.py  LocalSessionClient over a CodingSession
tau_coding/tui_launch.py            run_tui_app, moved out of the TUI package
tau_exec/workspace.py               Workspace.replace_file, FileChangedError
```

### The client, and the state a frontend keeps

`SessionClient` is a `Protocol`. Its calls are `async`, and they take and return
data or a `Sink` that an answer is streamed to. `prompt(content, events)` puts
the events of a run to `events` and returns when the run is over.

A frontend cannot read the session while it renders, because the answer might
have to travel. It keeps a `SessionState` instead:

```python
client = local_session_client(session)
attachment = await client.attach(sink)   # a snapshot and the transcript
state = SessionState(attachment)
# the sink's put() calls state.apply(event) for each SessionStateChanged
state.model, state.is_running, state.can("cancel")
```

`SessionSnapshot` is every field a frontend reads. The client sends a new one
after each call that changes the session and after each event of a run, and only
when it differs from the last one sent. `TranscriptReplaced` carries the
conversation when it was replaced (resume, branch, compaction).

A client in the session's process has a shortcut: `open_state()` answers a state
that reads the session directly and is never stale. The TUI uses it when it is
given a session. `tests/test_tui_events_only_client.py` runs the app on a client
with the shortcut taken away, which is how a remote client will look.

The TUI package no longer imports `tau_coding.session`. A test in
`tests/test_tui_session_import_lint.py` fails if it does.

### Resource files and themes (rows 28 to 30 of section 10.1)

The sidebar editor, the prompt-template editor and theme loading read and wrote
host files from the TUI. They now go through the client:

- `read_resource_file(path)` and `save_resource_file(path, data, expected=)`
  accept the path of a skill, template or context file the session loaded, and
  refuse any other with `PermissionError`.
- Each resource carries an `origin`, `"host"` or `"workspace"`, set by the
  reader that loaded it. A workspace file is read and saved through the
  workspace, a host file on the session's host.
- `Workspace.replace_file(path, data, expected=)` is the save: atomic, keeping
  the file's mode and its link, and refused with `FileChangedError` when the
  file no longer holds `expected`.
- `read_theme_files()` answers the text of the user's and the project's theme
  files. The TUI parses them with `parse_custom_tui_themes`.

### What the loop may show (Pi's five missing UI methods)

`context.ui` gained `editor`, `set_status`, `set_widget`, `set_title` and
`set_editor_text`. Each carries data only.

| `context.ui` | Pi record (`extension_ui_request`) | In the TUI |
| --- | --- | --- |
| `editor(title, prefill)` | `editor`, answered with `value` | a modal editor; Ctrl+S submits |
| `set_status(key, text)` | `setStatus`, `statusKey`, `statusText` | one line under the prompt |
| `set_widget(key, lines)` | `setWidget`, `widgetKey`, `widgetLines`, `widgetPlacement` | text in a prompt slot |
| `set_title(title)` | `setTitle`, `title` | the terminal tab's title |
| `set_editor_text(text)` | `set_editor_text`, `text` | the prompt editor's text |

`Frontend` in `session_client.py` is these calls and the dialogs, as the
interface a frontend implements. `SessionClient.attach_frontend(frontend)` gives
one to the session. The TUI calls it when its client has no `frontend_host`;
with a host it installs its full UI bridge on the runtime as before, because
widgets and key interceptors are objects of its toolkit.

## Why it exists

A wire can carry calls, answers and events. The TUI read 34 members of the
session synchronously, from render and key handlers. Putting the client in
first, with a state fed by events, lets the wire half change one class and no
caller.

## How it maps to Pi

Pi's RPC mode is the same cut: commands in, events out, and `get_state` for what
a client shows. `SessionClient` is that surface as a Python interface, and the
snapshot is `get_state` pushed instead of polled. The five UI methods are Pi's,
with Pi's record shapes in RPC mode. Pi's `setWidget` also takes a component
factory, which Pi ignores in RPC mode; Tau's loop-side call takes lines only,
and a factory is given in `setup_frontend`.

## How to test or use it

```bash
uv run pytest tests/test_session_client.py tests/test_tui_events_only_client.py
uv run pytest tests/test_rpc_ui.py tests/test_tui_session_import_lint.py
uv run pytest tests/test_exec_workspace_conformance.py -k replace_file
```

An extension uses the new calls from `setup_loop`:

```python
def setup_loop(tau):
    async def on_turn_end(event):
        tau.context.ui.set_status("my-ext", "3 problems")
    tau.on("turn_end", on_turn_end)
```

## Left for the wire half

[Phase 38](phase-38-session-client-wire.md) built these, but for the loading of
`setup_frontend` code.

- The wire interface, a server over `CodingSession`, the JSONL adapter over
  `SessionClient`, deleting the duplicated dispatch, and the remote TUI entry
  point.
- Data forms for what the snapshot holds by reference: tools, the command
  registry, skills and templates.
- Loading `setup_frontend` code in the client's process. `FrontendAPI` is bound
  to the session's one `ExtensionRuntime`: renderers, the event bus and the UI
  bridge. A frontend elsewhere needs a runtime of its own that loads the same
  extensions and is sent the bus events, and that has no meaning before there is
  a second process.
- Serialising commands from several clients. `RpcSession` already does this for
  the JSONL clients, and the in-process client has one caller.
- Sending a client that attaches late the statuses, widgets and title set before
  it attached.

## Known debts

Found in review and recorded, not fixed.

- `open_state()` hides a change made in place. The command registry and
  `extension_tool_sources` are mutated where they stand, so the snapshot
  compares equal and no `SessionStateChanged` is sent. An events-only client
  does not learn of a command an extension registers after it attached.
- `LocalSessionClient.session` is public, and `tui_launch.py` passes
  `app.prompt_project_trust` straight to the session. Both are wire-half work:
  the trust prompt becomes a request to the frontend.
- `tui_launch` imports the private `_configure_herdr_textual_mouse` from
  `tau_coding.tui.app`.
- The attached-frontend path never clears or detaches. The adapter's
  `clear_components` is a no-op, and the app does not call
  `attach_frontend(None)` when it unmounts, so the runtime keeps a bridge to an
  app that is gone.
- A resource file is looked up by its path string alone, not by its origin. Two
  resources with one path, one on the host and one in the workspace, are not
  told apart.
- `FakeWorkspace.replace_file` does not model links or modes, so a test on the
  fake says nothing about either.
- A theme file that is a dangling symbolic link is now skipped without a
  diagnostic. It used to be reported.
