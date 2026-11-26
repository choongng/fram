---
title: "Phase 38: `SessionClient` on the wire"
---

Phase 38 is the wire half of P3 of the disaggregation design ([design
doc](../design/disaggregation.md), section 12). [Phase
37](phase-37-session-client.md) gave a frontend one object to hold in place of
the session. This phase lets that object be in another process: the JSONL
protocol and the TUI both run on a `SessionClient`, and `tau serve` serves one
over the binary wire of [phase 35](phase-35-the-wire.md). Where it was built
differently from the design, the P3 entry of the design doc says so.

## What was added

```text
tau_coding/session_wire.py    the Session and Frontend interfaces, their
                              server, and RemoteSessionClient
tau_coding/shared_session.py  SharedSession: one session, several holders
tau_coding/tui_attach.py      tau attach: the TUI on a served session
tau_coding/rpc.py             RpcCore runs on a SessionClient
tau_coding/rpc_serve.py       tau serve listens on <socket>.wire as well
tau_coding/session_state.py   SessionStateFeed
```

### The JSONL protocol is an adapter

`RpcCore` took a `CodingSession` and read it directly. It now takes a
`SessionClient` (or a session, which it wraps in a local client), keeps a
`SessionState` fed by the client's events, and answers `get_state` and the rest
from that. The dispatch that duplicated the session's own logic is gone. For
this, `SessionClient` gained `ModelInfo` in the snapshot, `describe_models`,
`find_session` and a `commit` flag on the calls that select a model or a
thinking level. The Pi contract suite passes unchanged.

### The interface on the wire

`session_wire` declares two interfaces with `tau_wire.interface`: `Session`,
whose 46 methods are those of `SessionClient`, and `Frontend`, the nine things a
session's extensions ask of whoever shows them. Spec section 11 lists both.

- Values with a JSON form already (messages, events, records, the snapshot)
  travel as that JSON text in `bytes`.
- A value that may be large goes to a sink as `Chunk`s of 1 MiB, so no frame
  limit bounds a transcript. One value is refused past 1 GiB
  (`MAX_VALUE_BYTES`).
- The snapshot holds tools and commands by reference. On the wire a tool is
  `ToolInfo` and a command is `CommandInfo`, data only. The client rebuilds an
  `AgentTool` and a `CommandRegistry` from them so that `SessionState` and the
  TUI's pickers work unchanged; running either raises, since a tool runs where
  the session is and a command goes through `handle_command`.
- `SessionServer` answers the calls for one connection. A prompt runs in a task
  of its own. A slow frontend never holds the session: state goes through a
  relay that coalesces, and a frontend that lets 64 states wait is detached.
- With `runs`, as `tau serve` passes it, a run belongs to the session. It goes
  on when the connection ends and when the `prompt` call is cancelled, and only
  `cancel` ends it early. Without `runs`, a cancelled call ends its run.
- `RemoteSessionClient` is a `SessionClient`. `cancel` is sent without waiting.
  `aclose` ends the connection and leaves the session alone.

```python
acceptor = serve_session_wire(client)            # where the session is
connection = await acceptor.accept(link)

remote = await connect_session(link)             # where the frontend is
feed = SessionStateFeed()
state = feed.start(await remote.attach(feed))
await remote.prompt("hello", events_sink)
```

### Several holders of one session

A `SessionClient` assumes one holder. `SharedSession(client).view()` gives each
holder a client of its own:

- The calls that change the session (`QUEUED_CALLS`) are made one at a time
  across all views. `prompt`, queueing, steering, cancelling and reads are not
  queued.
- Each view may attach a frontend. What the session shows goes to all of them;
  what it asks goes to the one attached last. A question not yet answered moves
  to a frontend that attaches, and back to the one before when the one asked
  leaves or fails. Its time limit is kept across them.
- Statuses, widgets and the title in force are remembered and given to a
  frontend that attaches late.
- Closing a view releases what it attached. The session stays.

### `tau serve` and `tau attach`

`tau serve` wraps its session in a `SharedSession`. The JSONL core holds one
view, and each connection to `<socket>.wire` gets another. `serve_ready` reports
the path as `wireSocket`. The token of `--token-file` is checked in the wire's
handshake. A run started over the wire outlives its connection, as a JSONL run
does.

`tau attach --socket PATH [--token-file PATH]` connects there and runs
`TauTuiApp` on the `RemoteSessionClient`. The app is the one `tau` runs; it is
given a `SessionState` fed by events, as the events-only pilot tests of phase 37
do. Three things were needed beyond that:

- What a connection delivers arrives in tasks made before the app existed, and
  Textual finds a widget's app through the task's context.
  `RemoteSessionClient.deliver_within(app._context)` has it delivered inside the
  app's.
- When the connection ends the app leaves, instead of failing call by call, and
  `tau attach` exits 1 with one line.
- Leaving the app in the middle of a turn makes Textual cancel the worker that
  awaits `prompt`, before the connection is closed. The server keeps the run:
  under `tau serve` a cancelled `prompt` call is not an abort. Escape calls
  `cancel`, which is.

## How it maps to Pi's design

Pi has one RPC protocol and its TUI lives in the session's process. Tau keeps
Pi's JSONL protocol byte for byte, now as one adapter over `SessionClient`, and
adds a second frontend path Pi does not have: the same TUI in another process.
`AgentHarness`, `AgentSession` and the frontend stay the three layers they were;
the wire runs between the last two.

## How to test or use it

```bash
uv run pytest tests/test_session_wire.py tests/test_shared_session.py
uv run pytest tests/test_serve_wire.py tests/test_tui_remote_client.py
uv run pytest tests/test_rpc_serve.py tests/test_pi_event_protocol.py
```

```bash
dir=$(mktemp -d)
tau serve --socket "$dir/s.sock" --token-file "$dir/token" &
tau attach --socket "$dir/s.sock" --token-file "$dir/token"
```

## Logins

A login is kept in the session's home, and an attached TUI's process is not
where that is. So the TUI writes no credential, catalog or `providers.json`
itself. It asks its `SessionClient`, which has five calls for this:
`stored_credential_names`, `save_api_key_login`, `save_oauth_login`,
`save_custom_provider` and `forget_login`. `LocalSessionClient` carries them out
in `resource_paths.home_paths` with the functions of
`tau_coding.provider_login`, and reloads the session's provider settings after
each change. Over the wire they are five more `Session` calls.

A session made with `persist_provider_settings` off, as a child session is,
refuses the three saves with `ProviderConfigError` (a `ValueError`) and writes
nothing. Such a session keeps its provider choices in memory, so a login could
only have been half done: either `providers.json` is rewritten after all, or the
credential is kept, in a home every session shares, for a provider entry that
lasts until the next reload. A login is made from a session that saves its
settings instead. A logout writes no `providers.json` and is still allowed. The
snapshot's `saves_provider_settings` says this ahead of time, so the TUI refuses
`/login` before it opens a dialog, and a subscription login does not run its
browser flow only for the session to refuse what it got.

`forget_login` takes a custom provider's name too. It looks the provider up in
the session's home catalog and deletes the key kept under its credential name;
the definition stays, in `catalog.toml` and `providers.json`. An attached TUI
cannot read that catalog, so its logout picker offers each stored credential no
built-in provider keeps, by the name it is stored under, and `/logout <name>`
leaves a name it does not know to the session. A name no provider has is taken
for a credential's own name, so a key whose provider was removed, or one kept
under a credential name that is not its provider's, can be forgotten as the
picker shows it.

A subscription login runs its browser flow, and the token exchange, in the
attaching process. The browser is on that machine, and so is the `localhost`
callback the flow listens on. A server may have neither. The credential the flow
gets travels to the server, which keeps it. The wire carries it no worse than
the session's own traffic: the connection is the server's own socket, behind its
token.

The wire's version is a hash of the sources, so a server of a build without
these calls refuses the connection. One that was made to accept it anyway
answers `no_such_method`. `RemoteSessionClient` turns that into
`LoginsNotSupportedError`, which says that logins are not supported by this
server, and the TUI shows it. Nothing is written in the attaching process
instead.

## Left open

- The events of a run reach only the client that started it. Other holders see
  state changes and the transcript at the end of the run.
- Under `tau serve` the JSONL core publishes only what its own clients start.
  For a turn, `/new`, `/resume` or `/compact` that a wire client starts, JSONL
  clients are sent no events and no `transcript_reset`, and `isStreaming` stays
  `false` during the turn. A JSONL `prompt` without `streamingBehavior` during
  such a turn gets the protocol's error, as during one of its own.
- `setup_frontend` code is not loaded in the attaching process, so an
  extension's renderers, Textual widgets and key interceptors are absent there.
  It needs a second extension runtime fed by the loop's bus events, which the
  wire does not carry.
- An attached TUI does not reconnect.
- `LocalSessionClient.session` is still public and `tui_launch` still hands the
  session the app's trust prompt. `tau attach` builds no session, so neither
  stands in its way.
- The snapshot is sent whole, not as differences.
- A queued command in flight (`/compact`, `/resume`) is cancelled when the
  connection that sent it ends. Only runs are kept.
- A client whose `prompt` call is cancelled waits two seconds to be told the
  run's end and then gives up, while the server may still be settling it.
- A status key set by an extension that has since been unloaded stays in
  `SharedSession` until something clears it.
- `SessionStateFeed.end` drops the error it is given. A frontend that the state
  relay detaches is not told why, and an attached TUI goes on showing the state
  it last had.
- The wire's socket is the JSONL socket's path with `.wire` added. A socket path
  within five bytes of the platform's limit for a Unix socket path binds the
  first socket and not the second, so `tau serve` does not start.
