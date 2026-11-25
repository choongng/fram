---
title: "Phase 35: the wire"
---

Phase 35 builds step P1 of the disaggregation design ([design
doc](../design/disaggregation.md), section 7): a protocol two Tau processes
speak over a byte stream, and a workspace and an executor reached through it.
Nothing starts a second process yet. That is P2a.

## Why it exists

Since phase 31 the tools act on a `Workspace` and are run by an `Executor`, both
in the loop's own process. To put them in another process, a container or a
machine, their methods have to become messages. This phase is the message layer,
and the proof that the two interfaces survive it: the conformance suite that
`LocalWorkspace` and `FakeWorkspace` pass is passed again by each of them served
over a socketpair.

## What was added

```text
tau_wire/frames.py        the 24-byte header, the preamble, FrameDecoder
tau_wire/payload.py       CBOR payloads, bounded; the two capability tags
tau_wire/links.py         Link, StreamLink, MemoryLink, FramedLink
tau_wire/connection.py    Connection: calls, replies, links, resumption
tau_wire/exports.py       the export table and RemoteRef
tau_wire/schema.py        values checked against declared types
tau_wire/interface.py     interface(): a stub and a dispatcher from a Protocol
tau_wire/streams.py       Sink, credit, ITEM and END
tau_wire/bootstrap.py     hello, Acceptor, connect, source_version
tau_exec/remote.py        WorkspaceServer, RemoteWorkspace
tau_exec/remote_executor.py  ExecutorServer, RemoteExecutor
```

`tau_wire` imports no other Tau package, and `cbor2` is its only third-party
import; `tests/test_wire_layering.py` holds it to that. `tau_exec` may import
`tau_wire` and nothing above it.

- **Frames.** A link opens with the preamble `TAUWIRE\x01`. Every frame is a
  24-byte header (capability ID, correlation ID, length, kind) and a CBOR
  payload. There are ten kinds: `CALL`, `RETURN`, `ERROR`, `ITEM`, `END`,
  `CANCEL`, `RELEASE` and `CREDIT` are counted; `ACK` and `RESUME` belong to one
  link and are not.
- **Bounded decoding.** A frame over the negotiated `max_frame` is refused at
  its header, before its payload is read. A payload is scanned before it is
  decoded: nesting over 64, a collection over a million entries, more than a
  million items in the whole payload, an indefinite length, a tag other than the
  two capability tags, a map key that is not text or is there twice, or a float
  that is not finite is a `ProtocolError`. The count of all items is what keeps
  a frame of empty arrays from decoding to a gibibyte. A decoded value is then
  checked against the declared type of the argument or result it is. Encodings
  longer than they need to be are accepted; nothing depends on a canonical form.
- **Capabilities.** An object passed where an interface is declared travels as
  an ID in the sender's export table. The receiver gets a stub. Dropping or
  closing the stub sends `RELEASE`, and the last release runs the object's
  `aclose()`. When a connection ends every export is closed.
- **Interfaces.** `interface(SomeProtocol, methods=(...))` reads the annotated
  signatures once and gives an `InterfaceSpec`, which makes stubs and serves
  objects. Arguments and results are dataclasses, unions, lists, tuples, maps
  with text keys, literals, the scalar types and capabilities.
- **Streams.** A `Sink[T]` argument is a stream from the callee to the caller.
  The consumer grants credit in bytes, so a slow consumer holds the producer and
  nothing is buffered without bound. An item costs its payload and its header. A
  sink that raises stops its stream and fails the call that carries it.
- **Cancellation.** Cancelling the task that awaits a call sends `CANCEL` and
  waits a bounded time for the reply. A handler is cancelled, or, if it said it
  can stop early (`InboundCall.on_cancel`), asked to.
- **Errors.** An interface says which exceptions cross (`to_error`). What any
  other sends is each connection's own setting, `redact_errors`. The loop's side
  redacts whatever it hosts (a lent workspace, sinks, anything else it exports):
  the peer gets the type name and "the call failed", and the text stays in the
  loop's log. The side that serves an executor (`serve_executor`) does not: it
  sends what the exception said, and the caller raises `RemoteToolError`, whose
  text is that and no more, so the model reads a remote tool's unexpected
  exception in the same words as a local tool's. The type name is in the error's
  data and in the executor's log.
- **Ending.** Closing is bounded at every step. Handlers and exported objects
  get five seconds, a stream link whose peer is not reading gets two, and what
  does not finish is abandoned with a warning. A call read after the end began
  is not run.
- **Handshake.** The connecting side calls `hello` first. The two builds must
  match exactly: the version is a hash of the sources of `tau_wire` and
  `tau_exec`. The reply settles the frame bound and the grace period and carries
  a 32-byte resume token and the root capability.
- **Resumption.** See below.

## Workspace and executor

`WorkspaceServer(workspace)` serves any `Workspace`; `RemoteWorkspace(stub)` is
a `Workspace`. A command's output is a stream into the caller's sink, and its
`Process` is a capability: when the connection ends, the process is killed and
reaped. A file larger than a frame is read in pieces, and read again if it
changed between two of them. To see a file that was replaced by one of the same
size and time, `FileStat` has a new field, `revision`: `LocalWorkspace` fills it
from the device, the inode and the inode's change time, and a workspace that
cannot tell gives None. Paths travel as bytes, so a file name that is not UTF-8
behaves as it does locally. Other text that is not Unicode, a glob pattern or an
argument, is refused with `EncodeError` before anything is sent. An `OSError`
arrives as the same subclass with the same `errno` and file name.

Jobs and forks cross too. `start_job` returns a `Job` that is a capability on
the job: letting go of it leaves the job running, and `list_jobs` finds it
again. Closing the workspace or losing the connection ends a job that was not
persisted, as closing a local workspace does. `persist` returns a token signed
by the executor, and `reclaim_job` takes only such a token for a persisted job,
so a job's id, which `list_jobs` gives anyone, is no token over the wire.
`sweep_jobs` is passed through. `watch_jobs` streams each change into the
caller's sink and ends with the connection. `fork` returns a
`RemoteForkedWorkspace`, which is a whole remote workspace with `conclude` and
`discard`. A fork belongs to the connection it was made over: if the connection
ends before `conclude`, the fork is discarded, so a caller that crashes leaves
no worktree behind. A fork has the same interface name on the wire as a
workspace, so a tool call to a remote executor can name a fork of that
executor's workspace and act in it. Revoking a lent workspace refuses, from that
moment, every call on it, on its forks and theirs (concluded or not), and on
every job handle any of them gave out; open forks are discarded with their
unpersisted jobs, and the jobs of the lent workspace itself are left to the
lender. A fork or a command that will not close is logged, and the rest are
closed all the same. A fork that was concluded or discarded serves no more file
calls.

The workspace server is not a sandbox. It serves whatever path it is asked for
and does not confine a path to the workspace root. From P2a it runs inside the
container, and the container is the boundary; a path check in the server would
be a race with anyone who can make a symlink.

`ExecutorServer(executor)` and `RemoteExecutor(stub)` do the same for an
`Executor`. A tool on the far side acts on the far side's own workspace. The
caller's workspace is not served to the executor unless the caller asks for it
with `RemoteExecutor(stub, lend_workspace=True)`, and then only for the length
of each call: afterwards the capability answers `PermissionError`. Setting the
context's cancel signal sends `CANCEL`; the tool has its grace to return a
partial outcome and is then cancelled, as `tool_proxy` does in process.
`serve_executor` and `connect_executor` set up the two ends with the source
version.

Neither is used by a session yet. `tau_exec` does not import them from its
package root, so a session that never leaves its process does not load `cbor2`.

## Resumption

A connection whose handshake settled a grace period above zero outlives its
link.

- Each side keeps the counted frames it sent until the peer's `ACK` covers them.
  An `ACK` goes within a second of a frame that has none, or once 64 KiB have
  arrived. An idle connection sends nothing.
- A link is lost when a read or a write fails, or when sent frames go 15 seconds
  without an `ACK`, which is how a half-open link is found.
- With no link, calls stay in flight, handlers and commands keep running, and
  what they send waits in the same buffer. Its bound makes callers wait, and
  credit makes producers wait.
- The side that opened the connection calls its `reconnect` function, with
  backoff, and sends `RESUME` with the token and its count of frames received.
  The `Acceptor` finds the connection by the token, compared in constant time,
  and answers with its own count. Each side drops what the other has and sends
  the rest again, whole and in order. A link the accepting side still held is
  closed.
- A wrong token or an impossible count is refused, and a refused resume ends the
  connection on the side that asked. With no link by the end of the grace period
  the connection ends as any does: calls raise `Disconnected` and commands are
  killed.
- A connection closed on purpose, or ended by a protocol error, tells its peer
  so if the link is up, and then neither side waits. With no link there is
  nobody to tell, and the peer waits out its grace period.
- The accepting side holds a connection for resumption once an `ACK` that covers
  its welcome has arrived. A link lost before that ends the connection.
- An `ACK` may count only frames written whole, and one that arrives on a
  connection that is not resumable ends it as a protocol error.

A connection with a grace period of zero, which is the default of `connect`,
keeps nothing and sends no `ACK`.

## How it maps to Pi

Pi has no counterpart: its tools run in the agent's process. The shape follows
Cap'n Proto RPC and the design's section 7, cut down to what one loop and one
executor of the same build need: no schema language, no versioning, no promise
pipelining and no three-party handoff.

## How to test or use it

```bash
uv run pytest tests/test_wire_*.py tests/test_exec_remote_*.py
uv run pytest tests/test_exec_workspace_conformance.py
```

The property tests are seeded randomized tests, not `hypothesis` tests, so a
failure repeats. The conformance suite runs six times: `fake`, `local`, and each
of them served over a socketpair (`remote-`) and over the in-memory link
(`memory-`). `tests/wire_support.py` has `FaultyLink`, which a test can cut in
the middle of a write or make half open.

`tests/test_wire_faults.py` is the fault-injection suite. Its peer is not a
`Connection`: `RawPeer` writes frames by hand, so it can send items it has no
credit for, read a call and never answer it, stop reading, or close with half a
`hello` written. Each test there names the bound that holds the honest side, and
was checked to fail with that bound taken out.

The protocol as built is written down in
[wire-protocol-v1.md](../design/wire-protocol-v1.md): the preamble, the frame
header, the ten kinds, the payload subset and every bound. It is frozen. A
change to it is a new layout version or a new build version, and goes on that
page.

The lock file has a newer `cbor2` than the lower bound. To run the wire tests on
the bound:

```bash
uv run --with 'cbor2==5.6.1' pytest tests/test_wire_*.py
```

A pair of ends in one process:

```python
acceptor = serve_executor(executor)
near, far = await socketpair_links()
await acceptor.accept(far)
connection, remote = await connect_executor(near)
```

## What is left of P1

Nothing. The rest of commit 11, `persist` and `reclaim` over the wire, came
after the second part of P0b added them to `Workspace`. Two decisions were taken
then. Reclaim over the wire needs the job to be persisted and the token to carry
the executor's signature, because a local token is the job's id and `list_jobs`
publishes it; reclaiming an unpersisted job by its id stays a local convenience.
And the close rule reaches the wire: a job started through a served workspace
ends with it unless persisted, while a lent workspace leaves its jobs to the
lender however the loan ends.

Where the build differs from the design is listed in the design doc under P1.
Debts recorded there for P2b: an error from a lent workspace carries the loop's
paths in its text, a `conclude` already running when a loan is revoked still
finishes, and reclaim over the wire keeps its key only as long as the executor
process and does not check the owner.

Smaller debts of the jobs on the wire, left for later:

- A `WorkspaceServer` keeps every job started through it until it closes, so a
  long-lived server's list is never pruned of jobs that have ended.
- A served fork that was concluded or discarded checks a token's signature
  before it refuses the call, so it answers a bad token with `JobNotFoundError`
  and a good one with `WorkspaceClosedError`. A revoked workspace refuses both
  alike, with `PermissionError`.
- Reclaiming a job that was swept raises the served workspace's
  `JobNotFoundError`, whose text names the job's id.

## Breaking changes for the next release

None that a user sees: no session uses the wire yet. For packagers and for code
that imports Tau:

- `cbor2` (5.6.1 or later) is a new dependency of both distributions.
- The wheels carry a new top-level package, `tau_wire`.
- `tau_exec` now depends on `tau_wire`.
