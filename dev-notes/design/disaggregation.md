# Disaggregation: running tools, and later the whole loop, outside the Tau process

Status: **design**, written 2026-11-17, and being built in phases. This note is
the plan, not a record: the phase notes under `dev-notes/architecture/` say what
has landed and where the code departs from it. Line numbers refer to the tree at
the time of writing and will drift; the function names are the stable reference.

This note plans the path from today's single-process Tau to agents whose tool
execution, and optionally whole loop, runs somewhere else: first a separate
process on the same host, then a docker or incus container, later a VM. It
records the decisions already taken, specifies the two new pieces of machinery
(a `Workspace` interface and a wire protocol), inventories the code that has to
move, and cuts the work into phases that can each be landed as a short series of
atomic commits.

Related notes: [Phase 28: RPC mode](../architecture/phase-28-rpc.md), the [RPC
interchangeability plan](rpc-runtime-interchangeability-plan.md), the
[child-session seam](../child-session-seam.md), [project
trust](project-trust.md), [tool result buffers](../tool-result-buffers.md), and
[packaging of the bundled tau-subagents](../fram-packaging.md).

## 1. Context and goals

Today everything runs in one Python process and one asyncio event loop: the
provider stream, the agent loop, every tool, the extension code, and (in
interactive mode) the Textual UI. A `bash` tool call is a child process of that
process, a `read` is a `pathlib` call on the event loop, and a sub-agent is a
second `CodingSession` in the same interpreter. The process therefore holds, at
the same time, the provider credentials, the session files, and the authority to
run arbitrary commands a model asked for.

"Disaggregation" means pulling those apart along two cuts:

- **the tool cut**: the loop keeps credentials and session files; the files it
  works on and the commands it runs live in an *executor*;
- **the frontend cut**: the loop runs somewhere (possibly inside a sandbox) and
  clients attach to it, detach, and re-attach.

Goals, in priority order:

1. A model's commands and file writes can be confined to a container, and later
   a VM, without the container ever holding provider credentials or session
   history.
2. The same machinery runs in everyday one-host use, as a *process-separated
   local executor*, so that it is exercised constantly and not only in a
   deployment few people run.
3. The in-process path stays the default and the fallback. Nothing in this plan
   makes `tau` slower to start or harder to debug for someone who never asks for
   a sandbox.
4. Sub-agents, worktrees and background jobs, which today come from the vendored
   tau-subagents extension, work in every placement.
5. A loop can outlive its frontend: a daemon that clients attach to.
6. Nothing chosen early precludes VMs behind a routing supervisor later.

### Terms

- **Loop**: the process that runs `CodingSession` and the agent loop, talks to
  the model provider, and owns the session files.
- **Executor**: whatever carries out workspace operations. It may be the loop
  process itself.
- **Workspace**: the directory tree a session works on, together with the
  authority to run processes in it. In code, a `Workspace` object.
- **Placement**: where an executor runs relative to the loop: `in_process`,
  `local_process`, `container`, or `vm`.
- **Capability**: an object reference that is also the permission to use it. A
  party can call exactly the objects it has been handed, and nothing else.
- **Frontend**: a UI or program driving a loop: the Textual TUI, print mode, an
  RPC client.

## 2. Non-goals

- Changing `tau_agent`. The agent loop, `AgentTool`, messages and events stay as
  they are, with one small exception: a tool's argument preparer may be
  awaitable (section 8.4).
- Distributing the agent loop itself across machines, or running one session's
  turns on several hosts.
- A general-purpose RPC framework. The wire in section 7 serves the interfaces
  in this note and is not offered as a library for other uses.
- Windows executors. Process groups, detached jobs and Unix sockets are POSIX,
  as the job runner in tau-subagents already states. In-process Tau on Windows
  keeps working as it does today.
- Making session files readable from inside a sandbox. Session files are loop
  state.
- Designing the VM supervisor. Section 13 only lists what the earlier phases
  must leave possible.

## 3. Decisions already taken

These were settled before this note was written. Each is recorded with its
reason so a later reader can tell a decision from an accident.

| # | Decision | Reason |
| --- | --- | --- |
| D1 | Two independent tracks: A (whole loop behind RPC, attachable) and B (loop/tool split). | They solve different problems, share no code until P3, and either is useful alone. |
| D2 | Track B starts with an in-process `Workspace` interface (P0a) before any wire exists. | The interface is the hard part. Getting it wrong in-process costs a refactor; getting it wrong on a wire costs a protocol revision. |
| D3 | tau-subagents is converted onto the interface (P0b) before the wire (P1). | Core tools alone would under-specify it: they need no detached processes, no worktrees, no child sessions. |
| D4 | The wire is our own: fixed binary header plus a CBOR payload, in a new package that knows nothing about agents. | A few hundred lines we fully understand; see section 7.12 for what was rejected. |
| D5 | Interfaces are declared `Protocol`s with async methods over plain data and capabilities. No transparent proxies. | Remote calls differ from local ones in latency, partial failure, cancellation and attack surface; hiding that is the mistake (section 7.1). |
| D6 | A capability lives as long as its connection. Persistent capabilities are an explicit exception, prototyped in-process first. | Teardown-kills-everything is the safe default; the exception has unknown cost, so it is tried where it is cheap. |
| D7 | A process-separated local executor (P2a) precedes the container executor (P2b) and is meant for daily use. | It exercises the real wire on every developer's machine. |
| D8 | Containers are hostile from the first commit of P2b. | Retrofitting distrust into code written to trust its peer does not work. |
| D9 | Extensions provide only per-environment entry points: `setup_loop`, `setup_executor`, `setup_frontend`. The single `setup()` is removed in every placement, `in_process` included. | One `setup()` that closes over a session, a cwd and a widget tree cannot be split after the fact, and keeping it beside the new entry points would leave two extension models to maintain. This breaks third-party extensions; accepted (section 8.4). |
| D10 | Project-local extensions run only at executor placement. | Code that lives in the workspace is sandbox code; it must never execute on the host. |
| D11 | Worktrees become a core executor operation, `workspace.fork(kind=...)`. | Isolation of a child's file changes is a property of the workspace, and a future `kind="sandbox"` needs the same seam. |
| D12 | The vendored tau-subagents may diverge permanently from its upstream. One compatibility seam is tried first. | Compatibility with older Tau releases and Pi parity must not constrain this design, but a fork has a standing cost, so it is taken only if the seam fails (section 9.4). |
| D13 | The workspace code is its own top-level package, `src/tau_exec/`, from P0a; `tau_coding` depends on it, never the reverse. | The executor must be installable without the agent. A package boundary is enforced by packaging and import layering, and both sides type-check against the one `Protocol` (section 6.1). |
| D14 | The sub-agent schedule store moves out of the project directory to the Tau home in P0b. The old location is migrated only in `in_process` placement. | It is loop state, and a hostile workspace could otherwise plant schedules the host loop would run (section 9.3). |
| D15 | The frame header is 24 bytes and carries the message kind, a flags byte and two reserved bytes. `CREDIT` is a message kind of its own. | A supervisor must route, limit and prioritise frames without decoding a payload (sections 7.3, 7.4). |
| D16 | Payloads are decoded with `cbor2` as it is; there is no decoder of our own. Size is checked from the header before decoding, and every decoded message is validated against the method's declared types. | One well-used decoder is less code to keep correct than a second one. Validation after decoding rejects anything unexpected, including values `cbor2` builds from its own tags (section 7.11). |
| D17 | The executor daemon enforces no path policy, in any placement. The host keeps its own rules: never open a path an executor returned, size limits, rate limits, timeouts. | A check made inside the sandbox protects nothing from the sandbox. The container or VM boundary is the confinement (section 5). |
| D18 | `read`, `write`, `edit` and `bash` are executor-published tools in `tau_exec`, registered like any executor extension's tools. Image processing happens in the executor, and `tau_exec` depends on Pillow, a compiled module; others are expected to follow. | One way to publish a tool, exercised by the tools every session uses. The file's bytes never need to cross to the loop to be turned into what the model sees (section 6.3). A pure-Python executor is therefore not a goal, and a zipapp is not the default way to deliver it (section 14). |
| D19 | Tools that need session state (`agent`, `history`, the sub-agent controls) are loop-placed, registered from `setup_loop`. A tool's `prepare_arguments` may return an awaitable. | They drive child sessions and read session files, which an executor cannot. A proxy tool cannot make a remote call from a synchronous preparer (section 8.4). |
| D20 | An executor returns a tool's full output. The loop saves the complete raw output beside the session log for every tool, `read` included, and owns all windowing and condensing. The executor also keeps its own copy, and the marker names that copy. | The session record must support debugging in every placement, and the model's `read` and `grep` of a saved output must keep working where they run (section 10.3). |
| D21 | A `PathMap` covers only files that exist solely on the host: sub-agent transcripts and user-scope skills. | Saved tool outputs no longer need it (D20). Everything else the model reads is already in the executor (section 10.3). |
| D22 | `line_anchors.py` moves into `tau_exec`. | The executor's `read` produces the rows and its `edit` strips them; the loop's windowing parses them. One module, imported by both (section 6.3). |
| D23 | Loop and executor are deployed together. The handshake requires an exact version match and refuses otherwise. | No compatibility ranges to design, test or get wrong (section 7.10). |
| D24 | A loop may hold several workspaces. Each executor publishes its own tools, and the loop keeps a routing table from each model-facing tool name to a workspace and an executor tool. Calls are routed by lookup; the loop never parses a name. The primary workspace's tools keep plain names; other workspaces' tools get a prefix joined by a separator providers accept, as in `build__read`. | One workspace is the common case, and plain names keep today's prompt unchanged for it. A table makes the name pure presentation, so the provider's character set and collisions are checked once, at attach (section 8.6). |
| D25 | Nothing is designed now for project-local extensions beyond tools. The executor's interfaces will be extended as needs come up: declared prompt contributions, workspace event subscriptions, local MCP servers. | Designing ahead of a concrete need would guess wrong. Section 8.7 checks that this design does not make those additions hard. |
| D26 | Connections are resumable from P1. A lost socket is followed by a grace period (default 60 s) in which both sides keep capability tables, in-flight calls and processes; frames are replayed by counting, with `ACK` and `RESUME` frame kinds. | A turn should wait through a transport flap, not fail. Only when the grace period expires is everything torn down as before (section 7.9). |

## 4. The two tracks

```text
Track A: sandboxed whole loop                Track B: loop/tool split

  client(s) ──JSONL──▶ tau serve               frontend
                       ┌────────────┐          ┌────────────┐
                       │ loop       │          │ loop       │  host: credentials,
                       │ tools      │          │ provider   │  session files
                       │ workspace  │          └─────┬──────┘
                       └────────────┘                │ wire (section 7)
                       all inside the sandbox  ┌─────▼──────┐
                                               │ executor   │  sandbox: files,
                                               │ workspace  │  processes
                                               └────────────┘
```

**Track A** puts the whole of Tau inside the sandbox and drives it from outside.
The sandbox holds everything, including credentials, so it protects the host
from the agent but does not protect the credentials from the agent's commands.
It needs almost no new abstractions, because the Pi-compatible JSONL RPC mode
already exists (`src/tau_coding/rpc.py`, `tau --mode rpc`) and already works
over any byte pipe, such as `ssh host tau --mode rpc` or `docker exec -i`. What
is missing is a lifetime that is not one pipe.

**Track B** keeps the loop on the host and moves only the workspace. The sandbox
holds no credentials and no history. It needs the two new abstractions in this
note.

The tracks meet in P3, where Track A's protocol becomes one more interface on
Track B's wire. Until then they can be built in either order or in parallel.

## 5. Trust model per deployment

"Trusted" below means: a bug or compromise in that component is equivalent to a
bug or compromise in the loop itself.

| Placement | Executor is | Who confines the model's commands | What crosses the boundary | The loop treats replies as |
| --- | --- | --- | --- | --- |
| `in_process` | the loop process | nobody (today's behaviour) | Python calls | trusted |
| `local_process` | a `tau-exec` process, same user, same host | nobody | wire over a Unix socket or socketpair | trusted for content, validated for shape |
| `container` | `tau-exec` inside docker or incus | the container runtime: mounts, namespaces, cgroups | wire over a socket shared into the container | **untrusted data** |
| `vm` | `tau-exec` in a guest | the hypervisor, with a host supervisor on the path | wire over vsock via the supervisor | **untrusted data** |

Three consequences are worth stating plainly, because they are easy to get
wrong:

- **The executor daemon enforces no path policy, in any placement** (decided,
  D17). The daemon runs inside the sandbox, so a compromised sandbox can ignore
  any check the daemon makes, and a check that looks like protection while
  giving none is worse than no check. In `container` and `vm` placements the
  confinement is the mount table and the namespace, set up from outside. In
  `in_process` and `local_process` placements nothing confines the model's
  commands, as today. What the host enforces is on its own side: frame and
  payload size limits, call rate limits, timeouts, and never opening a path an
  executor returned.
- **A path returned by an executor is a string in the executor's namespace.**
  Host code must never `open()` it. This is why the interface uses a distinct
  `WsPath` type and why every remaining `pathlib` use on workspace paths is in
  the inventory (section 10).
- **Tool output is already untrusted data to the model** (it is whatever a
  command printed), so untrusted executor replies change nothing for the
  transcript. What changes is that the *loop's own code* must not branch on
  executor data in ways that grant authority: for example, an executor must not
  be able to name a host file to attach or a host extension to load.

In `local_process` placement the executor has the same Unix user as the loop and
can read the credential store directly. It is a robustness and exercise
boundary, not a security one, and the documentation must not suggest otherwise.

## 6. The `Workspace` interface

### 6.1 Shape

The workspace code lives in its own top-level package, `src/tau_exec/`, beside
`tau_ai`, `tau_agent` and `tau_coding` (decided, D13). From P0a it holds the
`Workspace` `Protocol`, its plain data types, `LocalWorkspace`, and
`FakeWorkspace` (in `tau_exec.testing`, so that extension authors can use the
fake too and so that it is held to the same conformance suite). It also holds
the built-in `read`, `write`, `edit` and `bash` tools (section 6.3), the
row-anchor module they share with the loop, and image processing. Later it gains
the `tau-exec` daemon, the server that exposes an executor on the wire, and the
client stubs.

The layering, lowest first:

```text
tau_wire    frames, capabilities, streams; depends on cbor2 only (P1)
tau_exec    Workspace protocol, data types, LocalWorkspace, fake, built-in
            tools, row anchors, image processing, daemon; depends on Pillow,
            on tau_wire once the wire exists, and on nothing else of Tau
tau_coding  sessions, tools, extensions; depends on tau_exec (and tau_wire
            through it)
```

`tau_exec` imports nothing from `tau_coding`, `tau_agent` or `tau_ai`, and none
of the dependencies that belong to them (Textual, pydantic, httpx). Its own
dependencies are few: Pillow from P0a, because the `read` tool processes images
where the file is (D18), and `cbor2` when the wire arrives. This is enforced by
the package boundary: a layering test asserts that no module under `tau_exec`
imports from the three agent packages or from a third-party module outside its
declared dependencies, and the packaging metadata lists those dependencies
separately. `tau_coding` and the daemon both type-check against the one
`Protocol`, so the loop-side caller and the executor-side implementation cannot
drift apart silently.

`tau_wire` is a separate top-level package **below** `tau_exec`, not inside it.
It knows nothing about workspaces, and it is also what Track A's `SessionClient`
(P3) and the in-sandbox SDK (P4) are built on, neither of which should have to
import an executor. `RemoteWorkspace`, `RemoteExecutor` and their server side
are interface-specific glue and live in `tau_exec`, which is the one place that
knows both the wire and the executor's protocols.

What stays in `tau_coding`: building a proxy `AgentTool` from each published
tool spec, converting a tool's plain-data outcome into an `AgentToolResult`, and
everything that happens to a result after it arrives (saving, windowing,
condensing). Those refer to `tau_agent` types or to session files, which
`tau_exec` must not know.

Every method is async, takes and returns plain data or other capabilities, and
may fail with one of the transport errors in section 7.8 even in-process (the
in-process implementation simply never raises them). Paths are `WsPath` strings:
POSIX-style, in the executor's namespace, relative paths resolved against the
workspace root by the executor.

```python
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NewType, Protocol

WsPath = NewType("WsPath", str)  # never opened on the loop host


@dataclass(frozen=True, slots=True)
class WorkspaceInfo:
    workspace_id: str  # stable for the life of this workspace
    root: WsPath  # absolute; what tools call "the current directory"
    home: WsPath | None  # what "~" expands to on the executor
    state_dir: WsPath  # Tau-owned directory on the executor, outside root
    platform: str  # sys.platform as seen by the executor
    shell: str | None  # resolved shell executable
    shell_is_bash: bool
    placement: Literal["in_process", "local_process", "container", "vm"]
    features: frozenset[str]  # "jobs", "persist", "fork:worktree", ...


@dataclass(frozen=True, slots=True)
class FileStat:
    path: WsPath  # resolved, absolute
    kind: Literal["file", "dir", "symlink", "other"]
    size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class FileChunk:
    data: bytes
    offset: int
    total_size: int  # size of the whole file when it was read
    eof: bool


@dataclass(frozen=True, slots=True)
class TextEdit:
    old_text: str
    new_text: str


@dataclass(frozen=True, slots=True)
class EditResult:
    path: WsPath
    diff: str  # the display diff the edit tool returns today
    patch: str  # unified patch
    first_changed_line: int | None


@dataclass(frozen=True, slots=True)
class ExecSpec:
    command: str | None = None  # run under the executor's shell, or
    argv: Sequence[str] | None = None  # run directly; exactly one is set
    cwd: WsPath | None = None  # default: workspace root
    env: Mapping[str, str] | None = None  # additions to the executor's env
    timeout: float | None = None  # enforced by the executor
    stdin: bytes | None = None  # None means /dev/null


@dataclass(frozen=True, slots=True)
class ExecStatus:
    exit_code: int | None
    timed_out: bool
    killed: bool
    duration_seconds: float


class Sink[T](Protocol):
    """Where a stream is delivered. `put` returns when the receiver has room."""

    async def put(self, item: T) -> None: ...
    async def end(self, error: str | None = None) -> None: ...


class Process(Protocol):
    async def wait(self) -> ExecStatus: ...
    async def kill(self, *, how: Literal["term", "kill"] = "kill") -> None: ...


class Workspace(Protocol):
    async def info(self) -> WorkspaceInfo: ...

    # files
    async def stat(self, path: str) -> FileStat | None: ...
    async def read_file(
        self, path: str, *, offset: int = 0, limit: int | None = None
    ) -> FileChunk: ...
    async def read_files(
        self, paths: Sequence[str], *, max_bytes_each: int
    ) -> Sequence[FileChunk | None]: ...
    async def write_file(
        self, path: str, data: bytes, *, create_parents: bool = True
    ) -> FileStat: ...
    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult: ...
    async def list_dir(self, path: str) -> Sequence[FileStat]: ...
    async def glob(
        self, pattern: str, *, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]: ...
    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]: ...

    # processes
    async def exec(self, spec: ExecSpec, output: Sink[bytes]) -> Process: ...

    async def aclose(self) -> None: ...
```

Notes on individual operations:

- **`edit_file` is one executor-side operation** (decided). The executor takes
  its per-file lock, reads, applies, writes, and computes the diff. The `edit`
  tool, itself in the executor, is a thin wrapper that prepares arguments and
  formats the result; a loop-placed tool that wants an edit calls the same
  operation and gets the same atomicity. The pure edit code
  (`apply_edits_to_normalized_content`, the line-ending and BOM helpers, the
  diff generators and their error messages, `tools.py` lines 1040-1430) moves
  into `tau_exec`, along with the per-path lock (`_FileLockContext`), which
  today is a process-local dictionary.
- **`read_file` returns bytes, not text.** It is the raw operation that resource
  discovery, the frontend and loop-placed tools use. It is not the `read`
  *tool*, which the executor publishes (section 6.3) and which decodes, anchors
  rows and processes images on the executor's side.
- **`read_files`** is a batch read for resource discovery, which today makes
  dozens of `exists()` and `read_text()` calls (section 10.1, rows 15-20). A
  missing file is `None`.
- **`exec` returns a `Process` and streams output to a sink.** Cancelling the
  task that awaits `Process.wait()` kills the process tree; so does releasing
  the `Process`. `kill()` exists for the case where the caller wants the exit
  status afterwards. Output is one merged stream, as `bash` merges stderr into
  stdout today. A helper `run(workspace, spec) -> tuple[bytes, ExecStatus]`
  collects the stream for callers that want it whole.
- **`which`** replaces the `shutil.which` call in the tool-call guard, which
  today asks the *host's* `PATH` whether a name is a program.
- **`info`** is fetched once per workspace and cached; the synchronous `cwd`
  properties on `CodingSession` and `ExtensionContext` read the cached `root`.

P0b adds jobs and forks to the same protocol; they are specified in sections 6.4
and 6.5.

### 6.2 Implementations

- **`LocalWorkspace(root: Path)`** is today's behaviour, moved: `pathlib` calls
  through `asyncio.to_thread` where they can block,
  `asyncio.create_subprocess_shell` with `start_new_session=True`, and
  `os.killpg` for the process tree. It enforces no path policy (section 5):
  today's tools accept any absolute path, and so does it.
- **`FakeWorkspace`** is an in-memory tree with scripted `exec` results, for
  deterministic tests. Its root is a path that does not exist on the test host,
  so any code that slips past the interface and touches `pathlib` directly fails
  loudly.
- **`RemoteWorkspace`** (P1) is a hand-written client stub over the wire.

### 6.3 Tools: published by the executor, bound to a workspace per call

Today each built-in tool closes over a `cwd` when it is created
(`create_coding_tools(cwd=...)`), and `AgentTool.execute_fn` has no parameter
through which a session could pass anything else. A child session or a worktree
therefore needs a whole new set of tool objects built for its directory, and the
tools run in whatever process built them.

Decided (D18): `read`, `write`, `edit` and `bash` become **executor-published
tools that live in `tau_exec`**. They are registered through the same
`setup_executor` mechanism an extension uses (section 8.2); the built-ins are
simply the executor's own registration. The loop never runs them. It learns
their specs from the executor and builds a proxy for each.

The types, all in `tau_exec` and all plain data or capabilities:

```python
@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    label: str
    description: str
    parameters: Mapping[str, object]  # JSON Schema
    prompt_snippet: str | None
    prompt_guidelines: tuple[str, ...]
    output_window: Literal["ends", "head", "tail", "whole"]
    execution_mode: Literal["sequential", "parallel"]
    changes_workspace: bool
    has_prepare: bool


@dataclass(frozen=True, slots=True)
class ModelHints:
    """What the loop tells the executor about the model, for this one call."""

    accepts_images: bool
    max_image_bytes: int | None
    keep_copy_over_bytes: int  # section 10.3


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    workspace: Workspace  # the calling session's handle, not a fixed cwd
    tool_call_id: str
    hints: ModelHints
    updates: Sink[ToolOutcome] | None  # partial results
    cancel: CancelSignal  # set to ask for a partial outcome (see below)


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    content: Sequence[TextPart | ImagePart]  # the full output, never windowed
    details: JSONValue  # as AgentToolResult.details
    is_error: bool  # the tool ran and reports a failure
    kept_at: WsPath | None  # the executor's own copy, if it kept one
    terminate: bool  # as AgentToolResult.terminate
    added_tool_names: tuple[str, ...]  # as AgentToolResult.added_tool_names


class Executor(Protocol):
    """What a loop gets from the bootstrap of an executor connection."""

    async def workspace(self) -> Workspace: ...
    async def tool_specs(self) -> Sequence[ToolSpec]: ...
    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]: ...
    async def call_tool(
        self, tool: str, arguments: Mapping[str, object], ctx: ToolCallContext
    ) -> ToolOutcome: ...
```

`LocalExecutor` is the in-process implementation: `call_tool` is a function
call. `RemoteExecutor` (P1) is the stub over the wire. Cancelling the task that
awaits `call_tool` cancels the tool, by the wire's ordinary rule (section 7.7),
and no outcome comes back.

**Stopping a call and keeping what it did.** `ToolCallContext.cancel` is a
`CancelSignal`: a flag that goes from unset to set once, with `set()`,
`is_set()` and an awaitable `wait()`. A caller that wants the tool's partial
result sets it and keeps awaiting `call_tool`. A tool that watches the signal
(`bash` kills its command and returns the output so far) returns an ordinary
`ToolOutcome`; a tool that does not watch it simply runs on, and the caller
falls back to cancelling the task. In process the proxy sets the signal from the
loop's own cancellation token. Over the wire the signal is not a capability: the
`CANCEL` frame of section 7.7 sets it on the receiving side, and the handler
task is cancelled only if the call has not replied within the grace period.

**How a call fails.** A tool that ran and has a failure to report returns
`ToolOutcome(is_error=True)`, with the report as its content. A tool raises
`ToolInputError` for arguments it cannot honour and anything else only for a
bug. The proxy turns an outcome into the tool's result, a `ToolInputError` into
an error result carrying its message, and re-raises the rest; on the wire these
are a `RETURN`, an `ERROR` with code `bad_arguments`, and an `ERROR` with code
`failed` (section 7.8).

**What the loop does with a spec.** For each spec, for each session, the loop
builds one `AgentTool` whose `execute_fn` calls `call_tool` with that session's
workspace handle and whose `prepare_arguments`, if the spec declares one, calls
the executor's (section 8.4). `AgentTool` belongs to `tau_agent` and is
unchanged. A child session binds the same specs to its own handle (the parent's,
or a fork), so parent and child tool sections are byte-identical, which is what
a fork's shared prompt cache depends on. `CodingSessionConfig` gains
`executor: Executor | None` and `workspace: Workspace | None`; `None` means a
`LocalExecutor` and `LocalWorkspace(cwd)`, so existing callers keep working.

**What the loop keeps.** Everything that is about the session and not about the
workspace:

- extension hooks that wrap tools (`tool_call`, `tool_result`), which work
  unchanged because `ExtensionRuntime._wrap_tool` wraps whatever `AgentTool` it
  is given;
- the repeat-call refusal and the other tool-call guards (`guards.py`);
- `changes_workspace` tracking, driven by the flag in the spec;
- project-trust gating of what may be loaded and run;
- saving, windowing and condensing of results (section 10.3);
- loop-placed tools that need session state: `agent`, `history`, and the
  sub-agent controls, registered from `setup_loop` (section 8.4).

**`!cmd`** is not a tool call. `run_terminal_command` becomes an `exec` on the
primary workspace, with its output going through the same output facility as a
tool's.

**Images.** The `read` tool processes an image in the executor
(`image_processing.py` moves to `tau_exec`, which is why `tau_exec` depends on
Pillow) and returns an `ImagePart` that is ready to send. What "ready" means
depends on the model, which only the loop knows, so each call carries
`ModelHints`: whether the active model accepts images at all, and the size it
accepts. A model that takes no images gets the same "image omitted" text it gets
today, produced executor-side.

**Row anchors** (D22). `tau_coding/line_anchors.py` produces the `N#hhh|` rows
and the `N.k|` continuation rows for long lines that `read` returns; `edit`
strips those prefixes when a model pastes them back; and `tool_buffers.py`
parses them when it windows a result. The first two are now executor code and
the third is loop code, so the module moves to `tau_exec.line_anchors` and the
loop imports it from there. It needs only the standard library. A possible later
feature, not planned here: anchoring and wrapping every long output, `bash`
included, as part of the loop's general output facility, so that any saved
output can be paged by row.

### 6.4 Detached jobs and persistent capabilities

A job, in tau-subagents today, is a command started outside the session's
process tree whose whole state is three files: a manifest, a log the kernel
appends to, and a done marker (`jobs.py`). It survives the process that started
it, and anyone who can read the directory can find it again by ID. That is
already a persistent capability in file form, and the design keeps its shape:

```python
@dataclass(frozen=True, slots=True)
class JobSpec:
    label: str
    argv: Sequence[str]
    cwd: WsPath | None = None
    env: Mapping[str, str] | None = None
    cap_seconds: float | None = None
    log_max_bytes: int = 0
    owner: str | None = None  # the session that started it, for display


@dataclass(frozen=True, slots=True)
class JobInfo:
    id: str
    label: str
    argv: tuple[str, ...]
    cwd: WsPath
    status: Literal["running", "overdue", "done", "lost", "unreadable"]
    started_at: float
    deadline: float | None
    exit_code: int | None
    ended_at: float | None
    outcome: str | None
    log_size: int


class Job(Protocol):
    async def info(self) -> JobInfo: ...
    async def tail(self, *, start: int | None = None, max_bytes: int) -> FileChunk: ...
    async def wait(self, *, timeout: float | None = None) -> JobInfo | None: ...
    async def kill(self, *, how: Literal["term", "kill"] = "term") -> bool: ...
    async def persist(self) -> bytes: ...  # returns a reclaim token


class Workspace(Protocol):  # additions in P0b
    async def start_job(self, spec: JobSpec) -> Job: ...
    async def reclaim_job(self, token: bytes) -> Job: ...
    async def list_jobs(self, *, limit: int = 50) -> Sequence[JobInfo]: ...
    async def watch_jobs(self, events: Sink[JobInfo]) -> Process: ...
    async def sweep_jobs(self, *, older_than: float) -> int: ...  # added in P0b
```

The rule for lifetimes is in two parts.

**Default.** Everything a capability started dies with the connection that holds
it, where a connection ends as section 7.9 defines: not at the first lost
socket, but when it is closed or its grace period runs out. A `Process` from
`exec` is killed; a `Job` that was never persisted is sent `TERM`, then `KILL`.
A loop that crashes leaves nothing running in a sandbox.

**Exception.** `Job.persist()` moves the job out of the connection's table and
into the executor's own registry, and returns an opaque token. The loop stores
the token in its session file (`append_entry`). After a connection has ended, a
restart of the loop, or a resumed session, `reclaim_job(token)` returns a new
`Job` capability for the same job. The token is a bearer secret: in
`LocalWorkspace` it is just the job ID (reclaim is a dictionary or directory
lookup), and a wire executor that serves more than one loop appends random bytes
and checks them.

`watch_jobs` replaces the two-second directory poll in `jobs_watch.py` with a
stream of `JobInfo` on every start and finish. The poll still exists; it moves
to the executor side, where the directory is.

This is to be **prototyped in `LocalWorkspace` during P0b** and judged there,
before any of it is committed to the wire. The open risks:

- **Orphans.** A persistent job whose token is lost (a deleted session file)
  runs until its cap. Every persistent job must therefore have a deadline or a
  lease the loop renews, and the executor needs a sweep, as `JobStore.sweep` is
  today. An uncapped persistent job should be refused by a hostile-sandbox
  executor.
- **Two lifetime rules.** Every reader of the code must now know which
  capabilities survive teardown. Keeping the exception to exactly one type
  (`Job`) and one verb (`persist`) is what keeps this tolerable. If a second
  type wants it, stop and reconsider.
- **Executor restarts.** A token is only as durable as the registry behind it.
  The file-backed registry survives a daemon restart, but pid liveness after a
  restart is the same guess it is today (a recycled pid, checked against
  `/proc/<pid>/cmdline` where that exists).
- **Sleeping sandboxes.** In P4 a VM with a running persistent job cannot be put
  to sleep, or its job is frozen with it. The supervisor needs to know that a
  sandbox holds persistent work, without parsing payloads; this argues for the
  executor reporting a "busy" bit out of band.
- **Ambient listing.** `list_jobs` shows every job in the registry, including
  ones a different session started, because the on-disk registry does today and
  the strip widget relies on it. Anyone holding the `Workspace` can already run
  arbitrary commands there, so this grants nothing new, but it does mean tokens
  are not the only way to find a job. In a multi-loop executor, listing must be
  filtered by owner.

**Verdict (P0b): keep, with one addition.** The prototype was built in
`LocalWorkspace` and `FakeWorkspace` and the jobs tool was moved onto it. It
goes to the wire as specified above, with `sweep_jobs` added.

What it cost. In `tau_exec`, about 190 lines for `persist`, `reclaim_job`, the
close rule and the sweep, and about 215 lines of tests, most of them conformance
cases run against both implementations. In the extension API, 26 lines for a
reader of an extension's own session entries (`tau.context.entries`), without
which a stored token cannot be found again. In the extension, about 100 changed
lines in `jobs_tool.py`, and the store of live handles that part 1 needed to
survive a `/reload` was deleted. No call was restructured to fit, and no second
type asked to be persistent.

What was built, and where it differs from the text above:

- **The token is the job id, as bytes.** `LocalWorkspace.reclaim_job` validates
  it as an id and looks it up in the registry, so it reclaims any job the
  registry holds, persisted or not, started by this process or by `tau-job` from
  a shell. That is the "ambient listing" risk made explicit: in a local
  workspace the id is the capability. `FakeWorkspace` does the same, and a
  conformance case pins it, so that the two do not differ on a job that was not
  persisted.
- **Reclaim over the wire (P1) must be stricter than this.** `list_jobs`
  publishes every id, so an id cannot be the secret. A wire executor must refuse
  to reclaim a job whose record does not say `persisted`, and must check either
  that the caller is the recorded owner or that the token carries random bytes
  the executor issued for that job. Both facts are recorded in the manifest from
  P0b on (below), so P1 adds the check and the bytes, not the record. Built
  after P1 as the flag and the bytes, with the owner left unchecked (see "Where
  P1 was built differently").
- **Tokens kept in entries follow the branch and are exported.** An entry
  written with `append_entry` belongs to the branch it was written on, so a
  `/tree` to an earlier point leaves the token behind, and an HTML export of the
  session contains it. Neither matters while the token is a published id. Both
  matter once it is a secret (P1): the token then needs a store that is not the
  transcript, or the export must leave such entries out. For the same reason the
  jobs tool takes its "(this session)" mark from the job's owner and not from
  its entries.
- **`JobNotFoundError`** (a `LookupError`) is what `reclaim_job` raises for a
  token that names nothing, including a job that was swept.
- **The close rule.** `aclose` sends `TERM` to each job the workspace started
  and did not persist, waits up to two seconds (`jobs_close_grace` on
  `LocalWorkspace`), then sends `KILL`. A reclaimed `Job` is never ended by a
  close: it is persistent by construction. A fork's jobs are its parent's
  registry's, and end with the workspace that started them.
- **The sweep is a method of the interface.** `sweep_jobs(older_than=seconds)`
  forgets jobs that ended longer ago than that and returns the count. A job that
  is still running is kept at any age. The text above left the sweep inside the
  executor; the extension's retention setting (`jobsRetentionDays`) needs a way
  to ask for it, and a method costs less than a policy object. An executor may
  also sweep by its own rule.
- **Persistence and the owner are recorded in the manifest.** `persist` writes
  `persisted: true` and removes the job from its workspace's list of jobs to
  end. The owner is `JobSpec.owner` as the job was started with: the jobs tool
  passes the session id. `JobInfo` carries both. The local close rule reads the
  flag, so a job persisted through another handle is spared. Local reclaim
  checks neither.
- **The close rule runs only in a close.** The "Default" paragraph above says a
  loop that crashes leaves nothing running. That is true of a connection, whose
  end the executor sees. It is not true of `LocalWorkspace`: a loop that is
  killed never calls `aclose`, and its unpersisted jobs run on to their caps.
  Section 14 lists it as a known gap.
- **`KILL` is sent to the job's process group after the grace, whatever the
  job's status,** because a leader that died on `TERM` may have left a child
  that ignores it. A close that was cancelled may be called again and ends what
  is left.
- **What the sweep leaves alone.** Anything in the registry that is not a
  directory named like a job id, every symbolic link, and any job with no end
  recorded that was written to in the last hour, whatever `older_than` says.
- **The jobs tool persists every job it starts** and writes
  `{"id": ..., "token": <hex>}` as a `subagents:job` entry. A job is reclaimed
  when it is asked for, not at session start, with the recorded token where
  there is one and the id otherwise, so a job from another session or from
  `tau-job` is reached as well. The "started by this session" restriction of
  part 1 is gone.

How the open risks stand:

- *Orphans.* The sweep exists. The cap is still not required: a job of the jobs
  tool may be started without one, as before. Requiring a deadline of a
  persisted job is left to the first hostile-sandbox executor (P2b), which is
  where the text places the refusal.
- *Two lifetime rules.* One type and one verb, and it stayed that way. The cost
  shows in one place: a caller that wants a job to run on must remember to call
  `persist`. The jobs tool was given the call in the commit that added the close
  rule, or its jobs would have ended with their session.
- *Executor restarts.* Unchanged from part 1: liveness after a restart is the
  `pid_ticks` check.
- *Sleeping sandboxes* and *ambient listing* are untouched by the prototype and
  remain for P4 and P1.

### 6.5 Forks

```python
@dataclass(frozen=True, slots=True)
class ForkResult:
    has_changes: bool
    ref: str | None  # e.g. the branch the changes were saved on
    patch: bytes | None  # for kinds that cannot leave a ref in the parent


class ForkedWorkspace(Workspace, Protocol):
    async def conclude(self, *, description: str) -> ForkResult: ...
    async def discard(self) -> None: ...


class Workspace(Protocol):  # addition in P0b
    async def fork(
        self, *, kind: Literal["worktree", "sandbox"], label: str
    ) -> ForkedWorkspace: ...
```

`kind="worktree"` ships in P0b and is `worktree.py` moved behind the interface:
a detached `git worktree` of the repository containing the root, rooted at the
same subdirectory; `conclude` commits anything dirty, leaves it on a
`tau-agent-<label>` branch in the parent repository, and removes the worktree; a
clean worktree is removed without a trace. A fork is connection-scoped like
anything else: teardown discards it.

`kind="sandbox"` is a new container cloned from the parent's state. It is
**evaluated after P2b, not designed here**. Some current worktree uses are
expected to move to it. What that evaluation has to answer:

- **Cloning state.** An incus snapshot plus copy is copy-on-write and fast on
  ZFS or btrfs and a full copy elsewhere. `docker commit` plus `run` copies
  layers and loses anything in volumes or bind mounts. An overlay mount over a
  read-only lower directory is the cheapest but needs privileges on the host and
  a quiescent parent. Each differs in what "the parent's state" includes: the
  project tree only, or installed packages, caches and running services too.
- **Returning results.** A worktree shares an object store with its parent, so a
  branch is the result. A sandbox does not: it must export a patch
  (`ForkResult.patch`, bounded in size and applied by the *parent* executor,
  never the host), or push a branch to a remote both can reach.
- **Startup latency and limits under fan-out.** Ten children means ten
  containers. Per-child start time, memory and pid limits, and a cap on
  concurrent forks need numbers before this is a default.
- **Lifetime and destruction.** Who destroys a sandbox whose loop died while the
  child had a persistent job? This is the persistent-capability question again,
  one level up.

## 7. The wire

A new top-level package, `src/tau_wire/`, that knows nothing about agents,
workspaces or sessions. It moves frames, tracks capabilities, and turns declared
interfaces into calls. Its only dependency is `cbor2`. It sits below `tau_exec`
in the layering of section 6.1: `tau_exec` imports it, and it imports nothing of
Tau's.

### 7.1 Why calls are explicit

Waldo, Wyant, Wollrath and Kendall's "A Note on Distributed Computing" (1994)
argues that a remote object cannot be made to look like a local one without
lying about four things, and each applies here:

- **Latency.** `session.cwd` costs nanoseconds; a remote property read costs a
  round trip. An API that hides the difference invites loops that make thousands
  of them. The TUI reads the session synchronously in about forty places, which
  is exactly the pattern that cannot cross a wire unchanged.
- **Partial failure.** A local call returns or raises. A remote call can also
  never return, or have happened without the reply arriving. Every method in
  this design can raise `Disconnected`, `CallTimeout` or `RemoteCancelled`, and
  callers are written knowing it.
- **Cancellation.** Cancelling a local coroutine stops it. Cancelling a remote
  call must also tell the other side, or a `bash` command keeps running after
  the user pressed Escape.
- **Attack surface.** A proxy that forwards attribute access exposes every
  attribute. A declared interface exposes its methods and nothing else.

So: interfaces are `typing.Protocol` classes; every method is `async`; arguments
and results are plain data or capabilities; client stubs are written by hand or
generated from the `Protocol`, and there is no `__getattr__` forwarding
anywhere.

### 7.2 Connection start

A **connection** is the logical conversation between two peers: the capability
tables, the calls in flight, the streams. It runs over a **link**, which is any
reliable, ordered byte stream: a Unix socket, a socketpair, later a vsock
stream. A connection normally has one link for its whole life, but it can
outlive a link and continue on a new one (section 7.9).

On every new link each side first writes an 8-byte preamble,
`b"TAUWIRE" + bytes([1])`, and closes the link if the peer's differs. The
preamble exists so that a stray client or a fuzzer's first bytes are rejected
before any length field is trusted. The first frame after the preamble is either
the `hello` call that starts a new connection or a `RESUME` frame that continues
an existing one (section 7.10).

### 7.3 Frame layout

A frame is a 24-byte header of big-endian fields followed by the payload
(decided, D15):

```text
 0               8               16          20   21    22        24
 ├───────────────┼───────────────┼───────────┼────┼─────┼─────────┼──── ─ ─
 │ capability_id │ correlation_id│  length   │kind│flags│ reserved│ payload
 │      u64      │      u64      │    u32    │ u8 │ u8  │   u16   │ (CBOR)
```

- `capability_id`: which object the frame is addressed to, in the *receiver's*
  export table for calls and stream frames (section 7.5).
- `correlation_id`: chosen by the caller, unique among that side's in-flight
  calls; replies echo it.
- `length`: payload bytes. A receiver rejects, before allocating, anything over
  the negotiated `max_frame` (default 16 MiB, the same bound RPC mode puts on a
  JSONL record). Anything larger is sent through a stream.
- `kind`: one of the ten values in section 7.4. It appears only here, never in
  the payload, so the two cannot disagree.
- `flags` and `reserved`: zero. A receiver closes the connection on any other
  value, which keeps them available for later use.

The kind is in the header so that a supervisor that never decodes CBOR can still
tell a cancel from a call. That lets it prioritise cancels and credit grants
over a backlog of calls, rate-limit calls without also delaying their replies,
remember which link a call came from so the reply can be routed back, and decide
that a stream item should not wake a sleeping sandbox while a call should. All
four are things P4 wants. The codec confines the layout to one `pack` and one
`unpack` function.

### 7.4 Message kinds

| Kind | Name | `capability_id` | `correlation_id` | Payload |
| --- | --- | --- | --- | --- |
| 1 | `CALL` | target, hosted by receiver | new call ID | `[method: text, args: map]` |
| 2 | `RETURN` | echoes the call | the call's ID | the result value |
| 3 | `ERROR` | echoes the call | the call's ID | `{code: text, message: text, data?: any}` |
| 4 | `ITEM` | a sink, hosted by receiver | sequence number from 0 | one stream item |
| 5 | `END` | the sink | number of items sent | `null`, or an error map as in `ERROR` |
| 6 | `CANCEL` | the call's target | the call's ID | empty |
| 7 | `RELEASE` | a capability hosted by receiver | 0 | `count: uint` references dropped |
| 8 | `CREDIT` | a sink hosted by *sender* | 0 | `bytes: uint` of further credit |
| 9 | `ACK` | 0 | 0 | `received: uint`, counted frames received so far |
| 10 | `RESUME` | 0 | 0 | `[token: bytes, received: uint]` from the reconnecting side; `received: uint` in reply |

`CREDIT` is a kind of its own (decided, D15). Credit-based backpressure needs
some frame to carry the credit; a dedicated kind costs no reply per grant and is
visible to a router, which a `grant` method call on a per-stream control
capability would not be.

Kinds 1 to 8 are **counted frames**: each side numbers the ones it sends and
counts the ones it receives, from the first frame of the connection, and that
count is all the sequencing there is. The header has no sequence field, because
a link delivers frames in order and so the count identifies each one. `ACK` and
`RESUME` are about the link, are not counted, and are never replayed (section
7.9).

Call IDs are separate per direction: a `CALL` from A and a `CALL` from B may
carry the same number, because the kind and the direction say whose it is. Calls
are concurrent: replies arrive in any order.

Call ID zero is reserved. It is the correlation ID of the frames that belong to
no call (`RELEASE`, `CREDIT`, `ACK`, `RESUME`, and the `ERROR` that ends a
connection, section 7.9), so a `CALL` that carries it is a protocol error. `ACK`
and `RESUME` carry zero in both ID fields, and one that does not is refused when
its header is read.

### 7.5 Capabilities

Each side keeps an **export table**: `id -> (object, interface, refcount)`. IDs
are random 64-bit numbers drawn per connection, so they carry no information and
cannot be predicted across connections or by a peer on another link of a future
router. ID 0 is the **bootstrap** capability, exported by both sides at
connection start.

A capability travels inside a payload as a CBOR tag. Two tags, from the
first-come-first-served range, unregistered:

| Tag | Content | Meaning to the receiver |
| --- | --- | --- |
| `0x74617501` | `[id: uint, interface: text]` | "I host this object; you may call it." The receiver builds a proxy. Each appearance adds one reference. |
| `0x74617502` | `id: uint` | "This is one of yours that I hold." The receiver substitutes its own object. |

A proxy is an instance of a hand-written stub class for the named interface. An
interface name the receiver does not know is a decode error for that frame, not
a generic proxy. When a proxy is garbage-collected or explicitly closed the
holder sends `RELEASE`; at refcount zero the host calls the object's `aclose()`,
which is where a `Process` kills its tree.

There is no three-party handoff: if A holds a capability hosted by B and wants C
to use it, A exports a forwarding object of its own. P4's supervisor may later
do this at the routing layer; nothing here prevents it, because capability IDs
are opaque to both ends.

### 7.6 Streams and backpressure

A stream is a `Sink` capability passed as a call argument. The side that
produces data sends `ITEM` frames addressed to the sink and finishes with `END`.
The sink's descriptor carries an initial window in bytes (default 256 KiB); the
producer may send payload bytes up to its remaining credit and then must stop
until a `CREDIT` frame arrives. The consumer grants credit as its application
code takes items off the queue, not as frames arrive, so a slow consumer slows
the producer.

For `exec`, this means an executor that runs out of credit stops reading the
child's pipe, and the child blocks on its next write, exactly as it would on a
full terminal. Its timeout still applies. A producer that exceeds its credit has
broken the protocol and the connection is closed.

`ITEM` sequence numbers let the receiver detect a dropped or reordered frame
(which a correct transport never produces, but a buggy router might). `END`
carries the count so that a truncated stream is distinguishable from a complete
one.

### 7.7 Cancellation

When the task awaiting a call is cancelled, the stub sends `CANCEL` and then,
shielded from further cancellation, waits a bounded grace period (suggested two
seconds) for the `RETURN` or `ERROR`. Then it re-raises
`asyncio.CancelledError`. Waiting matters: it is the difference between "the
command was asked to stop" and "the command has stopped", and the session's turn
finalization wants the second.

On the receiving side, `CANCEL` cancels the handler task. The handler's own
`finally` blocks do the cleanup (kill the process tree), and the reply is
`ERROR` with code `cancelled`. A `CANCEL` for a call that has already replied is
ignored; the two frames crossed. `call_tool` is the one exception: there
`CANCEL` first sets the call's `CancelSignal` (section 6.3), the handler has the
grace period to reply with a partial `ToolOutcome`, and only then is its task
cancelled.

### 7.8 Errors

Three exceptions can come out of any call and are synthesised locally:

- `Disconnected`: the connection ended before the reply: it was closed, or its
  link was lost and the grace period ran out (section 7.9). The call may or may
  not have happened. A lost link alone does not raise it; the call waits.
- `CallTimeout`: the caller's deadline passed. The stub sends `CANCEL` as for
  cancellation.
- `RemoteCancelled`: the far side reports the call was cancelled, though this
  side did not ask.

Everything else arrives as an `ERROR` frame and is raised as `RemoteError` with
a `code` from a closed list: `no_such_capability`, `no_such_method`,
`bad_arguments`, `denied`, `not_found`, `overloaded`, `version_mismatch`,
`resume_refused`, `failed`. Interfaces may map codes to their own exceptions
(`bad_arguments` from `edit_file` becomes the `ToolInputError` the edit tool
raises today, message intact). Exceptions are never pickled, and a remote
traceback is never shown as if it were local: `message` is text from the peer
and is untrusted in `container` and `vm` placements.

### 7.9 Lifetimes and resumption

Decided (D26): a connection survives the loss of its link for a grace period,
and resumes on a new link without either side's application code noticing more
than a pause.

**While the link is up.**

- Each side keeps every counted frame it has sent in a **replay buffer** until
  the peer acknowledges it.
- Each side sends `ACK` with its count of counted frames received: within about
  a second of receiving one that it has not yet acknowledged, or sooner once 64
  KiB have arrived unacknowledged. An idle connection sends nothing, so an
  acknowledgement never wakes a peer that has nothing to do.
- On `ACK`, the sender drops the acknowledged frames from its buffer. An `ACK`
  of a frame not yet fully written, or any `ACK` on a connection that is not
  resumable, is a protocol error and ends the connection.
- The buffer is bounded. Stream data is bounded by credit (section 7.6): a
  producer cannot send more than the consumer has granted, and grants stop
  arriving when the link does. Calls and replies are bounded by the limit on
  calls in flight times `max_frame`. Above a configured size the writer simply
  waits, link or no link, so the bound holds by construction.

**When the link is lost.** A link is lost when a read or write fails, or when
sent frames stay unacknowledged for longer than a timeout (suggested 15 s),
which is how a half-open link is found. From that moment:

- Both sides keep their export tables, their calls in flight, their streams and
  their processes. Nothing is released and nothing is killed.
- New calls and stream items queue in the replay buffer up to its bound, then
  wait. A running command that fills its credit window blocks on its pipe, as it
  does behind any slow consumer.
- Call timeouts keep running. A cancellation is queued like any frame; the stub
  waits its usual bounded time (section 7.7) and then returns to its caller, and
  the `CANCEL` is delivered on resume.
- The side that opened the first link tries to open a new one, with backoff. The
  other side waits.

**Resuming.** On the new link, after the preamble, the reconnecting side sends
`RESUME` with the token from the handshake and its count of counted frames
received. The accepting side checks the token in constant time and that the
count lies within what it has sent and still holds, then replies with `RESUME`
carrying its own count. Each side then drops what the peer has received, resends
the rest of its replay buffer in order, and carries on. A frame that was only
partly received before the loss was never counted, and is resent whole. If the
old link is still open on the accepting side (it has not noticed the loss yet),
a valid `RESUME` closes it; there is only ever one link.

The accepting side refuses, with `ERROR` code `resume_refused` and a closed
link, when it does not know the token (it restarted, or the grace period ran
out) or when a count is impossible. A refused resume ends the connection on the
reconnecting side at once.

**When the connection ends.** A connection ends when either side closes it
deliberately, when a protocol violation closes it (a hostile or broken peer gets
no grace period), when a resume is refused, or when the grace period expires
with no link. The grace period is 60 seconds by default and is set at the
handshake. Then, as before:

- Every capability in both export tables is released. Release of an object runs
  its `aclose()`: processes are killed, forks are discarded, subscriptions end.
- Calls still in flight raise `Disconnected`.
- The one exception is a persisted `Job` (section 6.4), which the executor has
  moved out of the connection's table. It survives beyond the grace period and
  is reclaimed by token on a later connection.

So a turn waits through a flap of up to a minute, and fails as it would have
before only when the peer is really gone.

**What actually fails, per placement.**

| Placement | Link | Realistic failure |
| --- | --- | --- |
| `local_process` | inherited socketpair | The link cannot be lost while both processes live, and cannot be reopened. The realistic event is the executor process dying, which ends the connection at once. The grace period is zero here. |
| `local_process`, `container` | Unix socket, possibly through a bind mount | Loss with both ends alive is rare. A daemon restart is the realistic event: the new daemon does not know the token, the resume is refused, and the loop sees `Disconnected` immediately, as it did before this decision. |
| `vm`, P4 backbone | vsock, or a routed link | Loss with both ends alive is likely: a supervisor restart, a sandbox suspended and woken, a host migration. This is the case resumption is for. |

Track A's attach and replay (section 11.3) is the same idea one level up: there
a client reconnects to a loop and replays events after a cursor; here a link
reconnects under a connection and replays frames after a count. They are kept
separate because they replay different things to different parties, and a
frontend must be able to reattach hours later, long after any grace period.

### 7.10 Handshake and versioning

The bootstrap interface has one method:

```python
class Bootstrap(Protocol):
    async def hello(self, offer: Hello) -> Welcome: ...


@dataclass(frozen=True, slots=True)
class Hello:
    version: str  # the caller's exact build, see below
        max_frame: int
    grace_seconds: int  # how long to keep a connection with no link
    auth: bytes | None  # see section 11.5
    want: str  # the root interface asked for, e.g. "Executor"


@dataclass(frozen=True, slots=True)
class Welcome:
    version: str
        max_frame: int  # min of the two offers
    grace_seconds: int  # min of the offer and the receiver's own limit
    resume_token: bytes  # 32 random bytes; presented in RESUME
    root: object  # a capability for the interface named in `want`
```

On the first link of a connection the connecting side calls `hello` first; any
other frame before it closes the link. `hello` is an ordinary counted `CALL`,
frame number one.

`Welcome.resume_token` is what makes the connection resumable (section 7.9). On
a later link the first frame is `RESUME` instead of `hello`: there is no second
handshake, because the version, the frame bound and the authentication were
settled on the first link and the token, issued inside that authenticated
exchange, stands for them. The token is a secret between the two peers, is never
logged, and dies with the connection. A `grace_seconds` of zero means the
connection is not resumable and ends with its link; a peer on an inherited
socketpair offers zero.

**Loop and executor are deployed together, and the handshake requires an exact
version match** (decided, D23). The authentication is checked first, so that
only a peer let in learns the receiver's version. If `Hello.version` is then not
byte-for-byte the receiver's own version, the reply is `ERROR` with code
`version_mismatch`, the receiver's version in the message, and then the
connection closes. There are no compatibility ranges, no per-interface versions,
and no rule about ignoring unknown fields: a message with a field the receiver's
declared types do not have is rejected like any other malformed message (section
7.11).

The version string is the release version that `tau_wire`, `tau_exec` and the
agent packages share, since they are built from one tree. For a development
checkout, where the release number does not change between edits, it should also
carry a hash of the `tau_wire` and `tau_exec` sources, so that a stale daemon is
refused; the exact form is a P1 detail.

What this costs is paid by whoever starts the executor: it must be the loop's
own build. For `local_process` that is free, because the loop starts the daemon
from its own installation. For a container it means the loop, or the tooling
that prepares the container, has to deliver the matching build, which bears on
the delivery question in section 14. Two things live outside the handshake and
so are not covered by it: the preamble (section 7.2), whose version byte changes
only if the frame layout does, and the on-disk registry of persisted jobs
(section 6.4), which a newer daemon must still be able to read after an upgrade.

### 7.11 Decoders are the parsing boundary

The frame parser and the CBOR decoder are where bytes from a hostile sandbox
first meet host code. Decided (D16): payloads are decoded by `cbor2` as it
stands. There is no decoder of our own and no attempt to restrict `cbor2` to a
subset. The rules work within that:

- **Before decoding:** check `length` from the header against `max_frame`, and
  refuse the frame without reading its payload if it is over. The frame bound is
  therefore also the bound on what the decoder is ever given.
- **Decoding:** `cbor2.loads` on exactly `length` bytes, with a `tag_hook` that
  turns the two capability tags (section 7.5) into proxies and export-table
  lookups and raises on any other tag that reaches it. `cbor2` handles a number
  of standard tags by itself (dates, big numbers, decimals, sets and others)
  before a hook is consulted, so the result can contain Python values the
  protocol never uses.
- **After decoding:** validate the whole message against the declared types of
  the method it belongs to: the argument types for a `CALL`, the return type for
  a `RETURN`, the item type for an `ITEM`. Validation is strict by exact type: a
  `datetime`, a `Decimal`, a `set`, an integer outside 64 bits, a map with a key
  the declared type does not have, or a capability of the wrong interface is
  rejected. The handler runs only on a message that passed. A stub's return
  value is validated the same way.
- **On rejection:** a bad `CALL` gets `ERROR` with `bad_arguments`. Anything
  else malformed (a bad reply, a bad stream item, a payload that does not
  decode) closes the connection, because the peer is broken or hostile.
- **Fuzz both layers** from the first commit: a property test that arbitrary
  bytes never raise anything but the codec's own `ProtocolError`, never allocate
  beyond a fixed multiple of the frame bound, and never hang; plus a corpus of
  truncated, oversized, deeply nested and tag-laden inputs.

What this accepts: `cbor2`'s own tag handling and its handling of nesting run on
hostile bytes before our validation sees anything. The frame bound limits the
input, the fuzz suite watches for crashes, deep recursion and outsized
allocation, and a finding there is fixed by tightening the frame bound, by
configuration, or upstream. It is listed as a risk in section 14.

### 7.12 What was rejected

- **RPyC, Pyro5, `multiprocessing.managers`**: all three are built around
  transparent proxies (section 7.1), define their own protocols that a
  non-Python supervisor would have to learn, and either use pickle or have done
  so; pickle from a hostile peer is code execution.
- **gRPC, JSON-RPC, MCP**: no first-class capability passing; a stream handed to
  a specific call, and "this object dies with the connection", would both be
  conventions on top. (Running MCP servers beside a workspace is a different
  matter; see section 8.7.)
- **Cap'n Proto via `pycapnp`**: the closest fit, and the noted fallback. It
  gives capability passing, streaming with flow control, and promise pipelining.
  It was not chosen because the frame layout here is a requirement (a router
  must find the capability and length without a schema), and because it adds a
  compiled dependency to the executor. If the wire format can bend, revisit it.

## 8. Extension placements

### 8.1 Today

An extension is a module with a synchronous `setup(tau)` (`loader.py`,
`EXTENSION_ENTRY_ATTRIBUTE`). The `ExtensionAPI` it receives
(`extensions/api.py`, class at line 1071) mixes three kinds of authority:

- loop authority: lifecycle hooks (`on`), prompt sections and guidelines,
  providers and local backends, commands, the shared `events` bus,
  `append_entry`, `send_user_message`;
- workspace authority: `context.cwd` (line 893) handed out as a host `Path`,
  with which an extension does anything `pathlib` and `subprocess` allow;
- frontend authority: `register_message_renderer`, `ctx.ui` dialogs,
  `ui.components` slot widgets, main views and key interceptors, the sidebar,
  and the `render_call` and `render_result` fields of each `AgentTool` it
  registers.

Extensions are discovered from the project directory, the user directory,
explicit paths, and installed packages, and all of them are imported into the
loop process (`loader.py`, `_load_extension`).

### 8.2 Three entry points, and no other

Decided (D9): an extension module defines any of three functions, and nothing
else is an entry point. The single `setup()` is **removed in every placement**,
`in_process` included. Each function gets an API object that offers only what
its environment may do.

| Entry point | Runs in | Its API offers | Its API does not offer |
| --- | --- | --- | --- |
| `setup_loop(api)` | the loop process | lifecycle hooks, prompt sections and guidelines, compaction instructions, providers and local backends, session commands, the `events` bus, `append_entry`, `set_label`, `send_user_message`, `send_custom_message`, dialogs as data requests, read access to the session view, `ctx.workspace`, and `register_tool` for loop-placed tools (8.4) | widgets, renderers, direct file or process access |
| `setup_executor(api)` | the executor | `register_tool` for tool specs with their `execute` and `prepare_arguments` functions; each call's `ToolCallContext` (6.3) | session, transcript, prompt, events, providers, UI |
| `setup_frontend(api)` | each frontend process that renders | message renderers, tool call and result renderers keyed by tool name, slot widgets, main views, key interceptors, sidebar sections, the theme | session mutation, workspace |

In `in_process` placement all three run in the one process: `setup_loop` against
the session, `setup_executor` against the `LocalExecutor` and its
`LocalWorkspace`, `setup_frontend` against the TUI or print renderer. The three
API objects are still separate objects with separate, restricted surfaces, so an
extension that works in-process works split. That is the point of removing
`setup()`: there is no in-process shortcut for an extension to depend on.

The executor's tools, built-in and extension alike, reach the loop as the
`ToolSpec`s of section 6.3, fetched with `Executor.tool_specs()` at connect. The
loop builds one proxy `AgentTool` per spec. The built-in `read`, `write`, `edit`
and `bash` are registered by `tau_exec`'s own `setup_executor` and take exactly
this path.

`render_call` and `render_result` leave `AgentTool` registration and are
registered by tool name in `setup_frontend`. They are callables over plain data
(arguments, result), so a frontend in another process can run them given only
what already crosses the RPC boundary. The built-in tools' renderers stay in
`tau_coding`, registered the same way.

The three parts of one extension share no Python objects once they are in
different processes, and must not rely on sharing any when they happen to be in
one. They communicate through channels that already carry plain data: tool
arguments and results (`details`), partial results, custom messages and their
`details`, and the events bus (a frontend gets a read-only subscription to named
channels).

### 8.3 Where each extension source may run

| Source | `setup_loop` | `setup_executor` | `setup_frontend` |
| --- | --- | --- | --- |
| built-in | yes | yes | yes |
| installed package | yes | yes, if installed in the executor's environment | yes |
| user directory, explicit `-e` path | yes | yes; the loop ships the source to the executor | yes |
| **project-local** (code in the workspace) | **never called** | yes | **never called** |

The last row is decision D10, and it holds in every placement: for a
project-local extension the loader calls `setup_executor` and nothing else.
Project extension code is sandbox code, so it runs where the sandbox is. A
project extension that wants a prompt section or a renderer cannot have one; it
can publish tools, and tool specs carry a prompt snippet and guidelines. In
`in_process` placement the executor is the loop process, so a project
extension's `setup_executor` still executes on the host there, and project trust
(`project_trust.py`) remains the gate, as today.

Shipping user-directory extension source to an executor sends trusted code into
a less trusted place, which is the safe direction. The executor must never send
extension code the other way.

### 8.4 What the code forced, and how it was settled

**Some tools belong to the loop** (decided, D19). The `agent`,
`get_subagent_result`, `steer_subagent` and `stop_subagent` tools create and
drive child `CodingSession`s with provider objects, and core's own `history`
tool reads the session file. None of that can run in an executor. `setup_loop`
therefore has `register_tool`, for tools that need loop state and reach the
workspace only through `ctx.workspace`. The rule for extension authors: a tool
is executor-placed if it could run with no knowledge of the session, and
loop-placed otherwise.

**`prepare_arguments` may return an awaitable** (decided, D19). The agent loop
calls `tool.prepare_arguments(call.arguments)` synchronously and then validates
the result against the schema (`tau_agent/loop.py`, around line 611). A proxy
tool cannot make a remote call from a synchronous function, and cannot skip the
step, because validation of the unprepared arguments may fail where preparation
would have repaired them (`edit` relies on this). So the loop awaits the
preparer's result when it is awaitable. This is the one change to `tau_agent`.
The proxy's preparer calls `Executor.prepare_arguments`, and costs a round trip
only for tools whose spec says `has_prepare`.

**Removing `setup()` is a migration, and it comes first** (decided, D9). It
lands as phase P0e, inside P0a and before any built-in tool moves, because the
built-in tools move *onto* `setup_executor` (section 12). What has to change in
this repository, found by `grep` for `def setup(` and by reading the loader:

| # | What | Where | Count |
| --- | --- | --- | --- |
| 1 | the loader and runtime | `extensions/loader.py`: `EXTENSION_ENTRY_ATTRIBUTE` (18), `_load_extension` (367), `_load_package_extension` (414), `_checked_setup` (443); `extensions/runtime.py`: `_setup_extension` (471), `register_tool` (571), `render_tool_call` (753), `render_tool_result` (783) | 2 modules |
| 2 | built-in extension | `src/tau_coding/extensions/builtins/llama_cpp/__init__.py` (providers and a local backend: `setup_loop` only) | 1 |
| 3 | vendored extension | `vendor/tau-subagents/src/tau_subagents/extension.py` (loop tools, hooks, commands, renderers, widgets: `setup_loop` and `setup_frontend`) | 1 |
| 4 | example extensions | `examples/extensions/`: `ask_user_question.py`, `hello_tool.py`, `permission_gate.py`, `prompt_section.py`, `sidebar_status.py`, `structured_output.py` | 6 |
| 5 | packaged copies of the examples | `src/tau_coding/data/examples/extensions/` (the same, without `permission_gate.py`) | 5 |
| 6 | test fixtures | inline `def setup(` extension sources in `tests/test_extensions.py`, `test_coding_session.py`, `test_extension_installer.py`, `test_extension_providers.py`, `test_package_extensions.py`, `test_project_trust.py`, `test_template_tokens.py`, `test_tool_turn_extensions.py` | 92 in 8 files |
| 7 | user documentation | `website/content/guides/extensions.md` and its packaged copy `src/tau_coding/data/docs/extensions.md` | 2 |

That is 13 extension modules, 92 test fixtures and 2 documentation pages.
Historical notes under `dev-notes/` that show `setup(tau)` describe the phase
they were written in and are not rewritten; the phase 21 extensions note gets a
pointer to this one.

Two details of the migration:

- **Package extensions.** An installed distribution declares an extension in the
  `tau_coding.extensions` entry-point group as `name = "package.module:setup"`,
  a reference to the function. With three functions, the reference becomes the
  module (`name = "package.module"`) and the loader reads the three names from
  it, as it does for a file. A declaration that still names a function is
  refused with a diagnostic.
- **A module that has only `setup()`** is not loaded. The diagnostic names the
  extension, says that `setup()` is no longer an entry point, and points at the
  guide. There is no fallback, no manifest declaration and no compatibility
  mode: an in-process run that accepted `setup()` would be the one configuration
  in which an extension's use of `Path` and `subprocess` on the workspace went
  unnoticed.

This is a breaking change for every third-party extension, accepted. Porting a
typical extension means moving its tool functions under `setup_executor` and
replacing `ctx.cwd` with the call's workspace, moving hooks and prompt sections
under `setup_loop`, and moving renderers and widgets under `setup_frontend`.

### 8.5 Children

A sub-agent session today constructs its own `ExtensionRuntime` and re-runs
every extension's `setup()` (which is why `nesting.py` keeps its depth in a
`ContextVar` on a synthetic shared module). With per-environment entry points, a
child session re-runs **only `setup_loop`**. It does not start a new executor or
re-run `setup_executor`; it reuses the specs the executor already published and
binds them to the child's workspace handle (the parent's, or a fork). Parent and
child tool pools are then identical by construction, which is what a fork's
shared prompt cache depends on, and creating a child costs no executor round
trips beyond `fork`.

### 8.6 Several workspaces per loop

Decided (D24): one loop may hold more than one workspace at a time, for example
the project on the host and a build container, or two repositories.

- **Each executor publishes its own tools.** A workspace comes with the executor
  it was obtained from, and that executor's `tool_specs()` are the tools that
  act on it. Two executors may publish different sets: one may have an extension
  the other lacks, or a different shell and so a different `bash` description.
- **The loop keeps a routing table.** When a workspace attaches, the loop
  allocates a model-facing name for each tool its executor published and records
  `name -> (workspace, executor tool)`. A tool call from the model is routed by
  looking its name up. **The loop never parses a name**: the name is
  presentation, and everything the loop needs to know is in the table entry.
  Loop-placed tools have entries too, with no workspace.
- **How names are allocated.** One workspace is the **primary**. Its tools keep
  their plain names: `read`, `bash`. Every other workspace has a short name, and
  its tools get that name as a prefix, joined by a separator that providers
  accept: `build__read`, `build__bash`. Provider tool-name rules commonly allow
  only letters, digits, underscores and hyphens, with a length limit, so the
  separator is `_` or `__` (the double form reads better beside tool names that
  already contain underscores; since nothing parses it, either works), and each
  allocated name is checked against the active provider's character set and
  length when it is allocated.
- **Collisions are detected at attach.** If an allocated name equals one already
  in the table, whether a plain name, a loop-placed tool or another workspace's,
  the attach fails with a diagnostic naming both, and the user picks a different
  workspace name. Nothing is silently renamed.
- **Why plain names for the primary.** One workspace is the common case, and
  with one workspace the tool names, the tool section of the prompt and every
  recorded session are exactly what they are today.
- **The session log records the table entry,** not only the name: the workspace
  and the executor tool beside the model-facing name, so that a transcript can
  be read and replayed without knowing how names were allocated that day.
- **Loop-placed tools are not prefixed.** There is one `agent` tool. A
  loop-placed tool that acts on a workspace takes the workspace's name as an
  argument where it needs one, and defaults to the primary.
- **What else follows the primary:** `!cmd`, resource discovery (project
  context, skills, prompt templates), project trust, the working directory named
  in the system prompt, and the session's label in the index. The system prompt
  gains a short section listing the other workspaces by name and root, only when
  there are any.
- **Hooks and guards get the entry.** A `tool_call` hook event carries the
  executor tool name and the workspace name as separate fields, taken from the
  table, beside the model-facing name. A hook written for `bash` matches on the
  executor tool name and chooses whether it cares which workspace.

Alternatives considered for telling tools on different workspaces apart, and why
each was rejected:

- **A `workspace` argument on every tool.** Attaching a workspace would change
  the schema of every tool, which invalidates the prompt cache; it works only if
  every executor publishes an identical tool set; and models forget an argument
  that is optional most of the time.
- **The workspace as part of the path** (`build:/src/main.c`). That is a syntax
  the loop would have to parse out of arguments, and it is awkward for `bash`,
  whose commands are not paths.
- **An "active workspace" switch.** It makes every tool call depend on hidden
  state, and models lose track of which workspace is active.

What remains open:

- **Choosing and changing the primary.** The primary is the workspace the
  session was started in. Whether it can be changed during a session, and what
  that does to resources already loaded from the old one, is undecided; the
  simplest rule is that it cannot.
- **Attaching mid-session and the prompt cache.** Adding a workspace adds tools
  and a prompt section, which changes the tool section of every later request
  and so invalidates the provider's prompt cache from that point, once. So does
  detaching. Whether attachment should be limited to session start, or deferred
  to the next compaction, needs a measurement of what it costs.
- **Sub-agents.** Whether a child inherits all of its parent's workspaces or
  only the one it was given, and how `fork` applies when there are several.
- **Trust.** Project trust is decided per workspace; what a session does with an
  untrusted secondary workspace (attach it with executor extensions disabled, or
  refuse) is undecided.

### 8.7 Later additions this design must not block

Decided (D25): a project-local extension can publish tools and nothing else
(section 8.3), and nothing more is designed for it now. The expectation is that
the executor's interfaces grow as concrete needs appear. This section does not
design those additions. It checks this design against the likely ones for
anything that would make them hard to add, and says what, if anything, has to be
true now.

**Local MCP servers** are the large near-term case: a project names a server (a
command to start, or a socket to connect to) whose tools the model should have.
Tau has no MCP support today.

| Question | How it fits |
| --- | --- |
| Where does the server run? | Executor side, next to the workspace. A project's server command is project content, so by the rule of section 8.3 it is started only by the executor, in every placement, and only behind project trust when in-process. An MCP client inside `tau_exec` starts it with the daemon's own process code (stdio) or connects to it (a socket inside the sandbox). The server's lifetime is the connection's, so it survives a link flap (section 7.9) and dies at teardown. The loop never speaks MCP to it. |
| How are its tools published? | As `ToolSpec`s from that executor, alongside the built-in and extension tools, through `tool_specs()`. The loop's routing table (section 8.6) allocates their model-facing names like any others. Nothing in the loop knows a tool came from MCP. |
| How do names map? | An MCP tool name is unique only within its server, so the executor tool is the pair of server and tool. That is fine because an executor tool name is opaque to the loop and is never sent to a provider; only the allocated name is, and allocation already checks the provider's character set, length and collisions. |
| How do schemas and results map? | MCP's `inputSchema` is JSON Schema, as `ToolSpec.parameters` is. `description` maps directly. `changes_workspace` defaults to true unless the server's read-only hint says otherwise; `has_prepare` is false. Text and image content map to `TextPart` and `ImagePart`, structured content to `details`, `isError` to `is_error`. Content kinds with no part type today (audio, resource links) would be rendered as text until a part type exists. |
| Requests, notifications, cancellation? | These stay between the executor and the server. One `call_tool` on the wire becomes one `tools/call` request. A `CANCEL` cancels the handler, whose cleanup sends MCP's cancellation notification. Progress notifications become partial results on the call's `updates` sink. MCP's own version negotiation is between the executor and the server and is unrelated to the exact match of section 7.10. |
| A tool list that changes while running? | `tool_specs()` is one call at connect. A changing list needs a subscription, `watch_tool_specs(sink)`, which is the same shape as `watch_jobs`. The routing table then gains and loses entries after attach, by the mechanism, and at the prompt-cache cost, of attaching a workspace mid-session. |
| Server-initiated requests (sampling, elicitation, roots)? | The wire is symmetric: either side can call a capability the other hosts. The loop would hand the executor a capability with `sample` and `elicit` methods. Roots are answered by the executor itself, from its workspace. In `container` and `vm` placements sampling is a sandbox spending the user's model budget and elicitation is a sandbox prompting the user, so both are authority the loop grants deliberately, off by default, with limits, and never ambient. |
| A server that needs the network or credentials? | The network is the sandbox's network policy, set from outside, and is not this design's concern. Credentials are: an executor holds none (section 5). Either the user chooses to send a specific secret into the sandbox as the server's environment (an explicit, per-server grant), or the server is run on the loop's side. A loop-side MCP server (user-configured, or remote over HTTP) is a source of loop-placed tools with entries in the same routing table; it does not see the workspace's files. |

**Data-only executor contributions and event subscriptions.**

- *Declared prompt contributions.* A method that returns text for the prompt is
  ordinary data from the executor. It is untrusted in the same way and to the
  same degree as the project context files the loop already reads from the
  workspace, and it must be stable across turns for the prompt cache. Adding a
  method costs nothing in compatibility, because loop and executor are always
  the same build (D23).
- *Workspace event subscriptions.* Two forms. A reaction that stays inside the
  executor, such as formatting a file after an edit, is a hook that executor
  code registers on executor operations. It fits well because `edit_file` is
  already one executor-side operation (section 6.1): the hook runs inside it,
  under the per-path lock, and the result the loop receives describes the file
  as the hook left it. A subscription the loop consumes, such as file-change
  events, is a sink passed to a `watch_` method, as `watch_jobs` is.

**What this requires of the design now.** No change to the wire, to the
`Workspace` or `Executor` interfaces, or to the phases. Three properties the
design already has must be kept as it is built, and are recorded in section 13:

1. An executor tool name is opaque to the loop, and never assumed equal to a
   model-facing name. The routing table gives this.
2. The routing table can gain and lose entries after a workspace has attached.
   Nothing may assume the set of specs is fixed for the life of a connection.
3. An executor reaches the loop only through capabilities the loop handed it.
   There is no general "call the loop" channel to which sampling or elicitation
   could later be attached without a decision.

Everything else in this section is future work: the MCP client in `tau_exec`,
its configuration and trust prompts, `watch_tool_specs`, the sampling and
elicitation capability and its policy, new content part types, executor-side
operation hooks, and prompt contributions.

## 9. tau-subagents migration (P0b)

### 9.1 What moves where

| Concern | Today | After P0b |
| --- | --- | --- |
| child session's directory | `CodingSessionConfig(cwd=child_cwd)` at `extension.py:1247` | `CodingSessionConfig(workspace=handle)`; `handle` is the parent's or a fork |
| worktree isolation | `worktree.py`, `git` through `subprocess.run` in a thread | `ctx.workspace.fork(kind="worktree")`, `conclude()`; the module is deleted |
| detached jobs | `job_run.py` forks and supervises; `jobs.py` reads a registry under the Tau home | `start_job`, `Job`, `reclaim_job`; the registry and supervisor live in the workspace implementation |
| job notifications | `jobs_watch.py` polls the registry directory | `watch_jobs` stream; the diffing of "appeared" and "finished" stays in the extension |
| project-scope memory | `memory.py` reads and creates `<cwd>/.tau/agent-memory*/` | through `ctx.workspace`; user scope stays a host path |
| project agent types and settings | `agents.py`, `settings.py` read `<cwd>/.tau/agents/*.md`, `subagents.json` | project files through `ctx.workspace.read_files`; user files stay host paths |
| child prompt environment block | `prompts.py` runs `git` twice | `ctx.workspace.exec`, or dropped in favour of `WorkspaceInfo` |
| schedule store | `schedule_store.py` keeps a per-session file and a pid lock in `<cwd>/.tau/subagent-schedules/` | moves to the Tau home (decided, 9.3) |
| transcripts, output files | host files under the Tau home | unchanged: loop state |
| external agents | `external.py` tails another process's session file | unchanged: a loop-host concern |

The `external.py` case deserves a sentence. It follows agents that an outside
host harness runs as separate `tau` processes and announces on `tau.events`, by
reading their session transcripts from disk. Session files are loop state, the
reader runs in the loop, and nothing about it touches a workspace. It stays as
it is. If those external processes later run in sandboxes of their own, their
transcripts stop being readable host files and the announcement will need to
carry a `SessionClient` capability (P3) in place of a path.

### 9.2 Two child-session details

- **Skills pinned to the parent.** For `skills: true`, the child's
  `resource_paths` are built from the *parent's* cwd, so that a child in a
  worktree still discovers the parent tree's skills
  (`inherited_resource_paths`). With handles, the child config needs a second,
  optional handle: `resources_workspace`, defaulting to `workspace`.
- **Private reach-ins.** The extension sets `session._runtime_provider_config`
  and filters `session._harness.config.tools` after load (`extension.py` around
  lines 1290-1312). These are loop-side and unaffected by this design, but P0b
  touches the same lines; `allowed_tool_names` already exists for the second and
  should replace it in passing only if the diff stays atomic.

### 9.3 A state file that cannot stay where it is

`schedule_store.py` keeps `<cwd>/.tau/subagent-schedules/<session-id>.json` and
guards it with a lock file holding a pid, tested with `os.kill(pid, 0)`.

**Decided (D14):** in P0b the store moves under the Tau home, beside the
transcripts. The old location is read once, on first load of a session that has
no store at the new one, and its schedules are carried over; after that the
project-directory file is never read again. The reasons:

- **It is loop state.** The file is keyed by session ID, written only by the
  loop, and read only by the loop's scheduler. Nothing in the workspace uses it.
- **A hostile workspace could plant schedules.** A schedule is a prompt the loop
  will run later. If the store is a file the sandbox can write, anything running
  in the sandbox can add a schedule and the host loop will execute it as if the
  user had asked: a prompt injection that persists across turns and across
  sessions. Loop state that causes the loop to act must not be writable from the
  executor.
- **The pid lock means nothing across pid namespaces.** `os.kill(pid, 0)` on the
  host tests a different process table from the one a container wrote the pid
  in, so the lock would be wrongly judged stale, or wrongly judged held.

The one-time migration read is itself a read of workspace-writable data, so it
happens only in `in_process` placement, where the workspace is already trusted
to the degree project trust allows. In a split placement an old store is ignored
with a diagnostic.

This departs from the project-directory layout the extension inherited for Pi
parity. The divergence decision (D12, section 9.4) allows it.

**As built (P0b).** The store is `<Tau home>/subagent-schedules/<session>.json`,
with a lock file beside it that is locked with `flock`, in a directory made
`0o700`. Carrying over is done in this order so that it may be repeated and may
be interrupted: nothing happens if the new store exists; the old file is read
through the workspace (16 MB at most) and parsed; under the store's lock, and
after a second look for the new store, the schedules are written to a temporary
file, synced, and renamed into place. The old file is never changed or removed,
so a crash at any point loses nothing and the next start tries again; "never
read again" holds because the new store then exists. An old store that cannot be
read or parsed, one found in a split placement, and one in a project that is not
trusted are each reported to the user as a warning at session start and left
alone. Project trust is required because the old file is a prompt the loop would
run, and `in_process` placement alone does not make a planted file the user's.
The first start of a session writes a store whatever it found, empty when
nothing was adopted, so the old location is read on one start only and the
warning is given once. A project trusted afterwards does not have its old
schedules brought in.

### 9.4 Permanent divergence of the vendored copy

Today `vendor/tau-subagents/` is a squashed `git subtree` of a branch of the
tau-subagents repository, updated with
`git subtree pull --prefix vendor/tau-subagents <remote> <branch> --squash`
([packaging note](../fram-packaging.md)). The upstream extension keeps guards so
that one source tree runs on several Tau releases (a rough count finds two dozen
`hasattr`, `getattr` and `__dataclass_fields__` probes, such as
`report_tool_options` and the `refresh_system_prompt` check), and keeps parity
with pi-subagents where it can.

Decided (D12): if those constraints get in the way, the vendored copy becomes a
fork that diverges for good, but one compatibility seam is tried first. The seam
has two parts. The module defines the three new entry points *and* keeps its
`setup()`, which this Tau never calls and an older Tau still does. And a single
helper returns `ctx.workspace` when it exists and a local shim over `Path` and
`subprocess` when it does not, so the rest of the extension is written once
against the workspace interface. P0e and P0b are where this is tested. If the
seam holds, upstream compatibility survives and nothing changes in the process.
If the conversion needs behaviour that older Tau lacks in more than those two
places, diverge. What divergence implies:

- `git subtree pull` stops being the update path. The last pulled upstream
  commit is recorded once, in the packaging note, as the fork point.
- Upstream fixes arrive by hand: `git format-patch` in the upstream repository,
  applied here with `git am --directory=vendor/tau-subagents`, or
  re-implemented. Expect most to conflict once `extension.py` is split by
  placement.
- `git subtree push` back upstream is no longer meaningful. A fix that upstream
  should have is sent as an ordinary patch against upstream's tree.
- The compatibility guards and the minimum-version statement in the vendored
  README are deleted, and the README says the copy runs only with the Tau it
  ships in.
- The vendored tests become this repository's responsibility in full, and the
  lint and wrap exemptions for `vendor/` should be reconsidered, since "the code
  keeps its own style" was a courtesy to a tree that would be merged again.
- Whether the directory should then move out of `vendor/` (it is no longer
  vendored in any useful sense) is a follow-up, not part of P0b.

**Verdict (P0b): diverge.** The seam did not hold. The review of P0b's first
part counted at least five places where the converted extension needs behaviour
that older Tau lacks, against the two the seam allowed for:

1. the workspace's jobs (`start_job`, `list_jobs`, `watch_jobs`, and in part 2
   `persist`, `reclaim_job` and `sweep_jobs`), which the jobs tool, `/jobs` and
   the finish notices are now written against;
2. the workspace's file calls, which the project's agent types, settings and
   memory are read through (rows 10 to 12);
3. command handlers that answer with a coroutine, which `/jobs` and `/agents`
   need because their answer is the workspace's to read;
4. the extension's own session entries read back (`tau.context.entries`), which
   is how a job started in an earlier session is found;
5. a prompt section set after load (`tau.set_prompt_section`), which carries the
   project's agent types now that they cannot be read while the extension loads.

The second part of the seam, a local shim over `Path` and `subprocess` standing
in for `ctx.workspace`, was never written: a shim for jobs would have been a
second implementation of `tau_exec.jobs`, kept in step by hand. So the
consequences above apply as of P0b part 2:

- The fork point is upstream commit `e327c586`, recorded in the [packaging
  note](../fram-packaging.md) with the hand-patch procedure.
- Removed from the extension: `setup()` and the `own_renderers` switch that
  served it, the `report_tool_options` probe of `AgentTool`, the
  `refresh_system_prompt` checks, the fallback for a Tau without project trust,
  the `getattr` readings of `tau.events` and of the context's `thinking_level`,
  and with them the tests that simulated an older Tau or skipped on one. One
  test went with them that had only ever been skipped here, for a "thinking-off
  twin" this Tau does not have.
- Left in place: `getattr` used as duck typing on events, messages and UI
  bridges, which is not a version check; `sub_agent_role(agent_listed=...)`,
  which an append-mode prompt still needs; and the Pi-parity wording in comments
  that explains where a behaviour came from.
- The vendored README says the copy runs only with the Tau it ships in.
- The lint and wrap exemptions for `vendor/` and the directory's name are left
  as they are, as follow-ups outside P0b.

## 10. Inventory

Every place found, by `grep` and by reading, that touches the workspace or
starts a process. "Host" in the last column means the code stays on plain
`pathlib` because it reads loop-host state.

### 10.1 P0a: core (`src/tau_coding/`), 32 items

Tools and processes (14):

| # | Where | What it does today | Becomes |
| --- | --- | --- | --- |
| 1 | `tools.py:342` `create_coding_tools` | builds four tools closed over `cwd` | executor-published tools in `tau_exec`, proxied per session (6.3) |
| 2 | `tools.py:371` `create_read_tool_definition`; `ReadOperations` (205), `_validate_local_read_path` (302), `_local_file_size` (309), `_local_read_prefix` (313) | synchronous reads on the event loop | the `read` tool moves to `tau_exec`; `ReadOperations` is removed |
| 3 | `tools.py:618` `create_write_tool_definition` | `mkdir` and `write_text` under a lock | the `write` tool moves to `tau_exec`, over `write_file` |
| 4 | `tools.py:676` `create_edit_tool_definition` | read, apply, write under a lock; diff in the loop | the `edit` tool moves to `tau_exec`, over `edit_file` |
| 5 | `tools.py:790` `create_bash_tool_definition` | `asyncio.create_subprocess_shell` (841, 851) | the `bash` tool moves to `tau_exec`, over `exec` |
| 6 | `tools.py:60` `_resolve_posix_shell` | picks bash or the system shell on the host | executor-side; reported in `WorkspaceInfo` |
| 7 | `tools.py:992` `_communicate_with_cancellation`, `1438` `_kill_process_tree` | timeout, cancel, `os.killpg` | inside `LocalWorkspace.exec` |
| 8 | `tools.py:1226` `_path_arg` | `expanduser` and join with `cwd` on the host | moves with the tools; resolution by the executor |
| 9 | `tools.py:300` `_file_locks`, `1454` `_FileLockContext` | per-path asyncio locks in the loop process | executor-side |
| 10 | `session.py:3848` `run_terminal_command` | builds a fresh `bash` tool for a `!cmd` | `exec` on the primary workspace |
| 11 | `session.py:5280` `_default_tools`; callers at 850-864 and 3089-3119 | passes `config.cwd` to the tools | builds proxies from the executor's published specs |
| 12 | `guards.py:615` in `_tool_run_as_command` | `shutil.which` against the host `PATH` | `which`, cached per session; the guard itself stays in the loop |
| 13 | `line_anchors.py` (whole module); imported at `tools.py:42` and `tool_buffers.py:36` | row anchors and long-line wrapping | moves to `tau_exec.line_anchors` (6.3) |
| 14 | `image_processing.py` (whole module); imported at `tools.py:34`; `_omitted_image_result` (`tools.py:585`) | resizes and re-encodes images in the loop | moves to `tau_exec`; driven by `ModelHints` |

Workspace reads during session setup (10):

| # | Where | What it does today | Becomes |
| --- | --- | --- | --- |
| 15 | `context.py:21` `discover_project_context_with_diagnostics`, `44` `_context_file_candidates`, `65` `_find_project_root` | walks ancestors for markers and `AGENTS.md` | project candidates through `read_files`; user-level file stays host |
| 16 | `skills.py:210` `_load_skills_from_dir_with_diagnostics`, `279` `_load_skill` | scans skill directories | project directories through the workspace |
| 17 | `prompt_templates.py:231`, `281` | scans prompt directories | same split |
| 18 | `resources.py:191` `_discover_system_prompt_file`, `258` `_discover_append_system_prompt_files` | reads `SYSTEM.md`, `APPEND_SYSTEM.md` | project-level files through the workspace |
| 19 | `resources.py:50` `TauResourcePaths` | one object listing host and project directories as `Path` | split into host paths and `WsPath`s |
| 20 | `session.py:6336` `_load_session_resources` | synchronous; the one caller of 15-18 | async; one batched read |
| 21 | `project_trust.py:143` `canonicalize_project_path`, `172` `ProtectedResourceDetector` (180-287), `500` `ProjectTrustCoordinator.resolve` | resolves and globs the project to count protected inputs | detection through the workspace; the trust store stays host; the key gains the workspace ID. **P2a**: unchanged, since both placements share the host's files and are keyed by host directory; the lasting key for a workspace that does not comes from the descriptor in P2b |
| 22 | `extensions/loader.py:79` `extension_dirs`, `275` `_discover_in_dir`, `303` `_manifest_entries`, `367` `_load_extension` | finds and imports project extension code in the loop, and calls its `setup()` | three entry points (P0e, 8.4); for project code only `setup_executor` (8.3). **P2a**: in `local_process` the daemon finds and imports a project's extensions, by rules shared with the loop's loader (`tau_exec.extension_discovery`); the loop never reads them |
| 23 | `session.py:1615-1651` `_buffer_result`, `outputs_dir`; the `read` exception at `session.py:1584`; `tool_buffers.py:609` `_write_buffer`, `617` `_write_output` | saves outputs beside the session file, except `read` results, and tells the model to `read` them | saved for every tool; the marker names the executor's copy (10.3) |
| 24 | `session.py:5656` `_resolve_export_destination` | writes an export into `cwd` | host directory by default; into the workspace only on request |

Frontend code that reads the workspace (6):

| # | Where | What it does today | Becomes |
| --- | --- | --- | --- |
| 25 | `tui/autocomplete.py:184`, `224`, `295` `_iter_file_reference_paths`, `323` `_shell_path_completions` | walks the tree synchronously on a keypress | an index refreshed in the background through `list_dir` and `glob` |
| 26 | `tui/file_drop.py:64` `_token_to_path` | tests that a dropped path exists on the host | host check kept; a split placement must copy the file in or refuse |
| 27 | `tui/widgets.py:3348` `_git_branch`, `3370` `_git_head_stamp`, `3392` `_read_git_branch` | stats `.git/HEAD` and runs `git` with a 0.5 s timeout | `exec`, refreshed off the render path |
| 28 | `tui/app.py:1564` `_read_sidebar_file` and its atomic write (1612) | edits context files in place | **done in P3**: through the session's client, which uses the workspace for project files |
| 29 | `tui/app.py:7247`, `7271` | reads and writes a prompt template's source | **done in P3**: same |
| 30 | `tui/app.py:4919` `_reload_session_themes`, `9730` | loads project theme files | **done in P3**: through the session's client |

Session identity (2):

| # | Where | What it does today | Becomes |
| --- | --- | --- | --- |
| 31 | `CodingSessionConfig.cwd` (`session.py:443`), `CodingSession.cwd` (965), `ExtensionContext.cwd` (`api.py:893`), `BoundSession.cwd` (`runtime.py:112`), `SessionInfoEntry(cwd=...)` (647), session-index calls keyed on `cwd` | a host `Path` used as both a place and a label | **moved to P2a**: a label derived from `WorkspaceInfo`, stored with the workspace descriptor. **P2a**: the index records a `WorkspaceDescriptor` (placement, root) and keeps `cwd` as its label; `ExtensionContext.workspace_label` replaces the vendored copy's `context.cwd` reads. `CodingSessionConfig.cwd`, `SessionInfoEntry(cwd=...)` and the TUI's uses stay host paths |
| 32 | `cli.py:329` `--cwd` and its defaults (655, 675, 722) | chooses the directory | joined by `--workspace` in P2. **P2a**: `--workspace in-process\|local-process` and the `workspacePlacement` setting |

Stays host-side and is **not** converted: `updater.py` and
`extension_installer.py` (they run `uv` and `git` on the host's own
installation), `local_backends.py`, credentials and OAuth, the catalog and model
stores, `session_manager.py`, `session_recall.py` and the `history` tool,
`paths.py`, and the trust store's own files. `rpc.py` touches the workspace only
through `run_terminal_command` (row 10).

One candidate named when this work was scoped does not exist: core Tau puts no
git status in the system prompt. The only git status in a prompt is the
sub-agent environment block (10.2, row 13), and the only other git call is the
sidebar branch label (row 27).

**Rows moved out of P0a.** Four rows were not converted in P0a. Until P2 every
workspace is local and shares the host's files, so routing these through it
would change no behaviour, and each needs something a later phase brings. Rows
28 to 30 were first assigned to P2b and are built in P3, whose in-process half
needed the TUI's last host file access gone.

- Row 28, the sidebar editor. A resource (`Skill`, `PromptTemplate`,
  `ProjectContextFile`) carries a path and nothing that says whether the file is
  the host's or the workspace's, so the conversion needs an origin marker on
  each. The editor's save is an atomic compare-and-replace that keeps the file's
  mode and its link; `Workspace.write_file` is a plain write, so the workspace
  needs an equal of that save first. P3.
- Row 29, the template editor. The same origin marker, and the same save. P3.
- Row 30, themes. Theme loading is synchronous and fills a registry shared by
  the whole process; reading a project's themes from a workspace makes it
  asynchronous at each of its call sites. P3.
- Row 31, `cwd` as a label. The label is to be stored with the workspace
  descriptor, which P2a adds to the session index. Until then `cwd` stays the
  host `Path` it is. P2a.

Row 32, `--cwd`, is not among them. Its row always had `--workspace` join it in
P2, and P0a changes nothing about it.

The source-lint test lists these host uses by row, so its list shrinks as they
are converted.

**Where P0a part 3 was built differently.**

- Row 19. `TauResourcePaths` is kept, with its `cwd`, beside the new
  `ProjectResources` that holds the workspace's paths: the vendored
  tau-subagents builds a `TauResourcePaths` until P0b. Directories of a
  workspace are told apart by their path as written, with no link followed, so
  context files there are also told apart by content.
- Row 21. The stored trust key does not gain the workspace ID. A
  `LocalWorkspace` takes a new ID each time it is made, so a key holding it
  would ask again on every run. A workspace that shares the host's files
  (`in_process`, `local_process`) is keyed by its root as a host directory,
  links followed, in the store as it was. Any other gets a decision for the run
  only, which is never saved; a lasting key for those waits for the descriptor
  in P2a. Project extensions, which are still imported from the host, load only
  when the workspace's root is the session's host directory.
- `PathMap` (10.3). Only the identity map exists, and it reaches skills alone:
  `Skill.workspace_path` and `Skill.model_path`. Core names no transcripts, so
  that half, and the map's place on `ExtensionContext`, wait for P0b.
- Row 27. The branch label no longer watches the host's `.git/HEAD`. It asks git
  through `exec` in the background, every five seconds for as long as the TUI is
  open, whether or not anything is drawn. A branch switched outside the session
  shows within about five seconds, where it used to show at the next redraw and
  never while Tau sat idle. Git is given five seconds to answer, not half a
  second.

### 10.2 P0b: tau-subagents (`vendor/tau-subagents/src/tau_subagents/`), 17 items

| # | Where | What it does today | Becomes |
| --- | --- | --- | --- |
| 1 | `extension.py:1121` `_execute`, lines 1168-1176 | reads `context.cwd`, creates a worktree | `ctx.workspace.fork` |
| 2 | `extension.py:1247` `CodingSession.load(CodingSessionConfig(cwd=...))` | child gets a directory | child gets a handle |
| 3 | `extension.py:1073` `_cleanup_worktree`; prune at 995-998 | commits, branches, removes | `conclude`; prune moves into the workspace |
| 4 | `worktree.py:48` `create_worktree`, `53` `cleanup_worktree`, `58` `prune_worktrees`, `141` `_git` | `subprocess.run(["git", ...])` | moves into `LocalWorkspace.fork`; module deleted |
| 5 | `job_run.py:59` `spawn`, `135` `supervise_async`, `205` `spawn_detached`, `297` `kill_job`, `316` `wait_for_finish`, `345` `main` | forks, supervises, signals process groups | `start_job` and `Job`; the `tau-job` CLI becomes a client |
| 6 | `jobs.py:124` `JobStore`; `375` `_pid_is_alive`, `391` `read_cmdline` | file registry, pid liveness, `/proc` check | executor-side registry |
| 7 | `jobs_watch.py:41` `JobWatcher` (poll loop 146-172) | polls the registry directory | subscribes to `watch_jobs` |
| 8 | `jobs_tool.py:131-143`, `194`, `214`, `671`; `625` `_session_cwd` | spawn, wait, kill, tail; anchors a relative cwd | calls on `Job`; cwd resolved by the executor |
| 9 | `extension.py:2129-2136`, `2645-2664` | constructs `JobStore` and `JobWatcher` | uses `ctx.workspace` |
| 10 | `memory.py:49` `resolve_memory_dir`, `67` `read_memory_file`, `127` `_prepare_memory_blocking` | reads and creates memory directories | project and local scopes through the workspace |
| 11 | `agents.py:88` `load_agent_definitions` | globs user and project agent files | project files through the workspace |
| 12 | `settings.py:63` `load_subagent_settings` | reads user and project JSON | same split |
| 13 | `prompts.py:209` `detect_environment`, `223` `_git_status_line`; `125`, `130`, `135` skill helpers | runs `git`; builds `TauResourcePaths` from a cwd | `exec` or `WorkspaceInfo`; handle-based resource paths |
| 14 | `schedule_store.py:84` `resolve_store_path`, `101` `_acquire_lock` | session state and a pid lock in the project directory | moves to the Tau home (decided, 9.3) |
| 15 | `fork.py:87` `build_fork_entries` | stamps `SessionInfoEntry(cwd=...)` | stamps the workspace label |
| 16 | `extension.py:645`, `667`, `706-714`, `2163`, `2651`, `2730` | reads `tau.context.cwd` or `Path.cwd()` | `ctx.workspace` or its cached info |
| 17 | `output_file.py:47` `output_file_path` and the notification text | host transcript path the parent is told to `read` | see 10.3 |

Unchanged: `external.py` (9.1) and `nesting.py` (the depth is a property of the
loop process; an executor-placed tool has no way to read it and no need to).

**Where P0b part 2 was built differently.**

- **Rows 10 to 12: what is read where.** The user's files stay host paths under
  the Tau home. The project's are read with `read_files` and `list_dir`, by a
  path relative to the workspace root (`.tau/agents`, `.tau/subagents.json`,
  `.tau/agent-memory*/`), each capped at 1 MB. All three loaders are coroutines.
- **Row 10: a project memory directory is not created.** The interface has no
  `mkdir`, and `write_file` makes parent directories, so the child is told the
  path and its first write makes it. The path it is told is absolute, under the
  workspace's root. A memory directory that is a symbolic link is refused in
  every scope, checked for the project scopes by listing the parent.
- **Row 11: project agent types leave the tool description.** The description is
  built while the extension loads, before a session is bound and so before there
  is a workspace to read. It lists the built-in and the user's types. The
  project's are read at each session start and put in a prompt section, "Project
  agent types". This removed the `Path.cwd()` read of row 16.
- **Row 12: settings are loaded once per session,** at session start or at the
  first tool call, whichever comes first. Before that the user's settings alone
  apply. Project trust is checked as before. A workspace that cannot be read
  leaves the user's settings in force.
- **Row 14** is as section 9.3 now records.
- **Row 16 and the exit criterion.** The vendored source has no `subprocess` and
  no `os.kill`: the schedule store's pid lock became `flock`. `context.cwd` is
  still read in three places, all for row 31 (P2a): to name a transcript's
  folder under the Tau home, to record the cwd in the transcript's header, and
  as the directory of a child session that has no fork. So "no `Path` built from
  a cwd" is **not met** in P0b. It is deferred to P2a, where row 31 replaces the
  transcript's host path. `job_run.py`, the `tau-job` command, passes a `cwd` it
  was given on its command line and runs on the machine that holds the registry.
- **A child session that can spawn** is given the "Project agent types" section
  when it is built, from its own workspace, because no `session_start` is
  emitted for a child.

### 10.3 Tool output, and host files the model is told to read

**Tool output** (decided, D20). Today a large result is saved beside the session
file, the model is shown a window of it, and a marker names the saved file so
the model can `read` or `grep` the rest. `read` results are the exception: they
are not saved, because the file is already on disk and the marker points at it
(`tool_buffers.py`, around line 200; `session.py:1584`). With an executor, the
saved file would be on the host and the model's `read` would run somewhere else.
The rule that replaces this, in every placement including `in_process`:

- **The executor returns the full output.** A `ToolOutcome` is never windowed,
  truncated or condensed by the executor. Output larger than one frame travels
  as a stream. Whatever bound a tool puts on its own output today (a command's
  output cap, a read's size limit) stays with the tool and moves with it.
- **The loop saves the complete raw output beside the session log, for every
  tool, `read` included.** The session's `.outputs` directory becomes a full
  record of what each tool returned, which is what debugging a session needs,
  and which a `read` result pointing at a file that has since changed could
  never give.
- **Windowing is one loop-side facility.** The output-window policy
  (`output_window` from the spec), the window itself, and condensing stay in
  `tool_buffers.py` and apply to every tool alike, built-in, extension or
  loop-placed.
- **The executor also keeps its own copy,** at a path it chooses under
  `WorkspaceInfo.state_dir`, a Tau-owned directory outside the project. It does
  so when the output is larger than `ModelHints.keep_copy_over_bytes`, which the
  loop sets from the model's inline budget, and reports the path in
  `ToolOutcome.kept_at`. **The marker shown to the model names that executor
  path,** so the model's `read` and `grep` work exactly as today. For the `read`
  tool the executor's copy is the file that was read, and `kept_at` is its path.
- A loop-placed tool's large output has no executor copy. The loop writes one
  through `write_file` under `state_dir` and names that.

The cost is stated plainly: a large output crosses the wire in full, and is
stored twice.

Executor copies are a cache, not a record. The executor may sweep old ones, and
a session resumed against a fresh sandbox finds its markers dangling. Because
the loop holds the complete copy, it can write a missing one back on demand;
whether it does so eagerly on resume, lazily when a read of a `state_dir` path
fails, or not at all is open (section 14).

**Host-only files** (decided, D21). Two kinds of file exist only on the loop's
host and yet are named to the model as things to open: **sub-agent transcripts
and reports**, written under the Tau home, and **user-scope skills**, whose
`SKILL.md` files and bundled scripts live under the Tau home while the model's
`read` and `bash` run in the executor. For these, and only these, the session
has a `PathMap`:

- it translates a host path to the `WsPath` under which the executor can read
  the file, and is consulted wherever prompt text or a result names one;
- user skill directories are copied under `state_dir` at connect, or mounted
  read-only when the container is created;
- a sub-agent transcript or report is copied in when the notification that names
  it is produced.

In `in_process` and `local_process` placements the loop and the executor see the
same filesystem, the map is the identity, and nothing is copied.

## 11. Track A: `tau serve`

### 11.1 What exists

`RpcServer.run()` (`rpc.py:189`) reads JSONL commands from stdin until EOF, then
cancels any run and closes the session. Events are written to stdout as they
happen and are not numbered. Extension dialogs are not part of the protocol yet
([Phase 28](../architecture/phase-28-rpc.md) lists the extension UI subprotocol
as deferred), so an RPC session uses a `StderrUiBridge`. The session's lifetime
is the pipe's.

### 11.2 The daemon

`tau serve` loads one `CodingSession` and listens on a Unix socket. The loop
outlives any connection. Each connection speaks the same Pi-compatible JSONL as
`--mode rpc`, so an existing client works against a socket unchanged, plus three
additions that a Pi client never sends and may ignore in events:

- every event and every response gains a monotonically increasing `seq`;
- an `attach` command, optionally carrying the last `seq` the client saw;
- a `control` command (below).

The `RpcServer` is split into a per-session core (dispatch, prompt tasks, the
held-prompt queue, an event log) and a per-connection transport (parse lines,
write lines). `--mode rpc` becomes the core with one stdio transport whose EOF
closes the session, so its behaviour does not change.

### 11.3 Attach, detach, replay

Durable history is the append-only session log, addressed by entry ID. What the
log does not hold is the stream of deltas for a message still being generated,
and events that are not entries (queue updates, tool progress).

- The core keeps a bounded in-memory ring of recent events with their `seq`.
- `attach` with a `seq` still in the ring replays everything after it and then
  continues live. This is the common case: a client that dropped for seconds.
- `attach` without a `seq`, or with one that has fallen out of the ring, gets a
  **snapshot**: the state `get_state` returns, the messages of the current
  branch, the partially streamed assistant message if a turn is in progress,
  pending dialog requests, and the `seq` from which live events follow.
- Detach is closing the connection. Nothing is cancelled.

A client can always fall back to the snapshot, so the ring is an optimisation
and its size is a tuning knob, not a correctness parameter.

### 11.4 Several clients

At most one attached client is the **controller**; the rest are observers.

- Observers may send read commands (`get_state`, `get_messages`, stats, tree)
  and receive every event.
- Only the controller may prompt, steer, abort, change the model or thinking
  level, compact, switch sessions, and answer extension dialogs.
- The first client to attach is the controller. `control` with
  `{"action": "take"}` succeeds if there is no controller, or if the current one
  has disconnected; with `"force": true` it takes over from a live controller,
  which is told with an event. `{"action": "release"}` gives it up.
- A dialog raised while no controller is attached waits.
  `tau serve --detached-dialogs=cancel` makes it resolve immediately as a
  headless run would.

A single-controller rule is cruder than per-command permissions and is chosen
because it has one question to answer ("who is driving?") and a visible answer.
It requires the extension UI subprotocol, which is therefore a prerequisite
commit in Track A.

### 11.5 Socket authentication

- The socket lives in a directory under the Tau home created with mode `0700`,
  and is itself `0600`. On Linux the server also checks the peer's uid with
  `SO_PEERCRED`.
- When the socket is shared into or out of a container, filesystem permissions
  no longer mean much. `tau serve --token-file` then requires a bearer token in
  the first command of each connection; the token is generated at start, written
  to a host-only file, and compared in constant time.
- No TCP listener. Remote access is `ssh` forwarding of the Unix socket.

### 11.6 Clients this serves

Orchestrators and other agents driving a sandboxed loop; GUI frontends (Electron
or web, per the [interchangeability
plan](rpc-runtime-interchangeability-plan.md)); chat bridges that attach, post
one prompt and detach; and scripts.

### 11.7 Open sub-question: credentials in a sandboxed loop

A loop inside a sandbox needs provider credentials to make requests. Start with
the simple thing: keys are provisioned into the sandbox (an environment variable
or a mounted credential file), accepting that the agent's own commands can read
them. The follow-up is a host-side provider proxy: the sandboxed loop sends
requests to a socket, and a small host process adds the credential and forwards
them, so the key never enters the sandbox. That proxy is a natural capability on
the P1 wire and should not be built before it.

### 11.8 Where Track A was built differently

Recorded as each step landed ([Phase
34](../architecture/phase-34-tau-serve.md)).

**A1.**

- Pi's `editor`, `setStatus`, `setWidget`, `setTitle` and `set_editor_text`
  methods are not implemented. Tau's `LoopUi` has no call that produces them.
  They are assigned to P3, as frontend methods over `SessionClient`: each of
  them changes what a frontend shows, which is what `setup_frontend` code does
  in the frontend's own process, and `SessionClient` is what will carry such a
  call from the loop to a frontend that is somewhere else. Built in [Phase
  37](../architecture/phase-37-session-client.md): `context.ui` has the five
  calls, RPC mode sends Pi's records, and `SessionClient.attach_frontend` takes
  a `Frontend` that receives them.
- Reading and dispatching became two tasks in the connection. A dialog raised
  while a command is dispatched would otherwise wait for an answer that sits
  unread behind that command.
- `abort` cancels waiting dialogs, and does so when it is read. Queued like any
  other command, it would wait behind the `prompt` whose dialog it is meant to
  break. Its response still comes in its turn.
- At most 64 commands of one client wait to be dispatched. Past that the reader
  stops, which gives a fast writer the back-pressure it had when reading and
  dispatching were one loop. The price is that a reader stopped this way reads
  no dialog answer and no `abort`. A client that has 64 commands queued behind
  one that asks a question has to wait for the dialog's timeout or close its
  input. Reading on and keeping only answers and aborts was rejected: the reader
  would then hold every other line it read, without bound.
- An answer that does not fit its dialog gets a failed `response` and leaves the
  dialog open. Pi's protocol answers a dialog response with nothing, which is
  kept for an answer that is taken.

**A2.**

- The stdio transport does not put `seq` on the wire. Section 11.2 says every
  event and response gains one, and a Pi client may ignore it. Leaving it out
  keeps the records of `--mode rpc` byte for byte what they were, which is what
  "no behaviour change" asks. Events are numbered all the same; only a socket
  connection is shown the numbers.
- A response takes no number of its own. It carries the `seq` of the last event
  before it. The ring then holds events only, and "contiguous" has one meaning.
  A response is not replayed: the client that would want it is gone.
- The ring also has a size, 64 million characters of encoded JSON, and drops its
  oldest events to stay within it. It is a constant (`MAX_EVENT_RING_CHARS`) and
  not an option, and counts characters and not bytes, which costs nothing per
  event. `--mode rpc` keeps no ring at all.
- A run pauses for one turn of the event loop after each event it publishes.
  Before the split, writing an event waited for a lock, and what had been read
  meanwhile (an `abort`, the end of stdin) took effect between two events. With
  a provider that never waits the split lost that, and a script of `prompt`
  followed by the end of input wrote a different sequence. At the end of stdin
  `--mode rpc` now cancels the run when the last command has been dispatched,
  and disconnects its client only after the run has settled. One difference from
  the earlier code is left: both race the end of input against the run, and in 1
  of 240 runs of the script the run won here.
- What is written is strict JSON and valid UTF-8: a float that is not finite
  becomes `null`, and half a surrogate pair becomes `?`. A command holding `NaN`
  or `Infinity` fails to parse. An `id` may be a string, a number, a boolean or
  `null`; one that is an array or an object is refused, since it is echoed in
  the response and one nested deeply enough could be parsed and then not
  written.

**A3.**

- `attach` with a `seq` also takes a `stream`, a random name for one server's
  numbering that the snapshot gives out. A `seq` kept from an earlier server on
  the same socket path would otherwise be replayed from as if it were this
  one's. Without a `stream` the `seq` is taken on trust.
- A connection receives live events from the moment it is accepted, not from
  `attach`, because a Pi client never sends `attach`. A client that attaches
  ignores what precedes the response.
- The snapshot's messages come from the published events and not from
  `session.messages`, which during a run is ahead of the events by the user
  message and behind them by the assistant message.
- A `transcript_reset` event was added. "Snapshot plus the events after it" does
  not survive `new_session`, `switch_session`, `fork` or a compaction, which
  replace the messages. The event is numbered, is sent to socket connections
  only, and asks the client for a fresh snapshot.
- The peer's uid is checked always, also with `--token-file`. Section 11.5 has
  the token for a socket shared with a container, where the peer may well be
  another uid. Allowing that needs a statement of which uids, and belongs with
  the container executor (P2b). Until then a token is a second lock and not a
  replacement for the first.
- The socket is bound and then set to `0600`. Between the two it has the mode
  the umask gives. The gate in that moment is the `0700` directory and the peer
  check. Changing the process umask around the bind would close it, and was
  rejected because the umask is process-wide and other threads create files.
  With `--socket PATH` the directory is the user's and is left alone.
- The default socket is `serve/<session-id>.sock` under the Tau home, named for
  the session the server started with. It keeps that name after `new_session`.
- `--linger` is in the commit list and nowhere defined. It was defined as: end
  once that many seconds have passed with no client connected and no run in
  progress. The default is to run until stopped.
- The server prints a `serve_ready` line on stdout, so that whoever started it
  need not poll for the socket.
- A connection whose outgoing queue fills is closed. The design does not say
  what happens to a client that does not read; the alternatives are to block the
  loop or to grow without bound.
- A server holds an `flock` on `<socket>.lock` while it lives, and a second
  server on the path is refused before it writes a token or binds. Probing the
  socket alone left a window in which two servers started together both found
  nothing listening. At the end a server removes the socket only if the path
  still names the inode it bound, and the token file only if it still holds its
  token.
- With `--socket` or `--token-file`, the parent directory must belong to the
  user and be writable by nobody else, sticky bit or not. This refuses `/tmp`,
  on purpose: there another user can put a socket of their own at the path
  before the server does, or after it has gone. A directory that is shared with
  a container under another uid will need an exception, with the token as the
  gate, and belongs with P2b like the peer check above. A group-writable
  directory is accepted when the group is the user's private one (the process's
  gid, the user's name, `gr_mem` empty), since a umask of 002 makes every
  directory so. A second user whose primary group it is would not show in
  `gr_mem`; systems with user private groups do not set that up.
- An exception in one connection is logged and ends that connection only.
- SIGHUP stops the server as SIGTERM does.
- `--linger` counts from the last connect or disconnect, which the server
  records, and not from the first look that found nobody there.

**A4.**

- The first client to connect is the controller, not the first to send `attach`.
  A Pi client never sends `attach`, and must be able to drive.
- A client that connects while there is no controller becomes it. Section 11.4
  gives that only to the first client and has every later one ask with
  `control`. A client that drops and comes back alone would then find itself an
  observer of its own session. A client that was already connected when the
  controller left is not promoted, and asks.
- A controller whose input has ended gives up the role at that moment, with a
  `control_changed` whose reason is `input_ended`, though its connection lasts
  until the commands it sent are done. Those commands are still carried out as a
  controller's, until another client has the role. A client that connects
  meanwhile becomes the controller.
- `control_changed` carries `"forced": true` when the role was taken from a
  controller that was there.
- A client that cannot be written to is disconnected, and the event goes to the
  others.
- `control` is carried out when it is read, like a dialog answer, and not in
  queue order. Queued, a `take` waited behind the client's own `prompt` when
  that prompt was held by a dialog only a controller may answer, and the client
  could neither answer nor abort. It also removes the race in which an answer
  sent right behind a `take` was read first and refused. What remains: the
  response to `control` can overtake the responses to earlier commands, and a
  reader stopped by 64 queued commands reads no `control` either.
- `RpcClient.readable` is gone. Since a controller gives up the role the moment
  its input ends, no controller is ever unreadable, and the conditions that
  asked were dead code.
- An `id` that is an array or an object is refused at parsing, with no `id` in
  the response. Echoing one nested a few hundred deep raised `RecursionError`
  when the response was encoded. Scalars other than strings are still echoed, as
  before.
- A run that raises anything, not only `RuntimeError` and `ValueError`, ends
  with an `rpc_error` event. Other types are reported with their name, as in
  `KeyError: 'x'`.
- On stop the server first resolves waiting dialogs as cancelled and asks no
  more (`RpcCore.begin_close`), then ends the connections.
- Three events were added, numbered and sent to socket connections only:
  `control_changed`, of which the design asks only that a controller that is
  taken over from be told; `extension_ui_resolved`, without which an observer
  that shows a dialog never learns that somebody else answered it; and A3's
  `transcript_reset`.
- An observer's `extension_ui_response` gets a failed `response`. Pi's protocol
  answers a dialog response with nothing, which is kept for the controller.
- `--detached-dialogs` defaults to `wait` under `tau serve`, as section 11.4 has
  it, and to `cancel` in `--mode rpc`, which has no option for it: its one
  client cannot come back.
- Commands were not serialised across clients when Track A was built. Each
  connection dispatches its own in order, and the role is checked when a command
  is dispatched. Since P3's wire half, `tau serve` holds its session through a
  `SharedSession`: the calls that change the session are made one at a time,
  whichever JSONL or wire client asked, so a command of the old controller that
  is still running when another client takes over is finished before the new
  controller's next one starts. A prompt, a steer and a cancel are not queued.
- `--linger` does not count down while a dialog waits with nobody connected, if
  the command that raised it is still being dispatched: that connection is not
  finished.

## 12. Phases

Each phase lists its deliverable, how it is tested, when it is done, and a
commit sequence. Each commit is one coherent change that leaves the tests green.
Track A's phases are independent of Track B's until P3.

### P0a: `tau_exec` in-process, core converted

P0a has three parts, landed in order. Part 2 is the extension migration, P0e,
described under its own heading below. It sits in the middle because it needs
the types from part 1, and because part 3 moves the built-in tools onto the
entry point that P0e introduces.

**Deliverable.** A new top-level package `src/tau_exec/` (added to the wheel's
package list, with Pillow as its dependency) holding the protocol, its data
types, `LocalWorkspace`, `FakeWorkspace`, `LocalExecutor`, the four built-in
tools, row anchors and image processing; every row of 10.1 converted but the
four moved to P2 (rows 28-31). Behaviour changes are limited to two: extensions
must use the new entry points (P0e), and `read` results are now saved like any
other tool's (10.3).

**Tests.** Existing tool and session tests pass against `LocalExecutor` and
`LocalWorkspace`. New: a conformance suite run against both workspace
implementations (the same suite later runs against `RemoteWorkspace`); session
tests run with `FakeWorkspace` rooted at a path that does not exist on the host;
a layering test that no module under `tau_exec` imports from `tau_coding`,
`tau_agent` or `tau_ai`, nor any third-party module outside `tau_exec`'s
declared dependencies; a source-lint test that `subprocess`,
`asyncio.create_subprocess_*` and `shutil.which` appear only in `tau_exec` and
in the `tau_coding` host-side modules listed at the end of 10.1; and a snapshot
test that the published specs of `read`, `write`, `edit` and `bash` give a tool
section byte-identical to today's, so the move does not change the prompt.

**Exit criterion.** A full session (prompt, all four tools, `!cmd`, reload,
resume) runs against `FakeWorkspace` with no file created or read under the fake
root on the real filesystem; no module in `tau_coding` executes a built-in
tool's body; and the TUI latency checks in
[tui-latency-fixes](../tui-latency-fixes.md) are no worse.

**Commits, part 1: the package, with no consumer yet.**

1. New package `tau_exec`: protocol, data types, `FakeWorkspace`, conformance
   suite, layering test, packaging entry.
2. `LocalWorkspace` files: `stat`, `read_file`, `read_files`, `write_file`,
   `list_dir`, `glob`, `which`.
3. Move `line_anchors.py` to `tau_exec`; update its seven importers (row 13).
4. Move the pure edit code and the per-path lock into `tau_exec`;
   `LocalWorkspace.edit_file`.
5. `LocalWorkspace.exec`: shell resolution, sink, timeout, tree kill.
6. `ToolSpec`, `ToolOutcome`, `ToolCallContext`, `ModelHints`, `Executor`,
   `LocalExecutor` with an empty tool registry.

**Commits, part 2: P0e** (7 to 15, listed below).

**Commits, part 3: the tools, then everything else.**

16. `CodingSessionConfig.executor` and `.workspace`; `ctx.workspace` on the loop
    API; proxies built from published specs (row 11).
17. Move `image_processing.py` to `tau_exec`; Pillow in its dependencies;
    `ModelHints` supplied per call (row 14).
18. `read` as an executor-published tool (rows 2, 8).
19. `write` and `edit` as executor-published tools (rows 3, 4, 9).
20. `bash` as an executor-published tool; `!cmd` as `exec` on the primary
    workspace (rows 5-7, 10).
21. Remove `create_coding_tools(cwd=)`; `which` in the tool-call guard (rows 1,
    12).
22. Output: full results from the executor, saved for every tool, executor copy
    and `kept_at` in the marker (rows 23, 24).
23. Split `TauResourcePaths`; async `_load_session_resources` (rows 15-20).
24. Project trust detection through the workspace (row 21).
25. `PathMap`, identity-mapped, for skills and sub-agent transcripts.
26. TUI: autocomplete index (row 25).
27. TUI: git branch and file drop (rows 26, 27). The sidebar editor, the
    template editor and themes (rows 28-30) moved to P3.
28. Moved to P2a: `cwd` as a label; session index and extension context (row
    31). Row 32, `--cwd`, needed nothing in P0a.
29. Source-lint test; dev-note; user docs for anything visible.

### P0e: per-environment entry points (part 2 of P0a)

**Placement.** After part 1 of P0a, so that `setup_executor` can register tools
against real `ToolSpec` and `ToolCallContext` types, and before part 3, so that
the built-in tools move onto a mechanism that already carries every extension
tool in the repository.

**Deliverable.** The loader calls `setup_loop`, `setup_executor` and
`setup_frontend` with restricted API objects; executor-registered tools are
published through `LocalExecutor` and proxied; renderers are registered by tool
name; every in-repo extension in the table of section 8.4 is ported; `setup()`
is no longer an entry point; the extension guide describes the new model and how
to port.

**Tests.** The existing extension suites, with their 92 fixtures ported, pass.
New: each restricted API object refuses what its environment may not do; a
module with only `setup()` is not loaded and produces the diagnostic; a
project-local extension's `setup_loop` and `setup_frontend` are never called; a
package entry point that names a function is refused; a tool with an awaitable
`prepare_arguments` is prepared before validation.

**Exit criterion.** `grep` finds no `def setup(` in `src/`, `examples/`,
`vendor/tau-subagents/src/` (other than the vendored module's own seam, section
9.4) or `tests/`, and no code path in the loader that reads the name `setup`.

**Commits.**

7. `tau_agent`: await an awaitable `prepare_arguments`.
8. Loader and runtime: three entry points alongside `setup()`, restricted API
   objects, executor tools published and proxied, renderers by tool name.
9. Port the built-in `llama_cpp` extension.
10. Port the vendored tau-subagents extension to `setup_loop` and
    `setup_frontend`, keeping its `setup()` as the compatibility seam.
11. Port the example extensions and their packaged copies.
12. Port the test fixtures (one commit per test file where the diff is large).
13. Project-local extensions: only `setup_executor` is called (row 22).
14. Remove `setup()` support; package entry points name a module; diagnostics.
15. Rewrite `website/content/guides/extensions.md` and its packaged copy, with a
    porting section; dev-note; pointer from the phase 21 note.

### P0b: tau-subagents on `ctx.workspace`

**Deliverable.** Jobs, persistence and `fork(kind="worktree")` in the protocol
and both implementations; every row of 10.2 converted. The extension's entry
points were already split in P0e; this phase changes what they reach for.

**Tests.** The vendored suite passes. New conformance cases for jobs (start,
tail, kill, wait, persist, reclaim after dropping every reference, sweep) and
forks (clean, dirty, branch-name collision, discard). A sub-agent run under
`FakeWorkspace`. A test that a child session's tool list is identical to its
parent's.

**Exit criterion.** The vendored extension contains no `subprocess`, no
`os.kill`, and no `Path` built from a cwd, outside host-state modules and the
compatibility shim; and a written verdict on persistent capabilities (keep,
change, or drop) is added to this note, with what the prototype cost.

**Commits.**

1. Protocol: `fork`, `ForkedWorkspace`; `LocalWorkspace` worktree implementation
   moved from `worktree.py`; conformance cases.
2. Extension: worktree isolation through `fork` (rows 1, 3, 4).
3. `CodingSessionConfig.resources_workspace`; child sessions take a handle and
   reuse the published specs (rows 2, 13, 15, 16).
4. Protocol: `start_job`, `Job`, `list_jobs`; `LocalWorkspace` implementation
   moved from `job_run.py` and `jobs.py` (rows 5, 6).
5. Protocol: `watch_jobs`; extension watcher subscribes (row 7).
6. Jobs tool and command on `Job` (rows 8, 9).
7. `persist` and `reclaim_job`; tokens stored with `append_entry`; reclaim on
   session resume.
8. Memory, agent definitions and settings through the workspace (rows 10-12).
9. Schedule store moved to the Tau home, with the one-time migration (row 14).
10. Decision on divergence (9.4) recorded; guards removed if diverging.
11. Verdict on persistent capabilities; dev-note.

As landed, commit 7 is four: the close rule with `persist` and `reclaim_job`;
`sweep_jobs`; a reader of an extension's own session entries, which the design
had not listed and reclaim cannot do without; and the jobs tool on all three.
One fix rode along after commit 10: `/agents` raised a `NameError` wherever it
opened its menu, in this copy and upstream. The record of the phase is [the
phase-33 note](../architecture/phase-33-subagents-on-the-workspace.md).

### P1: the wire

**Deliverable.** A new top-level package `src/tau_wire/`: codec, connection,
export table, stubs and dispatch for declared `Protocol`s, streams with credit,
cancellation, the handshake, and resumable connections (replay buffer, `ACK`,
`RESUME`, grace period). In `tau_exec`: `RemoteWorkspace` and a
`WorkspaceServer` that exposes any `Workspace`, and `RemoteExecutor` with its
server, so that tool specs and tool calls cross the wire too. The layering test
is extended: `tau_wire` imports nothing from any other Tau package, and its only
third-party import is `cbor2`. No daemon yet; everything is exercised over an
in-memory duplex, a socketpair, and a Unix socket whose link the tests can cut
and reopen.

**Tests.** The P0 conformance suite against `RemoteWorkspace` wrapping
`LocalWorkspace` and `FakeWorkspace` over a socketpair. Codec property tests and
the fuzz corpus (7.11). Fault injection: connection closed mid-call, mid-stream
and mid-handshake; a peer that ignores credit; a peer that never replies; cancel
racing return; a peer of a different version, which must be refused at `hello`.
Resumption: cut the link mid-call, mid-stream and in the middle of a frame,
reconnect within the grace period, and assert the call returns its result and
the stream delivers every item once and in order; cut it during a running `exec`
and assert the command is still running and its output is complete after resume;
cut it and reconnect after the grace period, and assert `Disconnected`, a
refused `RESUME` and no process left behind; a `RESUME` with a wrong token or an
impossible count is refused; a half-open link is found by the acknowledgement
timeout; the replay buffer never exceeds its bound while the link is down; a
cancel issued during the outage takes effect on resume.

**Exit criterion.** The conformance suite passes over the wire; fuzzing for a
fixed budget finds no crash, hang or over-allocation; a tool call survives a
link cut and resumed within the grace period with no error visible to its
caller; and a connection that ends during a running `exec` leaves no process
behind.

**Commits.**

1. Frame codec with the 24-byte header; preamble; property tests.
2. Payload codec on `cbor2`: capability tags, validation of decoded messages
   against declared types; fuzz corpus.
3. Connection: read and write tasks, call table, `RETURN` and `ERROR`,
   `Disconnected`.
4. Export table, capability tags, proxies, `RELEASE`, teardown.
5. Interface declaration: stub and dispatcher from a `Protocol`, argument and
   result validation.
6. Streams: sinks, `ITEM`, `END`, `CREDIT`.
7. Cancellation and call timeouts.
8. Bootstrap, `hello`, exact version match, resume token.
9. `WorkspaceServer` and `RemoteWorkspace` for the P0a surface.
10. `Executor` over the wire: spec publication, `prepare_arguments`, `call_tool`
    with partial results, large outcomes as streams.
11. Jobs, persistence and forks over the wire.
12. Resumption: frame counting, replay buffer and its bound, `ACK`, `RESUME`,
    grace period, link-loss detection.
13. Fault-injection suite; dev-note with the frozen wire spec.

**Where P1 was built differently.** Commits 1 to 13 are built, 11 without
`persist` and `reclaim`, which wait for the second part of P0b. The [phase 35
note](../architecture/phase-35-the-wire.md) describes what exists, and
[wire-protocol-v1.md](wire-protocol-v1.md) is the frozen spec of the wire as
built.

- Decoding (7.11). A structural scan runs before `cbor2` sees a payload. It
  enforces the nesting and collection bounds and refuses every tag but the two
  capability tags, indefinite lengths and map keys that are not text, so no
  hostile input reaches the library's allocator. The scan also counts every item
  of a payload, and refuses one with more than a million in all
  (`Limits.max_items`): a frame of 16 MiB filled with empty arrays would
  otherwise decode to more than a gibibyte of objects. A sender checks the same
  count, so the bound is an error where the value was made. A map with a key
  twice, a set with a member twice and a float that is not finite are refused
  too. An encoding longer than it needs to be (an integer in eight bytes that
  fits in one) is accepted: nothing is signed or compared by its bytes, so there
  is no canonical form to defend.
- Checking (7.11). A value that does not fit its declared type is a
  `ValidationError` on the receiving side and an `EncodeError` on the sending
  side, and that includes an `int` too large for a declared `float`: the sender
  has the bug, and its own traceback. A dataclass whose constructor raises on
  received fields is a `ValidationError`.
- A type can declare a wire form of its own (`declare_wire_form`), and an
  interface can name the wire type of a parameter (`parameter_types`). Paths use
  both, below.
- Property tests. They are seeded randomized tests, not `hypothesis` tests: the
  project does not depend on `hypothesis`, and a fixed seed keeps the suite
  deterministic.
- Streams (7.6). A sink travels as `[id, "Sink", window]`. An item larger than
  the whole window may be sent once the window is free, or it could never be
  sent. `END` gives back the reference to the sink, with no `RELEASE` after it.
- Errors (7.5). Three codes are added to the closed list: `cancelled`, the reply
  to a call that was cancelled; `closed`, below; and `overloaded`, which a
  caller raises locally when 65536 of its calls are in flight. An `OSError` the
  interface maps keeps its `errno`, its message and its file name, so the caller
  raises the same subclass with the same fields. A `UnicodeDecodeError` loses
  its object. What an exception the interface does not map sends is a setting of
  each connection, `redact_errors`, because the two sides are not trusted alike.
  The loop's side redacts what it hosts (a lent workspace, sinks, any capability
  it exports): the peer gets the type name and the fixed message "the call
  failed", and the text and the traceback go to the loop's log, so the loop's
  paths and secrets do not reach a container. The side that serves an executor
  does not redact: it sends what the exception said, with the type name beside
  it in the error's data and in the executor's log. Redaction is the default for
  a `Connection`; `serve_executor` turns it off. On the calling side such an
  error from an executor is a `RemoteToolError`, a `RemoteError` whose `str` is
  the message alone, so the model reads a remote tool's unexpected exception in
  the words it reads a local tool's: `the index is corrupt at entry 7` both
  ways, with no code and no type name before it.
- Buffer bounds (7.8). Only frames a task can wait to send wait on the send
  buffer: `CALL`, `RETURN`, `ITEM` and the `ERROR` that answers a call a handler
  ran. `END`, `CANCEL`, `RELEASE`, `CREDIT` and the `ERROR` that refuses a call
  before it runs are queued from code that cannot wait. They are small, and what
  bounds them is a hard limit of twice the send buffer plus one frame: a
  connection over it ends with `Disconnected`. Stopping the read side while the
  buffer is full was not built, because a connection that stops reading also
  stops hearing the credit and the replies that would empty the buffer.
- Ending (7.5, 7.7). Once a connection has begun to end, a `CALL` already read
  is not run. Ending is bounded: handlers have five seconds (`close_grace`) to
  stop after they are cancelled, and each exported object the same to close, all
  at once. One that takes longer is abandoned, with a warning in the log, and
  may still be running. The search for a new link has the same five seconds: it
  is cancelled when the connection ends, and a `reconnect` function or a link's
  `close` that takes no notice of that is left behind, with a warning. A stream
  link whose peer has stopped reading is aborted after two seconds.
- Calls (7.4). A method is declared with parameters that can be passed by name,
  and its name may not begin with an underscore or be `release`. An object
  exported for a call that was never sent (its arguments could not be encoded,
  or were over the frame bound) is closed, as it would be at the end of a call
  that was sent. A caller that gave up on a call forgets it when its grace ends,
  so a reply that arrives later, or twice, is dropped without comment; a reply
  to a call ID never issued is still a protocol error.
- Cancellation (7.7). A handler that can stop early and still answer says so
  with `InboundCall.on_cancel`; that is how a tool's partial outcome returns.
  Stubs have no default call timeout: a caller passes one. A reply that arrives
  as the deadline passes is the call's result.
- Capabilities (7.4). A capability one peer hosts cannot be handed to a third
  through the other: encoding it for another connection is an error. A call
  refused before it ran has each capability in its arguments released.
- Handshake (7.10). The version is `"src-"` and a hash of the sources of
  `tau_wire` and `tau_exec`, with no release number: the code ships under two
  distribution names with different release numbers. It is worked out when
  `tau_exec.remote` is imported, and a build with no source files to hash raises
  there, because two such builds would otherwise always match. `hello` has a
  deadline of 30 seconds, a second `hello` ends the connection, and a refused
  `hello` closes it after the reply. A refusal for the version carries both
  versions and says what to do about it.
- Sizes (6.2, 6.3). Nothing changed in the framing for large values. A read
  larger than a frame is made by `RemoteWorkspace` in pieces of 4 MiB. The
  pieces are separate reads, so the file's size and modification time are taken
  before the first and compared after each; if they changed the read starts
  again, and after four attempts it fails with `OSError`. Size and time alone
  miss a file replaced by one of the same size with its time kept, as `cp -p`
  and rsync leave it, so `FileStat` gained a field the design did not have:
  `revision`, a string to compare with another stat of the same path and for
  nothing else, or None from a workspace that cannot tell. `LocalWorkspace`
  makes it from the device, the inode and the inode's change time, which a write
  cannot set back; `FakeWorkspace` gives None. The read compares it with the
  other two. A file rewritten in place within one tick of a coarse file-system
  clock is still not caught. A tool outcome larger than a frame is streamed as
  bytes on a sink the caller passes with each `call_tool`. An argument larger
  than a frame (file data to write, `stdin`) is refused before it is sent, with
  `ValueError`.
- `Executor` on the wire (6.3). What crosses is `ExecutorCalls`, which takes the
  fields of a `ToolCallContext` as arguments, since a cancel signal is not data;
  the signal travels as `CANCEL`.
- Whose workspace (6.3). A tool call to a remote executor names no workspace
  unless the context's workspace is one the executor's side hosts, and the tool
  then acts on the executor's own. Serving the caller's workspace to the
  executor would give a sandboxed peer the files of the host. A caller that
  wants it passes `lend_workspace=True` to `RemoteExecutor`; the loan is one
  call long, and a capability the peer kept answers `PermissionError`
  afterwards.
- No containment (6.2). `WorkspaceServer` serves the paths it is given and does
  not confine them to the workspace root. It is not a sandbox: from P2a it runs
  inside the container, and the container is the boundary. A check that resolves
  a path and then opens it is a race with whoever can make a symlink, so it
  would only look like a boundary.
- Paths (6.2). A path travels as bytes, UTF-8 with `surrogateescape`, so a file
  name that is not UTF-8 lists, reads and writes as it does locally. The
  encoding is fixed and is not the host's own. A glob pattern, a command, its
  arguments and its environment are still text, and one with an undecodable byte
  cannot be sent: the call raises `EncodeError`, as it does for any value the
  wire cannot carry, and nothing is sent.
- Jobs on the wire (6.2). A `Job` is a capability on the job and not the job:
  releasing it leaves the job running, and `list_jobs` still names it. The job
  itself belongs to the `WorkspaceServer` it was started through, as a local job
  belongs to its workspace: when the caller closes the workspace or the
  connection ends, a job not persisted is sent `TERM`, then `KILL` after two
  seconds. A server that owns its workspace leaves that to the workspace's own
  close, and one serving a lent workspace leaves it to the lender however the
  loan ends: taken back, let go of by the executor, or with the connection. A
  watch is a `Process` whose sink is the caller's, and it ends with its
  connection. The far side is not told when the caller's sink raises (see Sinks
  below), so `RemoteWorkspace` kills the watch itself and reports exit code 1,
  not killed, as a local watch does. A `tail` larger than a piece is read in
  pieces from a start fixed by the first `info`, so a log that grows meanwhile
  does not move the window.
- Forks on the wire (6.2). A fork is served under the same interface name as a
  workspace, `"Workspace"`, with `conclude` and `discard` added, so a fork can
  be named wherever a workspace can: a tool call to the executor that made it
  acts in the fork. A fork belongs to the `WorkspaceServer` it came from. When
  that server is closed, or its connection ends, a fork nobody concluded is
  closed, which discards it; a crash in the caller therefore leaves no worktree
  behind, and loses work that was not concluded. Releasing a fork closes it in
  the same way. `RemoteForkedWorkspace` remembers the first answer to
  `conclude`, a `ForkNotSavedError` included, so asking again after the fork is
  closed costs no call. `ForkNotSavedError` carries `kept_at` as a path.
- Lending (6.3). Revoking a lent workspace takes back everything that was
  reached through it. The workspace, every fork made from it, the forks of
  those, and every hold on a job that any of them gave out share one loan, and
  each looks at it on every call. So a fork already concluded or discarded, a
  fork the peer let go of while keeping a job from it, and a job whose
  `start_job` was running when the loan ended all answer `PermissionError`, and
  they do so from the moment `revoke` is called, not from when it has finished
  closing things. Open forks are discarded, the deepest first, and a fork's jobs
  that were not persisted end with it. A job started on the lent workspace
  itself runs on: it is the lender's, and its workspace ends it on closing. A
  command or a fork that will not close is logged and does not stop the others
  from being closed, and `RemoteExecutor` logs a failure to take a loan back and
  returns the tool's outcome all the same. One thing does outlive a revoke: a
  `conclude` that was already running when the loan ended runs to its end and
  saves its branch, because stopping it half way would leave a fork neither
  saved nor discarded.
- What an error tells the other side (7.5), a debt for P2b. The errors an
  interface maps (`OSError`, `ValueError` and the others in `TRAVELLING_ERRORS`)
  travel with their text, their file name and their `strerror`, and so does the
  text that ends a stream with an error. So when the loop lends a workspace it
  hosts, an `OSError` from it carries the loop's paths to the executor. That is
  acceptable while both ends are the same user on one machine. Before a
  container is the other end (P2b), the loop's side must map such an error's
  paths through `PathMap` or drop them. The name of a tool's exception type,
  which an executor supplies, is shown only if it looks like a name: at most 200
  letters, digits, dots and underscores.
- A `UnicodeDecodeError` reads differently from across the wire. Its object does
  not travel, so the remote one is rebuilt around an empty one, and its message
  names the encoding, the positions and the reason but not the byte.
- A fork that is over (6.2). Once `conclude` or `discard` has been called on a
  served fork, the server refuses its file calls, commands, jobs and forks with
  `WorkspaceClosedError`, whatever the workspace underneath would do with a
  path. Only `conclude` and `discard` still answer.
- `persist`, `reclaim_job` and `sweep_jobs` (6.4) came after the second part of
  P0b and are on the wire. P0b added no feature for them: `"jobs"` covers them,
  and `RemoteWorkspace.info` passes the served workspace's features through, so
  a remote workspace has every method a feature it shows promises. Reclaim is
  stricter than locally. `persist` returns the served token with an HMAC-SHA256
  of it in front, keyed by a secret of the serving process, and `reclaim_job`
  takes only a token so signed, for a job whose record says `persisted`. A job's
  id, which `list_jobs` publishes, reclaims nothing, and neither does a job that
  was not persisted, so the local conformance cases that reclaim by id are
  skipped for a remote workspace. `sweep_jobs` is passed through as it is.
- Debts for P2b from reclaim over the wire. The key lives in the serving
  process, so a token does not outlive a restart of the executor; the daemon of
  P2a or P2b must keep its key in its state directory. The owner is recorded and
  not checked: `JobSpec.owner` is what the caller said, and means something only
  once a multi-loop executor knows its callers, which is also when `list_jobs`
  must be filtered by owner (6.4, ambient listing). The tokens are secrets now,
  so the branch and export problem of 6.4 is live for a session whose jobs run
  on a remote executor. And the wire's close rule ends a job with `TERM` and
  `KILL` through `Job`, not the job's process group, so a child that ignores
  `TERM` after its leader has died is left to the served workspace's own close.
- Ending a resumable connection (7.9). The design has no frame that says a
  connection is over, so a peer could only wait out the grace period after a
  deliberate close. A resumable connection that ends while its link is up sends
  `ERROR` with correlation ID zero and code `closed`, and the peer ends at once.
  The refusal of a `RESUME` has the same shape, with code `resume_refused`.
- Resumption (7.9). A connection whose grace period is zero keeps no frame once
  it is written and sends no `ACK`, so the in-process and socketpair placements
  pay nothing for it. After a failed write a resumable connection reads on for
  0.2 seconds before it gives the link up, to hear a `closed` the peer sent
  before closing. The `ACK` timeout does not run while a frame is still being
  written, since a write that is slow is not a peer that is silent. The
  accepting side holds a connection for resumption only once the first `ACK` has
  arrived: a link lost before then ends the connection, so a `welcome` that
  never arrived does not hold a root for the whole grace period.
- Credit (7.6). An item costs its payload and the 24 bytes of its header, on
  both sides, so a stream of one-byte items is bounded by its window like any
  other: 10,485 of them wait in a window of 256 KiB, where a count of payload
  bytes alone would have let through 262,144. Measured with both ends in one
  process, such a stream stalled by its consumer holds about three times its
  window in all, objects and replay buffer included.
- Sinks (7.6). When a sink raises, nothing more is granted to its stream, the
  call that carries the stream is cancelled, and that call fails with the sink's
  error whatever the peer answered. Granting starts again when the call is over,
  so a sink that outlives its call drains and drops what arrives. Closing a
  connection does not wait for a sink that never takes its item: the sink is
  cancelled and ended with "dropped".
- `Acceptor.accept` returns a connection for every link. One that opens with
  `RESUME` is given to the connection it names, and the one returned ends at
  once.
- Tests. Links are an in-memory duplex and socketpairs, cut and reopened by the
  tests; there is no listening Unix socket until the daemon of P2a.

### P2a: process-separated local executor

**Deliverable.** A `tau-exec` console script (`tau_exec.daemon`) serving an
`Executor` and its `Workspace` on a socket; `--workspace local-process` (and a
setting to make it the default) which starts `tau-exec` as a child over a
socketpair and falls back to in-process with a diagnostic if it cannot.
Executor-placed extensions load in the daemon. Project-local extensions are
discovered and loaded only there (10.1 row 22).

**Tests.** The whole test suite parametrised over `in_process` and
`local_process`. Kill the executor mid-turn and assert the turn ends with a tool
error and the session stays usable. A soak test: a long scripted session with no
leaked processes or descriptors.

**Exit criterion.** A week of daily use with `local_process` as the default on
the developers' machines with no bug that the in-process path lacks, and
measurements (below) written into the dev-note.

**The performance angle, honestly.** A tool call's cost is dominated by the
model deciding to make it, so throughput will not change. What can change is the
loop's responsiveness, since the UI shares its event loop:

- *What moves off the loop process:* file reads and writes, which today are
  synchronous `pathlib` calls on the event loop; applying edits and generating
  diffs with `difflib`, which is pure Python that holds the GIL for as long as a
  large file takes; recursive directory walks for completion; subprocess pipe
  handling; image decoding and resizing; and the bodies of all executor-placed
  tools, built-in and extension.
- *What does not move:* provider stream parsing, transcript rendering, windowing
  of results, session persistence. Image processing moves, with the `read` tool.
- *What it costs:* every operation gains a socket round trip (tens to low
  hundreds of microseconds on a local Unix socket) and a CBOR encode and decode
  of its payload. Command output is copied twice more than today. A result of
  several megabytes costs milliseconds of encoding on each side. Resource
  discovery, at dozens of calls, would be visibly slower without the batched
  `read_files`.
- *An honest alternative:* most of the blocking I/O benefit is available
  in-process from `asyncio.to_thread`, which P0a's `LocalWorkspace` already
  uses. The part a thread cannot give is relief from GIL-bound work.

The expectation, to be checked, is fewer long event-loop stalls during large
edits and reads, a small fixed cost on every small call, and no change a user
would notice in a typical session. The reason to build P2a is exercise of the
machinery; the performance is a possible bonus, and if the measurements show a
regression the default stays in-process.

**Commits.**

1. `tau-exec` daemon in `tau_exec`: socket or inherited descriptor, serves
   `LocalExecutor` and `LocalWorkspace`.
2. Launcher: spawn over a socketpair, handshake, fallback.
3. `--workspace` option and setting; workspace descriptor in the session index;
   `cwd` as a label stored with it, and a lasting trust key for a workspace that
   does not share the host's files (10.1, rows 21, 31, 32).
4. `setup_executor` of extensions loaded inside the daemon; user-directory
   extension source shipped to it.
5. Project-local extensions discovered and loaded by the daemon, from the
   workspace, never by the loop.
6. Suite parametrised over placements; executor-death tests.
7. Measurements; dev-note; user docs.

**Where P2a was built differently.** Commits 1 to 7 are built. The [phase 36
note](../architecture/phase-36-local-process-executor.md) describes what exists
and gives the measurements. The exit criterion, a week of daily use with
`local_process` as the default, is still to be met, so the default stays
`in_process`.

- The trust key (10.1 row 21). `local_process` shares the host's files, so both
  placements stay keyed by host directory; a lasting key for a workspace that
  does not share them waits for P2b, which has one.
- The label (10.1 row 31). The session index records a `WorkspaceDescriptor`
  (placement and root) on create and touch, and the record's `cwd` is the
  descriptor's root. The vendored subagents read `workspace_label`, no longer
  `context.cwd`. `CodingSessionConfig.cwd`, `SessionInfoEntry`, the TUI's uses
  and the vendored child session's `Path(label)` still take the label for a host
  path. Resuming a session uses the current placement, not the recorded one. The
  descriptor's placement comes from the workspace's type: the daemon's
  `LocalWorkspace` reports `in_process` in its `WorkspaceInfo`, and is left so.
- The token key. A daemon signs persisted jobs' tokens with a key of its own, so
  a job persisted under one daemon could not be reclaimed under the next. Each
  daemon is given the same key instead, kept in the Tau home as `tau-exec.key`
  (mode 0600). This closes the key part of the reclaim gap for `local_process`
  only. A key file that is a symbolic link, that others can read, or that is the
  wrong length is not used: the run signs with a key of its own, and the session
  says why.
- A dead daemon is restarted. The call in flight when it went raises
  `ExecutorProcessGone`, which the loop reports as a tool error; the next call
  starts a new daemon, where extension generations load again, and the session
  is told. After three restarts in ten minutes it is let go, and every call
  raises. A daemon that cannot start at all leaves the workspace in process,
  with a warning.
- A shipped extension's module-level code runs in both processes: the loop
  imports it for `setup_loop` and `setup_frontend`, the daemon for
  `setup_executor`. Its `setup_loop` runs before its executor tools exist in the
  daemon; they are attached once the daemon has loaded it.
- A project's extensions are named to the daemon by an absolute host path, which
  holds only while the daemon shares the host's files. Loaded there, they lose
  the loop's message for an entry point Tau removed. Two project extensions of
  one name are reported as a duplicate only after the daemon has run the
  `setup_executor` of each.
- After a reload that fails once the staged runtime has opened its generation in
  the daemon, that generation is not closed until the session ends.
- Dependencies of executor-placed extensions (14, item 2). An extension loaded
  in the daemon imports from the daemon's environment and nothing else; a failed
  import says so. Per-extension environments are future work.
- Not the whole suite runs in both placements, only representatives of it: the
  workspace conformance suite, which gains a `process` subject (and repository)
  served by a real daemon, and `test_session_in_both_placements.py`, which runs
  the built-in tools, a scripted turn, image reads, project resources, and a
  shipped and a project extension's tools in both. The rest of the suite builds
  its sessions over a `FakeWorkspace` or a given one, where the placement does
  not apply. There is no separate executor conformance suite to parametrise; the
  executor's own tests are of `LocalExecutor` and of `RemoteExecutor` over a
  socketpair.
- Seven conformance cases use a workspace's handles after closing it. Closing a
  `LocalProcessWorkspace` ends its daemon and every handle with it, so those
  cases are skipped for it, and `test_exec_launcher.py` checks from outside the
  daemon that closing it ends the commands and jobs it ran.

### P2b: container executor

**Deferred.** P2b is not built in this round; P3 is built ahead of it. What
waits with it: the Docker and Incus attachments and the hostile-container
discipline below; sharing a socket across users (section 5); the delivery
question of section 14, item 1; and the evaluation of `fork(kind="sandbox")`
that follows P2b. Rows 28 to 30 of 10.1, first assigned here, moved to P3. The
debts P1 and P0b left for P2b are in the "built differently" list of P1: what an
error tells the other side, path containment for a lent workspace, and the key,
owner and process-group gaps of reclaim over the wire.

**Deliverable.** `--workspace docker:<name>` and `--workspace incus:<name>`
attach to `tau-exec` running inside an existing container. The core daemon needs
only Python, `tau_exec`, `tau_wire`, `cbor2` and Pillow there, not the agent
packages; how those are delivered into the container, and which Python versions
they must therefore run on, is open (section 14). The socket reaches the host
through a bind-mounted directory (docker) or a proxy or disk device (incus). A
helper command prints what to add to a container to make it usable.

**Hostile from the first commit.** Host-side limits on frame size, in-flight
calls, stream bytes per call, and call rate; every reply validated for type and
bounds; `PathMap` in force (10.3); no executor-supplied string used as a host
path, a host command, or an extension to load; the daemon runs as an
unprivileged user in the container and enforces no path policy of its own
(section 5).

**Tests.** The conformance suite against a real container in CI where a
container runtime is available, and against a `tau-exec` subprocess with a
hostile test double elsewhere: oversized frames, lying lengths, replies of the
wrong type, paths with `..` and absolute host paths, a flood of stream items
beyond credit, a peer that goes silent.

**Exit criterion.** A session runs end to end in a container with no provider
credential and no session file inside it (asserted by a test that searches the
container's filesystem and environment), and every hostile case ends in a clean
tool error or a closed connection, never a host-side exception escaping the
workspace layer.

**Commits.**

1. Package `tau_exec` and `tau_wire` so they install without the agent packages
   or their dependencies, by the delivery route chosen (section 14).
2. Host-side limits and reply validation, with the hostile test double.
3. Docker attach: locate the socket, handshake, token.
4. Incus attach.
5. `PathMap` for non-identity placements: skill and transcript copy-in.
6. Unprivileged operation of the daemon.
7. Container CI job; dev-note; user docs including the trust table of section 5.

After P2b: evaluate `fork(kind="sandbox")` against the questions in 6.5, and
record the result here.

### Track A phases

Independent of P0-P2; can start at any time.

- **A1: extension UI subprotocol over RPC.** Dialog requests and responses as
  JSONL, matching Pi's. *Test:* an extension's `confirm` answered by an RPC
  client. *Exit:* the Phase 28 table row moves from deferred to supported.
  Commits: bridge, protocol, tests and docs.
- **A2: split `RpcServer` into core and transport; number events.** No behaviour
  change for `--mode rpc`. *Test:* existing RPC tests unchanged; `seq` is
  contiguous. Commits: split, `seq`, ring buffer.
- **A3: `tau serve`.** Socket listener, peer check, token file, `attach` with
  snapshot and replay, detach without cancel. *Test:* disconnect during a
  streaming turn, re-attach with and without a `seq`, compare the client's
  reconstructed transcript with the session's. *Exit:* a client can drop and
  re-attach at any point of a turn and converge on the same state. Commits:
  listener and auth, attach snapshot, ring replay, lifecycle and linger, docs.
- **A4: several clients.** Controller and observers, `control`, dialogs while
  detached. *Test:* two clients, one forbidden command, one take-over. Commits:
  roles, `control`, dialog routing, docs.

### P3: `SessionClient` on the wire; remote TUI

**Deliverable.** A `SessionClient` capability whose methods are the `RpcSession`
surface and whose events are a stream to a sink. The JSONL protocol becomes one
adapter over it, so `tau serve` and `--mode rpc` share one implementation with
the binary wire. Last, a TUI that runs against a `SessionClient`, and that
reaches no file but through it: the sidebar editor, the template editor and
project themes (10.1, rows 28 to 30) read and save through the client, with an
atomic, mode-keeping, compare-and-replace save in the workspace for project
files.

**Why the TUI is last.** It is about 17,700 lines; a `grep` finds 34 distinct
`session.<member>` names in four of its files and more through helpers, nearly
all read synchronously from render and key handlers; and it imports 27
`tau_coding` modules besides its own package. Extension widgets are Textual
objects and cannot cross a wire at all, which is what `setup_frontend` is for:
frontend extension code runs in the frontend's process.

**Tests.** The Pi contract suite of the interchangeability plan against the
JSONL adapter over `SessionClient`. For the TUI, the existing pilot tests
against an in-process `SessionClient` first, then a remote one.

**Exit criterion.** JSONL adapter: contract suite green and the old dispatch
code deleted. TUI: every `session.` access in `tui/` goes through a client-side
state object fed by events, verified by removing the import of
`tau_coding.session` from the TUI package. Rows 28 to 30 of 10.1: the TUI
package opens no resource or theme file itself, and a save of a file that
changed after the editor opened is refused.

**Commits (outline).** Interface declaration; server over `CodingSession`; JSONL
adapter; delete duplicated dispatch; client-side session state for the TUI, one
group of members at a time; the atomic replace in the workspace, and the sidebar
editor, the template editor and themes through the client (10.1, rows 28 to 30);
frontend extension loading in the client process; remote TUI entry point.

**Where the in-process half was built differently.** Recorded with [Phase
37](../architecture/phase-37-session-client.md), which built the client-side
state, the five UI methods of 11.8 and rows 28 to 30 of 10.1, and left the wire
interface, the server, the JSONL adapter and the remote entry point.

- The interface came before the wire, as a Python `Protocol` with one
  implementation in the session's process. The outline has the declaration on
  the wire first.
- `cancel` and `abandon_settle_hooks` are synchronous. An interrupt must take
  effect from a key handler without a turn of the event loop. On a wire they are
  one-way messages.
- The in-process client offers `open_state()`, a state that reads the session
  directly. The TUI uses it for a session in its process, so its behaviour is
  what it was. A second set of pilot tests runs the app on a client without it.
- The snapshot holds tools, the command registry, skills, templates and context
  files by reference. The wire needs a data form of each.
- A whole snapshot is compared and sent after each event of a run. The wire
  should send differences, or coalesce.
- A change made to the session by anything but a client call or a run reaches
  the state only with the next of those.
- The list of saved sessions is a call (`list_sessions`), not part of the
  snapshot.
- `frontend_host` hands the TUI the session's extension runtime, for renderers,
  widgets and key interceptors. It is `None` for a client elsewhere. Loading
  `setup_frontend` code in the client's process was not built: it needs a second
  runtime that is sent the loop's bus events, which has no meaning before there
  is a second process.
- `set_label` answers a timestamp as a float; `queue_follow_up_message` takes
  `custom_type` and `details`; `branch_to_entry` may answer a plain string. They
  are what the TUI needed of the session and were kept as they were.
- `run_tui_app` moved to `tau_coding.tui_launch`, since it builds a session.
  Code that imported it from `tau_coding.tui.app` must change.
- Several TUI key handlers became coroutines. Cycling the model or the thinking
  level now awaits the client inside the handler.
- The login screens still write the credential store of the frontend's own
  process. With a session elsewhere that is the wrong store.
- Rows 28 to 30 go through `SessionClient` calls and not through
  `client.workspace`, because a user-level skill or template is a file of the
  session's host, which is neither the workspace nor the frontend. The calls
  accept only paths of resources the session loaded.
- The save compares the file's contents with what the editor was shown and
  resolves its link again. The TUI keeps no separate record of the link's
  target. A file without a write bit is refused.
- The template editor's save was a plain write. It is now refused when the file
  changed after the editor opened, as the sidebar editor's always was. This is
  the one change a user can see.
- User themes are read on the session's host, not in the frontend's Tau home.
  For a frontend elsewhere the frontend's own themes would be the better answer;
  left open. `theme_dirs` is gone from the client's state, and
  `load_custom_tui_themes` remains for callers that read host directories.
- `Workspace` gained `replace_file`, so an implementer outside this tree must
  add it.
- The TUI's status line orders its entries by key. Its title call replaces the
  session's name within Tau's title, which keeps its mark and spinner, and an
  empty title returns to the session's name. A `/reload` or a session switch
  clears statuses, widgets and title.
- Statuses, widgets and the title are not kept by the session, so a client that
  attaches later is not sent them.
- Commands from several clients are not serialised by the client. `RpcSession`
  does that for JSONL clients today, and the wire half decides where it lives.
- `open_state()` hides a change made in place. The command registry and
  `extension_tool_sources` are mutated where they stand, the snapshot compares
  equal, and no event is sent. The data forms the wire needs will show it.
- `LocalSessionClient.session` is public, and `tui_launch.py` hands the session
  `app.prompt_project_trust` directly. Both go when the session is in another
  process.
- The attached frontend is never detached. Its `clear_components` does nothing,
  and the app does not call `attach_frontend(None)` when it unmounts.
- A resource's file is found by its path string alone, not by its origin, so two
  resources of one path in different places are not told apart.
- `FakeWorkspace.replace_file` models neither links nor modes.
- A theme file that is a dangling symbolic link is skipped without a diagnostic.
- `tui_launch` imports the private `_configure_herdr_textual_mouse` from the TUI
  package.

**Where the wire half was built differently.** Recorded with [Phase
38](../architecture/phase-38-session-client-wire.md), which built the interface
on the wire, its server, the JSONL adapter, `tau attach` and the serialising of
commands.

- The JSONL adapter came before the wire declaration, not after it. Moving
  `RpcCore` onto `SessionClient` showed what the interface still lacked, and the
  declaration was then written once.
- `SessionClient` gained what the JSONL protocol reads and asks: `ModelInfo` in
  the snapshot and `describe_models`, `find_session`, and a `commit` flag on the
  calls that select a model or a thinking level.
- `RpcCore` attaches its dialog bridge when it starts running, through
  `attach_frontend`, and no longer when it is made. Over a client that is not in
  the session's process, two fields of one JSONL reply may come from two
  snapshots.
- Structured values travel as JSON text in `bytes`, not as section 7.3 types.
  Messages, events and records have one JSON form already, which the session
  file and the JSONL protocol use.
- What may be large goes to a sink in chunks of 1 MiB: the snapshot, the
  transcript, each event and the session's entries. A plain reply must fit a 16
  MiB frame, and a value is refused once its chunks pass 1 GiB.
- `attach` answers a subscription number, and the attachment is the first two
  items of the sink. `session_entries` streams to a sink.
- `aclose` is not a wire method. Ending the connection releases what the client
  attached, and the session is closed only by the process that serves it.
- A remote client has no `workspace` and no `frontend_host`.
- The snapshot is still sent whole after each change. The relay to a remote
  frontend drops all but the newest waiting one of a kind, and detaches a
  frontend that lets 64 wait.
- `tau serve` serves the wire on a second socket, `<socket>.wire`, and not on
  the JSONL socket by looking at the first bytes. A JSONL client that connects
  and says nothing still counts as connected and takes its role by the order of
  connecting, which a server that waits for a first byte cannot keep.
  `serve_ready` gained `wireSocket`. The token travels in the handshake.
- A run a wire client starts outlives its connection under `tau serve`, as a
  JSONL client's does. It counts as work for `--linger` and is cancelled when
  the server stops.
- Under `tau serve` a run also outlives the `prompt` call that started it. A
  frontend that leaves in the middle of a turn cancels that call while its
  connection is still open, and the server does not read this as an abort. Only
  `cancel` ends a run early, which is what the TUI's Escape sends. Where runs
  are not kept (`SessionServer` without `runs`), a cancelled call still ends its
  run.
- A queued command in flight (`/compact`, `/resume`) is not kept in this way: it
  is cancelled when the connection that sent it ends.
- A client whose `prompt` call is cancelled waits two seconds for the server to
  say so and then gives up, though the server may still be settling the run.
- JSONL `cycle_thinking_level` now answers `{"level": "xhigh"}`, the bare level,
  which is what Pi answers. Before, the level was the sentence the TUI shows
  (`Thinking mode: xhigh`). A test pins it.
- A JSONL prompt whose command is given up before its first event is cancelled
  through a cancel scope of its own, so a server that stops then does stop.
- Commands are serialised in `SharedSession`, which stands between one client
  and several holders, and not in `SessionClient` itself (11.8). `prompt`, the
  calls that queue, steer and cancel, and every read are not queued.
- `SharedSession` keeps the statuses, widgets and title in force and gives them
  to a frontend that attaches late. What the session asks goes to the frontend
  attached last, and a question not yet answered follows them: it is withdrawn
  and put to a frontend that attaches, and put to the one before when the one
  asked leaves or fails. Under `tau serve` the JSONL core's bridge is always one
  of them, so a question asked with no TUI attached is kept as
  `--detached-dialogs` says and shown to the TUI that attaches next. Keys set by
  an extension that was unloaded since are kept until they are cleared.
- The events of a run reach only the client that started it. Another wire client
  sees the state change and gets the transcript when the run ends; a JSONL
  client is sent neither events nor `transcript_reset` for a wire client's run.
  Fanning a run's events out to every holder is left for a later phase.
- A JSONL client that attaches late still gets what its own replay holds, and
  not what `SharedSession` remembers.
- `setup_frontend` code is still not loaded in the client's process. It needs a
  second extension runtime that is fed the loop's bus events, and the wire does
  not carry those. A TUI attached over the wire has the dialogs, statuses,
  widgets and title of the session's extensions, and none of their renderers,
  Textual widgets or key interceptors.
- Textual finds a widget's app through the context of the running task, and what
  a connection delivers arrives in tasks made before the app was.
  `RemoteSessionClient.deliver_within` names the context to deliver in.
- The TUI leaves when its connection ends, and `tau attach` then exits 1 with
  one line saying so. It does not reconnect.
- `LocalSessionClient.session` is still public, and `tui_launch.py` still hands
  the session the app's trust prompt. `tau attach` builds no session, so neither
  is in its way: trust is settled by `tau serve` before it listens. Making the
  trust prompt a request to the frontend waits for a launcher that starts the
  session's process itself.
- A string with a lone surrogate does not survive the JSON text.

### P4: VMs, supervisor, backbone

Not designed here. The picture: sandboxes are VMs reached over vsock; a trusted
host supervisor and an Eclipse Zenoh backbone carry frames between them; the
supervisor enforces rate limits and wakes a sleeping sandbox once a whole frame
for it has landed, all without parsing payloads; inside each sandbox a Python
SDK decodes CBOR and wraps capability tokens as proxy objects with method-call
and streaming semantics. The SDK is `tau_wire`, which is why it is a package of
its own and not part of `tau_exec`.

## 13. What the earlier phases must not preclude

- **Routing on the header alone.** A supervisor must be able to forward, count,
  limit and prioritise frames from the fixed header. This is the case for the
  kind byte (7.3) and against any design that puts routing facts in the payload.
- **Whole frames as the unit.** Nothing may depend on a frame being delivered in
  pieces, or on two frames arriving together. A router buffers a frame until it
  is complete and then delivers it.
- **Opaque capability IDs.** Both ends treat IDs as random numbers. A router can
  then rewrite or namespace them per link, and three-party handoff can be added
  at that layer.
- **No dependence on connection identity beyond lifetime.** "The connection
  ended" must remain expressible by a router as an event it delivers, so that a
  link through a supervisor can still tear capabilities down.
- **Resumption per link.** `ACK` and `RESUME` describe one link and are told
  apart by the kind byte. A router may pass them through, or end the link on
  each side and keep its own counts and buffers; nothing above the connection
  may depend on which.
- **No ambient host facts in interfaces.** No method returns a file descriptor,
  a pid the caller is expected to signal, or a path the caller is expected to
  open.
- **Wake-safety.** Acknowledgements and credit grants should not require waking
  a sandbox that has nothing to do: an idle connection sends no frames (7.9),
  and persistent work must be visible to the supervisor without decoding (6.4).
- **A small executor.** `tau_exec` and `tau_wire` never import the agent
  packages or their dependencies, which the layering test holds from P0a. The
  core daemon then needs Python and two libraries (`cbor2`, Pillow) in a sandbox
  image. This does not extend to executor-placed extensions, which bring
  dependencies of their own (section 14).
- **A wire usable without an executor.** `tau_wire` stays below `tau_exec` and
  imports nothing from it, so a supervisor-side tool or an in-sandbox SDK can
  use the wire alone.
- **Tools routed by table.** A tool call goes to the executor that published the
  tool, by lookup in the loop's routing table (8.6). Nothing may assume there is
  exactly one executor per loop, that a model-facing name equals an executor
  tool name, or that the table is fixed once a workspace has attached (8.7).
- **No ambient channel to the loop.** An executor calls the loop only through
  capabilities the loop passed it (8.7).

## 14. Risks and open questions

Every point an earlier draft of this note raised for a ruling has been ruled on
and is recorded in section 3 (D13 to D26). What is still open:

1. **Delivering `tau-exec` into a container** (P2b). Pillow is a compiled
   dependency and more native modules are expected (D18), so a zipapp run by the
   container's own Python is no longer the default route. Two remain: a wheel
   installed with `pip` or `uv` into an environment inside the container, or a
   prebuilt image layer. Both can bring their own Python, so `tau_exec` and
   `tau_wire` need no lower version floor than Tau itself. What is open is which
   of the two is the default, and how it meets the exact version match (D23):
   the executor must be the loop's own build, which favours the loop installing
   the wheel at attach over an image layer built some time ago, at the price of
   needing a package index or a wheel cache reachable from inside the container,
   for the right platform.
2. **Dependencies of executor-placed extensions** (8.2, P2a). The short
   dependency list holds for the core daemon, not for extensions: a
   `setup_executor` may import anything its author chose. The daemon needs a way
   to load an extension with its own environment. Candidates: one virtual
   environment per extension with the tool functions run in a helper process of
   that environment, speaking the wire to the daemon; a single shared
   environment the daemon is started in, resolved from all enabled extensions;
   or restricting shipped (user-directory) extensions to the daemon's own
   dependencies and requiring anything heavier to be installed in the image.
   Conflicting versions between two extensions rule out the shared environment
   in general. *Settled for P2a: the third. An extension loaded in the daemon,
   shipped or a project's, imports from the daemon's environment, which in
   `local_process` is Tau's own, and nothing else. An import that fails for want
   of a module is reported with a note saying so. An environment per extension
   is future work, needed once the daemon runs somewhere Tau's environment is
   not (P2b).*
3. **Several workspaces** (8.6): whether the primary can change; what attaching
   mid-session costs the prompt cache; what sub-agents inherit; untrusted
   secondary workspaces.
4. **Executor copies of output** (10.3): when and whether the loop writes back a
   copy the executor no longer has, and how the executor sweeps them.
5. **`fork(kind="sandbox")`** (6.5), evaluated after P2b.
6. **Persistent capabilities** (6.4): P0b ends with a verdict, and "drop" is an
   acceptable one. Dropping would mean background jobs die with the connection
   in split placements, a grace period after its link is lost. *Settled: keep,
   with `sweep_jobs` added (section 6.4). The persistent flag and the owner are
   recorded. Over the wire the token is signed and reclaim requires the flag and
   the signature; checking the owner is left to P2b (section 12, P1).*
7. **Credentials for a sandboxed loop** (11.7).
8. **Future work listed in 8.7**: local MCP servers, prompt contributions and
   event subscriptions from the executor. Not designed; checked for conflicts
   only.

Risks:

- **A crashed loop leaves unpersisted jobs running** (6.4). Known gap, P0b. The
  close rule is code that runs in `aclose`; a loop that is killed, or a process
  that exits without closing its workspace, ends nothing, and each job runs to
  its cap or for ever if it has none. A wire executor closes the gap for split
  placements, since it sees the connection end. For `in_process` it needs the
  job's supervisor to watch a pipe from the loop and end the job when the pipe
  closes, unless the job was persisted. That is not built.
- **`cbor2` on hostile bytes** (7.11). Its built-in tag handling and its
  recursion run before our validation. The mitigations are the frame bound and
  the fuzz suite, not a restricted decoder.
- **Third-party extensions break** (8.4). Every extension written against
  `setup()` stops loading at P0e. The diagnostic and the porting guide are the
  whole mitigation; there is no compatibility period.
- **Project extensions lose loop and frontend features in every placement**
  (8.3), including in-process, where they have them today. Accepted for now
  (D25); what they need is to be added to the executor's interfaces as it comes
  up.
- **Resumption is the most intricate part of the wire** (7.9). Counting only
  works if both sides agree exactly on which frames are counted, and an error
  there duplicates or loses a frame silently. The tests in P1 that cut a link in
  the middle of a frame are the defence. Two further costs: after a peer has
  really died, a turn now waits out the acknowledgement timeout and the grace
  period before it fails, where it used to fail at once; and during an outage
  the executor keeps processes alive for a loop that may never return.
- **A resume token is a bearer secret** (7.10). Anyone who holds it and can
  reach the socket can take over the connection for as long as it lives. It is
  held in memory only, and the socket's own access control (11.5) still applies.
- **Full output on the wire** (10.3). A very large result is sent whole and
  stored twice. The tools' own output bounds are what limit this, and they
  should be checked against the frame and stream limits in P1.
- **Exact version match** (7.10) makes a stale daemon or an old container image
  a hard failure at connect. That is intended, but the error must say what to
  do. The persisted-job registry is a compatibility surface the handshake does
  not cover.
- **Async conversion blast radius.** `_load_session_resources`, the skill and
  template loaders, and trust detection are synchronous and exported from
  `tau_coding`. P0a keeps the synchronous functions for host paths and adds
  async ones; some third-party callers may still break.
- **Trust keys.** Project trust is stored against a canonical host path. A
  container workspace's `/work` is not a host path, and two containers may share
  one. The key becomes the pair of workspace ID and path, which makes trust
  decisions less reusable.
- **Prompt drift between placements.** The system prompt names the working
  directory and the shell; a session resumed in a different placement gets a
  different prompt and loses its provider cache.
- **Divergence cost.** A permanently forked tau-subagents is several thousand
  lines whose upstream fixes must be ported by hand.
- **Two places a tool can live.** Loop-placed and executor-placed tools will be
  confused by extension authors. The documentation needs the one rule of 8.4 and
  the loader needs clear diagnostics.
- **Debuggability.** A traceback that ends in `RemoteError` is harder to act on
  than a local one. The executor should log full tracebacks on its side and the
  loop should surface how to find them.

## 15. How this maps to Pi's design

Pi keeps the agent in one process: the loop, the tools, the extensions and the
session all share a runtime, and the one edge it serialises is the frontend
edge, as JSONL RPC. Tau has followed that exactly, and its layering rule
("AgentHarness is the reusable brain, AgentSession is the coding environment,
the TUI is one possible frontend") is Pi's.

Against that baseline:

- **Track A stays within Pi's design.** `tau serve` is Pi's RPC mode with a
  longer lifetime and an attach cursor. Its wire contract remains Pi's; the
  additions are fields and commands a Pi client does not need. The
  interchangeability goal in the [RPC
  plan](rpc-runtime-interchangeability-plan.md) is unaffected.
- **Track B is a deliberate departure.** Pi has no executor boundary: its tools
  take operations objects (Tau's `ReadOperations` is a port of that idea) but
  they are in-process seams for testing and for remote filesystems, not a trust
  boundary. The `Workspace` interface generalises that seam from "pluggable
  read" to "everything a session does to its directory", moves the built-in
  tools themselves to the far side of it, and then puts a wire behind it.
- **Extension placements depart further.** Pi's extension is one module with one
  activation function holding loop, tool and UI authority together, as Tau's
  `setup()` does. Three entry points, with `setup()` removed, end source
  compatibility with that shape: porting a Pi extension now means splitting it
  by environment, where before it meant translating it. That cost is accepted
  (D9).
- **`tau_agent` is untouched** apart from one awaitable. The portable loop still
  knows nothing of workspaces, wires or placements; it calls
  `AgentTool.execute`, and whether that crosses a process boundary is the coding
  layer's business. This is the same separation that keeps Textual out of the
  harness, applied to a second edge.
