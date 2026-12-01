"""An executor on the far side of a connection.

`ExecutorServer` answers for an `Executor` it was given; `RemoteExecutor` is
an `Executor` whose every method is a call to one. `serve_executor` and
`connect_executor` set up the two ends of a connection for them.

What crosses is `ExecutorCalls`, not `Executor` itself: a `ToolCallContext`
holds a cancel signal, which is not data. Its other fields travel as
arguments of `call_tool`, and the signal travels as the wire's own `CANCEL`.

How a call is stopped
---------------------

Setting `ToolCallContext.cancel` on the calling side sends `CANCEL`. The
serving side sets the tool's own signal, and the tool has `cancel_grace`
seconds to return what it has, which is then the call's outcome. A tool
still running after that has its task cancelled, and the call ends on the
calling side as a cancelled task does, with `asyncio.CancelledError`, so that
a caller sees one thing whether it or the executor gave up first. A tool
whose spec says `abort_on_cancel=False` is left to finish.

Cancelling the task that awaits `call_tool` does the same, but does not wait
for the outcome.

Whose workspace a tool acts on
-----------------------------

A call names a workspace. One that the executor itself serves, which is what
`RemoteExecutor.workspace` returns, reaches the tool as itself. Any other is
the caller's own, and the caller's files are not the executor's to read: by
default the call names no workspace, and the tool acts on the executor's.

``RemoteExecutor(stub, lend_workspace=True)`` lends instead. The caller's
workspace is served to the executor for the length of the call, and taken
back when the call ends: a capability the executor kept is refused from then
on. While it is lent the executor can do with it all the workspace allows;
nothing confines it to a root (see `tau_exec.remote`).

Sizes
-----

A reply is one frame. An outcome too large for that is sent as a stream of
bytes on a sink the caller passes with every call, and the reply says how
many to expect. Arguments get no such help: a call whose arguments do not
fit a frame is refused before it is sent. A partial outcome too large for a
frame is dropped, as an update a caller may miss.

A tool's bug
------------

An exception a tool raised that the interface does not name arrives as
`RemoteToolError`, whose text is the exception's own: the model is shown the
words it would be shown had the tool run in this process. An executor served
with `redact_errors=True` sends no words, and the text is "the call failed".
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol, cast

from tau_exec.executor import (
    CancelSignal,
    Executor,
    ModelHints,
    ToolCallContext,
    ToolOutcome,
    ToolSpec,
    UnknownToolError,
)
from tau_exec.local_process import KILL_GRACE_SECONDS
from tau_exec.remote import (
    OUTPUT_ITEM_BYTES,
    RemoteWorkspace,
    Vouched,
    WorkspaceServer,
    error_raised,
    error_reply,
    travels,
    wire_version,
)
from tau_exec.stream_end import stream_end
from tau_exec.workspace import Sink, Workspace
from tau_wire import (
    Acceptor,
    Connection,
    InterfaceSpec,
    Link,
    ProtocolError,
    RemoteCancelled,
    RemoteError,
    Served,
    WireError,
    begin_call,
    connect,
    current_call,
    decode_payload,
    encode_payload,
    from_wire,
    interface,
    to_wire,
)

_log = logging.getLogger(__name__)

CANCEL_GRACE_SECONDS = 2 * KILL_GRACE_SECONDS + 0.5
"""How long a tool has to answer its cancel signal before its task is cancelled."""

INLINE_OUTCOME_BYTES = 1024 * 1024
"""An outcome that encodes to more than this is sent as a stream."""

MAX_OUTCOME_BYTES = 256 * 1024 * 1024
"""The largest outcome a caller will put back together."""

travels(UnknownToolError, "not_found")


@dataclass(frozen=True, slots=True)
class StreamedOutcome:
    """The reply to a call whose outcome went to the caller's `overflow` sink."""

    length: int
    """How many bytes the encoded outcome is."""


class ExecutorCalls(Protocol):
    """`Executor`, in the shape it has on the wire."""

    async def workspace(self) -> Workspace: ...

    async def tool_specs(self) -> Sequence[ToolSpec]: ...

    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]: ...

    async def call_tool(
        self,
        tool: str,
        arguments: Mapping[str, object],
        workspace: Workspace | None,
        tool_call_id: str,
        hints: ModelHints,
        env: Mapping[str, str],
        updates: Sink[ToolOutcome] | None,
        overflow: Sink[bytes],
    ) -> ToolOutcome | StreamedOutcome: ...


class RemoteToolError(RemoteError):
    """An exception the executor's side raised and its interface does not name.

    A tool's bug, for one. It reads as the exception did where it was raised:
    `str` gives what that one's `str` gave and no more, so that whoever shows
    it, the loop to the model among them, shows what a tool in this process
    would have. The type's name is in ``data["type"]`` and in the executor's
    log.
    """

    def __str__(self) -> str:
        return self.message


_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,199}\Z")
"""What an exception type's name looks like. An executor's word is not shown otherwise."""


def _error_raised(error: RemoteError) -> BaseException | None:
    known = error_raised(error)
    if known is not None or error.code != "failed":
        return known
    if isinstance(error.data, Mapping):
        name = error.data.get("type")
        if isinstance(name, str) and _TYPE_NAME.match(name):
            return RemoteToolError(error.code, error.message, error.data)
    return None


EXECUTOR: InterfaceSpec[ExecutorCalls] = interface(
    ExecutorCalls,
    methods=("workspace", "tool_specs", "prepare_arguments", "call_tool"),
    name="Executor",
    to_error=error_reply,
    from_error=_error_raised,
)


# -- the serving side ---------------------------------------------------------


class _Updates:
    """Sends a tool's partial outcomes, and does not let one that cannot go stop it."""

    def __init__(self, sink: Sink[ToolOutcome]) -> None:
        self._sink = sink
        self._gone = False

    async def put(self, item: ToolOutcome) -> None:
        if self._gone:
            return
        try:
            await self._sink.put(item)
        except ValueError:
            # Too large for a frame. The outcome at the end is not lost with it.
            return
        except (WireError, RuntimeError):
            self._gone = True

    async def end(self, error: str | None = None) -> None:
        # The call's end is the stream's; `ExecutorServer` sends it.
        return None


class ExecutorServer:
    """Serves an executor to one connection."""

    def __init__(
        self,
        executor: Executor,
        *,
        cancel_grace: float = CANCEL_GRACE_SECONDS,
        inline_outcome_bytes: int = INLINE_OUTCOME_BYTES,
        token_key: bytes | None = None,
    ) -> None:
        self.executor = executor
        self._cancel_grace = cancel_grace
        self._token_key = token_key
        self._inline_outcome_bytes = inline_outcome_bytes
        self._workspace: WorkspaceServer | None = None
        self._left_to_finish: frozenset[str] | None = None

    async def workspace(self) -> WorkspaceServer:
        if self._workspace is None:
            self._workspace = WorkspaceServer(
                await self.executor.workspace(), token_key=self._token_key
            )
        return self._workspace

    async def tool_specs(self) -> Sequence[ToolSpec]:
        specs = await self.executor.tool_specs()
        self._left_to_finish = frozenset(spec.name for spec in specs if not spec.abort_on_cancel)
        return specs

    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        return await self.executor.prepare_arguments(tool, arguments)

    async def call_tool(
        self,
        tool: str,
        arguments: Mapping[str, object],
        workspace: object,
        tool_call_id: str,
        hints: ModelHints,
        env: Mapping[str, str],
        updates: Sink[ToolOutcome] | None,
        overflow: Sink[bytes],
    ) -> ToolOutcome | StreamedOutcome:
        signal = CancelSignal()
        call = current_call()
        try:
            if call is not None:
                # From here a `CANCEL` asks the tool to stop. Until the specs
                # say the tool may be cut short, it is not.
                call.on_cancel(signal.set, abort_after=None)
                if self._left_to_finish is None:
                    await self.tool_specs()
                assert self._left_to_finish is not None
                if tool not in self._left_to_finish:
                    call.on_cancel(signal.set, abort_after=self._cancel_grace)
            ctx = ToolCallContext(
                workspace=(
                    await self.executor.workspace()
                    if workspace is None
                    else _local_workspace(workspace)
                ),
                tool_call_id=tool_call_id,
                hints=hints,
                updates=None if updates is None else _Updates(updates),
                cancel=signal,
                env=env,
            )
            outcome = await self.executor.call_tool(tool, arguments, ctx)
            payload = encode_payload(to_wire(outcome, ToolOutcome))
            inline, piece = self._inline_outcome_bytes, OUTPUT_ITEM_BYTES
            if call is not None:
                # Half a frame leaves room for whatever goes around the bytes.
                room = call.connection.max_frame // 2
                inline, piece = min(inline, room), min(piece, room)
            if len(payload) <= inline:
                return outcome
            for start in range(0, len(payload), piece):
                await overflow.put(payload[start : start + piece])
            return StreamedOutcome(len(payload))
        finally:
            # Both streams end before the reply goes, whatever the reply is.
            for sink in (updates, overflow):
                if sink is not None:
                    with suppress(Exception):
                        await sink.end()


def _local_workspace(workspace: object) -> Workspace:
    """The workspace a tool should act on, for the capability a call named."""
    if isinstance(workspace, WorkspaceServer):
        # One this side serves: the tool uses it directly.
        return workspace.workspace
    # One the caller hosts. The tool reaches it back over the connection.
    return RemoteWorkspace(cast(Workspace, workspace))


def serve_executor(executor: Executor, **options: Any) -> Acceptor:
    """The acceptor that gives each connection `executor` as its root.

    Hand it links with `accept`. `options` are `tau_wire.Acceptor`'s. A caller
    reads what a tool's unexpected exception said, as it does a local tool's,
    unless `redact_errors=True` is among them.
    """
    options.setdefault("version", wire_version())
    options.setdefault("redact_errors", False)
    return Acceptor(
        roots={EXECUTOR.name: lambda _: Served(ExecutorServer(executor), EXECUTOR)}, **options
    )


# -- the calling side ---------------------------------------------------------


class _UpdateRelay:
    """Passes partial outcomes on, and keeps the stream's end to itself.

    A caller's update sink belongs to the caller: a local executor never ends
    it, so neither does a remote one.
    """

    def __init__(self, sink: Sink[ToolOutcome]) -> None:
        self._sink = sink
        self.ended = asyncio.Event()

    async def put(self, item: ToolOutcome) -> None:
        await self._sink.put(item)

    async def end(self, error: str | None = None) -> None:
        self.ended.set()


class _Overflow:
    """Collects an outcome that came as a stream."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._parts: list[bytes] = []
        self._size = 0
        self._refused = False
        self.ended = asyncio.Event()

    async def put(self, item: bytes) -> None:
        self._size += len(item)
        if self._size > self._limit:
            self._parts.clear()
            self._refused = True
            raise ValueError(
                f"the outcome is over the {self._limit} bytes this side will put together"
            )
        self._parts.append(item)

    async def end(self, error: str | None = None) -> None:
        self.ended.set()

    def outcome(self, length: int) -> ToolOutcome:
        if self._refused:
            raise ValueError(
                f"the outcome is over the {self._limit} bytes this side will put together"
            )
        data = b"".join(self._parts)
        if len(data) != length:
            raise ProtocolError(f"a streamed outcome of {length} bytes came as {len(data)}")
        return cast(ToolOutcome, from_wire(decode_payload(data), ToolOutcome))


class RemoteExecutor:
    """An `Executor` served over a connection.

    With `lend_workspace`, a call whose context names a workspace of the
    caller's own serves it to the executor until the call ends. Without, such
    a call runs on the executor's workspace. See the module's notes.

    `vouched` is what the host knows of the executor's workspace, as for
    `RemoteWorkspace`.
    """

    def __init__(
        self,
        stub: ExecutorCalls,
        *,
        max_outcome_bytes: int = MAX_OUTCOME_BYTES,
        lend_workspace: bool = False,
        vouched: Vouched | None = None,
    ) -> None:
        self._stub = stub
        self._vouched = vouched
        self._max_outcome_bytes = max_outcome_bytes
        self._lend_workspace = lend_workspace
        self._workspace: RemoteWorkspace | None = None

    async def workspace(self) -> Workspace:
        if self._workspace is None:
            self._workspace = RemoteWorkspace(await self._stub.workspace(), vouched=self._vouched)
        return self._workspace

    async def tool_specs(self) -> Sequence[ToolSpec]:
        return await self._stub.tool_specs()

    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        return await self._stub.prepare_arguments(tool, arguments)

    async def call_tool(
        self, tool: str, arguments: Mapping[str, object], ctx: ToolCallContext
    ) -> ToolOutcome:
        workspace = ctx.workspace
        lent: WorkspaceServer | None = None
        named: object = None
        if isinstance(workspace, RemoteWorkspace):
            named = workspace.stub
        elif self._lend_workspace:
            # A workspace of the caller's own: the executor is lent it.
            # Its jobs are the caller's, however the loan ends.
            named = lent = WorkspaceServer(workspace, lent=True)
        try:
            return await self._call(tool, arguments, named, ctx)
        finally:
            if lent is not None:
                # Whatever the executor kept of it is of no more use. It is
                # refused from the first step of this, so a part of the loan
                # that would not close is no reason to lose the tool's outcome.
                try:
                    await asyncio.shield(lent.revoke())
                except Exception:
                    _log.warning("a lent workspace was not closed cleanly", exc_info=True)

    async def _call(
        self, tool: str, arguments: Mapping[str, object], named: object, ctx: ToolCallContext
    ) -> ToolOutcome:
        updates = None if ctx.updates is None else _UpdateRelay(ctx.updates)
        overflow = _Overflow(self._max_outcome_bytes)
        call = await begin_call(
            self._stub,
            "call_tool",
            tool,
            arguments,
            named,
            ctx.tool_call_id,
            ctx.hints,
            dict(ctx.env),
            updates,
            overflow,
        )

        async def pass_on_cancel() -> None:
            await ctx.cancel.wait()
            call.cancel()

        watcher = asyncio.ensure_future(pass_on_cancel())
        try:
            reply = await call.result()
        except RemoteCancelled:
            if ctx.cancel.is_set():
                # The executor gave up on the tool, as this side would have.
                raise asyncio.CancelledError from None
            raise
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
        # The reply can overtake the last of a stream on its way to a sink. A
        # cancel still stops the call here: the streams then have a moment.
        streams = [stream.ended for stream in (updates, overflow) if stream is not None]
        ended = await stream_end(streams, ctx.cancel)
        if isinstance(reply, StreamedOutcome):
            if not ended:
                # Given up on as a call is, with only part of its outcome.
                raise asyncio.CancelledError
            return overflow.outcome(reply.length)
        # Whole without the stream: only the updates on the way are missed.
        return cast(ToolOutcome, reply)

    async def aclose(self) -> None:
        """Give the executor back. The connection is closed by whoever opened it."""
        if self._workspace is not None:
            await self._workspace.aclose()
        release = getattr(self._stub, "release", None)
        if release is not None:
            release()


async def connect_executor(link: Link, **options: Any) -> tuple[Connection, RemoteExecutor]:
    """Open a connection over `link` to a served executor.

    Returns the connection, for the caller to close, and the executor.
    `options` are `tau_wire.connect`'s.

    An executor of another build refuses: `RemoteError` with the code
    ``version_mismatch``, whose message names both builds and what to do.
    """
    options.setdefault("version", wire_version())
    try:
        connection, stub = await connect(link, want=EXECUTOR, **options)
    except RemoteError as error:
        if error.code != "version_mismatch":
            raise
        remedy = "Reinstall the two so that both come from one release"
        raise RemoteError(error.code, f"{error.message}. {remedy}", error.data) from None
    return connection, RemoteExecutor(stub)


__all__ = [
    "CANCEL_GRACE_SECONDS",
    "EXECUTOR",
    "ExecutorCalls",
    "ExecutorServer",
    "RemoteExecutor",
    "RemoteToolError",
    "StreamedOutcome",
    "connect_executor",
    "serve_executor",
]
