"""A connection: the conversation two peers hold over a link.

A connection owns a read task and a write task. The read task turns the link's
bytes into frames and handles each one without waiting on anything, so a slow
handler never stops replies or cancels behind it from being read. The write
task sends what the rest of the connection queued, in order.

Calls go out with `Connection.call` and come back as a `RETURN` or an `ERROR`.
Calls come in addressed to a capability, and are run by that capability's
`Target`, each in a task of its own.

When the connection ends, for whatever reason, every call still waiting raises
`Disconnected`, every handler still running is cancelled, and every target is
closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import weakref
from collections import deque
from collections.abc import Callable
from typing import Protocol, cast

from tau_wire.errors import (
    CANCELLED,
    ERROR_CODES,
    CallTimeout,
    Disconnected,
    ProtocolError,
    RemoteCancelled,
    RemoteError,
)
from tau_wire.exports import BOOTSTRAP_ID, DEFAULT_MAX_EXPORTS, ExportTable, RemoteRef
from tau_wire.frames import DEFAULT_MAX_FRAME, Frame, Kind, pack_frame
from tau_wire.links import FramedLink, Link, LinkLost
from tau_wire.payload import (
    DEFAULT_LIMITS,
    Hosted,
    Limits,
    decode_payload,
    encode_payload,
    hosted_in,
)
from tau_wire.schema import ValidationError

DEFAULT_SEND_BUFFER = 4 * DEFAULT_MAX_FRAME
DEFAULT_MAX_INBOUND_CALLS = 1024
CLOSE_FLUSH_SECONDS = 1.0
DEFAULT_CANCEL_GRACE = 2.0


class InboundCall:
    """A call this side is answering, as its target sees it.

    A target that can stop early and still give an answer says so with
    `on_cancel`. Otherwise a `CANCEL` from the peer cancels the handler task.
    """

    __slots__ = (
        "_abort_after",
        "_on_cancel",
        "_timer",
        "arguments",
        "cancel_requested",
        "capability_id",
        "connection",
        "correlation_id",
        "replied",
        "started",
        "task",
    )

    def __init__(self, connection: Connection, capability_id: int, correlation_id: int) -> None:
        self.connection = connection
        self.capability_id = capability_id
        self.correlation_id = correlation_id
        self.cancel_requested = False
        self.started = False
        self.replied = False
        self.arguments: object = None
        self.task: asyncio.Task[None] | None = None
        self._on_cancel: Callable[[], None] | None = None
        self._abort_after: float | None = None
        self._timer: asyncio.TimerHandle | None = None

    def on_cancel(self, callback: Callable[[], None], *, abort_after: float | None) -> None:
        """Have a `CANCEL` run `callback` in place of cancelling the handler task.

        The task is still cancelled `abort_after` seconds later if it has not
        replied by then; None leaves it to finish in its own time.
        """
        self._on_cancel = callback
        self._abort_after = abort_after
        if self.cancel_requested:
            self._act_on_cancel()

    def request_cancel(self) -> None:
        if self.cancel_requested:
            return
        self.cancel_requested = True
        self._act_on_cancel()

    def _act_on_cancel(self) -> None:
        task = self.task
        if task is None or task.done():
            return
        if self._on_cancel is None:
            task.cancel()
            return
        self._on_cancel()
        if self._abort_after is not None:
            loop = asyncio.get_running_loop()
            self._timer = loop.call_later(self._abort_after, task.cancel)

    def finish(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None


_current_call: contextvars.ContextVar[InboundCall | None] = contextvars.ContextVar(
    "tau_wire_current_call", default=None
)


def current_call() -> InboundCall | None:
    """The call the running task is answering, if it is answering one."""
    return _current_call.get()


class PendingCall:
    """A call this side made and has not yet had the reply to."""

    __slots__ = ("_cancel_sent", "_future", "capability_id", "connection", "correlation_id")

    def __init__(
        self,
        connection: Connection,
        capability_id: int,
        correlation_id: int,
        future: asyncio.Future[object],
    ) -> None:
        self.connection = connection
        self.capability_id = capability_id
        self.correlation_id = correlation_id
        self._future = future
        self._cancel_sent = False

    def cancel(self) -> None:
        """Ask the peer to stop the call. The reply is still to be waited for."""
        if self._cancel_sent or self._future.done():
            return
        self._cancel_sent = True
        self.connection._send(Frame(Kind.CANCEL, self.capability_id, self.correlation_id))

    async def wait(self, *, timeout: float | None = None) -> object:
        """Return the decoded result, or raise what the call failed with.

        If the waiting task is cancelled, or `timeout` seconds pass, the peer
        is asked to stop and given the connection's grace period to say that
        it has. Then `CancelledError` or `CallTimeout` is raised.
        """
        future = self._future
        try:
            if timeout is None:
                return await asyncio.shield(future)
            async with asyncio.timeout(timeout):
                return await asyncio.shield(future)
        except TimeoutError:
            if future.done() and not future.cancelled():
                raise
            await self._abandon()
            raise CallTimeout(f"no reply within {timeout} seconds") from None
        except asyncio.CancelledError:
            await self._abandon()
            raise

    async def _abandon(self) -> None:
        """Send `CANCEL`, wait out the grace period, and let go of the reply."""
        future = self._future
        self.cancel()
        interrupted = False
        if not future.done():
            grace = asyncio.ensure_future(
                asyncio.wait({future}, timeout=self.connection.cancel_grace)
            )
            while not grace.done():
                try:
                    await asyncio.shield(grace)
                except asyncio.CancelledError:
                    # Already stopping; the wait is bounded, so see it through.
                    interrupted = True
        if not future.done():
            # A reply that comes later is dropped when it arrives.
            future.cancel()
        elif not future.cancelled() and future.exception() is None:
            self.connection.discard(future.result())
        if interrupted:
            raise asyncio.CancelledError


class Target(Protocol):
    """Something a peer can call: an entry of the export table."""

    async def invoke(self, method: str, arguments: dict[str, object], call: InboundCall) -> object:
        """Run a method and return its result, ready for the payload codec.

        `arguments` is the decoded map, not yet checked against anything.
        Raise `ValidationError` for arguments that do not fit, and
        `RemoteError` to choose the error code the caller sees.
        """
        ...

    async def aclose(self) -> None:
        """Called once, when the last reference goes or the connection ends."""
        ...


class StreamTarget(Protocol):
    """A target that takes the frames of a stream."""

    def on_item(self, frame: Frame) -> None: ...

    def on_end(self, frame: Frame) -> None: ...


class CreditTaker(Protocol):
    """The sending end of a stream, as the connection sees it."""

    def add_credit(self, amount: int) -> None: ...

    def wake(self) -> None: ...


class Connection:
    """One side of a conversation over a link.

    Give it a link whose preamble has not been exchanged, then `start` it.
    `bootstrap` is the target of capability 0.
    """

    def __init__(
        self,
        link: Link | FramedLink,
        *,
        bootstrap: Target | None = None,
        max_frame: int = DEFAULT_MAX_FRAME,
        limits: Limits = DEFAULT_LIMITS,
        send_buffer: int = DEFAULT_SEND_BUFFER,
        max_inbound_calls: int = DEFAULT_MAX_INBOUND_CALLS,
        max_exports: int = DEFAULT_MAX_EXPORTS,
        stream_window: int = 256 * 1024,
        cancel_grace: float = DEFAULT_CANCEL_GRACE,
    ) -> None:
        self._opened = asyncio.Event()
        if isinstance(link, FramedLink):
            self._opened.set()
        self._io = link if isinstance(link, FramedLink) else FramedLink(link, max_frame=max_frame)
        self._max_frame = max_frame
        self.limits = limits
        self._send_buffer = send_buffer
        self._max_inbound_calls = max_inbound_calls

        self.exports = ExportTable(max_exports=max_exports)
        if bootstrap is not None:
            self.exports.set_bootstrap(bootstrap)
        self.stream_window = stream_window
        self.cancel_grace = cancel_grace
        self._senders: weakref.WeakValueDictionary[int, CreditTaker] = weakref.WeakValueDictionary()
        self._closers: set[asyncio.Task[None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

        self._next_call_id = 1
        self._calls: dict[int, asyncio.Future[object]] = {}
        self._handlers: dict[int, InboundCall] = {}

        self._outbox: deque[bytes] = deque()
        self._queued = 0
        self._outbox_changed = asyncio.Event()

        self._reader: asyncio.Task[None] | None = None
        self._writer: asyncio.Task[None] | None = None
        self._teardown: asyncio.Task[None] | None = None
        self._ended: BaseException | None = None
        self._closing = False
        self._done = asyncio.Event()
        self._end_callbacks: list[Callable[[Connection], None]] = []
        self._awaiting_hello = False
        self._hello_timer: asyncio.TimerHandle | None = None
        self._hello_seconds = 0.0
        self._close_after_reply = False
        self._closer: asyncio.Task[None] | None = None
        self.grace_seconds = 0
        self.resume_token = b""

    # -- life -----------------------------------------------------------------

    def start(self) -> None:
        """Begin reading and writing. Call it once, inside the event loop."""
        if self._reader is not None:
            raise RuntimeError("the connection was already started")
        self._loop = asyncio.get_running_loop()
        if self._awaiting_hello:
            self._hello_timer = self._loop.call_later(
                self._hello_seconds, self.fail, ProtocolError("no hello in time")
            )
        self._reader = asyncio.create_task(self._read_frames(), name="tau-wire-read")
        self._writer = asyncio.create_task(self._write_frames(), name="tau-wire-write")

    @property
    def max_frame(self) -> int:
        return self._max_frame

    def set_max_frame(self, max_frame: int) -> None:
        """Lower the frame bound to what the handshake settled."""
        self._max_frame = max_frame
        self._io.decoder.max_frame = max_frame

    def on_end(self, callback: Callable[[Connection], None]) -> None:
        """Have `callback` run when the connection ends, before it is cleaned up."""
        self._end_callbacks.append(callback)

    def expect_hello(self, seconds: float) -> None:
        """Before `start`: take nothing but the `hello` call first, and that soon."""
        self._awaiting_hello = True
        self._hello_seconds = seconds

    def greeted(self) -> None:
        """The handshake is done."""
        if self._hello_timer is not None:
            self._hello_timer.cancel()
            self._hello_timer = None

    def close_after_reply(self) -> None:
        """Called by a handler: close the connection once its reply has gone."""
        self._close_after_reply = True

    @property
    def closed(self) -> bool:
        return self._ended is not None

    @property
    def end_reason(self) -> BaseException | None:
        """Why the connection ended, once it has."""
        return self._ended

    async def aclose(self) -> None:
        """End the connection, after sending what is already queued.

        Returns when every handler has stopped and every target is closed.
        """
        flushable = self._writer is not None and self._opened.is_set()
        if self._ended is None and flushable and not self._closing:
            self._closing = True
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._flushed(), CLOSE_FLUSH_SECONDS)
        self._end(Disconnected("the connection was closed"))
        teardown = self._teardown
        assert teardown is not None
        await asyncio.shield(teardown)

    async def wait_closed(self) -> None:
        """Return once the connection has ended and cleaned up."""
        await self._done.wait()

    def fail(self, error: ProtocolError) -> None:
        """End the connection because the peer broke the protocol."""
        self._end(error)

    def _end(self, reason: BaseException) -> None:
        if self._ended is not None:
            return
        self._ended = reason
        self.greeted()
        for callback in self._end_callbacks:
            callback(self)
        self._end_callbacks.clear()
        for future in self._calls.values():
            if not future.done():
                future.set_exception(Disconnected(str(reason) or type(reason).__name__))
        self._calls.clear()
        for sender in list(self._senders.values()):
            sender.wake()
        self._outbox_changed.set()
        self._teardown = asyncio.create_task(self._tear_down(), name="tau-wire-teardown")

    async def _tear_down(self) -> None:
        try:
            handlers = [call.task for call in self._handlers.values() if call.task is not None]
            for task in handlers:
                task.cancel()
            if handlers:
                await asyncio.wait(handlers)
            if self._closers:
                await asyncio.wait(self._closers)
            for target in self.exports.clear():
                await _close_target(target)
            await self._io.close()
            workers = [task for task in (self._reader, self._writer) if task is not None]
            for task in workers:
                task.cancel()
            if workers:
                await asyncio.wait(workers)
        finally:
            self._done.set()

    # -- writing --------------------------------------------------------------

    def _send(self, frame: Frame) -> None:
        """Queue a frame. Never waits; see `_room` for the bound."""
        if self._ended is not None:
            return
        data = pack_frame(frame, max_frame=self._max_frame)
        self._outbox.append(data)
        self._queued += len(data)
        self._outbox_changed.set()

    async def _room(self) -> None:
        """Wait until the send buffer has room, or raise `Disconnected`."""
        while self._ended is None and self._queued > self._send_buffer:
            self._outbox_changed.clear()
            await self._outbox_changed.wait()
        if self._ended is not None:
            raise Disconnected(str(self._ended))

    async def _flushed(self) -> None:
        while self._ended is None and self._outbox:
            self._outbox_changed.clear()
            await self._outbox_changed.wait()

    async def _write_frames(self) -> None:
        try:
            await self._opened.wait()
            while self._ended is None:
                while self._outbox:
                    data = self._outbox[0]
                    await self._io.write(data)
                    self._outbox.popleft()
                    self._queued -= len(data)
                    self._outbox_changed.set()
                self._outbox_changed.clear()
                if not self._outbox and self._ended is None:
                    await self._outbox_changed.wait()
        except LinkLost as error:
            self._end(Disconnected(f"the link was lost: {error}"))
        except ProtocolError as error:
            self._end(error)

    # -- reading --------------------------------------------------------------

    async def _read_frames(self) -> None:
        try:
            if not self._opened.is_set():
                await self._io.open()
                self._opened.set()
            while self._ended is None:
                self._on_frame(await self._io.read_frame())
        except LinkLost as error:
            self._end(Disconnected(f"the link was lost: {error}"))
        except ProtocolError as error:
            self._end(error)

    def _on_frame(self, frame: Frame) -> None:
        kind = frame.kind
        if self._awaiting_hello:
            if kind is not Kind.CALL or frame.capability_id != BOOTSTRAP_ID:
                raise ProtocolError("the first frame must be the hello call")
            self._awaiting_hello = False
        if kind is Kind.CALL:
            self._on_call(frame)
        elif kind is Kind.RETURN:
            result = decode_payload(frame.payload, self.limits)
            future = self._reply(frame)
            if future.done():
                # Nobody will take the capabilities in it, so hand them back.
                self.discard(result)
            else:
                future.set_result(result)
        elif kind is Kind.ERROR:
            error = _read_error(frame.payload, self.limits)
            if isinstance(error, RemoteError):
                # An error carries data, not capabilities.
                self.discard(error.data)
            future = self._reply(frame)
            if not future.done():
                future.set_exception(error)
        elif kind is Kind.RELEASE:
            count = decode_payload(frame.payload, self.limits)
            if type(count) is not int:
                raise ProtocolError("malformed release")
            target = self.exports.release(frame.capability_id, count)
            if target is not None:
                self._close_soon(target)
        elif kind is Kind.CANCEL:
            if frame.payload:
                raise ProtocolError("malformed cancel")
            # The call may have replied already: the two frames crossed.
            call = self._handlers.get(frame.correlation_id)
            if call is not None:
                call.request_cancel()
        elif kind is Kind.ITEM:
            self._stream(frame).on_item(frame)
        elif kind is Kind.END:
            receiver = self._stream(frame)
            receiver.on_end(frame)
            # The end of a stream gives back the reference to its sink.
            self.exports.remove(frame.capability_id)
            self._close_soon(cast(Target, receiver))
        elif kind is Kind.CREDIT:
            amount = decode_payload(frame.payload, self.limits)
            if type(amount) is not int or amount <= 0:
                raise ProtocolError("malformed credit")
            sender = self._senders.get(frame.capability_id)
            # Credit for a stream this side already ended is a harmless late arrival.
            if sender is not None:
                sender.add_credit(amount)
        else:
            raise ProtocolError(f"unexpected {kind.name} frame")

    def _stream(self, frame: Frame) -> StreamTarget:
        export = self.exports.get(frame.capability_id)
        if export is None or not hasattr(export.target, "on_item"):
            raise ProtocolError("stream frame for something that is not a sink")
        return cast(StreamTarget, export.target)

    def _reply(self, frame: Frame) -> asyncio.Future[object]:
        """Close the call a reply answers. Its caller may have stopped waiting."""
        future = self._calls.pop(frame.correlation_id, None)
        if future is None:
            raise ProtocolError("reply to a call that is not in flight")
        return future

    # -- calls out ------------------------------------------------------------

    async def call(
        self,
        capability_id: int,
        method: str,
        arguments: object,
        *,
        timeout: float | None = None,
    ) -> object:
        """Call a method of a capability the peer hosts and return its decoded result.

        `arguments` is the map of arguments, ready for the payload codec.
        Raises `RemoteError` for an error reply, `RemoteCancelled` when the
        peer cancelled the call unasked, `CallTimeout` after `timeout`
        seconds, and `Disconnected` when the connection ended first.
        """
        pending = await self.start_call(capability_id, method, arguments)
        return await pending.wait(timeout=timeout)

    async def start_call(self, capability_id: int, method: str, arguments: object) -> PendingCall:
        """Send a call and return the handle to wait for it, or cancel it, with."""
        payload = encode_payload([method, arguments])
        if len(payload) > self._max_frame:
            raise ValueError(
                f"call of {len(payload)} bytes is over the frame bound of {self._max_frame}"
            )
        await self._room()
        correlation_id = self._next_call_id
        self._next_call_id += 1
        future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        self._calls[correlation_id] = future
        self._send(Frame(Kind.CALL, capability_id, correlation_id, payload))
        return PendingCall(self, capability_id, correlation_id, future)

    # -- capabilities -------------------------------------------------------

    def release_remote(self, capability_id: int, count: int = 1) -> None:
        """Give back references to a capability the peer hosts."""
        if capability_id != BOOTSTRAP_ID:
            self._send(Frame(Kind.RELEASE, capability_id, 0, encode_payload(count)))

    def release_remote_from_anywhere(self, capability_id: int) -> None:
        """`release_remote` for a finalizer, which may run on any thread or after the loop."""
        loop = self._loop
        if loop is None or self._ended is not None:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self.release_remote, capability_id)

    def adopt(self, hosted: Hosted) -> RemoteRef:
        """Take the reference a received capability tag carries."""
        return RemoteRef(self, hosted.capability_id, hosted.interface)

    def discard(self, value: object, *, adopted: tuple[RemoteRef, ...] = ()) -> None:
        """Give back every reference in a decoded payload that nobody adopted."""
        taken = [ref.capability_id for ref in adopted]
        for hosted in hosted_in(value):
            if hosted.capability_id in taken:
                taken.remove(hosted.capability_id)
            else:
                self.release_remote(hosted.capability_id)

    def _retract(self, value: object) -> None:
        """Close the capabilities in a message this side built and could not send."""
        for hosted in hosted_in(value):
            with contextlib.suppress(ProtocolError):
                target = self.exports.release(hosted.capability_id, 1)
                if target is not None:
                    self._close_soon(target)

    def _close_soon(self, target: Target) -> None:
        closer = asyncio.create_task(_close_target(target), name="tau-wire-release")
        self._closers.add(closer)
        closer.add_done_callback(self._closers.discard)

    # -- calls in -------------------------------------------------------------

    def _on_call(self, frame: Frame) -> None:
        correlation_id = frame.correlation_id
        if correlation_id in self._handlers:
            raise ProtocolError("call ID is already in flight")
        decoded = decode_payload(frame.payload, self.limits)
        refusal: RemoteError | None = None
        export = self.exports.get(frame.capability_id)
        if len(self._handlers) >= self._max_inbound_calls:
            refusal = RemoteError("overloaded", "too many calls in flight")
        elif export is None:
            refusal = RemoteError("no_such_capability")
        elif (
            type(decoded) is not list
            or len(decoded) != 2
            or type(decoded[0]) is not str
            or type(decoded[1]) is not dict
        ):
            refusal = RemoteError("bad_arguments", "a call is [method, arguments]")
        if refusal is not None or export is None:
            assert refusal is not None
            self.discard(decoded)
            self._send_error(frame, refusal)
            return
        assert type(decoded) is list
        target = export.target
        call = InboundCall(self, frame.capability_id, correlation_id)
        call.arguments = decoded[1]
        call.task = asyncio.create_task(
            self._answer(frame, target, decoded[0], decoded[1], call), name="tau-wire-call"
        )
        self._handlers[correlation_id] = call
        call.task.add_done_callback(lambda task: self._answered(call, task))

    async def _answer(
        self,
        frame: Frame,
        target: Target,
        method: str,
        arguments: dict[str, object],
        call: InboundCall,
    ) -> None:
        call.started = True
        _current_call.set(call)
        try:
            result = await target.invoke(method, arguments, call)
            payload = encode_payload(result)
            if len(payload) > self._max_frame:
                self._retract(result)
                raise RemoteError("failed", "the result is over the frame bound")
        except RemoteError as error:
            self._reply_error(call, error)
        except ValidationError as error:
            self._reply_error(call, RemoteError("bad_arguments", str(error)))
        except Exception as error:
            self._reply_error(
                call, RemoteError("failed", str(error), {"type": type(error).__name__})
            )
        else:
            try:
                await self._room()
            except BaseException:
                self._retract(result)
                raise
            call.replied = True
            self._send(Frame(Kind.RETURN, frame.capability_id, frame.correlation_id, payload))

    def _reply_error(self, call: InboundCall, error: RemoteError) -> None:
        call.replied = True
        self._send_error(Frame(Kind.ERROR, call.capability_id, call.correlation_id), error)

    def _answered(self, call: InboundCall, task: asyncio.Task[None]) -> None:
        """Runs when a handler task is done, however it ended."""
        call.finish()
        self._handlers.pop(call.correlation_id, None)
        if not call.started:
            # Cancelled before it ran: nobody took the capabilities it was sent.
            self.discard(call.arguments)
        call.arguments = None
        if not task.cancelled():
            # A handler ends by replying; only the connection ending under it raises.
            task.exception()
        if not call.replied:
            call.replied = True
            self._send(Frame(Kind.ERROR, call.capability_id, call.correlation_id, _CANCELLED))
        if self._close_after_reply and self._closer is None and self._ended is None:
            self._closer = asyncio.create_task(self.aclose(), name="tau-wire-close")

    def _send_error(self, frame: Frame, error: RemoteError) -> None:
        body: dict[str, object] = {"code": error.code, "message": error.message}
        if error.data is not None:
            body["data"] = error.data
        try:
            payload = encode_payload(body)
        except Exception:
            payload = b""
        if not payload or len(payload) > self._max_frame:
            payload = encode_payload({"code": error.code, "message": "(error too large to send)"})
        self._send(Frame(Kind.ERROR, frame.capability_id, frame.correlation_id, payload))


async def _close_target(target: Target) -> None:
    # One target that fails to close must not keep the rest open.
    with contextlib.suppress(Exception):
        await target.aclose()


_CANCELLED = encode_payload({"code": CANCELLED, "message": ""})


def _read_error(payload: bytes, limits: Limits) -> BaseException:
    """Turn the payload of an `ERROR` frame into the exception its caller gets."""
    body = decode_payload(payload, limits)
    if type(body) is not dict or not set(body) <= {"code", "message", "data"}:
        raise ProtocolError("malformed error reply")
    code, message = body.get("code"), body.get("message")
    if type(code) is not str or type(message) is not str:
        raise ProtocolError("malformed error reply")
    if code == CANCELLED:
        return RemoteCancelled(message or "the call was cancelled by the peer")
    if code not in ERROR_CODES:
        raise ProtocolError(f"unknown error code {code[:40]!r}")
    return RemoteError(code, message, body.get("data"))


__all__ = [
    "BOOTSTRAP_ID",
    "Connection",
    "InboundCall",
    "PendingCall",
    "Target",
    "current_call",
]
