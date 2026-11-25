"""Streams: items sent to a sink the receiver hosts, paced by credit.

A sink is a capability. The side that wants a stream passes one as an
argument; the other side gets a `RemoteSink` and feeds it. Each `put` is one
`ITEM` frame, numbered from zero, and `end` is one `END` frame carrying the
count, so a lost or repeated item cannot go unnoticed.

The receiver states a window when it passes the sink. The sender may have at
most that many bytes of items in flight, and gets more room as the receiver's
own sink takes items: a slow consumer slows the producer, and neither side
buffers more than a window. A sender that overruns its credit has broken the
protocol and loses the connection.

An item costs its payload and the 24 bytes of its frame header, on both
sides. Without the header a window of one-byte items would be a quarter of a
million objects waiting for the sink; with it the window holds about ten
thousand of them, and what waits stays within a few times the window.

When the receiver's own sink fails
----------------------------------

A sink passed as an argument belongs to the call that carried it. If its
`put` raises while that call is still waiting for its reply, the receiver
ends the sink with the error, asks the peer to stop the call, and grants no
more credit until the call is over. The call raises the sink's error. Once
the call is over, and for a sink whose call had already returned or that was
passed in a result, there is no call to stop: the rest of the stream is taken
and dropped, with credit granted as before, so that a producer still running
is not left waiting for room that will never come.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, cast

from tau_wire.errors import Disconnected, ProtocolError, RemoteError
from tau_wire.frames import HEADER_SIZE, Frame, Kind
from tau_wire.payload import decode_payload, encode_payload, too_many_items
from tau_wire.schema import declare_capability_type

if TYPE_CHECKING:
    from tau_wire.connection import Connection, InboundCall, PendingCall
    from tau_wire.exports import RemoteRef

_log = logging.getLogger(__name__)

DEFAULT_WINDOW = 256 * 1024
MAX_WINDOW = 2**31
SINK_INTERFACE = "Sink"

DROPPED = "the stream was dropped before its end"


class Sink[T](Protocol):
    """Where a stream is delivered. `put` returns when the receiver has room.

    Whoever feeds a sink ends it exactly once, with an error when the stream
    was cut short.
    """

    async def put(self, item: T) -> None: ...

    async def end(self, error: str | None = None) -> None: ...


_sink_types: set[object] = set()


def declare_sink_type(cls: object) -> None:
    """Make a generic class with `put` and `end` a sink position, as `Sink` is."""
    _sink_types.add(cls)
    declare_capability_type(cls)


def is_sink_type(origin: object) -> bool:
    return origin in _sink_types


declare_sink_type(Sink)

_END = object()


class SinkReceiver:
    """The hosting end of a stream: frames in, items out to a local sink.

    Items are checked as they arrive and handed to the local sink one at a
    time by a task of the receiver's own, so a slow sink never holds up the
    connection's reading. If the local sink's `put` raises, the receiver ends
    it with that error and fails the call that carried it; see the module's
    notes for a sink that has no such call.
    """

    def __init__(
        self,
        connection: Connection,
        local: Sink[object],
        decode: Callable[[object], object],
        window: int,
    ) -> None:
        self.connection = connection
        self.local = local
        self.window = window
        self.capability_id = 0
        self.failure: Exception | None = None
        # The call this sink was an argument of, once that call is sent.
        self.carrier: PendingCall | None = None
        self._stalled = False
        self._withheld = 0
        self._local_ended = False
        self._decode = decode
        self._credit = window
        self._next = 0
        self._ended = False
        self._queue: deque[object] = deque()
        self._ready = asyncio.Event()
        self._done = asyncio.Event()
        self._pump: asyncio.Task[None] | None = None

    # -- called by the connection's read task ---------------------------------

    def on_item(self, frame: Frame) -> None:
        size = len(frame.payload) + HEADER_SIZE
        if self._ended:
            raise ProtocolError("stream item after the end of its stream")
        if frame.correlation_id != self._next:
            raise ProtocolError("stream item out of sequence")
        if self._credit < min(size, self.window):
            raise ProtocolError("stream item sent without credit")
        item = self._decode(decode_payload(frame.payload, self.connection.limits))
        self._credit -= size
        self._next += 1
        self._enqueue((item, size))

    def on_end(self, frame: Frame) -> None:
        if self._ended:
            raise ProtocolError("stream ended twice")
        if frame.correlation_id != self._next:
            raise ProtocolError("stream end with the wrong item count")
        self._finish(_read_end(decode_payload(frame.payload, self.connection.limits)))

    # -- as a target ----------------------------------------------------------

    async def invoke(self, method: str, arguments: dict[str, object], call: InboundCall) -> object:
        call.connection.discard(arguments)
        raise RemoteError("no_such_method", "a sink takes items, not calls")

    async def aclose(self) -> None:
        """Called when the sender let go, or the connection ended.

        Waits for the local sink to take what was queued for it. A
        connection that is ending gives that a bounded time and then cancels
        this; the delivery is then cut off, and the sink ended with an error.
        """
        if not self._ended:
            self._finish(DROPPED)
        pump = self._pump
        if pump is None:
            return
        try:
            await self._done.wait()
        except asyncio.CancelledError:
            pump.cancel()
            grace = self.connection.cancel_grace
            _, left = await asyncio.wait({pump}, timeout=grace)
            if left:
                _log.warning("a sink did not stop within %s seconds: %r", grace, self.local)
            raise

    async def finished(self) -> None:
        """Return once the local sink has been ended."""
        await self._done.wait()

    # -- delivery -------------------------------------------------------------

    def _finish(self, error: str | None) -> None:
        self._ended = True
        self._enqueue((_END, error))

    def _enqueue(self, entry: object) -> None:
        self._queue.append(entry)
        self._ready.set()
        if self._pump is None:
            self._pump = asyncio.create_task(self._deliver(), name="tau-wire-stream")

    async def _deliver(self) -> None:
        try:
            await self._deliver_all()
        except asyncio.CancelledError:
            # Cut off. The sink is still owed its end, if that can be had.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(self.connection.cancel_grace):
                    await self._end_local(DROPPED)
            raise
        finally:
            self._done.set()

    async def _deliver_all(self) -> None:
        while True:
            while not self._queue:
                self._ready.clear()
                await self._ready.wait()
            item, size = cast("tuple[object, Any]", self._queue.popleft())
            if item is _END:
                await self._end_local(size)
                return
            if self.failure is None:
                try:
                    await self.local.put(item)
                except Exception as error:
                    self.failure = error
                    self._fail_carrier(error)
                    await self._end_local(str(error) or type(error).__name__)
            self._withheld += size
            if not self._stalled and (self._withheld >= self.window // 2 or not self._queue):
                self._grant_withheld()

    def _fail_carrier(self, error: Exception) -> None:
        carrier = self.carrier
        if carrier is not None and not carrier.done:
            # The producer is the call's handler. It is told to stop, and
            # until the call is over it is given no more room to send what
            # nobody will take.
            self._stalled = True
            carrier.fail(error)
            carrier.when_done(self._resume_granting)

    def _resume_granting(self) -> None:
        self._stalled = False
        self._grant_withheld()

    def _grant_withheld(self) -> None:
        amount, self._withheld = self._withheld, 0
        if not amount:
            return
        self._credit += amount
        if not self._ended:
            self.connection._send(Frame(Kind.CREDIT, self.capability_id, 0, encode_payload(amount)))

    async def _end_local(self, error: str | None) -> None:
        if self._local_ended:
            return
        self._local_ended = True
        # The stream is over either way; a sink that fails to end changes nothing.
        with contextlib.suppress(Exception):
            await self.local.end(error)


def _read_end(payload: object) -> str | None:
    if payload is None:
        return None
    if (
        type(payload) is dict
        and payload.keys() == {"code", "message"}
        and type(payload["code"]) is str
        and type(payload["message"]) is str
    ):
        message: str = payload["message"]
        return message or payload["code"]
    raise ProtocolError("malformed stream end")


class RemoteSink[T]:
    """The feeding end of a stream: a sink whose items go to the peer."""

    def __init__(
        self,
        connection: Connection,
        ref: RemoteRef,
        encode: Callable[[object], object],
        window: int,
    ) -> None:
        self.connection = connection
        self.window = window
        self._ref = ref
        self._encode = encode
        self._credit = window
        self._count = 0
        self._ended = False
        self._changed = asyncio.Event()

    def add_credit(self, amount: int) -> None:
        self._credit += amount
        self._changed.set()

    def wake(self) -> None:
        self._changed.set()

    async def put(self, item: T) -> None:
        """Send one item, waiting for credit. Raises `Disconnected` if the peer is gone."""
        connection = self.connection
        payload = encode_payload(self._encode(item))
        if len(payload) > connection.max_frame:
            raise ValueError(f"stream item of {len(payload)} bytes is over the frame bound")
        if too_many_items(payload, connection.limits):
            raise ValueError(f"stream item has more than {connection.limits.max_items} items")
        # What an item costs: see the module's notes.
        size = len(payload) + HEADER_SIZE
        needed = min(size, self.window)
        while True:
            if self._ended:
                raise RuntimeError("the stream has ended")
            if connection.closed:
                raise Disconnected(str(connection.end_reason))
            if self._credit < needed:
                self._changed.clear()
                await self._changed.wait()
                continue
            await connection._room()
            if self._credit >= needed and not self._ended:
                break
        self._credit -= size
        connection._send(Frame(Kind.ITEM, self._ref.capability_id, self._count, payload))
        self._count += 1

    async def end(self, error: str | None = None) -> None:
        """End the stream. Ending again does nothing."""
        if self._ended:
            return
        self._ended = True
        self._changed.set()
        body = None if error is None else {"code": "failed", "message": error}
        self.connection._send(
            Frame(Kind.END, self._ref.capability_id, self._count, encode_payload(body))
        )
        # The end gives the reference back with it.
        self._ref.forget()
        self.connection._senders.pop(self._ref.capability_id, None)


__all__ = [
    "DEFAULT_WINDOW",
    "MAX_WINDOW",
    "SINK_INTERFACE",
    "RemoteSink",
    "Sink",
    "SinkReceiver",
    "declare_sink_type",
    "is_sink_type",
]
