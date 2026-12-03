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
closed. From that moment no frame the peer sent is acted on. A handler that
does not stop when cancelled, and a target that does not close, are given
`close_grace` seconds and then left behind with a warning in the log, so
that ending a connection always ends.

What a peer can make this side hold
-----------------------------------

A `CALL`, a `RETURN`, a stream `ITEM` and the `ERROR` a handler answers with
wait for room in the send buffer before they are queued. The other frames are
small and are queued at once: a refusal, a `CANCEL`, a `RELEASE`, a `CREDIT`,
the `END` of a stream. A peer that sends calls and does not read the answers
can therefore grow the buffer with refusals, and when the buffer reaches
twice its bound and a frame more, the connection ends.

Links and resumption
--------------------

A connection made resumable at the handshake (`make_resumable`, with a grace
period above zero) outlives its link. It keeps every counted frame it sent
until the peer's `ACK` covers it, and it counts the counted frames it
received. When the link is lost, by a failed read or write or by sent frames
staying unacknowledged too long, nothing above this module is told: calls
stay in flight, handlers keep running, and what they send waits in the same
buffer, whose bound makes its writers wait. The side that opened the
connection asks for new links and presents the token in `RESUME`; the other
side is handed the new link by its acceptor (`resume_on`). Each side tells
the other its count, drops what the peer has, and sends the rest again. The
connection ends, as above, when no link came within the grace period.

A connection that is not resumable ends with its link, keeps no frame once
it is written, and sends no `ACK`.

A resumable connection that ends while its link is up says so, with an
`ERROR` frame whose correlation ID is zero, so that the peer does not wait
out the grace period for it.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import time
import weakref
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol, cast

from tau_wire.call_times import CallTimes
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
from tau_wire.frames import DEFAULT_MAX_FRAME, HEADER_SIZE, Frame, Kind, pack_frame
from tau_wire.links import FramedLink, Link, LinkLost
from tau_wire.payload import (
    DEFAULT_LIMITS,
    Hosted,
    Limits,
    decode_payload,
    encode_payload,
    hosted_in,
    too_many_items,
)
from tau_wire.schema import ValidationError

_log = logging.getLogger(__name__)

DEFAULT_SEND_BUFFER = 4 * DEFAULT_MAX_FRAME
DEFAULT_MAX_INBOUND_CALLS = 1024
DEFAULT_MAX_OUTBOUND_CALLS = 65536
"""Calls this side has made and not yet had the reply to."""
CLOSE_FLUSH_SECONDS = 1.0
DEFAULT_CANCEL_GRACE = 2.0
DEFAULT_CLOSE_GRACE = 5.0
"""How long a cancelled handler, and a target being closed, have when the connection ends."""
ACK_DELAY_SECONDS = 1.0
"""A received frame is acknowledged within this long."""
ACK_BYTES = 64 * 1024
"""Or sooner, once this much has arrived unacknowledged."""
ACK_TIMEOUT_SECONDS = 15.0
"""Sent frames unacknowledged for this long mean the link is lost."""
WRITE_FAILED_SECONDS = 0.2
"""After a failed write, how long the read side has to say why before the link is given up."""
RESUME_SECONDS = 30.0
"""How long one attempt to resume over a new link may take."""
RECONNECT_DELAY_SECONDS = 0.05
"""The wait before the second attempt at a new link; it doubles after that."""
RECONNECT_DELAY_LIMIT_SECONDS = 2.0
CLOSED = "closed"
"""The code of the frame that says the connection is over."""
RESUME_REFUSED = "resume_refused"
HELLO_MAX_FRAME = 64 * 1024
"""The frame bound until the handshake is done: a `hello`, or a `RESUME`, is far smaller."""

Reconnect = Callable[[], Awaitable[Link]]
"""Opens a new link to the peer, or raises `OSError` when it cannot yet."""
ResumeHandler = Callable[[FramedLink, Frame], None]
"""Takes a new link whose first frame was `RESUME`, with that frame."""


class _Attached:
    """One link, and the two tasks that work it."""

    __slots__ = ("io", "opened", "prefix", "reader", "writer")

    def __init__(self, io: FramedLink, *, opened: bool, prefix: bytes = b"") -> None:
        self.io = io
        self.opened = asyncio.Event()
        if opened:
            self.opened.set()
        # Written before anything else: the reply to a `RESUME`.
        self.prefix = prefix
        self.reader: asyncio.Task[None] | None = None
        self.writer: asyncio.Task[None] | None = None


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

    __slots__ = (
        "_cancel_sent",
        "_failure",
        "_future",
        "capability_id",
        "connection",
        "correlation_id",
    )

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
        self._failure: BaseException | None = None

    @property
    def done(self) -> bool:
        """Whether the call has its reply, or will never have one."""
        return self._future.done()

    def when_done(self, callback: Callable[[], None]) -> None:
        """Have `callback` run once the call has its reply or will never have one."""
        self._future.add_done_callback(lambda _: callback())

    def cancel(self) -> None:
        """Ask the peer to stop the call. The reply is still to be waited for."""
        if self._cancel_sent or self._future.done():
            return
        self._cancel_sent = True
        self.connection._send(Frame(Kind.CANCEL, self.capability_id, self.correlation_id))

    def fail(self, error: BaseException) -> None:
        """Stop the call for a reason of this side's, and have it raise `error`.

        The peer is asked to stop, as by `cancel`. Whatever it answers, and
        if it has not answered within the connection's grace period, the
        call fails with `error`.
        """
        if self._failure is not None or self._future.done():
            return
        self._failure = error
        self.cancel()
        loop = asyncio.get_running_loop()
        loop.call_later(self.connection.cancel_grace, self._give_up)

    def _give_up(self) -> None:
        if not self._future.done():
            assert self._failure is not None
            self.connection._forget_call(self.correlation_id)
            self._future.set_exception(self._failure)
            # Nobody may be waiting; the failure is not news to this side.
            self._future.exception()

    async def wait(self, *, timeout: float | None = None) -> object:
        """Return the decoded result, or raise what the call failed with.

        If the waiting task is cancelled, or `timeout` seconds pass, the peer
        is asked to stop and given the connection's grace period to say that
        it has. Then `CancelledError` or `CallTimeout` is raised.
        """
        future = self._future
        try:
            # Not `asyncio.timeout`: a reply that arrives as the deadline
            # passes is the call's result, and this way it is not lost.
            await asyncio.wait({future}, timeout=timeout)
        except asyncio.CancelledError:
            await self._abandon()
            raise
        if not future.done():
            await self._abandon()
            raise CallTimeout(f"no reply within {timeout} seconds")
        failure = self._failure
        try:
            result = future.result()
        except asyncio.CancelledError:
            raise
        except BaseException:
            if failure is not None:
                raise failure from None
            raise
        if failure is not None:
            self.connection.discard(result)
            raise failure
        return result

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
            self.connection._forget_call(self.correlation_id)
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


@dataclass(frozen=True, slots=True)
class CallRate:
    """How fast a peer may call: `burst` at once, then `per_second` on average."""

    per_second: float
    burst: int

    def __post_init__(self) -> None:
        if not self.per_second > 0 or self.burst < 1:
            raise ValueError("a call rate is a positive rate and a burst of at least one")


class _Bucket:
    """A token bucket: one token a call, refilled at the rate's pace."""

    def __init__(self, rate: CallRate) -> None:
        self._rate = rate
        self._tokens = float(rate.burst)
        self._at = time.monotonic()

    def take(self) -> bool:
        now = time.monotonic()
        rate = self._rate
        self._tokens = min(rate.burst, self._tokens + (now - self._at) * rate.per_second)
        self._at = now
        if self._tokens < 1:
            return False
        self._tokens -= 1
        return True


class Connection:
    """One side of a conversation over a link.

    Give it a link whose preamble has not been exchanged, then `start` it.
    `bootstrap` is the target of capability 0.

    `redact_errors` says what the peer learns of an exception that no interface
    mapped. Left on, it is told the type's name, and the text goes to the log
    here: the text may name this side's files and secrets. A side whose callers
    are meant to read its errors, as a tool executor's are, turns it off, and
    the peer is sent what the exception said, as `str` gives it. The type's
    name travels beside the message and not in it, and is in the log here.

    Two caps are for a peer that is not trusted, and are off unless given.
    `max_stream_bytes` is the most the sinks of one of this side's calls take,
    together, while it runs (see `tau_wire.streams`). `call_rate` is how fast the
    peer may call this side; a call over it is refused as ``overloaded``, and
    the connection stays up.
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
        max_outbound_calls: int = DEFAULT_MAX_OUTBOUND_CALLS,
        max_exports: int = DEFAULT_MAX_EXPORTS,
        stream_window: int = 256 * 1024,
        max_stream_bytes: int | None = None,
        call_rate: CallRate | None = None,
        cancel_grace: float = DEFAULT_CANCEL_GRACE,
        close_grace: float = DEFAULT_CLOSE_GRACE,
        ack_delay: float = ACK_DELAY_SECONDS,
        ack_bytes: int = ACK_BYTES,
        ack_timeout: float = ACK_TIMEOUT_SECONDS,
        resume_seconds: float = RESUME_SECONDS,
        reconnect_delay: float = RECONNECT_DELAY_SECONDS,
        redact_errors: bool = True,
        call_times: CallTimes | None = None,
    ) -> None:
        if isinstance(link, FramedLink):
            self._link: _Attached | None = _Attached(link, opened=True)
        else:
            self._link = _Attached(FramedLink(link, max_frame=max_frame), opened=False)
        self._max_frame = max_frame
        self.limits = limits
        self._send_buffer = send_buffer
        self._max_inbound_calls = max_inbound_calls
        self._max_outbound_calls = max_outbound_calls
        self._redact_errors = redact_errors
        self.call_times = call_times
        """Where each call this side makes records how long it took, if anywhere."""

        self.exports = ExportTable(max_exports=max_exports)
        if bootstrap is not None:
            self.exports.set_bootstrap(bootstrap)
        self.stream_window = stream_window
        self.max_stream_bytes = max_stream_bytes
        """The most the sinks of one of this side's calls take together; None for no cap."""
        self._call_bucket = None if call_rate is None else _Bucket(call_rate)
        self.cancel_grace = cancel_grace
        self.close_grace = close_grace
        self._senders: weakref.WeakValueDictionary[int, CreditTaker] = weakref.WeakValueDictionary()
        self._closers: set[asyncio.Task[None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

        self._next_call_id = 1
        self._calls: dict[int, asyncio.Future[object]] = {}
        self._handlers: dict[int, InboundCall] = {}

        # Counted frames sent and not yet known to have arrived, oldest first.
        # The first `_cursor` of them have been written to the current link.
        self._outbox: deque[bytes] = deque()
        self._cursor = 0
        self._queued = 0
        self._acked = 0
        self._outbox_changed = asyncio.Event()
        # Counted frames received, and how many of them the peer was told of.
        self._received = 0
        self._acked_sent = 0
        self._unacked_bytes = 0
        self._ack_due = False
        self._ack_delay = ack_delay
        self._ack_bytes = ack_bytes
        self._ack_timeout = ack_timeout
        self._ack_timer: asyncio.TimerHandle | None = None
        self._ack_watch: asyncio.TimerHandle | None = None

        self._resume_seconds = resume_seconds
        self._reconnect_delay = reconnect_delay
        self._reconnect: Reconnect | None = None
        self._reconnector: asyncio.Task[None] | None = None
        self._grace_timer: asyncio.TimerHandle | None = None
        self._droppers: set[asyncio.Task[None]] = set()
        self._started = False
        self._writing = False
        self._say_closed = False
        # Whether the peer is known to hold the resume token: see `make_resumable`.
        self._confirmed = False
        # The handler whose reply carries the token, and the count of sent
        # frames that takes in that reply, once it is queued.
        self._confirming: InboundCall | None = None
        self._confirm_at = _NEVER

        self._teardown: asyncio.Task[None] | None = None
        self._ended: BaseException | None = None
        self._closing = False
        self._done = asyncio.Event()
        self._end_callbacks: list[Callable[[Connection], None]] = []
        self._awaiting_hello = False
        self._resume_handler: ResumeHandler | None = None
        self._hello_timer: asyncio.TimerHandle | None = None
        self._greeting: asyncio.Event | None = None
        self._hello_seconds = 0.0
        self._close_after_reply = False
        self._closer: asyncio.Task[None] | None = None
        self.grace_seconds: float = 0
        self.resume_token = b""

    # -- life -----------------------------------------------------------------

    def start(self) -> None:
        """Begin reading and writing. Call it once, inside the event loop."""
        if self._started:
            raise RuntimeError("the connection was already started")
        self._started = True
        self._loop = asyncio.get_running_loop()
        if self._awaiting_hello:
            self._hello_timer = self._loop.call_later(
                self._hello_seconds, self.fail, ProtocolError("no hello in time")
            )
        assert self._link is not None
        self._work(self._link)

    @property
    def max_frame(self) -> int:
        return self._max_frame

    def set_max_frame(self, max_frame: int) -> None:
        """Lower the frame bound to what the handshake settled."""
        self._max_frame = max_frame
        if self._link is not None:
            self._link.io.decoder.max_frame = max_frame

    def on_end(self, callback: Callable[[Connection], None]) -> None:
        """Have `callback` run when the connection ends, before it is cleaned up."""
        self._end_callbacks.append(callback)

    def expect_hello(self, seconds: float, *, on_resume: ResumeHandler | None = None) -> None:
        """Before `start`: take nothing but the `hello` call first, and that soon.

        With `on_resume`, a link that opens with `RESUME` instead is not this
        connection's: the connection ends without closing the link, and the
        link and the frame are given to `on_resume`.
        """
        self._awaiting_hello = True
        self._hello_seconds = seconds
        self._resume_handler = on_resume
        # A peer not yet let in is not given the cost of decoding a large
        # frame, nor of any frame after its first until it is let in.
        self._greeting = asyncio.Event()
        if self._link is not None:
            self._link.io.decoder.max_frame = min(self._max_frame, HELLO_MAX_FRAME)

    def greeted(self) -> None:
        """The handshake is done, or will not be."""
        if self._greeting is not None:
            self._greeting.set()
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

    @property
    def resumable(self) -> bool:
        """Whether the connection outlives its link."""
        return self.grace_seconds > 0 and bool(self.resume_token)

    @property
    def link_up(self) -> bool:
        """Whether there is a link now. A resumable connection may have none."""
        return self._link is not None and self._ended is None

    @property
    def unacknowledged_bytes(self) -> int:
        """The size of the frames held for a resume, and of those not yet written."""
        return self._queued

    async def aclose(self) -> None:
        """End the connection, after sending what is already queued.

        Returns when every handler has stopped and every target is closed.
        """
        link = self._link
        flushable = self._started and link is not None and link.opened.is_set()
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

    def _end(self, reason: BaseException, *, tell_peer: bool = True) -> None:
        if self._ended is not None:
            return
        self._ended = reason
        # A peer that would wait out a grace period is told there is no need.
        self._say_closed = tell_peer and self.resumable
        self.greeted()
        self._stop_timers()
        if self._grace_timer is not None:
            self._grace_timer.cancel()
            self._grace_timer = None
        if self._reconnector is not None:
            self._reconnector.cancel()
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
            await self._see_out(handlers, "a handler did not stop when cancelled")
            # All at once: one that is slow to close does not hold up the rest.
            for target in self.exports.clear():
                self._close_soon(target)
            closers = list(self._closers)
            if closers:
                _, slow = await asyncio.wait(closers, timeout=self.close_grace)
                for closer in slow:
                    _log.warning(
                        "a target did not close within %s seconds; its close is cancelled: %r",
                        self.close_grace,
                        closer,
                    )
                    closer.cancel()
                await self._see_out(list(slow), "a target's close did not stop when cancelled")
            link = self._link
            if link is not None:
                if self._say_closed and link.writer is not None:
                    # The write task says so on its way out. Give it a moment.
                    await asyncio.wait({link.writer}, timeout=CLOSE_FLUSH_SECONDS)
                self._detach(close=True)
            reconnector = self._reconnector
            if reconnector is not None:
                # Cancelled when the connection ended. What it waits on is the
                # caller's: a `reconnect` or a link's close that will not stop.
                await self._see_out([reconnector], "the search for a new link did not stop")
            while self._droppers:
                await asyncio.wait(set(self._droppers))
            self._outbox.clear()
        finally:
            self._done.set()

    async def _see_out(self, tasks: list[asyncio.Task[None]], complaint: str) -> None:
        """Wait for cancelled tasks, but not for longer than the close grace.

        A task that will not stop is left to itself: it can send nothing
        more, and the connection does not wait on it.
        """
        if not tasks:
            return
        _, left = await asyncio.wait(tasks, timeout=self.close_grace)
        for task in left:
            _log.warning("%s within %s seconds; left behind: %r", complaint, self.close_grace, task)

    # -- the link -------------------------------------------------------------

    def _work(self, link: _Attached) -> None:
        link.reader = asyncio.create_task(self._read_frames(link), name="tau-wire-read")
        link.writer = asyncio.create_task(self._write_frames(link), name="tau-wire-write")

    def _stop_timers(self) -> None:
        for timer in (self._ack_timer, self._ack_watch):
            if timer is not None:
                timer.cancel()
        self._ack_timer = self._ack_watch = None
        self._ack_due = False

    def _detach(self, *, close: bool) -> None:
        """Let go of the current link and stop the tasks that work it."""
        link = self._link
        assert link is not None
        self._link = None
        self._stop_timers()
        current = asyncio.current_task()
        tasks = [
            task for task in (link.reader, link.writer) if task is not None and task is not current
        ]
        for task in tasks:
            task.cancel()
        dropper = asyncio.create_task(
            _drop(link.io if close else None, tasks, self.close_grace), name="tau-wire-drop"
        )
        self._droppers.add(dropper)
        dropper.add_done_callback(self._droppers.discard)
        self._outbox_changed.set()

    def _lost(self, link: _Attached, why: str) -> None:
        """The link failed. End with it, or wait for another."""
        if self._link is not link or self._ended is not None:
            return
        self._detach(close=True)
        if not self.resumable or not self._confirmed:
            # Nothing can resume it: there is no token, or the peer may not have it.
            self._end(Disconnected(f"the link was lost: {why}"))
            return
        assert self._loop is not None
        self._grace_timer = self._loop.call_later(self.grace_seconds, self._grace_over)
        if self._reconnect is not None and self._reconnector is None:
            self._reconnector = asyncio.create_task(
                self._seek_link(self._reconnect), name="tau-wire-reconnect"
            )

    def _grace_over(self) -> None:
        self._grace_timer = None
        self._end(Disconnected("the link was lost and none came within the grace period"))

    def make_resumable(
        self,
        token: bytes,
        grace_seconds: float,
        reconnect: Reconnect | None = None,
        *,
        confirmed: bool = True,
    ) -> None:
        """Record what the handshake settled about outliving the link.

        `reconnect` is given on the side that opened the connection. Without
        it that side waits out the grace period as the other does.

        The side that issued the token passes ``confirmed=False``: the token
        is in a reply the peer may never get. Until an `ACK` from the peer
        covers that reply, a lost link ends the connection as it would one
        that is not resumable, since nothing could resume it. Called from
        the handler of that call, the reply is the one it sends; called from
        elsewhere, it is the next frame queued.
        """
        self.resume_token = token
        self.grace_seconds = grace_seconds
        self._reconnect = reconnect
        self._confirmed = confirmed
        if not confirmed:
            call = _current_call.get()
            if call is not None and call.connection is self:
                # The handler whose reply carries the token.
                self._confirming = call
            else:
                # Whatever carries it is queued after what is queued now.
                self._confirm_at = self._acked + len(self._outbox) + 1
        if not self.resumable or self._ended is not None:
            return
        # What came and went before this moment was not being acknowledged.
        if confirmed and self._received > self._acked_sent:
            # The peer is waiting to know that its welcome arrived: tell it now.
            self._ack_due = True
            self._outbox_changed.set()
        else:
            self._received_some(0)
        if self._written():
            self._watch_for_ack()

    def _room_to_resume_from(self, count: int) -> bool:
        return self._acked <= count <= self._acked + len(self._outbox)

    def resume_on(self, io: FramedLink, count: int) -> bool:
        """The accepting side: take a new link that presented this connection's token.

        `count` is how many counted frames the peer says it has received.
        Returns False, and leaves everything as it was, when the connection
        cannot carry on from there. A link still held is closed: there is
        only ever one.
        """
        if (
            self._ended is not None
            or not self.resumable
            or not self._confirmed
            or not self._room_to_resume_from(count)
        ):
            return False
        if self._link is not None:
            self._detach(close=True)
        reply = Frame(Kind.RESUME, payload=encode_payload(self._received))
        self._resumed(io, count, prefix=pack_frame(reply, max_frame=self._max_frame))
        return True

    def _resumed(self, io: FramedLink, count: int, *, prefix: bytes = b"") -> None:
        if self._grace_timer is not None:
            self._grace_timer.cancel()
            self._grace_timer = None
        self._forget_sent(count - self._acked)
        # The rest goes again, whole and in order.
        self._cursor = 0
        # The peer has just been told this side's count.
        self._acked_sent = self._received
        self._unacked_bytes = 0
        io.decoder.max_frame = self._max_frame
        self._link = _Attached(io, opened=True, prefix=prefix)
        self._work(self._link)
        self._outbox_changed.set()

    async def _seek_link(self, reconnect: Reconnect) -> None:
        """The opening side: get a new link and resume on it, until one works."""
        delay = self._reconnect_delay
        try:
            while self._ended is None and self._link is None:
                try:
                    async with asyncio.timeout(self._resume_seconds):
                        io = FramedLink(await reconnect(), max_frame=self._max_frame)
                        try:
                            count = await self._ask_to_resume(io)
                        except BaseException:
                            await io.close()
                            raise
                except (OSError, LinkLost, TimeoutError):
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, RECONNECT_DELAY_LIMIT_SECONDS)
                    continue
                except ProtocolError as error:
                    self._end(error, tell_peer=False)
                    return
                except RemoteError as error:
                    refusal = Disconnected(f"the peer would not resume: {error.message}")
                    self._end(refusal, tell_peer=False)
                    return
                self._resumed(io, count)
        finally:
            self._reconnector = None

    async def _ask_to_resume(self, io: FramedLink) -> int:
        """Present the token on a new link and return the peer's count."""
        await io.open()
        ask = Frame(Kind.RESUME, payload=encode_payload([self.resume_token, self._received]))
        await io.write(pack_frame(ask, max_frame=self._max_frame))
        frame = await io.read_frame()
        if frame.kind is Kind.ERROR:
            error = _read_error(frame.payload, self.limits)
            if isinstance(error, RemoteError):
                raise error
            raise ProtocolError("malformed refusal")
        if frame.kind is not Kind.RESUME:
            raise ProtocolError(f"{frame.kind.name} in answer to a resume")
        count = decode_payload(frame.payload, self.limits)
        if type(count) is not int or not self._room_to_resume_from(count):
            raise ProtocolError("the peer resumed from a count it cannot have")
        return count

    # -- writing --------------------------------------------------------------

    def _send(self, frame: Frame) -> None:
        """Queue a frame. Never waits; see `_room` for the bound.

        The frames that are queued without waiting for room are small, and a
        peer that reads what it is sent never lets them pile up. One that
        does not is cut off when the buffer is twice its bound and a frame.
        """
        if self._ended is not None:
            return
        data = pack_frame(frame, max_frame=self._max_frame)
        self._outbox.append(data)
        self._queued += len(data)
        self._outbox_changed.set()
        if self._queued > 2 * self._send_buffer + self._max_frame:
            self._end(Disconnected("the peer is not reading what it is sent"))

    async def _room(self) -> None:
        """Wait until the send buffer has room, or raise `Disconnected`.

        The buffer holds what is unacknowledged as well as what is unwritten,
        so this waits through an outage too.
        """
        while self._ended is None and self._queued > self._send_buffer:
            self._outbox_changed.clear()
            await self._outbox_changed.wait()
        if self._ended is not None:
            raise Disconnected(str(self._ended))

    async def _flushed(self) -> None:
        """Wait until everything queued is written. Nothing is, with no link."""
        while (
            self._ended is None
            and self._link is not None
            and (self._writing or self._cursor < len(self._outbox))
        ):
            self._outbox_changed.clear()
            await self._outbox_changed.wait()

    def _forget_sent(self, count: int) -> None:
        """Drop the oldest `count` sent frames: the peer has them."""
        for _ in range(count):
            self._queued -= len(self._outbox.popleft())
        self._acked += count
        self._cursor = max(0, self._cursor - count)
        self._outbox_changed.set()

    def _written(self) -> int:
        """How many unacknowledged frames are written whole to the current link."""
        return self._cursor - (1 if self._writing else 0)

    def _watch_for_ack(self) -> None:
        if self._ack_watch is None and self._link is not None:
            assert self._loop is not None
            self._ack_watch = self._loop.call_later(
                self._ack_timeout, self._ack_overdue, self._link
            )

    def _ack_overdue(self, link: _Attached) -> None:
        self._ack_watch = None
        self._lost(link, "nothing sent was acknowledged in time")

    def _on_ack(self, count: object) -> None:
        if not self.resumable:
            # Nothing is kept for it to acknowledge: see the module's notes.
            raise ProtocolError("an acknowledgement on a connection that is not resumable")
        # A frame still being written is not acknowledged: the peer cannot have it.
        if type(count) is not int or not self._acked <= count <= self._acked + self._written():
            raise ProtocolError("an acknowledgement of frames that were not sent")
        self._forget_sent(count - self._acked)
        if count >= self._confirm_at:
            # The peer has the welcome, and with it the token.
            self._confirmed = True
        if self._ack_watch is not None:
            self._ack_watch.cancel()
            self._ack_watch = None
        # A frame still being written is not overdue: the peer cannot have it.
        if self._written():
            self._watch_for_ack()

    async def _write_frames(self, link: _Attached) -> None:
        io = link.io
        try:
            await link.opened.wait()
            if link.prefix:
                await io.write(link.prefix)
            while self._ended is None:
                if self._ack_due:
                    self._ack_due = False
                    self._acked_sent = self._received
                    self._unacked_bytes = 0
                    if self._ack_timer is not None:
                        self._ack_timer.cancel()
                        self._ack_timer = None
                    ack = Frame(Kind.ACK, payload=encode_payload(self._received))
                    await io.write(pack_frame(ack))
                elif self._cursor < len(self._outbox):
                    data = self._outbox[self._cursor]
                    self._cursor += 1
                    self._writing = True
                    try:
                        await io.write(data)
                    finally:
                        self._writing = False
                    if self.resumable:
                        self._watch_for_ack()
                        self._outbox_changed.set()
                    else:
                        # Nothing will ask for it again.
                        self._forget_sent(1)
                else:
                    self._outbox_changed.clear()
                    await self._outbox_changed.wait()
            if self._say_closed:
                reason = str(self._ended)[:200]
                said = Frame(
                    Kind.ERROR, payload=encode_payload({"code": CLOSED, "message": reason})
                )
                await io.write(pack_frame(said))
        except LinkLost as error:
            reader = link.reader
            if self._link is link and self.resumable and reader is not None and not reader.done():
                # The peer may have ended the connection and said so before it
                # closed the link. What it said is still to be read.
                assert self._loop is not None
                self._loop.call_later(WRITE_FAILED_SECONDS, self._lost, link, str(error))
            else:
                self._lost(link, str(error))
        except Exception as error:
            # A bug here. Carrying on without a write task would leave every
            # call waiting on frames that are never sent.
            _log.error("the write task failed", exc_info=error)
            self._end(Disconnected(f"the write task failed: {type(error).__name__}"))

    # -- reading --------------------------------------------------------------

    def _received_some(self, size: int) -> None:
        """Note counted frames to acknowledge: soon, or now if they are many."""
        if not self.resumable or self._received == self._acked_sent:
            return
        self._unacked_bytes += size
        if self._unacked_bytes >= self._ack_bytes:
            self._ack_due = True
            self._outbox_changed.set()
        elif self._ack_timer is None:
            assert self._loop is not None
            self._ack_timer = self._loop.call_later(self._ack_delay, self._ack_now)

    def _ack_now(self) -> None:
        self._ack_timer = None
        if self._received > self._acked_sent:
            self._ack_due = True
            self._outbox_changed.set()

    async def _read_frames(self, link: _Attached) -> None:
        io = link.io
        try:
            if not link.opened.is_set():
                await io.open()
                link.opened.set()
            while self._ended is None and self._link is link:
                frame = await io.read_frame()
                if self._ended is not None:
                    # Ended while this was being read. Nothing more is acted on.
                    return
                if (
                    self._awaiting_hello
                    and frame.kind is Kind.RESUME
                    and self._resume_handler is not None
                ):
                    # The link belongs to an earlier connection, not this one.
                    self._detach(close=False)
                    self._end(Disconnected("the link resumed an earlier connection"))
                    self._resume_handler(io, frame)
                    return
                self._on_frame(frame)
                if self._greeting is not None and not self._greeting.is_set():
                    # The first frame was the hello: nothing more is read
                    # until its handler has let the peer in, or ended this.
                    await self._greeting.wait()
        except LinkLost as error:
            self._lost(link, str(error))
        except ProtocolError as error:
            self._end(error)
        except Exception as error:
            # A bug here, as for the write task.
            _log.error("the read task failed", exc_info=error)
            self._end(Disconnected(f"the read task failed: {type(error).__name__}"))

    def _on_frame(self, frame: Frame) -> None:
        if self._ended is not None:
            # The handlers are being stopped and the targets closed: a call
            # dispatched now would run on what is being taken apart.
            return
        kind = frame.kind
        if self._awaiting_hello:
            if kind is not Kind.CALL or frame.capability_id != BOOTSTRAP_ID:
                raise ProtocolError("the first frame must be the hello call")
            self._awaiting_hello = False
        if kind.counted:
            # Counted once it is whole, whatever comes of it.
            self._received += 1
            self._received_some(HEADER_SIZE + len(frame.payload))
        if kind is Kind.CALL:
            self._on_call(frame)
        elif kind is Kind.RETURN:
            result = decode_payload(frame.payload, self.limits)
            future = self._reply(frame)
            if future is None or future.done():
                # Nobody will take the capabilities in it, so hand them back.
                self.discard(result)
            else:
                future.set_result(result)
        elif kind is Kind.ACK:
            self._on_ack(decode_payload(frame.payload, self.limits))
        elif kind is Kind.ERROR and frame.correlation_id == 0:
            # No call has that ID: this is the peer ending the connection.
            error = _read_error(frame.payload, self.limits)
            said = error.message if isinstance(error, RemoteError) else ""
            self._end(Disconnected(f"the peer ended the connection: {said}"), tell_peer=False)
        elif kind is Kind.ERROR:
            error = _read_error(frame.payload, self.limits)
            if isinstance(error, RemoteError):
                # An error carries data, not capabilities.
                self.discard(error.data)
            future = self._reply(frame)
            if future is not None and not future.done():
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

    def _reply(self, frame: Frame) -> asyncio.Future[object] | None:
        """Close the call a reply answers. None if its caller gave up on it.

        A call whose caller stopped waiting, sent `CANCEL` and waited out the
        grace period is forgotten, so that a peer that never answers costs
        nothing. Its reply may still come, and cannot be told from a second
        reply to a call already answered: both are dropped.
        """
        future = self._calls.pop(frame.correlation_id, None)
        if future is None and not 0 < frame.correlation_id < self._next_call_id:
            raise ProtocolError("reply to a call that was never made")
        return future

    def _forget_call(self, correlation_id: int) -> None:
        self._calls.pop(correlation_id, None)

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
        if too_many_items(payload, self.limits):
            raise ValueError(f"call has more than {self.limits.max_items} items")
        await self._room()
        if len(self._calls) >= self._max_outbound_calls:
            # Said as the peer says it of its own limit, though nothing was sent.
            raise RemoteError("overloaded", "too many calls in flight on this connection")
        correlation_id = self._next_call_id
        self._next_call_id += 1
        future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        self._calls[correlation_id] = future
        times = self.call_times
        if times is not None:
            sent = time.monotonic()
            future.add_done_callback(lambda _: times.record(method, time.monotonic() - sent))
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
            self.retract(hosted.capability_id)

    def retract(self, capability_id: int) -> None:
        """Take back one reference this side exported and never sent, closing what it held."""
        with contextlib.suppress(ProtocolError):
            target = self.exports.release(capability_id, 1)
            if target is not None:
                self._close_soon(target)

    def _close_soon(self, target: Target) -> None:
        closer = asyncio.create_task(_close_target(target), name="tau-wire-release")
        self._closers.add(closer)
        closer.add_done_callback(self._closers.discard)

    # -- calls in -------------------------------------------------------------

    def _on_call(self, frame: Frame) -> None:
        correlation_id = frame.correlation_id
        if correlation_id == 0:
            # Zero is the ID of no call: an `ERROR` with it ends the connection.
            raise ProtocolError("a call's ID is never zero")
        if correlation_id in self._handlers:
            raise ProtocolError("call ID is already in flight")
        decoded = decode_payload(frame.payload, self.limits)
        refusal: RemoteError | None = None
        export = self.exports.get(frame.capability_id)
        if len(self._handlers) >= self._max_inbound_calls:
            refusal = RemoteError("overloaded", "too many calls in flight")
        elif self._call_bucket is not None and not self._call_bucket.take():
            refusal = RemoteError("overloaded", "too many calls too quickly")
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
        result: object = None
        failure: RemoteError | None = None
        try:
            result = await target.invoke(method, arguments, call)
            payload = encode_payload(result)
            if len(payload) > self._max_frame:
                self._retract(result)
                raise RemoteError("failed", "the result is over the frame bound")
            if too_many_items(payload, self.limits):
                self._retract(result)
                raise RemoteError("failed", "the result has too many items")
            reply = Frame(Kind.RETURN, frame.capability_id, frame.correlation_id, payload)
        except RemoteError as error:
            failure = error
        except ValidationError as error:
            failure = RemoteError("bad_arguments", str(error))
        except Exception as error:
            name = type(error).__name__
            # The type and the traceback are in the log here either way.
            _log.warning("a call to %r failed", method[:80], exc_info=error)
            if self._redact_errors:
                # What it says may be about this side's files, paths or
                # secrets, so the peer is told the type and no more. An
                # interface that means its caller to see an error maps it to
                # a `RemoteError`, as `interface(..., to_error=...)` does.
                failure = RemoteError("failed", "the call failed", {"type": name})
            else:
                # This side's errors are its caller's to read, in the words a
                # local call's would have.
                failure = RemoteError("failed", str(error), {"type": name})
        if failure is not None:
            reply = self._error_frame(frame, failure)
        try:
            # An error waits for room as a result does, so that a peer that
            # does not read cannot fill this side's memory with them.
            await self._room()
        except BaseException:
            if failure is None:
                self._retract(result)
            raise
        call.replied = True
        self._send(reply)
        if call is self._confirming:
            self._confirming = None
            self._confirm_at = self._acked + len(self._outbox)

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
        self._send(self._error_frame(frame, error))

    def _error_frame(self, frame: Frame, error: RemoteError) -> Frame:
        body: dict[str, object] = {"code": error.code, "message": error.message}
        if error.data is not None:
            body["data"] = error.data
        try:
            payload = encode_payload(body)
        except Exception:
            payload = b""
        if not payload or len(payload) > self._max_frame or too_many_items(payload, self.limits):
            payload = encode_payload({"code": error.code, "message": "(error too large to send)"})
        return Frame(Kind.ERROR, frame.capability_id, frame.correlation_id, payload)


async def _drop(io: FramedLink | None, tasks: list[asyncio.Task[None]], grace: float) -> None:
    """Close a link the connection let go of, and see its tasks out.

    Neither is waited for longer than `grace`: a link that will not close is
    left to whoever made it.
    """
    if io is not None:
        closing = asyncio.ensure_future(io.close())
        done, _ = await asyncio.wait({closing}, timeout=grace)
        if not done:
            closing.cancel()
            _log.warning("a link did not close within %s seconds; left behind", grace)
    if tasks:
        _, left = await asyncio.wait(tasks, timeout=grace)
        for task in left:
            _log.warning("a link's task did not stop within %s seconds: %r", grace, task)


async def _close_target(target: Target) -> None:
    # One target that fails to close must not keep the rest open.
    with contextlib.suppress(Exception):
        await target.aclose()


_CANCELLED = encode_payload({"code": CANCELLED, "message": ""})
_NEVER = 2**64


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
    "CallRate",
    "Connection",
    "InboundCall",
    "PendingCall",
    "Reconnect",
    "Target",
    "current_call",
]
