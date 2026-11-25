"""Faults: a peer that breaks the rules, goes quiet, or leaves in the middle.

The peer here is not a `Connection`. `RawPeer` writes the bytes of frames by
hand, so it can do what no honest side would: send items it has no credit
for, read a call and never answer it, stop reading, or close with half a
frame written. Each test names the bound that holds the honest side, and
fails if that bound is taken out.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from typing import Any, Protocol

import cbor2
import pytest

from tau_wire import (
    HEADER_SIZE,
    PREAMBLE,
    Acceptor,
    CallTimeout,
    Connection,
    Disconnected,
    Frame,
    FrameDecoder,
    Kind,
    Link,
    ProtocolError,
    RemoteError,
    Served,
    Sink,
    connect,
    decode_payload,
    encode_payload,
    interface,
    pack_frame,
)
from tau_wire.payload import TAG_HOSTED, hosted_tag
from tau_wire.streams import MAX_WINDOW
from wire_support import LINKS, FaultyLink, eventually, make_links, no_stray_tasks

pytestmark = pytest.mark.anyio

SOON = 10.0
"""Longer than any bound a test sets, shorter than any bound it leaves at its default."""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class RawPeer:
    """One end of a link, driven a frame at a time."""

    def __init__(self, link: Link) -> None:
        self.link = link
        self.decoder = FrameDecoder()
        self.frames: deque[Frame] = deque()
        self.closed = False

    async def open(self) -> None:
        """Exchange preambles, as both sides do first."""
        await self.link.write(PREAMBLE)
        got = b""
        while len(got) < len(PREAMBLE):
            got += await self.link.read(len(PREAMBLE) - len(got))
        assert got == PREAMBLE

    async def send(
        self, kind: Kind, capability_id: int = 0, sequence: int = 0, body: Any = None
    ) -> None:
        frame = Frame(kind, capability_id, sequence, encode_payload(body))
        await self.link.write(pack_frame(frame))

    async def frame(self) -> Frame | None:
        """The next frame, or None once the other side has closed the link."""
        while not self.frames:
            if self.closed:
                return None
            try:
                data = await self.link.read(65536)
            except OSError:
                data = b""
            if not data:
                self.closed = True
                return None
            self.frames.extend(self.decoder.feed(data))
        return self.frames.popleft()

    async def frames_until_quiet(self, quiet: float = 0.2) -> list[Frame]:
        """Every frame that arrives until none has for `quiet` seconds."""
        got: list[Frame] = []
        while True:
            try:
                frame = await asyncio.wait_for(self.frame(), quiet)
            except TimeoutError:
                return got
            if frame is None:
                return got
            got.append(frame)

    async def exactly(self, count: int, quiet: float = 0.2) -> list[Frame]:
        """The next `count` frames, however long they take, and then no more.

        A slow machine is waited for. Only a frame too many fails this, and
        that one would have been sent whatever the wait.
        """
        got: list[Frame] = []
        async with asyncio.timeout(SOON):
            while len(got) < count:
                frame = await self.frame()
                assert frame is not None, f"the link closed after {got}"
                got.append(frame)
        more = await self.frames_until_quiet(quiet)
        assert more == [], f"{len(more)} more than the {count} expected"
        return got

    async def until_closed(self) -> list[Frame]:
        """Every frame up to the close of the link by the other side."""
        got: list[Frame] = []
        async with asyncio.timeout(SOON):
            while (frame := await self.frame()) is not None:
                got.append(frame)
        return got

    async def close(self) -> None:
        await self.link.close()


class Source(Protocol):
    async def feed(self, out: Sink[bytes]) -> None: ...
    async def pour(self, count: int, out: Sink[bytes]) -> int: ...
    async def never(self) -> None: ...
    async def echo(self, text: str) -> str: ...


SOURCE = interface(Source, methods=("feed", "pour", "never", "echo"), name="FaultSource")

BLOB = bytes(1000)
BLOB_COST = len(encode_payload(BLOB)) + HEADER_SIZE


class LocalSource:
    def __init__(self) -> None:
        self.sent = 0
        self.failure: BaseException | None = None
        self.closed = 0

    async def pour(self, count: int, out: Sink[bytes]) -> int:
        try:
            for _ in range(count):
                await out.put(BLOB)
                self.sent += 1
                # So that a producer nothing holds back still lets the test run.
                await asyncio.sleep(0)
            await out.end()
        except BaseException as error:
            self.failure = error
            raise
        return count

    async def echo(self, text: str) -> str:
        return text

    async def aclose(self) -> None:
        self.closed += 1


class GatedSink:
    """A sink that takes nothing until its gate is opened."""

    def __init__(self) -> None:
        self.items: list[bytes] = []
        self.offered = 0
        self.gate = asyncio.Event()
        self.ends: list[str | None] = []

    async def put(self, item: bytes) -> None:
        self.offered += 1
        await self.gate.wait()
        self.items.append(item)

    async def end(self, error: str | None = None) -> None:
        self.ends.append(error)


# -- a peer that ignores credit -----------------------------------------------


@pytest.mark.parametrize("kind", LINKS)
async def test_a_producer_that_ignores_its_credit_is_cut_off_within_a_window(kind: str) -> None:
    window = 4 * BLOB_COST + 100
    near, far = await make_links(kind)
    client = Connection(near, stream_window=window, close_grace=0.2)
    peer = RawPeer(far)
    client.start()
    await peer.open()
    out = GatedSink()
    call = asyncio.ensure_future(SOURCE.bootstrap(client).feed(out))
    try:
        asked = await peer.frame()
        assert asked is not None and asked.kind is Kind.CALL
        method, arguments = cbor2.loads(asked.payload)
        tag = arguments["out"]
        assert (method, tag.tag, list(tag.value[1:])) == ("feed", TAG_HOSTED, ["Sink", window])
        sink_id = tag.value[0]

        # The sink takes nothing, so nothing is granted. The peer sends on.
        flooded = 0
        try:
            for sequence in range(5000):
                await peer.send(Kind.ITEM, sink_id, sequence, BLOB)
                flooded += 1
        except OSError:
            pass

        await asyncio.wait_for(client.wait_closed(), SOON)
        assert isinstance(client.end_reason, ProtocolError)
        assert "credit" in str(client.end_reason)
        with pytest.raises((Disconnected, ProtocolError)):
            await call
        # Whatever was sent, the sink was offered one item and then told it was over.
        assert flooded > 4
        await eventually(lambda: len(out.ends) == 1)
        assert (out.offered, out.items) == (1, [])
        assert out.ends[0] is not None
    finally:
        call.cancel()
        await client.aclose()
        await peer.close()
        await no_stray_tasks()


async def served_to_raw_peer(
    kind: str, local: LocalSource, **options: Any
) -> tuple[Connection, RawPeer, FaultyLink]:
    near, far = await make_links(kind)
    held = FaultyLink(far)
    server = Connection(held, bootstrap=SOURCE.serve(local), **options)
    peer = RawPeer(near)
    server.start()
    await peer.open()
    return server, peer, held


@pytest.mark.parametrize("kind", LINKS)
async def test_a_consumer_that_grants_nothing_holds_the_producer_at_the_window(kind: str) -> None:
    local = LocalSource()
    window = 4 * BLOB_COST + 100
    server, peer, _ = await served_to_raw_peer(kind, local)
    try:
        await peer.send(
            Kind.CALL, 0, 1, ["pour", {"count": 5000, "out": hosted_tag(77, "Sink", window)}]
        )

        first = await peer.exactly(4)
        assert [frame.kind for frame in first] == [Kind.ITEM] * 4
        assert sum(len(frame.payload) + HEADER_SIZE for frame in first) <= window
        assert local.sent == 4

        # It is credit that holds it: room for two more lets two more through.
        await peer.send(Kind.CREDIT, 77, 0, 2 * BLOB_COST)
        assert [frame.kind for frame in await peer.exactly(2)] == [Kind.ITEM] * 2
        assert local.sent == 6

        # Still waiting when the peer goes, and told so.
        await peer.close()
        await asyncio.wait_for(server.wait_closed(), SOON)
        await eventually(lambda: local.failure is not None)
        assert isinstance(local.failure, (Disconnected, asyncio.CancelledError))
    finally:
        await server.aclose()
        await no_stray_tasks()


@pytest.mark.parametrize("how", ["a vast window", "credit it never earned"])
async def test_a_consumer_that_reads_nothing_holds_the_producer_at_the_send_buffer(
    how: str,
) -> None:
    local = LocalSource()
    send_buffer = 64 * 1024
    server, peer, held = await served_to_raw_peer("memory", local, send_buffer=send_buffer)
    try:
        window = MAX_WINDOW if how == "a vast window" else BLOB_COST
        await peer.send(
            Kind.CALL, 0, 1, ["pour", {"count": 5000, "out": hosted_tag(77, "Sink", window)}]
        )
        if how != "a vast window":
            for _ in range(8):
                await peer.send(Kind.CREDIT, 77, 0, 2**62)
        # From here the peer reads nothing, and the link takes nothing more.
        await eventually(lambda: local.sent > 0)
        held.hold_writes()

        await asyncio.sleep(0.3)
        parked = local.sent
        await asyncio.sleep(0.2)
        # Credit does not hold this producer. The send buffer does.
        assert local.sent == parked < 5000
        assert server.unacknowledged_bytes <= send_buffer + BLOB_COST
        assert not server.closed
    finally:
        held.release_writes()
        await peer.close()
        await server.aclose()
        await no_stray_tasks()


async def test_a_peer_that_reads_nothing_and_asks_on_is_cut_off_at_the_hard_bound() -> None:
    send_buffer = max_frame = 4096
    bound = 2 * send_buffer + max_frame
    server, peer, held = await served_to_raw_peer(
        "memory", LocalSource(), send_buffer=send_buffer, max_frame=max_frame
    )
    try:
        held.hold_writes()
        # A refusal is queued at once: nothing waits for room on the way to it,
        # so only the bound stands between this peer and all of the memory here.
        most = 0
        for correlation in range(1, 2001):
            if server.closed:
                break
            with contextlib.suppress(OSError):
                await peer.send(Kind.CALL, 9999, correlation, ["anything", {}])
            await asyncio.sleep(0)
            most = max(most, server._queued)

        await asyncio.wait_for(server.wait_closed(), SOON)
        assert isinstance(server.end_reason, Disconnected)
        assert "not reading" in str(server.end_reason)
        # One refusal past it, at the most.
        assert bound < most <= bound + 512
    finally:
        held.release_writes()
        await peer.close()
        await server.aclose()
        await no_stray_tasks()


async def test_a_window_past_the_largest_allowed_is_refused_with_the_call() -> None:
    local = LocalSource()
    server, peer, _ = await served_to_raw_peer("memory", local)
    try:
        await peer.send(
            Kind.CALL,
            0,
            1,
            ["pour", {"count": 5000, "out": hosted_tag(77, "Sink", MAX_WINDOW + 1)}],
        )
        # The sink it passed is given back first, and then the call is refused.
        replies = await peer.exactly(2)
        assert [frame.kind for frame in replies] == [Kind.RELEASE, Kind.ERROR]
        reply = replies[-1]
        assert reply.correlation_id == 1
        assert decode_payload(reply.payload)["code"] == "bad_arguments"  # type: ignore[index]
        assert local.sent == 0
    finally:
        await peer.close()
        await server.aclose()
        await no_stray_tasks()


class Pair(Protocol):
    async def both(self, first: Sink[bytes], second: Sink[bytes] | None) -> None: ...


PAIR = interface(Pair, methods=("both",), name="FaultPair")


class LocalPair:
    def __init__(self) -> None:
        self.called = 0

    async def both(self, first: Sink[bytes], second: Sink[bytes] | None) -> None:
        self.called += 1


@pytest.mark.parametrize("content", ["junk", [5, 7], [-1, "Sink", 10]])
async def test_a_malformed_capability_is_refused_as_bad_arguments(content: object) -> None:
    local = LocalPair()
    near, far = await make_links("memory")
    server = Connection(far, bootstrap=PAIR.serve(local))
    peer = RawPeer(near)
    server.start()
    await peer.open()
    try:
        first = hosted_tag(77, "Sink", 1000)
        second = cbor2.CBORTag(TAG_HOSTED, content)
        await peer.send(Kind.CALL, 0, 1, ["both", {"first": first, "second": second}])
        # The sink that was well formed is given back, and the call refused.
        replies = await peer.exactly(2)
        assert [frame.kind for frame in replies] == [Kind.RELEASE, Kind.ERROR]
        assert replies[0].capability_id == 77
        assert decode_payload(replies[1].payload)["code"] == "bad_arguments"  # type: ignore[index]
        assert local.called == 0
        assert not server.closed
    finally:
        await peer.close()
        await server.aclose()
        await no_stray_tasks()


# -- acknowledgements -----------------------------------------------------------


@pytest.mark.parametrize("resumable", [False, True])
async def test_an_ack_of_a_frame_still_being_written_is_refused(resumable: bool) -> None:
    # On a connection that is not resumable the writer forgot each frame
    # itself, and one the peer had already acknowledged was forgotten twice.
    local = LocalSource()
    # So that the only frame in the pipe is the reply, not an acknowledgement.
    server, peer, held = await served_to_raw_peer("memory", local, ack_delay=SOON)
    if resumable:
        server.make_resumable(bytes(32), 60)
    try:
        held.hold_writes()
        await peer.send(Kind.CALL, 0, 1, ["echo", {"text": "x" * 1000}])
        await eventually(lambda: server._writing)
        # The reply is in the pipe, and not yet out of it.
        await peer.send(Kind.ACK, 0, 0, 1)
        await asyncio.wait_for(server.wait_closed(), SOON)
        assert isinstance(server.end_reason, ProtocolError)
        said = "not resumable" if not resumable else "not sent"
        assert said in str(server.end_reason)
    finally:
        held.release_writes()
        await peer.close()
        await server.aclose()
        await no_stray_tasks()


async def test_an_ack_on_a_connection_that_is_not_resumable_ends_it() -> None:
    local = LocalSource()
    server, peer, _ = await served_to_raw_peer("memory", local)
    try:
        await peer.send(Kind.CALL, 0, 1, ["echo", {"text": "one"}])
        assert [frame.kind for frame in await peer.exactly(1)] == [Kind.RETURN]
        # Even of a frame that was written: nothing was kept for it to acknowledge.
        await peer.send(Kind.ACK, 0, 0, 1)
        await asyncio.wait_for(server.wait_closed(), SOON)
        assert isinstance(server.end_reason, ProtocolError)
    finally:
        await peer.close()
        await server.aclose()
        await no_stray_tasks()


class BrokenWrites:
    """A link whose writes fail as no link's should, once it is armed."""

    def __init__(self, link: Link) -> None:
        self.link = link
        self.armed = False

    async def read(self, limit: int) -> bytes:
        return await self.link.read(limit)

    async def write(self, data: bytes) -> None:
        if self.armed:
            raise RuntimeError("a bug below the connection")
        await self.link.write(data)

    async def close(self) -> None:
        await self.link.close()


async def test_a_write_task_that_fails_ends_the_connection() -> None:
    near, far = await make_links("memory")
    broken = BrokenWrites(near)
    client = Connection(broken, close_grace=0.2)
    peer = RawPeer(far)
    client.start()
    await peer.open()
    try:
        await eventually(lambda: client._link is not None and client._link.opened.is_set())
        broken.armed = True
        # The call is not left waiting on a frame nobody will write.
        with pytest.raises(Disconnected):
            await asyncio.wait_for(SOURCE.bootstrap(client).echo("lost"), SOON)
        assert client.closed
        assert "write task failed" in str(client.end_reason)
    finally:
        await client.aclose()
        await peer.close()
        await no_stray_tasks()


# -- a peer that never replies ------------------------------------------------


@pytest.mark.parametrize("kind", LINKS)
async def test_a_call_nobody_answers_ends_at_its_deadline_and_gives_up_its_place(kind: str) -> None:
    near, far = await make_links(kind)
    client = Connection(near, cancel_grace=0.05)
    peer = RawPeer(far)
    client.start()
    await peer.open()
    try:
        calling = asyncio.ensure_future(client.call(0, "never", {}, timeout=0.1))
        # Not `wait_for`: a call that is giving up sees its grace through.
        done, _ = await asyncio.wait({calling}, timeout=SOON / 2)
        assert done, "the call outlived its deadline and its grace"
        with pytest.raises(CallTimeout):
            calling.result()

        # The peer was asked to stop, and nothing here still waits for it.
        asked, stop = await peer.frame(), await peer.frame()
        assert asked is not None and stop is not None
        assert (asked.kind, stop.kind) == (Kind.CALL, Kind.CANCEL)
        assert stop.correlation_id == asked.correlation_id
        assert len(client._calls) == 0

        # An answer that comes after all is dropped, and the connection goes on.
        await peer.send(Kind.RETURN, 0, asked.correlation_id, "too late")
        calling = asyncio.ensure_future(client.call(0, "echo", {"text": "hi"}))
        second = await peer.frame()
        assert second is not None and second.kind is Kind.CALL
        await peer.send(Kind.RETURN, 0, second.correlation_id, "hi")
        assert await asyncio.wait_for(calling, SOON) == "hi"
    finally:
        await client.aclose()
        await peer.close()
        await no_stray_tasks()


async def test_calls_nobody_answers_are_bounded_and_all_end_with_the_link() -> None:
    near, far = await make_links("memory")
    client = Connection(near, max_outbound_calls=8)
    peer = RawPeer(far)
    client.start()
    await peer.open()
    try:
        waiting = [asyncio.ensure_future(client.call(0, "never", {})) for _ in range(8)]
        await eventually(lambda: len(client._calls) == 8)

        with pytest.raises(RemoteError) as refused:
            await asyncio.wait_for(client.call(0, "never", {}), SOON)
        assert refused.value.code == "overloaded"
        # The ninth was refused here. The peer was sent eight.
        sent = await peer.exactly(8)
        assert [frame.kind for frame in sent] == [Kind.CALL] * 8

        await peer.close()
        done = await asyncio.wait_for(asyncio.gather(*waiting, return_exceptions=True), SOON)
        assert [type(result) for result in done] == [Disconnected] * 8
        assert len(client._calls) == 0
    finally:
        await client.aclose()
        await no_stray_tasks()


@pytest.mark.parametrize("says", ["nothing", "its preamble", "its preamble, and reads the hello"])
async def test_connecting_to_a_peer_that_never_welcomes_gives_up_in_time(says: str) -> None:
    near, far = await make_links("memory")
    peer = RawPeer(far)

    async def quiet_server() -> None:
        if says != "nothing":
            await peer.open()
        if says.endswith("reads the hello"):
            hello = await peer.frame()
            assert hello is not None and hello.kind is Kind.CALL

    serving = asyncio.ensure_future(quiet_server())
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(SOON) as outer:
            await connect(
                near,
                version="v1",
                want=SOURCE,
                handshake_seconds=0.1,
                cancel_grace=0.05,
                close_grace=0.2,
            )
    assert not outer.expired()
    assert time.monotonic() - began < 5
    await serving
    # The link was closed, and nothing is left running for it.
    if says != "nothing":
        await peer.until_closed()
    await no_stray_tasks()


def roots(made: list[LocalSource]) -> dict[str, Any]:
    def root(connection: Connection) -> Served[Any]:
        made.append(LocalSource())
        return Served(made[-1], SOURCE)

    return {SOURCE.name: root}


class TapLink:
    """A link that keeps a copy of what is written to it."""

    def __init__(self, link: Link) -> None:
        self.link = link
        self.written = b""

    async def read(self, limit: int) -> bytes:
        return await self.link.read(limit)

    async def write(self, data: bytes) -> None:
        self.written += bytes(data)
        await self.link.write(data)

    async def close(self) -> None:
        await self.link.close()


def first_frame(written: bytes) -> bytes:
    """The preamble and the one whole frame after it, from what a side wrote."""
    length = int.from_bytes(written[len(PREAMBLE) + 16 : len(PREAMBLE) + 20], "big")
    whole = written[: len(PREAMBLE) + HEADER_SIZE + length]
    assert len(whole) == len(PREAMBLE) + HEADER_SIZE + length
    return whole


async def a_handshake(*, grace_seconds: int = 0) -> tuple[bytes, bytes]:
    """What each side writes in a handshake that works: the caller's bytes, the acceptor's."""
    near, far = await make_links("memory")
    calling, accepting = TapLink(near), TapLink(far)
    acceptor = Acceptor(version="v1", roots=roots([]))
    await acceptor.accept(accepting)
    connection, _ = await connect(calling, version="v1", want=SOURCE, grace_seconds=grace_seconds)
    await connection.aclose()
    await acceptor.aclose()
    await no_stray_tasks()
    return first_frame(calling.written), first_frame(accepting.written)


@pytest.mark.parametrize(
    "sent",
    ["nothing", "half a preamble", "a preamble", "half a header", "a header", "half a hello"],
)
async def test_a_peer_that_stops_in_the_middle_of_its_hello_is_dropped_in_time(sent: str) -> None:
    hello, _ = await a_handshake()
    payload = len(hello) - len(PREAMBLE) - HEADER_SIZE
    upto = {
        "nothing": 0,
        "half a preamble": 4,
        "a preamble": len(PREAMBLE),
        "half a header": len(PREAMBLE) + 12,
        "a header": len(PREAMBLE) + HEADER_SIZE,
        "half a hello": len(hello) - payload // 2,
    }[sent]
    made: list[LocalSource] = []
    acceptor = Acceptor(version="v1", roots=roots(made), handshake_seconds=0.1)
    near, far = await make_links("memory")
    served = await acceptor.accept(far)
    assert served is not None

    if upto:
        await near.write(hello[:upto])
    began = time.monotonic()
    await asyncio.wait_for(served.wait_closed(), SOON)

    assert time.monotonic() - began < 5
    assert isinstance(served.end_reason, ProtocolError)
    assert "no hello in time" in str(served.end_reason)
    assert (acceptor.connections, acceptor._resumable, made) == (set(), {}, [])
    # The link was closed on the peer, which had not closed it.
    async with asyncio.timeout(SOON):
        while await near.read(4096):
            pass
    await acceptor.aclose()
    await no_stray_tasks()


async def test_a_peer_that_was_welcomed_is_not_held_to_the_time_for_a_hello() -> None:
    # Long enough that a busy machine has said hello within it.
    acceptor = Acceptor(version="v1", roots=roots([]), handshake_seconds=1.5)
    near, far = await make_links("memory")
    served = await acceptor.accept(far)
    assert served is not None
    connection, root = await connect(near, version="v1", want=SOURCE)

    await asyncio.sleep(1.8)

    assert not served.closed
    assert await root.echo("still here") == "still here"
    await connection.aclose()
    await acceptor.aclose()
    await no_stray_tasks()


async def test_a_resume_from_a_peer_that_reads_nothing_is_refused_and_let_go() -> None:
    acceptor = Acceptor(version="v1", roots=roots([]))
    near, far = await make_links("memory")
    held = FaultyLink(far)
    served = await acceptor.accept(held)
    assert served is not None
    peer = RawPeer(near)
    await peer.open()
    # The refusal has nowhere to go: the peer's side of the link takes no bytes.
    held.hold_writes()

    await peer.send(Kind.RESUME, 0, 0, [bytes(32), 0])
    await eventually(lambda: len(acceptor._resuming) == 1)
    began = time.monotonic()
    await asyncio.wait_for(acceptor.aclose(), SOON)

    # Within the second a refusal is given to be written, and not a long wait after.
    assert time.monotonic() - began < 5
    assert held.closed
    assert acceptor._resuming == set()
    held.release_writes()
    await no_stray_tasks()


# -- a close in the middle of the handshake -----------------------------------


@pytest.mark.parametrize("kind", LINKS)
async def test_a_caller_that_closes_anywhere_in_its_hello_leaves_nothing_behind(kind: str) -> None:
    # It asks to be resumable, so a connection kept for it would wait a minute.
    hello, _ = await a_handshake(grace_seconds=60)
    cuts = (
        range(len(hello) + 1) if kind == "memory" else (0, 3, 8, 20, 32, len(hello) - 1, len(hello))
    )
    made: list[LocalSource] = []
    acceptor = Acceptor(version="v1", roots=roots(made))
    for cut in cuts:
        near, far = await make_links(kind)
        served = await acceptor.accept(far)
        assert served is not None

        if cut:
            await near.write(hello[:cut])
        await near.close()

        # Ended by the close: the time allowed for a hello is thirty seconds.
        await asyncio.wait_for(served.wait_closed(), SOON)
        assert isinstance(served.end_reason, Disconnected), cut
        assert (acceptor.connections, acceptor._resumable) == (set(), {}), cut
        await no_stray_tasks()
    # A root made for a hello that came whole went with its connection.
    assert all(root.closed == 1 for root in made)

    # A caller that is welcomed and goes before it has acknowledged anything is
    # not waited for either: nothing shows it ever read its welcome.
    del made[:]
    near, far = await make_links(kind)
    served = await acceptor.accept(far)
    assert served is not None
    peer = RawPeer(near)
    await peer.open()
    await near.write(hello[len(PREAMBLE) :])
    welcomed = await asyncio.wait_for(peer.frame(), SOON)
    assert welcomed is not None and welcomed.kind is Kind.RETURN
    await peer.close()
    await asyncio.wait_for(served.wait_closed(), SOON)
    assert (acceptor.connections, acceptor._resumable) == (set(), {})
    assert [root.closed for root in made] == [1]
    await no_stray_tasks()

    # Nor is one whose acknowledgement does not reach as far as its welcome.
    del made[:]
    near, far = await make_links(kind)
    served = await acceptor.accept(far)
    assert served is not None
    peer = RawPeer(near)
    await peer.open()
    await near.write(hello[len(PREAMBLE) :])
    welcomed = await asyncio.wait_for(peer.frame(), SOON)
    assert welcomed is not None and welcomed.kind is Kind.RETURN
    await peer.send(Kind.ACK, 0, 0, 0)
    await asyncio.sleep(0.05)
    await peer.close()
    await asyncio.wait_for(served.wait_closed(), SOON)
    assert (acceptor.connections, acceptor._resumable) == (set(), {})
    await no_stray_tasks()

    # And the acceptor serves the next caller.
    near, far = await make_links(kind)
    await acceptor.accept(far)
    connection, root = await connect(near, version="v1", want=SOURCE)
    assert await root.echo("next") == "next"
    await connection.aclose()
    await acceptor.aclose()
    await no_stray_tasks()


@pytest.mark.parametrize("kind", LINKS)
async def test_an_acceptor_that_closes_anywhere_in_its_welcome_fails_the_connect(kind: str) -> None:
    hello, welcome = await a_handshake(grace_seconds=60)
    cuts = range(len(welcome)) if kind == "memory" else (0, 3, 8, 20, 32, len(welcome) - 1)
    for cut in cuts:
        near, far = await make_links(kind)

        async def cut_short(link: Link = far, cut: int = cut) -> None:
            await link.write(welcome[: min(cut, len(PREAMBLE))])
            if cut > len(PREAMBLE):
                # A welcome answers a hello, so the hello is read first.
                got = b""
                while len(got) < len(hello):
                    got += await link.read(len(hello) - len(got))
                await link.write(welcome[len(PREAMBLE) : cut])
            await link.close()

        serving = asyncio.ensure_future(cut_short())
        reconnects: list[int] = []

        async def reconnect(seen: list[int] = reconnects) -> Link:
            seen.append(1)
            raise ConnectionRefusedError("nothing to resume on")

        # Ended by the close: the time allowed for a welcome is thirty seconds.
        with pytest.raises((Disconnected, ProtocolError)) as failed:
            await asyncio.wait_for(
                connect(near, version="v1", want=SOURCE, grace_seconds=60, reconnect=reconnect),
                SOON,
            )
        assert not isinstance(failed.value, TimeoutError), cut
        await serving
        # Half a welcome made nothing resumable: no link was looked for.
        assert reconnects == [], cut
        await no_stray_tasks()
