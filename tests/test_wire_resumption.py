"""Resumption: a connection outlives its link and carries on over a new one."""

from __future__ import annotations

import asyncio
import contextlib
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol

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
    Served,
    Sink,
    begin_call,
    connect,
    decode_payload,
    encode_payload,
    interface,
    pack_frame,
)
from wire_support import LINKS, FaultyLink, connected, eventually, make_links, no_stray_tasks

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Bench(Protocol):
    async def add(self, amount: int) -> int: ...

    async def held(self) -> str: ...

    async def size_of(self, data: bytes) -> int: ...

    async def blob(self, size: int) -> bytes: ...

    async def count(self, upto: int, sink: Sink[int], pause: float) -> int: ...


_bench: Any = Bench
BENCH = interface(_bench, methods=("add", "held", "size_of", "blob", "count"), name="ResumeBench")


class LocalBench:
    def __init__(self) -> None:
        self.total = 0
        self.calls = 0
        self.holding = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False
        self.closed = 0
        self.counted = 0

    async def add(self, amount: int) -> int:
        self.calls += 1
        self.total += amount
        return self.total

    async def held(self) -> str:
        self.calls += 1
        self.holding.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return "released"

    async def size_of(self, data: bytes) -> int:
        self.calls += 1
        return len(data)

    async def blob(self, size: int) -> bytes:
        self.calls += 1
        return bytes(index % 251 for index in range(size))

    async def count(self, upto: int, sink: Sink[int], pause: float) -> int:
        self.calls += 1
        for number in range(upto):
            await sink.put(number)
            self.counted = number + 1
            if pause:
                await asyncio.sleep(pause)
        await sink.end()
        return upto

    async def aclose(self) -> None:
        self.closed += 1


class Items:
    def __init__(self) -> None:
        self.items: list[int] = []
        self.ended = False
        self.error: str | None = None

    async def put(self, item: int) -> None:
        self.items.append(item)

    async def end(self, error: str | None = None) -> None:
        self.ended = True
        self.error = error


class Wiring:
    """The links of one connection, and the test's hand on them."""

    def __init__(self, kind: str, **acceptor_options: Any) -> None:
        self.kind = kind
        self.bench = LocalBench()
        self.acceptor = Acceptor(
            version="v1",
            roots={BENCH.name: lambda _: Served(self.bench, BENCH)},
            **acceptor_options,
        )
        self.down = False
        self.attempts = 0
        self.near: list[FaultyLink] = []
        self.far: list[FaultyLink] = []
        self.client: Connection
        self.stub: Bench

    async def link(self) -> Link:
        """A new link to the acceptor, as a reconnecting side would open one."""
        self.attempts += 1
        if self.down:
            raise ConnectionRefusedError("nothing is listening")
        near, far = await make_links(self.kind)
        self.near.append(FaultyLink(near))
        self.far.append(FaultyLink(far))
        await self.acceptor.accept(self.far[-1])
        return self.near[-1]

    @property
    def server(self) -> Connection:
        (connection,) = self.acceptor._resumable.values()
        return connection

    async def cut(self, *, restore: bool = False) -> None:
        """Lose the link. Until `restore`, no new one can be opened."""
        self.down = not restore
        await self.near[-1].link.close()

    async def lost(self) -> None:
        await eventually(lambda: not self.client.link_up)

    def restore(self) -> None:
        self.down = False

    async def resumed(self, links: int) -> None:
        await eventually(lambda: len(self.near) >= links and self.client.link_up)


@asynccontextmanager
async def resumable(
    kind: str = "memory",
    *,
    grace: float = 30,
    acceptor: dict[str, Any] | None = None,
    **options: Any,
) -> AsyncIterator[Wiring]:
    options.setdefault("ack_delay", 0.01)
    options.setdefault("reconnect_delay", 0.005)
    wiring = Wiring(kind, **options)
    wiring.client, wiring.stub = await connect(
        await wiring.link(),
        version="v1",
        want=BENCH,
        grace_seconds=30,
        reconnect=wiring.link,
        **options,
    )
    # The handshake deals in whole seconds; a test wants less.
    wiring.client.grace_seconds = wiring.server.grace_seconds = grace
    # The acceptor keeps a connection for a resume once it knows the welcome arrived.
    await eventually(lambda: wiring.server._confirmed)
    try:
        yield wiring
    finally:
        await wiring.client.aclose()
        await wiring.acceptor.aclose()
        for link in wiring.near + wiring.far:
            await link.link.close()
        await no_stray_tasks()


# -- carrying on --------------------------------------------------------------


@pytest.mark.parametrize("kind", LINKS)
async def test_a_call_cut_off_returns_its_result_after_the_resume(kind: str) -> None:
    async with resumable(kind) as wiring:
        running = asyncio.ensure_future(wiring.stub.held())
        await wiring.bench.holding.wait()

        await wiring.cut()
        await wiring.lost()
        await eventually(lambda: not wiring.server.link_up)
        # The reply is made while there is no link to send it on.
        wiring.bench.release.set()
        await asyncio.sleep(0.02)
        assert not running.done()
        wiring.restore()

        assert await asyncio.wait_for(running, 10) == "released"
        # It ran once: the call was not sent again to a peer that had it.
        assert wiring.bench.calls == 1
        assert len(wiring.near) == 2


@pytest.mark.parametrize("kind", LINKS)
async def test_a_call_made_with_no_link_waits_for_one(kind: str) -> None:
    async with resumable(kind) as wiring:
        assert await wiring.stub.add(1) == 1
        await wiring.cut()
        await wiring.lost()

        calls = [asyncio.ensure_future(wiring.stub.add(10)) for _ in range(5)]
        await asyncio.sleep(0.02)
        assert not any(call.done() for call in calls)
        wiring.restore()

        assert await asyncio.gather(*calls) == [11, 21, 31, 41, 51]
        assert wiring.bench.calls == 6


@pytest.mark.parametrize("kind", LINKS)
async def test_a_stream_cut_off_delivers_every_item_once_in_order(kind: str) -> None:
    async with resumable(kind) as wiring:
        items = Items()
        running = asyncio.ensure_future(wiring.stub.count(300, items, 0.001))

        for cut_at in (40, 120, 200):
            await eventually(lambda at=cut_at: len(items.items) >= at)
            links = len(wiring.near)
            await wiring.cut(restore=True)
            await wiring.resumed(links + 1)

        assert await asyncio.wait_for(running, 20) == 300
        await eventually(lambda: items.ended)
        assert items.items == list(range(300))
        assert items.error is None
        assert len(wiring.near) == 4


@pytest.mark.parametrize("kind", LINKS)
@pytest.mark.parametrize("direction", ["reply", "call"])
async def test_a_frame_cut_in_the_middle_is_sent_again_whole(kind: str, direction: str) -> None:
    async with resumable(kind, max_frame=1_000_000) as wiring:
        assert await wiring.stub.add(1) == 1
        if direction == "reply":
            wiring.far[-1].cut_after(20_000)
            result = await asyncio.wait_for(wiring.stub.blob(200_000), 10)
            assert result == bytes(index % 251 for index in range(200_000))
        else:
            wiring.near[-1].cut_after(20_000)
            assert await asyncio.wait_for(wiring.stub.size_of(bytes(200_000)), 10) == 200_000

        assert len(wiring.near) == 2
        assert wiring.bench.calls == 2
        assert await wiring.stub.add(1) == 2


@pytest.mark.parametrize("kind", LINKS)
@pytest.mark.parametrize("seed", [1, 2, 3])
async def test_work_done_across_many_cuts_is_done_exactly_once(kind: str, seed: int) -> None:
    chance = random.Random(seed)
    async with resumable(kind, stream_window=2048) as wiring:

        async def break_links() -> None:
            for _ in range(6):
                await asyncio.sleep(chance.uniform(0.005, 0.04))
                links = len(wiring.near)
                await wiring.cut(restore=True)
                await wiring.resumed(links + 1)

        async def stream(upto: int) -> None:
            items = Items()
            assert await wiring.stub.count(upto, items, 0.0005) == upto
            await eventually(lambda: items.ended)
            assert items.items == list(range(upto))

        async def add(amounts: list[int]) -> None:
            for amount in amounts:
                await wiring.stub.add(amount)
                await asyncio.sleep(chance.uniform(0, 0.003))

        amounts = [[chance.randrange(1, 100) for _ in range(40)] for _ in range(4)]
        sizes = [chance.randrange(1, 60_000) for _ in range(20)]
        results = await asyncio.wait_for(
            asyncio.gather(
                break_links(),
                *(stream(upto) for upto in (150, 200, 250)),
                *(add(some) for some in amounts),
                *(wiring.stub.size_of(bytes(size)) for size in sizes),
            ),
            30,
        )

        assert list(results[-len(sizes) :]) == sizes
        assert wiring.bench.total == sum(sum(some) for some in amounts)
        assert wiring.bench.calls == 3 + 160 + 20
        assert len(wiring.near) == 7


# -- acknowledgements ---------------------------------------------------------


async def test_what_was_sent_is_held_until_it_is_acknowledged_and_then_no_longer() -> None:
    async with resumable(ack_delay=0.05) as wiring:
        assert await wiring.stub.size_of(bytes(5000)) == 5000
        # The reply is back, but the acknowledgement of the call is not due yet.
        assert wiring.client.unacknowledged_bytes > 5000

        await eventually(lambda: wiring.client.unacknowledged_bytes == 0)
        await eventually(lambda: wiring.server.unacknowledged_bytes == 0)


async def test_an_idle_connection_sends_nothing() -> None:
    async with resumable() as wiring:
        assert await wiring.stub.add(1) == 1
        await eventually(lambda: wiring.client.unacknowledged_bytes == 0)
        await eventually(lambda: wiring.server.unacknowledged_bytes == 0)
        await asyncio.sleep(0.05)
        written = wiring.near[-1].written, wiring.far[-1].written

        await asyncio.sleep(0.2)

        assert (wiring.near[-1].written, wiring.far[-1].written) == written


async def test_enough_unacknowledged_bytes_are_acknowledged_without_waiting() -> None:
    async with resumable(ack_delay=30, ack_bytes=4096) as wiring:
        assert await wiring.stub.size_of(bytes(5000)) == 5000

        await eventually(lambda: wiring.client.unacknowledged_bytes == 0, timeout=2)


async def test_a_connection_that_is_not_resumable_holds_nothing_and_sends_no_ack() -> None:
    target = LocalBench()
    async with connected(served=BENCH.serve(target)) as (client, server):
        stub = BENCH.bootstrap(client)
        assert await stub.size_of(bytes(5000)) == 5000
        await asyncio.sleep(0.05)

        assert client.unacknowledged_bytes == server.unacknowledged_bytes == 0
        assert not client.resumable


async def test_an_acknowledgement_of_frames_never_sent_ends_the_connection() -> None:
    async with resumable() as wiring:
        server = wiring.server
        wiring.client._send(Frame(Kind.ACK, payload=encode_payload(1000)))

        # A peer that breaks the protocol gets no grace period.
        await asyncio.wait_for(server.wait_closed(), 5)
        assert isinstance(server.end_reason, ProtocolError)
        await asyncio.wait_for(wiring.client.wait_closed(), 5)
        assert wiring.bench.closed == 1


# -- a link that fails without saying so --------------------------------------


@pytest.mark.parametrize("kind", LINKS)
async def test_a_half_open_link_is_found_by_the_missing_acknowledgement(kind: str) -> None:
    async with resumable(kind, ack_timeout=0.1) as wiring:
        assert await wiring.stub.add(1) == 1
        old_near, old_far = wiring.near[-1], wiring.far[-1]
        old_near.mute()
        old_far.mute()
        server = wiring.server

        # Written into the void: no error, and no acknowledgement either.
        assert await asyncio.wait_for(wiring.stub.add(2), 10) == 3

        assert len(wiring.near) == 2
        assert wiring.bench.calls == 2
        # However the accepting side came to it, it is on the new link alone.
        assert old_far.closed
        assert wiring.server is server


async def test_a_quiet_link_is_not_taken_for_a_lost_one() -> None:
    async with resumable(ack_timeout=0.05) as wiring:
        for _ in range(4):
            assert await wiring.stub.add(1)
            await asyncio.sleep(0.08)

        assert len(wiring.near) == 1


async def test_a_frame_still_being_written_is_not_waited_on_for_its_acknowledgement() -> None:
    async with resumable(ack_timeout=0.1) as wiring:
        # Only the client's patience is under test.
        wiring.server._ack_timeout = 30
        assert await wiring.stub.add(1) == 1

        # The next frame is slow to go out, and while it is, the earlier one
        # is acknowledged. The slow one is not overdue: the peer has not got it.
        wiring.near[-1].hold_writes()
        call = asyncio.create_task(wiring.stub.add(2))
        await asyncio.sleep(0.3)
        assert wiring.client.link_up
        wiring.near[-1].release_writes()

        assert await asyncio.wait_for(call, 10) == 3
        assert len(wiring.near) == 1


# -- the bound ----------------------------------------------------------------


async def test_the_replay_buffer_keeps_its_bound_while_the_link_is_down() -> None:
    bound, size = 64 * 1024, 8 * 1024
    async with resumable(send_buffer=bound, stream_window=4096, ack_bytes=2048) as wiring:
        items = Items()
        streaming = asyncio.ensure_future(wiring.stub.count(100_000, items, 0))
        await eventually(lambda: len(items.items) > 100)
        await wiring.cut()
        await wiring.lost()
        await eventually(lambda: not wiring.server.link_up)

        calls = [asyncio.ensure_future(wiring.stub.size_of(bytes(size))) for _ in range(60)]
        largest = [0, 0]
        for _ in range(40):
            await asyncio.sleep(0.005)
            largest[0] = max(largest[0], wiring.client.unacknowledged_bytes)
            largest[1] = max(largest[1], wiring.server.unacknowledged_bytes)
        produced = wiring.bench.counted

        # Callers wait for room; one frame may be over the line when they do.
        assert bound < largest[0] <= bound + size + 1024
        # A producer is held by its credit, which stopped coming with the link:
        # a window not yet granted again, and what had not been acknowledged.
        # Credit counts payload, and these items are a byte or so under a header.
        assert largest[1] <= 4096 * (1 + HEADER_SIZE) + 2048 + 1024
        await asyncio.sleep(0.05)
        assert wiring.bench.counted == produced < 100_000
        assert not any(call.done() for call in calls)

        wiring.restore()
        assert await asyncio.wait_for(asyncio.gather(*calls), 20) == [size] * 60
        streaming.cancel()
        with pytest.raises(asyncio.CancelledError):
            await streaming


# -- cancelling and timing out with no link -----------------------------------


async def test_a_cancel_issued_with_no_link_takes_effect_on_the_resume() -> None:
    async with resumable(cancel_grace=0.05) as wiring:
        running = asyncio.ensure_future(wiring.stub.held())
        await wiring.bench.holding.wait()
        await wiring.cut()
        await wiring.lost()

        running.cancel()
        # The caller waits its usual bounded time and gets its answer.
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 5)
        assert not wiring.bench.cancelled
        assert not wiring.client.closed

        wiring.restore()
        await eventually(lambda: wiring.bench.cancelled)
        assert await wiring.stub.add(1) == 1


async def test_a_call_timeout_keeps_running_with_no_link() -> None:
    async with resumable(cancel_grace=0.05) as wiring:
        await wiring.cut()
        await wiring.lost()

        call = await begin_call(wiring.stub, "held")
        with pytest.raises(CallTimeout):
            await call.result(timeout=0.1)

        wiring.restore()
        # The call and its cancel arrive together; the peer is none the worse.
        assert await wiring.stub.add(1) == 1


# -- the grace period ---------------------------------------------------------


async def read_frame(link: Link) -> Frame | None:
    """The first frame a peer sends back on a raw link, after its preamble."""
    decoder = FrameDecoder()
    seen = b""
    while len(seen) < len(PREAMBLE):
        data = await link.read(len(PREAMBLE) - len(seen))
        if not data:
            return None
        seen += data
    assert seen == PREAMBLE
    while True:
        data = await link.read(65536)
        if not data:
            return None
        frames = decoder.feed(data)
        if frames:
            return frames[0]


async def ask_to_resume(wiring: Wiring, payload: object) -> tuple[Frame | None, bytes]:
    """Present `payload` as a `RESUME` on a new link; the answer, and what follows it."""
    near, far = await make_links("memory")
    await wiring.acceptor.accept(far)
    await near.write(PREAMBLE + pack_frame(Frame(Kind.RESUME, payload=encode_payload(payload))))
    answer = await asyncio.wait_for(read_frame(near), 5)
    rest = await asyncio.wait_for(near.read(1), 5) if answer is not None else b""
    await near.close()
    return answer, rest


def refused(answer: tuple[Frame | None, bytes]) -> bool:
    frame, rest = answer
    assert frame is not None and frame.kind is Kind.ERROR
    body = decode_payload(frame.payload)
    assert isinstance(body, dict)
    # And then the link is closed.
    return body["code"] == "resume_refused" and rest == b""


@pytest.mark.parametrize("kind", LINKS)
async def test_with_no_link_within_the_grace_period_the_connection_ends(kind: str) -> None:
    async with resumable(kind, grace=0.15) as wiring:
        server, token = wiring.server, wiring.client.resume_token
        running = asyncio.ensure_future(wiring.stub.held())
        await wiring.bench.holding.wait()
        await wiring.cut()
        await asyncio.sleep(0.05)
        # Nothing is released and nothing is stopped while the grace period runs.
        assert not running.done() and not wiring.bench.cancelled and wiring.bench.closed == 0

        with pytest.raises(Disconnected, match="grace period"):
            await asyncio.wait_for(running, 5)
        await asyncio.wait_for(server.wait_closed(), 5)
        assert wiring.bench.cancelled
        assert wiring.bench.closed == 1
        assert wiring.acceptor.connections == set()

        # Its token is worth nothing afterwards.
        assert refused(await ask_to_resume(wiring, [token, 1]))


async def test_a_resume_the_peer_refuses_ends_the_connection_at_once() -> None:
    async with resumable() as wiring:
        running = asyncio.ensure_future(wiring.stub.held())
        await wiring.bench.holding.wait()
        await wiring.cut()
        await wiring.lost()
        # As a peer that restarted: it no longer knows the connection.
        await wiring.server.aclose()

        wiring.restore()

        with pytest.raises(Disconnected, match="would not resume"):
            await asyncio.wait_for(running, 5)
        await asyncio.wait_for(wiring.client.wait_closed(), 5)


async def test_a_resume_with_a_wrong_token_or_an_impossible_count_is_refused() -> None:
    async with resumable() as wiring:
        assert await wiring.stub.add(1) == 1
        token = wiring.client.resume_token
        wrong = bytes(32)

        for payload in (
            [wrong, 1],
            [token[:-1], 1],
            [token, 10_000],
            [token, 0],  # behind what was acknowledged and dropped
            [token, -1],
            [token],
            [token, 1, 1],
            ["text", 1],
            token,
        ):
            await eventually(lambda: wiring.server.unacknowledged_bytes == 0)
            assert refused(await ask_to_resume(wiring, payload)), payload

        # None of that disturbed the connection or its link.
        assert len(wiring.near) == 1
        assert await wiring.stub.add(1) == 2


async def test_a_valid_resume_takes_the_connection_from_a_link_still_open() -> None:
    async with resumable() as wiring:
        assert await wiring.stub.add(1) == 1
        await eventually(lambda: wiring.server.unacknowledged_bytes == 0)
        token, received = wiring.client.resume_token, wiring.client._received
        near, far = await make_links("memory")
        await wiring.acceptor.accept(far)

        ask = Frame(Kind.RESUME, payload=encode_payload([token, received]))
        await near.write(PREAMBLE + pack_frame(ask))
        answer = await asyncio.wait_for(read_frame(near), 5)

        assert answer is not None and answer.kind is Kind.RESUME
        assert decode_payload(answer.payload) == wiring.server._received
        # There is only ever one link.
        await eventually(lambda: wiring.far[0].closed)
        await near.close()


async def test_a_connection_made_with_no_grace_ends_with_its_link() -> None:
    wiring = Wiring("memory", grace_limit=0)
    client, stub = await connect(
        await wiring.link(), version="v1", want=BENCH, grace_seconds=30, reconnect=wiring.link
    )
    assert not client.resumable
    running = asyncio.ensure_future(stub.held())
    await wiring.bench.holding.wait()

    await wiring.near[-1].link.close()

    with pytest.raises(Disconnected, match="link was lost"):
        await asyncio.wait_for(running, 5)
    assert wiring.attempts == 1
    await client.aclose()
    await wiring.acceptor.aclose()
    await no_stray_tasks()


async def test_looking_for_a_link_backs_off() -> None:
    async with resumable(reconnect_delay=0.02) as wiring:
        await wiring.cut()
        await wiring.lost()
        await asyncio.sleep(0.4)

        # 0.02, 0.04, 0.08, 0.16, 0.32: five waits fit, not twenty.
        assert 3 <= wiring.attempts - 1 <= 6
        wiring.restore()
        assert await asyncio.wait_for(wiring.stub.add(1), 5) == 1


# -- ending on purpose --------------------------------------------------------


async def test_a_search_for_a_link_that_will_not_stop_does_not_hold_up_the_close() -> None:
    entered = asyncio.Event()
    let_go = asyncio.Event()

    async def deaf() -> Link:
        entered.set()
        while not let_go.is_set():
            # A `reconnect` that takes no notice of being cancelled.
            with contextlib.suppress(asyncio.CancelledError):
                await let_go.wait()
        raise ConnectionRefusedError("nothing is listening")

    async with resumable(close_grace=0.1) as wiring:
        wiring.client._reconnect = deaf
        await wiring.cut()
        await entered.wait()

        closing = asyncio.ensure_future(wiring.client.aclose())
        try:
            done, _ = await asyncio.wait({closing}, timeout=5)

            assert done, "the close waited on a search that would not stop"
            assert wiring.client.closed
        finally:
            let_go.set()
            await closing
            await eventually(lambda: wiring.client._reconnector is None)


@pytest.mark.parametrize("closer", ["client", "server"])
async def test_closing_a_resumable_connection_ends_it_for_the_peer_at_once(closer: str) -> None:
    async with resumable(grace=30) as wiring:
        client, server = wiring.client, wiring.server
        assert await wiring.stub.add(1) == 1
        running = asyncio.ensure_future(wiring.stub.held())
        await wiring.bench.holding.wait()

        await (client if closer == "client" else server).aclose()

        # Neither side waits out the grace period, and nobody looks for a link.
        with pytest.raises(Disconnected):
            await asyncio.wait_for(running, 5)
        await asyncio.wait_for(client.wait_closed(), 5)
        await asyncio.wait_for(server.wait_closed(), 5)
        assert wiring.bench.closed == 1
        assert wiring.attempts == 1


async def test_a_peer_that_closed_is_heard_though_a_write_to_it_failed_first() -> None:
    async with resumable(grace=30) as wiring:
        server = wiring.server
        assert await wiring.stub.add(1) == 1
        # The accepting side finds it cannot write before it reads the goodbye.
        wiring.far[-1].fail_writes()
        failing = asyncio.ensure_future(wiring.stub.add(1))
        await eventually(lambda: wiring.bench.calls == 2)

        await wiring.client.aclose()

        await asyncio.wait_for(server.wait_closed(), 5)
        assert "the peer ended the connection" in str(server.end_reason)
        with pytest.raises(Disconnected):
            await failing


async def test_a_write_that_fails_alone_loses_the_link_and_the_connection_resumes() -> None:
    async with resumable() as wiring:
        assert await wiring.stub.add(1) == 1
        wiring.far[-1].fail_writes()

        assert await asyncio.wait_for(wiring.stub.add(1), 5) == 2
        assert len(wiring.near) == 2
