"""A connection: calls out and in, error replies, and how it ends."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import struct
import time

import pytest

from tau_wire import (
    PREAMBLE,
    CallRate,
    Connection,
    Disconnected,
    Frame,
    Kind,
    ProtocolError,
    RemoteCancelled,
    RemoteError,
    ValidationError,
    encode_payload,
    memory_link_pair,
    pack_frame,
)
from tau_wire.links import StreamLink
from wire_support import LINKS, FunctionTarget, connected, eventually, make_links, no_stray_tasks

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def add(a: int, b: int) -> int:
    return a + b


@pytest.mark.parametrize("kind", LINKS)
async def test_a_call_returns_the_result_of_the_far_target(kind: str) -> None:
    async with connected(kind, served=FunctionTarget(add=add)) as (client, _):
        assert await client.call(0, "add", {"a": 2, "b": 3}) == 5


@pytest.mark.parametrize("kind", LINKS)
async def test_both_sides_may_call_and_ids_are_separate_per_direction(kind: str) -> None:
    near, far = await make_links(kind)
    client = Connection(near, bootstrap=FunctionTarget(add=add))
    server = Connection(far, bootstrap=FunctionTarget(add=add))
    client.start()
    server.start()

    results = await asyncio.gather(
        client.call(0, "add", {"a": 1, "b": 1}), server.call(0, "add", {"a": 2, "b": 2})
    )

    assert results == [2, 4]
    await client.aclose()
    await server.aclose()
    await no_stray_tasks()


async def test_replies_arrive_in_any_order() -> None:
    release = asyncio.Event()

    async def slow() -> str:
        await release.wait()
        return "slow"

    async def fast() -> str:
        return "fast"

    async with connected(served=FunctionTarget(slow=slow, fast=fast)) as (client, _):
        first = asyncio.create_task(client.call(0, "slow", {}))
        assert await client.call(0, "fast", {}) == "fast"
        assert not first.done()
        release.set()
        assert await first == "slow"


async def test_a_large_payload_crosses_in_pieces() -> None:
    async def echo(data: bytes) -> bytes:
        return data

    blob = bytes(range(256)) * 4096
    async with connected("socketpair", served=FunctionTarget(echo=echo)) as (client, _):
        assert await client.call(0, "echo", {"data": blob}) == blob


async def test_error_replies_become_remote_errors(caplog: pytest.LogCaptureFixture) -> None:
    async def denied() -> None:
        raise RemoteError("denied", "not for you", {"why": "policy"})

    async def broken() -> None:
        raise KeyError("/home/someone/.secret is lost")

    async def picky() -> None:
        raise ValidationError("expected int, got str")

    target = FunctionTarget(denied=denied, broken=broken, picky=picky)
    async with connected(served=target) as (client, _):
        with pytest.raises(RemoteError) as refused:
            await client.call(0, "denied", {})
        with pytest.raises(RemoteError) as failed:
            await client.call(0, "broken", {})
        with pytest.raises(RemoteError) as bad:
            await client.call(0, "picky", {})
        with pytest.raises(RemoteError) as missing:
            await client.call(99, "anything", {})

    assert (refused.value.code, refused.value.message, refused.value.data) == (
        "denied",
        "not for you",
        {"why": "policy"},
    )
    # What an exception says stays on the side that raised it, in its log.
    assert (failed.value.code, failed.value.message, failed.value.data) == (
        "failed",
        "the call failed",
        {"type": "KeyError"},
    )
    assert "/home/someone/.secret is lost" in caplog.text
    assert (bad.value.code, bad.value.message) == ("bad_arguments", "expected int, got str")
    assert missing.value.code == "no_such_capability"


async def test_a_side_that_does_not_redact_sends_what_its_exception_said(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken() -> None:
        raise LookupError("no such row")

    near, far = await make_links("memory")
    client = Connection(near, bootstrap=FunctionTarget(broken=broken))
    server = Connection(far, bootstrap=FunctionTarget(broken=broken), redact_errors=False)
    client.start()
    server.start()
    try:
        with pytest.raises(RemoteError) as told:
            await client.call(0, "broken", {})
        # Redaction is each side's own: this one still says only the type.
        with pytest.raises(RemoteError) as untold:
            await server.call(0, "broken", {})
    finally:
        await client.aclose()
        await server.aclose()
        await no_stray_tasks()

    assert (told.value.code, told.value.message, told.value.data) == (
        "failed",
        "no such row",
        {"type": "LookupError"},
    )
    assert (untold.value.message, untold.value.data) == ("the call failed", {"type": "LookupError"})
    # Each side has the type and the text of its own in its log.
    assert caplog.text.count("LookupError: no such row") == 2


async def test_a_call_that_is_not_a_method_and_a_map_is_bad_arguments() -> None:
    async with connected(served=FunctionTarget(add=add)) as (client, server):
        for shape in (["add"], ["add", [1, 2]], [1, {}], "add", ["add", {}, 3]):
            future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
            client._calls[1000] = future
            client._send(Frame(Kind.CALL, 0, 1000, encode_payload(shape)))
            with pytest.raises(RemoteError) as caught:
                await future
            assert caught.value.code == "bad_arguments"
        assert not server.closed


async def test_more_calls_than_the_limit_are_refused_as_overloaded() -> None:
    release = asyncio.Event()

    async def hold() -> None:
        await release.wait()

    async with connected(served=FunctionTarget(hold=hold), max_inbound_calls=2) as (client, _):
        held = [asyncio.create_task(client.call(0, "hold", {})) for _ in range(2)]
        await asyncio.sleep(0.01)
        with pytest.raises(RemoteError) as caught:
            await client.call(0, "hold", {})
        release.set()
        await asyncio.gather(*held)

    assert caught.value.code == "overloaded"


@pytest.mark.parametrize("kind", LINKS)
async def test_a_call_in_flight_raises_disconnected_when_the_peer_goes(kind: str) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    target = FunctionTarget(hang=hang)
    async with connected(kind, served=target) as (client, server):
        waiting = asyncio.create_task(client.call(0, "hang", {}))
        await started.wait()

        await server.aclose()

        with pytest.raises(Disconnected):
            await waiting
        await client.wait_closed()
        assert cancelled.is_set()
        assert target.closed == 1
        assert client.closed and isinstance(client.end_reason, Disconnected)
        with pytest.raises(Disconnected):
            await client.call(0, "hang", {})


async def test_a_handler_cancelled_by_itself_is_reported_as_remote_cancelled() -> None:
    async def gives_up() -> None:
        raise asyncio.CancelledError

    async with connected(served=FunctionTarget(gives_up=gives_up)) as (client, _):
        with pytest.raises(RemoteCancelled):
            await client.call(0, "gives_up", {})


async def raw_peer(first: bytes) -> tuple[Connection, asyncio.Task[bytes]]:
    """A connection whose peer is this test, which has already sent `first`."""
    near, far = await make_links("memory")
    connection = Connection(near, bootstrap=FunctionTarget(add=add), max_frame=1024)
    connection.start()
    await far.write(first)

    async def read_all() -> bytes:
        received = b""
        while chunk := await far.read(65536):
            received += chunk
        return received

    return connection, asyncio.create_task(read_all())


@pytest.mark.parametrize(
    "hostile",
    [
        b"GET / HTTP/1.1\r\n\r\n",
        PREAMBLE[:-1] + b"\x02",
        PREAMBLE + struct.pack(">QQIBBH", 0, 1, 0, 77, 0, 0),
        PREAMBLE + struct.pack(">QQIBBH", 0, 1, 2**31, 1, 0, 0),
        PREAMBLE + struct.pack(">QQIBBH", 0, 1, 0, 1, 1, 0),
        PREAMBLE + pack_frame(Frame(Kind.CALL, 0, 1, b"\xff\xff")),
        PREAMBLE + pack_frame(Frame(Kind.CALL, 0, 1, b"\x81" * 500 + b"\x00")),
        PREAMBLE + pack_frame(Frame(Kind.RETURN, 0, 5, encode_payload(None))),
        PREAMBLE + pack_frame(Frame(Kind.RETURN, 0, 0, encode_payload(None))),
        PREAMBLE + pack_frame(Frame(Kind.CALL, 0, 0, encode_payload(["add", {"a": 1, "b": 2}]))),
        PREAMBLE + pack_frame(Frame(Kind.ERROR, 0, 5, encode_payload({"code": "failed"}))),
    ],
)
async def test_a_peer_that_breaks_the_protocol_is_cut_off(hostile: bytes) -> None:
    connection, reading = await raw_peer(hostile)

    await asyncio.wait_for(connection.wait_closed(), timeout=10)
    received = await asyncio.wait_for(reading, timeout=10)

    assert isinstance(connection.end_reason, ProtocolError)
    # Nothing but the preamble was said to it.
    assert received in (b"", PREAMBLE)
    await no_stray_tasks()


async def test_an_error_reply_must_be_well_formed() -> None:
    async def hang() -> None:
        await asyncio.Event().wait()

    for body in ({"code": "made_up", "message": ""}, {"code": "failed", "message": 5}, ["failed"]):
        async with connected(served=FunctionTarget(hang=hang)) as (client, server):
            waiting = asyncio.create_task(client.call(0, "hang", {}))
            await eventually(lambda: bool(server._handlers))
            # Answer in the target's place.
            server._send(Frame(Kind.ERROR, 0, 1, encode_payload(body)))
            with pytest.raises(Disconnected):
                await waiting
            assert isinstance(client.end_reason, ProtocolError)


async def test_a_call_too_large_for_a_frame_is_refused_before_it_is_sent() -> None:
    async with connected(served=FunctionTarget(add=add), max_frame=256) as (client, _):
        with pytest.raises(ValueError):
            await client.call(0, "add", {"a": "x" * 300, "b": 1})
        assert await client.call(0, "add", {"a": 1, "b": 1}) == 2


async def test_a_result_too_large_for_a_frame_is_an_error_reply() -> None:
    async def big() -> bytes:
        return b"x" * 300

    async with connected(served=FunctionTarget(big=big), max_frame=256) as (client, _):
        with pytest.raises(RemoteError) as caught:
            await client.call(0, "big", {})

    assert caught.value.code == "failed"


async def test_closing_twice_and_closing_before_any_call_are_harmless() -> None:
    async with connected() as (client, server):
        await client.aclose()
        await client.aclose()
        await server.wait_closed()


# -- the end of a connection --------------------------------------------------


async def test_a_call_that_arrives_once_the_end_has_begun_is_not_run() -> None:
    stopping, let_go = asyncio.Event(), asyncio.Event()
    ran: list[str] = []

    async def slow_to_stop() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopping.set()
            await let_go.wait()
            raise

    async def late() -> None:
        ran.append("late")

    target = FunctionTarget(slow_to_stop=slow_to_stop, late=late)
    async with connected(served=target) as (client, server):
        first = asyncio.create_task(client.call(0, "slow_to_stop", {}))
        await eventually(lambda: bool(server._handlers))

        server.fail(ProtocolError("made up for the test"))
        await stopping.wait()
        # The server is waiting for its handler, and its link is still up.
        second = asyncio.create_task(client.call(0, "late", {}))
        await asyncio.sleep(0.05)
        let_go.set()

        for call in (first, second):
            with pytest.raises(Disconnected):
                await call
        await server.wait_closed()

    assert ran == []
    assert target.closed == 1


async def test_closing_a_stream_link_does_not_wait_for_a_peer_that_is_not_reading() -> None:
    ours, theirs = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=ours)
    link = StreamLink(reader, writer, close_seconds=0.1)

    async def fill() -> None:
        # asyncio lets a write that was cut off by the close return quietly.
        with contextlib.suppress(OSError):
            await link.write(b"x" * (32 * 1024 * 1024))

    filling = asyncio.create_task(fill())
    await asyncio.sleep(0.05)
    assert not filling.done()

    began = time.monotonic()
    await asyncio.wait_for(link.close(), 10)
    await asyncio.wait_for(filling, 10)

    assert time.monotonic() - began < 5
    theirs.close()


async def test_closing_does_not_wait_for_a_handler_that_will_not_stop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    release = asyncio.Event()

    async def deaf() -> None:
        while not release.is_set():
            # A handler that swallows its cancellation, which none should.
            with contextlib.suppress(asyncio.CancelledError):
                await release.wait()

    near, far = await make_links("memory")
    target = FunctionTarget(deaf=deaf)
    client = Connection(near)
    server = Connection(far, bootstrap=target, close_grace=0.1)
    client.start()
    server.start()
    waiting = asyncio.create_task(client.call(0, "deaf", {}))
    await eventually(lambda: bool(server._handlers))

    with caplog.at_level(logging.WARNING, logger="tau_wire.connection"):
        await asyncio.wait_for(server.aclose(), 10)

    assert "a handler did not stop when cancelled" in caplog.text
    # The rest of the end was not held up by it.
    assert target.closed == 1
    with pytest.raises(Disconnected):
        await waiting
    await client.aclose()
    release.set()
    await eventually(lambda: not server._handlers)
    await no_stray_tasks()


async def test_a_target_that_will_not_close_does_not_keep_the_others_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Stuck(FunctionTarget):
        async def aclose(self) -> None:
            await asyncio.Event().wait()

    stuck, fine = Stuck(), FunctionTarget()
    near, far = await make_links("memory")
    client = Connection(near)
    server = Connection(far, bootstrap=stuck, close_grace=0.1)
    server.exports.add(fine, "Thing", lambda: fine)
    client.start()
    server.start()

    with caplog.at_level(logging.WARNING, logger="tau_wire.connection"):
        await asyncio.wait_for(server.aclose(), 10)

    assert fine.closed == 1
    assert "a target did not close" in caplog.text
    await client.aclose()
    await no_stray_tasks()


# -- what a peer that does not read can make this side hold --------------------


async def test_an_error_reply_waits_for_room_in_the_send_buffer() -> None:
    async def broken() -> None:
        raise RuntimeError("no")

    async with connected(served=FunctionTarget(broken=broken)) as (client, server):
        # As it is when the peer has stopped reading.
        server._queued += 10**9
        failing = asyncio.create_task(client.call(0, "broken", {}))
        await eventually(lambda: bool(server._handlers))
        await asyncio.sleep(0.05)

        assert server._handlers and not server._outbox
        assert not failing.done()

        server._queued -= 10**9
        server._outbox_changed.set()
        with pytest.raises(RemoteError):
            await failing


async def test_a_peer_that_reads_no_refusals_is_cut_off_at_a_bound() -> None:
    near, far = memory_link_pair(high_water=1024)
    connection = Connection(near, max_frame=1024, send_buffer=4096)
    connection.start()
    refused = pack_frame(Frame(Kind.CALL, 99, 1, encode_payload(["anything", {}])))
    held = 0

    async def flood() -> None:
        nonlocal held
        await far.write(PREAMBLE)
        number = 1
        while True:
            # Every call is to a capability that is not there, and is refused
            # at once. The refusals are never read.
            frame = Frame(Kind.CALL, 99, number, encode_payload(["anything", {}]))
            await far.write(pack_frame(frame))
            number += 1
            held = max(held, connection.unacknowledged_bytes)

    flooding = asyncio.create_task(flood())
    await asyncio.wait_for(connection.wait_closed(), 10)
    flooding.cancel()
    with contextlib.suppress(asyncio.CancelledError, OSError):
        await flooding

    assert isinstance(connection.end_reason, Disconnected)
    assert "not reading" in str(connection.end_reason)
    assert held <= 2 * 4096 + 1024 + len(refused) + 64
    await far.close()
    await no_stray_tasks()


async def test_calls_in_flight_are_bounded_and_the_bound_is_said_locally() -> None:
    release = asyncio.Event()

    async def hold() -> None:
        await release.wait()

    target = FunctionTarget(hold=hold)
    async with connected(served=target, max_outbound_calls=2) as (client, server):
        held = [asyncio.create_task(client.call(0, "hold", {})) for _ in range(2)]
        await eventually(lambda: len(server._handlers) == 2)

        with pytest.raises(RemoteError) as caught:
            await client.call(0, "hold", {})

        assert caught.value.code == "overloaded"
        # Nothing was sent for it.
        assert len(target.calls) == 2
        release.set()
        await asyncio.gather(*held)
        assert await client.call(0, "hold", {}) is None


async def test_calls_over_the_rate_are_refused_and_the_connection_stays_up() -> None:
    async def echo(value: int) -> int:
        return value

    served = FunctionTarget(echo=echo)
    async with connected(served=served, call_rate=CallRate(per_second=0.001, burst=3)) as (
        client,
        _,
    ):
        replies = await asyncio.gather(
            *(client.call(0, "echo", {"value": n}) for n in range(5)), return_exceptions=True
        )
        assert replies[:3] == [0, 1, 2]
        for refused in replies[3:]:
            assert isinstance(refused, RemoteError) and refused.code == "overloaded"
            assert "too quickly" in refused.message
        assert not client.closed


def test_a_call_rate_must_allow_some_calls() -> None:
    with pytest.raises(ValueError):
        CallRate(per_second=0, burst=1)
    with pytest.raises(ValueError):
        CallRate(per_second=1, burst=0)
