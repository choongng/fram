"""A connection: calls out and in, error replies, and how it ends."""

from __future__ import annotations

import asyncio
import struct

import pytest

from tau_wire import (
    PREAMBLE,
    Connection,
    Disconnected,
    Frame,
    Kind,
    ProtocolError,
    RemoteCancelled,
    RemoteError,
    ValidationError,
    encode_payload,
    pack_frame,
)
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


async def test_error_replies_become_remote_errors() -> None:
    async def denied() -> None:
        raise RemoteError("denied", "not for you", {"why": "policy"})

    async def broken() -> None:
        raise KeyError("lost")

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
    assert (failed.value.code, failed.value.data) == ("failed", {"type": "KeyError"})
    assert (bad.value.code, bad.value.message) == ("bad_arguments", "expected int, got str")
    assert missing.value.code == "no_such_capability"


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
