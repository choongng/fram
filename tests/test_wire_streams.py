"""Streams: sinks passed as arguments, `ITEM`, `END`, and credit."""

from __future__ import annotations

import asyncio
import gc
from typing import Protocol

import pytest

from tau_wire import (
    Connection,
    Disconnected,
    Frame,
    Kind,
    ProtocolError,
    RemoteError,
    Sink,
    encode_payload,
    interface,
)
from tau_wire.interface import MessageCodec
from tau_wire.schema import EncodeError, to_wire
from wire_support import connected, eventually

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Source(Protocol):
    async def count(self, upto: int, out: Sink[int]) -> int: ...
    async def blobs(self, sizes: list[int], out: Sink[bytes]) -> None: ...
    async def fail_after(self, items: int, out: Sink[int]) -> None: ...
    async def keep(self, out: Sink[int]) -> None: ...
    async def forget(self, out: Sink[int]) -> None: ...
    async def maybe(self, out: Sink[str] | None = None) -> bool: ...


SOURCE = interface(Source, methods=("count", "blobs", "fail_after", "keep", "forget", "maybe"))


class LocalSource:
    def __init__(self) -> None:
        self.kept: list[Sink[int]] = []
        self.sent = 0
        self.errors: list[BaseException] = []

    async def count(self, upto: int, out: Sink[int]) -> int:
        for value in range(upto):
            await out.put(value)
        await out.end()
        return upto

    async def blobs(self, sizes: list[int], out: Sink[bytes]) -> None:
        try:
            for index, size in enumerate(sizes):
                await out.put(bytes([index % 251]) * size)
                self.sent += 1
            await out.end()
        except BaseException as error:
            self.errors.append(error)
            raise

    async def fail_after(self, items: int, out: Sink[int]) -> None:
        for value in range(items):
            await out.put(value)
        await out.end("ran out")

    async def keep(self, out: Sink[int]) -> None:
        self.kept.append(out)

    async def forget(self, out: Sink[int]) -> None:
        await out.put(1)

    async def maybe(self, out: Sink[str] | None = None) -> bool:
        if out is None:
            return False
        await out.put("yes")
        await out.end()
        return True


class Collector[T]:
    def __init__(self, *, fail_at: int | None = None) -> None:
        self.items: list[T] = []
        self.ends: list[str | None] = []
        self.gate = asyncio.Event()
        self.gate.set()
        self.fail_at = fail_at
        self.ended = asyncio.Event()

    async def put(self, item: T) -> None:
        await self.gate.wait()
        if self.fail_at is not None and len(self.items) == self.fail_at:
            raise ConnectionError("receiver went away")
        self.items.append(item)

    async def end(self, error: str | None = None) -> None:
        self.ends.append(error)
        self.ended.set()


def source_of(client: Connection) -> Source:
    return SOURCE.bootstrap(client)


async def test_every_item_arrives_once_in_order_and_then_the_end() -> None:
    out: Collector[int] = Collector()
    async with connected("socketpair", served=SOURCE.serve(LocalSource())) as (client, _):
        assert await source_of(client).count(2000, out) == 2000
        await out.ended.wait()

        assert out.items == list(range(2000))
        assert out.ends == [None]
        await eventually(lambda: len(client.exports) == 0)


async def test_an_end_with_an_error_carries_its_message() -> None:
    out: Collector[int] = Collector()
    async with connected(served=SOURCE.serve(LocalSource())) as (client, _):
        await source_of(client).fail_after(3, out)
        await out.ended.wait()

    assert out.items == [0, 1, 2]
    assert out.ends == ["ran out"]


async def test_an_optional_sink_may_be_absent() -> None:
    out: Collector[str] = Collector()
    async with connected(served=SOURCE.serve(LocalSource())) as (client, _):
        assert await source_of(client).maybe() is False
        assert await source_of(client).maybe(out) is True
        await out.ended.wait()
    assert out.items == ["yes"]


async def test_a_slow_consumer_holds_the_producer_to_the_window() -> None:
    local = LocalSource()
    out: Collector[bytes] = Collector()
    out.gate.clear()
    async with connected(served=SOURCE.serve(local), stream_window=10_000) as (client, _):
        call = asyncio.create_task(source_of(client).blobs([1000] * 100, out))

        await asyncio.sleep(0.1)
        # No more than a window is in flight, however long the consumer takes.
        assert 1 <= local.sent <= 10
        assert not call.done()

        out.gate.set()
        await call
        await out.ended.wait()
        assert [len(item) for item in out.items] == [1000] * 100
        assert local.sent == 100


async def test_an_item_larger_than_the_window_passes_when_the_window_is_free() -> None:
    out: Collector[bytes] = Collector()
    async with connected(served=SOURCE.serve(LocalSource()), stream_window=1000) as (client, _):
        await source_of(client).blobs([10, 5000, 10, 5000, 999, 1], out)
        await out.ended.wait()
    assert [len(item) for item in out.items] == [10, 5000, 10, 5000, 999, 1]


async def test_a_local_sink_that_fails_is_ended_once_and_the_rest_is_dropped() -> None:
    local = LocalSource()
    out: Collector[int] = Collector(fail_at=3)
    async with connected(served=SOURCE.serve(local)) as (client, _):
        assert await source_of(client).count(500, out) == 500
        await out.ended.wait()
        await eventually(lambda: len(client.exports) == 0)

    assert out.items == [0, 1, 2]
    assert out.ends == ["receiver went away"]


async def test_a_sink_dropped_without_its_end_is_ended_with_an_error() -> None:
    out: Collector[int] = Collector()
    async with connected(served=SOURCE.serve(LocalSource())) as (client, _):
        await source_of(client).forget(out)
        gc.collect()
        await asyncio.wait_for(out.ended.wait(), 10)

    assert out.items == [1]
    assert out.ends == ["the stream was dropped before its end"]


async def test_a_stream_cut_by_the_end_of_the_connection_is_ended_with_an_error() -> None:
    local = LocalSource()
    out: Collector[int] = Collector()
    async with connected(served=SOURCE.serve(local)) as (client, server):
        await source_of(client).keep(out)
        await local.kept[0].put(5)
        await eventually(lambda: out.items == [5])

        await client.aclose()
        await server.wait_closed()

        assert out.ends == ["the stream was dropped before its end"]
        with pytest.raises(Disconnected):
            await local.kept[0].put(6)
        await local.kept[0].end()
        with pytest.raises(RuntimeError):
            await local.kept[0].put(7)


async def test_a_producer_waiting_for_credit_is_woken_by_the_end_of_the_connection() -> None:
    local = LocalSource()
    out: Collector[bytes] = Collector()
    out.gate.clear()
    async with connected(served=SOURCE.serve(local), stream_window=100) as (client, server):
        call = asyncio.create_task(source_of(client).blobs([90] * 50, out))
        await eventually(lambda: local.sent >= 1)

        out.gate.set()
        await server.aclose()
        with pytest.raises(Disconnected):
            await call
        assert len(local.errors) == 1
        assert out.ends == ["the stream was dropped before its end"]


async def test_a_refused_call_ends_the_sink_it_carried() -> None:
    out: Collector[int] = Collector()
    async with connected(served=SOURCE.serve(LocalSource())) as (client, _):
        sink = to_wire(out, Sink[int], MessageCodec(client))
        with pytest.raises(RemoteError) as caught:
            await client.call(0, "count", {"upto": "many", "out": sink})
        assert caught.value.code == "bad_arguments"
        await asyncio.wait_for(out.ended.wait(), 10)
        assert len(client.exports) == 0


async def test_only_a_sink_can_be_passed_where_one_is_declared() -> None:
    async with connected(served=SOURCE.serve(LocalSource())) as (client, _):
        with pytest.raises(EncodeError):
            await source_of(client).count(1, object())  # type: ignore[arg-type]
        assert len(client.exports) == 0


async def held_stream(client: Connection, local: LocalSource) -> tuple[Collector[int], int]:
    out: Collector[int] = Collector()
    await source_of(client).keep(out)
    (capability_id,) = client.exports._entries
    return out, capability_id


@pytest.mark.parametrize(
    "frames",
    [
        [(Kind.ITEM, 1, 5)],  # out of sequence
        [(Kind.ITEM, 0, "text")],  # not the declared item type
        [(Kind.ITEM, 0, 5), (Kind.ITEM, 0, 6)],  # repeated
        [(Kind.END, 3, None)],  # wrong count
        [(Kind.END, 0, "because")],  # malformed end
        [(Kind.END, 0, None), (Kind.ITEM, 0, 1)],  # after the end
        [(Kind.END, 0, None), (Kind.END, 0, None)],  # ended twice
    ],
)
async def test_a_stream_that_breaks_the_rules_ends_the_connection(
    frames: list[tuple[Kind, int, object]],
) -> None:
    local = LocalSource()
    async with connected(served=SOURCE.serve(local)) as (client, server):
        _, capability_id = await held_stream(client, local)
        for kind, sequence, body in frames:
            server._send(Frame(kind, capability_id, sequence, encode_payload(body)))
        await asyncio.wait_for(client.wait_closed(), 10)
        assert isinstance(client.end_reason, ProtocolError)


async def test_a_producer_that_overruns_its_credit_loses_the_connection() -> None:
    local = LocalSource()
    async with connected(served=SOURCE.serve(local), stream_window=64) as (client, server):
        out, capability_id = await held_stream(client, local)
        out.gate.clear()
        for sequence in range(200):
            server._send(Frame(Kind.ITEM, capability_id, sequence, encode_payload(sequence)))
        await eventually(lambda: client.closed)
        assert isinstance(client.end_reason, ProtocolError)
        assert "credit" in str(client.end_reason)
        # Closing waits for the local sink to take what had arrived in order.
        out.gate.set()
        await asyncio.wait_for(client.wait_closed(), 10)
        assert len(out.ends) == 1


async def test_stream_frames_for_something_that_is_not_a_sink_end_the_connection() -> None:
    async with connected(served=SOURCE.serve(LocalSource())) as (client, server):
        client._send(Frame(Kind.ITEM, 0, 0, encode_payload(1)))
        await asyncio.wait_for(server.wait_closed(), 10)
        assert isinstance(server.end_reason, ProtocolError)


@pytest.mark.parametrize("body", [0, -1, "x", None])
async def test_malformed_credit_ends_the_connection(body: object) -> None:
    async with connected(served=SOURCE.serve(LocalSource())) as (client, server):
        client._send(Frame(Kind.CREDIT, 77, 0, encode_payload(body)))
        await asyncio.wait_for(server.wait_closed(), 10)
        assert isinstance(server.end_reason, ProtocolError)
