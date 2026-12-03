"""Streams: sinks passed as arguments, `ITEM`, `END`, and credit."""

from __future__ import annotations

import asyncio
import gc
import time
from typing import Protocol

import pytest

from tau_wire import (
    HEADER_SIZE,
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
from tau_wire.streams import CallStreams, SinkReceiver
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
    async def stubborn(self, upto: int, out: Sink[int]) -> int: ...
    async def pair(self, sizes: list[int], left: Sink[bytes], right: Sink[bytes]) -> None: ...


SOURCE = interface(
    Source,
    methods=("count", "blobs", "fail_after", "keep", "forget", "maybe", "stubborn", "pair"),
)


class LocalSource:
    def __init__(self) -> None:
        self.kept: list[Sink[int]] = []
        self.sent = 0
        self.errors: list[BaseException] = []
        self.cancels = 0
        self.finished = asyncio.Event()

    async def stubborn(self, upto: int, out: Sink[int]) -> int:
        for value in range(upto):
            try:
                await out.put(value)
            except asyncio.CancelledError:
                self.cancels += 1
        await out.end()
        self.finished.set()
        return upto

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

    async def pair(self, sizes: list[int], left: Sink[bytes], right: Sink[bytes]) -> None:
        for index, size in enumerate(sizes):
            await (left if index % 2 == 0 else right).put(b"p" * size)
        await left.end()
        await right.end()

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
        self.puts = 0

    async def put(self, item: T) -> None:
        self.puts += 1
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


async def test_a_sink_that_fails_after_its_call_is_ended_once_and_the_rest_is_dropped() -> None:
    local = LocalSource()
    out: Collector[int] = Collector(fail_at=3)
    async with connected(served=SOURCE.serve(local), stream_window=1000) as (client, _):
        await source_of(client).keep(out)
        # Far more than the window: the producer is still given room, because
        # no call is left to stop it by.
        for value in range(500):
            await asyncio.wait_for(local.kept[0].put(value), 10)
        await local.kept[0].end()
        await out.ended.wait()
        await eventually(lambda: len(client.exports) == 0)

    assert out.items == [0, 1, 2]
    assert out.ends == ["receiver went away"]


async def test_a_sink_that_fails_stops_the_call_that_feeds_it() -> None:
    local = LocalSource()
    out: Collector[int] = Collector(fail_at=3)
    async with connected(served=SOURCE.serve(local), stream_window=1000) as (client, server):
        with pytest.raises(ConnectionError, match="receiver went away"):
            await asyncio.wait_for(source_of(client).count(100_000, out), 10)
        await eventually(lambda: not server._handlers)
        assert not client._calls

    assert out.items == [0, 1, 2]
    assert out.ends == ["receiver went away"]
    # The producer was stopped, and was not handed credit for what was dropped.
    assert out.puts == 4


async def test_a_failed_sink_grants_no_credit_while_its_call_runs() -> None:
    local = LocalSource()
    out: Collector[int] = Collector(fail_at=0)
    async with connected(served=SOURCE.serve(local), stream_window=1000, cancel_grace=0.2) as (
        client,
        _,
    ):
        credit: list[Frame] = []
        sent = client._send

        def watch(frame: Frame) -> None:
            if frame.kind is Kind.CREDIT:
                credit.append(frame)
            sent(frame)

        client._send = watch  # type: ignore[method-assign]
        call = asyncio.create_task(source_of(client).stubborn(500, out))
        await eventually(lambda: out.ends == ["receiver went away"])
        await asyncio.sleep(0.05)
        assert credit == []
        assert not local.finished.is_set()

        # The handler would not stop. Once the call is given up, the producer
        # is given room again, so it is not left waiting for credit for ever.
        with pytest.raises(ConnectionError, match="receiver went away"):
            await call
        await asyncio.wait_for(local.finished.wait(), 10)
        assert credit
        assert local.cancels >= 1

    assert out.items == []


async def test_closing_does_not_wait_for_a_sink_that_never_takes_its_item() -> None:
    local = LocalSource()
    out: Collector[int] = Collector()
    out.gate.clear()
    async with connected(served=SOURCE.serve(local), cancel_grace=0.05, close_grace=0.05) as (
        client,
        server,
    ):
        await source_of(client).keep(out)
        await local.kept[0].put(1)
        await eventually(lambda: out.puts == 1)
        before = asyncio.all_tasks()

        started = time.monotonic()
        await asyncio.wait_for(client.aclose(), 10)
        assert time.monotonic() - started < 2

        assert out.items == []
        assert out.ends == ["the stream was dropped before its end"]
        await server.wait_closed()
        assert not [task for task in asyncio.all_tasks() - before if not task.done()]
    assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("tau-wire")]


async def test_small_items_are_charged_for_their_frames() -> None:
    local = LocalSource()
    out: Collector[int] = Collector()
    out.gate.clear()
    window = 64 * 1024
    async with connected(served=SOURCE.serve(local), stream_window=window) as (client, _):
        await source_of(client).keep(out)
        feeder = asyncio.create_task(_feed(local.kept[0], 100_000))
        await asyncio.sleep(0.2)
        receiver = next(iter(client.exports._entries.values())).target
        assert isinstance(receiver, SinkReceiver)
        # A one-byte item costs its frame, so the window holds this many.
        held = len(receiver._queue) + 1
        assert held <= window // (HEADER_SIZE + 1) + 1
        assert held >= window // (HEADER_SIZE + 3) - 1
        out.gate.set()
        await asyncio.wait_for(feeder, 30)
        await out.ended.wait()

    assert len(out.items) == 100_000


async def _feed(sink: Sink[int], count: int) -> None:
    for _ in range(count):
        await sink.put(1)
    await sink.end()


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


async def test_a_call_that_streams_past_its_cap_fails_and_its_earlier_items_arrive() -> None:
    local = LocalSource()
    out: Collector[bytes] = Collector()
    async with connected(served=SOURCE.serve(local), max_stream_bytes=1000) as (client, server):
        with pytest.raises(RemoteError, match="more than its limit of 1000 bytes") as caught:
            await asyncio.wait_for(source_of(client).blobs([300, 300, 300, 300, 300], out), 10)
        assert caught.value.code == "overloaded"
        await out.ended.wait()
        await eventually(lambda: not server._handlers)

    # Each item costs its payload and a header, so three fit and the fourth does not.
    assert [len(item) for item in out.items] == [300, 300, 300]
    assert out.ends == ["the call streamed more than its limit of 1000 bytes"]


async def test_the_stream_cap_charges_each_call_and_spares_a_stream_whose_call_is_over() -> None:
    local = LocalSource()
    async with connected(served=SOURCE.serve(local), max_stream_bytes=1000) as (client, _):
        for _ in range(3):
            out: Collector[bytes] = Collector()
            await source_of(client).blobs([600], out)
            await out.ended.wait()
            assert out.ends == [None]

        # Fed after the call that passed it returned: there is no call to charge.
        kept: Collector[int] = Collector()
        await source_of(client).keep(kept)
        remote = local.kept[0]
        for value in range(200):
            await remote.put(value)
        await remote.end()
        await kept.ended.wait()
        assert kept.items == list(range(200))
        assert kept.ends == [None]


async def test_the_stream_cap_counts_all_the_sinks_of_a_call_together() -> None:
    left: Collector[bytes] = Collector()
    right: Collector[bytes] = Collector()
    async with connected(served=SOURCE.serve(LocalSource()), max_stream_bytes=1000) as (client, _):
        with pytest.raises(RemoteError, match="more than its limit of 1000 bytes"):
            await asyncio.wait_for(source_of(client).pair([300, 300, 300, 300], left, right), 10)
        await left.ended.wait()
        await right.ended.wait()

    # Neither sink alone passed 1000 bytes; the fourth item took the pair over.
    assert [len(item) for item in left.items] == [300, 300]
    assert [len(item) for item in right.items] == [300]
    assert right.ends == ["the call streamed more than its limit of 1000 bytes"]


class Carrier:
    """A call that has been sent, as far as a sink's receiver sees it."""

    done = False

    def __init__(self) -> None:
        self.failures: list[Exception] = []

    def fail(self, error: Exception) -> None:
        self.failures.append(error)
        self.done = True

    def when_done(self, callback: object) -> None:
        pass


async def test_items_that_arrive_before_their_call_is_sent_are_counted() -> None:
    async with connected(served=SOURCE.serve(LocalSource()), max_stream_bytes=1000) as (client, _):
        codec = MessageCodec(client)
        codec.call_streams = CallStreams()
        out: Collector[bytes] = Collector()
        to_wire(out, Sink[bytes], codec)
        (receiver,) = codec.receivers
        for sequence in range(4):
            receiver.on_item(Frame(Kind.ITEM, 0, sequence, encode_payload(b"e" * 300)))

        carrier = Carrier()
        receiver.carried_by(carrier)  # type: ignore[arg-type]
        assert [error.code for error in carrier.failures] == ["overloaded"]  # type: ignore[attr-defined]
        await out.ended.wait()
        assert len(out.items) == 3
        codec.undo_exports()
