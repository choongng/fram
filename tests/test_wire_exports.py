"""The export table, capability references, `RELEASE`, and teardown."""

from __future__ import annotations

import asyncio
import gc

import pytest

from tau_wire import (
    BOOTSTRAP_ID,
    Disconnected,
    ExportTable,
    Frame,
    Kind,
    ProtocolError,
    RemoteError,
    current_call,
    encode_payload,
)
from tau_wire.payload import Hosted, hosted_tag, read_capability_tag
from wire_support import FunctionTarget, connected, eventually

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def value() -> int:
    return 7


def test_ids_are_random_nonzero_and_shared_by_the_same_object() -> None:
    table = ExportTable()
    one, other = FunctionTarget(), FunctionTarget()

    first = table.add(one, "Thing", lambda: one)
    again = table.add(one, "Thing", lambda: one)
    second = table.add(other, "Thing", lambda: other)

    assert first == again != second
    assert BOOTSTRAP_ID not in (first, second)
    assert first.bit_length() > 32 or second.bit_length() > 32
    entry = table.get(first)
    assert entry is not None and entry.references == 2
    assert table.release(first, 1) is None
    assert table.release(first, 1) is one
    assert first not in table
    with pytest.raises(ValueError):
        table.add(other, "Else", lambda: other)


def test_releasing_what_is_not_held_is_a_protocol_error() -> None:
    table = ExportTable()
    target = FunctionTarget()
    table.set_bootstrap(target)
    held = table.add(target, "Thing", lambda: target)

    for capability_id, count in ((held, 2), (held, 0), (held + 1, 1), (BOOTSTRAP_ID, 1)):
        with pytest.raises(ProtocolError):
            table.release(capability_id, count)


def test_the_table_is_bounded() -> None:
    table = ExportTable(max_exports=2)
    targets = [FunctionTarget() for _ in range(3)]
    table.add(targets[0], "Thing", lambda: targets[0])
    table.add(targets[1], "Thing", lambda: targets[1])
    with pytest.raises(OverflowError):
        table.add(targets[2], "Thing", lambda: targets[2])


async def test_a_capability_passed_in_a_result_can_be_called_and_released() -> None:
    thing = FunctionTarget(value=value)

    async with connected() as (client, server):

        async def make() -> object:
            return hosted_tag(server.exports.add(thing, "Thing", lambda: thing), "Thing")

        server.exports.set_bootstrap(FunctionTarget(make=make))
        hosted = read_capability_tag(await client.call(0, "make", {}))  # type: ignore[arg-type]
        assert isinstance(hosted, Hosted) and hosted.interface == "Thing"
        ref = client.adopt(hosted)

        assert await ref.call("value", {}) == 7
        ref.release()
        ref.release()

        await eventually(lambda: thing.closed == 1)
        assert len(server.exports) == 1
        with pytest.raises(RuntimeError):
            await ref.call("value", {})
        with pytest.raises(RemoteError) as caught:
            await client.call(hosted.capability_id, "value", {})
        assert caught.value.code == "no_such_capability"


async def test_a_dropped_reference_is_released_when_collected() -> None:
    thing = FunctionTarget(value=value)

    async with connected() as (client, server):
        capability_id = server.exports.add(thing, "Thing", lambda: thing)
        ref = client.adopt(Hosted(capability_id, "Thing", None))
        assert await ref.call("value", {}) == 7

        del ref
        gc.collect()

        await eventually(lambda: thing.closed == 1)


async def test_each_appearance_is_a_reference_of_its_own() -> None:
    thing = FunctionTarget(value=value)

    async with connected() as (client, server):
        first = server.exports.add(thing, "Thing", lambda: thing)
        second = server.exports.add(thing, "Thing", lambda: thing)
        one = client.adopt(Hosted(first, "Thing", None))
        other = client.adopt(Hosted(second, "Thing", None))

        one.release()
        assert await other.call("value", {}) == 7
        assert thing.closed == 0
        other.release()
        await eventually(lambda: thing.closed == 1)


async def test_every_export_is_closed_when_the_connection_ends() -> None:
    things = [FunctionTarget() for _ in range(3)]
    bootstrap = FunctionTarget()

    async with connected(served=bootstrap) as (client, server):
        for thing in things:
            server.exports.add(thing, "Thing", lambda thing=thing: thing)
        ref = client.adopt(Hosted(next(iter(server.exports._entries)), "Thing", None))

        await client.aclose()
        await server.wait_closed()

        assert [thing.closed for thing in things] == [1, 1, 1]
        assert bootstrap.closed == 1
        assert len(server.exports) == 0
        with pytest.raises(Disconnected):
            await ref.call("value", {})
        ref.release()


async def test_a_target_that_fails_to_close_does_not_keep_the_others_open() -> None:
    class Stubborn(FunctionTarget):
        async def aclose(self) -> None:
            raise OSError("will not close")

    last = FunctionTarget()
    async with connected() as (_, server):
        stubborn = Stubborn()
        server.exports.add(stubborn, "Thing", lambda: stubborn)
        server.exports.add(last, "Thing", lambda: last)
    assert last.closed == 1


async def test_a_refused_call_gives_back_the_capabilities_it_carried() -> None:
    thing = FunctionTarget()

    async with connected(served=FunctionTarget()) as (client, server):
        capability_id = client.exports.add(thing, "Thing", lambda: thing)
        with pytest.raises(RemoteError):
            await client.call(12345, "anything", {"thing": hosted_tag(capability_id, "Thing")})
        await eventually(lambda: thing.closed == 1)
        assert not server.closed and not client.closed


async def test_a_reply_nobody_waits_for_gives_back_its_capabilities() -> None:
    thing = FunctionTarget()
    release = asyncio.Event()

    async with connected() as (client, server):

        async def make() -> object:
            call = current_call()
            assert call is not None
            # Carry on regardless, so the result crosses the caller's cancel.
            call.on_cancel(release.set, abort_after=None)
            await release.wait()
            return [hosted_tag(server.exports.add(thing, "Thing", lambda: thing), "Thing")]

        server.exports.set_bootstrap(FunctionTarget(make=make))
        waiting = asyncio.create_task(client.call(0, "make", {}))
        await eventually(lambda: bool(server._handlers))
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)

        assert waiting.cancelled()
        await eventually(lambda: thing.closed == 1)


@pytest.mark.parametrize("payload", [encode_payload(1), encode_payload("x"), encode_payload(0)])
async def test_a_bad_release_ends_the_connection(payload: bytes) -> None:
    async with connected(served=FunctionTarget()) as (client, server):
        client._send(Frame(Kind.RELEASE, 999, 0, payload))
        await server.wait_closed()
        assert isinstance(server.end_reason, ProtocolError)
