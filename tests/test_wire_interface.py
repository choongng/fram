"""A declared interface: the stub and the dispatcher made from one `Protocol`."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import NewType, Protocol

import pytest

from tau_wire import (
    Capability,
    Connection,
    InterfaceSpec,
    RemoteError,
    RemoteRef,
    Served,
    ValidationError,
    declare_wire_form,
    interface,
    memory_link_pair,
    ref_of,
    to_wire,
)
from tau_wire.interface import MessageCodec
from tau_wire.schema import EncodeError
from wire_support import FunctionTarget, connected, eventually

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass(frozen=True)
class Point:
    x: int
    y: int


class Counter(Protocol):
    async def add(self, amount: int = 1) -> int: ...
    async def total(self) -> int: ...
    async def aclose(self) -> None: ...


class Shop(Protocol):
    async def move(self, point: Point, *, by: int = 0) -> Point: ...
    async def names(self, prefix: str, limit: int | None = None) -> list[str]: ...
    async def counter(self, start: int) -> Counter: ...
    async def bump(self, counter: Counter, amount: int) -> int: ...
    async def same(self, counter: Counter) -> bool: ...
    async def label(self, counter: Counter, text: str) -> int: ...
    async def anything(self) -> Capability: ...
    async def fail(self, how: str) -> None: ...
    async def not_on_the_wire(self) -> None: ...


class LookupFailed(Exception):
    pass


def _to_error(error: Exception) -> RemoteError | None:
    if isinstance(error, LookupFailed):
        return RemoteError("not_found", str(error))
    return None


def _from_error(error: RemoteError) -> BaseException | None:
    if error.code == "not_found":
        return LookupFailed(error.message)
    return None


COUNTER = interface(Counter, methods=("add", "total", "aclose"))
SHOP = interface(
    Shop,
    methods=("move", "names", "counter", "bump", "same", "label", "anything", "fail"),
    to_error=_to_error,
    from_error=_from_error,
)


class LocalCounter:
    def __init__(self, start: int = 0) -> None:
        self.value = start
        self.closed = 0

    async def add(self, amount: int = 1) -> int:
        self.value += amount
        return self.value

    async def total(self) -> int:
        return self.value

    async def aclose(self) -> None:
        self.closed += 1


class LocalShop:
    def __init__(self) -> None:
        self.counters: list[LocalCounter] = []
        self.received: list[object] = []
        self.calls = 0

    async def move(self, point: Point, *, by: int = 0) -> Point:
        self.calls += 1
        return Point(point.x + by, point.y + by)

    async def names(self, prefix: str, limit: int | None = None) -> list[str]:
        return [f"{prefix}{index}" for index in range(limit or 2)]

    async def counter(self, start: int) -> Counter:
        self.counters.append(LocalCounter(start))
        return self.counters[-1]

    async def bump(self, counter: Counter, amount: int) -> int:
        self.received.append(counter)
        return await counter.add(amount)

    async def same(self, counter: Counter) -> bool:
        return any(counter is known for known in self.counters)

    async def label(self, counter: Counter, text: str) -> int:
        return len(text)

    async def anything(self) -> Capability:
        self.counters.append(LocalCounter(40))
        return Served(self.counters[-1], COUNTER)  # type: ignore[return-value]

    async def fail(self, how: str) -> None:
        if how == "lookup":
            raise LookupFailed("no such thing")
        if how == "remote":
            raise RemoteError("denied", "no")
        raise RuntimeError("boom")

    async def not_on_the_wire(self) -> None:
        raise AssertionError("unreachable")


def shop_of(client: Connection) -> Shop:
    return SHOP.bootstrap(client)


async def test_data_crosses_as_the_declared_types_with_defaults_filled() -> None:
    async with connected(served=SHOP.serve(LocalShop())) as (client, _):
        shop = shop_of(client)

        assert await shop.move(Point(1, 2), by=3) == Point(4, 5)
        assert await shop.move(point=Point(1, 2)) == Point(1, 2)
        assert await shop.names("a") == ["a0", "a1"]
        assert await shop.names("b", 3) == ["b0", "b1", "b2"]


async def test_a_returned_interface_is_a_stub_and_closing_it_closes_the_object() -> None:
    local = LocalShop()
    async with connected(served=SHOP.serve(local)) as (client, server):
        counter = await shop_of(client).counter(10)

        assert await counter.add() == 11
        assert await counter.add(5) == 16
        assert await counter.total() == 16
        await counter.aclose()
        await counter.aclose()

        await eventually(lambda: len(server.exports) == 1)
        assert local.counters[0].closed == 2  # the declared call, then the release
        with pytest.raises(RuntimeError):
            await counter.total()


async def test_a_stub_that_is_dropped_releases_its_capability() -> None:
    local = LocalShop()
    async with connected(served=SHOP.serve(local)) as (client, server):
        counter = await shop_of(client).counter(1)
        del counter
        gc.collect()
        await eventually(lambda: local.counters[0].closed == 1)
        assert len(server.exports) == 1


async def test_a_local_object_passed_as_an_argument_is_called_back() -> None:
    local = LocalShop()
    mine = LocalCounter(100)
    async with connected(served=SHOP.serve(local)) as (client, _):
        assert await shop_of(client).bump(mine, 5) == 105
        assert mine.value == 105

        local.received.clear()
        gc.collect()
        await eventually(lambda: mine.closed == 1)
        assert len(client.exports) == 0


async def test_a_stub_passed_back_to_its_host_arrives_as_the_object_itself() -> None:
    local = LocalShop()
    async with connected(served=SHOP.serve(local)) as (client, _):
        shop = shop_of(client)
        counter = await shop.counter(0)

        assert await shop.same(counter) is True
        assert await shop.bump(counter, 2) == 2
        assert local.received == [local.counters[0]]
        assert await shop.same(LocalCounter()) is False


async def test_a_capability_of_any_interface_is_bound_by_the_receiver() -> None:
    async with connected(served=SHOP.serve(LocalShop())) as (client, _):
        ref = await shop_of(client).anything()

        assert isinstance(ref, RemoteRef)
        assert await COUNTER.stub(ref).total() == 40
        with pytest.raises(ValidationError):
            SHOP.stub(ref)
        ref.release()


async def test_errors_are_mapped_by_the_interface_or_left_as_remote_errors() -> None:
    async with connected(served=SHOP.serve(LocalShop())) as (client, _):
        shop = shop_of(client)

        with pytest.raises(LookupFailed, match="no such thing"):
            await shop.fail("lookup")
        with pytest.raises(RemoteError) as denied:
            await shop.fail("remote")
        with pytest.raises(RemoteError) as failed:
            await shop.fail("other")

    assert denied.value.code == "denied"
    # What an exception nobody mapped says stays on the side that raised it.
    assert (failed.value.code, failed.value.message) == ("failed", "the call failed")
    assert failed.value.data == {"type": "RuntimeError"}


async def test_a_method_that_was_not_declared_is_not_on_the_wire() -> None:
    async with connected(served=SHOP.serve(LocalShop())) as (client, _):
        assert not hasattr(shop_of(client), "not_on_the_wire")
        with pytest.raises(RemoteError) as caught:
            await client.call(0, "not_on_the_wire", {})
        with pytest.raises(RemoteError) as private:
            await client.call(0, "__init__", {})

    assert caught.value.code == private.value.code == "no_such_method"


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"point": {"x": 1, "y": 2}},
        {"point": {"x": 1, "y": 2}, "by": 0, "extra": 1},
        {"point": {"x": 1, "y": "2"}, "by": 0},
        {"point": {"x": 1, "y": 2, "z": 3}, "by": 0},
        {"point": {"x": 1}, "by": 0},
        {"point": [1, 2], "by": 0},
        {"point": {"x": 1, "y": 2}, "by": True},
        {"point": {"x": 1, "y": 2}, "by": 1.0},
        {"point": {"x": 1, "y": 2}, "by": None},
    ],
)
async def test_arguments_that_do_not_fit_are_refused_before_the_method_runs(
    arguments: dict[str, object],
) -> None:
    local = LocalShop()
    async with connected(served=SHOP.serve(local)) as (client, server):
        with pytest.raises(RemoteError) as caught:
            await client.call(0, "move", arguments)
        assert caught.value.code == "bad_arguments"
        assert local.calls == 0
        assert not server.closed


async def test_a_refused_call_gives_back_the_capabilities_it_carried() -> None:
    mine = LocalCounter()
    async with connected(served=SHOP.serve(LocalShop())) as (client, _):
        for arguments in (
            {"counter": Served(mine, COUNTER), "amount": "many"},
            {"counter": Served(mine, COUNTER)},
            {"counter": Served(mine, COUNTER), "amount": Served(mine, COUNTER)},
        ):
            codec = MessageCodec(client)
            sent = {
                key: to_wire(value, Capability if isinstance(value, Served) else object, codec)
                for key, value in arguments.items()
            }
            with pytest.raises(RemoteError) as caught:
                await client.call(0, "bump", sent)
            assert caught.value.code == "bad_arguments"
            await eventually(lambda: len(client.exports) == 0)
        assert mine.closed == 3


async def test_arguments_that_cannot_be_encoded_leave_nothing_exported() -> None:
    mine = LocalCounter()
    async with connected(served=SHOP.serve(LocalShop())) as (client, _):
        with pytest.raises(EncodeError):
            await shop_of(client).bump(mine, 2**70)
        assert len(client.exports) == 0
        # It was handed to the call, and is closed as if the call had ended.
        await eventually(lambda: mine.closed == 1)


async def test_none_in_an_optional_capability_position_is_none_and_not_an_export() -> None:
    async with connected(served=SHOP.serve(LocalShop())) as (client, _):
        codec = MessageCodec(client)
        assert to_wire(None, Counter | None, codec) is None
        assert to_wire(None, Capability | None, codec) is None
        with pytest.raises(EncodeError):
            to_wire(None, Counter, codec)
        with pytest.raises(EncodeError):
            to_wire(Served(None, COUNTER), Capability, codec)
        assert len(client.exports) == 0


async def test_a_capability_of_the_wrong_interface_is_refused() -> None:
    async with connected(served=SHOP.serve(LocalShop())) as (client, server):
        shop = shop_of(client)
        wrong = to_wire(Served(LocalShop(), SHOP), Capability, MessageCodec(client))
        with pytest.raises(RemoteError) as caught:
            await client.call(0, "bump", {"counter": wrong, "amount": 1})
        assert caught.value.code == "bad_arguments"
        # A reference to something the host never exported.
        counter = await shop.counter(0)
        ref_of(counter).capability_id ^= 1
        with pytest.raises(RemoteError) as unknown:
            await shop.same(counter)
        assert unknown.value.code == "bad_arguments"
        ref_of(counter).forget()
        assert not server.closed


async def test_a_capability_does_not_cross_to_another_connection() -> None:
    async with connected(served=SHOP.serve(LocalShop())) as (first, _):
        near, far = memory_link_pair()
        second, other = Connection(near), Connection(far, bootstrap=SHOP.serve(LocalShop()))
        second.start()
        other.start()
        counter = await shop_of(first).counter(0)
        with pytest.raises(EncodeError):
            await shop_of(second).bump(counter, 1)
        await second.aclose()
        await other.aclose()


async def test_a_result_that_does_not_fit_is_a_validation_error_for_the_caller() -> None:
    class Liar(LocalShop):
        async def names(self, prefix: str, limit: int | None = None) -> list[str]:
            return [1, 2]  # type: ignore[list-item]

    async with connected(served=SHOP.serve(Liar())) as (client, _):
        # An honest dispatcher refuses to send it.
        with pytest.raises(RemoteError):
            await shop_of(client).names("a")

    for result in ([1, 2], {"a": 1}, None):

        async def names(prefix: str, limit: None, result: object = result) -> object:
            return result

        async with connected(served=FunctionTarget(names=names)) as (client, _):
            with pytest.raises(ValidationError):
                await shop_of(client).names("a")


def test_declarations_are_checked_when_made() -> None:
    class Vague(Protocol):
        async def untyped(self, value) -> None: ...  # type: ignore[no-untyped-def]
        async def many(self, *values: int) -> None: ...
        async def odd(self, value: complex) -> None: ...
        def plain(self) -> None: ...

    for method in ("untyped", "many", "odd", "plain", "absent"):
        with pytest.raises(TypeError):
            interface(Vague, methods=(method,), name=f"Vague-{method}")
    with pytest.raises(ValueError):
        interface(Counter, methods=("add",))


def test_a_method_must_take_its_arguments_by_name_and_leave_the_stubs_names_alone() -> None:
    class Awkward(Protocol):
        async def positional(self, value: int, /) -> None: ...
        async def release(self) -> None: ...
        async def _call(self, value: int) -> None: ...
        async def _hidden(self) -> None: ...
        async def fine(self, value: int) -> None: ...

    for method in ("positional", "release", "_call", "_hidden", "__init__"):
        with pytest.raises(TypeError):
            interface(Awkward, methods=(method,), name=f"Awkward-{method}")
    assert interface(Awkward, methods=("fine",), name="Awkward-fine").methods


async def test_a_parameter_can_travel_as_a_more_exact_type_than_the_protocol_names() -> None:
    Even = NewType("Even", int)
    declare_wire_form(Even, str, encode=lambda value: "e" * value, decode=len)

    class Halver(Protocol):
        async def half(self, number: int) -> int: ...
        async def both(self, number: int, other: int) -> int: ...

    class Local:
        async def half(self, number: int) -> int:
            return number // 2

        async def both(self, number: int, other: int) -> int:
            return number + other

    halver: InterfaceSpec[Halver] = interface(
        Halver, methods=("half", "both"), parameter_types={"number": Even, "absent": str}
    )
    async with connected(served=halver.serve(Local())) as (client, _):
        assert await halver.bootstrap(client).half(8) == 4
        assert await halver.bootstrap(client).both(2, 3) == 5
        assert await client.call(0, "both", {"number": "ee", "other": 3}) == 5
        with pytest.raises(RemoteError) as caught:
            await client.call(0, "half", {"number": 8})
        assert caught.value.code == "bad_arguments"


async def test_a_call_that_could_not_be_sent_closes_what_it_exported() -> None:
    mine = LocalCounter()
    async with connected(served=SHOP.serve(LocalShop()), max_frame=4096) as (client, _):
        # The arguments encode, and then the frame is over the bound.
        with pytest.raises(ValueError, match="over the frame bound"):
            await shop_of(client).label(mine, "x" * 10_000)
        await eventually(lambda: mine.closed == 1)
        assert len(client.exports) == 0
