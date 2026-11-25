"""Cancelling a call, and a caller's deadline."""

from __future__ import annotations

import asyncio
import time
from typing import Protocol

import pytest

from tau_wire import (
    CallTimeout,
    Frame,
    Kind,
    RemoteCancelled,
    begin_call,
    current_call,
    encode_payload,
    interface,
)
from wire_support import FunctionTarget, connected, eventually

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Worker(Protocol):
    async def work(self, mode: str) -> str: ...


WORKER = interface(Worker, methods=("work",))


class LocalWorker:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cleaned_up = asyncio.Event()
        self.stop = asyncio.Event()
        self.log: list[str] = []

    async def work(self, mode: str) -> str:
        call = current_call()
        assert call is not None
        if mode == "partial":
            call.on_cancel(self.stop.set, abort_after=30)
        elif mode == "ignores":
            call.on_cancel(lambda: self.log.append("asked"), abort_after=0.05)
        self.started.set()
        if mode == "quick":
            return "quick"
        try:
            if mode == "stubborn":
                try:
                    await self.stop.wait()
                except asyncio.CancelledError:
                    self.log.append("refused")
                    await asyncio.sleep(0.3)
                    return "late"
            await self.stop.wait()
            return "partial result"
        finally:
            self.cleaned_up.set()


async def test_cancelling_the_caller_stops_the_handler_before_the_caller_resumes() -> None:
    local = LocalWorker()
    async with connected("socketpair", served=WORKER.serve(local)) as (client, server):
        call = asyncio.create_task(WORKER.bootstrap(client).work("plain"))
        await local.started.wait()

        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        # The peer had stopped by the time the cancellation was seen here.
        assert local.cleaned_up.is_set()
        assert not server._handlers and not client._calls


async def test_a_handler_that_will_not_stop_holds_the_caller_only_for_the_grace() -> None:
    local = LocalWorker()
    async with connected(served=WORKER.serve(local), cancel_grace=0.05) as (client, server):
        call = asyncio.create_task(WORKER.bootstrap(client).work("stubborn"))
        await local.started.wait()

        began = time.monotonic()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        assert time.monotonic() - began < 0.25
        assert local.log == ["refused"]
        # The call is forgotten at once: a peer that never answers costs nothing.
        assert not client._calls
        # The late reply is taken and dropped; the connection is unharmed.
        await eventually(lambda: not server._handlers)
        await asyncio.sleep(0.05)
        assert not client.closed
        assert await WORKER.bootstrap(client).work("quick") == "quick"


async def test_a_deadline_cancels_the_call_and_raises_call_timeout() -> None:
    local = LocalWorker()
    async with connected(served=WORKER.serve(local)) as (client, server):
        with pytest.raises(CallTimeout):
            await client.call(0, "work", {"mode": "plain"}, timeout=0.05)

        assert local.cleaned_up.is_set()
        assert not server._handlers
        assert isinstance(CallTimeout("x"), TimeoutError)


async def test_a_call_that_beats_its_deadline_returns() -> None:
    async def quick() -> int:
        return 1

    async with connected(served=FunctionTarget(quick=quick)) as (client, _):
        assert await client.call(0, "quick", {}, timeout=30) == 1


async def test_a_reply_that_arrives_as_the_deadline_passes_is_the_result() -> None:
    async def hang() -> None:
        await asyncio.Event().wait()

    async with connected(served=FunctionTarget(hang=hang)) as (client, server):

        def reply_late() -> None:
            # The loop is held past the deadline, and the reply is there when
            # it runs again: the two are seen in one turn of the loop.
            time.sleep(0.15)
            client._on_frame(Frame(Kind.RETURN, 0, 1, encode_payload("late")))

        asyncio.get_running_loop().call_later(0.05, reply_late)
        result = await client.call(0, "hang", {}, timeout=0.1)

        assert result == "late"
        assert not client._calls
        # No `CANCEL` went: the handler is still there until the connection ends.
        await asyncio.sleep(0.05)
        assert server._handlers


async def test_a_soft_cancel_lets_the_handler_return_what_it_has() -> None:
    local = LocalWorker()
    async with connected(served=WORKER.serve(local)) as (client, _):
        call = await begin_call(WORKER.bootstrap(client), "work", "partial")
        await local.started.wait()

        call.cancel()
        call.cancel()

        assert await call.result() == "partial result"


async def test_a_soft_cancel_that_is_ignored_cancels_the_task_after_the_grace() -> None:
    local = LocalWorker()
    async with connected(served=WORKER.serve(local)) as (client, _):
        call = await begin_call(WORKER.bootstrap(client), "work", "ignores")
        await local.started.wait()

        call.cancel()

        with pytest.raises(RemoteCancelled):
            await call.result()
        assert local.log == ["asked"]
        assert local.cleaned_up.is_set()


async def test_a_cancel_that_arrives_before_the_handler_ran_still_gets_a_reply() -> None:
    ran = False

    async def never() -> None:
        nonlocal ran
        ran = True

    async with connected(served=FunctionTarget(never=never)) as (client, server):
        pending = await client.start_call(0, "never", {})
        pending.cancel()
        with pytest.raises(RemoteCancelled):
            await pending.wait()
        assert not server._handlers
        assert ran is False


async def test_a_cancel_for_a_call_that_has_replied_is_ignored() -> None:
    async def quick() -> int:
        return 1

    async with connected(served=FunctionTarget(quick=quick)) as (client, server):
        assert await client.call(0, "quick", {}) == 1
        client._send(Frame(Kind.CANCEL, 0, 1))
        client._send(Frame(Kind.CANCEL, 0, 999))
        assert await client.call(0, "quick", {}) == 1
        assert not server.closed


async def test_cancelling_a_call_that_waits_for_room_to_send_sends_nothing() -> None:
    async def quick() -> int:
        return 1

    async with connected(served=FunctionTarget(quick=quick), send_buffer=0) as (client, server):
        client._queued = 10**9  # as if the buffer were full
        call = asyncio.create_task(client.call(0, "quick", {}))
        await asyncio.sleep(0.01)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        client._queued = 0
        assert not client._calls and not server._handlers
