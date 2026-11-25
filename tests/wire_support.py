"""Helpers shared by the wire tests: paired connections and simple targets."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from tau_wire import Connection, InboundCall, Link, memory_link_pair, socketpair_links

LINKS = ("memory", "socketpair")


async def make_links(kind: str) -> tuple[Link, Link]:
    if kind == "memory":
        return memory_link_pair()
    return await socketpair_links()


class FunctionTarget:
    """A target made of plain functions, one per method name."""

    def __init__(self, **methods: Callable[..., Awaitable[object]]) -> None:
        self.methods = methods
        self.closed = 0
        self.calls: list[InboundCall] = []

    async def invoke(self, method: str, arguments: dict[str, object], call: InboundCall) -> object:
        self.calls.append(call)
        return await self.methods[method](**arguments)

    async def aclose(self) -> None:
        self.closed += 1


@asynccontextmanager
async def connected(
    kind: str = "memory", *, served: Any = None, **options: Any
) -> AsyncIterator[tuple[Connection, Connection]]:
    """Two started connections joined by a link; `served` is the far bootstrap."""
    near, far = await make_links(kind)
    client = Connection(near, **options)
    server = Connection(far, bootstrap=served, **options)
    client.start()
    server.start()
    try:
        yield client, server
    finally:
        await client.aclose()
        await server.aclose()
        await no_stray_tasks()


async def no_stray_tasks() -> None:
    """Assert that no task the wire started is still running on the loop."""
    await asyncio.sleep(0)
    stray = [task for task in asyncio.all_tasks() if task.get_name().startswith("tau-wire")]
    assert stray == [], f"tasks left running: {stray}"


async def eventually(condition: Callable[[], bool], *, timeout: float = 10.0) -> None:
    """Wait for a condition another task makes true."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class FaultyLink:
    """A link a test can break in the ways a real one breaks.

    `mute` makes it half open: what is written goes nowhere and nothing more
    is read, with no error on either side. `cut_after` lets that many more
    bytes be written and then closes the link in the middle of the write.
    `fail_writes` makes every write fail while reads go on. `hold_writes`
    makes each write wait, as into a full pipe, until `release_writes`.
    """

    def __init__(self, link: Link) -> None:
        self.link = link
        self.written = 0
        self.closed = False
        self._muted = False
        self._failing = False
        self._budget: int | None = None
        self._never = asyncio.Event()
        self._flowing = asyncio.Event()
        self._flowing.set()

    def hold_writes(self) -> None:
        self._flowing.clear()

    def release_writes(self) -> None:
        self._flowing.set()

    def mute(self) -> None:
        self._muted = True

    def cut_after(self, count: int) -> None:
        self._budget = count

    def fail_writes(self) -> None:
        self._failing = True

    async def read(self, limit: int) -> bytes:
        if self._muted:
            await self._never.wait()
        reading = asyncio.ensure_future(self.link.read(limit))
        waiting = asyncio.ensure_future(self._never.wait())
        try:
            await asyncio.wait({reading, waiting}, return_when=asyncio.FIRST_COMPLETED)
            if reading.done() and not self._muted:
                return reading.result()
            await self._never.wait()
            return b""
        finally:
            for task in (reading, waiting):
                task.cancel()

    async def write(self, data: bytes) -> None:
        await self._flowing.wait()
        if self._muted:
            return
        if self._failing:
            raise BrokenPipeError("the peer is not reading")
        if self._budget is not None and len(data) > self._budget:
            await self.link.write(data[: self._budget])
            self.written += self._budget
            await self.link.close()
            raise ConnectionResetError("cut in the middle of a write")
        if self._budget is not None:
            self._budget -= len(data)
        self.written += len(data)
        await self.link.write(data)

    async def close(self) -> None:
        self.closed = True
        if self._muted:
            # A half-open link gives the peer no sign, even of this.
            self._never.set()
            return
        await self.link.close()
