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
