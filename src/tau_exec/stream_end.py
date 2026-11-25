"""Waiting for the end of a stream that its call's reply overtook.

A reply and the last items of a stream travel separately, so the reply can
arrive first. The caller waits for the end before it says the call is done, but
not past whatever would have stopped the call: a peer that replies and never
ends its stream must not hold the caller for good.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from typing import Protocol

STREAM_END_GRACE_SECONDS = 2.0
"""Once a stop is asked for, how long the rest of a stream has after its reply."""


class _Stop(Protocol):
    def is_set(self) -> bool: ...
    async def wait(self) -> object: ...


async def stream_end(
    ended: Sequence[asyncio.Event], stop: _Stop, grace: float = STREAM_END_GRACE_SECONDS
) -> bool:
    """Wait for the ends of streams a reply may have overtaken. Returns whether they came.

    A stream is waited for as long as its call would have been: until the
    end comes, or the connection's end ends it. Once `stop` is set, which
    would have stopped the call, the rest is given `grace` seconds, so that
    a peer that replied and never ended a stream cannot hold the caller.
    """

    async def all_ended() -> None:
        for event in ended:
            await event.wait()

    if all(event.is_set() for event in ended):
        return True
    waiting = asyncio.ensure_future(all_ended())
    stopping = asyncio.ensure_future(stop.wait())
    try:
        await asyncio.wait({waiting, stopping}, return_when=asyncio.FIRST_COMPLETED)
        if not waiting.done():
            await asyncio.wait({waiting}, timeout=grace)
        return waiting.done()
    finally:
        for task in (waiting, stopping):
            task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.gather(waiting, stopping)


__all__ = ["STREAM_END_GRACE_SECONDS", "stream_end"]
