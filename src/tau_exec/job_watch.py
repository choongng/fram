"""The running half of `Workspace.watch_jobs`: a source of changes fed to a sink.

An implementation says how it learns of a change, as an async iterator of
`JobInfo`. `JobWatch` does the rest: it delivers each one, ends the sink exactly
once, and is the `Process` the caller stops the watch with.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from time import monotonic

from tau_exec.workspace import ExecStatus, JobInfo, KillHow, Sink


class JobWatch:
    """A watch on a job registry, as a `Process`.

    It ends when it is killed, when the wait for it is cancelled, when its
    source runs out or fails, or when the sink refuses an item. `wait` then
    says which: `killed` for the first two, an exit code of 1 for a failure.
    """

    def __init__(
        self,
        changes: AsyncIterator[JobInfo],
        events: Sink[JobInfo],
        *,
        on_done: Callable[[JobWatch], object],
    ) -> None:
        self._changes = changes
        self._events = events
        self._on_done = on_done
        self._started = monotonic()
        self._stop = asyncio.Event()
        self._task = asyncio.ensure_future(self._run())

    async def wait(self) -> ExecStatus:
        try:
            return await asyncio.shield(self._task)
        except asyncio.CancelledError:
            if not self._task.done():
                await self.kill()
            raise

    async def kill(self, *, how: KillHow = "kill") -> None:
        """Stop the watch. Nothing is put in the sink after this returns."""
        del how  # There is no process to signal, so one way of stopping.
        self._stop.set()
        with suppress(asyncio.CancelledError):
            await asyncio.shield(self._task)

    async def _run(self) -> ExecStatus:
        # The delivery is a task of its own, so that stopping the watch cancels
        # that and not this, which still has the sink to end.
        pump = asyncio.ensure_future(self._pump())
        stop = asyncio.ensure_future(self._stop.wait())
        try:
            await asyncio.wait({pump, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            killed = not pump.done()
            for task in (pump, stop):
                task.cancel()
            await asyncio.gather(pump, stop, return_exceptions=True)
            self._on_done(self)
        failure = None if pump.cancelled() else pump.exception()
        error = None if failure is None else str(failure) or type(failure).__name__
        with suppress(Exception):
            await self._events.end(error)
        return ExecStatus(
            exit_code=None if killed else int(error is not None),
            timed_out=False,
            killed=killed,
            duration_seconds=monotonic() - self._started,
        )

    async def _pump(self) -> None:
        async for info in self._changes:
            await self._events.put(info)
