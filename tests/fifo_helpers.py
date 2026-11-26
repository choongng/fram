"""A FIFO with no writer, for tests of reads that must not wait for one."""

from __future__ import annotations

import asyncio
import errno
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path


@asynccontextmanager
async def writerless_fifo(path: Path) -> AsyncIterator[Path]:
    """Make a FIFO at `path` that nothing writes to.

    A plain open to read it waits for a writer. Should a test's read do that,
    leaving the context gives a writer to each reader stuck there in turn, so
    that the failing test ends and does not hold up the run.
    """
    os.mkfifo(path)
    try:
        yield path
    finally:
        idle = 0
        while idle < 2:
            try:
                os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
            except OSError as error:
                if error.errno != errno.ENXIO:
                    raise
                # Nobody is opening it to read, yet; look again shortly.
                idle += 1
            else:
                idle = 0
            await asyncio.sleep(0.05)
