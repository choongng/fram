"""The sandbox's end of its egress: a local proxy port that is a pipe to the host.

In a sandbox with egress on, the executor daemon also runs a `Forwarder`. It
listens on ``127.0.0.1``, where ``HTTPS_PROXY`` points the sandbox's programs,
and binds a Unix socket in ``/run/tau``, which the host's egress proxy
connects to ahead of need (`tau_egress.pool.GuestPool`). Each program's
connection is paired with one of the host's and the bytes copied both ways,
unread: what is allowed is decided outside the sandbox.

When every connection the host has made is in use, a program waits for one,
up to `WAIT_SECONDS`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path

_log = logging.getLogger(__name__)

WAIT_SECONDS = 60.0
CHUNK = 64 * 1024

Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]


async def _pump(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
    try:
        while data := await source.read(CHUNK):
            sink.write(data)
            await sink.drain()
        if sink.can_write_eof():
            sink.write_eof()
    except (OSError, RuntimeError):
        sink.close()


class Forwarder:
    """Pairs connections to `port` on loopback with the host's to `socket_path`."""

    def __init__(self, socket_path: Path, port: int, *, wait_seconds: float = WAIT_SECONDS) -> None:
        self.socket_path = socket_path
        self.port = port
        self.wait_seconds = wait_seconds
        self._host: asyncio.Queue[Streams] = asyncio.Queue()

    async def serve(self, ready: asyncio.Event | None = None) -> None:
        """Listen on both until cancelled."""
        # The port first: a host that can connect finds a forwarder that works.
        local = await asyncio.start_server(self._from_program, "127.0.0.1", self.port)
        with contextlib.suppress(FileNotFoundError):
            self.socket_path.unlink()
        old_mask = os.umask(0o077)
        try:
            host = await asyncio.start_unix_server(self._from_host, path=str(self.socket_path))
        except BaseException:
            local.close()
            raise
        finally:
            os.umask(old_mask)
        if ready is not None:
            ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            for server in (local, host):
                server.close()
            while not self._host.empty():
                self._host.get_nowait()[1].close()

    async def _from_host(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await self._host.put((reader, writer))

    async def _from_program(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        loop = asyncio.get_running_loop()
        give_up = loop.time() + self.wait_seconds
        while True:
            try:
                async with asyncio.timeout_at(give_up):
                    host = await self._host.get()
            except TimeoutError:
                _log.warning("no egress connection from the host within %gs", self.wait_seconds)
                writer.close()
                return
            if not host[0].at_eof():
                break
            host[1].close()
        try:
            await asyncio.gather(_pump(reader, host[1]), _pump(host[0], writer))
        finally:
            host[1].close()
            writer.close()


__all__ = ["WAIT_SECONDS", "Forwarder"]
