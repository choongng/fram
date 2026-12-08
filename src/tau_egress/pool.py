"""Connections into the sandbox, dialled from outside it and kept waiting.

The sandbox has no network and cannot connect to a socket of the host's, so
the host connects to one the sandbox made: the forwarder in the guest binds
``/run/tau/egress``, and `GuestPool` keeps a few connections open to it. The
forwarder pairs each program's proxy connection with one of them; its first
byte makes it active, and the pool dials another to take its place, up to its
cap, beyond which the guest waits for one to end.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import stat
from collections.abc import Awaitable, Callable
from pathlib import Path

_log = logging.getLogger(__name__)

CHUNK = 64 * 1024

Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]
Handle = Callable[[asyncio.StreamReader, asyncio.StreamWriter, bytes], Awaitable[None]]


class NotASocketError(OSError):
    """The path holds something other than a socket."""


async def connect_socket(path: Path) -> Streams:
    """Connect to the Unix socket at `path`, refusing anything that is not one.

    The path is opened without following a link and checked, and the
    connection is made through that open file, so a sandbox, which can
    replace what its socket directory holds, cannot point the host anywhere
    else.
    """
    handle = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        if not stat.S_ISSOCK(os.fstat(handle).st_mode):
            raise NotASocketError(f"{path} is not a socket")
        sock.setblocking(False)
        await asyncio.get_running_loop().sock_connect(sock, f"/proc/self/fd/{handle}")
        return await asyncio.open_unix_connection(sock=sock, limit=CHUNK)
    except BaseException:
        sock.close()
        raise
    finally:
        os.close(handle)


class GuestPool:
    """Keeps `idle` connections open to the guest's socket, and serves each
    that turns active with `handle`, never more than `max_connections` at once."""

    def __init__(
        self,
        path: Path,
        handle: Handle,
        *,
        idle: int = 4,
        max_connections: int = 32,
        connect_seconds: float = 5.0,
        max_backoff: float = 5.0,
    ) -> None:
        self.path = path
        self._handle = handle
        self.idle_target = idle
        self.max_connections = max_connections
        self.connect_seconds = connect_seconds
        self.max_backoff = max_backoff
        self.idle = 0
        self.active = 0
        self._closed_backoff = 0.0
        self._not_before = 0.0
        self._changed = asyncio.Event()
        self._tasks: set[asyncio.Task[None]] = set()

    async def run(self) -> None:
        """Dial until cancelled, backing off while the guest is not listening."""
        backoff = 0.1
        try:
            while True:
                if self.idle >= self.idle_target or self.idle + self.active >= self.max_connections:
                    self._changed.clear()
                    await self._changed.wait()
                    continue
                delay = self._not_before - asyncio.get_running_loop().time()
                if delay > 0:
                    await asyncio.sleep(delay)
                    continue
                try:
                    async with asyncio.timeout(self.connect_seconds):
                        streams = await connect_socket(self.path)
                except NotASocketError as error:
                    _log.warning("%s", error)
                except (OSError, TimeoutError):
                    pass
                else:
                    backoff = 0.1
                    self.idle += 1
                    self._spawn(self._wait(*streams))
                    continue
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)
        finally:
            for task in list(self._tasks):
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)

    def _spawn(self, coroutine: Awaitable[None]) -> None:
        task = asyncio.ensure_future(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _wait(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            first = await reader.read(CHUNK)
        except OSError:
            first = b""
        self.idle -= 1
        if not first:
            # Closed before a program used it: a guest that accepts and closes
            # at once would otherwise have the pool dial it in a loop.
            self._closed_backoff = min(max(self._closed_backoff * 2, 0.1), self.max_backoff)
            self._not_before = asyncio.get_running_loop().time() + self._closed_backoff
            writer.close()
            self._changed.set()
            return
        self._closed_backoff = 0.0
        self.active += 1
        self._changed.set()
        try:
            await self._handle(reader, writer, first)
        except Exception:
            _log.exception("an egress connection failed")
        finally:
            self.active -= 1
            self._changed.set()
            with contextlib.suppress(Exception):
                writer.close()


__all__ = ["GuestPool", "NotASocketError", "connect_socket"]
