"""Fakes for the egress proxy's tests: names, origins, and short socket paths."""

from __future__ import annotations

import asyncio
import ipaddress
import shutil
import socket
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from tau_egress.policy import IPAddress


@contextmanager
def short_dir() -> Iterator[Path]:
    """A directory whose sockets' paths fit a Unix socket address."""
    path = Path(tempfile.mkdtemp(prefix="teg-", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]


async def pair() -> tuple[Streams, Streams]:
    a, b = socket.socketpair()
    return await asyncio.open_connection(sock=a), await asyncio.open_connection(sock=b)


class Origins:
    """Fake origin servers: each connection echoes what it is sent, upper-cased."""

    def __init__(self, refuse: set[str] | None = None) -> None:
        self.connected: list[tuple[str, int]] = []
        self.refuse = refuse or set()
        self.tasks: list[asyncio.Task[None]] = []

    async def __call__(self, address: IPAddress, port: int) -> Streams:
        self.connected.append((str(address), port))
        if str(address) in self.refuse:
            raise ConnectionRefusedError
        ours, theirs = await pair()

        async def echo() -> None:
            reader, writer = theirs
            while data := await reader.read(1024):
                writer.write(data.upper())
                await writer.drain()
            writer.close()

        self.tasks.append(asyncio.create_task(echo()))
        return ours


class Names:
    """A fake resolver over a fixed table; a name not in it does not exist."""

    def __init__(self, table: dict[str, list[str]], delay: float = 0.0) -> None:
        self.table = table
        self.delay = delay
        self.asked: list[str] = []

    async def __call__(self, name: str, port: int) -> list[IPAddress]:
        self.asked.append(name)
        await asyncio.sleep(self.delay)
        if name not in self.table:
            raise socket.gaierror(socket.EAI_NONAME, "no such name")
        return [ipaddress.ip_address(a) for a in self.table[name]]
