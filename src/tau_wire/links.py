"""Links: the reliable, ordered byte streams a connection runs over.

A `Link` is three coroutines. `StreamLink` wraps an asyncio stream, which
covers a Unix socket and a socketpair; `memory_link_pair` is a duplex inside
one process, for tests and for peers that share one.

`FramedLink` is a link with the preamble exchanged and a frame decoder on its
read side. It is what a connection reads frames from.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections import deque
from typing import Protocol

from tau_wire.frames import DEFAULT_MAX_FRAME, PREAMBLE, Frame, FrameDecoder, check_preamble

READ_SIZE = 64 * 1024
CLOSE_SECONDS = 2.0
"""How long closing a stream waits for what is written to be taken."""


class Link(Protocol):
    """A reliable, ordered byte stream in both directions."""

    async def read(self, limit: int) -> bytes:
        """Return up to `limit` bytes, or ``b""`` when the peer has closed."""
        ...

    async def write(self, data: bytes) -> None:
        """Send `data`, returning when the link has taken it."""
        ...

    async def close(self) -> None:
        """Close both directions. Closing again does nothing."""
        ...


class StreamLink:
    """A link over an asyncio stream pair."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        close_seconds: float = CLOSE_SECONDS,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._close_seconds = close_seconds

    async def read(self, limit: int) -> bytes:
        return await self._reader.read(limit)

    async def write(self, data: bytes) -> None:
        self._writer.write(data)
        await self._writer.drain()

    async def close(self) -> None:
        """Close the stream, giving up on what a peer that is not reading has not taken."""
        writer = self._writer
        if writer.is_closing():
            return
        writer.close()
        # A transport closes once its buffer is written, which a peer that
        # has stopped reading never lets happen. Waited for through a task,
        # because giving up on `wait_closed` itself would cancel the stream's
        # own record of having closed.
        closed = asyncio.ensure_future(writer.wait_closed())
        try:
            done, _ = await asyncio.wait({closed}, timeout=self._close_seconds)
            if not done:
                writer.transport.abort()
                await asyncio.wait({closed}, timeout=self._close_seconds)
        finally:
            if not closed.done():
                closed.cancel()
            elif not closed.cancelled():
                # How the stream ended is not news to whoever is closing it.
                closed.exception()


async def socket_link(sock: socket.socket) -> StreamLink:
    """Wrap a connected stream socket, which the link then owns."""
    reader, writer = await asyncio.open_connection(sock=sock)
    return StreamLink(reader, writer)


async def socketpair_links() -> tuple[StreamLink, StreamLink]:
    """Two links joined by a socketpair."""
    ours, theirs = socket.socketpair()
    return await socket_link(ours), await socket_link(theirs)


async def open_unix_link(path: str) -> StreamLink:
    """Connect to a Unix socket."""
    reader, writer = await asyncio.open_unix_connection(path)
    return StreamLink(reader, writer)


class _Pipe:
    """One direction of a memory link."""

    def __init__(self, high_water: int) -> None:
        self.chunks: deque[bytes] = deque()
        self.size = 0
        self.high_water = high_water
        self.closed = False
        self.changed = asyncio.Event()

    def close(self) -> None:
        self.closed = True
        self.changed.set()


class MemoryLink:
    """One end of an in-process duplex. Make a pair with `memory_link_pair`."""

    def __init__(self, incoming: _Pipe, outgoing: _Pipe) -> None:
        self._incoming = incoming
        self._outgoing = outgoing

    async def read(self, limit: int) -> bytes:
        pipe = self._incoming
        while not pipe.chunks:
            if pipe.closed:
                return b""
            pipe.changed.clear()
            await pipe.changed.wait()
        chunk = pipe.chunks.popleft()
        if len(chunk) > limit:
            pipe.chunks.appendleft(chunk[limit:])
            chunk = chunk[:limit]
        pipe.size -= len(chunk)
        pipe.changed.set()
        return chunk

    async def write(self, data: bytes) -> None:
        pipe = self._outgoing
        if pipe.closed:
            raise ConnectionResetError("the link is closed")
        pipe.chunks.append(bytes(data))
        pipe.size += len(data)
        pipe.changed.set()
        while pipe.size > pipe.high_water and not pipe.closed:
            pipe.changed.clear()
            await pipe.changed.wait()

    async def close(self) -> None:
        self._incoming.close()
        self._outgoing.close()


def memory_link_pair(*, high_water: int = READ_SIZE) -> tuple[MemoryLink, MemoryLink]:
    """Two links joined in memory. A writer waits once `high_water` bytes are unread."""
    one, other = _Pipe(high_water), _Pipe(high_water)
    return MemoryLink(one, other), MemoryLink(other, one)


class LinkLost(Exception):
    """A link ended or failed. The connection decides what that means."""


class FramedLink:
    """A link past its preamble, read as frames."""

    def __init__(self, link: Link, *, max_frame: int = DEFAULT_MAX_FRAME) -> None:
        self.link = link
        self.decoder = FrameDecoder(max_frame=max_frame)
        self._frames: deque[Frame] = deque()

    async def open(self) -> None:
        """Write the preamble and check the peer's.

        Raises `ProtocolError` for a peer that opens with anything else, and
        `LinkLost` for one that closes first.
        """
        await self.write(PREAMBLE)
        received = b""
        while len(received) < len(PREAMBLE):
            received += await self._read(len(PREAMBLE) - len(received))
        check_preamble(received)

    async def read_frame(self) -> Frame:
        """Return the next frame. Raises `ProtocolError` or `LinkLost`."""
        while not self._frames:
            self._frames.extend(self.decoder.feed(await self._read(READ_SIZE)))
        return self._frames.popleft()

    async def write(self, data: bytes) -> None:
        try:
            await self.link.write(data)
        except OSError as error:
            raise LinkLost(str(error)) from None

    async def close(self) -> None:
        with contextlib.suppress(OSError):
            await self.link.close()

    async def _read(self, limit: int) -> bytes:
        try:
            data = await self.link.read(limit)
        except OSError as error:
            raise LinkLost(str(error)) from None
        if not data:
            raise LinkLost("the peer closed the link")
        return data


__all__ = [
    "FramedLink",
    "Link",
    "LinkLost",
    "MemoryLink",
    "StreamLink",
    "memory_link_pair",
    "open_unix_link",
    "socket_link",
    "socketpair_links",
]
