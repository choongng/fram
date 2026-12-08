"""The policy proxy: one CONNECT request, checked, resolved, connected, spliced.

`PolicyProxy.handle` serves one connection from the sandbox. Before anything
is looked up, the request and its name are checked (`Policy.check_target`),
and a refusal then says why. After that, every failure (an address the policy
refuses, no such name, no answer, a timeout) gets one response,
`UNAVAILABLE`, sent when `Limits.floor_seconds` have passed since the lookup
began, so that neither the answer nor its timing tells the sandbox what the
name resolved to or whether anything answers there.

Names are resolved on threads of the proxy's own (`Resolver`), each address is
checked, and the connection is made to an address that was checked, never to
the name again. Host names from the sandbox are never logged: an event names
the allow entry that matched, or a keyed hash of the name under ``*``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import secrets
import socket
import time
from collections import deque
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from tau_egress.policy import ANY, IPAddress, Policy, Refused
from tau_egress.wire import (
    CAPPED,
    ESTABLISHED,
    RESPONSES,
    UNAVAILABLE,
    Request,
    read_request,
)

Resolve = Callable[[str, int], Awaitable[list[IPAddress]]]
Connect = Callable[[IPAddress, int], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]]
Emit = Callable[[dict[str, Any]], None]

CHUNK = 64 * 1024

SUMMARY_SECONDS = 10.0
"""How often refusals before DNS are said, counted (`Gate.refused`)."""


class Unavailable(Exception):
    """A destination that cannot be reached, for a reason the sandbox is not told."""


@dataclass(frozen=True, slots=True)
class Limits:
    """How long, and how much, a connection may take."""

    header_seconds: float = 10.0
    """To send the request's header."""
    floor_seconds: float = 8.0
    """From the lookup to any answer but success: also the most the lookup and
    the connection together may take."""
    idle_seconds: float = 300.0
    """With no byte either way, after which a connection is closed."""
    max_bytes: int | None = 4096 * 1024 * 1024
    """In and out, over all connections, in any `window_seconds`; None for no cap."""
    window_seconds: float = 3600.0


class ByteWindow:
    """Bytes counted over a sliding window, in sixtieths of it."""

    def __init__(
        self, limit: int, seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit = limit
        self.seconds = seconds
        self._clock = clock
        self._slot = seconds / 60
        self._counts: deque[tuple[int, int]] = deque()
        self._total = 0

    def _expire(self) -> int:
        slot = int(self._clock() // self._slot)
        while self._counts and self._counts[0][0] <= slot - 60:
            self._total -= self._counts.popleft()[1]
        return slot

    def add(self, count: int) -> bool:
        """Count `count` bytes; False once the window holds more than the limit."""
        slot = self._expire()
        if self._counts and self._counts[-1][0] == slot:
            self._counts[-1] = (slot, self._counts[-1][1] + count)
        else:
            self._counts.append((slot, count))
        self._total += count
        return self._total <= self.limit

    @property
    def full(self) -> bool:
        self._expire()
        return self._total >= self.limit

    @property
    def used(self) -> int:
        self._expire()
        return self._total


class Resolver:
    """Looks names up on threads of its own, so that a slow lookup holds none of the proxy's."""

    def __init__(self, workers: int = 8) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="egress-resolve")

    async def __call__(self, name: str, port: int) -> list[IPAddress]:
        # Absolute, so that no search domain of this host's is tried.
        infos = await asyncio.get_running_loop().run_in_executor(
            self._pool,
            socket.getaddrinfo,
            name + ".",
            port,
            0,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
        )
        found: list[IPAddress] = []
        for info in infos:
            address = ipaddress.ip_address(info[4][0])
            if address not in found:
                found.append(address)
        return found

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


async def connect_address(
    address: IPAddress, port: int
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Connect to `address` itself: nothing is looked up."""
    family = socket.AF_INET if address.version == 4 else socket.AF_INET6
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setblocking(False)
        await asyncio.get_running_loop().sock_connect(sock, (str(address), port))
        return await asyncio.open_connection(sock=sock, limit=CHUNK)
    except BaseException:
        sock.close()
        raise


class Capped(Exception):
    """The byte window is full."""


@dataclass(slots=True)
class Meter:
    """What one connection carried, and the window every connection counts into."""

    window: ByteWindow | None
    sent: int = 0
    received: int = 0


async def splice(
    client: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    upstream: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    meter: Meter,
    *,
    idle_seconds: float,
) -> str:
    """Copy bytes both ways until both ends are done, one fails, or nothing moves
    for `idle_seconds`. Returns how it ended: ``closed``, ``idle``, ``capped`` or
    ``reset``."""
    loop = asyncio.get_running_loop()
    last = [loop.time()]
    half_close = client[1].can_write_eof() and upstream[1].can_write_eof()

    async def pump(
        source: asyncio.StreamReader, sink: asyncio.StreamWriter, outgoing: bool
    ) -> bool:
        """Copy one way; returns whether the other end was told this one ended.
        If either end is TLS it cannot be (a TLS stream has no half-close),
        and the whole connection ends with this half of it."""
        while True:
            data = await source.read(CHUNK)
            if not data:
                if not half_close:
                    return False
                with contextlib.suppress(OSError, RuntimeError):
                    sink.write_eof()
                return True
            if meter.window is not None and not meter.window.add(len(data)):
                raise Capped
            if outgoing:
                meter.sent += len(data)
            else:
                meter.received += len(data)
            last[0] = loop.time()
            sink.write(data)
            await sink.drain()

    tasks = {
        asyncio.create_task(pump(client[0], upstream[1], True)),
        asyncio.create_task(pump(upstream[0], client[1], False)),
    }
    how = "closed"
    try:
        pending = set(tasks)
        while pending:
            wait = max(0.0, last[0] + idle_seconds - loop.time())
            done, pending = await asyncio.wait(
                pending, timeout=wait, return_when=asyncio.FIRST_COMPLETED
            )
            failed = [task.exception() for task in done if task.exception() is not None]
            if failed:
                how = "capped" if any(isinstance(e, Capped) for e in failed) else "reset"
                break
            if any(task.result() is False for task in done):
                break
            if pending and loop.time() - last[0] >= idle_seconds:
                how = "idle"
                break
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for writer in (client[1], upstream[1]):
            writer.close()
    return how


def close_quietly(writer: asyncio.StreamWriter) -> None:
    with contextlib.suppress(Exception):
        writer.close()


@dataclass(slots=True)
class Gate:
    """What every connection of one proxy shares: its limits, its byte window,
    and where its events go."""

    limits: Limits
    emit: Emit
    window: ByteWindow | None = None
    summary_seconds: float = SUMMARY_SECONDS
    _key: bytes = field(default_factory=lambda: secrets.token_bytes(16))
    _capped_at: float | None = None
    _refusals: dict[tuple[str | None, str], int] = field(default_factory=dict)
    _summary: asyncio.TimerHandle | None = None

    def __post_init__(self) -> None:
        if self.window is None and self.limits.max_bytes is not None:
            self.window = ByteWindow(self.limits.max_bytes, self.limits.window_seconds)

    def tag(self, name: str, matched: str) -> str:
        """How the log names a destination: its allow entry, never the name the
        sandbox sent, unless that entry is ``*``, when a hash keyed for this
        process stands in."""
        if matched != ANY:
            return matched
        digest = hmac.new(self._key, name.encode(), hashlib.sha256).hexdigest()[:12]
        return f"h:{digest}"

    def refused(self, kind: str, who: str | None = None) -> None:
        """Count a refusal before DNS. They are said together, as one ``refused``
        event a kind and an attempt, `summary_seconds` after the first: a
        refusal costs the sandbox nothing, and an event apiece would let it
        fill Tau's log as fast as it can ask."""
        key = (who, kind)
        self._refusals[key] = self._refusals.get(key, 0) + 1
        if self._summary is None:
            loop = asyncio.get_running_loop()
            self._summary = loop.call_later(self.summary_seconds, self.flush)

    def flush(self) -> None:
        """Say the refusals counted so far."""
        if self._summary is not None:
            self._summary.cancel()
            self._summary = None
        counts, self._refusals = self._refusals, {}
        for (who, kind), count in sorted(
            counts.items(), key=lambda item: (item[0][0] or "", item[0][1])
        ):
            self.emit({"event": "refused", "why": kind, "count": count, **_who(who)})

    def capped(self) -> bool:
        """Whether the window is full, saying so once a window."""
        if self.window is None or not self.window.full:
            return False
        self.note_capped()
        return True

    def note_capped(self) -> None:
        now = time.monotonic()
        if self._capped_at is None or now - self._capped_at >= self.limits.window_seconds:
            self._capped_at = now
            assert self.window is not None
            self.emit(
                {
                    "event": "capped",
                    "limitMb": self.window.limit // (1024 * 1024),
                    "windowMinutes": round(self.window.seconds / 60),
                }
            )


async def refuse(writer: asyncio.StreamWriter, kind: str) -> None:
    with contextlib.suppress(Exception):
        writer.write(RESPONSES[kind])
        await writer.drain()
    close_quietly(writer)


async def receive(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, prefix: bytes, gate: Gate
) -> Request | None:
    """Read and check the request's header, refusing it (and returning None) if it fails."""
    try:
        async with asyncio.timeout(gate.limits.header_seconds):
            return await read_request(reader, prefix)
    except TimeoutError:
        close_quietly(writer)
    except Refused as refused:
        gate.refused(refused.kind)
        await refuse(writer, refused.kind)
    except (OSError, asyncio.IncompleteReadError):
        close_quietly(writer)
    return None


async def unavailable_at(deadline: float, writer: asyncio.StreamWriter) -> None:
    """Send `UNAVAILABLE` at `deadline`, not before."""
    delay = deadline - asyncio.get_running_loop().time()
    if delay > 0:
        await asyncio.sleep(delay)
    await refuse(writer, UNAVAILABLE)


class PolicyProxy:
    """Serves the sandbox's connections under a `Policy`: the local mode, and the exit's."""

    def __init__(
        self,
        policy: Policy,
        gate: Gate,
        *,
        resolve: Resolve,
        connect: Connect = connect_address,
    ) -> None:
        self.policy = policy
        self.gate = gate
        self._resolve = resolve
        self._connect = connect

    async def handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        prefix: bytes = b"",
        *,
        who: str | None = None,
    ) -> None:
        """Serve one connection; `prefix` is what was read from it already, and
        `who` names, for the log, the attempt it comes from."""
        gate = self.gate
        request = await receive(reader, writer, prefix, gate)
        if request is None:
            return
        try:
            name, matched = self.policy.check_target(request.host, request.port)
        except Refused as refused:
            gate.refused(refused.kind, who)
            await refuse(writer, refused.kind)
            return
        tag = gate.tag(name, matched)
        if gate.capped():
            await refuse(writer, CAPPED)
            return
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + gate.limits.floor_seconds
        try:
            async with asyncio.timeout_at(deadline):
                address, upstream = await self._open(name, request.port)
        except (Unavailable, OSError, TimeoutError, UnicodeError, ValueError) as error:
            why = str(error) if isinstance(error, Unavailable) else type(error).__name__
            gate.emit({"event": "unavailable", "to": tag, "why": why, **_who(who)})
            await unavailable_at(deadline, writer)
            return
        meter = Meter(gate.window)
        try:
            writer.write(ESTABLISHED)
            if request.rest:
                upstream[1].write(request.rest)
                meter.sent += len(request.rest)
            how = await splice(
                (reader, writer), upstream, meter, idle_seconds=gate.limits.idle_seconds
            )
        except (OSError, ConnectionError):
            how = "reset"
        if how == "capped":
            gate.note_capped()
        gate.emit(
            {
                "event": "connection",
                "to": tag,
                "address": str(address),
                "sent": meter.sent,
                "received": meter.received,
                "seconds": round(loop.time() - started, 3),
                "ended": how,
                **_who(who),
            }
        )

    async def _open(
        self, name: str, port: int
    ) -> tuple[IPAddress, tuple[asyncio.StreamReader, asyncio.StreamWriter]]:
        try:
            addresses = await self._resolve(name, port)
        except socket.gaierror as error:
            raise Unavailable("no such name") from error
        if not addresses:
            raise Unavailable("no such name")
        for address in addresses:
            reason = self.policy.check_address(address)
            if reason is not None:
                # A name with any refused address is refused whole: it is the
                # name's owner who chose to point it there.
                raise Unavailable(f"refused address ({reason})")
        failure: Exception = Unavailable("no address")
        for address in addresses:
            try:
                return address, await self._connect(address, port)
            except OSError as error:
                failure = Unavailable(f"unreachable ({type(error).__name__})")
        raise failure


def _who(who: str | None) -> dict[str, str]:
    return {} if who is None else {"attempt": who}


__all__ = [
    "ByteWindow",
    "Connect",
    "Emit",
    "Gate",
    "Limits",
    "Meter",
    "PolicyProxy",
    "Resolve",
    "Resolver",
    "Unavailable",
    "close_quietly",
    "connect_address",
    "receive",
    "refuse",
    "splice",
    "unavailable_at",
]
