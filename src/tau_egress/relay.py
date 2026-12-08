"""The relay, which hands the sandbox's connections to an exit, and the exit.

`Relay` runs where Tau does. It checks a request before DNS as the local proxy
does, then opens a TLS connection to the exit, by the address it was given
and nothing else, sends the request on unchanged and copies bytes both ways.
It never resolves a name, and never connects anywhere but the exit: when the
exit cannot be reached, or the relay has no valid certificate, the sandbox is
told `UNAVAILABLE`, at the floor delay, and nothing else is tried.

The exit's certificate is pinned by its fingerprint. The relay's own is
short-lived, signed by Tau's authority for one attempt, and `CertKeeper`
renews it at half its life, with jitter; connections already open keep the
certificate they were made with, and new ones use the new one. When it cannot
be renewed it expires, and every new connection is refused until it is.

`ExitServer` accepts relays whose certificate that authority signed and that
has not expired, and serves each connection with the same `PolicyProxy` as
the local mode, so that its answers are the same bytes.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import logging
import random
import socket
import ssl
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tau_egress.certs import CertError, Signed, fingerprint
from tau_egress.policy import IPAddress, Policy, Refused
from tau_egress.proxy import (
    Gate,
    Meter,
    PolicyProxy,
    Unavailable,
    refuse,
    splice,
    unavailable_at,
)
from tau_egress.proxy import receive as receive_request
from tau_egress.wire import CAPPED

_log = logging.getLogger(__name__)


def parse_address(text: str, *, any_port: bool = False) -> tuple[IPAddress, int]:
    """An exit's ``address:port``, the address a literal, never a name to look up.

    With `any_port`, port 0 is allowed: an exit listening wherever it is given."""
    host, colon, port = text.rpartition(":")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not colon or not port.isdigit() or not (0 if any_port else 1) <= int(port) < 65536:
        raise ValueError(f"{text!r} is not an address and port")
    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise ValueError(
            f"the exit {text!r} must be an IP address: a relay looks nothing up"
        ) from error
    return address, int(port)


def parse_pin(text: str) -> str:
    digest = text.removeprefix("sha256:").lower()
    if not text.startswith("sha256:") or len(digest) != 64 or not _is_hex(digest):
        raise ValueError("the exit's pin must be sha256: and 64 hex digits")
    return "sha256:" + digest


def _is_hex(text: str) -> bool:
    return all(c in "0123456789abcdef" for c in text)


def client_context(cert: Path, key: Path) -> ssl.SSLContext:
    """A relay's TLS context: its certificate, and no check of the exit's but the pin."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.load_cert_chain(cert, key)
    return context


def server_context(cert: Path, key: Path, ca: Path) -> ssl.SSLContext:
    """The exit's TLS context: relays with a certificate `ca` signed, and no others."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(cert, key)
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cafile=ca)
    return context


RequestCert = Callable[[str], Awaitable[Signed]]
"""Asks Tau to sign a request (PEM) for this relay's attempt."""
MakeRequest = Callable[[], tuple[Path, str]]
"""Makes a fresh key, returning its path and a signing request for it."""


class CertKeeper:
    """The relay's current certificate, renewed at half its life."""

    def __init__(
        self,
        make_request: MakeRequest,
        request_cert: RequestCert,
        *,
        clock: Callable[[], float] = time.time,
        jitter: Callable[[float, float], float] = random.uniform,
        retry_seconds: float = 30.0,
    ) -> None:
        self._make_request = make_request
        self._request_cert = request_cert
        self._clock = clock
        self._jitter = jitter
        self.retry_seconds = retry_seconds
        self._context: ssl.SSLContext | None = None
        self.not_after = 0.0
        self._issued = 0.0
        self.renewals = 0

    def context(self) -> ssl.SSLContext | None:
        """The context to make a new connection with, or None once the certificate expired."""
        if self._context is None or self._clock() >= self.not_after:
            return None
        return self._context

    async def renew(self) -> None:
        """Get a new certificate now; raises `CertError` if Tau will not sign one."""
        key, request = await asyncio.to_thread(self._make_request)
        try:
            signed = await self._request_cert(request)
            cert = key.with_name(key.name.replace("key-", "cert-"))
            cert.write_text(signed.pem)
            try:
                context = await asyncio.to_thread(client_context, cert, key)
            finally:
                cert.unlink(missing_ok=True)
        except (OSError, ssl.SSLError) as error:
            raise CertError(f"the new certificate cannot be used: {error}") from error
        finally:
            # Loaded, the key lives in memory alone.
            key.unlink(missing_ok=True)
        self._context, self.not_after = context, signed.not_after
        self._issued = self._clock()
        self.renewals += 1

    def next_renewal(self) -> float:
        """When to renew: half the certificate's life, give or take a tenth of it."""
        life = max(0.0, self.not_after - self._issued)
        return self._issued + life / 2 + self._jitter(-life / 10, life / 10)

    async def run(self, emit: Callable[[dict[str, Any]], None]) -> None:
        """Keep the certificate fresh until cancelled."""
        while True:
            try:
                await self.renew()
            except (CertError, OSError, TimeoutError) as error:
                emit({"event": "certificate", "renewed": False, "why": str(error)[:200]})
                await asyncio.sleep(self.retry_seconds)
                continue
            emit({"event": "certificate", "renewed": True, "notAfter": self.not_after})
            await asyncio.sleep(max(0.0, self.next_renewal() - self._clock()))


@dataclass(frozen=True, slots=True)
class Exit:
    address: IPAddress
    port: int
    pin: str


async def dial_exit(
    exit: Exit, context: ssl.SSLContext
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Connect to the exit by its address, and check its certificate's pin."""
    family = socket.AF_INET if exit.address.version == 4 else socket.AF_INET6
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setblocking(False)
        await asyncio.get_running_loop().sock_connect(sock, (str(exit.address), exit.port))
        reader, writer = await asyncio.open_connection(
            sock=sock, ssl=context, server_hostname="", ssl_handshake_timeout=10
        )
    except BaseException:
        sock.close()
        raise
    tls = writer.get_extra_info("ssl_object")
    der = tls.getpeercert(binary_form=True) if tls is not None else None
    if der is None or not hmac.compare_digest(fingerprint(der), exit.pin):
        writer.close()
        raise Unavailable("the exit's certificate is not the one pinned")
    return reader, writer


class Relay:
    """Serves the sandbox's connections through an exit."""

    def __init__(
        self,
        exit: Exit,
        policy: Policy,
        gate: Gate,
        keeper: CertKeeper,
        *,
        dial: Callable[
            [Exit, ssl.SSLContext], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]
        ] = dial_exit,
    ) -> None:
        self.exit = exit
        self.policy = policy
        self.gate = gate
        self.keeper = keeper
        self._dial = dial

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, prefix: bytes = b""
    ) -> None:
        gate = self.gate
        request = await receive_request(reader, writer, prefix, gate)
        if request is None:
            return
        try:
            name, matched = self.policy.check_target(request.host, request.port)
        except Refused as refused:
            gate.refused(refused.kind)
            await refuse(writer, refused.kind)
            return
        tag = gate.tag(name, matched)
        if gate.capped():
            await refuse(writer, CAPPED)
            return
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + gate.limits.floor_seconds
        context = self.keeper.context()
        try:
            if context is None:
                raise Unavailable("no valid certificate")
            async with asyncio.timeout_at(deadline):
                upstream = await self._dial(self.exit, context)
        except (Unavailable, OSError, TimeoutError, ssl.SSLError) as error:
            why = str(error) if isinstance(error, Unavailable) else type(error).__name__
            gate.emit({"event": "unavailable", "to": tag, "why": f"exit: {why}"})
            await unavailable_at(deadline, writer)
            return
        meter = Meter(gate.window)
        try:
            upstream[1].write(request.raw + request.rest)
            meter.sent += len(request.raw) + len(request.rest)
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
                "via": "exit",
                "sent": meter.sent,
                "received": meter.received,
                "seconds": round(loop.time() - started, 3),
                "ended": how,
            }
        )


class ExitServer:
    """The exit: TLS from relays of one authority, each connection a `PolicyProxy`'s.

    At most `max_connections` are open at once, and at most `max_handshakes`
    of those not yet past their handshake, which must end within
    `handshake_seconds`: one beyond either is closed as it arrives, so that
    whoever can reach the exit's port cannot hold its sockets open.
    """

    def __init__(
        self,
        proxy: PolicyProxy,
        context: ssl.SSLContext,
        *,
        max_connections: int = 256,
        max_handshakes: int = 64,
        handshake_seconds: float = 10.0,
    ) -> None:
        self.proxy = proxy
        self.context = context
        self.max_connections = max_connections
        self.max_handshakes = max_handshakes
        self.handshake_seconds = handshake_seconds
        self.open = 0
        self.handshaking = 0

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.open >= self.max_connections or self.handshaking >= self.max_handshakes:
            writer.close()
            return
        self.open += 1
        try:
            self.handshaking += 1
            try:
                async with asyncio.timeout(self.handshake_seconds):
                    await writer.start_tls(self.context)
            except (OSError, ssl.SSLError, TimeoutError):
                return
            finally:
                self.handshaking -= 1
            tls = writer.get_extra_info("ssl_object")
            peer = tls.getpeercert() if tls is not None else None
            if not peer:
                return
            await self.serve_peer(reader, writer, peer)
        finally:
            self.open -= 1
            with contextlib.suppress(Exception):
                writer.close()

    async def serve_peer(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, peer: dict[str, Any]
    ) -> None:
        """Serve a relay past its handshake, `peer` its certificate."""
        await self.proxy.handle(reader, writer, who=_common_name(peer))

    async def serve(self, host: str, port: int) -> asyncio.Server:
        return await asyncio.start_server(self.handle, host, port)


def _common_name(peer: dict[str, Any]) -> str:
    for rdn in peer.get("subject", ()):
        for key, value in rdn:
            if key == "commonName":
                return str(value)[:80]
    return "?"


__all__ = [
    "CertKeeper",
    "Exit",
    "ExitServer",
    "Relay",
    "client_context",
    "dial_exit",
    "parse_address",
    "parse_pin",
    "server_context",
]
