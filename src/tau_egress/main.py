"""``tau-egress``: the sandbox's egress proxy, as a program of its own.

Tau starts it with an empty environment, one process per sandbox container:

- ``tau-egress local --guest-socket PATH`` checks and makes each connection
  itself (`tau_egress.proxy.PolicyProxy`).
- ``tau-egress relay --guest-socket PATH --state DIR`` hands each to an exit
  over mutual TLS (`tau_egress.relay`).

Either reads its settings as one JSON line on standard input, and then keeps
reading it: the pipe is its control link to Tau, and it exits when the pipe
closes. What it has to say (each connection, a full byte window, a request
for a certificate) it writes to standard output, one JSON object a line.

On an exit host, ``tau-egress exit --config FILE`` serves relays, and
``tau-egress init-exit DIR`` makes its key and certificate; ``tau-egress
init-ca DIR`` makes the certificate authority Tau signs a relay's
certificates with.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tau_egress import certs
from tau_egress.certs import CertError, Signed
from tau_egress.policy import (
    Allow,
    IPNetwork,
    LocalRoutes,
    Policy,
    RoutesUnreadable,
    parse_deny,
)
from tau_egress.pool import GuestPool
from tau_egress.proxy import Gate, Limits, PolicyProxy, Resolver
from tau_egress.relay import (
    CertKeeper,
    Exit,
    ExitServer,
    Relay,
    parse_address,
    parse_pin,
    server_context,
)

OPENSSL = "/usr/bin/openssl"


class ConfigError(ValueError):
    """The settings given are not usable."""


def _number(config: Mapping[str, Any], key: str, default: float, *, whole: bool = False) -> float:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key} must be a number")
    if not (math.isfinite(value) and value > 0) or (whole and not float(value).is_integer()):
        raise ConfigError(f"{key} must be a positive {'whole ' if whole else ''}number")
    return value


@dataclass(frozen=True, slots=True)
class ProxyConfig:
    """What every mode is configured with."""

    allow: Allow
    limits: Limits
    max_connections: int
    deny: tuple[IPNetwork, ...] = ()

    @classmethod
    def parse(cls, config: Mapping[str, Any]) -> ProxyConfig:
        entries = config.get("allow")
        if not isinstance(entries, list) or not entries:
            raise ConfigError('allow must list what is allowed: "registries", names, or "*"')
        try:
            allow = Allow.parse(entries)
        except ValueError as error:
            raise ConfigError(str(error)) from error
        max_mb = _number(config, "maxMb", 4096, whole=True)
        limits = Limits(
            floor_seconds=_number(config, "floorSeconds", 8.0),
            idle_seconds=_number(config, "idleSeconds", 300.0),
            max_bytes=int(max_mb) * 1024 * 1024,
            window_seconds=_number(config, "windowMinutes", 60, whole=True) * 60,
        )
        connections = int(_number(config, "maxConnections", 32, whole=True))
        deny = config.get("deny", [])
        if not isinstance(deny, list):
            raise ConfigError("deny must be a list of addresses and CIDRs")
        try:
            networks = parse_deny(deny)
        except ValueError as error:
            raise ConfigError(str(error)) from error
        return cls(allow, limits, connections, networks)

    def policy(self) -> Policy:
        """The policy, its routing tables read once now: raises `ConfigError` if
        they cannot be, rather than start a proxy that would refuse everything."""
        routes = LocalRoutes()
        try:
            routes.networks()
        except RoutesUnreadable as error:
            raise ConfigError(f"this host's routing tables cannot be read: {error}") from error
        return Policy(self.allow, routes, deny=self.deny)


class Control:
    """The pipe to Tau: JSON lines in on standard input, out on standard output."""

    def __init__(self, reader: asyncio.StreamReader) -> None:
        self._reader = reader

    @classmethod
    async def open(cls) -> Control:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=1024 * 1024)
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
        return cls(reader)

    async def read(self) -> dict[str, Any] | None:
        """The next message, or None once the pipe is closed."""
        line = await self._reader.readline()
        if not line:
            return None
        message = json.loads(line)
        if not isinstance(message, dict):
            raise ConfigError("a control message must be a JSON object")
        return message

    @staticmethod
    def emit(event: Mapping[str, Any]) -> None:
        sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
        sys.stdout.flush()


async def run_local(guest_socket: Path) -> int:
    control = await Control.open()
    first = await control.read()
    if first is None:
        return 0
    config = ProxyConfig.parse(first)
    resolver = Resolver()
    gate = Gate(config.limits, control.emit)
    proxy = PolicyProxy(config.policy(), gate, resolve=resolver)
    pool = GuestPool(guest_socket, proxy.handle, max_connections=config.max_connections)
    control.emit({"event": "ready"})
    try:
        await _until_closed(control, pool.run())
    finally:
        resolver.close()
        gate.flush()
    return 0


async def _until_closed(control: Control, work: Any, answers: Answers | None = None) -> None:
    """Run `work` until the control pipe closes, handing answers to `answers`."""
    task = asyncio.ensure_future(work)
    try:
        while (message := await control.read()) is not None:
            if answers is not None:
                answers.receive(message)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if answers is not None:
            answers.close()


def _openssl(config: Mapping[str, Any]) -> str:
    openssl = config.get("openssl", OPENSSL)
    if not isinstance(openssl, str) or not Path(openssl).is_absolute():
        raise ConfigError("openssl must be an absolute path")
    return openssl


@dataclass(frozen=True, slots=True)
class RelayConfig:
    proxy: ProxyConfig
    exit: Exit
    openssl: str

    @classmethod
    def parse(cls, config: Mapping[str, Any]) -> RelayConfig:
        address, pin = config.get("exit"), config.get("pin")
        if not isinstance(address, str) or not isinstance(pin, str):
            raise ConfigError("a relay needs the exit's address and its certificate's pin")
        try:
            ip, port = parse_address(address)
            pinned = parse_pin(pin)
        except ValueError as error:
            raise ConfigError(str(error)) from error
        return cls(ProxyConfig.parse(config), Exit(ip, port, pinned), _openssl(config))


class Answers:
    """Tau's answers to the relay's requests for a certificate, by request id."""

    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit
        self._waiting: dict[int, asyncio.Future[Signed]] = {}
        self._next = 0

    async def request_cert(self, request: str) -> Signed:
        self._next += 1
        ident = self._next
        waiting: asyncio.Future[Signed] = asyncio.get_running_loop().create_future()
        self._waiting[ident] = waiting
        self._emit({"event": "csr", "id": ident, "request": request})
        try:
            async with asyncio.timeout(60):
                return await waiting
        finally:
            self._waiting.pop(ident, None)

    def receive(self, message: Mapping[str, Any]) -> None:
        waiting = self._waiting.get(message.get("id"))  # type: ignore[arg-type]
        if waiting is None or waiting.done():
            return
        pem, not_after = message.get("certificate"), message.get("notAfter")
        if isinstance(pem, str) and isinstance(not_after, int | float):
            waiting.set_result(Signed(pem, float(not_after)))
        else:
            why = message.get("refused", "no certificate")
            waiting.set_exception(CertError(f"the certificate was not signed: {str(why)[:200]}"))

    def close(self) -> None:
        for waiting in self._waiting.values():
            if not waiting.done():
                waiting.set_exception(CertError("the control pipe closed"))


async def run_relay(guest_socket: Path, state: Path) -> int:
    control = await Control.open()
    first = await control.read()
    if first is None:
        return 0
    config = RelayConfig.parse(first)
    answers = Answers(control.emit)
    keeper = CertKeeper(lambda: certs.make_request(state, config.openssl), answers.request_cert)
    gate = Gate(config.proxy.limits, control.emit)
    relay = Relay(config.exit, Policy(config.proxy.allow), gate, keeper)
    pool = GuestPool(guest_socket, relay.handle, max_connections=config.proxy.max_connections)

    async def work() -> None:
        renewing = asyncio.create_task(keeper.run(control.emit))
        control.emit({"event": "ready"})
        try:
            await pool.run()
        finally:
            renewing.cancel()

    try:
        await _until_closed(control, work(), answers)
    finally:
        gate.flush()
    return 0


EXIT_CONNECTIONS = 256
"""An exit's default for ``maxConnections``: every relay's connections together."""


@dataclass(frozen=True, slots=True)
class ExitConfig:
    proxy: ProxyConfig
    host: str
    port: int
    directory: Path

    @classmethod
    def parse(cls, config: Mapping[str, Any]) -> ExitConfig:
        listen, directory = config.get("listen"), config.get("directory")
        if not isinstance(listen, str) or not isinstance(directory, str):
            raise ConfigError("an exit needs listen (address:port) and directory")
        try:
            ip, port = parse_address(listen, any_port=True)
        except ValueError as error:
            raise ConfigError(str(error)) from error
        proxy = ProxyConfig.parse({"maxConnections": EXIT_CONNECTIONS, **config})
        return cls(proxy, str(ip), port, Path(directory))


async def run_exit(config_file: Path) -> int:
    config = ExitConfig.parse(json.loads(config_file.read_text()))
    directory = config.directory
    try:
        context = server_context(
            directory / certs.EXIT_CERT, directory / certs.EXIT_KEY, directory / certs.CA_CERT
        )
    except (OSError, ValueError) as error:
        raise ConfigError(f"the exit's certificates cannot be read: {error}") from error
    resolver = Resolver()
    gate = Gate(config.proxy.limits, Control.emit)
    proxy = PolicyProxy(config.proxy.policy(), gate, resolve=resolver)
    server = await ExitServer(proxy, context, max_connections=config.proxy.max_connections).serve(
        config.host, config.port
    )
    port = server.sockets[0].getsockname()[1]
    Control.emit({"event": "listening", "port": port})
    try:
        async with server:
            await server.serve_forever()
    finally:
        resolver.close()
        gate.flush()
    return 0


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tau-egress", description="The sandbox's HTTPS egress proxy."
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    local = modes.add_parser("local", help="check and connect here")
    local.add_argument("--guest-socket", type=Path, required=True)
    relay = modes.add_parser("relay", help="hand each connection to an exit")
    relay.add_argument("--guest-socket", type=Path, required=True)
    relay.add_argument("--state", type=Path, required=True, help="a private directory for keys")
    exit = modes.add_parser("exit", help="serve relays")
    exit.add_argument("--config", type=Path, required=True)
    for name, what in (("init-ca", "the authority for relays"), ("init-exit", "an exit's key")):
        made = modes.add_parser(name, help=f"make {what} in DIR")
        made.add_argument("directory", type=Path)
        made.add_argument("--openssl", default=OPENSSL)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``tau-egress``; returns the exit status."""
    args = _parse(argv)
    try:
        if args.mode == "local":
            return asyncio.run(run_local(args.guest_socket))
        if args.mode == "relay":
            return asyncio.run(run_relay(args.guest_socket, args.state))
        if args.mode == "exit":
            return asyncio.run(run_exit(args.config))
        if args.mode == "init-ca":
            print(certs.init_ca(args.directory, args.openssl))
            return 0
        if args.mode == "init-exit":
            print(certs.init_exit(args.directory, args.openssl))
            return 0
    except (ConfigError, CertError, OSError, json.JSONDecodeError) as error:
        Control.emit({"event": "error", "message": str(error)})
        print(f"tau-egress: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 2


__all__ = ["Answers", "ConfigError", "Control", "ExitConfig", "ProxyConfig", "RelayConfig", "main"]
