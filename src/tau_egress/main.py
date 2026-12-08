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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tau_egress.policy import Allow, Policy
from tau_egress.pool import GuestPool
from tau_egress.proxy import Gate, Limits, PolicyProxy, Resolver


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
        return cls(allow, limits, connections)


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
    proxy = PolicyProxy(Policy(config.allow), Gate(config.limits, control.emit), resolve=resolver)
    pool = GuestPool(guest_socket, proxy.handle, max_connections=config.max_connections)
    control.emit({"event": "ready"})
    try:
        await _until_closed(control, pool.run())
    finally:
        resolver.close()
    return 0


async def _until_closed(control: Control, work: Any) -> None:
    """Run `work` until the control pipe closes."""
    task = asyncio.ensure_future(work)
    try:
        while await control.read() is not None:
            pass
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tau-egress", description="The sandbox's HTTPS egress proxy."
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    local = modes.add_parser("local", help="check and connect here")
    local.add_argument("--guest-socket", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``tau-egress``; returns the exit status."""
    args = _parse(argv)
    try:
        if args.mode == "local":
            return asyncio.run(run_local(args.guest_socket))
    except (ConfigError, json.JSONDecodeError) as error:
        Control.emit({"event": "error", "message": str(error)})
        print(f"tau-egress: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 2


__all__ = ["ConfigError", "Control", "ProxyConfig", "main"]
