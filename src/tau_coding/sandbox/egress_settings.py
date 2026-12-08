"""The ``sandbox.egress`` setting: whether, and how, the sandbox reaches the network.

Off by default: the sandbox has no network at all. ``local`` lets its HTTPS
out through a proxy on this machine, to the names allowed; ``exit`` hands
each connection to an exit elsewhere, so that the destination sees the
exit's address and not this one's. See ``dev-notes/design/sandbox-egress.md``.

It is read from the Tau home's settings and nowhere else: a project cannot
open its own sandbox to the network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from tau_egress.policy import Allow, parse_deny
from tau_egress.relay import parse_address, parse_pin

EgressMode = Literal["off", "local", "exit"]
MODES: tuple[EgressMode, ...] = ("off", "local", "exit")


@dataclass(frozen=True, slots=True)
class EgressSettings:
    mode: EgressMode = "off"
    allow: tuple[str, ...] = ()
    """What may be reached: ``registries``, names, ``*.`` and a domain, or ``*``."""
    deny: tuple[str, ...] = ()
    """Addresses and CIDRs refused besides this machine's own networks: what its
    routes do not show, such as the router's public address."""
    exit: str = ""
    """The exit's address and port, ``exit`` mode: an IP address, never a name."""
    pin: str = ""
    """The SHA-256 fingerprint of the exit's certificate, ``sha256:`` and hex."""
    cert_hours: float = 12.0
    """How long a relay's certificate lasts; it is renewed at half that."""
    untrusted: bool = False
    """The sandbox runs code no one vouches for: ``local`` mode is refused,
    since it would show that code this machine's address."""
    idle_seconds: float = 300.0
    max_mb: int = 4096
    window_minutes: int = 60
    """``max_mb`` may be carried in any window of this many minutes."""
    max_connections: int = 32

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("the sandbox's egress mode must be off, local or exit")
        if not isinstance(self.untrusted, bool):
            raise ValueError("the sandbox's egress untrusted must be true or false")
        for name in ("max_mb", "window_minutes", "max_connections"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"the sandbox's egress {name} must be a positive whole number")
        for name in ("cert_hours", "idle_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"the sandbox's egress {name} must be a positive number")
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"the sandbox's egress {name} must be a positive number")
        if not 0.25 <= self.cert_hours <= 24 * 7:
            raise ValueError("the sandbox's egress cert_hours must be from 0.25 to 168")
        if not isinstance(self.allow, tuple) or not all(isinstance(a, str) for a in self.allow):
            raise ValueError("the sandbox's egress allow must be a list of strings")
        if not isinstance(self.deny, tuple) or not all(isinstance(d, str) for d in self.deny):
            raise ValueError("the sandbox's egress deny must be a list of strings")
        try:
            parse_deny(self.deny)
        except ValueError as error:
            raise ValueError(f"the sandbox's egress deny: {error}") from error
        if self.mode == "off":
            return
        if not self.allow:
            raise ValueError(
                'the sandbox\'s egress allow must list what may be reached: "registries", '
                'names, or "*"'
            )
        try:
            Allow.parse(self.allow)
        except ValueError as error:
            raise ValueError(f"the sandbox's egress allow: {error}") from error
        if self.mode == "local" and self.untrusted:
            raise ValueError(
                "the sandbox's egress mode cannot be local when untrusted is set: local "
                "egress shows the sandbox this machine's address; use exit, or off"
            )
        if self.mode == "exit":
            try:
                parse_address(self.exit)
                parse_pin(self.pin)
            except ValueError as error:
                raise ValueError(f"the sandbox's egress exit: {error}") from error

    @property
    def on(self) -> bool:
        return self.mode != "off"

    def proxy_config(self, *, openssl: str | None = None) -> dict[str, Any]:
        """The first line `tau-egress` is sent: its settings."""
        config: dict[str, Any] = {
            "allow": list(self.allow),
            "idleSeconds": self.idle_seconds,
            "maxMb": self.max_mb,
            "windowMinutes": self.window_minutes,
            "maxConnections": self.max_connections,
        }
        if self.deny:
            config["deny"] = list(self.deny)
        if self.mode == "exit":
            config.update(exit=self.exit, pin=self.pin)
            if openssl is not None:
                config["openssl"] = openssl
        return config


EGRESS_KEYS = {
    "mode": "mode",
    "allow": "allow",
    "deny": "deny",
    "exit": "exit",
    "pin": "pin",
    "certHours": "cert_hours",
    "untrusted": "untrusted",
    "idleSeconds": "idle_seconds",
    "maxMb": "max_mb",
    "windowMinutes": "window_minutes",
    "maxConnections": "max_connections",
}
"""The ``sandbox.egress`` setting's keys, and the `EgressSettings` fields they set."""


def egress_settings_from_json(data: Any) -> EgressSettings:
    """Parse ``sandbox.egress``; raises ValueError naming the key at fault."""
    if not isinstance(data, dict):
        raise ValueError("sandbox.egress must be a JSON object")
    unknown = sorted(set(data) - set(EGRESS_KEYS))
    if unknown:
        raise ValueError(f"sandbox.egress.{unknown[0]} is not a setting")
    values: dict[str, Any] = {}
    for key, name in EGRESS_KEYS.items():
        if key not in data:
            continue
        value = data[key]
        if key in ("allow", "deny"):
            if not isinstance(value, list):
                raise ValueError(f"sandbox.egress.{key} must be a list of strings")
            value = tuple(value)
        if key in ("exit", "pin") and not isinstance(value, str):
            raise ValueError(f"sandbox.egress.{key} must be a string")
        values[name] = value
    try:
        return EgressSettings(**values)
    except ValueError as error:
        message = str(error)
        for key, name in EGRESS_KEYS.items():
            message = message.replace(f"the sandbox's egress {name} ", f"sandbox.egress.{key} ")
            message = message.replace(f"the sandbox's egress {name}:", f"sandbox.egress.{key}:")
        raise ValueError(message) from error


def egress_to_json(settings: EgressSettings) -> dict[str, Any]:
    default = EgressSettings()
    result: dict[str, Any] = {}
    for key, name in EGRESS_KEYS.items():
        value = getattr(settings, name)
        if value != getattr(default, name):
            result[key] = list(value) if isinstance(value, tuple) else value
    return result


__all__ = [
    "MODES",
    "EgressMode",
    "EgressSettings",
    "egress_settings_from_json",
    "egress_to_json",
]
