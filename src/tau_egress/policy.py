"""Where the sandbox may connect: names checked before DNS, addresses after.

A destination passes two checks. Before anything is resolved, its name must be
a well-formed DNS name, not an IP literal, not a name only a local network
knows, on port 443, and in the allow list (`Policy.check_target`). After it is
resolved, every address it resolved to must be public: in no special-purpose
block IANA lists (`special`), and on no network this host reaches other than
through its default route (`LocalRoutes`), which covers its LAN, its own
addresses, a Tailscale or WireGuard network, and a VPN's routes, in every
routing table (`Policy.check_address`).

The standard library alone: this runs in the proxy's own process, and on the
exit host.
"""

from __future__ import annotations

import ipaddress
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

PORTS: tuple[int, ...] = (443,)
"""The only port a destination may have: CONNECT to HTTPS, nothing else."""


class Refused(Exception):
    """A destination refused before DNS: what was wrong, as `kind`.

    The kinds are `BAD_REQUEST`, `PORT`, `LITERAL`, `NAME` and `NOT_ALLOWED`;
    the proxy answers each with a response of its own, since none of them
    depends on anything but the request and the settings.
    """

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(detail or kind)
        self.kind = kind


BAD_REQUEST = "bad-request"
PORT = "port"
LITERAL = "literal"
NAME = "name"
NOT_ALLOWED = "not-allowed"


# -- the special-purpose blocks -----------------------------------------------

SPECIAL_V4: tuple[tuple[str, str], ...] = (
    ("0.0.0.0/8", "this network"),
    ("10.0.0.0/8", "private use"),
    ("100.64.0.0/10", "shared address space (CGNAT, Tailscale)"),
    ("127.0.0.0/8", "loopback"),
    ("169.254.0.0/16", "link local (cloud metadata)"),
    ("172.16.0.0/12", "private use"),
    ("192.0.0.0/24", "IETF protocol assignments"),
    ("192.0.2.0/24", "documentation"),
    ("192.31.196.0/24", "AS112"),
    ("192.52.193.0/24", "AMT"),
    ("192.88.99.0/24", "6to4 relay anycast"),
    ("192.168.0.0/16", "private use"),
    ("192.175.48.0/24", "AS112 direct delegation"),
    ("198.18.0.0/15", "benchmarking"),
    ("198.51.100.0/24", "documentation"),
    ("203.0.113.0/24", "documentation"),
    ("224.0.0.0/4", "multicast"),
    ("240.0.0.0/4", "reserved"),
    ("255.255.255.255/32", "limited broadcast"),
)
"""IANA's IPv4 special-purpose address registry, with multicast: none is a
destination on the public internet."""

SPECIAL_V6: tuple[tuple[str, str], ...] = (
    ("::/128", "unspecified"),
    ("::1/128", "loopback"),
    ("::ffff:0:0/96", "IPv4-mapped"),
    ("64:ff9b::/96", "NAT64"),
    ("64:ff9b:1::/48", "local-use NAT64"),
    ("100::/64", "discard only"),
    ("2001::/23", "IETF protocol assignments (Teredo, ORCHID, benchmarking)"),
    ("2001:db8::/32", "documentation"),
    ("2002::/16", "6to4"),
    ("2620:4f:8000::/48", "AS112 direct delegation"),
    ("3fff::/20", "documentation"),
    ("5f00::/16", "SRv6 SIDs"),
    ("fc00::/7", "unique local"),
    ("fe80::/10", "link local"),
    ("fec0::/10", "site local"),
    ("ff00::/8", "multicast"),
)
"""IANA's IPv6 special-purpose address registry, with the scoped blocks.

Only global unicast, ``2000::/3``, is ever allowed, less these; so an address
that embeds an IPv4 one (mapped, NAT64, 6to4, Teredo) never is.
"""

_GLOBAL_V6 = ipaddress.IPv6Network("2000::/3")
_SPECIAL: tuple[tuple[IPNetwork, str], ...] = tuple(
    (ipaddress.ip_network(net), name) for net, name in SPECIAL_V4 + SPECIAL_V6
)


def special(address: IPAddress) -> str | None:
    """The special-purpose block `address` is in, or None if it is public."""
    for network, name in _SPECIAL:
        if address.version == network.version and address in network:
            return name
    if address.version == 6 and address not in _GLOBAL_V6:
        return "not global unicast"
    return None


# -- the host's own networks --------------------------------------------------

MIN_PREFIX_V4 = 8
MIN_PREFIX_V6 = 16
"""Routes to networks shorter than these are taken for default routes, not
local networks: a VPN that sends everything through itself routes
``0.0.0.0/1`` and ``128.0.0.0/1``, and refusing those would refuse everything."""

REFRESH_SECONDS = 30.0


def routes_from_fib_trie(text: str) -> list[IPNetwork]:
    """Every IPv4 prefix in ``/proc/net/fib_trie``: each routing table's, and
    the local table's addresses and broadcasts."""
    found: list[IPNetwork] = []
    leaf: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|-- "):
            leaf = stripped[4:].strip()
        elif stripped.startswith("/") and leaf is not None:
            length = stripped[1:].split(None, 1)[0]
            try:
                found.append(ipaddress.IPv4Network(f"{leaf}/{length}", strict=False))
            except ValueError:
                continue
        elif not stripped.startswith("+--"):
            leaf = None
    return found


def routes_from_ipv6_route(text: str) -> list[IPNetwork]:
    """Every IPv6 destination prefix in ``/proc/net/ipv6_route`` (all tables)."""
    found: list[IPNetwork] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            address = ipaddress.IPv6Address(int(fields[0], 16))
            found.append(ipaddress.IPv6Network(f"{address}/{int(fields[1], 16)}", strict=False))
        except ValueError:
            continue
    return found


def routes_from_if_inet6(text: str) -> list[IPNetwork]:
    """Each IPv6 address of this host's interfaces, with its on-link prefix."""
    found: list[IPNetwork] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        try:
            address = ipaddress.IPv6Address(int(fields[0], 16))
            length = int(fields[2], 16)
            found.append(ipaddress.IPv6Network(f"{address}/{length}", strict=False))
            found.append(ipaddress.IPv6Network(address))
            if address in _GLOBAL_V6:
                # The host's own /64, whatever prefix the interface was given:
                # a /128 from DHCPv6 still sits in a /64 of the user's.
                found.append(ipaddress.IPv6Network(f"{address}/64", strict=False))
        except ValueError:
            continue
    return found


class RoutesUnreadable(Exception):
    """This host's routing tables could not be read, so no address can be
    known not to be local: the policy refuses every address until they can."""


_LOOPBACK_V4 = ipaddress.IPv4Network("127.0.0.0/8")


def _read(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def read_local_routes(proc: Path = Path("/proc/net")) -> list[IPNetwork]:
    """This host's local networks, from `proc`: every prefix routed other than by
    a default route, and every address of its own, in every routing table.

    Raises `RoutesUnreadable` if the IPv4 tables cannot be read, or do not hold
    loopback, which every readable table does: a ``/proc`` that hides them must
    not read as a host with no local networks."""
    try:
        fib_trie = (proc / "fib_trie").read_text()
    except OSError as error:
        raise RoutesUnreadable(f"{proc / 'fib_trie'}: {error.strerror or error}") from error
    v4 = routes_from_fib_trie(fib_trie)
    if _LOOPBACK_V4 not in v4:
        raise RoutesUnreadable(f"{proc / 'fib_trie'} has no route for {_LOOPBACK_V4}")
    candidates = (
        v4
        + routes_from_ipv6_route(_read(proc / "ipv6_route"))
        + routes_from_if_inet6(_read(proc / "if_inet6"))
    )
    kept: list[IPNetwork] = []
    for network in candidates:
        shortest = MIN_PREFIX_V4 if network.version == 4 else MIN_PREFIX_V6
        if network.prefixlen >= shortest and network not in kept:
            kept.append(network)
    return kept


@dataclass(slots=True)
class LocalRoutes:
    """This host's local networks, read again when they are `REFRESH_SECONDS` old."""

    read: Callable[[], list[IPNetwork]] = read_local_routes
    clock: Callable[[], float] = time.monotonic
    _networks: list[IPNetwork] = field(default_factory=list)
    _read_at: float | None = None

    def networks(self) -> list[IPNetwork]:
        """The networks, read again if stale; raises `RoutesUnreadable`, and
        reads again next time, if they cannot be read."""
        now = self.clock()
        if self._read_at is None or now - self._read_at >= REFRESH_SECONDS:
            self._networks = self.read()
            self._read_at = now
        return self._networks

    def covers(self, address: IPAddress) -> bool:
        """Whether `address` is local; True for every address while the
        routing tables cannot be read."""
        try:
            networks = self.networks()
        except RoutesUnreadable:
            return True
        return any(
            address.version == network.version and address in network for network in networks
        )


# -- names ----------------------------------------------------------------------

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_NUMERIC = re.compile(r"(?:0x[0-9a-f]*|[0-9]+)")

LOCAL_SUFFIXES: tuple[str, ...] = (
    "alt",
    "arpa",
    "corp",
    "example",
    "home",
    "internal",
    "intranet",
    "invalid",
    "lan",
    "local",
    "localdomain",
    "localhost",
    "onion",
    "private",
    "test",
)
"""Top-level names that a local network, or nothing, resolves (``home.arpa``
falls under ``arpa``, with the reverse-lookup names)."""


def normalise_host(text: str) -> str:
    """`text` as a lower-case ASCII DNS name with no trailing dot, or `Refused`.

    An IP literal is refused (`LITERAL`), in any of the forms a resolver would
    take for one (``127.1``, ``0x7f.0.0.1``, ``2130706433``), as is a name
    with one label, one under `LOCAL_SUFFIXES`, or one that is not a valid
    host name (`NAME`).
    """
    host = text.strip()
    if host.startswith("[") or ":" in host or "%" in host:
        raise Refused(LITERAL)
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise Refused(LITERAL)
    host = host.lower()
    if host.endswith("."):
        host = host[:-1]
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError as error:
        raise Refused(NAME) from error
    labels = host.split(".")
    if len(host) > 253 or not all(_LABEL.fullmatch(label) for label in labels):
        raise Refused(NAME)
    if _NUMERIC.fullmatch(labels[-1]):
        raise Refused(LITERAL)
    if len(labels) < 2 or labels[-1] in LOCAL_SUFFIXES:
        raise Refused(NAME)
    return host


REGISTRIES: tuple[str, ...] = (
    "pypi.org",
    "files.pythonhosted.org",
    "registry.npmjs.org",
    "registry.yarnpkg.com",
    "crates.io",
    "index.crates.io",
    "static.crates.io",
    "proxy.golang.org",
    "sum.golang.org",
    "repo.maven.apache.org",
    "repo1.maven.org",
    "rubygems.org",
    "index.rubygems.org",
    "api.nuget.org",
    "github.com",
    "codeload.github.com",
    "objects.githubusercontent.com",
    "raw.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "gitlab.com",
)
"""What the ``registries`` preset allows: the package registries and the
HTTPS git hosts a build fetches from."""

PRESETS: dict[str, tuple[str, ...]] = {"registries": REGISTRIES}
ANY = "*"


@dataclass(frozen=True, slots=True)
class Allow:
    """The names a destination may have.

    Each entry is a name, allowed alone; ``*.`` and a name, for the names
    under it but not the name itself; a preset (`PRESETS`); or ``*``, for
    every public name. There is no default: an empty list allows nothing.
    """

    exact: frozenset[str] = frozenset()
    suffixes: tuple[str, ...] = ()
    anything: bool = False

    @classmethod
    def parse(cls, entries: Iterable[str]) -> Allow:
        """Raises ValueError for an entry that is none of these."""
        exact: set[str] = set()
        suffixes: list[str] = []
        anything = False
        for entry in entries:
            if not isinstance(entry, str):
                raise ValueError("an allow entry must be a string")
            if entry == ANY:
                anything = True
            elif entry in PRESETS:
                exact.update(PRESETS[entry])
            elif entry.startswith("*."):
                suffixes.append(_entry_name(entry[2:], entry))
            else:
                exact.add(_entry_name(entry, entry))
        return cls(frozenset(exact), tuple(suffixes), anything)

    def match(self, name: str) -> str | None:
        """The entry that allows `name` (normalised), or None."""
        if self.anything:
            return ANY
        if name in self.exact:
            return name
        for suffix in self.suffixes:
            if name.endswith("." + suffix):
                return "*." + suffix
        return None

    @property
    def empty(self) -> bool:
        return not (self.anything or self.exact or self.suffixes)


def _entry_name(name: str, entry: str) -> str:
    try:
        return normalise_host(name)
    except Refused as error:
        raise ValueError(f"the allow entry {entry!r} is not a public DNS name") from error


@dataclass(slots=True)
class Policy:
    """Where a connection may go: `check_target` before DNS, `check_address` after."""

    allow: Allow
    routes: LocalRoutes = field(default_factory=LocalRoutes)
    ports: Sequence[int] = PORTS
    deny: Sequence[IPNetwork] = ()
    """Networks refused besides the local ones: what routes cannot show, such as
    the router's public address, or the rest of a delegated IPv6 prefix."""

    def check_target(self, host: str, port: int) -> tuple[str, str]:
        """The normalised name and the allow entry that matched, or `Refused`."""
        if port not in self.ports:
            raise Refused(PORT)
        name = normalise_host(host)
        matched = self.allow.match(name)
        if matched is None:
            raise Refused(NOT_ALLOWED)
        return name, matched

    def check_address(self, address: IPAddress) -> str | None:
        """Why `address` is refused, or None if it is public and not local."""
        if isinstance(address, ipaddress.IPv6Address) and address.scope_id:
            return "scoped"
        reason = special(address)
        if reason is not None:
            return reason
        if any(address.version == net.version and address in net for net in self.deny):
            return "denied"
        if self.routes.covers(address):
            return "on a local network"
        return None


def parse_deny(entries: Iterable[object]) -> tuple[IPNetwork, ...]:
    """The networks of a ``deny`` list of CIDRs; raises ValueError for one that is not."""
    networks: list[IPNetwork] = []
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError("a deny entry must be a string, an address or a CIDR")
        try:
            networks.append(ipaddress.ip_network(entry.strip(), strict=False))
        except ValueError:
            raise ValueError(f"the deny entry {entry!r} is not an address or a CIDR") from None
    return tuple(networks)


__all__ = [
    "ANY",
    "BAD_REQUEST",
    "LITERAL",
    "LOCAL_SUFFIXES",
    "NAME",
    "NOT_ALLOWED",
    "PORT",
    "PORTS",
    "PRESETS",
    "REGISTRIES",
    "SPECIAL_V4",
    "SPECIAL_V6",
    "Allow",
    "LocalRoutes",
    "Policy",
    "Refused",
    "RoutesUnreadable",
    "normalise_host",
    "parse_deny",
    "read_local_routes",
    "routes_from_fib_trie",
    "routes_from_if_inet6",
    "routes_from_ipv6_route",
    "special",
]
