"""The policy proxy: `tau_egress.proxy`, with a fake resolver and fake origins."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Any

import pytest

from tau_egress.policy import Allow, IPAddress, LocalRoutes, Policy
from tau_egress.proxy import ByteWindow, Gate, Limits, PolicyProxy, Resolver
from tau_egress.wire import CAPPED, ESTABLISHED, RESPONSES, UNAVAILABLE

pytestmark = pytest.mark.anyio

FLOOR = 0.3

Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _pair() -> tuple[Streams, Streams]:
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
        ours, theirs = await _pair()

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


def _proxy(
    names: Names,
    origins: Origins,
    *,
    allow: tuple[str, ...] = ("*",),
    local: tuple[str, ...] = (),
    limits: Limits | None = None,
    events: list[dict[str, Any]] | None = None,
) -> PolicyProxy:
    routes = [ipaddress.ip_network(net) for net in local]
    policy = Policy(Allow.parse(allow), LocalRoutes(read=lambda: routes))
    gate = Gate(
        limits or Limits(floor_seconds=FLOOR),
        (events if events is not None else []).append,
    )
    return PolicyProxy(policy, gate, resolve=names, connect=origins)


async def _serve(proxy: PolicyProxy) -> tuple[Streams, asyncio.Task[None]]:
    client, server = await _pair()
    return client, asyncio.create_task(proxy.handle(*server))


async def _ask(proxy: PolicyProxy, request: bytes) -> tuple[bytes, float]:
    (reader, writer), task = await _serve(proxy)
    started = asyncio.get_running_loop().time()
    writer.write(request)
    answer = await reader.read()
    took = asyncio.get_running_loop().time() - started
    await task
    writer.close()
    return answer, took


def connect(host: str, port: int = 443) -> bytes:
    return f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode()


async def test_a_connection_is_made_to_the_checked_address_and_spliced() -> None:
    names = Names({"pypi.org": ["151.101.0.223"]})
    origins = Origins()
    events: list[dict[str, Any]] = []
    proxy = _proxy(names, origins, allow=("registries",), events=events)
    (reader, writer), task = await _serve(proxy)
    writer.write(connect("PyPI.org.") + b"hello")
    assert await reader.readexactly(len(ESTABLISHED)) == ESTABLISHED
    assert await reader.readexactly(5) == b"HELLO"
    writer.write(b" again")
    assert await reader.readexactly(6) == b" AGAIN"
    writer.write_eof()
    assert await reader.read() == b""
    await task
    assert names.asked == ["pypi.org"]
    assert origins.connected == [("151.101.0.223", 443)]
    (event,) = events
    assert event["event"] == "connection" and event["to"] == "pypi.org"
    assert (event["sent"], event["received"]) == (11, 11)


async def test_a_name_under_star_is_logged_only_as_a_keyed_hash() -> None:
    names = Names({"secret-project.example.com": ["8.8.8.8"]})
    events: list[dict[str, Any]] = []
    proxy = _proxy(names, Origins(), events=events)
    (reader, writer), task = await _serve(proxy)
    writer.write(connect("secret-project.example.com"))
    await reader.readexactly(len(ESTABLISHED))
    writer.close()
    await task
    assert "secret-project" not in repr(events)
    assert events[0]["to"].startswith("h:")


@pytest.mark.parametrize(
    ("request_bytes", "kind"),
    [
        (connect("10.0.0.1"), "literal"),
        (connect("[::1]"), "literal"),
        (connect("2130706433"), "literal"),
        (connect("pypi.org", 80), "port"),
        (connect("pypi.org", 22), "port"),
        (connect("router.lan"), "name"),
        (connect("evil.example.com"), "not-allowed"),
        (b"GET http://pypi.org/ HTTP/1.1\r\nHost: pypi.org\r\n\r\n", "method"),
        (b"CONNECT pypi.org HTTP/1.1\r\n\r\n", "bad-request"),
        (b"\xff\xfe\r\n\r\n", "bad-request"),
        (b"CONNECT " + b"a" * 9000 + b".com:443 HTTP/1.1\r\n\r\n", "too-large"),
    ],
)
async def test_a_request_refused_before_dns_says_why_and_looks_nothing_up(
    request_bytes: bytes, kind: str
) -> None:
    names = Names({})
    origins = Origins()
    proxy = _proxy(names, origins, allow=("registries",))
    answer, took = await _ask(proxy, request_bytes)
    assert answer == RESPONSES[kind]
    assert took < FLOOR
    assert names.asked == [] and origins.connected == []


async def test_a_name_that_resolves_to_any_refused_address_is_never_connected_to() -> None:
    # A rebinding name: one public address, one of the host's LAN.
    names = Names({"rebind.example.com": ["93.184.216.34", "192.168.1.20"]})
    origins = Origins()
    answer, _ = await _ask(_proxy(names, origins), connect("rebind.example.com"))
    assert answer == RESPONSES[UNAVAILABLE]
    assert origins.connected == []
    assert names.asked == ["rebind.example.com"]


async def test_an_on_link_public_address_is_refused() -> None:
    names = Names({"neighbour.example.com": ["44.1.2.3"]})
    origins = Origins()
    proxy = _proxy(names, origins, local=("44.0.0.0/8",))
    answer, _ = await _ask(proxy, connect("neighbour.example.com"))
    assert answer == RESPONSES[UNAVAILABLE] and origins.connected == []


async def test_every_failure_after_dns_is_one_answer_at_the_floor() -> None:
    names = Names(
        {
            "private.example.com": ["10.1.2.3"],
            "metadata.example.com": ["169.254.169.254"],
            "v6local.example.com": ["fd00::1"],
            "down.example.com": ["93.184.216.35"],
        }
    )
    origins = Origins(refuse={"93.184.216.35"})
    proxy = _proxy(names, origins)
    hosts = ["private.example.com", "metadata.example.com", "v6local.example.com",
             "down.example.com", "nonexistent.example.com"]  # fmt: skip
    answers = await asyncio.gather(*(_ask(proxy, connect(host)) for host in hosts))
    for answer, took in answers:
        assert answer == RESPONSES[UNAVAILABLE]
        assert FLOOR - 0.02 <= took < FLOOR + 0.2


async def test_a_lookup_slower_than_the_floor_is_answered_at_the_floor() -> None:
    names = Names({"slow.example.com": ["93.184.216.34"]}, delay=5.0)
    answer, took = await _ask(_proxy(names, Origins()), connect("slow.example.com"))
    assert answer == RESPONSES[UNAVAILABLE]
    assert FLOOR - 0.02 <= took < FLOOR + 0.2


async def test_a_slow_header_is_dropped() -> None:
    proxy = _proxy(Names({}), Origins(), limits=Limits(header_seconds=0.2, floor_seconds=FLOOR))
    (reader, writer), task = await _serve(proxy)
    writer.write(b"CONNECT pypi.org:443 HTTP/1.1\r\n")
    assert await reader.read() == b""
    await task


async def test_an_idle_connection_is_closed() -> None:
    names = Names({"pypi.org": ["151.101.0.223"]})
    events: list[dict[str, Any]] = []
    proxy = _proxy(
        names, Origins(), limits=Limits(floor_seconds=FLOOR, idle_seconds=0.3), events=events
    )
    (reader, writer), task = await _serve(proxy)
    writer.write(connect("pypi.org"))
    await reader.readexactly(len(ESTABLISHED))
    assert await asyncio.wait_for(reader.read(), 3) == b""
    await task
    assert events[-1]["ended"] == "idle"


async def test_the_byte_cap_ends_connections_and_refuses_new_ones_for_the_window() -> None:
    names = Names({"pypi.org": ["151.101.0.223"]})
    events: list[dict[str, Any]] = []
    limits = Limits(floor_seconds=FLOOR, max_bytes=100, window_seconds=60)
    proxy = _proxy(names, Origins(), limits=limits, events=events)
    (reader, writer), task = await _serve(proxy)
    writer.write(connect("pypi.org"))
    await reader.readexactly(len(ESTABLISHED))
    writer.write(b"x" * 40)
    await reader.readexactly(40)
    writer.write(b"x" * 40)
    assert await asyncio.wait_for(reader.read(), 3) == b""
    await task
    assert {"event": "capped", "limitMb": 0, "windowMinutes": 1} in events
    answer, _ = await _ask(proxy, connect("pypi.org"))
    assert answer == RESPONSES[CAPPED]


def test_the_byte_window_slides() -> None:
    now = [0.0]
    window = ByteWindow(100, 60.0, clock=lambda: now[0])
    assert window.add(60)
    now[0] = 30.0
    assert not window.add(50)
    assert window.full
    now[0] = 61.0
    assert window.used == 50
    assert not window.full


async def test_the_resolver_asks_for_the_absolute_name(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def getaddrinfo(host: str, port: int, *args: object) -> list[Any]:
        asked.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("151.101.0.223", port))] * 2

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    resolver = Resolver()
    try:
        found = await resolver("pypi.org", 443)
    finally:
        resolver.close()
    assert asked == ["pypi.org."]
    assert found == [ipaddress.ip_address("151.101.0.223")]


async def test_refusals_are_counted_and_said_together() -> None:
    # A sandbox asking as fast as it can is a few lines a period, not a line a
    # request.
    events: list[dict[str, Any]] = []
    proxy = _proxy(Names({}), Origins(), allow=("registries",), events=events)
    proxy.gate.summary_seconds = 0.2
    for _ in range(50):
        await _ask(proxy, connect("10.0.0.1"))
    await _ask(proxy, connect("example.com"))
    assert events == []
    await asyncio.sleep(0.4)
    assert events == [
        {"event": "refused", "why": "literal", "count": 50},
        {"event": "refused", "why": "not-allowed", "count": 1},
    ]
    await _ask(proxy, connect("10.0.0.1"))
    proxy.gate.flush()
    assert events[-1] == {"event": "refused", "why": "literal", "count": 1}
    proxy.gate.flush()
    assert len(events) == 3
