"""The relay and the exit: certificates, mutual TLS, renewal and expiry.

The exit here is a real `ExitServer` on loopback, with real certificates made
by ``openssl``; behind it, the names and the origins are fakes.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from egress_helpers import Names, Origins, pair, short_dir
from tau_egress import certs
from tau_egress.certs import CertError, Signed
from tau_egress.main import Answers, ConfigError, ExitConfig, RelayConfig
from tau_egress.policy import Allow, LocalRoutes, Policy
from tau_egress.proxy import Gate, Limits, PolicyProxy
from tau_egress.relay import (
    CertKeeper,
    Exit,
    ExitServer,
    Relay,
    client_context,
    parse_address,
    server_context,
)
from tau_egress.wire import ESTABLISHED, RESPONSES, UNAVAILABLE

OPENSSL = shutil.which("openssl") or "/usr/bin/openssl"
pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not os.path.isfile(OPENSSL), reason="needs the openssl command"),
]

FLOOR = 0.3
ATTEMPT = "tau-sandbox-test-attempt"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def pki(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An authority and an exit's key, in one directory as an exit keeps them."""
    directory = tmp_path_factory.mktemp("pki")
    certs.init_ca(directory, OPENSSL)
    certs.init_exit(directory, OPENSSL)
    return directory


@pytest.fixture
def state() -> Iterator[Path]:
    with short_dir() as path:
        yield path / "relay"


def connect(host: str, port: int = 443) -> bytes:
    return f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode()


# --- certificates ---------------------------------------------------------------


def _subject_and_end(pem: str) -> str:
    return subprocess.run(
        [OPENSSL, "x509", "-noout", "-subject", "-enddate", "-ext", "extendedKeyUsage"],
        input=pem.encode(),
        capture_output=True,
        check=True,
    ).stdout.decode()


def test_a_relay_certificate_names_its_attempt_and_ends_when_asked(pki: Path, state: Path) -> None:
    key, request = certs.make_request(state, OPENSSL)
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    signed = certs.sign(pki, request, ATTEMPT, OPENSSL, seconds=3 * 3600, now=now)
    said = _subject_and_end(signed.pem)
    assert f"CN={ATTEMPT}" in said
    assert "notAfter=Jan  2 06:04:05 2026 GMT" in said
    assert "TLS Web Client Authentication" in said
    assert signed.not_after == (now + timedelta(hours=3)).timestamp()
    assert oct(key.stat().st_mode & 0o777) == "0o600"
    assert oct(state.stat().st_mode & 0o777) == "0o700"


def test_the_authority_names_the_certificate_whatever_the_request_said(
    pki: Path, state: Path
) -> None:
    request = subprocess.run(
        [OPENSSL, "req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
         "-nodes", "-keyout", str(state.parent / "k"), "-subj", "/CN=someone-else"],
        capture_output=True, check=True,
    ).stdout.decode()  # fmt: skip
    said = _subject_and_end(certs.sign(pki, request, ATTEMPT, OPENSSL).pem)
    assert "someone-else" not in said and ATTEMPT in said


@pytest.mark.parametrize("attempt", ["", "a/b", "x,CN=y", "a b"])
def test_only_an_attempts_name_is_signed_for(pki: Path, state: Path, attempt: str) -> None:
    _, request = certs.make_request(state, OPENSSL)
    with pytest.raises(CertError):
        certs.sign(pki, request, attempt, OPENSSL)


def test_openssl_is_named_by_an_absolute_path(tmp_path: Path) -> None:
    with pytest.raises(CertError, match="absolute"):
        certs.init_ca(tmp_path, "openssl")


def test_making_the_authority_twice_keeps_the_first(pki: Path) -> None:
    before = (pki / certs.CA_CERT).read_text()
    certs.init_ca(pki, OPENSSL)
    assert (pki / certs.CA_CERT).read_text() == before
    assert certs.init_exit(pki, OPENSSL) == certs.pem_fingerprint(pki / certs.EXIT_CERT)


# --- settings ---------------------------------------------------------------------


def test_a_relay_is_given_the_exit_by_address_never_by_name() -> None:
    base = {"allow": ["registries"], "pin": "sha256:" + "ab" * 32}
    config = RelayConfig.parse({**base, "exit": "192.0.2.7:4750"})
    assert config.exit.address == ipaddress.ip_address("192.0.2.7")
    assert RelayConfig.parse({**base, "exit": "[2001:db8::1]:443"}).exit.port == 443
    for bad in ("exit.example.com:4750", "192.0.2.7", "192.0.2.7:0", "192.0.2.7:99999"):
        with pytest.raises(ConfigError):
            RelayConfig.parse({**base, "exit": bad})
    for pin in ("ab" * 32, "sha256:" + "ab" * 31, "sha1:" + "ab" * 32, "sha256:" + "zz" * 32):
        with pytest.raises(ConfigError, match="pin"):
            RelayConfig.parse({**base, "exit": "192.0.2.7:4750", "pin": pin})
    with pytest.raises(ConfigError, match="absolute"):
        RelayConfig.parse({**base, "exit": "192.0.2.7:4750", "openssl": "openssl"})


def test_an_exit_may_listen_on_any_port() -> None:
    config = ExitConfig.parse({"allow": ["*"], "listen": "127.0.0.1:0", "directory": "/x"})
    assert (config.host, config.port) == ("127.0.0.1", 0)
    assert parse_address("127.0.0.1:0", any_port=True)[1] == 0


async def test_answers_match_requests_and_a_refusal_is_an_error() -> None:
    said: list[dict[str, Any]] = []
    answers = Answers(said.append)
    first = asyncio.create_task(answers.request_cert("REQ1"))
    second = asyncio.create_task(answers.request_cert("REQ2"))
    await asyncio.sleep(0)
    assert [(m["event"], m["id"], m["request"]) for m in said] == [
        ("csr", 1, "REQ1"),
        ("csr", 2, "REQ2"),
    ]
    answers.receive({"id": 2, "certificate": "PEM", "notAfter": 5})
    answers.receive({"id": 1, "refused": "the attempt has ended"})
    assert await second == Signed("PEM", 5.0)
    with pytest.raises(CertError, match="ended"):
        await first
    third = asyncio.create_task(answers.request_cert("REQ3"))
    await asyncio.sleep(0)
    answers.close()
    with pytest.raises(CertError, match="closed"):
        await third


# --- the relay and the exit ---------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


class Signer:
    """Tau's side: signs for the attempt until it has ended."""

    def __init__(self, pki: Path, seconds: float = 3600) -> None:
        self.pki = pki
        self.seconds = seconds
        self.ended = False
        self.signed = 0

    async def __call__(self, request: str) -> Signed:
        if self.ended:
            raise CertError("the certificate was not signed: the attempt has ended")
        self.signed += 1
        return await asyncio.to_thread(
            certs.sign, self.pki, request, ATTEMPT, OPENSSL, seconds=self.seconds
        )


class RecordingExit(ExitServer):
    """An exit that notes the serial number of each relay certificate it accepts."""

    serials: list[str]

    async def serve_peer(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, peer: dict[str, Any]
    ) -> None:
        self.serials.append(peer["serialNumber"])
        await super().serve_peer(reader, writer, peer)


class World:
    """An exit on loopback and a relay pointed at it."""

    def __init__(self, pki: Path, state: Path, *, pin: str | None = None) -> None:
        self.pki = pki
        self.state = state
        self.pin = pin or certs.pem_fingerprint(pki / certs.EXIT_CERT)
        self.names = Names({"pypi.org": ["151.101.0.223"]})
        self.origins = Origins()
        self.exit_events: list[dict[str, Any]] = []
        self.relay_events: list[dict[str, Any]] = []
        self.signer = Signer(pki)
        self.clock = Clock()
        self.dialled = 0

    async def __aenter__(self) -> World:
        policy = Policy(Allow.parse(["*"]), LocalRoutes(read=list))
        gate = Gate(Limits(floor_seconds=FLOOR), self.exit_events.append)
        proxy = PolicyProxy(policy, gate, resolve=self.names, connect=self.origins)
        context = server_context(
            self.pki / certs.EXIT_CERT, self.pki / certs.EXIT_KEY, self.pki / certs.CA_CERT
        )
        self.exit = RecordingExit(proxy, context)
        self.exit.serials = []
        self.server = await self.exit.serve("127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.keeper = CertKeeper(
            lambda: certs.make_request(self.state, OPENSSL),
            self.signer,
            clock=self.clock,
            jitter=lambda low, high: 0.0,
        )
        relay_policy = Policy(Allow.parse(["registries"]), LocalRoutes(read=list))
        relay_gate = Gate(Limits(floor_seconds=FLOOR), self.relay_events.append)
        self.relay = Relay(
            Exit(ipaddress.ip_address("127.0.0.1"), port, self.pin),
            relay_policy,
            relay_gate,
            self.keeper,
        )
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.server.close()
        await self.server.wait_closed()

    async def exit_said(self, event: str) -> None:
        """Wait for the exit to log `event`: it does so as its end of a connection closes."""
        async with asyncio.timeout(5):
            while not any(e["event"] == event for e in self.exit_events):
                await asyncio.sleep(0.01)

    async def open(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, asyncio.Task[None]]:
        (reader, writer), server_side = await pair()
        return reader, writer, asyncio.create_task(self.relay.handle(*server_side))

    async def ask(self, request: bytes) -> tuple[bytes, float]:
        reader, writer, task = await self.open()
        started = time.monotonic()
        writer.write(request)
        answer = await reader.read()
        took = time.monotonic() - started
        await task
        writer.close()
        return answer, took


async def _through(world: World) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, Any]:
    reader, writer, task = await world.open()
    writer.write(connect("pypi.org") + b"hello")
    assert await reader.readexactly(len(ESTABLISHED)) == ESTABLISHED
    assert await reader.readexactly(5) == b"HELLO"
    return reader, writer, task


async def test_a_connection_goes_through_the_exit_which_names_its_attempt(
    pki: Path, state: Path
) -> None:
    async with World(pki, state) as world:
        await world.keeper.renew()
        reader, writer, task = await _through(world)
        writer.write_eof()
        assert await reader.read() == b""
        await task
        await world.exit_said("connection")
    assert world.names.asked == ["pypi.org"]
    assert world.origins.connected == [("151.101.0.223", 443)]
    exit_said = [e for e in world.exit_events if e["event"] == "connection"]
    assert exit_said[0]["attempt"] == ATTEMPT
    relay_said = [e for e in world.relay_events if e["event"] == "connection"]
    assert relay_said[0]["to"] == "pypi.org" and relay_said[0]["via"] == "exit"
    # The key was loaded and deleted: nothing is left on disk.
    assert list(state.iterdir()) == []


async def test_the_relay_resolves_nothing_and_connects_only_to_the_exit(
    pki: Path, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with World(pki, state) as world:
        looked_up: list[object] = []
        dialled: list[object] = []

        def no_lookup(*args: object, **kwargs: object) -> object:
            looked_up.append(args[0])
            raise AssertionError("looked up a name")

        loop = asyncio.get_running_loop()
        real_connect = loop.sock_connect

        async def sock_connect(sock: socket.socket, address: Any) -> None:
            dialled.append(address)
            await real_connect(sock, address)

        real_create = loop.create_connection

        async def no_connection(*args: object, **kwargs: object) -> object:
            raise AssertionError("made a connection some other way")

        async def over_a_socket(*args: Any, **kwargs: Any) -> Any:
            # TLS over the socket already connected, and nothing else.
            if any(a is not None for a in args[1:]) or kwargs.get("sock") is None:
                raise AssertionError("made a connection some other way")
            return await real_create(*args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", no_lookup)
        monkeypatch.setattr(loop, "getaddrinfo", no_connection)
        monkeypatch.setattr(loop, "create_connection", over_a_socket)
        monkeypatch.setattr(loop, "sock_connect", sock_connect)
        await world.keeper.renew()
        reader, writer, task = await _through(world)
        writer.close()
        await task
        for request in (
            connect("files.pythonhosted.org"),
            connect("10.0.0.1"),
            b"GET / HTTP/1.1\r\n\r\n",
        ):
            await world.ask(request)
    exit_port = world.relay.exit.port
    assert looked_up == []
    assert dialled == [("127.0.0.1", exit_port)] * 2


async def test_what_the_relay_refuses_never_reaches_the_exit(pki: Path, state: Path) -> None:
    async with World(pki, state) as world:
        await world.keeper.renew()
        answer, _ = await world.ask(connect("example.com"))
        assert answer == RESPONSES["not-allowed"]
        answer, _ = await world.ask(connect("192.168.0.1"))
        assert answer == RESPONSES["literal"]
    assert world.exit.serials == []


async def test_an_open_connection_outlives_a_renewal_and_new_ones_use_the_new_certificate(
    pki: Path, state: Path
) -> None:
    async with World(pki, state) as world:
        await world.keeper.renew()
        reader, writer, task = await _through(world)
        await world.keeper.renew()
        writer.write(b"still here")
        assert await reader.readexactly(10) == b"STILL HERE"
        second, second_writer, second_task = await _through(world)
        for w in (writer, second_writer):
            w.close()
        await asyncio.gather(task, second_task)
    assert world.keeper.renewals == 2
    assert len(set(world.exit.serials)) == 2


async def test_an_expired_certificate_is_unavailable_at_the_floor_without_dialling(
    pki: Path, state: Path
) -> None:
    async with World(pki, state) as world:
        await world.keeper.renew()
        world.clock.now = world.keeper.not_after + 1
        answer, took = await world.ask(connect("pypi.org"))
    assert answer == RESPONSES[UNAVAILABLE]
    assert took >= FLOOR - 0.02
    assert world.exit.serials == []
    assert world.relay_events[-1]["why"] == "exit: no valid certificate"


async def test_the_answer_without_a_certificate_is_the_answer_for_a_name_that_is_not_there(
    pki: Path, state: Path
) -> None:
    async with World(pki, state) as world:
        await world.keeper.renew()
        missing, _ = await world.ask(connect("files.pythonhosted.org"))
        world.clock.now = world.keeper.not_after + 1
        expired, _ = await world.ask(connect("files.pythonhosted.org"))
    assert missing == expired == RESPONSES[UNAVAILABLE]


async def test_the_keeper_renews_at_half_life(pki: Path, state: Path) -> None:
    said: list[dict[str, Any]] = []
    # A certificate starts on a whole second, so its life is 3 to 4 seconds
    # and the second renewal comes after 1.5 to 2 seconds; the third, after 3.
    signer = Signer(pki, seconds=4)
    keeper = CertKeeper(
        lambda: certs.make_request(state, OPENSSL), signer, jitter=lambda low, high: 0.0
    )
    running = asyncio.create_task(keeper.run(said.append))
    await asyncio.sleep(2.6)
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    assert signer.signed == 2
    assert [e["renewed"] for e in said] == [True, True]


def test_renewal_is_at_half_life_give_or_take_a_tenth() -> None:
    clock = Clock()
    for jitter, expected in ((lambda a, b: a, 0.4), (lambda a, b: b, 0.6), (lambda a, b: 0.0, 0.5)):
        keeper = CertKeeper(lambda: (Path(), ""), Signer(Path()), clock=clock, jitter=jitter)
        keeper._issued, keeper.not_after = clock.now, clock.now + 100
        assert keeper.next_renewal() == pytest.approx(clock.now + 100 * expected)


async def test_an_ended_attempt_is_not_renewed_and_its_certificate_runs_out(
    pki: Path, state: Path
) -> None:
    async with World(pki, state) as world:
        await world.keeper.renew()
        world.signer.ended = True
        with pytest.raises(CertError, match="ended"):
            await world.keeper.renew()
        # Until it ends, the certificate it has still serves...
        reader, writer, task = await _through(world)
        writer.close()
        await task
        # ...and after, nothing does.
        world.clock.now = world.keeper.not_after
        answer, _ = await world.ask(connect("pypi.org"))
    assert answer == RESPONSES[UNAVAILABLE]
    assert world.signer.signed == 1


async def test_an_exit_whose_certificate_is_not_the_pinned_one_is_unavailable(
    pki: Path, state: Path
) -> None:
    async with World(pki, state, pin="sha256:" + "00" * 32) as world:
        await world.keeper.renew()
        answer, took = await world.ask(connect("pypi.org"))
    assert answer == RESPONSES[UNAVAILABLE]
    assert took >= FLOOR - 0.02
    assert "pinned" in world.relay_events[-1]["why"]
    assert world.names.asked == []


async def test_an_exit_that_is_not_there_is_unavailable(pki: Path, state: Path) -> None:
    async with World(pki, state) as world:
        await world.keeper.renew()
    # The server is closed now.
    answer, _ = await world.ask(connect("pypi.org"))
    assert answer == RESPONSES[UNAVAILABLE]


async def test_the_exit_turns_away_a_relay_another_authority_signed(
    pki: Path, state: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    certs.init_ca(other, OPENSSL)
    async with World(pki, state) as world:
        key, request = certs.make_request(state, OPENSSL)
        (state / "c.pem").write_text(certs.sign(other, request, ATTEMPT, OPENSSL).pem)
        context = client_context(state / "c.pem", key)
        port = world.relay.exit.port
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", port, ssl=context, server_hostname=""
        )
        writer.write(connect("pypi.org"))
        with pytest.raises((ssl.SSLError, ConnectionError)):
            data = await reader.read()
            if not data:
                raise ConnectionResetError
        writer.close()
    assert world.names.asked == []


async def test_the_exit_caps_handshakes_and_ends_slow_ones(pki: Path) -> None:
    # Whoever reaches the exit's port, certificate or not, holds few sockets
    # and not for long.
    policy = Policy(Allow.parse(["*"]), LocalRoutes(read=list))
    gate = Gate(Limits(floor_seconds=FLOOR), lambda _: None)
    proxy = PolicyProxy(policy, gate, resolve=Names({}), connect=Origins())
    context = server_context(pki / certs.EXIT_CERT, pki / certs.EXIT_KEY, pki / certs.CA_CERT)
    exit = ExitServer(proxy, context, max_handshakes=1, handshake_seconds=0.5)
    server = await exit.serve("127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        slow = await asyncio.open_connection("127.0.0.1", port)
        await asyncio.sleep(0.1)
        assert exit.handshaking == 1
        turned_away = await asyncio.open_connection("127.0.0.1", port)
        assert await asyncio.wait_for(turned_away[0].read(), 0.3) == b""
        started = time.monotonic()
        assert await asyncio.wait_for(slow[0].read(), 2) == b""
        assert time.monotonic() - started < 1
        assert (exit.open, exit.handshaking) == (0, 0)
        for _, writer in (slow, turned_away):
            writer.close()
    finally:
        server.close()
        await server.wait_closed()


# --- the programs ---------------------------------------------------------------------


def _program(*args: str, **kwargs: Any) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-I", "-m", "tau_egress", *args],
        env={},
        cwd="/",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **kwargs,
    )


def _line(process: subprocess.Popen[bytes]) -> dict[str, Any]:
    assert process.stdout is not None
    line = process.stdout.readline()
    assert line, process.stderr.read().decode() if process.stderr else ""
    message = json.loads(line)
    assert isinstance(message, dict)
    return message


def test_the_programs_make_an_authority_and_an_exit(tmp_path: Path) -> None:
    for mode, directory in (("init-ca", tmp_path / "ca"), ("init-exit", tmp_path / "exit")):
        ran = subprocess.run(
            [sys.executable, "-I", "-m", "tau_egress", mode, str(directory), "--openssl", OPENSSL],
            env={}, cwd="/", capture_output=True, text=True, check=True,
        )  # fmt: skip
        assert ran.stdout.strip()
    assert (tmp_path / "ca" / certs.CA_KEY).exists()
    pin = certs.pem_fingerprint(tmp_path / "exit" / certs.EXIT_CERT)
    assert ran.stdout.strip() == pin


async def _within(seconds: float, work: Callable[[], Awaitable[Any]]) -> Any:
    async with asyncio.timeout(seconds):
        return await work()


def test_the_relay_program_asks_for_its_certificate_and_refuses_before_the_exit(
    pki: Path,
) -> None:
    with short_dir() as directory:
        exit_config = directory / "exit.json"
        exit_config.write_text(
            json.dumps({"allow": ["*"], "listen": "127.0.0.1:0", "directory": str(pki)})
        )
        exit_process = _program("exit", "--config", str(exit_config))
        relay = None
        try:
            port = _line(exit_process)["port"]
            relay = _program(
                "relay", "--guest-socket", str(directory / "egress"),
                "--state", str(directory / "state"),
            )  # fmt: skip
            assert relay.stdin is not None
            pin = certs.pem_fingerprint(pki / certs.EXIT_CERT)
            config = {"allow": ["registries"], "exit": f"127.0.0.1:{port}", "pin": pin,
                      "openssl": OPENSSL, "floorSeconds": FLOOR}  # fmt: skip
            relay.stdin.write(json.dumps(config).encode() + b"\n")
            relay.stdin.flush()
            said = [_line(relay), _line(relay)]
            csr = next(m for m in said if m["event"] == "csr")
            assert {m["event"] for m in said} == {"csr", "ready"}
            signed = certs.sign(pki, csr["request"], ATTEMPT, OPENSSL)
            answer = {"id": csr["id"], "certificate": signed.pem, "notAfter": signed.not_after}
            relay.stdin.write(json.dumps(answer).encode() + b"\n")
            relay.stdin.flush()
            renewed = _line(relay)
            assert renewed == {
                "event": "certificate",
                "renewed": True,
                "notAfter": signed.not_after,
            }
            assert list((directory / "state").iterdir()) == []

            async def guest() -> bytes:
                # Play the guest's forwarder: the relay dials this socket.
                accepted: asyncio.Queue[Any] = asyncio.Queue()

                async def on_connect(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
                    await accepted.put((r, w))

                await asyncio.start_unix_server(on_connect, path=str(directory / "egress"))
                reader, writer = await accepted.get()
                writer.write(connect("10.1.2.3"))
                return await reader.read()

            assert asyncio.run(_within(20, guest)) == RESPONSES["literal"]
        finally:
            for process in (exit_process, relay):
                if process is not None:
                    if process.stdin:
                        process.stdin.close()
                    process.terminate()
                    process.wait(timeout=10)
