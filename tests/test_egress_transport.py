"""The way from a program in the sandbox to the egress proxy: the guest's
forwarder, the host's pool of connections into it, and the proxy program."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from egress_helpers import Names, Origins, short_dir
from tau_egress.main import ConfigError, ProxyConfig
from tau_egress.policy import Allow, LocalRoutes, Policy, RoutesUnreadable
from tau_egress.pool import GuestPool, NotASocketError, connect_socket
from tau_egress.proxy import Gate, Limits, PolicyProxy
from tau_egress.wire import ESTABLISHED
from tau_exec.egress_forwarder import Forwarder

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Chain:
    """A forwarder, a pool dialling it, and a proxy behind the pool, all here."""

    def __init__(self, directory: Path, *, idle: int = 2, max_connections: int = 8) -> None:
        self.path = directory / "egress"
        self.port = _free_port()
        self.forwarder = Forwarder(self.path, self.port, wait_seconds=5.0)
        self.origins = Origins()
        names = Names({"pypi.org": ["151.101.0.223"]})
        policy = Policy(Allow.parse(["registries"]), LocalRoutes(read=list))
        self.proxy = PolicyProxy(
            policy, Gate(Limits(floor_seconds=0.2), lambda _: None), resolve=names,
            connect=self.origins,
        )  # fmt: skip
        self.pool = GuestPool(
            self.path, self.proxy.handle, idle=idle, max_connections=max_connections
        )
        self.tasks: list[asyncio.Task[None]] = []

    async def __aenter__(self) -> Chain:
        ready = asyncio.Event()
        self.tasks.append(asyncio.create_task(self.forwarder.serve(ready)))
        await ready.wait()
        self.tasks.append(asyncio.create_task(self.pool.run()))
        await self.settled(self.pool.idle_target)
        return self

    async def __aexit__(self, *exc: object) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def settled(self, idle: int) -> None:
        async with asyncio.timeout(5):
            while self.pool.idle != idle:
                await asyncio.sleep(0.01)

    async def program(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write(b"CONNECT pypi.org:443 HTTP/1.1\r\n\r\n")
        return reader, writer


async def test_a_program_reaches_the_proxy_through_the_forwarder_and_the_pool() -> None:
    with short_dir() as directory:
        async with Chain(directory) as chain:
            reader, writer = await chain.program()
            assert await reader.readexactly(len(ESTABLISHED)) == ESTABLISHED
            writer.write(b"ping")
            assert await reader.readexactly(4) == b"PING"
            # The active connection is replaced, so the next program needs no wait.
            await chain.settled(2)
            assert chain.pool.active == 1
            writer.close()
            async with asyncio.timeout(5):
                while chain.pool.active:
                    await asyncio.sleep(0.01)
            assert chain.origins.connected == [("151.101.0.223", 443)]


async def test_programs_past_the_cap_wait_for_a_connection() -> None:
    with short_dir() as directory:
        async with Chain(directory, idle=1, max_connections=2) as chain:
            first = await chain.program()
            second = await chain.program()
            for reader, _ in (first, second):
                await reader.readexactly(len(ESTABLISHED))
            third = await chain.program()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(third[0].readexactly(len(ESTABLISHED)), 0.3)
            assert chain.pool.idle + chain.pool.active <= 2
            first[1].close()
            assert await asyncio.wait_for(third[0].readexactly(len(ESTABLISHED)), 5)
            for _, writer in (second, third):
                writer.close()


async def test_the_pool_waits_for_the_guest_to_listen() -> None:
    with short_dir() as directory:
        chain = Chain(directory, idle=1)
        pool = asyncio.create_task(chain.pool.run())
        await asyncio.sleep(0.3)
        assert chain.pool.idle == 0
        ready = asyncio.Event()
        forwarder = asyncio.create_task(chain.forwarder.serve(ready))
        try:
            await ready.wait()
            await chain.settled(1)
        finally:
            for task in (pool, forwarder):
                task.cancel()
            await asyncio.gather(pool, forwarder, return_exceptions=True)


async def test_only_a_socket_is_dialled() -> None:
    with short_dir() as directory:
        real = socket.socket(socket.AF_UNIX)
        real.bind(str(directory / "real"))
        real.listen()
        (directory / "link").symlink_to(directory / "real")
        (directory / "file").write_text("")
        try:
            with pytest.raises(NotASocketError):
                await connect_socket(directory / "link")
            with pytest.raises(NotASocketError):
                await connect_socket(directory / "file")
            _, writer = await connect_socket(directory / "real")
            writer.close()
        finally:
            real.close()


def test_the_daemon_needs_a_port_for_its_egress_socket(tmp_path: Path) -> None:
    ran = subprocess.run(
        [sys.executable, "-m", "tau_exec.daemon", "--socket", str(tmp_path / "s"),
         "--egress-socket", str(tmp_path / "e")],
        capture_output=True, text=True, check=False, timeout=30,
    )  # fmt: skip
    assert ran.returncode == 2 and "--egress-port" in ran.stderr


def test_a_daemon_whose_forwarder_cannot_listen_stops(tmp_path: Path) -> None:
    # As in a gVisor sandbox with no loopback: no proxy, so no sandbox.
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        ran = subprocess.run(
            [sys.executable, "-m", "tau_exec.daemon", "--socket", str(tmp_path / "s"),
             "--egress-socket", str(tmp_path / "e"), "--egress-port", str(port)],
            capture_output=True, text=True, check=False, timeout=30,
        )  # fmt: skip
    assert ran.returncode == 1 and "egress forwarder did not start" in ran.stderr
    assert not (tmp_path / "e").exists()


def _program(*args: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-I", "-m", "tau_egress", *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={},
        cwd="/",
    )


def test_the_program_runs_with_an_empty_environment_until_its_pipe_closes() -> None:
    with short_dir() as directory:
        process = _program("local", "--guest-socket", str(directory / "egress"))
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(json.dumps({"allow": ["registries"]}).encode() + b"\n")
        process.stdin.flush()
        assert json.loads(process.stdout.readline()) == {"event": "ready"}
        process.stdin.close()
        assert process.wait(10) == 0


@pytest.mark.parametrize(
    "config",
    [{}, {"allow": []}, {"allow": ["localhost"]}, {"allow": ["*"], "maxMb": 0},
     {"allow": ["*"], "idleSeconds": True}, {"allow": ["*"], "deny": "10.0.0.0/8"},
     {"allow": ["*"], "deny": ["router"]}],
)  # fmt: skip
def test_the_program_refuses_settings_it_cannot_use(config: dict[str, object]) -> None:
    process = _program("local", "--guest-socket", "/nonexistent/egress")
    out, _ = process.communicate(json.dumps(config).encode() + b"\n", timeout=10)
    assert process.returncode == 2
    assert json.loads(out.splitlines()[0])["event"] == "error"


def test_the_program_reads_the_routes_of_the_host_it_runs_on() -> None:
    # Unprivileged, as the program runs: the tables it reads are readable.
    assert os.access("/proc/net/fib_trie", os.R_OK)
    routes = LocalRoutes()
    assert routes.covers(ipaddress.ip_address("127.0.0.1"))


def test_a_proxy_whose_routes_cannot_be_read_does_not_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fail open would be a proxy that cannot tell the LAN from the internet.
    def unreadable() -> list[ipaddress.IPv4Network]:
        raise RoutesUnreadable("/proc/net/fib_trie: Permission denied")

    monkeypatch.setattr("tau_egress.main.LocalRoutes", lambda: LocalRoutes(read=unreadable))
    config = ProxyConfig.parse({"allow": ["*"], "deny": ["203.0.113.0/24"]})
    with pytest.raises(ConfigError, match="routing tables cannot be read"):
        config.policy()


async def test_a_guest_that_closes_what_it_accepts_is_not_dialled_in_a_loop() -> None:
    with short_dir() as directory:
        path = directory / "egress"
        accepted = 0

        async def close_at_once(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal accepted
            accepted += 1
            writer.close()

        server = await asyncio.start_unix_server(close_at_once, path)

        async def never(*_: object) -> None:
            raise AssertionError("no connection carried data")

        pool = GuestPool(path, never, idle=4, max_backoff=0.4)
        task = asyncio.create_task(pool.run())
        try:
            await asyncio.sleep(1.5)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            server.close()
        # Backing off 0.1, 0.2, 0.4, 0.4...: tens at most, not thousands.
        assert 0 < accepted < 40
