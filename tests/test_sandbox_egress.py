"""The sandbox's egress, wired: the container's flags, and the proxy Tau runs for it.

Podman is faked as in `test_sandbox`, its containers' executors served in
this process, and their egress forwarders too; the proxy is the real
``tau-egress`` program.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import stat
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

import tau_coding.sandbox.egress as sandbox_egress
import tau_coding.sandbox.executor as sandbox_executor
from egress_helpers import short_dir
from tau_coding.sandbox import EgressSettings, SandboxError, start_sandbox
from tau_coding.sandbox.egress import LINES_BURST, LOG_NAME, EgressProcess, authority, open_log
from tau_coding.sandbox.podman import EGRESS_SOCKET, ENVIRONMENT, Ran, egress_environment
from tau_egress import certs
from tau_egress.wire import RESPONSES
from tau_exec.egress_forwarder import Forwarder
from test_sandbox import Containers, _argv, _flag, _settings

pytestmark = pytest.mark.anyio

OPENSSL = shutil.which("openssl")
PIN = "sha256:" + "ab" * 32


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def short_path() -> Iterator[Path]:
    with short_dir() as path:
        yield path


@pytest.fixture(autouse=True)
def _unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox_executor, "_checked", set())


LOCAL = EgressSettings(mode="local", allow=("registries",))


def test_with_egress_off_the_container_is_given_no_proxy() -> None:
    argv = _argv()
    assert not any("PROXY" in env.upper() for env in _flag(argv, "--env"))
    assert "--egress-socket" not in argv


def test_with_egress_on_the_network_is_still_off_and_programs_are_pointed_at_the_forwarder() -> (
    None
):
    from tau_coding.sandbox.podman import create_argv

    argv = create_argv(
        _settings(egress=LOCAL),
        name="n",
        label="l",
        project=Path("/p"),
        sockets=Path("/s"),
        code={},
        accounts=Path("/a"),
        uid=1,
        gid=1,
    )
    assert _flag(argv, "--network") == ["none"]
    assert "--http-proxy=false" in argv
    env = dict(e.split("=", 1) for e in _flag(argv, "--env"))
    assert env == {**ENVIRONMENT, **egress_environment()}
    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://127.0.0.1:4750"
    assert env["NODE_USE_ENV_PROXY"] == "1"
    assert "-Dhttps.proxyPort=4750" in env["JAVA_TOOL_OPTIONS"]
    assert "HTTP_PROXY" not in env and "http_proxy" not in env
    assert argv[-6:] == ["--socket", "/run/tau/exec", "--egress-socket", EGRESS_SOCKET,
                         "--egress-port", "4750"]  # fmt: skip


def test_with_egress_on_gvisor_gets_a_network_of_only_loopback() -> None:
    from tau_coding.sandbox.podman import start_argv

    assert start_argv(_settings(), "n") == ["start", "n"]
    assert start_argv(_settings(egress=LOCAL), "n") == [
        "--runtime-flag", "network=none", "start", "n"
    ]  # fmt: skip


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class EgressContainers(Containers):
    """Containers whose executors forward egress, each on a port of this machine."""

    def __init__(self) -> None:
        super().__init__()
        self.ports: dict[str, int] = {}
        self.forwarders: list[asyncio.Task[None]] = []

    async def __call__(self, argv: Sequence[str], seconds: float) -> Ran:
        if argv[1] == "--runtime-flag":
            # gVisor's own network, with only loopback (`start_argv`).
            assert argv[2:4] == ["network=none", "start"]
            argv = [argv[0], *argv[3:]]
        ran = await super().__call__(argv, seconds)
        if argv[1] == "start" and "--egress-socket" in self.created[argv[-1]]:
            name = argv[-1]
            source = next(m for m in _flag(self.created[name], "--mount") if "/run/tau" in m)
            sockets = Path(source.split(",")[1].removeprefix("source="))
            port = self.ports[name] = _free_port()
            ready = asyncio.Event()
            forwarder = Forwarder(sockets / "egress", port, wait_seconds=5)
            self.forwarders.append(asyncio.create_task(forwarder.serve(ready)))
            await ready.wait()
        return ran

    async def close(self) -> None:
        for task in self.forwarders:
            task.cancel()
        await asyncio.gather(*self.forwarders, return_exceptions=True)


class Started:
    """Records each egress proxy started."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.processes: list[EgressProcess] = []
        real = EgressProcess.start.__func__  # type: ignore[attr-defined]

        async def start(cls: type[EgressProcess], *args: Any, **kwargs: Any) -> EgressProcess:
            egress: EgressProcess = await real(cls, *args, **kwargs)
            self.processes.append(egress)
            return egress

        monkeypatch.setattr(EgressProcess, "start", classmethod(start))


async def _start(short_path: Path, podman: Containers, egress: EgressSettings) -> Any:
    project = short_path / "project"
    project.mkdir(exist_ok=True)
    return await start_sandbox(
        project,
        home=short_path / "tau",
        home_key=b"k" * 32,
        settings=_settings(egress=egress),
        run=podman,
    )


async def _ask(port: int, host: str) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n".encode())
    try:
        async with asyncio.timeout(20):
            return await reader.read()
    finally:
        writer.close()


async def test_a_sandbox_with_local_egress_runs_its_proxy_and_stops_it_with_the_container(
    short_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Started(monkeypatch)
    podman = EgressContainers()
    try:
        workspace = await _start(short_path, podman, LOCAL)
        (name,) = podman.ports
        (egress,) = started.processes
        assert egress.attempt == name
        # A process of its own, with none of Tau's environment, in `/`.
        pid = egress.process.pid
        assert Path(f"/proc/{pid}/environ").read_bytes() == b""
        assert os.readlink(f"/proc/{pid}/cwd") == "/"
        port = podman.ports[name]
        assert await _ask(port, "192.168.0.1") == RESPONSES["literal"]
        assert await _ask(port, "example.com") == RESPONSES["not-allowed"]
        await workspace.aclose()
    finally:
        await podman.close()
    assert egress.process.returncode is not None and egress.ended
    logged = [
        json.loads(line)
        for line in (short_path / "tau" / "sandbox" / LOG_NAME).read_text().splitlines()
        if line.startswith("{")
    ]
    # Refusals are counted, and said together when the proxy stops.
    assert {"attempt": name, "event": "refused", "why": "literal", "count": 1} in logged
    assert {"attempt": name, "event": "refused", "why": "not-allowed", "count": 1} in logged
    assert "example.com" not in json.dumps(logged)


async def test_exit_mode_without_an_authority_starts_no_container(
    short_path: Path,
) -> None:
    podman = EgressContainers()
    exit = EgressSettings(mode="exit", allow=("*",), exit="192.0.2.1:4750", pin=PIN)
    with pytest.raises(SandboxError, match="init-ca"):
        await _start(short_path, podman, exit)
    assert podman.ran == []


@pytest.mark.skipif(OPENSSL is None, reason="needs the openssl command")
async def test_exit_mode_signs_for_the_attempt_until_it_ends(
    short_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Started(monkeypatch)
    certs.init_ca(authority(short_path / "tau"), str(OPENSSL))
    podman = EgressContainers()
    exit = EgressSettings(
        mode="exit", allow=("registries",), exit="192.0.2.1:4750", pin=PIN, cert_hours=1
    )
    try:
        workspace = await _start(short_path, podman, exit)
        (egress,) = started.processes
        assert egress.signed == 1
        (name,) = podman.ports
        # The relay's key is in the container's own directory, not mounted, and
        # deleted once loaded.
        state = short_path / "tau" / "sandbox" / "run" / name / "egress"
        assert state.is_dir() and list(state.iterdir()) == []
        await workspace.aclose()
    finally:
        await podman.close()
    assert egress.ended and egress.process.returncode is not None
    assert not state.exists()


async def test_an_ended_attempt_is_signed_nothing(tmp_path: Path) -> None:
    sent: list[bytes] = []

    class Stdin:
        def write(self, data: bytes) -> None:
            sent.append(data)

        def is_closing(self) -> bool:
            return False

    class Process:
        stdin = Stdin()

    egress = EgressProcess(
        Process(),  # type: ignore[arg-type]
        EgressSettings(mode="exit", allow=("*",), exit="192.0.2.1:4750", pin=PIN),
        "tau-sandbox-1-2-ab",
        (tmp_path / "log").open("a"),
        tmp_path / "log",
        ca=tmp_path,
        openssl="/nonexistent/openssl",
    )
    egress.ended = True
    await egress._sign({"event": "csr", "id": 3, "request": "PEM"})
    assert [json.loads(line) for line in sent] == [{"id": 3, "refused": "the attempt has ended"}]
    assert egress.signed == 0


def test_the_log_is_the_users_alone_and_moved_aside_when_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "sandbox" / LOG_NAME
    with open_log(path) as log:
        log.write("x" * 100)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.chmod(0o644)
    monkeypatch.setattr(sandbox_egress, "LOG_MAX_BYTES", 100)
    with open_log(path) as log:
        log.write("y")
    assert path.read_text() == "y" and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert (tmp_path / "sandbox" / (LOG_NAME + ".1")).read_text() == "x" * 100
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(OSError):
        open_log(tmp_path / "link")


def test_what_the_proxy_says_is_logged_at_a_rate_and_the_rest_counted(tmp_path: Path) -> None:
    class Process:
        stdin = None

    path = tmp_path / "log"
    egress = EgressProcess(
        Process(),  # type: ignore[arg-type]
        EgressSettings(mode="local", allow=("*",)),
        "tau-sandbox-1-2-ab",
        open_log(path),
        path,
    )
    for _ in range(5 * LINES_BURST):
        egress._note({"event": "connection", "to": "pypi.org"})
    egress._note({"event": "capped", "limitMb": 1})
    egress.log.close()
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert LINES_BURST <= len(lines) - 1 < LINES_BURST + 10
    assert lines[-1]["event"] == "capped"
    assert lines[-1]["dropped"] == 5 * LINES_BURST - (len(lines) - 1)


async def test_a_proxy_that_ends_while_the_sandbox_runs_is_warned_of(
    short_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    started = Started(monkeypatch)
    podman = EgressContainers()
    try:
        workspace = await _start(short_path, podman, LOCAL)
        (egress,) = started.processes
        with caplog.at_level(logging.WARNING, logger=sandbox_egress.__name__):
            egress.process.kill()
            assert egress._reader is not None
            await asyncio.wait_for(asyncio.shield(egress._reader), 10)
        assert "egress proxy ended" in caplog.text
        assert "cannot reach the network" in caplog.text
        caplog.clear()
        await workspace.aclose()
    finally:
        await podman.close()
    assert "egress proxy ended" not in caplog.text
