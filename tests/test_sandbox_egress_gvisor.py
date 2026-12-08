"""The sandbox's egress in a real gVisor sandbox: pip through the proxy, and what it refuses.

Skipped as `test_sandbox_gvisor` is, and, since it installs from PyPI, when
PyPI cannot be reached from here.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths
from tau_coding.sandbox.egress import LOG_NAME, authority
from tau_egress import certs
from tau_egress.policy import read_local_routes
from test_sandbox_gvisor import HOME, _containers, _missing

pytestmark = pytest.mark.anyio


def _offline() -> str | None:
    try:
        socket.create_connection(("pypi.org", 443), timeout=5).close()
    except OSError as error:
        return f"PyPI cannot be reached from here ({error})"
    return None


_why = _missing() or _offline()
if _why is not None:
    pytest.skip(_why, allow_module_level=True)

OPENSSL = shutil.which("openssl")
PIP = "python3 -m pip install --no-cache-dir --disable-pip-version-check --target /tmp/site"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def base() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="tau-sandbox-test-"))
    yield path
    subprocess.run(["podman", "unshare", "rm", "-rf", str(path)], check=False)
    shutil.rmtree(path, ignore_errors=True)


@asynccontextmanager
async def _session(base: Path, egress: dict[str, Any]) -> AsyncIterator[Any]:
    project = base / "project"
    project.mkdir(exist_ok=True)
    home = base / "home-tau"
    home.mkdir(exist_ok=True)
    (home / "settings.json").write_text(json.dumps({"sandbox": {"egress": egress}}))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(base / "session.jsonl"),
            cwd=project,
            resource_paths=TauResourcePaths(
                root=home, cwd=project, agents_root=base / "home-agents"
            ),
            workspace_placement="sandbox",
        )
    )
    bash = next(tool for tool in session.tools if tool.name == "bash")

    async def run(command: str) -> str:
        result = await bash.execute("call", {"description": "Testing", "command": command})
        return result.text

    try:
        yield run
    finally:
        await session.aclose()
    assert _containers(home) == []


def _lan_address() -> str | None:
    """An address on one of this machine's private IPv4 networks, if it has one."""
    for network in read_local_routes():
        if (
            network.version == 4
            and network.is_private
            and not network.is_loopback
            and network.num_addresses > 1
        ):
            return str(network.network_address + 1)
    return None


def _nearby(name: str) -> list[str]:
    """The networks around `name`'s addresses now: a CDN's next answer is in them."""
    found = {info[4][0] for info in socket.getaddrinfo(name, 443, type=socket.SOCK_STREAM)}
    return sorted(
        str(ipaddress.ip_network(f"{a}/{24 if ':' not in a else 48}", strict=False)) for a in found
    )


def _proxied(host: str, port: int = 443) -> str:
    """A CONNECT through the sandbox's proxy, by hand, printing the status code."""
    script = (
        "import os, socket, urllib.parse; "
        "p = urllib.parse.urlsplit(os.environ['HTTPS_PROXY']); "
        "s = socket.create_connection((p.hostname, p.port), timeout=30); "
        f"s.sendall(b'CONNECT {host}:{port} HTTP/1.1\\r\\nHost: {host}:{port}\\r\\n\\r\\n'); "
        "print(s.recv(200).split()[1].decode())"
    )
    return f'python3 -c "{script}"'


async def test_pip_installs_through_local_egress_and_nothing_local_is_reached(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", HOME)
    lan = _lan_address()
    egress = {
        "mode": "local",
        "allow": ["registries", "example.com"],
        "deny": _nearby("example.com"),
        "maxMb": 256,
    }
    async with _session(base, egress) as run:
        installed = await run(f"{PIP} six 2>&1 | tail -2; ls /tmp/site")
        assert "Successfully installed six" in installed, installed

        # Still no network of its own.
        direct = await run(
            "python3 -c \"import socket; socket.create_connection(('151.101.0.223', 443),"
            ' timeout=3)" 2>&1 | tail -1'
        )
        assert "unreachable" in direct.lower(), direct

        # This machine's LAN and loopback by address; a port, a name not
        # allowed, and an allowed name whose addresses are denied.
        if lan is not None:
            assert await run(_proxied(lan)) == "403\n"
        assert await run(_proxied("[::1]")) == "403\n"
        assert await run(_proxied("pypi.org", 22)) == "403\n"
        assert await run(_proxied("example.org")) == "403\n"
        assert await run(_proxied("example.com")) == "502\n"

    logged = (base / "home-tau" / "sandbox" / LOG_NAME).read_text()
    assert '"to":"pypi.org"' in logged.replace(" ", "")
    assert lan is None or lan not in logged


@pytest.mark.skipif(OPENSSL is None, reason="needs the openssl command")
async def test_pip_installs_through_an_exit(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", HOME)
    assert OPENSSL is not None
    home = base / "home-tau"
    ca = authority(home)
    certs.init_ca(ca, OPENSSL)
    exit_dir = base / "exit"
    pin = certs.init_exit(exit_dir, OPENSSL)
    shutil.copy(ca / certs.CA_CERT, exit_dir / certs.CA_CERT)
    config = exit_dir / "exit.json"
    config.write_text(
        json.dumps({"allow": ["registries"], "listen": "127.0.0.1:0", "directory": str(exit_dir)})
    )
    exit_process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-m", "tau_egress", "exit", "--config", str(config),
        env={}, cwd="/", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    assert exit_process.stdout is not None
    said: list[dict[str, Any]] = []
    try:
        listening = json.loads(await asyncio.wait_for(exit_process.stdout.readline(), 30))
        egress = {
            "mode": "exit",
            "allow": ["registries"],
            "exit": f"127.0.0.1:{listening['port']}",
            "pin": pin,
            "untrusted": True,
            "certHours": 1,
        }
        async with _session(base, egress) as run:
            (container,) = _containers(home)
            installed = await run(f"{PIP} six 2>&1 | tail -2")
            assert "Successfully installed six" in installed, installed
            assert await run(_proxied("10.0.0.1")) == "403\n"
    finally:
        exit_process.terminate()
        out, _ = await exit_process.communicate()
        said = [json.loads(line) for line in out.splitlines() if line.startswith(b"{")]
    connections = [e for e in said if e.get("event") == "connection"]
    assert connections and {e["attempt"] for e in connections} == {container}
    assert all(e["to"] in ("pypi.org", "files.pythonhosted.org") for e in connections)
