"""`tau-exec`: the daemon that serves an executor and its workspace.

Most cases serve a `Daemon` in this process over a socketpair; the last ones
start the real program, on an inherited descriptor and on a Unix socket.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import stat
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from tau_exec import ExecSpec, ListSink, ModelHints, TextPart, ToolCallContext, WsPath
from tau_exec.daemon import (
    DAEMON,
    DaemonCalls,
    WorkspaceOptions,
    main,
    serve_daemon,
    serve_descriptor,
)
from tau_exec.remote import RemoteWorkspace, wire_version
from tau_exec.remote_executor import RemoteExecutor
from tau_wire import (
    Connection,
    RemoteError,
    connect,
    open_unix_link,
    socket_link,
    socketpair_links,
)
from wire_support import eventually

pytestmark = pytest.mark.anyio

DAEMON_START_SECONDS = 30.0
HINTS = ModelHints(accepts_images=True, max_image_bytes=None, keep_copy_over_bytes=10**9)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def daemon() -> AsyncIterator[DaemonCalls]:
    acceptor = serve_daemon()
    near, far = await socketpair_links()
    await acceptor.accept(far)
    connection, root = await connect(near, version=wire_version(), want=DAEMON)
    yield root
    await connection.aclose()
    await acceptor.aclose()


def _options(tmp_path: Path, **overrides: object) -> WorkspaceOptions:
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    fields: dict[str, object] = {
        "root": WsPath(str(root)),
        "state_dir": WsPath(str(tmp_path / "state")),
    }
    fields.update(overrides)
    return WorkspaceOptions(**fields)  # type: ignore[arg-type]


async def _call(executor: RemoteExecutor, tool: str, **arguments: object) -> str:
    ctx = ToolCallContext(workspace=await executor.workspace(), tool_call_id="call-1", hints=HINTS)
    outcome = await executor.call_tool(tool, arguments, ctx)
    return "".join(part.text for part in outcome.content if isinstance(part, TextPart))


async def test_open_publishes_the_builtin_tools_over_the_root(
    daemon: DaemonCalls, tmp_path: Path
) -> None:
    host = await daemon.open(_options(tmp_path))
    executor = RemoteExecutor(await host.executor())

    assert [spec.name for spec in await executor.tool_specs()] == ["read", "write", "edit", "bash"]
    await _call(executor, "write", path="hello.txt", content="hello\n")
    assert (tmp_path / "project" / "hello.txt").read_text() == "hello\n"
    assert "hello" in await _call(executor, "read", path="hello.txt")
    info = await (await executor.workspace()).info()
    assert info.root == str(tmp_path / "project")


async def test_the_bash_tool_takes_the_options_shell_prefix(
    daemon: DaemonCalls, tmp_path: Path
) -> None:
    host = await daemon.open(_options(tmp_path, shell_command_prefix="TAU_PREFIXED=yes"))
    executor = RemoteExecutor(await host.executor())

    assert "yes" in await _call(executor, "bash", command="echo $TAU_PREFIXED")


async def test_the_bash_tool_runs_with_the_calls_environment(
    daemon: DaemonCalls, tmp_path: Path
) -> None:
    host = await daemon.open(_options(tmp_path))
    executor = RemoteExecutor(await host.executor())
    workspace = await executor.workspace()

    async def echo(env: dict[str, str]) -> str:
        ctx = ToolCallContext(workspace=workspace, tool_call_id="c", hints=HINTS, env=env)
        outcome = await executor.call_tool("bash", {"command": "echo ${TAU_CALL_ENV-unset}"}, ctx)
        return "".join(part.text for part in outcome.content if isinstance(part, TextPart))

    assert "from-the-loop" in await echo({"TAU_CALL_ENV": "from-the-loop"})
    assert "unset" in await echo({})


async def test_closing_the_host_stops_its_commands(daemon: DaemonCalls, tmp_path: Path) -> None:
    host = await daemon.open(_options(tmp_path))
    executor = RemoteExecutor(await host.executor())
    workspace = await executor.workspace()
    assert isinstance(workspace, RemoteWorkspace)
    process = await workspace.exec(ExecSpec(command="sleep 30"), ListSink())

    await workspace.aclose()
    await executor.aclose()
    await host.aclose()

    assert (await asyncio.wait_for(process.wait(), 10)) != 0


async def test_a_peer_of_another_build_is_refused() -> None:
    acceptor = serve_daemon()
    near, far = await socketpair_links()
    await acceptor.accept(far)
    try:
        with pytest.raises(RemoteError) as caught:
            await connect(near, version="src-other", want=DAEMON)
        assert caught.value.code == "version_mismatch"
    finally:
        await acceptor.aclose()


# -- the program --------------------------------------------------------------


def test_the_program_needs_a_descriptor_or_a_socket(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main([])
    assert "--fd" in capsys.readouterr().err


async def _start(*arguments: str, pass_fds: tuple[int, ...] = ()) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tau_exec.daemon",
        *arguments,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        pass_fds=pass_fds,
    )


async def _reap(process: asyncio.subprocess.Process) -> int:
    try:
        return await asyncio.wait_for(process.wait(), 10)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def _write_and_read_back(connection: Connection, root: DaemonCalls, tmp_path: Path) -> None:
    host = await root.open(_options(tmp_path))
    executor = RemoteExecutor(await host.executor())
    await _call(executor, "write", path="a.txt", content="from the daemon\n")
    assert (tmp_path / "project" / "a.txt").read_text() == "from the daemon\n"
    assert "from the daemon" in await _call(executor, "read", path="a.txt")
    await connection.aclose()


async def test_on_a_descriptor_it_serves_one_connection_and_exits(tmp_path: Path) -> None:
    ours, theirs = socket.socketpair()
    try:
        process = await _start("--fd", str(theirs.fileno()), pass_fds=(theirs.fileno(),))
    finally:
        theirs.close()
    try:
        connection, root = await connect(
            await socket_link(ours),
            version=wire_version(),
            want=DAEMON,
            handshake_seconds=DAEMON_START_SECONDS,
        )
        await _write_and_read_back(connection, root, tmp_path)
    finally:
        status = await _reap(process)
    assert status == 0


async def test_the_inherited_descriptor_is_not_passed_on(tmp_path: Path) -> None:
    ours, theirs = socket.socketpair()
    theirs.set_inheritable(True)
    fd = theirs.detach()
    served = asyncio.create_task(serve_descriptor(fd))
    try:
        connection, _ = await connect(await socket_link(ours), version=wire_version(), want=DAEMON)
        assert not os.get_inheritable(fd)
        await connection.aclose()
        await asyncio.wait_for(served, 10)
    finally:
        served.cancel()


async def test_on_a_socket_it_serves_connections_until_terminated(tmp_path: Path) -> None:
    path = tmp_path / "tau-exec.sock"
    log = tmp_path / "tau-exec.log"
    process = await _start("--socket", str(path), "--log-file", str(log), "--log-level", "INFO")
    try:
        await eventually(path.exists, timeout=DAEMON_START_SECONDS)
        assert stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0
        for _ in range(2):
            connection, root = await connect(
                await open_unix_link(str(path)), version=wire_version(), want=DAEMON
            )
            await _write_and_read_back(connection, root, tmp_path)
        process.send_signal(signal.SIGTERM)
    finally:
        status = await _reap(process)
    assert status == 0
    assert not path.exists()
    assert f"listening on {path}" in log.read_text()


async def test_on_a_socket_another_daemons_path_is_refused_and_kept(tmp_path: Path) -> None:
    path = tmp_path / "tau-exec.sock"
    first = await _start("--socket", str(path))
    try:
        await eventually(path.exists, timeout=DAEMON_START_SECONDS)
        second = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "tau_exec.daemon",
            "--socket",
            str(path),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, err = await asyncio.wait_for(second.communicate(), DAEMON_START_SECONDS)
        assert second.returncode == 1
        assert b"already listening" in err
        connection, root = await connect(
            await open_unix_link(str(path)), version=wire_version(), want=DAEMON
        )
        await _write_and_read_back(connection, root, tmp_path)
    finally:
        first.send_signal(signal.SIGTERM)
        await _reap(first)


async def test_on_a_socket_a_path_taken_over_is_not_removed(tmp_path: Path) -> None:
    path = tmp_path / "tau-exec.sock"
    process = await _start("--socket", str(path))
    other = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        await eventually(path.exists, timeout=DAEMON_START_SECONDS)
        path.unlink()
        other.bind(str(path))
        process.send_signal(signal.SIGTERM)
        assert await _reap(process) == 0
        assert path.exists()
    finally:
        other.close()
        if process.returncode is None:
            process.kill()
            await process.wait()


async def test_a_stale_socket_is_replaced(tmp_path: Path) -> None:
    path = tmp_path / "tau-exec.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(path))
    stale.close()
    process = await _start("--socket", str(path))
    try:
        await eventually(lambda: _answers(path), timeout=DAEMON_START_SECONDS)
        process.send_signal(signal.SIGTERM)
    finally:
        assert await _reap(process) == 0
    assert not path.exists()


def _answers(path: Path) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(str(path))
    except OSError:
        return False
    finally:
        probe.close()
    return True
