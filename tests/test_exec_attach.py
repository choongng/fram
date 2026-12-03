"""`attach`: a workspace in an executor the host did not start as a process.

The executor here is served in this process over a socket pair, standing in
for one reached through a bridge. The workspace over it is the same as over a
daemon the host started: the peer says how it ended, and a call that finds it
gone fails, after which the next call opens a new one.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from tau_coding.events import WorkspaceRestartedEvent
from tau_exec import ExecSpec, WsPath, run
from tau_exec.daemon import WorkspaceOptions, serve_daemon
from tau_exec.launcher import (
    ExecutorProcessGone,
    LaunchError,
    LocalProcessWorkspace,
    WorkspaceRestart,
    attach,
)
from tau_exec.remote import Vouched
from tau_wire import Acceptor, Connection, Link, socketpair_links

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Peer:
    """An executor the test ends when it likes."""

    def __init__(self, number: int, server: Connection | None) -> None:
        self.number = number
        self.server = server
        self.ended = False
        self.stopped = False

    @property
    def name(self) -> str:
        return f"the remote executor #{self.number}"

    @property
    def pid(self) -> int | None:
        return None

    @property
    def note(self) -> str:
        return ""

    def describe_exit(self, when: str = "") -> str:
        return f"{self.name} {'ended' if self.ended else 'is no longer answering'}{when}"

    async def settle(self, seconds: float) -> None:
        return None

    async def stop(self, seconds: float) -> None:
        self.stopped = True
        self.ended = True
        if self.server is not None:
            await self.server.aclose()

    async def end(self) -> None:
        self.ended = True
        assert self.server is not None
        await self.server.aclose()


class Executors:
    """Opens executors served in this process, as a bridge would reach them."""

    def __init__(self, *, silent: bool = False) -> None:
        self.acceptor: Acceptor = serve_daemon()
        self.peers: list[Peer] = []
        self.silent = silent
        self.unanswered: list[Link] = []

    async def open(self) -> tuple[Link, Peer]:
        near, far = await socketpair_links()
        server = None
        if self.silent:
            self.unanswered.append(far)
        else:
            server = await self.acceptor.accept(far)
        peer = Peer(len(self.peers) + 1, server)
        self.peers.append(peer)
        return near, peer


def _options(tmp_path: Path) -> WorkspaceOptions:
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    return WorkspaceOptions(root=WsPath(str(root)), state_dir=WsPath(str(tmp_path / "state")))


@asynccontextmanager
async def attached(
    tmp_path: Path, executors: Executors, **options: object
) -> AsyncIterator[LocalProcessWorkspace]:
    workspace = await attach(executors.open, _options(tmp_path), **options)  # type: ignore[arg-type]
    try:
        yield workspace
    finally:
        await workspace.aclose()
        await executors.acceptor.aclose()


async def test_an_attached_workspace_runs_commands_and_says_what_the_host_vouches(
    tmp_path: Path,
) -> None:
    executors = Executors()
    vouched = Vouched(placement="container", workspace_id="ws-7")
    async with attached(tmp_path, executors, vouched=vouched) as workspace:
        output, status = await run(workspace, ExecSpec(command="echo hi"))
        info = await workspace.info()
    assert (output, status.exit_code) == (b"hi\n", 0)
    assert (info.placement, info.workspace_id) == ("container", "ws-7")
    assert workspace.pid is None and workspace.returncode is None
    assert executors.peers[0].stopped


async def test_a_call_cut_off_by_the_executor_ending_fails_and_the_next_opens_another(
    tmp_path: Path,
) -> None:
    executors = Executors()
    restarts: list[WorkspaceRestart] = []
    async with attached(tmp_path, executors) as workspace:
        workspace.add_restart_listener(restarts.append)
        running = asyncio.ensure_future(run(workspace, ExecSpec(command="sleep 30")))
        await asyncio.sleep(0.3)
        await executors.peers[0].end()

        with pytest.raises(ExecutorProcessGone, match="the remote executor #1 ended"):
            await running
        assert (await workspace.stat(".")) is not None

    assert len(executors.peers) == 2
    assert [(r.pid, r.restarts) for r in restarts] == [(None, 1)]
    assert restarts[0].ended.startswith("the remote executor #1 ended")


async def test_an_executor_known_to_have_ended_is_replaced_before_the_call(
    tmp_path: Path,
) -> None:
    executors = Executors()
    async with attached(tmp_path, executors) as workspace:
        await executors.peers[0].end()
        assert (await workspace.stat(".")) is not None
    assert len(executors.peers) == 2


async def test_an_executor_that_never_answers_is_stopped_and_the_attach_fails(
    tmp_path: Path,
) -> None:
    executors = Executors(silent=True)
    with pytest.raises(LaunchError, match="#1 did not answer within 0.2 seconds"):
        await attach(executors.open, _options(tmp_path), start_seconds=0.2)
    assert executors.peers[0].stopped
    await executors.acceptor.aclose()


async def test_the_connection_is_held_to_the_caps_it_is_given(tmp_path: Path) -> None:
    executors = Executors()
    caps = {"max_stream_bytes": 1 << 20}
    async with attached(tmp_path, executors, connection_options=caps) as workspace:
        assert workspace._current.connection.max_stream_bytes == 1 << 20
        await asyncio.sleep(0)


class Unreachable(Executors):
    """Opens one executor, then can no longer reach any."""

    def __init__(self) -> None:
        super().__init__()
        self.tries = 0

    async def open(self) -> tuple[Link, Peer]:
        self.tries += 1
        if self.tries > 1:
            raise ConnectionRefusedError(111, "Connection refused")
        return await super().open()


async def test_an_executor_that_cannot_be_reached_again_counts_against_the_restart_limit(
    tmp_path: Path,
) -> None:
    executors = Unreachable()
    async with attached(tmp_path, executors, restart_limit=2) as workspace:
        await executors.peers[0].end()
        for _ in range(4):
            with pytest.raises(ExecutorProcessGone):
                await workspace.stat(".")
    # Two more tries, then it gave up and stopped trying.
    assert executors.tries == 3


async def test_an_executor_unreachable_at_first_is_a_launch_error(tmp_path: Path) -> None:
    async def refused() -> tuple[Link, Peer]:
        raise ConnectionRefusedError(111, "Connection refused")

    with pytest.raises(LaunchError, match="could not be reached: .*refused"):
        await attach(refused, _options(tmp_path))


class Stubborn(Peer):
    async def stop(self, seconds: float) -> None:
        self.stopped = True
        raise RuntimeError("cannot stop it")


async def test_a_peer_that_cannot_be_stopped_does_not_hide_why_the_attach_failed(
    tmp_path: Path,
) -> None:
    executors = Executors(silent=True)

    async def open_stubborn() -> tuple[Link, Peer]:
        link, _ = await executors.open()
        peer = Stubborn(1, None)
        executors.peers.append(peer)
        return link, peer

    with pytest.raises(LaunchError, match="did not answer"):
        await attach(open_stubborn, _options(tmp_path), start_seconds=0.2)
    assert executors.peers[-1].stopped
    for link in executors.unanswered:
        await link.close()
    await executors.acceptor.aclose()


def test_a_restart_with_no_process_says_so() -> None:
    event = WorkspaceRestartedEvent(pid=None, restarts=1, ended="it ended")
    assert "started a new executor" in event.status_text
