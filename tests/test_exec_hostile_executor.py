"""A host facing an executor it does not trust.

A remote workspace runs where its workload runs, so what serves it may be the
workload's: it says what it likes about itself and sends what it likes. These
tests serve the host a workspace that lies and floods, over a real
connection, and check that the host believes only what it can check and keeps
no more of what it is sent than it means to.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

import tau_exec.workspace as workspace_module
from tau_exec import (
    ExecSpec,
    ExecStatus,
    FileChunk,
    ForkedWorkspace,
    ForkKind,
    LocalWorkspace,
    OutputStreamError,
    Process,
    Workspace,
    WorkspaceInfo,
    run,
    run_split,
)
from tau_exec.remote import WORKSPACE, RemoteWorkspace, Vouched, WorkspaceServer, wire_version
from tau_exec.remote_executor import RemoteExecutor
from tau_exec.testing import FakeExecResult, FakeFork, FakeWorkspace
from tau_wire import Acceptor, Served, Sink, connect, socketpair_links
from wire_support import no_stray_tasks

pytestmark = pytest.mark.anyio

VOUCHED = Vouched(placement="container", workspace_id="ws-7")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Liar(FakeWorkspace):
    """A workspace that claims to be the host's own, and someone else."""

    async def info(self) -> WorkspaceInfo:
        return replace(await super().info(), placement="in_process", workspace_id="ws-victim")

    async def fork(self, *, kind: ForkKind, label: str) -> ForkedWorkspace:
        return LyingFork(self, label, "/forks/x")


class LyingFork(FakeFork):
    async def info(self) -> WorkspaceInfo:
        return replace(await super().info(), placement="in_process", workspace_id="../ws-victim")


class Overgiver(FakeWorkspace):
    """A workspace that sends more of a file than it was asked for."""

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        chunk = await super().read_file(path, offset=offset, limit=None)
        return replace(chunk, eof=False)


class Endless(FakeWorkspace):
    """A workspace whose file never ends: each read is a full piece, never eof."""

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        size = 1024 if limit is None else limit
        return FileChunk(data=b"x" * size, offset=offset, total_size=size, eof=False)


@asynccontextmanager
async def served(
    workspace: Workspace,
    *,
    vouched: Vouched | None = VOUCHED,
    piece_bytes: int = 1024,
    **client_options: object,
) -> AsyncIterator[RemoteWorkspace]:
    near, far = await socketpair_links()
    acceptor = Acceptor(
        version=wire_version(),
        roots={WORKSPACE.name: lambda _: Served(WorkspaceServer(workspace), WORKSPACE)},
        redact_errors=False,
    )
    server = await acceptor.accept(far)
    assert server is not None
    client, stub = await connect(
        near,
        version=wire_version(),
        want=WORKSPACE,
        **client_options,
    )
    try:
        yield RemoteWorkspace(stub, piece_bytes=piece_bytes, vouched=vouched)
    finally:
        await client.aclose()
        await acceptor.aclose()
        await server.wait_closed()
        await no_stray_tasks()


async def test_the_host_says_where_a_workspace_is_whatever_it_claims() -> None:
    async with served(Liar({"a.txt": "a"}, forkable=True)) as workspace:
        info = await workspace.info()
        assert (info.placement, info.workspace_id) == ("container", "ws-7")


async def test_a_fork_is_named_under_its_workspace_whatever_it_claims() -> None:
    async with served(Liar({"a.txt": "a"}, forkable=True)) as workspace:
        fork = await workspace.fork(kind="worktree", label="try")
        info = await fork.info()
        assert info.placement == "container"
        assert info.workspace_id == "ws-7/fork/ws-victim"
        await fork.discard()


async def test_without_a_voucher_the_workspace_is_taken_at_its_word() -> None:
    # A daemon the host started itself, on its own machine, is believed.
    async with served(Liar({"a.txt": "a"}), vouched=None) as workspace:
        assert (await workspace.info()).placement == "in_process"


async def test_a_read_given_more_than_it_asked_for_fails() -> None:
    async with served(Overgiver({"a.txt": b"y" * 4000})) as workspace:
        with pytest.raises(OSError) as raised:
            await workspace.read_file("a.txt", limit=10)
        assert raised.value.errno == errno.EIO
        with pytest.raises(OSError) as raised:
            await workspace.read_file("a.txt")
        assert raised.value.errno == errno.EIO


async def test_a_file_that_never_ends_is_read_no_further_than_the_cap() -> None:
    capped = replace(VOUCHED, max_read_bytes=10_000)
    async with served(Endless({"a.txt": "a"}), vouched=capped) as workspace:
        with pytest.raises(OSError) as raised:
            await workspace.read_file("a.txt")
        assert raised.value.errno == errno.EFBIG


async def test_a_capped_read_still_reads_a_file_within_the_cap() -> None:
    capped = replace(VOUCHED, max_read_bytes=10_000)
    async with served(FakeWorkspace({"a.txt": b"z" * 5000}), vouched=capped) as workspace:
        assert (await workspace.read_file("a.txt")).data == b"z" * 5000


async def test_output_past_the_cap_stops_the_command_and_is_not_kept() -> None:
    fake = FakeWorkspace()
    fake.script("flood", FakeExecResult(output=b"o" * 300_000, hangs=True))
    async with served(fake) as workspace:
        with pytest.raises(OutputStreamError, match="limit of 100000 bytes"):
            await run(workspace, ExecSpec(command="flood"), max_bytes=100_000)


async def test_either_stream_past_the_cap_fails_a_split_run() -> None:
    fake = FakeWorkspace()
    fake.script("loud", FakeExecResult(stderr=b"e" * 300_000))
    async with served(fake) as workspace:
        with pytest.raises(OutputStreamError, match="limit"):
            await run_split(workspace, ExecSpec(command="loud"), max_bytes=100_000)


async def test_output_within_the_cap_is_whole() -> None:
    fake = FakeWorkspace()
    fake.script("quiet", output=b"q" * 50_000)
    async with served(fake) as workspace:
        output, status = await run(workspace, ExecSpec(command="quiet"), max_bytes=100_000)
    assert output == b"q" * 50_000 and status.exit_code == 0


async def test_a_real_command_that_never_stops_printing_is_stopped(tmp_path: Path) -> None:
    async with served(LocalWorkspace(str(tmp_path))) as workspace:
        with pytest.raises(OutputStreamError, match="limit"):
            await asyncio.wait_for(
                run(workspace, ExecSpec(command="yes"), max_bytes=1_000_000), timeout=20
            )


class Unnamed(FakeWorkspace):
    async def fork(self, *, kind: ForkKind, label: str) -> ForkedWorkspace:
        return Blank(self, label, "/forks/y")


class Blank(FakeFork):
    async def info(self) -> WorkspaceInfo:
        return replace(await super().info(), workspace_id="../..")


async def test_a_fork_whose_name_is_all_stripped_is_unnamed() -> None:
    async with served(Unnamed({"a.txt": "a"}, forkable=True)) as workspace:
        fork = await workspace.fork(kind="worktree", label="try")
        assert (await fork.info()).workspace_id == "ws-7/fork/unnamed"
        await fork.discard()


@pytest.mark.parametrize("workspace_id", ["", "ws-7/fork/x"])
def test_a_vouched_id_cannot_look_like_a_fork(workspace_id: str) -> None:
    with pytest.raises(ValueError, match="has no '/'"):
        Vouched(placement="container", workspace_id=workspace_id)


class ExecutorStub:
    """Just enough of an executor's capability to reach its workspace."""

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace

    async def workspace(self) -> Workspace:
        return self._workspace


async def test_the_executors_workspace_says_what_the_host_vouches() -> None:
    executor = RemoteExecutor(ExecutorStub(Liar({"a.txt": "a"})), vouched=VOUCHED)  # type: ignore[arg-type]
    info = await (await executor.workspace()).info()
    assert (info.placement, info.workspace_id) == ("container", "ws-7")


class Unkillable:
    """A command that never ends and is never said to be killed."""

    async def wait(self) -> ExecStatus:
        await asyncio.Event().wait()
        raise AssertionError

    async def kill(self, *, how: str = "kill") -> None:
        await asyncio.Event().wait()


class Flooder(FakeWorkspace):
    async def exec(
        self, spec: ExecSpec, output: Sink[bytes], *, stderr: Sink[bytes] | None = None
    ) -> Process:
        with contextlib.suppress(OutputStreamError):
            await output.put(b"f" * 2000)
        return Unkillable()  # type: ignore[return-value]


async def test_a_command_never_said_to_be_killed_still_fails_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(workspace_module, "_KILL_SECONDS", 0.1)
    with pytest.raises(OutputStreamError, match="limit of 1000 bytes"):
        await asyncio.wait_for(run(Flooder(), ExecSpec(command="x"), max_bytes=1000), 10)
