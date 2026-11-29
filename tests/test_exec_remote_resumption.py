"""A served workspace across the loss of a link: commands run on, or are stopped."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

from tau_exec import ExecSpec, ListSink, LocalExecutor, LocalWorkspace, ModelHints, ToolCallContext
from tau_exec.builtin_tools import register_builtin_tools
from tau_exec.remote import WORKSPACE, RemoteWorkspace, WorkspaceServer
from tau_exec.remote_executor import EXECUTOR, ExecutorServer, RemoteExecutor
from tau_wire import (
    Acceptor,
    Disconnected,
    InterfaceSpec,
    Link,
    Served,
    connect,
    socketpair_links,
)
from wire_support import eventually, no_stray_tasks

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell"),
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class ServedWorkspace:
    """A local workspace served to one resumable connection, and its links."""

    def __init__(self, root: Path, state: Path) -> None:
        root.mkdir()
        self.root = root
        self.local = LocalWorkspace(root, state_dir=state)
        self.executor = LocalExecutor(self.local)
        self.acceptor = Acceptor(
            version="test",
            roots={
                WORKSPACE.name: lambda _: Served(WorkspaceServer(self.local), WORKSPACE),
                EXECUTOR.name: lambda _: Served(ExecutorServer(self.executor), EXECUTOR),
            },
            ack_delay=0.01,
        )
        self.down = False
        self.links: list[Link] = []

    async def link(self) -> Link:
        if self.down:
            raise ConnectionRefusedError("nothing is listening")
        near, far = await socketpair_links()
        await self.acceptor.accept(far)
        self.links.append(near)
        return near

    async def open(self, grace: float) -> RemoteWorkspace:
        return RemoteWorkspace(await self.connect(WORKSPACE, grace))

    async def connect[P](self, want: InterfaceSpec[P], grace: float) -> P:
        self.client, stub = await connect(
            await self.link(),
            version="test",
            want=want,
            grace_seconds=30,
            reconnect=self.link,
            ack_delay=0.01,
            reconnect_delay=0.005,
        )
        (self.server,) = self.acceptor._resumable.values()
        self.client.grace_seconds = self.server.grace_seconds = grace
        return stub

    async def cut(self) -> None:
        self.down = True
        await self.links[-1].close()
        await eventually(lambda: not self.client.link_up and not self.server.link_up)

    async def aclose(self) -> None:
        await self.client.aclose()
        await self.acceptor.aclose()
        await self.local.aclose()
        await no_stray_tasks()


async def test_a_command_runs_on_through_a_lost_link_and_its_output_is_whole(
    tmp_path: Path,
) -> None:
    served = ServedWorkspace(tmp_path / "root", tmp_path / "state")
    workspace = await served.open(grace=30)
    output: ListSink[bytes] = ListSink()
    script = (
        "for i in $(seq 1 40); do echo line $i; sleep 0.01; done; cat gate > /dev/null; echo end"
    )
    os.mkfifo(served.root / "gate")
    process = await workspace.exec(ExecSpec(command=script), output)
    await eventually(lambda: b"line 5\n" in b"".join(output.items))

    await served.cut()
    seen = len(b"".join(output.items))
    await asyncio.sleep(0.6)
    # Nothing arrives with no link, and the command is still there, further on.
    assert len(b"".join(output.items)) == seen
    waiting = asyncio.ensure_future(process.wait())
    await asyncio.sleep(0.05)
    assert not waiting.done()
    served.down = False
    (served.root / "gate").write_text("go")

    status = await asyncio.wait_for(waiting, 20)
    assert status.exit_code == 0
    expected = "".join(f"line {number}\n" for number in range(1, 41)) + "end\n"
    assert b"".join(output.items).decode() == expected
    assert output.ended and output.error is None
    assert len(served.links) == 2
    await served.aclose()


async def test_a_command_is_stopped_when_no_link_comes_within_the_grace_period(
    tmp_path: Path,
) -> None:
    served = ServedWorkspace(tmp_path / "root", tmp_path / "state")
    workspace = await served.open(grace=0.3)
    output: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command="echo $$ > pid; exec sleep 30"), output)
    pid_file = served.root / "pid"
    await eventually(lambda: pid_file.exists() and pid_file.read_text().strip() != "")
    pid = int(pid_file.read_text())

    await served.cut()
    await asyncio.sleep(0.1)
    assert alive(pid)

    with pytest.raises(Disconnected):
        await asyncio.wait_for(process.wait(), 10)
    await asyncio.wait_for(served.server.wait_closed(), 10)
    await eventually(lambda: not alive(pid))
    assert served.acceptor._resumable == {}
    await served.aclose()


async def test_a_tool_call_survives_a_lost_link_with_nothing_for_its_caller_to_see(
    tmp_path: Path,
) -> None:
    served = ServedWorkspace(tmp_path / "root", tmp_path / "state")
    await register_builtin_tools(served.executor)
    executor = RemoteExecutor(await served.connect(EXECUTOR, grace=30))
    os.mkfifo(served.root / "gate")
    ctx = ToolCallContext(
        workspace=await executor.workspace(),
        tool_call_id="call-1",
        hints=ModelHints(accepts_images=False, max_image_bytes=None, keep_copy_over_bytes=10**9),
    )
    command = "echo before; touch started; cat gate; echo after"
    running = asyncio.ensure_future(
        executor.call_tool("bash", {"description": "Testing", "command": command}, ctx)
    )
    await eventually(lambda: (served.root / "started").exists())

    await served.cut()
    await asyncio.sleep(0.1)
    assert not running.done()
    served.down = False
    (served.root / "gate").write_text("through\n")

    outcome = await asyncio.wait_for(running, 20)
    assert not outcome.is_error
    (part,) = outcome.content
    assert part.text.split() == ["before", "through", "after"]  # type: ignore[union-attr]
    assert len(served.links) == 2
    await served.aclose()
