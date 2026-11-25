"""`RemoteExecutor` and `ExecutorServer`: an executor's tools, called over a connection."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tau_exec import (
    Executor,
    ImagePart,
    ListSink,
    LocalExecutor,
    LocalWorkspace,
    ModelHints,
    TextPart,
    ToolCallContext,
    ToolInputError,
    ToolOutcome,
    ToolSpec,
    UnknownToolError,
    Workspace,
)
from tau_exec.builtin_tools import register_builtin_tools
from tau_exec.remote import RemoteWorkspace, wire_version
from tau_exec.remote_executor import (
    EXECUTOR,
    ExecutorServer,
    RemoteExecutor,
    connect_executor,
    serve_executor,
)
from tau_exec.testing import FakeWorkspace
from tau_wire import (
    Acceptor,
    Connection,
    Disconnected,
    RemoteError,
    Served,
    connect,
    socketpair_links,
)
from wire_support import eventually, no_stray_tasks

pytestmark = pytest.mark.anyio

HINTS = ModelHints(accepts_images=True, max_image_bytes=None, keep_copy_over_bytes=10**9)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass
class Remote:
    executor: RemoteExecutor
    client: Connection
    server: Connection


@asynccontextmanager
async def remote(
    served: Executor, *, server: Mapping[str, Any] | None = None, **options: Any
) -> AsyncIterator[Remote]:
    near, far = await socketpair_links()
    acceptor = Acceptor(
        version="test",
        roots={EXECUTOR.name: lambda _: Served(ExecutorServer(served, **(server or {})), EXECUTOR)},
        **options,
    )
    accepted = await acceptor.accept(far)
    assert accepted is not None
    client, stub = await connect(near, version="test", want=EXECUTOR, **options)
    try:
        yield Remote(RemoteExecutor(stub), client, accepted)
    finally:
        await client.aclose()
        await acceptor.aclose()
        await accepted.wait_closed()
        await no_stray_tasks()


def spec(name: str, **fields: Any) -> ToolSpec:
    return ToolSpec(name=name, label=name, description=f"The {name} tool.", parameters={}, **fields)


def text(*parts: str, **fields: Any) -> ToolOutcome:
    return ToolOutcome(content=[TextPart(part) for part in parts], **fields)


async def call(
    executor: Executor,
    tool: str,
    arguments: Mapping[str, object] | None = None,
    *,
    workspace: Workspace | None = None,
    **fields: Any,
) -> ToolOutcome:
    ctx = ToolCallContext(
        workspace=workspace or await executor.workspace(),
        tool_call_id="call-1",
        hints=HINTS,
        **fields,
    )
    return await executor.call_tool(tool, arguments or {}, ctx)


# -- what an executor publishes -----------------------------------------------


async def test_the_builtin_tools_are_the_same_from_across_a_connection() -> None:
    fake = FakeWorkspace({"notes.txt": "one\ntwo\n"})
    local = LocalExecutor(fake)
    await register_builtin_tools(local)
    async with remote(local) as far:
        specs = await far.executor.tool_specs()
        prepared = await far.executor.prepare_arguments("edit", {"path": "a", "oldText": "x"})
        read = await call(far.executor, "read", {"path": "notes.txt"})
        written = await call(far.executor, "write", {"path": "new.txt", "content": "made"})
        with pytest.raises(ToolInputError) as missing:
            await call(far.executor, "read", {"path": "absent.txt"})

    assert list(specs) == list(await local.tool_specs())
    assert prepared == await local.prepare_arguments("edit", {"path": "a", "oldText": "x"})
    assert read == await call(local, "read", {"path": "notes.txt"})
    assert not written.is_error
    assert (await fake.read_file("new.txt")).data == b"made"
    # What a tool refuses is refused in the same words.
    with pytest.raises(ToolInputError) as locally:
        await call(local, "read", {"path": "absent.txt"})
    assert str(missing.value) == str(locally.value)


async def test_the_executors_workspace_is_one_remote_workspace() -> None:
    fake = FakeWorkspace({"a.txt": "hello"})
    async with remote(LocalExecutor(fake)) as far:
        workspace = await far.executor.workspace()

        assert isinstance(workspace, RemoteWorkspace)
        assert workspace is await far.executor.workspace()
        assert (await workspace.read_file("a.txt")).data == b"hello"
        await far.executor.aclose()


async def test_an_outcome_keeps_every_field() -> None:
    whole = ToolOutcome(
        content=[TextPart("seen"), ImagePart(data="aGk=", mime_type="image/png")],
        details={"lines": [1, 2.5, None, True], "nested": {"deep": "value"}},
        is_error=True,
        kept_at="/state/kept.txt",  # type: ignore[arg-type]
        terminate=True,
        added_tool_names=("later",),
    )
    local = LocalExecutor(FakeWorkspace())

    async def fixed(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        return whole

    local.register_tool(spec("fixed"), fixed)
    async with remote(local) as far:
        outcome = await call(far.executor, "fixed")

    assert outcome == ToolOutcome(
        content=list(whole.content),
        details=whole.details,
        is_error=True,
        kept_at=whole.kept_at,
        terminate=True,
        added_tool_names=("later",),
    )


# -- how a call fails ---------------------------------------------------------


async def test_failures_arrive_as_the_executor_interface_says() -> None:
    local = LocalExecutor(FakeWorkspace())

    async def refuses(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        raise ToolInputError("`path` is required.\nGive one.")

    async def breaks(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        raise RuntimeError("a bug in the tool")

    local.register_tool(spec("refuses"), refuses)
    local.register_tool(spec("breaks"), breaks)
    async with remote(local) as far:
        with pytest.raises(ToolInputError) as refused:
            await call(far.executor, "refuses")
        with pytest.raises(UnknownToolError, match="no tool named 'absent'"):
            await call(far.executor, "absent")
        with pytest.raises(UnknownToolError):
            await far.executor.prepare_arguments("absent", {})
        with pytest.raises(RemoteError) as broken:
            await call(far.executor, "breaks")
        assert len(far.client.exports) == 0

    assert str(refused.value) == "`path` is required.\nGive one."
    # A tool's bug names its type to the caller. What it said is in the executor's log.
    assert (broken.value.code, broken.value.message) == ("failed", "the call failed")
    assert broken.value.data == {"type": "RuntimeError"}


# -- the workspace a call names -----------------------------------------------


async def test_a_tool_acts_on_the_workspace_the_call_names() -> None:
    served = FakeWorkspace({"where.txt": "the executor's"})
    callers = FakeWorkspace({"where.txt": "the caller's"})
    local = LocalExecutor(served)
    seen: list[Workspace] = []

    async def where(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        seen.append(ctx.workspace)
        return text((await ctx.workspace.read_file("where.txt")).data.decode())

    local.register_tool(spec("where"), where)
    async with remote(local) as far:
        theirs = await call(far.executor, "where")
        ours = await call(far.executor, "where", workspace=callers)

    # Its own workspace reaches the tool as itself, with no connection between.
    assert seen[0] is served
    assert theirs == text("the executor's")
    # One the caller hosts is lent for the call, and reached back over the wire.
    assert isinstance(seen[1], RemoteWorkspace)
    assert ours == text("the caller's")


# -- partial outcomes ---------------------------------------------------------


async def test_partial_outcomes_arrive_in_order_before_the_call_returns() -> None:
    local = LocalExecutor(FakeWorkspace())

    async def counts(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        assert ctx.updates is not None
        for number in range(5):
            await ctx.updates.put(text(f"so far {number}"))
        return text("done")

    local.register_tool(spec("counts"), counts)
    updates: ListSink[ToolOutcome] = ListSink()
    async with remote(local) as far:
        outcome = await call(far.executor, "counts", updates=updates)
        arrived = list(updates.items)

    assert outcome == text("done")
    assert arrived == [text(f"so far {number}") for number in range(5)]
    # The sink is the caller's: an executor does not end it.
    assert not updates.ended


async def test_a_call_without_an_update_sink_gives_the_tool_none() -> None:
    local = LocalExecutor(FakeWorkspace())

    async def asks(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        return text(str(ctx.updates is None), ctx.tool_call_id, str(ctx.hints == HINTS))

    local.register_tool(spec("asks"), asks)
    async with remote(local) as far:
        assert await call(far.executor, "asks") == text("True", "call-1", "True")


async def test_a_partial_outcome_too_large_for_a_frame_is_dropped() -> None:
    local = LocalExecutor(FakeWorkspace())

    async def chatty(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        assert ctx.updates is not None
        await ctx.updates.put(text("small"))
        await ctx.updates.put(text("x" * 10_000))
        await ctx.updates.put(text("small again"))
        return text("done")

    local.register_tool(spec("chatty"), chatty)
    updates: ListSink[ToolOutcome] = ListSink()
    async with remote(local, max_frame=4096) as far:
        outcome = await call(far.executor, "chatty", updates=updates)

    assert outcome == text("done")
    assert updates.items == [text("small"), text("small again")]


# -- large outcomes -----------------------------------------------------------


async def test_an_outcome_too_large_for_a_frame_arrives_as_a_stream() -> None:
    large = text("0123456789abcdef" * 4096, "tail", details={"size": 65536})
    local = LocalExecutor(FakeWorkspace())

    async def big(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        return large

    local.register_tool(spec("big"), big)
    async with remote(local, max_frame=16384) as far:
        outcome = await call(far.executor, "big")
        assert len(far.client.exports) == 0

    assert outcome == large

    async with remote(local, server={"inline_outcome_bytes": 100}) as far:
        far.executor._max_outcome_bytes = 1000
        with pytest.raises(ValueError, match="1000 bytes"):
            await call(far.executor, "big")


# -- stopping a call ----------------------------------------------------------


class Tools:
    """Tools that wait, and record how they were stopped."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.log: list[str] = []
        self.release = asyncio.Event()

    async def listens(self, arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        self.started.set()
        await ctx.cancel.wait()
        self.log.append("asked to stop")
        return text("what there was so far")

    async def ignores(self, arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        self.started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.log.append(f"cancelled, signal set: {ctx.cancel.is_set()}")
            raise
        return text("never")

    async def finishes(self, arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        self.started.set()
        await ctx.cancel.wait()
        self.log.append("asked to stop")
        await self.release.wait()
        return text("finished anyway")

    def executor(self) -> LocalExecutor:
        local = LocalExecutor(FakeWorkspace())
        local.register_tool(spec("listens"), self.listens)
        local.register_tool(spec("ignores"), self.ignores)
        local.register_tool(spec("finishes", abort_on_cancel=False), self.finishes)
        return local


async def begin(far: Remote, tools: Tools, tool: str) -> tuple[ToolCallContext, asyncio.Task[Any]]:
    ctx = ToolCallContext(
        workspace=await far.executor.workspace(), tool_call_id="call-1", hints=HINTS
    )
    running = asyncio.ensure_future(far.executor.call_tool(tool, {}, ctx))
    await asyncio.wait_for(tools.started.wait(), 10)
    return ctx, running


async def test_a_tool_that_answers_its_signal_returns_what_it_has() -> None:
    tools = Tools()
    async with remote(tools.executor()) as far:
        ctx, running = await begin(far, tools, "listens")

        ctx.cancel.set()

        assert await asyncio.wait_for(running, 10) == text("what there was so far")
    assert tools.log == ["asked to stop"]


async def test_a_tool_that_ignores_its_signal_is_cancelled_after_the_grace() -> None:
    tools = Tools()
    async with remote(tools.executor(), server={"cancel_grace": 0.05}) as far:
        ctx, running = await begin(far, tools, "ignores")

        ctx.cancel.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 10)
        assert running.cancelled()
    assert tools.log == ["cancelled, signal set: True"]


async def test_a_tool_that_is_left_to_finish_is_not_cut_short() -> None:
    tools = Tools()
    async with remote(tools.executor(), server={"cancel_grace": 0.01}) as far:
        ctx, running = await begin(far, tools, "finishes")

        ctx.cancel.set()
        await eventually(lambda: tools.log == ["asked to stop"])
        await asyncio.sleep(0.1)
        assert not running.done()
        tools.release.set()

        assert await asyncio.wait_for(running, 10) == text("finished anyway")


async def test_cancelling_the_calling_task_stops_the_tool() -> None:
    tools = Tools()
    async with remote(tools.executor(), server={"cancel_grace": 0.05}) as far:
        _, running = await begin(far, tools, "ignores")

        running.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 10)
        await eventually(lambda: bool(tools.log))
    assert tools.log == ["cancelled, signal set: True"]


async def test_a_connection_that_ends_stops_the_tools_it_was_running() -> None:
    tools = Tools()
    async with remote(tools.executor()) as far:
        _, running = await begin(far, tools, "ignores")

        await far.server.aclose()

        with pytest.raises(Disconnected):
            await asyncio.wait_for(running, 10)
    assert tools.log == ["cancelled, signal set: False"]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
@pytest.mark.parametrize("ending", ["caller closes", "link lost"])
async def test_a_connection_that_ends_during_bash_leaves_no_process(
    tmp_path: Path, ending: str
) -> None:
    workspace = LocalWorkspace(tmp_path / "root", state_dir=tmp_path / "state")
    (tmp_path / "root").mkdir()
    local = LocalExecutor(workspace)
    await register_builtin_tools(local)
    near, far = await socketpair_links()
    acceptor = serve_executor(local)
    server = await acceptor.accept(far)
    assert server is not None
    client, executor = await connect_executor(near)
    command = "echo $$ > pid; exec sleep 30"

    running = asyncio.ensure_future(call(executor, "bash", {"command": command}))
    pid_file = tmp_path / "root" / "pid"
    await eventually(lambda: pid_file.exists() and pid_file.read_text().strip() != "")
    pid = int(pid_file.read_text())
    assert alive(pid)

    if ending == "caller closes":
        await client.aclose()
    else:
        await far.close()

    with pytest.raises(Disconnected):
        await asyncio.wait_for(running, 10)
    await eventually(lambda: not alive(pid))
    await client.aclose()
    await acceptor.aclose()
    await server.wait_closed()
    await workspace.aclose()
    await no_stray_tasks()


async def test_two_builds_do_not_talk() -> None:
    near, far = await socketpair_links()
    acceptor = serve_executor(LocalExecutor(FakeWorkspace()), version="another build")
    server = await acceptor.accept(far)
    assert server is not None

    with pytest.raises(RemoteError) as refused:
        await connect_executor(near)

    assert refused.value.code == "version_mismatch"
    assert refused.value.message == (
        f"this side is build another build, and the caller is build {wire_version()}; "
        "the two ends of a connection must be the same build. "
        "Reinstall the two so that both come from one release"
    )
    assert refused.value.data == {"version": "another build", "offered": wire_version()}
    await server.wait_closed()
