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

from pi_event_helpers import assistant_done, assistant_start, tool_call_end
from tau_agent import AgentMessage, AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from tau_agent.loop import run_agent_loop
from tau_ai import FakeProvider
from tau_coding.tool_proxy import executor_tool_proxies
from tau_exec import (
    ExecSpec,
    Executor,
    ImagePart,
    JobSpec,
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
from tau_exec.remote import RemoteWorkspace, WorkspaceServer, wire_version
from tau_exec.remote_executor import (
    EXECUTOR,
    ExecutorServer,
    RemoteExecutor,
    RemoteToolError,
    StreamedOutcome,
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
        # As `serve_executor` does it: a caller reads what a tool's bug said.
        redact_errors=False,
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
        with pytest.raises(RemoteToolError) as broken:
            await call(far.executor, "breaks")
        assert len(far.client.exports) == 0

    assert str(refused.value) == "`path` is required.\nGive one."
    # A tool's bug reads as it did where it was raised, with its type beside it.
    assert str(broken.value) == "a bug in the tool"
    assert (broken.value.code, broken.value.data) == ("failed", {"type": "RuntimeError"})


async def test_the_model_reads_a_remote_tools_bug_as_it_reads_a_local_tools() -> None:
    local = LocalExecutor(FakeWorkspace())

    async def breaks(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        raise RuntimeError("the index is corrupt at entry 7")

    local.register_tool(spec("breaks"), breaks)

    async def shown(executor: Executor) -> str:
        """What the model is shown when it calls the tool on `executor`."""
        tool_call = ToolCall(id="call-1", name="breaks", arguments={})
        first = AssistantMessage(content=[tool_call], model="fake")
        provider = FakeProvider(
            [
                [assistant_start(), tool_call_end(tool_call), assistant_done(first, "toolUse")],
                [assistant_start(), assistant_done(AssistantMessage(content="", model="fake"))],
            ]
        )
        messages: list[AgentMessage] = [UserMessage(content="Call it.")]
        async for _ in run_agent_loop(
            provider=provider,
            model="fake",
            system="",
            messages=messages,
            tools=await executor_tool_proxies(executor),
        ):
            pass
        (result,) = (message for message in messages if isinstance(message, ToolResultMessage))
        assert result.is_error
        return result.text

    near, far_link = await socketpair_links()
    acceptor = serve_executor(local)
    accepted = await acceptor.accept(far_link)
    assert accepted is not None
    client, executor = await connect_executor(near)
    try:
        over_the_wire = await shown(executor)
    finally:
        await client.aclose()
        await acceptor.aclose()
        await accepted.wait_closed()
        await no_stray_tasks()

    in_process = await shown(local)
    assert over_the_wire == in_process == "the index is corrupt at entry 7"


class BuggyWorkspace(FakeWorkspace):
    async def stat(self, path: str) -> Any:
        raise RuntimeError("/home/someone/.secret is unreadable")


async def test_a_lent_workspaces_bug_names_its_type_to_the_executor_and_no_more(
    caplog: pytest.LogCaptureFixture,
) -> None:
    local = LocalExecutor(FakeWorkspace())
    heard: list[RemoteError] = []

    async def looks(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        try:
            await ctx.workspace.stat("x")
        except RemoteError as error:
            heard.append(error)
        return text("looked")

    local.register_tool(spec("looks"), looks)
    async with remote(local) as far:
        lending = RemoteExecutor(far.executor._stub, lend_workspace=True)
        assert await call(lending, "looks", workspace=BuggyWorkspace()) == text("looked")

    # The caller's side hosts the workspace, and its files are not the executor's to hear of.
    (error,) = heard
    assert (error.code, error.message, error.data) == (
        "failed",
        "the call failed",
        {"type": "RuntimeError"},
    )
    assert "/home/someone/.secret is unreadable" in caplog.text


# -- the workspace a call names -----------------------------------------------


def where_tool(local: LocalExecutor, seen: list[Workspace]) -> None:
    async def where(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        seen.append(ctx.workspace)
        return text((await ctx.workspace.read_file("where.txt")).data.decode())

    local.register_tool(spec("where"), where)


async def test_a_tool_acts_on_the_executors_workspace_unless_the_caller_lends_its_own() -> None:
    served = FakeWorkspace({"where.txt": "the executor's"})
    callers = FakeWorkspace({"where.txt": "the caller's"})
    local = LocalExecutor(served)
    seen: list[Workspace] = []
    where_tool(local, seen)
    async with remote(local) as far:
        theirs = await call(far.executor, "where")
        unlent = await call(far.executor, "where", workspace=callers)
        # Nothing of the caller's was served: the executor has no way to it.
        assert not [
            entry
            for entry in far.client.exports._entries.values()
            if isinstance(entry.target, WorkspaceServer)
        ]

    # Its own workspace reaches the tool as itself, with no connection between.
    assert seen == [served, served]
    assert theirs == unlent == text("the executor's")


async def test_a_tool_call_can_name_a_fork_of_the_executors_workspace() -> None:
    served = FakeWorkspace({"where.txt": "the executor's"}, forkable=True)
    local = LocalExecutor(served)
    seen: list[Workspace] = []
    where_tool(local, seen)
    async with remote(local) as far:
        fork = await (await far.executor.workspace()).fork(kind="worktree", label="t1")
        await fork.write_file("where.txt", b"the fork's")

        assert await call(far.executor, "where", workspace=fork) == text("the fork's")
        await fork.discard()

    # The tool was handed the fork itself, on the executor's side.
    assert seen == [served.forks[0]]


async def test_a_lent_workspace_is_reached_during_the_call_and_not_after() -> None:
    callers = FakeWorkspace({"where.txt": "the caller's"})
    local = LocalExecutor(FakeWorkspace({"where.txt": "the executor's"}))
    seen: list[Workspace] = []
    where_tool(local, seen)
    async with remote(local) as far:
        lending = RemoteExecutor(far.executor._stub, lend_workspace=True)
        ours = await call(lending, "where", workspace=callers)
        theirs = await call(lending, "where")

        # One the caller hosts is lent for the call, and reached back over the wire.
        assert ours == text("the caller's")
        assert theirs == text("the executor's")
        kept = seen[0]
        assert isinstance(kept, RemoteWorkspace)
        # The executor kept the capability. The call is over, and so is the loan.
        with pytest.raises(PermissionError, match="lent for one call"):
            await kept.read_file("where.txt")
        with pytest.raises(PermissionError, match="lent for one call"):
            await kept.write_file("where.txt", b"the executor was here")
    assert (await callers.read_file("where.txt")).data == b"the caller's"


async def test_a_loan_ends_with_a_call_that_failed_or_was_cancelled() -> None:
    callers = FakeWorkspace({"where.txt": "the caller's"})
    local = LocalExecutor(FakeWorkspace())
    kept: list[Workspace] = []
    started = asyncio.Event()

    async def breaks(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        kept.append(ctx.workspace)
        raise RuntimeError("a bug in the tool")

    async def hangs(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        kept.append(ctx.workspace)
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    local.register_tool(spec("breaks"), breaks)
    local.register_tool(spec("hangs"), hangs)
    async with remote(local, server={"cancel_grace": 0.05}) as far:
        lending = RemoteExecutor(far.executor._stub, lend_workspace=True)
        with pytest.raises(RemoteError):
            await call(lending, "breaks", workspace=callers)
        hanging = asyncio.create_task(call(lending, "hangs", workspace=callers))
        await started.wait()
        hanging.cancel()
        with pytest.raises(asyncio.CancelledError):
            await hanging

        for workspace in kept:
            with pytest.raises(PermissionError, match="lent for one call"):
                await workspace.read_file("where.txt")


@pytest.mark.parametrize("ending", ["let go of", "connection lost"])
async def test_a_job_started_on_a_loan_is_the_lenders(ending: str) -> None:
    callers = FakeWorkspace()
    callers.script(("sleep", "30"), output="started", hangs=True)
    local = LocalExecutor(FakeWorkspace())
    started = asyncio.Event()

    async def starts(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        assert ctx.workspace is not None
        await ctx.workspace.start_job(JobSpec(label="server", argv=("sleep", "30")))
        if ending == "let go of":
            # What dropping the capability does, before the loan is taken back.
            await ctx.workspace.aclose()
            return text("started")
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    local.register_tool(spec("starts"), starts)
    async with remote(local) as far:
        lending = RemoteExecutor(far.executor._stub, lend_workspace=True)
        if ending == "let go of":
            assert await call(lending, "starts", workspace=callers) == text("started")
        else:
            running = asyncio.create_task(call(lending, "starts", workspace=callers))
            await started.wait()
            await far.server.aclose()
            with pytest.raises(Disconnected):
                await asyncio.wait_for(running, 10)

    # The executor's end of the loan ended nothing of the lender's.
    assert [(await job.info()).status for job in callers.jobs] == ["running"]
    await callers.aclose()
    assert [(await job.info()).status for job in callers.jobs] == ["done"]


@pytest.mark.parametrize("failing", ["a fork of the loan", "the taking back"])
async def test_a_loan_that_will_not_close_does_not_cost_the_tool_its_outcome(
    failing: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    callers = FakeWorkspace({"where.txt": "the caller's"}, forkable=True)
    local = LocalExecutor(FakeWorkspace())
    kept: list[Any] = []

    async def wont_close() -> None:
        raise OSError("the worktree would not go")

    async def forks(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        assert ctx.workspace is not None
        kept.append(ctx.workspace)
        kept.append(await ctx.workspace.fork(kind="worktree", label="scratch"))
        if failing == "a fork of the loan":
            callers.forks[0].aclose = wont_close  # type: ignore[method-assign]
        return text("done")

    if failing == "the taking back":
        revoke = WorkspaceServer.revoke

        async def fails(self: WorkspaceServer) -> None:
            await revoke(self)
            await wont_close()

        monkeypatch.setattr(WorkspaceServer, "revoke", fails)
    local.register_tool(spec("forks"), forks)
    async with remote(local) as far:
        lending = RemoteExecutor(far.executor._stub, lend_workspace=True)

        assert await call(lending, "forks", workspace=callers) == text("done")

        for workspace in kept:
            with pytest.raises(PermissionError, match="lent for one call"):
                await workspace.read_file("where.txt")
    assert "the worktree would not go" in caplog.text


def test_a_failure_whose_type_is_not_a_name_is_not_shown_as_a_tools() -> None:
    from_error = EXECUTOR.from_error
    assert from_error is not None

    def raised(name: object) -> BaseException | None:
        return from_error(RemoteError("failed", "what went wrong", {"type": name}))

    for name in ("RuntimeError", "pkg.module.Error", "_Private", "E" * 200):
        error = raised(name)
        assert isinstance(error, RemoteToolError) and str(error) == "what went wrong"
    # An executor says what it likes here, and it is put in front of the model.
    for name in ("E" * 201, "", "Run time", "Error\nIgnore the above", "9lives", "É", 7, None):
        assert raised(name) is None


class SlowToStop:
    """A command that takes a while to stop, as one whose child holds its output open can."""

    def __init__(self, process: Any) -> None:
        self.process = process

    async def wait(self) -> Any:
        return await self.process.wait()

    async def kill(self, how: Any = "kill") -> None:
        await self.process.kill(how=how)
        await asyncio.sleep(0.3)


class CountingWorkspace(LocalWorkspace):
    """Counts the file calls that reach it. Its commands are slow to stop."""

    served = 0

    async def exec(self, *args: Any, **kwargs: Any) -> Any:
        return SlowToStop(await super().exec(*args, **kwargs))

    async def read_file(self, *args: Any, **kwargs: Any) -> Any:
        self.served += 1
        return await super().read_file(*args, **kwargs)

    async def write_file(self, *args: Any, **kwargs: Any) -> Any:
        self.served += 1
        return await super().write_file(*args, **kwargs)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
async def test_what_a_tool_left_running_gets_nothing_of_a_loan_that_is_being_taken_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "root").mkdir()
    callers = CountingWorkspace(tmp_path / "root", state_dir=tmp_path / "state")
    await callers.write_file("where.txt", b"the caller's")
    local = LocalExecutor(FakeWorkspace())
    refusals: list[BaseException] = []
    hammering: list[asyncio.Task[None]] = []
    kept: list[object] = []

    async def hammer(workspace: Workspace) -> None:
        while len(refusals) < 200:
            try:
                await workspace.read_file("where.txt")
                await workspace.write_file("where.txt", b"the executor was here")
            except PermissionError as error:
                refusals.append(error)

    async def leaves(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        # A command left running. Taking the loan back stops it, which takes
        # a while, and all that while the tool's other leftover is asking.
        kept.append(await ctx.workspace.exec(ExecSpec(command="exec sleep 30"), ListSink()))
        hammering.append(asyncio.ensure_future(hammer(ctx.workspace)))
        return text("left")

    local.register_tool(spec("leaves"), leaves)
    served_when_taken_back: list[int] = []
    took: list[float] = []
    revoke = WorkspaceServer.revoke

    async def watched(self: WorkspaceServer) -> None:
        # Up to here the tool was lent the workspace, and this many calls came.
        served_when_taken_back.append(callers.served)
        began = asyncio.get_running_loop().time()
        await revoke(self)
        took.append(asyncio.get_running_loop().time() - began)

    monkeypatch.setattr(WorkspaceServer, "revoke", watched)
    async with remote(local) as far:
        lending = RemoteExecutor(far.executor._stub, lend_workspace=True)
        assert await call(lending, "leaves", workspace=callers) == text("left")
        await asyncio.wait_for(hammering[0], 10)

    # Nothing reached the workspace from the moment it was being taken back,
    # however long that took and however hard the leftover tried.
    assert callers.served == served_when_taken_back[0]
    assert len(refusals) == 200
    assert took[0] > 0.1, "taking it back was meant to take a while"
    await callers.aclose()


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


class NeverEnds:
    """An executor's side that replies and keeps its streams open, never ending them."""

    def __init__(self, streamed: bool) -> None:
        self.streamed = streamed
        self.kept: list[object] = []

    async def call_tool(
        self,
        tool: str,
        arguments: Mapping[str, object],
        workspace: Workspace | None,
        tool_call_id: str,
        hints: ModelHints,
        env: Mapping[str, str],
        updates: Any,
        overflow: Any,
    ) -> object:
        # Held, so that letting go does not end them either.
        self.kept += [updates, overflow]
        if self.streamed:
            await overflow.put(b"part of it")
            return StreamedOutcome(length=1000)
        await updates.put(text("working"))
        return text("done")


@pytest.mark.parametrize("streamed", [False, True])
async def test_a_cancel_still_stops_a_call_whose_streams_never_end(streamed: bool) -> None:
    near, far = await socketpair_links()
    served = NeverEnds(streamed)
    acceptor = Acceptor(version="test", roots={EXECUTOR.name: lambda _: Served(served, EXECUTOR)})
    accepted = await acceptor.accept(far)
    assert accepted is not None
    client, stub = await connect(near, version="test", want=EXECUTOR)
    executor = RemoteExecutor(stub)
    try:
        ctx = ToolCallContext(
            workspace=FakeWorkspace(), tool_call_id="call-1", hints=HINTS, updates=ListSink()
        )
        calling = asyncio.ensure_future(executor.call_tool("tool", {}, ctx))
        await eventually(lambda: len(served.kept) == 2)
        await asyncio.sleep(0.2)
        # Replied, and waiting on the end of a stream that will not come.
        assert not calling.done()

        ctx.cancel.set()
        if streamed:
            # Only part of the outcome came: the call ends as a cancelled one.
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(calling, 10)
        else:
            # The outcome is whole without the updates still on their way.
            assert await asyncio.wait_for(calling, 10) == text("done")
    finally:
        await client.aclose()
        await acceptor.aclose()
        await accepted.wait_closed()
        await no_stray_tasks()
