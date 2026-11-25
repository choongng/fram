"""`LocalExecutor`: an empty registry, and how a registered tool is reached."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest

from tau_exec import (
    ExecSpec,
    ListSink,
    LocalExecutor,
    ModelHints,
    TextPart,
    ToolCallContext,
    ToolInputError,
    ToolOutcome,
    ToolSpec,
    UnknownToolError,
    Workspace,
    run,
)
from tau_exec.testing import FakeWorkspace

pytestmark = pytest.mark.anyio

HINTS = ModelHints(accepts_images=False, max_image_bytes=None, keep_copy_over_bytes=50_000)
COUNT_SPEC = ToolSpec(
    name="count",
    label="Count",
    description="Count the bytes of a file.",
    parameters={"type": "object", "properties": {"path": {"type": "string"}}},
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def context(workspace: Workspace, updates: ListSink[ToolOutcome] | None = None) -> ToolCallContext:
    return ToolCallContext(workspace=workspace, tool_call_id="call-1", hints=HINTS, updates=updates)


async def count(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
    chunk = await ctx.workspace.read_file(str(arguments["path"]))
    if ctx.updates is not None:
        await ctx.updates.put(ToolOutcome(content=[TextPart("reading")]))
    return ToolOutcome(
        content=[TextPart(str(chunk.total_size))], details={"call": ctx.tool_call_id}
    )


async def test_a_new_executor_publishes_no_tools() -> None:
    workspace = FakeWorkspace()
    executor = LocalExecutor(workspace)

    assert list(await executor.tool_specs()) == []
    assert await executor.workspace() is workspace


async def test_calling_or_preparing_an_unknown_tool_raises() -> None:
    workspace = FakeWorkspace()
    executor = LocalExecutor(workspace)

    with pytest.raises(UnknownToolError, match="no tool named 'read'"):
        await executor.call_tool("read", {"path": "a.txt"}, context(workspace))
    with pytest.raises(UnknownToolError):
        await executor.prepare_arguments("read", {"path": "a.txt"})


async def test_registered_tools_are_published_in_order() -> None:
    executor = LocalExecutor(FakeWorkspace())
    other = ToolSpec(name="other", label="Other", description="", parameters={})

    executor.register_tool(COUNT_SPEC, count)
    executor.register_tool(other, count)

    assert list(await executor.tool_specs()) == [COUNT_SPEC, other]


async def test_a_tool_acts_on_the_workspace_of_each_call() -> None:
    executor = LocalExecutor(FakeWorkspace())
    executor.register_tool(COUNT_SPEC, count)
    parent = FakeWorkspace({"notes.txt": "12345"})
    child = FakeWorkspace({"notes.txt": "123"})
    updates: ListSink[ToolOutcome] = ListSink()

    from_parent = await executor.call_tool("count", {"path": "notes.txt"}, context(parent))
    from_child = await executor.call_tool("count", {"path": "notes.txt"}, context(child, updates))

    assert from_parent == ToolOutcome(content=[TextPart("5")], details={"call": "call-1"})
    assert from_child.content == [TextPart("3")]
    assert (from_parent.is_error, from_parent.kept_at) == (False, None)
    assert updates.items == [ToolOutcome(content=[TextPart("reading")])]


async def test_a_failure_the_tool_reports_comes_back_as_an_outcome() -> None:
    async def report(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        return ToolOutcome(
            content=[TextPart("notes.txt: no such file")],
            details={"path": "notes.txt", "tried": ["notes.txt", 2, None]},
            is_error=True,
        )

    executor = LocalExecutor(FakeWorkspace())
    executor.register_tool(COUNT_SPEC, report)

    outcome = await executor.call_tool("count", {}, context(FakeWorkspace()))

    assert outcome.is_error
    assert outcome.content == [TextPart("notes.txt: no such file")]
    assert outcome.details == {"path": "notes.txt", "tried": ["notes.txt", 2, None]}


async def test_arguments_a_tool_cannot_honour_are_raised_as_a_tool_input_error() -> None:
    async def refuse(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        raise ToolInputError("path must be a string")

    executor = LocalExecutor(FakeWorkspace())
    executor.register_tool(COUNT_SPEC, refuse)

    with pytest.raises(ToolInputError, match="path must be a string"):
        await executor.call_tool("count", {}, context(FakeWorkspace()))


async def test_a_bug_in_a_tool_is_raised_as_it_is() -> None:
    async def broken(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        raise ZeroDivisionError("a bug")

    executor = LocalExecutor(FakeWorkspace())
    executor.register_tool(COUNT_SPEC, broken)

    with pytest.raises(ZeroDivisionError, match="a bug"):
        await executor.call_tool("count", {}, context(FakeWorkspace()))


def test_an_outcome_carries_what_an_agent_tool_result_does() -> None:
    plain = ToolOutcome(content=[])
    full = ToolOutcome(
        content=[TextPart("loaded")],
        details=["any", {"json": 1.5}, True],
        terminate=True,
        added_tool_names=("search", "fetch"),
    )

    assert (plain.details, plain.terminate, plain.added_tool_names) == (None, False, ())
    assert (full.terminate, full.added_tool_names) == (True, ("search", "fetch"))
    assert full.details == ["any", {"json": 1.5}, True]


async def test_a_tool_asked_to_stop_can_return_what_it_has() -> None:
    workspace = FakeWorkspace()
    workspace.script("sleep 30", output="partial\n", hangs=True)

    async def sleep(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        sink: ListSink[bytes] = ListSink()
        process = await ctx.workspace.exec(ExecSpec(command="sleep 30"), sink)
        finished = asyncio.ensure_future(process.wait())
        asked = asyncio.ensure_future(ctx.cancel.wait())
        await asyncio.wait({finished, asked}, return_when=asyncio.FIRST_COMPLETED)
        asked.cancel()
        if ctx.cancel.is_set():
            await process.kill()
        status = await finished
        return ToolOutcome(
            content=[TextPart(b"".join(sink.items).decode())],
            details={"killed": status.killed},
            is_error=ctx.cancel.is_set(),
        )

    executor = LocalExecutor(workspace)
    executor.register_tool(COUNT_SPEC, sleep)
    ctx = context(workspace)

    call = asyncio.create_task(executor.call_tool("count", {}, ctx))
    await asyncio.sleep(0)
    assert not ctx.cancel.is_set()
    ctx.cancel.set()
    ctx.cancel.set()
    outcome = await asyncio.wait_for(call, timeout=5)

    assert outcome == ToolOutcome(
        content=[TextPart("partial\n")], details={"killed": True}, is_error=True
    )


async def test_each_call_has_a_cancel_signal_of_its_own() -> None:
    first = context(FakeWorkspace())
    second = context(FakeWorkspace())

    first.cancel.set()
    await asyncio.wait_for(first.cancel.wait(), timeout=5)

    assert first.cancel.is_set()
    assert not second.cancel.is_set()


async def test_cancelling_a_call_cancels_the_tool_and_its_command() -> None:
    workspace = FakeWorkspace()
    workspace.script("sleep 30", hangs=True)
    statuses = []

    async def sleep(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        sink: ListSink[bytes] = ListSink()
        process = await ctx.workspace.exec(ExecSpec(command="sleep 30"), sink)
        try:
            await process.wait()
        finally:
            statuses.append(await asyncio.shield(process.wait()))
        return ToolOutcome(content=[])

    executor = LocalExecutor(workspace)
    executor.register_tool(COUNT_SPEC, sleep)
    call = asyncio.create_task(executor.call_tool("count", {}, context(workspace)))
    await asyncio.sleep(0.05)

    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert [status.killed for status in statuses] == [True]


async def test_arguments_pass_through_unless_the_tool_prepares_them() -> None:
    def legacy(arguments: Mapping[str, object]) -> Mapping[str, object]:
        return {"path": arguments.get("file", arguments.get("path"))}

    async def remote_legacy(arguments: Mapping[str, object]) -> Mapping[str, object]:
        return legacy(arguments)

    plain = LocalExecutor(FakeWorkspace())
    plain.register_tool(COUNT_SPEC, count)
    preparing = LocalExecutor(FakeWorkspace())
    prepared_spec = ToolSpec(
        name="count", label="Count", description="", parameters={}, has_prepare=True
    )
    preparing.register_tool(prepared_spec, count, prepare_arguments=legacy)
    awaiting = LocalExecutor(FakeWorkspace())
    awaiting.register_tool(prepared_spec, count, prepare_arguments=remote_legacy)
    raw = {"file": "notes.txt"}

    assert await plain.prepare_arguments("count", raw) is raw
    assert await preparing.prepare_arguments("count", raw) == {"path": "notes.txt"}
    assert await awaiting.prepare_arguments("count", raw) == {"path": "notes.txt"}


async def test_an_unregistered_tool_is_no_longer_published_and_its_name_is_free() -> None:
    executor = LocalExecutor(FakeWorkspace())
    executor.register_tool(COUNT_SPEC, count)

    assert executor.unregister_tool("count", count) is True
    assert executor.unregister_tool("never-registered", count) is False

    assert list(await executor.tool_specs()) == []
    executor.register_tool(COUNT_SPEC, count)
    assert [spec.name for spec in await executor.tool_specs()] == ["count"]


async def test_a_tool_is_withdrawn_only_by_the_registration_that_owns_it() -> None:
    executor = LocalExecutor(FakeWorkspace())
    executor.register_tool(COUNT_SPEC, count)

    async def another(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        raise AssertionError("never run")

    assert executor.unregister_tool("count", another) is False
    assert [spec.name for spec in await executor.tool_specs()] == ["count"]


async def test_registration_refuses_duplicates_and_a_dishonest_spec() -> None:
    executor = LocalExecutor(FakeWorkspace())
    executor.register_tool(COUNT_SPEC, count)

    with pytest.raises(ValueError, match="already registered"):
        executor.register_tool(COUNT_SPEC, count)
    with pytest.raises(ValueError, match="has_prepare"):
        executor.register_tool(
            ToolSpec(name="a", label="A", description="", parameters={}, has_prepare=True), count
        )
    with pytest.raises(ValueError, match="has_prepare"):
        executor.register_tool(
            ToolSpec(name="b", label="B", description="", parameters={}),
            count,
            prepare_arguments=lambda arguments: arguments,
        )
    assert [spec.name for spec in await executor.tool_specs()] == ["count"]


async def test_a_spec_defaults_to_what_an_ordinary_tool_is() -> None:
    assert (
        COUNT_SPEC.prompt_snippet,
        COUNT_SPEC.prompt_guidelines,
        COUNT_SPEC.output_window,
        COUNT_SPEC.execution_mode,
        COUNT_SPEC.changes_workspace,
        COUNT_SPEC.has_prepare,
    ) == (None, (), "ends", "parallel", False, False)


async def test_the_fake_workspace_can_stand_behind_an_executor() -> None:
    workspace = FakeWorkspace()
    workspace.script("true")
    executor = LocalExecutor(workspace)

    _output, status = await run(await executor.workspace(), ExecSpec(command="true"))

    assert status.exit_code == 0
