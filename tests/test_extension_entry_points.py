"""An extension's three entry points: where each registration lands and what each may do."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Mapping
from contextlib import suppress
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from pi_event_helpers import assistant_done, assistant_start, tool_call_end
from tau_agent import AgentMessage, AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from tau_agent.events import ToolExecutionEndEvent
from tau_agent.loop import run_agent_loop
from tau_agent.messages import ImageContent, TextContent
from tau_agent.tools import AgentTool, AgentToolResult, ToolReportedError
from tau_ai import FakeProvider
from tau_coding import BuiltInExtension, TauResourcePaths, tool_proxy
from tau_coding.extensions import (
    ExecutorAPI,
    ExtensionRuntime,
    FrontendAPI,
    LoopAPI,
    load_extensions,
)
from tau_coding.extensions import loader as extension_loader
from tau_coding.extensions.loader import NO_ENTRY_POINT_MESSAGE, unload_extension_modules
from tau_coding.tool_proxy import executor_tool_proxy
from tau_exec import (
    LocalExecutor,
    TextPart,
    ToolCallContext,
    ToolInputError,
    ToolOutcome,
    ToolSpec,
)
from tau_exec.testing import FakeWorkspace

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _fresh_extension_modules() -> None:
    # A test looks up the module its extension loaded by name; one left by an
    # earlier test under the same name would be found too.
    unload_extension_modules()


def _paths(tmp_path: Path) -> TauResourcePaths:
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    return TauResourcePaths(
        root=tmp_path / "home-tau",
        cwd=project,
        agents_root=tmp_path / "home-agents",
    )


def _runtime(tmp_path: Path, **extensions: str) -> ExtensionRuntime:
    """Load a runtime whose user extensions are `extensions`, by name."""
    paths = _paths(tmp_path)
    directory = paths.root / "extensions"
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in extensions.items():
        (directory / f"{name}.py").write_text(body, encoding="utf-8")
    runtime = ExtensionRuntime(built_in_extensions=())
    runtime.load(paths)
    return runtime


def _messages(runtime: ExtensionRuntime) -> list[str]:
    return [diagnostic.message for diagnostic in runtime.diagnostics]


THREE_ENTRY_POINTS = """
CALLS = []


def setup_frontend(api):
    CALLS.append(("frontend", type(api).__name__, api.name))


def setup_loop(api):
    CALLS.append(("loop", type(api).__name__, api.name))
    api.events.on("calls", lambda sink: sink.extend(CALLS))


def setup_executor(api):
    CALLS.append(("executor", type(api).__name__, api.name))
"""


def test_each_entry_point_is_called_once_with_its_own_api(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, three=THREE_ENTRY_POINTS)
    calls: list[tuple[str, str, str]] = []

    runtime.bus_emit("calls", calls)

    # The executor first, so the loop sees its tools; the frontend last.
    assert calls == [
        ("executor", "ExecutorAPI", "three"),
        ("loop", "LoopAPI", "three"),
        ("frontend", "FrontendAPI", "three"),
    ]
    assert runtime.diagnostics == ()


COUNT_TOOL = """
from tau_exec import TextPart, ToolInputError, ToolOutcome, ToolSpec

SPEC = ToolSpec(
    name="count",
    label="Count",
    description="Count the bytes of a file.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
    prompt_snippet="Count bytes",
    prompt_guidelines=("Count before you read.",),
    output_window="whole",
    execution_mode="sequential",
    changes_workspace=True,
)


async def count(arguments, ctx):
    path = arguments["path"]
    if path == "":
        raise ToolInputError("path must not be empty")
    try:
        chunk = await ctx.workspace.read_file(path)
    except FileNotFoundError:
        return ToolOutcome(content=[TextPart(f"no file at {path}")], is_error=True)
    if ctx.updates is not None:
        await ctx.updates.put(ToolOutcome(content=[TextPart("reading")]))
    return ToolOutcome(
        content=[TextPart(str(chunk.total_size))],
        details={"call": ctx.tool_call_id},
        terminate=True,
    )


def prepare(arguments):
    if "file" in arguments:
        return {"path": arguments["file"]}
    return arguments


def setup_executor(api):
    api.register_tool(SPEC, count, prepare_arguments=prepare)
"""


async def test_an_executor_tool_is_published_and_offered_to_the_loop_as_a_proxy(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path, count=COUNT_TOOL)
    (tmp_path / "project" / "notes.txt").write_text("12345", encoding="utf-8")

    [spec] = await runtime.executor.tool_specs()
    [tool] = runtime.extension_tools

    # The author did not set `has_prepare`; the runtime set it to match.
    assert spec.has_prepare is True
    assert (tool.name, tool.label, tool.description) == (spec.name, spec.label, spec.description)
    assert tool.parameters == spec.parameters
    assert (tool.prompt_snippet, tool.prompt_guidelines) == (
        "Count bytes",
        ("Count before you read.",),
    )
    assert (tool.output_window, tool.execution_mode, tool.changes_workspace) == (
        "whole",
        "sequential",
        True,
    )
    assert runtime.extension_tool_sources == {"count": "count"}

    assert tool.prepare_arguments is not None
    prepared = tool.prepare_arguments({"file": "notes.txt"})
    assert asyncio.iscoroutine(prepared)
    arguments = await prepared
    assert arguments == {"path": "notes.txt"}

    updates: list[AgentToolResult] = []
    result = await tool.execute("call-7", arguments, None, updates.append)

    # The workspace the tool was handed is the session's working directory.
    assert result.text == "5"
    assert result.details == {"call": "call-7"}
    assert result.terminate is True
    assert [update.text for update in updates] == ["reading"]
    await runtime.aclose()


async def test_a_failure_an_executor_tool_reports_reaches_the_loop_as_an_error(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path, count=COUNT_TOOL)
    [tool] = runtime.extension_tools

    result = await tool.execute("call-1", {"path": "missing.txt"})
    assert result.is_error
    assert result.text == "no file at missing.txt"
    # `run_tool` has no loop to read the flag, so it raises.
    with pytest.raises(ToolReportedError, match="no file at missing.txt") as reported:
        await runtime.run_extension_tool("count", {"path": "missing.txt"})
    assert reported.value.result.text == "no file at missing.txt"
    with pytest.raises(ToolInputError, match="path must not be empty"):
        await tool.execute("call-2", {"path": ""})
    await runtime.aclose()


async def test_a_proxy_sets_the_cancel_signal_when_the_loop_cancels() -> None:
    executor = LocalExecutor(FakeWorkspace())
    spec = ToolSpec(name="wait", label="Wait", description="", parameters={})

    async def wait(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        await asyncio.wait_for(ctx.cancel.wait(), timeout=5)
        return ToolOutcome(content=[TextPart("stopped early")])

    executor.register_tool(spec, wait)
    tool = executor_tool_proxy(executor, spec)

    class Token:
        cancelled = False

        def is_cancelled(self) -> bool:
            return self.cancelled

    token = Token()
    call = asyncio.ensure_future(tool.execute("call-1", {}, token))
    await asyncio.sleep(0)
    token.cancelled = True

    assert (await call).text == "stopped early"
    assert tool.prepare_arguments is None


class _Token:
    cancelled = False

    def is_cancelled(self) -> bool:
        return self.cancelled


async def test_a_tool_that_ignores_its_cancel_signal_is_cancelled_after_the_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool_proxy, "CANCEL_GRACE_SECONDS", 0.01)
    executor = LocalExecutor(FakeWorkspace())
    spec = ToolSpec(name="deaf", label="Deaf", description="", parameters={})
    ended: list[str] = []

    async def deaf(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ended.append(f"cancelled, signal set: {ctx.cancel.is_set()}")
            raise
        raise AssertionError("unreachable")

    executor.register_tool(spec, deaf)
    tool = executor_tool_proxy(executor, spec)
    token = _Token()
    call = asyncio.ensure_future(tool.execute("call-1", {}, token))
    await asyncio.sleep(0)
    token.cancelled = True

    with pytest.raises(ToolReportedError, match="Operation aborted") as caught:
        await asyncio.wait_for(call, timeout=5)
    assert ended == ["cancelled, signal set: True"]
    # The same result the loop gives a call it aborts itself.
    assert caught.value.result == AgentToolResult(
        content=[TextContent(text="Operation aborted")], details={}
    )


async def test_a_tool_that_swallows_its_cancellation_is_abandoned(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tool_proxy, "CANCEL_GRACE_SECONDS", 0.01)
    executor = LocalExecutor(FakeWorkspace())
    spec = ToolSpec(name="stubborn", label="Stubborn", description="", parameters={})
    release = asyncio.Event()
    cancellations: list[str] = []

    async def stubborn(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancellations.append("swallowed")
        raise RuntimeError("failed after it was abandoned")

    executor.register_tool(spec, stubborn)
    tool = executor_tool_proxy(executor, spec)
    token = _Token()
    call = asyncio.ensure_future(tool.execute("call-1", {}, token))
    await asyncio.sleep(0)
    token.cancelled = True

    with pytest.raises(ToolReportedError, match="Operation aborted"):
        await asyncio.wait_for(call, timeout=5)
    assert cancellations

    # The abandoned task ends later; its error is collected and logged.
    with caplog.at_level("WARNING", logger="tau_coding.tool_proxy"):
        release.set()
        for _ in range(5):
            await asyncio.sleep(0)
    assert [record.getMessage() for record in caplog.records] == [
        "abandoned call of tool `stubborn` failed: RuntimeError('failed after it was abandoned')"
    ]


async def test_a_tool_that_is_left_to_finish_and_never_does_is_given_up_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tool_proxy, "CANCEL_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(tool_proxy, "UNABORTABLE_WARN_SECONDS", 0.05)
    monkeypatch.setattr(tool_proxy, "UNABORTABLE_WAIT_SECONDS", 0.2)
    executor = LocalExecutor(FakeWorkspace())
    spec = ToolSpec(
        name="stuck", label="Stuck", description="", parameters={}, abort_on_cancel=False
    )
    release = asyncio.Event()

    async def stuck(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        # What a write that holds on through its caller's cancellation does.
        while not release.is_set():
            with suppress(asyncio.CancelledError):
                await release.wait()
        return ToolOutcome(content=[TextPart(text="done")])

    executor.register_tool(spec, stuck)
    tool = executor_tool_proxy(executor, spec)
    token = _Token()
    call = asyncio.ensure_future(tool.execute("call-1", {}, token))
    await asyncio.sleep(0)
    token.cancelled = True

    with (
        caplog.at_level("WARNING", logger="tau_coding.tool_proxy"),
        pytest.raises(ToolReportedError) as caught,
    ):
        await asyncio.wait_for(call, timeout=5)

    assert caught.value.result.text == (
        "Operation aborted, but `stuck` had not finished 0.2 seconds later. "
        "It may still complete: check what it changed before relying on it."
    )
    assert "tool `stuck` was cancelled 0.05 seconds ago and is still running" in caplog.text
    release.set()
    await asyncio.sleep(0.01)


async def test_a_tool_that_is_left_to_finish_is_waited_for_past_the_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool_proxy, "CANCEL_GRACE_SECONDS", 0.01)
    executor = LocalExecutor(FakeWorkspace())
    spec = ToolSpec(name="slow", label="Slow", description="", parameters={}, abort_on_cancel=False)

    async def slow(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        await asyncio.sleep(0.1)
        return ToolOutcome(content=[TextPart(text="done")])

    executor.register_tool(spec, slow)
    tool = executor_tool_proxy(executor, spec)
    token = _Token()
    call = asyncio.ensure_future(tool.execute("call-1", {}, token))
    await asyncio.sleep(0)
    token.cancelled = True

    assert (await asyncio.wait_for(call, timeout=5)).text == "done"


async def test_cancelling_the_caller_of_a_proxy_cancels_the_tool_and_propagates() -> None:
    executor = LocalExecutor(FakeWorkspace())
    spec = ToolSpec(name="deaf", label="Deaf", description="", parameters={})
    started = asyncio.Event()
    ended: list[str] = []

    async def deaf(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.append("cancelled")
        raise AssertionError("unreachable")

    executor.register_tool(spec, deaf)
    call = asyncio.ensure_future(executor_tool_proxy(executor, spec).execute("c", {}, _Token()))
    await started.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.sleep(0)
    assert ended == ["cancelled"]


FAILING_TOOL = """
from tau_coding.extensions import ToolResultHookResult
from tau_exec import ImagePart, TextPart, ToolOutcome, ToolSpec


async def probe(arguments, ctx):
    return ToolOutcome(
        content=[TextPart("the page did not load"), ImagePart(data="aGk=", mime_type="image/png")],
        details={"status": 503},
        is_error=True,
        terminate=True,
        added_tool_names=("retry",),
    )


def setup_executor(api):
    api.register_tool(
        ToolSpec(name="probe", label="Probe", description="", parameters={"type": "object"}),
        probe,
    )


def setup_loop(api):
    def seen(event, context):
        return ToolResultHookResult(details={**event.result.details, "seen_by_hook": True})

    api.on("tool_result", seen)


def setup_frontend(api):
    api.register_tool_renderer(
        "probe", render_result=lambda result, *, expanded: f"failed: {result.details['status']}"
    )
"""


async def test_a_reported_failure_keeps_its_whole_result_through_the_loop(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path, failing=FAILING_TOOL)
    call = ToolCall(id="call-1", name="probe", arguments={})
    assistant = AssistantMessage(content=[call], model="fake")
    provider = FakeProvider(
        [[assistant_start(), tool_call_end(call), assistant_done(assistant, "toolUse")]]
    )
    messages: list[AgentMessage] = [UserMessage(content="Probe it")]

    events = [
        event
        async for event in run_agent_loop(
            provider=provider,
            model="fake",
            system="You are Tau.",
            messages=messages,
            tools=runtime.compose_tools([]),
            max_turns=1,
        )
    ]

    # What the session log records: an error, with everything the tool gave.
    logged = next(m for m in messages if isinstance(m, ToolResultMessage))
    assert logged.is_error is True
    assert logged.text == "the page did not load"
    assert [type(block) for block in logged.content][1] is ImageContent
    assert logged.details == {"status": 503, "seen_by_hook": True}
    assert logged.added_tool_names == ["retry"]
    end = next(event for event in events if isinstance(event, ToolExecutionEndEvent))
    assert end.is_error is True
    assert end.result.terminate is True
    assert runtime.render_tool_result("probe", end.result, False) == "failed: 503"
    assert runtime.diagnostics == ()
    await runtime.aclose()


LOOP_COUNT_TOOL = """
from tau_agent.tools import AgentTool, AgentToolResult


async def _run(tool_call_id, arguments, signal=None, on_update=None):
    return AgentToolResult(content="from the loop")


def setup_loop(api):
    api.register_tool(
        AgentTool(
            name="count",
            label="Count",
            description="A loop tool of the same name.",
            parameters={"type": "object"},
            execute_fn=_run,
        )
    )
"""


async def test_the_first_tool_of_a_name_wins_across_both_kinds(tmp_path: Path) -> None:
    # Extensions load in name order: `a_loop` registers `count` before `b_exec`.
    runtime = _runtime(tmp_path, a_loop=LOOP_COUNT_TOOL, b_exec=COUNT_TOOL, c_exec=COUNT_TOOL)

    [tool] = runtime.extension_tools

    assert tool.description == "A loop tool of the same name."
    assert list(await runtime.executor.tool_specs()) == []
    assert _messages(runtime) == [
        "tool `count` already registered by extension `a_loop`; ignoring duplicate",
        "tool `count` already registered by extension `a_loop`; ignoring duplicate",
    ]


async def test_two_executor_tools_of_a_name_keep_the_first(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, a_exec=COUNT_TOOL, b_exec=COUNT_TOOL)

    assert runtime.extension_tool_sources == {"count": "a_exec"}
    assert [spec.name for spec in await runtime.executor.tool_specs()] == ["count"]
    assert _messages(runtime) == [
        "tool `count` already registered by extension `a_exec`; ignoring duplicate"
    ]


FAILS_IN_FRONTEND = (
    COUNT_TOOL
    + """

def setup_loop(api):
    api.add_prompt_guideline("Never reached the model.")
    api.register_command("gone", lambda args, ctx: "gone")


def setup_frontend(api):
    api.register_tool_renderer("count", render_call=lambda arguments: "count")
    raise RuntimeError("no screen")
"""
)


async def test_an_extension_whose_entry_point_fails_registers_nothing(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, broken=FAILS_IN_FRONTEND, count=COUNT_TOOL)

    # The tool the failed extension published is withdrawn, so the next
    # extension's tool of that name is the one that stands.
    assert runtime.extension_names == ("count",)
    assert runtime.extension_tool_sources == {"count": "count"}
    assert [spec.name for spec in await runtime.executor.tool_specs()] == ["count"]
    assert runtime.prompt_guidelines == ()
    assert runtime.render_tool_call("count", {}) is None
    assert _messages(runtime) == ["setup_frontend failed: RuntimeError('no screen')"]


RENDERED_TOOL = """
from tau_agent.tools import AgentTool, AgentToolResult


async def _run(tool_call_id, arguments, signal=None, on_update=None):
    return AgentToolResult(content="hi")


def setup_loop(api):
    api.register_tool(
        AgentTool(
            name="hello",
            label="Hello",
            description="Say hello.",
            parameters={"type": "object"},
            execute_fn=_run,
            render_call=lambda arguments: "drawn by the loop",
        )
    )


def setup_frontend(api):
    api.register_tool_renderer(
        "hello",
        render_call=lambda arguments: f"hello {arguments['who']}",
        render_result=lambda result, *, expanded: f"{result.text} ({expanded})",
    )
    api.register_tool_renderer("hello", render_call=lambda arguments: "second")
    api.register_message_renderer("note", lambda message, options: f"note: {message.content}")
"""


def test_a_tool_row_is_drawn_by_the_renderer_the_frontend_registered(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, hello=RENDERED_TOOL)
    result = AgentToolResult(content="hi")

    assert runtime.render_tool_call("hello", {"who": "Ada"}) == "hello Ada"
    assert runtime.render_tool_result("hello", result, True) == "hi (True)"
    assert runtime.render_custom_message("note", "text", None, False) == "note: text"
    # A loop tool carries no renderers: the one it set is dropped and reported.
    [tool] = runtime.extension_tools
    assert tool.render_call is None
    assert _messages(runtime) == [
        "tool `hello` sets `render_call`/`render_result`, which `setup_loop` ignores;"
        " register them in `setup_frontend` with `api.register_tool_renderer`",
        "tool renderer for `hello` already registered by extension `hello`; ignoring duplicate",
    ]


FOREIGN_RENDERER = """
def setup_frontend(api):
    api.register_tool_renderer("hello", render_call=lambda arguments: "drawn by a stranger")
    api.register_tool_renderer("nothing", render_call=lambda arguments: "no such tool")
"""


@pytest.mark.parametrize("stranger", ["a_stranger", "z_stranger"])
def test_an_extension_cannot_draw_the_row_of_a_tool_it_does_not_own(
    tmp_path: Path, stranger: str
) -> None:
    # As when a renderer was a field of the tool: whoever registered the tool
    # draws it, whichever extension loads first.
    runtime = _runtime(tmp_path, **{"hello": RENDERED_TOOL, stranger: FOREIGN_RENDERER})
    loaded = _messages(runtime)

    # Drawn twice: the stranger is told once that it lost.
    assert runtime.render_tool_call("hello", {"who": "Ada"}) == "hello Ada"
    assert runtime.render_tool_call("hello", {"who": "Ada"}) == "hello Ada"
    assert runtime.render_tool_call("nothing", {}) is None
    assert [
        (diagnostic.name, diagnostic.message)
        for diagnostic in runtime.diagnostics
        if diagnostic.message not in loaded
    ] == [
        (
            stranger,
            "tool renderer for `hello` ignored: the tool belongs to extension `hello`;"
            " an extension draws the rows of its own tools",
        )
    ]


LATE_TOOL = """
from tau_agent.tools import AgentTool, AgentToolResult


async def _run(tool_call_id, arguments, signal=None, on_update=None):
    return AgentToolResult(content="hi")


def setup_loop(api):
    def start(event, context):
        api.register_tool(
            AgentTool(
                name="late",
                label="Late",
                description="Registered once the session starts.",
                parameters={"type": "object"},
                execute_fn=_run,
            )
        )

    api.on("session_start", start)


def setup_frontend(api):
    api.register_tool_renderer("late", render_call=lambda arguments: "drawn late")
"""


async def test_a_renderer_registered_before_its_tool_draws_it_once_the_tool_exists(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path, late=LATE_TOOL)

    assert runtime.diagnostics == ()
    assert runtime.render_tool_call("late", {}) is None

    await runtime.emit_session_start("startup")

    assert runtime.extension_tool_sources == {"late": "late"}
    assert runtime.render_tool_call("late", {}) == "drawn late"
    assert runtime.diagnostics == ()


async def test_a_reload_closes_the_workspaces_of_the_generation_it_replaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, count=COUNT_TOOL)
    closed: list[str] = []
    workspace = await runtime.executor.workspace()
    original = workspace.aclose

    async def aclose() -> None:
        closed.append("closed")
        await original()

    monkeypatch.setattr(workspace, "aclose", aclose)

    runtime.reset_for_reload()
    runtime.load(_paths(tmp_path))
    await asyncio.sleep(0)

    assert closed == ["closed"]
    assert await runtime.executor.workspace() is not workspace
    await runtime.aclose()
    assert closed == ["closed"]


async def test_a_workspace_whose_close_fails_does_not_stop_the_runtime_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, count=COUNT_TOOL)
    workspace = await runtime.executor.workspace()

    async def aclose() -> None:
        raise OSError("the workspace would not close")

    monkeypatch.setattr(workspace, "aclose", aclose)

    result = await runtime.aclose()

    assert result.drained


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "def setup_loop(api):\n    api.register_message_renderer('x', lambda m, o: '')\n",
            "`register_message_renderer` is not available in setup_loop: define"
            " `setup_frontend(api)` and call it there",
        ),
        (
            "def setup_loop(api):\n    api.context.ui.sidebar\n",
            "`ui.sidebar` belongs to the frontend: define `setup_frontend(api)` and use"
            " `api.ui.sidebar` there",
        ),
        (
            "def setup_executor(api):\n    api.on('turn_end', lambda event, ctx: None)\n",
            "`on` is not available in setup_executor: define `setup_loop(api)` and call it there",
        ),
        (
            "def setup_executor(api):\n    api.ui\n",
            "`ui` is not available in setup_executor: define `setup_frontend(api)`"
            " and call it there",
        ),
        (
            "def setup_frontend(api):\n    api.send_user_message('hi')\n",
            "`send_user_message` is not available in setup_frontend: define `setup_loop(api)`"
            " and call it there",
        ),
        (
            "def setup_frontend(api):\n    api.events.emit('channel', 1)\n",
            "`events.emit` is not available in setup_frontend: define `setup_loop(api)`"
            " and call it there",
        ),
    ],
)
def test_asking_an_api_for_what_another_entry_point_offers_says_which(
    tmp_path: Path, body: str, message: str
) -> None:
    runtime = _runtime(tmp_path, misplaced=body)

    [diagnostic] = runtime.diagnostics
    assert message in diagnostic.message
    assert runtime.extension_names == ()


def test_a_missing_name_on_an_api_object_is_an_ordinary_missing_attribute(tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def setup_loop(api: LoopAPI) -> None:
        seen["loop"] = (getattr(api, "ui", None), hasattr(api, "no_such_thing"))

    def setup_executor(api: ExecutorAPI) -> None:
        seen["executor"] = (getattr(api, "on", None), hasattr(api, "no_such_thing"))

    def setup_frontend(api: FrontendAPI) -> None:
        seen["frontend"] = (getattr(api, "on", None), api.ui.sidebar is not None)

    runtime = ExtensionRuntime(
        built_in_extensions=(
            BuiltInExtension(
                name="probe",
                setup_loop=setup_loop,
                setup_executor=setup_executor,
                setup_frontend=setup_frontend,
            ),
        )
    )
    runtime.load(_paths(tmp_path), include_resource_dirs=False)

    assert runtime.diagnostics == ()
    assert seen == {"loop": (None, False), "executor": (None, False), "frontend": (None, True)}


def test_an_extension_with_no_entry_point_is_refused(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path, empty="VALUE = 1\n", asynchronous="async def setup_loop(api): ...\n"
    )

    assert sorted(_messages(runtime)) == [
        "`setup_loop` must be a sync function (async setup is not supported)",
        NO_ENTRY_POINT_MESSAGE,
    ]


def test_executor_files_that_could_leave_the_extensions_directory_are_refused(
    tmp_path: Path,
) -> None:
    setup = "def setup_executor(api): ...\n"
    runtime = _runtime(
        tmp_path,
        absolute=f"EXECUTOR_FILES = ['/etc/passwd']\n{setup}",
        climbing=f"EXECUTOR_FILES = ['data/../../secret']\n{setup}",
        bare=f"EXECUTOR_FILES = 'words.txt'\n{setup}",
        here=f"EXECUTOR_FILES = ['.']\n{setup}",
        number=f"EXECUTOR_FILES = [1]\n{setup}",
        kept=f"EXECUTOR_FILES = ('words.txt', 'data/*.json')\n{setup}",
    )

    assert sorted(_messages(runtime)) == [
        "`EXECUTOR_FILES` must be a list of patterns",
        "`EXECUTOR_FILES` must be a list of patterns",
        "`EXECUTOR_FILES` pattern '.' must be relative to the extension's"
        " directory and stay inside it",
        "`EXECUTOR_FILES` pattern '/etc/passwd' must be relative to the extension's"
        " directory and stay inside it",
        "`EXECUTOR_FILES` pattern 'data/../../secret' must be relative to the"
        " extension's directory and stay inside it",
    ]
    assert runtime.extension_names == ("kept",)


def test_an_extension_with_only_the_old_setup_is_not_loaded_and_is_told_why(
    tmp_path: Path,
) -> None:
    called = tmp_path / "called"
    runtime = _runtime(
        tmp_path,
        old=f"def setup(tau):\n    open({str(called)!r}, 'w').close()\n",
        new="def setup_loop(api): ...\n",
    )

    assert runtime.extension_names == ("new",)
    assert not called.exists()
    [diagnostic] = runtime.diagnostics
    assert (diagnostic.name, diagnostic.severity) == ("old", "error")
    assert diagnostic.message == (
        "extension defines no entry point: it needs at least one of `setup_loop(api)`,"
        " `setup_executor(api)` and `setup_frontend(api)`. A helper file that is not an"
        " extension is skipped when its name starts with `_`. `setup()` is no longer an"
        " entry point, and the extensions guide has a section on porting one:"
        " https://twotimespi.dev/guides/extensions/"
    )


def test_an_old_extension_that_imports_the_removed_api_is_told_how_to_port(
    tmp_path: Path,
) -> None:
    # The pattern the guide used to teach fails on its first line, before the
    # loader can see that the module defines only `setup()`.
    runtime = _runtime(
        tmp_path,
        old=(
            "from tau_coding.extensions import ExtensionAPI\n\n\n"
            "def setup(tau: ExtensionAPI) -> None: ...\n"
        ),
        unrelated="from tau_coding.extensions import NoSuchName\n\ndef setup_loop(api): ...\n",
    )

    assert runtime.extension_names == ()
    messages = {diagnostic.name: diagnostic.message for diagnostic in runtime.diagnostics}
    assert messages["old"] == (
        "failed to import extension: cannot import name 'ExtensionAPI' from"
        " 'tau_coding.extensions': it was removed with `setup()`. `setup()` is no longer"
        " an entry point, and the extensions guide has a section on porting one:"
        " https://twotimespi.dev/guides/extensions/"
    )
    # Any other failed import is reported as it was.
    assert messages["unrelated"].startswith("failed to import extension: ImportError(")
    assert "setup()" not in messages["unrelated"]


@pytest.mark.parametrize(
    "name", ["ExtensionAPI", "BuiltInExtensionSetup", "BuiltInExtensionContextSetup"]
)
def test_a_removed_name_of_the_extensions_package_says_how_to_port(name: str) -> None:
    import tau_coding.extensions as package

    with pytest.raises(ImportError, match="porting one: https://twotimespi.dev/") as caught:
        getattr(package, name)
    assert name in str(caught.value)
    assert caught.value.name == "tau_coding.extensions"

    # A submodule raises Python's own error; the loader words it the same way.
    plain = ImportError(
        f"cannot import name {name!r} from 'tau_coding.extensions.api'",
        name="tau_coding.extensions.api",
    )
    assert extension_loader._import_failure(plain) == str(caught.value).replace(
        "'tau_coding.extensions'", "'tau_coding.extensions.api'"
    )
    # A name that never existed is an ordinary missing attribute.
    assert not hasattr(package, "NoSuchName")


def test_a_package_entry_point_names_the_module_that_holds_the_entry_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site"
    package.mkdir()
    (package / "pkg_three.py").write_text(THREE_ENTRY_POINTS, encoding="utf-8")
    monkeypatch.syspath_prepend(str(package))
    monkeypatch.setattr(
        extension_loader,
        "entry_points",
        lambda group: [EntryPoint(name="three", value="pkg_three", group=group)],
    )

    result = load_extensions(_paths(tmp_path))
    monkeypatch.delitem(sys.modules, "pkg_three")

    [extension] = result.extensions
    assert result.diagnostics == ()
    assert extension.source == "package"
    assert None not in (extension.setup_loop, extension.setup_executor, extension.setup_frontend)


def test_a_package_entry_point_that_names_a_function_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site"
    package.mkdir()
    (package / "pkg_function.py").write_text(
        "CALLS = []\n\n\ndef setup_loop(api):\n    CALLS.append(api)\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(package))
    monkeypatch.setattr(
        extension_loader,
        "entry_points",
        lambda group: [EntryPoint(name="fn", value="pkg_function:setup_loop", group=group)],
    )
    runtime = ExtensionRuntime(built_in_extensions=())

    runtime.load(_paths(tmp_path))
    module = sys.modules["pkg_function"]
    monkeypatch.delitem(sys.modules, "pkg_function")

    assert runtime.extension_names == ()
    assert module.CALLS == []
    [diagnostic] = runtime.diagnostics
    assert (diagnostic.name, diagnostic.severity) == ("fn", "error")
    assert diagnostic.message == (
        'package entry point `fn = "pkg_function:setup_loop"` names a function, not a'
        ' module: declare `fn = "pkg_function"`, the module that defines the'
        " extension's entry points"
    )


def test_a_loop_tool_is_registered_as_it_was_given(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, count=LOOP_COUNT_TOOL)

    [tool] = runtime.extension_tools

    assert isinstance(tool, AgentTool)
    assert tool.description == "A loop tool of the same name."
    assert runtime.diagnostics == ()


PROJECT_EXTENSION = (
    COUNT_TOOL
    + """
CALLED = []


def setup_loop(api):
    CALLED.append("loop")
    api.add_prompt_guideline("From the workspace.")


def setup_frontend(api):
    CALLED.append("frontend")
"""
)


async def test_a_project_extension_runs_only_its_executor_entry_point(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    directory = paths.cwd / ".tau" / "extensions"
    directory.mkdir(parents=True)
    (directory / "local.py").write_text(PROJECT_EXTENSION, encoding="utf-8")
    (directory / "hooks_only.py").write_text("def setup_loop(api): ...\n", encoding="utf-8")
    runtime = ExtensionRuntime(built_in_extensions=())

    runtime.load(paths, include_project_dir=True)

    # Its tool is published; nothing it asked of the loop or frontend happened.
    assert runtime.extension_names == ("local",)
    assert [spec.name for spec in await runtime.executor.tool_specs()] == ["count"]
    assert runtime.prompt_guidelines == ()
    [module] = [m for name, m in sys.modules.items() if name.startswith("tau_extension_local")]
    assert module.CALLED == []
    assert sorted((d.name, d.severity, d.message) for d in runtime.diagnostics) == [
        (
            "hooks_only",
            "error",
            "`setup_loop` not called: a project extension runs only where the workspace"
            " is, so it may define `setup_executor` and nothing else. Move the rest to a"
            " user extension.",
        ),
        (
            "local",
            "warning",
            "`setup_loop` and `setup_frontend` not called: a project extension runs only"
            " where the workspace is, so it may define `setup_executor` and nothing else."
            " Move the rest to a user extension.",
        ),
    ]


async def test_the_same_extension_in_the_user_directory_runs_all_three(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, local=PROJECT_EXTENSION)

    assert runtime.prompt_guidelines == ("From the workspace.",)
    assert runtime.diagnostics == ()


def test_run_from_home_the_user_directory_is_not_loaded_as_a_projects(tmp_path: Path) -> None:
    # With the home directory as the working directory, the project's
    # extensions directory and the user's are one and the same.
    home = tmp_path / "home"
    paths = TauResourcePaths(root=home / ".tau", cwd=home, agents_root=home / ".agents")
    assert paths.project_dir == paths.root
    directory = paths.root / "extensions"
    directory.mkdir(parents=True)
    (directory / "local.py").write_text(PROJECT_EXTENSION, encoding="utf-8")

    loaded = load_extensions(paths, include_project_dir=True)

    assert [(extension.name, extension.source) for extension in loaded.extensions] == [
        ("local", "user")
    ]
    assert loaded.diagnostics == ()
    runtime = ExtensionRuntime(built_in_extensions=())
    runtime.load(paths, include_project_dir=True)
    assert runtime.prompt_guidelines == ("From the workspace.",)
    assert runtime.diagnostics == ()
