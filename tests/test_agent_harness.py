import asyncio
from collections.abc import Mapping

import pytest

from pi_event_helpers import assistant_done, assistant_start, text_delta, tool_call_end
from tau_agent import (
    AgentHarness,
    AgentHarnessConfig,
    AgentTool,
    AgentToolResult,
    AssistantMessage,
    MessageEndEvent,
    MessageStartEvent,
    TextContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from tau_agent.types import JSONValue
from tau_ai import FakeProvider


def _texts(harness: AgentHarness) -> list[tuple[str, str]]:
    return [(message.role, getattr(message, "text", "")) for message in harness.messages]


@pytest.mark.anyio
async def test_prompt_appends_user_and_assistant_with_pi_lifecycle() -> None:
    assistant = AssistantMessage(content="Hello")
    harness = AgentHarness(
        AgentHarnessConfig(
            provider=FakeProvider([[assistant_start(), assistant_done(assistant)]]),
            model="fake",
            system="You are Tau.",
        )
    )

    events = [event async for event in harness.prompt("Hi")]

    assert [event.type for event in events] == [
        "agent_start",
        "turn_start",
        "message_start",
        "message_end",
        "message_start",
        "message_end",
        "turn_end",
        "agent_end",
    ]
    starts = [event for event in events if isinstance(event, MessageStartEvent)]
    assert [event.message.role for event in starts] == ["user", "assistant"]
    assert _texts(harness) == [("user", "Hi"), ("assistant", "Hello")]


@pytest.mark.anyio
async def test_subscribers_receive_nested_message_updates_and_unsubscribe() -> None:
    assistant = AssistantMessage(content="Hello")
    provider = FakeProvider(
        [
            [assistant_start(), text_delta("Hello"), assistant_done(assistant)],
            [assistant_start(), assistant_done(assistant)],
        ]
    )
    harness = AgentHarness(
        AgentHarnessConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            session_id="session-123",
        )
    )
    seen: list[str] = []
    unsubscribe = harness.subscribe(lambda event: seen.append(event.type))

    _ = [event async for event in harness.prompt("Hi")]
    unsubscribe()
    _ = [event async for event in harness.continue_()]

    assert "message_update" in seen
    assert seen[-1] == "agent_end"
    assert len(provider.calls) == 2
    assert provider.session_ids == ["session-123", "session-123"]


@pytest.mark.anyio
@pytest.mark.parametrize("continuation", [False, True])
async def test_closing_unstarted_stream_does_not_reserve_harness(continuation: bool) -> None:
    provider = FakeProvider([[assistant_done(AssistantMessage(content="Done"))]])
    harness = AgentHarness(AgentHarnessConfig(provider=provider, model="fake", system=""))
    stream = harness.continue_() if continuation else harness.prompt("discard")
    await stream.aclose()
    assert not harness.is_running
    assert not harness.messages and not provider.calls
    _ = [event async for event in harness.prompt("go")]
    assert _texts(harness) == [("user", "go"), ("assistant", "Done")]


@pytest.mark.anyio
async def test_prepared_streams_cannot_start_concurrent_runs() -> None:
    harness = AgentHarness(AgentHarnessConfig(provider=FakeProvider([]), model="fake", system=""))
    first = harness.prompt("first")
    second = harness.continue_()
    await anext(first)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            await anext(second)
        assert harness.is_running
    finally:
        await first.aclose()
    assert not harness.is_running


@pytest.mark.anyio
async def test_harness_rejects_overlap_and_drains_followups() -> None:
    first = AssistantMessage(content="First")
    second = AssistantMessage(content="Second")
    provider = FakeProvider(
        [
            [assistant_start(), assistant_done(first)],
            [assistant_start(), assistant_done(second)],
        ]
    )
    harness = AgentHarness(
        AgentHarnessConfig(provider=provider, model="fake", system="You are Tau.")
    )

    queued = False
    async for event in harness.prompt("Hi"):
        if (
            isinstance(event, MessageStartEvent)
            and event.message.role == "assistant"
            and not queued
        ):
            with pytest.raises(RuntimeError, match="already running"):
                harness.prompt("overlap")
            harness.follow_up("Later")
            queued = True

    assert _texts(harness) == [
        ("user", "Hi"),
        ("assistant", "First"),
        ("user", "Later"),
        ("assistant", "Second"),
    ]


@pytest.mark.anyio
async def test_harness_delivers_queued_messages_until_its_last_event() -> None:
    # The run is still running while its last event is handled, but a message
    # queued then is read by no one.
    provider = FakeProvider([[assistant_start(), assistant_done(AssistantMessage(content="Hi"))]])
    harness = AgentHarness(
        AgentHarnessConfig(provider=provider, model="fake", system="You are Tau.")
    )
    heard: dict[str, tuple[bool, bool]] = {}
    harness.subscribe(
        lambda event: heard.setdefault(
            event.type, (harness.is_running, harness.delivers_queued_messages)
        )
    )

    assert not harness.delivers_queued_messages
    seen = [
        (event.type, harness.is_running, harness.delivers_queued_messages)
        async for event in harness.prompt("Hi")
    ]

    assert seen[0] == ("agent_start", True, True)
    assert seen[-2] == ("turn_end", True, True)
    assert seen[-1] == ("agent_end", True, False)
    assert heard["turn_end"] == (True, True)
    assert heard["agent_end"] == (True, False)
    assert not harness.delivers_queued_messages


@pytest.mark.anyio
async def test_cancelled_harness_no_longer_delivers_queued_messages() -> None:
    tool_started = asyncio.Event()
    release = asyncio.Event()
    harness = _blocking_run_harness(tool_started, release)

    async def consume() -> None:
        async for _event in harness.prompt("go"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    assert harness.delivers_queued_messages

    harness.cancel()

    assert harness.is_running
    assert not harness.delivers_queued_messages
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.anyio
async def test_harness_queue_mode_all_drains_messages_together() -> None:
    first = AssistantMessage(content="First")
    second = AssistantMessage(content="Second")
    harness = AgentHarness(
        AgentHarnessConfig(
            provider=FakeProvider(
                [
                    [assistant_start(), assistant_done(first)],
                    [assistant_start(), assistant_done(second)],
                ]
            ),
            model="fake",
            system="You are Tau.",
            queue_mode="all",
        )
    )

    async for event in harness.prompt("Hi"):
        if (
            isinstance(event, MessageEndEvent)
            and isinstance(event.message, AssistantMessage)
            and event.message.text == "First"
        ):
            harness.follow_up("Second prompt")
            harness.follow_up("Third prompt")

    assert [text for role, text in _texts(harness) if role == "user"] == [
        "Hi",
        "Second prompt",
        "Third prompt",
    ]


@pytest.mark.anyio
async def test_harness_passes_canonical_tools_to_loop() -> None:
    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal=None,  # noqa: ANN001
        on_update=None,  # noqa: ANN001
    ) -> AgentToolResult:
        del tool_call_id, signal, on_update
        return AgentToolResult(content=str(arguments["text"]))

    tool = AgentTool(
        name="echo",
        label="Echo",
        description="Echo text.",
        parameters={"type": "object"},
        execute_fn=execute,
    )
    call = ToolCall(id="call-1", name="echo", arguments={"text": "hi"})
    first = AssistantMessage(content=[call])
    final = AssistantMessage(content="Done")
    provider = FakeProvider(
        [
            [assistant_start(), tool_call_end(call), assistant_done(first, "toolUse")],
            [assistant_start(), assistant_done(final)],
        ]
    )
    harness = AgentHarness(
        AgentHarnessConfig(provider=provider, model="fake", system="You are Tau.", tools=[tool])
    )

    _ = [event async for event in harness.prompt("echo")]

    result = next(message for message in harness.messages if isinstance(message, ToolResultMessage))
    assert result.tool_name == "echo"
    assert result.text == "hi"
    assert provider.calls[0][3] == [tool]


def test_queue_mutators_return_canonical_snapshots() -> None:
    harness = AgentHarness(
        AgentHarnessConfig(provider=FakeProvider([]), model="fake", system="You are Tau.")
    )

    harness.steer("First")
    second = harness.steer("Second").steering[-1]
    later = harness.follow_up("Later").follow_up[-1]
    assert harness.pop_latest_steering() == second
    assert harness.pop_latest_follow_up() == later
    assert [message.text for message in harness.queued_messages.steering] == ["First"]

    cleared = harness.clear_queues()
    assert [message.text for message in cleared.steering] == ["First"]
    assert harness.pending_message_count == 0


def _blocking_tool(tool_started: "asyncio.Event", release: "asyncio.Event") -> AgentTool:
    async def hang(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal=None,  # noqa: ANN001
        on_update=None,  # noqa: ANN001
    ) -> AgentToolResult:
        del tool_call_id, arguments, signal, on_update
        tool_started.set()
        await release.wait()
        return AgentToolResult(content="done")

    return AgentTool(
        name="hang",
        label="Hang",
        description="Block until released.",
        parameters={"type": "object"},
        execute_fn=hang,
    )


def _blocking_run_harness(tool_started: "asyncio.Event", release: "asyncio.Event") -> AgentHarness:
    call = ToolCall(id="call-1", name="hang", arguments={})
    assistant = AssistantMessage(content=[call])
    provider = FakeProvider(
        [[assistant_start(), tool_call_end(call), assistant_done(assistant, "toolUse")]]
    )
    return AgentHarness(
        AgentHarnessConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            tools=[_blocking_tool(tool_started, release)],
        )
    )


@pytest.mark.anyio
async def test_cancelled_run_notifies_listeners_of_interrupted_tool_repair() -> None:
    # Regression: the cancelled-cleanup repair emitted no events, so
    # push-based subscribers never saw it.
    tool_started = asyncio.Event()
    release = asyncio.Event()
    harness = _blocking_run_harness(tool_started, release)
    seen: list[object] = []
    harness.subscribe(seen.append)

    async def consume() -> None:
        async for _event in harness.prompt("go"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    harness.cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    repair = harness.messages[-1]
    assert isinstance(repair, ToolResultMessage)
    assert repair.text == "Tool call interrupted by user"
    repair_ends = [
        event
        for event in seen
        if isinstance(event, MessageEndEvent) and isinstance(event.message, ToolResultMessage)
    ]
    assert [event.message.tool_call_id for event in repair_ends] == ["call-1"]


@pytest.mark.anyio
async def test_run_cancelled_again_during_its_repair_leaves_the_harness_usable() -> None:
    # A listener that saves the repair can be awaited when a second
    # cancellation arrives. The harness must not stay marked as running.
    tool_started = asyncio.Event()
    release = asyncio.Event()
    harness = _blocking_run_harness(tool_started, release)
    saving = asyncio.Event()

    async def save_slowly(event: object) -> None:
        if isinstance(event, MessageEndEvent) and isinstance(event.message, ToolResultMessage):
            saving.set()
            await asyncio.Event().wait()

    harness.subscribe(save_slowly)

    async def consume() -> None:
        async for _event in harness.prompt("go"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    harness.cancel()
    task.cancel()
    await asyncio.wait_for(saving.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not harness.is_running
    assert not harness.cancel_requested


@pytest.mark.anyio
async def test_listener_error_during_teardown_does_not_mask_cancellation() -> None:
    tool_started = asyncio.Event()
    release = asyncio.Event()
    harness = _blocking_run_harness(tool_started, release)

    def explode(event: object) -> None:
        if isinstance(event, MessageEndEvent) and isinstance(event.message, ToolResultMessage):
            raise RuntimeError("listener exploded")

    harness.subscribe(explode)

    async def consume() -> None:
        async for _event in harness.prompt("go"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    harness.cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert isinstance(harness.messages[-1], ToolResultMessage)


def test_harness_repairs_interrupted_tool_calls() -> None:
    call = ToolCall(id="call-1", name="read", arguments={"path": "README.md"})
    harness = AgentHarness(
        AgentHarnessConfig(provider=FakeProvider([]), model="fake", system="You are Tau."),
        messages=[AssistantMessage(content=[TextContent(text="Reading"), call])],
    )

    assert harness.append_interrupted_tool_results() == 1
    repair = harness.messages[-1]
    assert isinstance(repair, ToolResultMessage)
    assert repair.is_error is True
    assert repair.text == "Tool call interrupted by user"


@pytest.mark.anyio
async def test_entry_path_repair_is_pushed_to_listeners() -> None:
    # A transcript can reach prompt()/continue_() with a dangling tool call
    # (for example after a persist failure killed the previous run). The
    # synthetic repair must flow through events so push persistence sees it.
    call = ToolCall(id="call-1", name="read", arguments={"path": "README.md"})
    harness = AgentHarness(
        AgentHarnessConfig(
            provider=FakeProvider(
                [[assistant_start(), assistant_done(AssistantMessage(content="Recovered."))]]
            ),
            model="fake",
            system="You are Tau.",
        ),
        messages=[AssistantMessage(content=[call])],
    )
    seen: list[object] = []
    harness.subscribe(seen.append)

    events = [event async for event in harness.prompt("continue")]

    assert [event.type for event in events[:4]] == [
        "agent_start",
        "turn_start",
        "message_start",
        "message_end",
    ]
    repair = next(message for message in harness.messages if isinstance(message, ToolResultMessage))
    assert repair.tool_call_id == "call-1"
    listener_ends = [
        event.message.tool_call_id
        for event in seen
        if isinstance(event, MessageEndEvent) and isinstance(event.message, ToolResultMessage)
    ]
    assert listener_ends == ["call-1"]
    consumer_ends = [
        event.message.tool_call_id
        for event in events
        if isinstance(event, MessageEndEvent) and isinstance(event.message, ToolResultMessage)
    ]
    assert consumer_ends == ["call-1"]


class _HintRecordingProvider(FakeProvider):
    """Records the long-lived cache hint each request was made under."""

    def __init__(self, streams: list[list[object]]) -> None:
        super().__init__(streams)  # type: ignore[arg-type]
        self.long_lived: list[bool] = []

    def stream_response(self, **kwargs: object):  # type: ignore[no-untyped-def,override]
        from tau_agent.cache_hints import conversation_long_lived

        self.long_lived.append(conversation_long_lived())
        return super().stream_response(**kwargs)  # type: ignore[arg-type]


@pytest.mark.anyio
@pytest.mark.parametrize("long_lived", [True, False])
async def test_every_request_carries_the_conversation_long_lived_hint(long_lived: bool) -> None:
    call = ToolCall(id="call-1", name="noop", arguments={})

    async def noop(
        tool_call_id: str, arguments: Mapping[str, JSONValue], *_: object
    ) -> AgentToolResult:
        return AgentToolResult(content=[TextContent(text="ok")])

    provider = _HintRecordingProvider(
        [
            [
                assistant_start(),
                tool_call_end(call),
                assistant_done(AssistantMessage(content=[call])),
            ],
            [assistant_start(), assistant_done(AssistantMessage(content="done"))],
        ]
    )
    harness = AgentHarness(
        AgentHarnessConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            tools=[
                AgentTool(name="noop", label="noop", description="", parameters={}, execute_fn=noop)
            ],
            long_lived=long_lived,
        )
    )

    [event async for event in harness.prompt("Hi")]

    assert provider.long_lived == [long_lived, long_lived]


def test_discard_follow_up_drops_that_message_not_an_equal_one() -> None:
    harness = AgentHarness(AgentHarnessConfig(provider=FakeProvider([]), model="fake", system=""))
    theirs = UserMessage(content="Go on.", timestamp=1)
    ours = UserMessage(content="Go on.", timestamp=1)
    assert theirs == ours
    harness.follow_up_message(theirs)
    harness.follow_up_message(ours)

    harness.discard_follow_up(ours)

    [left] = harness.queued_messages.follow_up
    assert left is theirs
