"""How the agent loop ends a reply whose provider goes silent or breaks."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable

import pytest

from pi_event_helpers import assistant_done, assistant_start, text_delta
from tau_agent import (
    AgentEvent,
    AgentHarness,
    AgentHarnessConfig,
    AgentMessage,
    AssistantMessage,
    MessageEndEvent,
    SimpleCancellationToken,
    UserMessage,
)
from tau_agent.loop import run_agent_loop
from tau_agent.provider_events import AssistantRetryEvent


class _Provider:
    def __init__(self, stream: Callable[[], AsyncIterator[object]]) -> None:
        self._stream = stream

    def stream_response(self, **_kwargs: object) -> AsyncIterator[object]:
        return self._stream()


async def _run(
    stream: Callable[[], AsyncIterator[object]], signal: SimpleCancellationToken | None = None
) -> tuple[list[AgentEvent], AssistantMessage]:
    messages: list[AgentMessage] = [UserMessage(content="Say ok")]
    events = [
        event
        async for event in run_agent_loop(
            provider=_Provider(stream),  # type: ignore[arg-type]
            model="fake",
            system="You are Tau.",
            messages=messages,
            tools=[],
            signal=signal,
        )
    ]
    final = messages[-1]
    assert isinstance(final, AssistantMessage)
    return events, final


def _replies(events: list[AgentEvent]) -> list[MessageEndEvent]:
    return [
        event
        for event in events
        if isinstance(event, MessageEndEvent) and isinstance(event.message, AssistantMessage)
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("said", ["", "Let me"])
async def test_a_cancel_ends_a_silent_stream_and_closes_it(said: str) -> None:
    signal = SimpleCancellationToken()
    closed: list[bool] = []

    async def silent() -> AsyncIterator[object]:
        try:
            yield assistant_start()
            if said:
                yield text_delta(said)
            asyncio.get_running_loop().call_later(0.01, signal.cancel)
            await asyncio.sleep(30)
        finally:
            closed.append(True)

    started = time.monotonic()
    events, final = await _run(silent, signal)

    assert time.monotonic() - started < 5
    assert closed == [True]
    assert final.stop_reason == "aborted"
    assert final.error_message == "Operation aborted"
    assert final.text == said
    assert len(_replies(events)) == 1
    assert events[-1].type == "agent_end"


@pytest.mark.anyio
async def test_a_stream_that_goes_on_after_its_cancel_is_closed_too() -> None:
    signal = SimpleCancellationToken()
    closed = asyncio.Event()

    async def stubborn() -> AsyncIterator[object]:
        try:
            yield assistant_start()
            asyncio.get_running_loop().call_later(0.01, signal.cancel)
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                yield text_delta("still here")
        finally:
            closed.set()

    _, final = await _run(stubborn, signal)

    assert final.stop_reason == "aborted"
    await asyncio.wait_for(closed.wait(), 5)


@pytest.mark.anyio
async def test_cancelling_the_task_that_runs_the_loop_closes_the_stream() -> None:
    waiting, closed = asyncio.Event(), asyncio.Event()

    async def silent() -> AsyncIterator[object]:
        try:
            yield assistant_start()
            waiting.set()
            await asyncio.sleep(30)
        finally:
            closed.set()

    run = asyncio.create_task(_run(silent, SimpleCancellationToken()))
    await asyncio.wait_for(waiting.wait(), 5)
    run.cancel()

    with pytest.raises(asyncio.CancelledError):
        await run
    assert closed.is_set()


@pytest.mark.anyio
async def test_a_stream_is_opened_read_and_closed_in_one_task() -> None:
    # A timeout or cancel scope must be left in the task that entered it.
    tasks: list[object] = []

    async def scoped() -> AsyncIterator[object]:
        tasks.append(asyncio.current_task())
        try:
            async with asyncio.timeout(30):
                yield assistant_start()
                tasks.append(asyncio.current_task())
                yield assistant_done({"content": "ok"})
        finally:
            tasks.append(asyncio.current_task())

    _events, final = await _run(scoped, SimpleCancellationToken())

    assert final.text == "ok"
    assert len(tasks) == 3
    assert len(set(tasks)) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("with_signal", [False, True])
async def test_an_exception_from_a_provider_ends_the_reply_as_an_error(with_signal: bool) -> None:
    async def broken() -> AsyncIterator[object]:
        yield assistant_start()
        yield text_delta("half an ans")
        raise ValueError("unreadable chunk")

    events, final = await _run(broken, SimpleCancellationToken() if with_signal else None)

    assert final.stop_reason == "error"
    assert final.error_message == "Provider stream failed: ValueError: unreadable chunk"
    assert final.text == "half an ans"
    assert final.diagnostics is not None
    error = final.diagnostics[-1].error
    assert error is not None
    assert (error.name, error.message) == ("ValueError", "unreadable chunk")
    assert "in broken" in (error.stack or "")
    assert len(_replies(events)) == 1
    assert events[-1].type == "agent_end"


@pytest.mark.anyio
@pytest.mark.parametrize("with_signal", [False, True])
async def test_a_provider_that_cannot_start_a_stream_ends_the_reply_as_an_error(
    with_signal: bool,
) -> None:
    def refuses() -> AsyncIterator[object]:
        raise RuntimeError("no client")

    events, final = await _run(refuses, SimpleCancellationToken() if with_signal else None)

    assert final.stop_reason == "error"
    assert "no client" in (final.error_message or "")
    assert [event.type for event in events if event.type.startswith("message")][-2:] == [
        "message_start",
        "message_end",
    ]


@pytest.mark.anyio
async def test_an_exception_after_the_reply_is_whole_leaves_it_whole() -> None:
    async def breaks_on_close() -> AsyncIterator[object]:
        yield assistant_start()
        yield assistant_done({"content": "ok"})
        raise ValueError("connection already closed")

    events, final = await _run(breaks_on_close)

    assert final.stop_reason == "stop"
    assert final.text == "ok"
    assert len(_replies(events)) == 1


@pytest.mark.anyio
async def test_a_failed_reply_does_not_keep_text_from_before_a_retry() -> None:
    async def retried() -> AsyncIterator[object]:
        yield assistant_start()
        yield text_delta("first try")
        yield AssistantRetryEvent(attempt=2, max_attempts=2, delay_seconds=0, message="again")
        raise ValueError("broken")

    _events, final = await _run(retried)

    assert final.stop_reason == "error"
    assert final.text == ""


@pytest.mark.anyio
async def test_a_harness_can_be_prompted_again_after_a_provider_exception() -> None:
    calls = 0

    async def first_breaks() -> AsyncIterator[object]:
        nonlocal calls
        calls += 1
        yield assistant_start()
        if calls == 1:
            raise RecursionError("nested too deep")
        yield assistant_done({"content": "ok"})

    harness = AgentHarness(
        AgentHarnessConfig(
            provider=_Provider(first_breaks),  # type: ignore[arg-type]
            model="fake",
            system="You are Tau.",
            tools=[],
        )
    )
    async for _event in harness.prompt("Say ok"):
        pass
    async for _event in harness.prompt("Again"):
        pass

    reasons = [
        message.stop_reason for message in harness.messages if isinstance(message, AssistantMessage)
    ]
    assert reasons == ["error", "stop"]
