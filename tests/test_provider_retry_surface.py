"""Provider transport retries surface as transient status, not silence."""

from __future__ import annotations

from collections.abc import AsyncIterator

import anyio
import pytest

from pi_event_helpers import assistant_done, assistant_start, text_delta, thinking_delta
from tau_agent import AgentMessage, AssistantMessage, ProviderRetryEvent, UserMessage
from tau_agent.loop import run_agent_loop
from tau_agent.messages import ThinkingContent
from tau_agent.provider_events import (
    AssistantDoneEvent,
    AssistantRetryEvent,
    ThinkingDeltaEvent,
)
from tau_ai import FakeProvider
from tau_ai._provider_events import ProviderRetryEvent as TransportRetryEvent
from tau_ai._provider_events import ProviderThinkingDeltaEvent
from tau_ai.stream import canonicalize_provider_stream
from tau_coding.reasoning_guard import cut_looping_reasoning
from tau_coding.rendering.plain import FinalTextRenderer
from tau_coding.tui import TuiEventAdapter, TuiState


def _transport_retry(attempt: int = 0) -> TransportRetryEvent:
    return TransportRetryEvent(
        attempt=attempt + 1,
        max_attempts=5,
        delay_seconds=0.25,
        message=f"Retrying provider request {attempt + 2}/5 after network error in 0.25s.",
    )


async def _source(*events: object) -> AsyncIterator[object]:
    for event in events:
        yield event


@pytest.mark.anyio
async def test_canonicalize_surfaces_transport_retries_as_stream_events() -> None:
    stream = canonicalize_provider_stream(
        _source(_transport_retry()), api="openai-completions", provider="llama", model="m"
    )
    events = [event async for event in stream]
    assert [event for event in events if isinstance(event, AssistantRetryEvent)] == [
        AssistantRetryEvent(
            attempt=1,
            max_attempts=5,
            delay_seconds=0.25,
            message="Retrying provider request 2/5 after network error in 0.25s.",
        )
    ]


@pytest.mark.anyio
async def test_a_retry_drops_the_thinking_streamed_before_it() -> None:
    stream = canonicalize_provider_stream(
        _source(
            ProviderThinkingDeltaEvent(delta="first try"),
            _transport_retry(),
            ProviderThinkingDeltaEvent(delta="second"),
        ),
        api="openai-completions",
        provider="llama",
        model="m",
    )
    deltas = [event async for event in stream if isinstance(event, ThinkingDeltaEvent)]
    assert deltas[-1].partial.content == [ThinkingContent(thinking="second")]
    assert deltas[-1].content_index == 0


@pytest.mark.anyio
async def test_the_reasoning_guard_counts_a_retried_attempt_afresh() -> None:
    # Each attempt thinks 60 characters, under the 100 budget; together they
    # would be over it.
    stream = cut_looping_reasoning(
        canonicalize_provider_stream(
            _source(
                ProviderThinkingDeltaEvent(delta="a" * 30 + " b" * 15),
                _transport_retry(),
                ProviderThinkingDeltaEvent(delta="c" * 30 + " d" * 15),
            ),
            api="openai-completions",
            provider="llama",
            model="m",
        ),
        budget=100,
    )
    events = [event async for event in stream]
    assert not any(isinstance(event, AssistantDoneEvent) for event in events)


@pytest.mark.anyio
async def test_agent_loop_emits_provider_retry_status_events() -> None:
    provider = FakeProvider(
        [
            [
                AssistantRetryEvent(
                    attempt=1,
                    max_attempts=5,
                    delay_seconds=0.25,
                    message="Retrying provider request 2/5 after the server sent nothing for 60 s.",
                ),
                assistant_start(),
                text_delta("Hi"),
                assistant_done(AssistantMessage(content="Hi", model="fake")),
            ]
        ]
    )
    events = [
        event
        async for event in run_agent_loop(
            provider=provider,
            model="fake",
            system="You are a test.",
            messages=[UserMessage(content="hello")],
            tools=[],
        )
    ]
    retries = [event for event in events if isinstance(event, ProviderRetryEvent)]
    assert [
        (event.attempt, event.max_attempts, event.delay_seconds, event.message) for event in retries
    ] == [(1, 5, 0.25, "Retrying provider request 2/5 after the server sent nothing for 60 s.")]
    # The run still completes normally around the status events.
    assert any(
        getattr(event, "message", None) is not None
        and getattr(getattr(event, "message", None), "text", None) == "Hi"
        for event in events
    )


@pytest.mark.anyio
async def test_time_to_first_output_is_taken_from_the_attempt_that_was_kept() -> None:
    # The first attempt's thinking is dropped by the retry; the reply's first
    # output is the second attempt's, which came 50 ms or more later.
    class ThinksThenRetries:
        async def stream_response(self, **_kwargs: object) -> AsyncIterator[object]:
            yield assistant_start()
            yield thinking_delta("first")
            yield AssistantRetryEvent(
                attempt=1, max_attempts=3, delay_seconds=0, message="Retrying."
            )
            await anyio.sleep(0.05)
            yield text_delta("Hi")
            yield assistant_done(AssistantMessage(content="Hi", model="fake"))

    messages: list[AgentMessage] = [UserMessage(content="hello")]
    async for _event in run_agent_loop(
        provider=ThinksThenRetries(),  # type: ignore[arg-type]
        model="fake",
        system="",
        messages=messages,
        tools=[],
    ):
        pass
    reply = messages[-1]
    assert isinstance(reply, AssistantMessage) and reply.timing is not None
    assert (reply.timing.time_to_first_output_ms or 0) >= 50


def test_final_text_renderer_logs_retries_to_the_console(
    capsys: pytest.CaptureFixture[str],
) -> None:
    renderer = FinalTextRenderer()
    renderer.render(
        ProviderRetryEvent(attempt=1, max_attempts=5, delay_seconds=0.25, message="retrying")
    )
    assert capsys.readouterr().err == "… retrying\n"


def test_tui_adapter_shows_retries_as_status() -> None:
    state = TuiState()
    adapter = TuiEventAdapter(state)
    adapter.apply(
        ProviderRetryEvent(attempt=1, max_attempts=5, delay_seconds=0.25, message="retrying")
    )
    assert [(item.role, item.text) for item in state.items] == [("status", "… retrying")]
