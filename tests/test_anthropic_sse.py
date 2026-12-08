import json
from collections.abc import AsyncIterator

import httpx2
import pytest

from tau_agent import ThinkingContent, UserMessage
from tau_agent.provider_events import AssistantRetryEvent
from tau_ai import AnthropicConfig, AnthropicProvider, AssistantDoneEvent, AssistantErrorEvent


async def _collect(stream: AsyncIterator[object]) -> list[object]:
    return [event async for event in stream]


@pytest.mark.anyio
async def test_anthropic_provider_ignores_empty_data_frames() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            text=(
                'data: {"type":"message_start","message":{"usage":{}}}\n\n'
                "data:\n\n"
                'data: {"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":"ok"}}\n\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                '"usage":{"output_tokens":1}}\n\n'
                'data: {"type":"message_stop"}\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            AnthropicConfig(
                api_key="test-key",
                base_url="https://example.test/v1",
            ),
            client=client,
        )
        events = await _collect(
            provider.stream_response(
                model="claude-test",
                system="You are Tau.",
                messages=[UserMessage(content="Say ok")],
                tools=[],
            )
        )

    assert isinstance(events[-1], AssistantDoneEvent)
    assert events[-1].message.text == "ok"


@pytest.mark.anyio
async def test_anthropic_provider_ignores_done_sentinel() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            text=(
                'data: {"type":"message_start","message":{"usage":{}}}\n\n'
                'data: {"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":"ok"}}\n\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                '"usage":{"output_tokens":1}}\n\n'
                "data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            AnthropicConfig(
                api_key="test-key",
                base_url="https://example.test/v1",
            ),
            client=client,
        )
        events = await _collect(
            provider.stream_response(
                model="claude-test",
                system="You are Tau.",
                messages=[UserMessage(content="Say ok")],
                tools=[],
            )
        )

    assert isinstance(events[-1], AssistantDoneEvent)
    assert events[-1].message.text == "ok"


def _sse(*events: dict[str, object]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


async def _stream_once(body: str, requests: list[httpx2.Request] | None = None) -> list[object]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(request)
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            AnthropicConfig(api_key="test-key", base_url="https://example.test/v1"),
            client=client,
        )
        return await _collect(
            provider.stream_response(
                model="claude-test",
                system="You are Tau.",
                messages=[UserMessage(content="Go")],
                tools=[],
            )
        )


@pytest.mark.anyio
async def test_anthropic_provider_keeps_signature_per_thinking_block() -> None:
    events = await _stream_once(
        _sse(
            {"type": "message_start", "message": {"usage": {}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "first"},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "SIG1"},
            },
            {"type": "content_block_start", "index": 1, "content_block": {"type": "thinking"}},
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "thinking_delta", "thinking": "second"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "signature_delta", "signature": "SIG2"},
            },
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "message_stop"},
        )
    )

    assert isinstance(events[-1], AssistantDoneEvent)
    thinking = [b for b in events[-1].message.content if isinstance(b, ThinkingContent)]
    assert [(b.thinking, b.thinking_signature) for b in thinking] == [
        ("first", "SIG1"),
        ("second", "SIG2"),
    ]


@pytest.mark.anyio
async def test_a_thinking_block_with_only_a_signature_keeps_its_place() -> None:
    # With thinking display omitted, a block can bring a signature and no text;
    # the next block's signature must still land on the next block.
    events = await _stream_once(
        _sse(
            {"type": "message_start", "message": {"usage": {}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "SIG_A"},
            },
            {"type": "content_block_start", "index": 1, "content_block": {"type": "thinking"}},
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "thinking_delta", "thinking": "hm"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "signature_delta", "signature": "SIG_B"},
            },
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {"type": "redacted_thinking", "data": "REDACTED_C"},
            },
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "message_stop"},
        )
    )

    assert isinstance(events[-1], AssistantDoneEvent)
    thinking = [b for b in events[-1].message.content if isinstance(b, ThinkingContent)]
    assert [(b.thinking, b.thinking_signature, b.redacted) for b in thinking] == [
        ("", "SIG_A", False),
        ("hm", "SIG_B", False),
        ("", "REDACTED_C", True),
    ]


@pytest.mark.anyio
async def test_anthropic_provider_keeps_and_replays_redacted_thinking() -> None:
    events = await _stream_once(
        _sse(
            {"type": "message_start", "message": {"usage": {}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "redacted_thinking", "data": "ENC"},
            },
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text"}},
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "ok"},
            },
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "message_stop"},
        )
    )

    assert isinstance(events[-1], AssistantDoneEvent)
    message = events[-1].message
    assert message.content[0] == ThinkingContent(
        thinking="", thinking_signature="ENC", redacted=True
    )

    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            text=_sse({"type": "message_stop"}),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            AnthropicConfig(api_key="test-key", base_url="https://example.test/v1"),
            client=client,
        )
        await _collect(
            provider.stream_response(
                model="claude-test",
                system="You are Tau.",
                # fram replays thinking only within the turn being continued,
                # so the redacted block must belong to the latest assistant step.
                messages=[UserMessage(content="Go"), message],
                tools=[],
            )
        )

    assistant = json.loads(requests[0].content)["messages"][1]
    assert assistant["content"][0] == {"type": "redacted_thinking", "data": "ENC"}


class _Dropped(httpx2.AsyncByteStream):
    """A body whose connection drops after `text`."""

    def __init__(self, text: str) -> None:
        self.text = text

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.text.encode()
        raise httpx2.ReadError("stream dropped")


async def _stream_bodies(*bodies: str | _Dropped) -> tuple[list[object], int]:
    sent = list(bodies)
    requests = 0

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal requests
        requests += 1
        body = sent.pop(0)
        headers = {"content-type": "text/event-stream"}
        if isinstance(body, _Dropped):
            return httpx2.Response(200, stream=body, headers=headers)
        return httpx2.Response(200, text=body, headers=headers)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            AnthropicConfig(
                api_key="test-key",
                base_url="https://example.test/v1",
                max_retry_delay_seconds=0,
            ),
            client=client,
        )
        events = await _collect(
            provider.stream_response(
                model="claude-test",
                system="You are Tau.",
                messages=[UserMessage(content="Say ok")],
                tools=[],
            )
        )
    return events, requests


@pytest.mark.anyio
async def test_anthropic_provider_errors_when_stream_ends_without_stop_reason() -> None:
    events, requests = await _stream_bodies(
        'data: {"type":"message_start","message":{"usage":{}}}\n\n'
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"half"}}\n\n'
    )

    # Text already sent is not asked for again: an error that keeps it.
    assert requests == 1
    assert isinstance(events[-1], AssistantErrorEvent)
    assert events[-1].error.error_message == (
        "the stream ended before the model finished its answer"
    )
    assert events[-1].error.text == "half"


@pytest.mark.anyio
async def test_anthropic_provider_retries_a_stream_cut_short_after_only_thinking() -> None:
    events, requests = await _stream_bodies(
        _sse(
            {"type": "message_start", "message": {"usage": {}}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "Hmm"},
            },
        ),
        _sse(
            {"type": "message_start", "message": {"usage": {}}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            },
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "message_stop"},
        ),
    )

    assert requests == 2
    (retry,) = [event for event in events if isinstance(event, AssistantRetryEvent)]
    assert "thinking, then the stream ended before the model finished" in retry.message
    assert isinstance(events[-1], AssistantDoneEvent)
    assert events[-1].message.text == "ok"


_THINKING = {"type": "content_block_delta", "index": 0}
_HMM = {**_THINKING, "delta": {"type": "thinking_delta", "thinking": "Hmm"}}
_OK = _sse(
    {"type": "message_start", "message": {"usage": {}}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
    {"type": "message_stop"},
)


@pytest.mark.anyio
async def test_a_connection_dropped_after_only_thinking_is_retried_once() -> None:
    # As for a stream that ends cleanly after thinking: once, not until the
    # retries run out, since each attempt costs a full round of thinking.
    events, requests = await _stream_bodies(
        _Dropped(_sse({"type": "message_start", "message": {"usage": {}}}, _HMM)),
        _OK,
    )

    assert requests == 2
    (retry,) = [event for event in events if isinstance(event, AssistantRetryEvent)]
    assert "after thinking, then network error" in retry.message
    assert isinstance(events[-1], AssistantDoneEvent)
    assert events[-1].message.text == "ok"

    dropped = _Dropped(_sse({"type": "message_start", "message": {"usage": {}}}, _HMM))
    events, requests = await _stream_bodies(dropped, _Dropped(dropped.text), _OK)
    assert requests == 2
    assert isinstance(events[-1], AssistantErrorEvent)


@pytest.mark.anyio
async def test_a_stream_error_after_only_thinking_is_retried_once() -> None:
    start = {"type": "message_start", "message": {"usage": {}}}
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    events, requests = await _stream_bodies(_sse(start, _HMM, overloaded), _OK)

    assert requests == 2
    (retry,) = [event for event in events if isinstance(event, AssistantRetryEvent)]
    assert "after thinking, then stream error (overloaded_error)" in retry.message
    assert events[-1].message.text == "ok"

    # The one retry after thinking is shared: a clean cut after thinking spends
    # it, so a dropped connection after thinking next is not asked again.
    events, requests = await _stream_bodies(_sse(start, _HMM), _Dropped(_sse(start, _HMM)), _OK)
    assert requests == 2
    assert isinstance(events[-1], AssistantErrorEvent)


@pytest.mark.anyio
async def test_a_signature_alone_counts_as_thinking_for_the_one_retry() -> None:
    start = {"type": "message_start", "message": {"usage": {}}}
    signed = {**_THINKING, "delta": {"type": "signature_delta", "signature": "sig"}}
    _events, requests = await _stream_bodies(
        _Dropped(_sse(start, signed)), _Dropped(_sse(start, signed)), _OK
    )

    assert requests == 2


@pytest.mark.anyio
async def test_a_done_sentinel_does_not_end_a_reply_with_no_whole_answer() -> None:
    start = {"type": "message_start", "message": {"usage": {}}}
    # Nothing yet: retried, as a stream cut short.
    events, requests = await _stream_bodies(_sse(start) + "data: [DONE]\n\n", _OK)
    assert requests == 2
    assert events[-1].message.text == "ok"

    # A tool call cut part way must not run.
    tool_start = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "tool_use", "id": "call-1", "name": "bash"},
    }
    half = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"command": "rm'},
    }
    events, requests = await _stream_bodies(_sse(start, tool_start, half) + "data: [DONE]\n\n")
    assert requests == 1
    assert isinstance(events[-1], AssistantErrorEvent)
    assert "tool call" in events[-1].error.error_message


@pytest.mark.anyio
async def test_a_done_sentinel_ends_a_stream_without_message_stop() -> None:
    # A gateway may end with [DONE] alone; that is the end, not a stream cut short.
    events, requests = await _stream_bodies(
        _sse(
            {"type": "message_start", "message": {"usage": {}}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            },
        )
        + "data: [DONE]\n\n"
    )

    assert requests == 1
    assert isinstance(events[-1], AssistantDoneEvent)
    assert events[-1].message.text == "ok"


@pytest.mark.anyio
async def test_a_json_answer_is_an_error_with_its_message_not_a_cut_stream() -> None:
    requests = 0

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal requests
        requests += 1
        return httpx2.Response(
            200,
            json={"error": {"type": "gateway", "message": "quota exhausted"}},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            AnthropicConfig(api_key="test-key", base_url="https://example.test/v1"),
            client=client,
        )
        events = await _collect(
            provider.stream_response(
                model="claude-test",
                system="You are Tau.",
                messages=[UserMessage(content="Go")],
                tools=[],
            )
        )

    assert requests == 1
    assert isinstance(events[-1], AssistantErrorEvent)
    assert "quota exhausted" in (events[-1].error.error_message or "")
    assert not any(isinstance(event, AssistantRetryEvent) for event in events)
