"""A Mistral or Codex stream that closes before the model has finished."""

import json
from collections.abc import AsyncIterator

import httpx2
import pytest

from tau_agent import UserMessage
from tau_ai import (
    AssistantDoneEvent,
    AssistantErrorEvent,
    OpenAICodexConfig,
    OpenAICodexCredentials,
    OpenAICodexProvider,
    OpenAICompatibleConfig,
)
from tau_ai.events import AssistantRetryEvent
from tau_ai.mistral import MistralConversationsProvider


def _sse(*chunks: object) -> str:
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)


def _delta(finish: str | None = None, **delta: object) -> dict[str, object]:
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def _call(arguments: str, **function: object) -> dict[str, object]:
    return {"index": 0, "id": "call00001", "function": {"arguments": arguments, **function}}


async def _credentials() -> OpenAICodexCredentials:
    return OpenAICodexCredentials(access_token="token", account_id="account")


async def _stream(name: str, *bodies: str) -> tuple[list[object], int]:
    """The events of a request answered by each of `bodies` in turn."""
    requests = 0

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal requests
        body = bodies[min(requests, len(bodies) - 1)]
        requests += 1
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider: MistralConversationsProvider | OpenAICodexProvider
        if name == "mistral":
            provider = MistralConversationsProvider(
                OpenAICompatibleConfig(
                    api_key="k",
                    base_url="https://example.test/v1",
                    max_retries=1,
                    max_retry_delay_seconds=0,
                ),
                client=client,
            )
        else:
            provider = OpenAICodexProvider(
                OpenAICodexConfig(
                    credential_resolver=_credentials,
                    base_url="https://example.test",
                    max_retries=1,
                    max_retry_delay_seconds=0,
                ),
                client=client,
            )
        stream: AsyncIterator[object] = provider.stream_response(
            model="model-x",
            system="You are Tau.",
            messages=[UserMessage(content="Say ok")],
            tools=[],
        )
        return [event async for event in stream], requests


_TEXT = {
    "mistral": _sse(_delta(content="partial")),
    "codex": _sse({"type": "response.output_text.delta", "delta": "partial"}),
}
_THINKING = {
    "mistral": _sse(_delta(content=[{"type": "thinking", "thinking": "Hmm"}])),
    "codex": _sse({"type": "response.reasoning_summary_text.delta", "delta": "Hmm"}),
}
_ITEM = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "write"}
_TOOL_CALL = {
    "mistral": _sse(_delta(tool_calls=[_call('{"path": "a', name="write")])),
    "codex": _sse(
        {"type": "response.output_item.added", "output_index": 0, "item": _ITEM},
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '{"path": "a',
        },
    ),
}
_WHOLE = {
    "mistral": _sse(_delta(content="ok"), _delta("stop")),
    "codex": _sse(
        {"type": "response.output_text.delta", "delta": "ok"},
        {"type": "response.completed", "response": {"status": "completed"}},
    ),
}
_PROVIDERS = pytest.mark.parametrize("name", ["mistral", "codex"])


@pytest.mark.anyio
@_PROVIDERS
async def test_an_answer_cut_short_is_an_error_that_keeps_its_text(name: str) -> None:
    events, requests = await _stream(name, _TEXT[name])

    assert requests == 1
    assert isinstance(events[-1], AssistantErrorEvent)
    assert events[-1].error.error_message == (
        "the stream ended before the model finished its answer"
    )
    assert events[-1].error.text == "partial"


@pytest.mark.anyio
@_PROVIDERS
async def test_a_tool_call_cut_short_is_an_error(name: str) -> None:
    events, requests = await _stream(name, _TOOL_CALL[name])

    assert requests == 1
    assert isinstance(events[-1], AssistantErrorEvent)
    assert events[-1].error.error_message == "the stream ended in the middle of a tool call"


@pytest.mark.anyio
@_PROVIDERS
async def test_a_stream_that_said_nothing_is_asked_for_again(name: str) -> None:
    events, requests = await _stream(name, "", _WHOLE[name])

    assert requests == 2
    (retry,) = [event for event in events if isinstance(event, AssistantRetryEvent)]
    assert "the stream ended before the model finished" in retry.message
    assert isinstance(events[-1], AssistantDoneEvent)
    assert events[-1].message.text == "ok"


@pytest.mark.anyio
@_PROVIDERS
async def test_a_stream_that_only_ever_thinks_ends_as_an_error(name: str) -> None:
    events, _requests = await _stream(name, _THINKING[name])

    assert isinstance(events[-1], AssistantErrorEvent)
    message = events[-1].error.error_message
    assert message is not None
    assert "request for model model-x failed" in message
    assert message.endswith(": the stream ended before the model finished")


@pytest.mark.anyio
@_PROVIDERS
async def test_a_finished_stream_needs_no_done_marker(name: str) -> None:
    events, requests = await _stream(name, _WHOLE[name])

    assert requests == 1
    assert isinstance(events[-1], AssistantDoneEvent)


@pytest.mark.anyio
async def test_mistral_keeps_a_tool_call_name_that_later_pieces_leave_empty() -> None:
    events, _requests = await _stream(
        "mistral",
        _sse(
            _delta(tool_calls=[_call('{"path": ', name="write")]),
            _delta("tool_calls", tool_calls=[_call('"a"}', name="") | {"id": ""}]),
        ),
    )

    assert isinstance(events[-1], AssistantDoneEvent)
    (call,) = events[-1].message.tool_calls
    assert (call.id, call.name, call.arguments) == ("call00001", "write", {"path": "a"})
