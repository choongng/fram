"""A chat-completions stream that ends before the model finished is retried,
not taken for a finished, empty reply; one that carried an answer is kept, and
one that stopped inside a tool call is an error."""

import json
from collections.abc import Mapping

import httpx2
import pytest

from tau_agent import AgentMessage, AssistantMessage, ProviderRetryEvent, UserMessage
from tau_agent.loop import run_agent_loop
from tau_agent.messages import content_filtered
from tau_ai import OpenAICompatibleConfig, OpenAICompatibleProvider
from tau_coding.guards import OutputLimitNudges
from tau_coding.session_types import is_context_overflow_error

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _body(chunks: list[Mapping[str, object]], *, done: bool) -> str:
    text = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return text + ("data: [DONE]\n\n" if done else "")


THINKING = {"choices": [{"delta": {"reasoning_content": "The user asks about the release notes"}}]}
ANSWER = {"choices": [{"delta": {"content": "The release added..."}, "finish_reason": "stop"}]}
TEXT = {"choices": [{"delta": {"content": "The release added..."}}]}
TOOL_START = {
    "choices": [
        {
            "delta": {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call-1",
                        "function": {"name": "write", "arguments": '{"path": "a.txt", "con'},
                    }
                ]
            }
        }
    ]
}


async def _reply(
    bodies: list[str | httpx2.Response],
) -> tuple[AssistantMessage, int, list[str]]:
    sent: list[str] = []

    def server(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        body = bodies.pop(0)
        if isinstance(body, httpx2.Response):
            return body
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    retries: list[str] = []
    messages: list[AgentMessage] = [UserMessage(content="what did the release add?")]
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(server)) as client:
        provider = OpenAICompatibleProvider(
            OpenAICompatibleConfig(
                api_key="k", base_url="https://example.test/v1", max_retry_delay_seconds=0
            ),
            client=client,
        )
        async for event in run_agent_loop(
            provider=provider, model="m", system="", messages=messages, tools=[]
        ):
            if isinstance(event, ProviderRetryEvent):
                retries.append(event.message)
    reply = messages[-1]
    assert isinstance(reply, AssistantMessage)
    return reply, len(sent), retries


async def test_a_stream_cut_off_mid_thought_is_asked_again() -> None:
    reply, requests, retries = await _reply(
        [_body([THINKING], done=False), _body([ANSWER], done=True)]
    )
    assert requests == 2
    assert reply.text == "The release added..."
    assert reply.stop_reason == "stop"
    assert retries == [
        "Retrying provider request 2/5 after thinking, then the stream ended before the "
        "model finished."
    ]


async def test_an_empty_finish_reason_counts_as_none() -> None:
    blank = {"choices": [{"delta": {}, "finish_reason": ""}]}
    reply, requests, retries = await _reply(
        [_body([blank], done=False), _body([ANSWER], done=True)]
    )
    assert requests == 2 and reply.text == "The release added..."
    assert retries == [
        "Retrying provider request 2/5 after the stream ended before the model finished."
    ]


async def test_a_stream_cut_off_again_is_an_error_not_an_empty_reply() -> None:
    reply, _, _ = await _reply([_body([], done=False)] * 5)
    assert reply.stop_reason == "error"
    assert "ended before" in (reply.error_message or "")


async def test_a_finished_stream_without_done_is_fine() -> None:
    reply, requests, _ = await _reply([_body([ANSWER], done=False)])
    assert requests == 1 and reply.text == "The release added..."


async def test_text_without_finish_reason_or_done_is_kept_as_the_answer() -> None:
    # Some servers end a stream with neither; once an answer was sent, it is
    # taken as finished, not asked for again.
    reply, requests, retries = await _reply([_body([TEXT], done=False)])
    assert requests == 1 and retries == []
    assert reply.text == "The release added..."
    assert reply.stop_reason == "stop"


async def test_a_stream_cut_off_inside_a_tool_call_is_an_error_and_the_call_does_not_run() -> None:
    reply, requests, retries = await _reply([_body([TEXT, TOOL_START], done=False)])
    assert requests == 1 and retries == []
    assert reply.stop_reason == "error"
    assert reply.error_message == "the stream ended in the middle of a tool call"
    assert not reply.tool_calls


async def test_an_error_sent_in_the_stream_keeps_the_servers_text_and_is_not_retried() -> None:
    error = {
        "error": {
            "message": "request (40000 tokens) exceeds the available context size (32768 tokens)",
            "type": "exceed_context_size_error",
        }
    }
    reply, requests, retries = await _reply([_body([error], done=False)])
    assert requests == 1 and retries == []
    assert reply.stop_reason == "error"
    assert reply.error_message == (
        "request (40000 tokens) exceeds the available context size (32768 tokens)"
    )
    assert is_context_overflow_error(reply)


async def test_a_json_body_instead_of_a_stream_is_an_error_not_retried() -> None:
    plain = httpx2.Response(200, json={"error": {"message": "streaming is not supported"}})
    reply, requests, retries = await _reply([plain])
    assert requests == 1 and retries == []
    assert reply.stop_reason == "error"
    assert "not an event stream: streaming is not supported" in (reply.error_message or "")


def _gave_up(reason: str) -> dict[str, object]:
    return {"choices": [{"delta": {}, "finish_reason": reason}]}


@pytest.mark.parametrize("reason", ["insufficient_system_resource", "aborted", "error"])
async def test_a_reply_the_server_gave_up_on_is_not_taken_as_finished(reason: str) -> None:
    gave_up = _gave_up(reason)

    # Nothing said yet: asked again.
    reply, requests, _ = await _reply(
        [_body([THINKING, gave_up], done=True), _body([ANSWER], done=True)]
    )
    assert requests == 2 and reply.stop_reason == "stop"

    # Part of an answer: an error that keeps it.
    reply, requests, _ = await _reply([_body([TEXT, gave_up], done=True)])
    assert requests == 1 and reply.stop_reason == "error"
    assert reply.text == "The release added..."
    assert reply.error_message == "the stream ended before the model finished its answer"

    # Part of a tool call: an error, and the call does not run.
    reply, requests, _ = await _reply([_body([TOOL_START, gave_up], done=True)])
    assert requests == 1 and reply.stop_reason == "error"
    assert not reply.tool_calls


async def test_an_answer_stopped_by_a_content_filter_is_marked_as_cut_off() -> None:
    reply, requests, _ = await _reply([_body([TEXT, _gave_up("content_filter")], done=True)])
    assert requests == 1 and reply.stop_reason == "length"
    assert reply.text == "The release added..."
    # It did not run out of room, so it is not asked to go on.
    assert content_filtered(reply)
    assert OutputLimitNudges(lambda: []).after_turn(reply) is None
