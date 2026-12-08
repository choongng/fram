"""`AnthropicProvider.refresh_prompt_cache`, the request a keepalive sends.

It must be the request `stream_response` sends for the same arguments, byte
for byte, or it would write the cache instead of reading it; and it must stop
at `message_start`, so the reply costs nothing. Requests go through a fake
httpx2 transport.
"""

import json
from typing import Any

import httpx2
import pytest

from anthropic_transport_helpers import OK_SSE
from tau_agent import UserMessage
from tau_agent.messages import AssistantMessage, TextContent, Usage
from tau_ai import AnthropicConfig, AnthropicProvider, AssistantDoneEvent, PromptCacheRefresher

_MODEL = "claude-test"
_START = (
    'data: {"type":"message_start","message":{"usage":{"input_tokens":3,'
    '"cache_read_input_tokens":120000,"cache_creation_input_tokens":0,"output_tokens":1}}}\n\n'
)


def _provider(captured: list[dict[str, Any]], body: str | int = OK_SSE) -> AnthropicProvider:
    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(json.loads(request.content.decode()))
        if isinstance(body, int):
            return httpx2.Response(body, text="{}")
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return AnthropicProvider(
        AnthropicConfig(api_key="test", base_url="https://example.test/v1", max_retries=0),
        client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )


_MESSAGES: list[Any] = [
    UserMessage(content="Read the file."),
    AssistantMessage(
        content=[TextContent(text="Done.")],
        api="anthropic-messages",
        model=_MODEL,
        usage=Usage(cache_ttl="1h"),
    ),
    UserMessage(content="Now summarize it."),
]


def test_the_anthropic_provider_can_refresh_its_cache() -> None:
    assert isinstance(_provider([]), PromptCacheRefresher)


@pytest.mark.anyio
async def test_a_refresh_sends_the_request_the_stream_sent() -> None:
    captured: list[dict[str, Any]] = []
    provider = _provider(captured)
    arguments: dict[str, Any] = {
        "model": _MODEL,
        "system": "You are a coding agent.",
        "messages": _MESSAGES,
        "tools": [],
    }
    ttl = None
    async for event in provider.stream_response(**arguments, long_lived=True):
        if isinstance(event, AssistantDoneEvent):
            ttl = event.message.usage.cache_ttl
            break
    assert ttl == "1h"
    await provider.refresh_prompt_cache(**arguments, cache_ttl=ttl)

    assert len(captured) == 2
    assert captured[1] == captured[0]


@pytest.mark.anyio
async def test_a_refresh_asks_for_the_ttl_it_is_given_whatever_the_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A short conversation idle past five minutes would now be sent at 1h; the
    # entry to read was written at 5m, so the refresh must ask for that.
    from tau_ai import anthropic

    monkeypatch.setattr(anthropic, "current_timestamp_ms", lambda: 10**13)
    captured: list[dict[str, Any]] = []
    provider = _provider(captured)

    short = [
        UserMessage(content="Read the file."),
        AssistantMessage(
            content=[TextContent(text="Done.")],
            api="anthropic-messages",
            model=_MODEL,
            usage=Usage(cache_ttl="5m"),
            timestamp=0,
        ),
        UserMessage(content="Now summarize it."),
    ]
    await provider.refresh_prompt_cache(
        model=_MODEL, system="s", messages=short, tools=[], cache_ttl="5m"
    )

    (payload,) = captured
    assert "ttl" not in json.dumps(payload)


@pytest.mark.anyio
async def test_a_provider_that_caches_nothing_sends_no_refresh() -> None:
    captured: list[dict[str, Any]] = []
    provider = AnthropicProvider(
        AnthropicConfig(
            api_key="test",
            base_url="https://example.test/v1",
            max_retries=0,
            cache_retention="none",
        ),
        client=httpx2.AsyncClient(transport=httpx2.MockTransport(lambda r: captured.append(r))),  # type: ignore[arg-type,return-value]
    )

    assert (
        await provider.refresh_prompt_cache(
            model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
        )
        is None
    )
    assert captured == []


@pytest.mark.anyio
async def test_a_refresh_returns_the_usage_message_start_reports() -> None:
    provider = _provider([], body=_START + 'data: {"type":"content_block_delta"}\n\n')

    usage = await provider.refresh_prompt_cache(
        model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
    )

    assert usage is not None
    assert (usage.input, usage.cache_read, usage.cache_write) == (3, 120000, 0)
    assert usage.cache_ttl == "1h"


@pytest.mark.anyio
async def test_a_refresh_stops_reading_at_message_start() -> None:
    read: list[bytes] = []

    async def chunks() -> Any:
        yield _START.encode()
        read.append(b"after start")
        yield b'data: {"type":"content_block_delta"}\n\n'

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=chunks(), headers={"content-type": "text/event-stream"})

    provider = AnthropicProvider(
        AnthropicConfig(api_key="test", base_url="https://example.test/v1", max_retries=0),
        client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )

    usage = await provider.refresh_prompt_cache(
        model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
    )

    assert usage is not None
    assert read == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body", [500, 'data: {"type":"error","error":{"type":"overloaded_error"}}\n\n', "data: {\n\n"]
)
async def test_a_failed_refresh_returns_none_and_is_not_retried(body: str | int) -> None:
    captured: list[dict[str, Any]] = []
    provider = _provider(captured, body=body)

    usage = await provider.refresh_prompt_cache(
        model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
    )

    assert usage is None
    assert len(captured) == 1


@pytest.mark.anyio
async def test_a_refresh_that_cannot_connect_returns_none() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("down", request=request)

    provider = AnthropicProvider(
        AnthropicConfig(api_key="test", base_url="https://example.test/v1", max_retries=0),
        client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )

    assert (
        await provider.refresh_prompt_cache(
            model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
        )
        is None
    )


@pytest.mark.anyio
async def test_a_refresh_whose_credentials_fail_returns_none() -> None:
    async def expired() -> Any:
        raise RuntimeError("the OAuth refresh failed")

    provider = AnthropicProvider(
        AnthropicConfig(
            api_key="test",
            base_url="https://example.test/v1",
            max_retries=0,
            credential_resolver=expired,
        ),
        client=httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(500))),
    )

    usage = await provider.refresh_prompt_cache(
        model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
    )

    assert usage is None


@pytest.mark.anyio
async def test_a_message_start_without_usage_is_a_failure() -> None:
    provider = _provider([], body='data: {"type":"message_start","message":"?"}\n\n')

    usage = await provider.refresh_prompt_cache(
        model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
    )

    assert usage is None


@pytest.mark.anyio
async def test_a_refresh_leaves_the_thinking_replay_latch_alone() -> None:
    provider = _provider([], body=_START)
    provider._thinking_replay_disabled = True

    await provider.refresh_prompt_cache(
        model=_MODEL, system="s", messages=_MESSAGES, tools=[], cache_ttl="1h"
    )

    assert provider._thinking_replay_disabled is True
