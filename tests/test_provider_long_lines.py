"""A provider's event may be longer than httpx2's default line limit (1 MiB):
one event can carry a whole response, images and all. Provider streams read
without that limit."""

import json

import httpx2
import pytest

from tau_agent import UserMessage
from tau_ai import OpenAICompatibleConfig, OpenAICompatibleProvider, openai_compatible
from tau_ai.events import AssistantDoneEvent, AssistantErrorEvent

pytestmark = pytest.mark.anyio

LONG = "x" * (2 * 1024 * 1024)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _reply() -> list[object]:
    chunk = {"choices": [{"delta": {"content": LONG}, "finish_reason": "stop"}]}

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(
            OpenAICompatibleConfig(
                api_key="test-key", base_url="https://example.test/v1", max_retries=0
            ),
            client=client,
        )
        return [
            event
            async for event in provider.stream_response(
                model="test-model",
                system="",
                messages=[UserMessage(content="hi")],
                tools=[],
            )
        ]


async def test_an_event_past_one_mebibyte_is_read_whole() -> None:
    events = await _reply()
    assert isinstance(events[-1], AssistantDoneEvent)
    assert events[-1].message.text == LONG


async def test_with_httpx2_s_default_limit_the_same_event_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # httpx2's own default refuses the line: the test above needs the lifted limit.
    monkeypatch.setattr(openai_compatible, "PROVIDER_LINE_LIMIT", 1024 * 1024)
    events = await _reply()
    assert isinstance(events[-1], AssistantErrorEvent)
    assert "line" in (events[-1].error.error_message or "").lower()


def test_every_provider_stream_passes_the_provider_line_limit() -> None:
    """A provider stream that forgets the limit fails only on a long event,
    which no other test sends, so check each read here."""
    import re
    from pathlib import Path

    import tau_ai

    reads = 0
    for path in Path(tau_ai.__file__).parent.glob("*.py"):
        for call in re.findall(r"aiter_lines\(([^)]*)\)", path.read_text()):
            reads += 1
            assert call == "max_line_length=PROVIDER_LINE_LIMIT", path.name
    assert reads >= 6
