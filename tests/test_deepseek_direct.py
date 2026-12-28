"""Requests to DeepSeek's own API, as its docs ask for them.

Checked against the docs of 2026-12-14, not the live API."""

from typing import Any

import pytest

from tau_agent.messages import (
    AssistantMessage,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from tau_ai.openai_compatible import _build_chat_payload
from tau_coding.provider_config import (
    OpenAICompatibleProviderConfig,
    openai_compatible_config_from_provider,
    provider_config_from_catalog_entry,
    provider_thinking_levels,
)
from tau_coding.thinking import ThinkingLevel


def _provider(name: str) -> OpenAICompatibleProviderConfig:
    provider = provider_config_from_catalog_entry(name)
    assert isinstance(provider, OpenAICompatibleProviderConfig)
    return provider


def _thought(text: str, signature: str | None) -> AssistantMessage:
    return AssistantMessage(
        content=[
            ThinkingContent(thinking=text, thinking_signature=signature),
            ToolCall(id="c1", name="read", arguments={"path": "a"}),
        ]
    )


HISTORY = [
    UserMessage(content="Look at a."),
    _thought("from OpenRouter", "reasoning"),
    ToolResultMessage(tool_call_id="c1", tool_name="read", content="A"),
    _thought("from DeepSeek", "reasoning_content"),
    ToolResultMessage(tool_call_id="c1", tool_name="read", content="A"),
    AssistantMessage(content=[TextContent(text="It says A.")]),
    UserMessage(content="And b?"),
]


def _payload(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    model: str,
    level: ThinkingLevel | None,
) -> dict[str, Any]:
    provider = _provider(provider_name)
    monkeypatch.setenv(provider.api_key_env, "test")
    config = openai_compatible_config_from_provider(provider, model=model, thinking_level=level)
    return _build_chat_payload(
        model=model,
        system="",
        messages=list(HISTORY),
        tools=[],
        reasoning_effort=config.reasoning_effort,
        reasoning_effort_parameter=config.reasoning_effort_parameter,
        thinking_format=config.thinking_format,
        compat=config.compat,
        max_tokens=config.max_tokens,
    )


def _replies(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [message for message in payload["messages"] if message["role"] == "assistant"]


def test_every_reply_carries_reasoning_content(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _payload(monkeypatch, "deepseek", "deepseek-v4-flash", "low")

    replies = _replies(payload)
    assert [reply["reasoning_content"] for reply in replies] == [
        "from OpenRouter",
        "from DeepSeek",
        "",
    ]
    assert not any("reasoning" in reply for reply in replies)
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["reasoning_effort"] == "low"


def test_the_output_limit_is_sent_as_max_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _payload(monkeypatch, "deepseek", "deepseek-v4-flash", "high")

    limit = _provider("deepseek").model_metadata["deepseek-v4-flash"].max_tokens
    assert limit is not None and payload["max_tokens"] == limit
    assert "max_completion_tokens" not in payload


def test_no_empty_reasoning_is_added_with_thinking_off() -> None:
    payload = _build_chat_payload(
        model="deepseek-v4-flash",
        system="",
        messages=list(HISTORY),
        tools=[],
        thinking_format="deepseek",
        compat={"reasoningContentOnEveryReply": True},
    )

    assert payload["thinking"] == {"type": "disabled"}
    assert ["reasoning_content" in reply for reply in _replies(payload)] == [True, True, False]


def test_an_openrouter_request_is_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also for an entry that sets `requiresReasoningContentOnAssistantMessages`."""
    provider = _provider("openrouter")
    [model, *_] = [
        name
        for name, metadata in provider.model_metadata.items()
        if metadata.compat.get("requiresReasoningContentOnAssistantMessages") is True
    ]
    first, second, third = _replies(_payload(monkeypatch, "openrouter", model, "high"))

    assert first["reasoning"] == "from OpenRouter" and "reasoning_content" not in first
    assert second["reasoning_content"] == "from DeepSeek"
    assert "reasoning_content" not in third


def test_the_flash_model_is_offered_with_its_own_thinking_levels() -> None:
    provider = _provider("deepseek")

    assert "deepseek-flash" in provider.models
    levels = provider_thinking_levels(provider, model="deepseek-flash")
    assert [level for level in levels if level != "default"] == ["low", "high", "max"]
