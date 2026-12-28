"""A budget cut's follow-up is a one-turn system note.

A local server cannot change the thinking level for one request, so the
instruction to think briefly goes in the system role, where it shortens the
next reply's reasoning; a provider with no mid-conversation system message
sends it as user text, as every custom message is sent.
"""

from __future__ import annotations

from tau_agent.messages import (
    REASONING_BUDGET_CUT,
    SYSTEM_NOTE,
    AgentMessage,
    AssistantMessage,
    AssistantMessageDiagnostic,
    CustomMessage,
    TextContent,
    UserMessage,
)
from tau_ai.openai_codex import _messages_to_responses_input as _codex_input
from tau_ai.openai_compatible import _messages_to_openai_chat, _messages_to_responses_input
from tau_coding.guards import BUDGET_CUT_NUDGE, OUTPUT_LIMIT_NUDGE, OutputLimitNudges


def _cut(*, budget: bool) -> AssistantMessage:
    diagnostics = [AssistantMessageDiagnostic(type=REASONING_BUDGET_CUT, timestamp=1)]
    return AssistantMessage(
        content=[TextContent(text="")],
        stop_reason="length",
        diagnostics=diagnostics if budget else None,
    )


def test_a_budget_cut_is_followed_by_a_system_note() -> None:
    nudge = OutputLimitNudges(queued=list).after_turn(_cut(budget=True))

    assert isinstance(nudge, CustomMessage)
    assert (nudge.custom_type, nudge.text) == (SYSTEM_NOTE, BUDGET_CUT_NUDGE)


def test_a_plain_output_limit_cut_is_still_followed_by_a_user_message() -> None:
    nudge = OutputLimitNudges(queued=list).after_turn(_cut(budget=False))

    assert isinstance(nudge, UserMessage)
    assert nudge.text == OUTPUT_LIMIT_NUDGE


def test_only_a_system_note_takes_the_system_role_in_chat_completions() -> None:
    messages: list[AgentMessage] = [
        UserMessage(content="Encode it."),
        CustomMessage(custom_type=SYSTEM_NOTE, content="Think briefly."),
        CustomMessage(custom_type="other", content="A note."),
    ]

    converted = _messages_to_openai_chat(messages, supports_images=False, system_notes=True)

    assert [item["role"] for item in converted] == ["user", "system", "user"]


def test_a_system_note_is_user_text_unless_the_route_takes_system_notes() -> None:
    messages: list[AgentMessage] = [
        UserMessage(content="Encode it."),
        CustomMessage(custom_type=SYSTEM_NOTE, content="Think briefly."),
    ]

    converted = _messages_to_openai_chat(messages, supports_images=False)

    assert converted[-1] == {"role": "user", "content": "Think briefly."}


def test_a_system_note_reaches_a_responses_request_as_user_text() -> None:
    messages: list[AgentMessage] = [
        UserMessage(content="Encode it."),
        CustomMessage(custom_type=SYSTEM_NOTE, content="Think briefly."),
    ]

    responses = _messages_to_responses_input(messages, supports_images=False)
    assert responses[-1] == {"role": "user", "content": "Think briefly."}
    codex = _codex_input(messages, supports_images=False)
    assert codex[-1] == {
        "role": "user",
        "content": [{"type": "input_text", "text": "Think briefly."}],
    }
