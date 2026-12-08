"""Custom messages kept out of the model's context."""

from __future__ import annotations

import pytest

from tau_agent import UserMessage
from tau_agent.loop import provider_context
from tau_agent.messages import CustomMessage
from tau_agent.session.entries import CustomMessageEntry

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# -- the core: messages kept out of context --------------------------------------


def test_excluded_custom_message_is_not_sent_to_the_model() -> None:
    kept = CustomMessage(custom_type="note", content="for the model")
    excluded = CustomMessage(custom_type="note", content="for me", exclude_from_context=True)
    question = UserMessage(content="hi")

    assert provider_context([kept, excluded, question]) == [kept, question]


def test_exclude_from_context_is_written_only_when_set() -> None:
    plain = CustomMessage(custom_type="note", content="x")
    excluded = CustomMessage(custom_type="note", content="x", exclude_from_context=True)

    assert "excludeFromContext" not in plain.model_dump(exclude_none=True)
    assert excluded.model_dump(exclude_none=True)["excludeFromContext"] is True
    entry = CustomMessageEntry.model_validate(
        {
            "type": "custom_message",
            "id": "a",
            "parent_id": None,
            "timestamp": 1.0,
            "custom_type": "note",
            "content": "x",
            "display": True,
            "exclude_from_context": True,
        }
    )
    assert entry.exclude_from_context is True
