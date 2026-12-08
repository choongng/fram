"""A reply that comes back with nothing in it is asked for again, once a run.

A busy local server can return a reply that stopped normally and holds no
text, no tool call and no reasoning. Ending the run there leaves whoever asked
with no answer; asked again, the model answers.
"""

from pathlib import Path

import pytest

from pi_event_helpers import assistant_done, assistant_start
from tau_agent import AssistantMessage, ThinkingContent, ToolCall, UserMessage
from tau_ai import FakeProvider
from tau_coding.guards import EMPTY_REPLY_NUDGE, is_empty_reply
from tau_coding.session import CodingSession
from test_session_output_limit import _acts, _answers, _session

pytestmark = pytest.mark.anyio


def _empty() -> list[object]:
    return [assistant_start(), assistant_done(message=AssistantMessage(content=[]))]


def _sent(session: CodingSession) -> list[str]:
    """The user messages the session sent after the prompt itself."""
    return [m.text for m in session.messages if isinstance(m, UserMessage)][1:]


async def _run(session: CodingSession) -> None:
    async for _event in session.prompt("Summarize the changelog."):
        pass


def test_only_a_reply_with_nothing_in_it_is_empty() -> None:
    assert is_empty_reply(AssistantMessage(content=[]))
    assert is_empty_reply(AssistantMessage(content="  "))
    assert not is_empty_reply(AssistantMessage(content="done"))
    assert not is_empty_reply(AssistantMessage(content=[ThinkingContent(thinking="hmm")]))
    # Reasoning kept only as a redacted or signed payload is still reasoning.
    redacted = ThinkingContent(thinking="", redacted=True)
    signed = ThinkingContent(thinking="", thinking_signature="sig")
    assert not is_empty_reply(AssistantMessage(content=[redacted]))
    assert not is_empty_reply(AssistantMessage(content=[signed]))
    assert not is_empty_reply(AssistantMessage(content=[ToolCall(id="c", name="x", arguments={})]))
    assert not is_empty_reply(AssistantMessage(content=[], stop_reason="length"))
    assert not is_empty_reply(AssistantMessage(content=[], stop_reason="error"))


async def test_an_empty_reply_is_asked_for_again(tmp_path: Path) -> None:
    provider = FakeProvider([_empty(), _answers("The changelog adds two commands.")])
    session = await _session(tmp_path, provider)
    await _run(session)
    assert _sent(session) == [EMPTY_REPLY_NUDGE]
    assert len(provider.calls) == 2


async def test_an_empty_reply_is_asked_for_again_only_once_a_run(tmp_path: Path) -> None:
    provider = FakeProvider([_empty(), _empty(), _empty(), _answers("ok")])
    session = await _session(tmp_path, provider)
    await _run(session)
    assert _sent(session) == [EMPTY_REPLY_NUDGE]
    assert len(provider.calls) == 2
    # The next run may be asked again.
    await _run(session)
    assert len(provider.calls) == 4


async def test_the_follow_up_is_saved_as_a_follow_up(tmp_path: Path) -> None:
    provider = FakeProvider([_empty(), _answers("ok")])
    session = await _session(tmp_path, provider)
    await _run(session)
    (entry,) = [
        entry
        for entry in await session.session_entries()
        if getattr(getattr(entry, "message", None), "text", None) == EMPTY_REPLY_NUDGE
    ]
    assert getattr(entry, "delivery", None) == "follow_up"


async def test_an_empty_reply_on_the_turn_a_run_ends_gets_no_follow_up(tmp_path: Path) -> None:
    # Past the turn cap the final report is the run's last request: a follow-up
    # queued after it would wait for the next run.
    provider = FakeProvider([_acts(), _empty()])
    session = await _session(tmp_path, provider, max_turns=1)
    await _run(session)
    assert len(provider.calls) == 2
    assert EMPTY_REPLY_NUDGE not in _sent(session)
    assert session.queued_follow_up_messages == ()


async def test_an_empty_reply_to_a_cancelled_run_gets_no_follow_up(tmp_path: Path) -> None:
    provider = FakeProvider([_empty(), _answers("ok")])
    session = await _session(tmp_path, provider)
    async for event in session.prompt("Summarize the changelog."):
        if getattr(event, "type", None) == "message_end" and isinstance(
            getattr(event, "message", None), AssistantMessage
        ):
            session.cancel()
    assert len(provider.calls) == 1
    assert _sent(session) == []
    assert session.queued_follow_up_messages == ()


async def test_the_follow_up_is_withdrawn_when_the_consumer_leaves_the_run(
    tmp_path: Path,
) -> None:
    # The consumer stops at the empty reply's turn end, after the session
    # queued its follow-up and before the run's end could send it.
    provider = FakeProvider([_empty(), _answers("ok"), _answers("extra")])
    session = await _session(tmp_path, provider)
    events = session.prompt("Summarize the changelog.")
    async for event in events:
        if getattr(event, "type", None) == "turn_end":
            break
    await events.aclose()  # type: ignore[attr-defined]
    assert session.queued_follow_up_messages == ()

    await _run(session)
    assert EMPTY_REPLY_NUDGE not in _sent(session)
    assert len(provider.calls) == 2
