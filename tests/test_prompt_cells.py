"""Custom messages kept out of context, and those an `input` hook adds."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from pi_event_helpers import assistant_done, assistant_start
from tau_agent import UserMessage
from tau_agent.events import MessageEndEvent, MessageStartEvent
from tau_agent.loop import provider_context
from tau_agent.messages import CustomMessage
from tau_agent.session import JsonlSessionStorage
from tau_agent.session.entries import CustomMessageEntry
from tau_agent.types import JSONValue
from tau_ai import FakeProvider
from tau_ai.events import AssistantMessageEvent
from tau_coding import CodingSession, CodingSessionConfig, SessionManager, TauPaths
from tau_coding.resources import TauResourcePaths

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


# -- a session: what an input hook adds, without a turn ---------------------------

ADDING_EXTENSION = """
from tau_coding.extensions import InputHookResult


def setup_loop(tau):
    async def on_input(event, context):
        if event.text.startswith("add "):
            tau.send_custom_message(
                event.text[4:], custom_type="cell", details={"n": 1}, trigger_turn=False
            )
            return InputHookResult(action="handled")
        if event.text.startswith("mine "):
            tau.send_custom_message(
                event.text[5:], custom_type="cell", trigger_turn=False,
                exclude_from_context=True,
            )
            return InputHookResult(action="handled")
        return None

    tau.on("input", on_input)
"""


def _paths(tmp_path: Path) -> TauResourcePaths:
    return TauResourcePaths(
        root=tmp_path / "home-tau",
        cwd=tmp_path / "project",
        agents_root=tmp_path / "home-agents",
    )


def _config(tmp_path: Path, provider: FakeProvider, body: str) -> CodingSessionConfig:
    paths = _paths(tmp_path)
    extensions = paths.root / "extensions"
    extensions.mkdir(parents=True, exist_ok=True)
    (extensions / "integration.py").write_text(body, encoding="utf-8")
    assert paths.cwd is not None
    paths.cwd.mkdir(parents=True, exist_ok=True)
    return CodingSessionConfig(
        provider=provider,
        model="fake",
        storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
        cwd=paths.cwd,
        resource_paths=paths,
    )


def _reply(text: str) -> list[AssistantMessageEvent]:
    return [assistant_start(), assistant_done({"content": text})]


def _details(message: CustomMessage) -> dict[str, JSONValue]:
    assert isinstance(message.details, dict)
    return message.details


def _custom(messages: object) -> list[CustomMessage]:
    return [
        message for message in cast(list[object], messages) if isinstance(message, CustomMessage)
    ]


async def test_a_handled_prompt_adds_its_messages_at_once_without_a_turn(tmp_path: Path) -> None:
    provider = FakeProvider([[*_reply("ok")]])
    config = _config(tmp_path, provider, ADDING_EXTENSION)
    session = await CodingSession.load(config)

    first = [event async for event in session.prompt("add seen by the model")]
    second = [event async for event in session.prompt("mine not seen")]

    assert provider.calls == []
    for events, text in ((first, "seen by the model"), (second, "not seen")):
        assert [type(event) for event in events] == [MessageStartEvent, MessageEndEvent]
        end = events[1]
        assert isinstance(end, MessageEndEvent)
        assert isinstance(end.message, CustomMessage) and end.message.text == text
    assert [message.text for message in _custom(session.messages)] == [
        "seen by the model",
        "not seen",
    ]

    _ = [event async for event in session.prompt("hello")]

    sent = provider.calls[0][2]
    texts = [getattr(message, "text", "") for message in sent]
    assert "seen by the model" in texts
    assert "not seen" not in texts
    await session.aclose()

    reloaded = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=config.cwd,
            resource_paths=config.resource_paths,
        )
    )
    restored = _custom(reloaded.messages)
    assert [(message.text, message.exclude_from_context) for message in restored] == [
        ("seen by the model", None),
        ("not seen", True),
    ]
    assert restored[0].details == {"n": 1}
    await reloaded.aclose()


async def test_append_custom_message_refuses_a_running_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), ADDING_EXTENSION))
    monkeypatch.setattr(type(session._harness), "is_running", property(lambda self: True))

    with pytest.raises(RuntimeError):
        session.append_custom_message("x", custom_type="cell")
    monkeypatch.undo()
    await session.aclose()


async def test_a_message_added_just_before_closing_is_saved(tmp_path: Path) -> None:
    config = _config(tmp_path, FakeProvider([]), ADDING_EXTENSION)
    session = await CodingSession.load(config)
    session.append_custom_message("last words", custom_type="cell")
    await session.aclose()

    reloaded = await CodingSession.load(replace(config, provider=FakeProvider([])))
    assert [message.text for message in _custom(reloaded.messages)] == ["last words"]
    await reloaded.aclose()


async def test_compaction_does_not_send_what_the_model_never_saw(tmp_path: Path) -> None:
    turns = [f"question {n} " + "context " * 2_000 for n in range(4)]
    provider = FakeProvider([*(_reply(f"answer {n}") for n in range(4)), _reply("## Summary")])
    config = replace(
        _config(tmp_path, provider, ADDING_EXTENSION), auto_compact_token_threshold=40_000
    )
    session = await CodingSession.load(config)
    for text in ("mine secret note", "add public note", *turns):
        _ = [event async for event in session.prompt(text)]

    await session.compact()

    summary_request = provider.calls[-1][2]
    sent = "\n".join(getattr(message, "text", "") for message in summary_request)
    assert "public note" in sent
    assert "secret note" not in sent

    history = next(tool for tool in session.tools if tool.name == "history")
    for query, found in (("public note", True), ("secret note", False)):
        result = await history.execute("call", {"query": query})
        text = "\n".join(getattr(part, "text", "") for part in result.content)
        assert (query in text) is found, text
    await session.aclose()


async def test_a_branch_summary_does_not_send_what_the_model_never_saw(
    tmp_path: Path,
) -> None:
    provider = FakeProvider([_reply("first answer"), _reply("abandoned answer")])
    session = await CodingSession.load(_config(tmp_path, provider, ADDING_EXTENSION))
    _ = [event async for event in session.prompt("first")]
    root_id = session._last_parent_id
    assert root_id is not None
    for text in ("mine secret note", "add public note", "later"):
        _ = [event async for event in session.prompt(text)]

    # No reply is queued, so the summary falls back to the deterministic one.
    await session.branch_to_entry(root_id, summarize=True)
    entries = await JsonlSessionStorage(tmp_path / "session.jsonl").read_all()
    fallback = entries[-1]
    assert fallback.type == "branch_summary"
    assert "public note" in fallback.summary
    assert "secret note" not in fallback.summary
    await session.aclose()

    provider = FakeProvider([_reply("## Summary")])
    session = await CodingSession.load(_config(tmp_path, provider, ADDING_EXTENSION))
    leaf = next(entry.id for entry in reversed(entries) if entry.type == "message")
    await session.branch_to_entry(leaf)
    await session.branch_to_entry(root_id, summarize=True)
    sent = "\n".join(str(getattr(message, "content", "")) for message in provider.calls[-1][2])
    assert "public note" in sent
    assert "secret note" not in sent
    await session.aclose()


async def test_a_message_kept_out_of_context_is_not_counted_in_it(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), ADDING_EXTENSION))
    before = session.context_token_estimate

    session.append_custom_message("x " * 4_000, custom_type="cell", exclude_from_context=True)
    assert session.context_token_estimate == before
    session.append_custom_message("x " * 4_000, custom_type="cell")
    assert session.context_token_estimate > before
    await session.aclose()


async def test_a_new_session_does_not_show_what_the_old_one_added(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    manager = SessionManager(TauPaths(home=paths.root, agents_home=tmp_path / "agents-home"))
    assert paths.cwd is not None
    record = manager.create_session(cwd=paths.cwd, model="fake")
    config = replace(
        _config(tmp_path, FakeProvider([]), ADDING_EXTENSION),
        storage=JsonlSessionStorage(record.path),
        session_id=record.id,
        session_manager=manager,
    )
    session = await CodingSession.load(config)
    session.append_custom_message("old note", custom_type="cell")

    await session.new_session()
    events = [event async for event in session.prompt("add new note")]

    shown = [event.message for event in events if isinstance(event, MessageEndEvent)]
    assert [getattr(message, "text", "") for message in shown] == ["new note"]
    await session.aclose()
