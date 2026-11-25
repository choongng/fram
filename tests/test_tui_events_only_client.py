"""The TUI against a client that gives it nothing but calls and events.

A client in the session's process lets the TUI's state read the session
directly (`LocalSessionClient.open_state`). A client of a session somewhere
else cannot: its state is whatever the events it was sent say. These pilot
tests run the app on a client with that shortcut taken away, so they pass only
if the app works from calls, their answers and events alone.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from tau_agent import AssistantMessage, MessageEndEvent, MessageStartEvent, UserMessage
from tau_coding.extensions.runtime import ExtensionRuntime
from tau_coding.local_session_client import LocalSessionClient
from tau_coding.session_client import SessionEvent
from tau_coding.session_manager import CodingSessionRecord
from tau_coding.session_state import SessionState
from tau_coding.session_types import ModelChoice
from tau_coding.tui.app import ExtensionInputScreen, PromptInput, TauTuiApp
from test_tui_app import (  # noqa: E402 - sibling test module
    FakeSession,
    _FakeSessionManager,
)

#: What only a client in the session's process has.
_IN_PROCESS_ONLY = frozenset({"look", "open_state", "publish", "session", "snapshot"})


class _EventsOnlyClient:
    """A local client with everything but the `SessionClient` surface hidden."""

    def __init__(self, session: object) -> None:
        self._inner = LocalSessionClient(session)

    #: The session's extension runtime is out of this client's reach.
    frontend_host = None

    def __getattr__(self, name: str) -> Any:
        if name in _IN_PROCESS_ONLY or name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class _StateFeed:
    """The sink a frontend attaches: each event goes into its state."""

    def __init__(self) -> None:
        self.state: SessionState | None = None
        self.events: list[SessionEvent] = []

    async def put(self, item: SessionEvent) -> None:
        self.events.append(item)
        assert self.state is not None
        self.state.apply(item)

    async def end(self, error: str | None = None) -> None:
        del error


async def _attached_app(session: FakeSession) -> tuple[TauTuiApp, _StateFeed]:
    client = _EventsOnlyClient(session)
    feed = _StateFeed()
    feed.state = SessionState(await client.attach(feed))
    return TauTuiApp(client, session_state=feed.state), feed


def test_such_a_client_cannot_be_opened_without_a_state() -> None:
    with pytest.raises(TypeError, match="session_state"):
        TauTuiApp(_EventsOnlyClient(FakeSession()))


@pytest.mark.anyio
async def test_a_prompt_runs_and_is_shown() -> None:
    reply = AssistantMessage(content="Hello back")
    session = FakeSession(events=[MessageStartEvent(message=reply), MessageEndEvent(message=reply)])
    app, _feed = await _attached_app(session)

    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt")
        prompt.value = "Hello"
        await pilot.press("enter")
        await pilot.pause()

        assert session.prompt_texts == ["Hello"]
        assert ("assistant", "Hello back") in [(item.role, item.text) for item in app.state.items]


@pytest.mark.anyio
async def test_the_state_follows_a_call_that_changes_the_session() -> None:
    session = FakeSession()
    app, feed = await _attached_app(session)
    before = app.session_state.thinking_level

    async with app.run_test() as pilot:
        await pilot.press("shift+tab")
        await pilot.pause()

    assert session.thinking_level == "high" != before
    assert app.session_state.thinking_level == "high"
    assert feed.events


@pytest.mark.anyio
async def test_a_resumed_session_replaces_the_transcript() -> None:
    session = FakeSession(messages=[UserMessage(content="Earlier")])
    app, _feed = await _attached_app(session)

    async with app.run_test() as pilot:
        assert [(item.role, item.text) for item in app.state.items] == [("user", "Earlier")]
        prompt = app.query_one("#prompt")
        prompt.value = "/resume session-1"
        await pilot.press("enter")
        await pilot.pause()

        assert session.resumed_session_ids == ["session-1"]
        assert [(item.role, item.text) for item in app.state.items] == [
            ("user", "Restored prompt"),
        ]


@pytest.mark.anyio
async def test_the_state_goes_stale_without_events() -> None:
    """The control: what the events-only state shows is what it was sent."""
    session = FakeSession()
    app, _feed = await _attached_app(session)

    session.model = "changed-behind-the-client"

    assert app.session_state.model == "fake-model"


@pytest.mark.anyio
async def test_the_sessions_extensions_reach_the_app_without_its_runtime() -> None:
    session = FakeSession()
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    app, _feed = await _attached_app(session)

    async with app.run_test() as pilot:
        await pilot.pause()
        ui = runtime.ui
        assert ui.has_ui is True
        assert ui.supports_components is False

        ui.set_editor_text("/commit ")
        assert app.query_one("#prompt", PromptInput).text == "/commit "

        answer = asyncio.ensure_future(ui.input("Name", "hint"))
        await pilot.pause()
        assert isinstance(app.screen, ExtensionInputScreen)
        await pilot.press("h", "i", "enter")
        assert await answer == "hi"


@pytest.mark.anyio
async def test_a_reload_reaches_the_state() -> None:
    session = FakeSession()
    app, _feed = await _attached_app(session)

    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt")
        prompt.value = "/reload"
        await pilot.press("enter")
        await pilot.pause()

        assert session.reload_count == 1
        assert [skill.name for skill in app.session_state.skills] == ["reloaded"]


@pytest.mark.anyio
async def test_a_model_switch_reaches_the_state() -> None:
    session = FakeSession()
    session.scoped_model_choices = (
        ModelChoice(provider_name="openai", model="fake-model"),
        ModelChoice(provider_name="openai", model="other-model"),
    )
    session.provider_name = "openai"
    app, _feed = await _attached_app(session)

    async with app.run_test() as pilot:
        await pilot.press("ctrl+p")
        await pilot.pause()

    assert session.model == "other-model"
    assert app.session_state.model == "other-model"


@pytest.mark.anyio
async def test_a_compaction_replaces_the_transcript() -> None:
    session = FakeSession(messages=[UserMessage(content="Earlier")])
    app, _feed = await _attached_app(session)

    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt")
        prompt.value = "/compact Summary of earlier work."
        await pilot.press("enter")
        await pilot.pause()

        assert session.compact_summaries == ["Summary of earlier work."]
        assert [(item.role, item.text) for item in app.state.items] == [
            ("compaction_summary", "Compaction summary (Ctrl+O to expand)")
        ]
        assert app.session_state.context_token_estimate == 42


@pytest.mark.anyio
async def test_the_session_picker_leaves_its_listing_for_resume_to_complete() -> None:
    session = FakeSession()
    record = CodingSessionRecord(
        id="session-1",
        path=Path("/tmp/session-1.jsonl"),
        cwd=Path("/workspace/project"),
        model="fake-model",
        title="Refactor auth",
        created_at=1.0,
        updated_at=2.0,
    )
    session.session_manager = _FakeSessionManager([record])
    app, _feed = await _attached_app(session)
    assert app.session_state.sessions == ()

    async with app.run_test() as pilot:
        await pilot.press("ctrl+r")
        await pilot.pause()
        await pilot.pause()

        assert [found.id for found in app.session_state.sessions] == ["session-1"]
