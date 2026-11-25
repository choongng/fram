"""The TUI against a session in another place, reached over the wire.

The app is given a `RemoteSessionClient`: every call is a frame on a link,
its state is what the events sent back say, and what the session's
extensions ask of a frontend arrives as calls the other way.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from tau_agent import AssistantMessage, MessageEndEvent, MessageStartEvent, UserMessage
from tau_coding.extensions.runtime import ExtensionRuntime
from tau_coding.local_session_client import LocalSessionClient
from tau_coding.session_wire import RemoteSessionClient
from tau_coding.shared_session import SharedSession
from tau_coding.tui.app import ExtensionInputScreen, PromptInput, TauTuiApp
from tau_coding.tui_attach import attached_tui_app, leave_when_disconnected
from test_session_wire import served  # noqa: E402 - sibling test module
from test_tui_app import FakeSession  # noqa: E402 - sibling test module


@asynccontextmanager
async def _remote_app(session: FakeSession) -> AsyncIterator[TauTuiApp]:
    async with served(LocalSessionClient(session), "socketpair") as client:
        assert isinstance(client, RemoteSessionClient)
        yield await attached_tui_app(client)


async def _until(pilot: object, done: Callable[[], bool]) -> None:
    """Let the app and the link run until `done`; a call takes a round trip."""
    for _ in range(200):
        if done():
            return
        await pilot.pause()  # type: ignore[attr-defined]
        await asyncio.sleep(0.01)
    raise AssertionError("the app did not get there")


def _shown(app: TauTuiApp) -> list[tuple[str, str]]:
    return [(item.role, item.text) for item in app.state.items]


@pytest.mark.anyio
async def test_a_prompt_runs_in_the_session_and_is_shown_here() -> None:
    reply = AssistantMessage(content="Hello back")
    session = FakeSession(events=[MessageStartEvent(message=reply), MessageEndEvent(message=reply)])

    async with _remote_app(session) as app, app.run_test() as pilot:
        app.query_one("#prompt").value = "Hello"
        await pilot.press("enter")
        await _until(pilot, lambda: ("assistant", "Hello back") in _shown(app))

        assert session.prompt_texts == ["Hello"]


@pytest.mark.anyio
async def test_the_transcript_so_far_is_shown_on_attaching() -> None:
    session = FakeSession(messages=[UserMessage(content="Earlier")])

    async with _remote_app(session) as app, app.run_test() as pilot:
        await pilot.pause()

        assert _shown(app) == [("user", "Earlier")]


@pytest.mark.anyio
async def test_a_call_that_changes_the_session_comes_back_as_state() -> None:
    session = FakeSession()

    async with _remote_app(session) as app, app.run_test() as pilot:
        before = app.session_state.thinking_level
        await pilot.press("shift+tab")
        await _until(pilot, lambda: app.session_state.thinking_level != before)

        assert session.thinking_level == app.session_state.thinking_level == "high"


@pytest.mark.anyio
async def test_a_resumed_session_replaces_the_transcript() -> None:
    session = FakeSession(messages=[UserMessage(content="Earlier")])

    async with _remote_app(session) as app, app.run_test() as pilot:
        app.query_one("#prompt").value = "/resume session-1"
        await pilot.press("enter")
        await _until(pilot, lambda: _shown(app) == [("user", "Restored prompt")])

        assert session.resumed_session_ids == ["session-1"]


@pytest.mark.anyio
async def test_what_an_extension_asks_is_asked_in_this_app() -> None:
    session = FakeSession()
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]

    async with _remote_app(session) as app, app.run_test() as pilot:
        await _until(pilot, lambda: runtime.ui.has_ui)

        runtime.ui.set_editor_text("/commit ")
        await _until(pilot, lambda: app.query_one("#prompt", PromptInput).text == "/commit ")

        answer = asyncio.ensure_future(runtime.ui.input("Name", "hint"))
        await _until(pilot, lambda: isinstance(app.screen, ExtensionInputScreen))
        await pilot.press("h", "i", "enter")
        assert await asyncio.wait_for(answer, 5) == "hi"


@pytest.mark.anyio
async def test_the_app_leaves_when_the_connection_is_lost() -> None:
    async with served(LocalSessionClient(FakeSession()), "socketpair") as client:
        app = await attached_tui_app(client)
        async with app.run_test() as pilot:
            watching = asyncio.create_task(leave_when_disconnected(app, client))
            await pilot.pause()
            assert not watching.done()

            assert client.connection is not None
            await client.connection.aclose()
            await asyncio.wait_for(watching, 5)

            assert app.return_code not in (None, 0)


class _HeldSession(FakeSession):
    """A session whose run waits to be let go, and stops when told to cancel."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.go = asyncio.Event()
        self.cut_short = False
        self.finished = False

    def cancel(self) -> None:
        super().cancel()
        self.go.set()

    async def prompt(self, text: str, **options: Any) -> AsyncIterator[Any]:
        self.is_running = True
        self.started.set()
        try:
            await self.go.wait()
            if not self.cancel_count:
                reply = AssistantMessage(content="done")
                yield MessageEndEvent(message=reply)
                self.finished = True
        except asyncio.CancelledError:
            self.cut_short = True
            raise
        finally:
            self.is_running = False


@asynccontextmanager
async def _served_as_tau_serve_does(
    session: FakeSession, runs: set[asyncio.Task[None]]
) -> AsyncIterator[RemoteSessionClient]:
    """A remote client of a view of a shared session whose runs are kept."""
    shared = SharedSession(LocalSessionClient(session))
    async with served(shared, "socketpair", runs=runs) as client:
        yield client


@pytest.mark.anyio
@pytest.mark.parametrize("how", ["quit", "exit"])
async def test_leaving_the_app_in_the_middle_of_a_turn_leaves_the_turn(how: str) -> None:
    session = _HeldSession()
    runs: set[asyncio.Task[None]] = set()

    async with _served_as_tau_serve_does(session, runs) as client:
        app = await attached_tui_app(client)
        async with app.run_test() as pilot:
            app.query_one("#prompt").value = "Hello"
            await pilot.press("enter")
            await asyncio.wait_for(session.started.wait(), 5)
            if how == "quit":
                await app.action_quit()
            else:
                app.exit()
        await client.aclose()
        await asyncio.sleep(0.2)

        assert len(runs) == 1
        assert session.cancel_count == 0 and not session.cut_short

        session.go.set()
        for _ in range(100):
            if not runs:
                break
            await asyncio.sleep(0.01)
        assert session.finished and not session.cut_short


@pytest.mark.anyio
async def test_escape_in_the_app_still_ends_the_turn() -> None:
    session = _HeldSession()
    runs: set[asyncio.Task[None]] = set()

    async with _served_as_tau_serve_does(session, runs) as client:
        app = await attached_tui_app(client)
        async with app.run_test() as pilot:
            app.query_one("#prompt").value = "Hello"
            await pilot.press("enter")
            await asyncio.wait_for(session.started.wait(), 5)

            app.action_cancel()
            await _until(pilot, lambda: session.cancel_count == 1 and not runs)

            assert not session.finished
