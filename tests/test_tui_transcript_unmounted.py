"""A transcript updated while it is not mounted: before, or after, as an exit."""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.containers import Container

from tau_coding.tui.state import ChatItem, TuiState
from tau_coding.tui.widgets import TranscriptMessageWidget, TranscriptView


class _Host(App[None]):
    def compose(self) -> ComposeResult:
        yield Container(id="host")


def _state(count: int) -> TuiState:
    return TuiState(items=[ChatItem(role="user", text=f"m{n}") for n in range(count)])


@pytest.mark.anyio
async def test_state_given_before_mount_is_drawn_on_mount() -> None:
    # Updated while not attached, as an agent still running at exit updates a
    # transcript whose screen is gone: Textual raised MountError.
    app = _Host()
    async with app.run_test() as pilot:
        view = TranscriptView()
        view.update_from_state(_state(3))
        await view.append_item(ChatItem(role="assistant", text="late"))
        await app.query_one("#host").mount(view)
        await pilot.pause()
        assert len(view.query(TranscriptMessageWidget)) == 3
