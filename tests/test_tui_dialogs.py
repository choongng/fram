"""The shared alert and help line every dialog is built from."""

import pytest
from textual.widgets import Static

from tau_coding.tui.dialogs import (
    ChoiceButton,
    ChoiceDialog,
    DialogButton,
    fits_alert,
    key_help,
)
from test_tui_app import FakeSession, TauTuiApp

THREE = (
    DialogButton("Discard", "discard", "plain"),
    DialogButton("Cancel", "cancel", "cancel"),
    DialogButton("Save", "save", "default"),
)
RESET = (
    DialogButton("Cancel", "cancel", "cancel"),
    DialogButton("Reset", "reset", "destructive"),
)
SHIP = (
    DialogButton("Cancel", "cancel", "cancel"),
    DialogButton("Ship", "ship", "default"),
)


def test_key_help_joins_keys_with_a_middle_dot() -> None:
    assert key_help(("Enter", "selects"), ("Esc", "cancels")) == "Enter selects · Esc cancels"


def test_key_help_puts_a_status_first() -> None:
    assert key_help(("Esc", "cancels"), status="No matching skills") == (
        "No matching skills · Esc cancels"
    )


def test_a_dialog_holds_one_to_three_buttons() -> None:
    with pytest.raises(ValueError):
        ChoiceDialog("Title", "", ())
    with pytest.raises(ValueError):
        ChoiceDialog("Title", "", SHIP[:1])
    with pytest.raises(ValueError):
        ChoiceDialog("Title", "", SHIP + SHIP)


def test_enter_starts_on_the_default_button() -> None:
    assert ChoiceDialog("Ship?", "", SHIP).highlighted.value == "ship"


def test_enter_starts_on_cancel_when_the_action_is_destructive() -> None:
    assert ChoiceDialog("Reset?", "", RESET).highlighted.value == "cancel"


def test_answers_fit_an_alert_when_two_or_three_share_a_row() -> None:
    assert fits_alert(["Cancel", "Reset"])
    assert not fits_alert(["Continue"])
    assert not fits_alert(["A", "B", "C", "D"])
    assert not fits_alert(
        ["Cancel", "Load model and keep existing models", "Unload existing models and load"]
    )


async def _choose(buttons: tuple[DialogButton, ...], *keys: str) -> list[str | None]:
    app = TauTuiApp(FakeSession())
    chosen: list[str | None] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(ChoiceDialog("Question?", "What happens.", buttons), chosen.append)
        await pilot.pause()
        await pilot.press(*keys)
        await pilot.pause()
    return chosen


@pytest.mark.anyio
async def test_enter_chooses_the_default() -> None:
    assert await _choose(SHIP, "enter") == ["ship"]


@pytest.mark.anyio
async def test_escape_cancels_with_nothing_chosen() -> None:
    assert await _choose(SHIP, "escape") == [None]


@pytest.mark.anyio
@pytest.mark.parametrize("key", ["left", "up", "tab", "shift+tab", "right", "down"])
async def test_every_move_key_reaches_the_other_button(key: str) -> None:
    assert await _choose(SHIP, key, "enter") == ["cancel"]


@pytest.mark.anyio
async def test_the_dialog_shows_its_parts() -> None:
    app = TauTuiApp(FakeSession())
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(ChoiceDialog("Reset local backend?", "Settings are removed.", RESET))
        await pilot.pause()
        screen = app.screen
        assert str(screen.query_one("#choice-dialog-title", Static).render()) == (
            "Reset local backend?"
        )
        buttons = list(screen.query(ChoiceButton))
        assert [str(b.render()).strip() for b in buttons] == ["Cancel", "Reset"]
        assert buttons[0].has_class("-highlight")
        assert buttons[1].has_class("-destructive")
        assert str(screen.query_one("#choice-dialog-help", Static).render()) == (
            "Enter selects · Esc cancels"
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("left",), "cancel"),
        (("left", "left"), "discard"),
        (("right",), "discard"),  # wraps from the rightmost button
        (("tab", "tab"), "cancel"),
    ],
)
async def test_three_buttons_move_and_wrap(keys: tuple[str, ...], value: str) -> None:
    assert await _choose(THREE, *keys, "enter") == [value]


@pytest.mark.anyio
async def test_clicking_a_button_chooses_it() -> None:
    app = TauTuiApp(FakeSession())
    chosen: list[str | None] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(ChoiceDialog("Question?", "", THREE), chosen.append)
        await pilot.pause()
        await pilot.click("ChoiceButton.-plain")
        await pilot.pause()
    assert chosen == ["discard"]
