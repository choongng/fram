"""The settings screen: one list of every setting, changed in place."""

from dataclasses import replace

import pytest
from textual import events
from textual.widgets import Input, Label, Static

from tau_coding.commands import CommandResult
from tau_coding.reasoning_guard import ReasoningGuardSetting
from tau_coding.tui.app import ThemePickerScreen
from tau_coding.tui.dialogs import ButtonRow, RowButton
from tau_coding.tui.settings_screen import (
    SettingRow,
    SettingRowView,
    SettingsScreen,
    command_row,
)
from test_tui_app import FakeSession, TauTuiApp


class SettingsSession(FakeSession):
    """A fake session with the settings the list writes."""

    def __init__(self) -> None:
        super().__init__()
        self.auto_compaction_enabled = True
        self.declared_context_window_tokens = 200_000
        self.cache_keepalive_enabled = False
        self.timed_compaction_enabled = False
        self.reasoning_guard = ReasoningGuardSetting()
        self.reasoning_budget_chars: int | None = 24_000
        self.default_thinking_level: str | None = "medium"
        self.changed: set[str] = set()
        self.cleared: list[str] = []

    @property
    def changed_settings(self) -> tuple[str, ...]:
        order = ("auto-compact", "timed-compaction", "keepalive", "reasoning-guard")
        return tuple(key for key in order if key in self.changed)

    def set_auto_compaction_enabled(self, enabled: bool) -> None:
        self.auto_compaction_enabled = enabled
        self.changed.add("auto-compact")

    def set_auto_compact_token_threshold(self, threshold: int) -> None:
        self.auto_compact_token_threshold = threshold
        self.auto_compaction_enabled = True
        self.changed.add("auto-compact")

    def set_cache_keepalive(self, enabled: bool) -> None:
        self.cache_keepalive_enabled = enabled
        self.changed.add("keepalive")

    def set_timed_compaction(self, enabled: bool) -> None:
        if enabled and not self.auto_compaction_enabled:
            raise ValueError("Timed compaction needs auto-compact")
        self.timed_compaction_enabled = enabled
        self.changed.add("timed-compaction")

    def set_reasoning_guard(self, setting: ReasoningGuardSetting) -> None:
        self.reasoning_guard = setting
        self.reasoning_budget_chars = setting.chars if setting.enabled else None
        self.changed.add("reasoning-guard")

    def clear_setting(self, setting: str) -> None:
        # As the session started: keepalive off, the rest as `__init__` sets them.
        if setting == "keepalive":
            self.cache_keepalive_enabled = False
        elif setting == "auto-compact":
            self.auto_compaction_enabled = True
            self.auto_compact_token_threshold = 200000
        self.cleared.append(setting)
        self.changed.discard(setting)

    def handle_command(self, text: str) -> CommandResult:
        if text == "/settings":
            return CommandResult(handled=True, settings_requested=True)
        if text == "/keepalive":
            return CommandResult(handled=True, message="Prompt cache keepalive: off")
        return super().handle_command(text)


def _value(screen: SettingsScreen, key: str) -> str:
    return str(screen.row_view(key).query_one(".setting-value", Label).render())


def _error(screen: SettingsScreen, key: str) -> str:
    return str(screen.row_view(key).query_one(".setting-error", Static).render())


async def _open(app: TauTuiApp, pilot, command: str = "/settings") -> SettingsScreen:
    await pilot.press(*command, "enter")
    await pilot.pause()
    assert isinstance(app.screen, SettingsScreen)
    return app.screen


def test_a_bare_setting_command_names_its_row() -> None:
    assert command_row("/keepalive") == "keepalive"
    assert command_row("/AutoCompact  timed") == "timed-compaction"
    assert command_row("/keepalive on") is None
    assert command_row("/model") is None


@pytest.mark.anyio
async def test_settings_lists_each_value_with_its_label() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)

        assert _value(screen, "auto-compact") == "200000 tokens (100%)"
        assert _value(screen, "keepalive") == "off"
        assert _value(screen, "thinking") == "medium"
        assert _value(screen, "reasoning-guard") == "on, 24000 characters"
        assert _value(screen, "model") == "openai:fake-model"  # nothing starred
        assert screen.current_row.key == "model"

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, SettingsScreen)


@pytest.mark.anyio
async def test_settings_switches_a_switch_with_space_not_enter() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("keepalive")
        await pilot.press("enter")
        await pilot.pause()
        assert session.cache_keepalive_enabled is False
        assert app.screen is screen

        await pilot.press("space")
        await pilot.pause()
        assert session.cache_keepalive_enabled is True
        assert _value(screen, "keepalive") == "on"

        await pilot.press("space")
        await pilot.pause()
        assert session.cache_keepalive_enabled is False


@pytest.mark.anyio
async def test_settings_steps_a_choice_either_way() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        await pilot.press("down")
        await pilot.pause()
        assert screen.current_row.key == "thinking"

        await pilot.press("right")
        await pilot.pause()
        assert session.thinking_level == "high"
        await pilot.press("left", "left")
        await pilot.pause()
        assert session.thinking_level == "low"
        assert _value(screen, "thinking") == "low"


@pytest.mark.anyio
async def test_settings_applies_a_typed_value_on_enter() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        editor = screen.query_one("#settings-input", Input)
        assert editor.value == "200000"
        assert screen.editing == "auto-compact"

        editor.value = "50%"
        await pilot.press("enter")
        await pilot.pause()

        assert session.auto_compact_token_threshold == 100_000
        assert screen.editing is None
        assert not screen.query("#settings-input")
        assert _value(screen, "auto-compact") == "100000 tokens (50%)"


@pytest.mark.anyio
async def test_settings_shows_a_bad_typed_value_in_red_and_keeps_the_setting() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        screen.query_one("#settings-input", Input).value = "lots"
        await pilot.press("enter")
        await pilot.pause()

        assert session.auto_compact_token_threshold == 200_000
        assert "Invalid auto-compact threshold" in _error(screen, "auto-compact")
        assert screen.row_view("auto-compact").query_one(".setting-error").display


@pytest.mark.anyio
async def test_settings_escape_abandons_an_edit_before_closing() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("reasoning-guard")
        await pilot.press("enter")
        await pilot.pause()
        screen.query_one("#settings-input", Input).value = "off"
        await pilot.press("escape")
        await pilot.pause()

        assert session.reasoning_guard.enabled is True
        assert screen.editing is None
        assert app.screen is screen


@pytest.mark.anyio
async def test_settings_shows_a_refusal_under_its_row() -> None:
    session = SettingsSession()
    session.auto_compaction_enabled = False
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("timed-compaction")
        await pilot.press("space")
        await pilot.pause()

        assert session.timed_compaction_enabled is False
        assert _error(screen, "timed-compaction") == "Timed compaction needs auto-compact"


@pytest.mark.anyio
async def test_settings_screen_row_opens_its_screen_on_top() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("theme")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerScreen)

        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is screen


@pytest.mark.anyio
async def test_a_bare_setting_command_opens_the_list_at_its_row() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot, "/keepalive")

        assert screen.current_row.key == "keepalive"
        assert screen.row_view("keepalive").has_class("-highlight")
        # The status shows in the list, not in a second modal beneath it.
        assert len(app.screen_stack) == 2
        note = screen.query_one("#settings-note", Static)
        assert str(note.render()) == "Prompt cache keepalive: off"


@pytest.mark.anyio
async def test_a_bare_setting_command_scrolls_its_row_into_view_when_small() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(80, 24)) as pilot:
        screen = await _open(app, pilot, "/keepalive")
        await pilot.pause()

        box = screen.query_one("#settings-screen").content_region
        listing = screen.query_one("#settings-list")
        row = screen.row_view("keepalive")
        assert listing.scroll_offset.y > 0
        assert box.y <= row.region.y < box.bottom
        assert listing.region.bottom <= box.bottom

        await pilot.press("up", "up", "up", "up", "up")
        await pilot.pause()
        assert listing.scroll_offset.y == 0  # back to the top, heading and all


@pytest.mark.anyio
async def test_settings_marks_a_row_it_cannot_change() -> None:
    session = SettingsSession()
    session.available_thinking_levels = ()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)

        # The reason shows without a keypress, and stays when moving past.
        assert screen.row_view("thinking").has_class("-unavailable")
        assert _error(screen, "thinking") == "Unavailable: the model has no thinking levels."
        screen.highlight("thinking")
        await pilot.pause()
        help_line = screen.query_one("#settings-help", Static)
        assert str(help_line.render()) == "This setting cannot change now"
        await pilot.press("right", "down")
        await pilot.pause()
        assert _error(screen, "thinking") == "Unavailable: the model has no thinking levels."
        assert isinstance(screen.row_view("thinking"), SettingRowView)

        session.available_thinking_levels = ("low", "high")
        screen.refresh_values()
        await pilot.pause()
        assert not screen.row_view("thinking").has_class("-unavailable")
        assert _error(screen, "thinking") == ""


@pytest.mark.anyio
async def test_settings_keeps_a_custom_guard_budget_through_an_unchanged_edit() -> None:
    session = SettingsSession()
    session.reasoning_guard = ReasoningGuardSetting(enabled=True, chars=50_000)
    session.reasoning_budget_chars = 50_000
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("reasoning-guard")
        await pilot.press("enter")
        await pilot.pause()
        assert screen.query_one("#settings-input", Input).value == "50000"
        await pilot.press("enter")
        await pilot.pause()

        assert session.reasoning_budget_chars == 50_000
        assert screen.editing is None


@pytest.mark.anyio
async def test_settings_clicking_another_row_abandons_an_edit() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        screen.query_one("#settings-input", Input).value = "50%"
        await pilot.click(screen.row_view("keepalive"))
        await pilot.pause()

        assert screen.editing is None
        assert screen.current_row.key == "keepalive"
        assert session.auto_compact_token_threshold == 200_000


@pytest.mark.anyio
async def test_settings_leaves_a_problem_behind_when_moving_on() -> None:
    session = SettingsSession()
    session.auto_compaction_enabled = False
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("timed-compaction")
        await pilot.press("space")
        await pilot.pause()
        assert _error(screen, "timed-compaction")

        await pilot.press("down")
        await pilot.pause()
        assert _error(screen, "timed-compaction") == ""


@pytest.mark.anyio
async def test_settings_a_change_refreshes_the_app_chrome() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)
    refreshed = []
    refresh_chrome = app._refresh_chrome

    def counting_refresh(*args: object, **kwargs: object) -> None:
        refreshed.append(True)
        refresh_chrome(*args, **kwargs)  # type: ignore[arg-type]

    app._refresh_chrome = counting_refresh  # type: ignore[method-assign]

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("thinking")
        refreshed.clear()
        await pilot.press("right")
        await pilot.pause()

        assert session.thinking_level == "high"
        assert refreshed


@pytest.mark.anyio
async def test_settings_clicking_a_heading_during_an_edit_keeps_the_input_focused() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click(screen.query(".settings-heading").first())
        await pilot.pause()

        editor = screen.query_one("#settings-input", Input)
        assert app.focused is editor


@pytest.mark.anyio
async def test_settings_reopening_an_edit_clears_its_old_problem() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        screen.query_one("#settings-input", Input).value = "lots"
        await pilot.press("enter", "enter")
        await pilot.pause()

        assert _error(screen, "auto-compact") == ""


def _buttons(screen: SettingsScreen) -> ButtonRow:
    return screen.query_one("#settings-buttons", ButtonRow)


def _edit_buttons(screen: SettingsScreen) -> ButtonRow:
    return screen.query_one("#settings-edit-buttons", ButtonRow)


@pytest.mark.anyio
async def test_settings_help_names_the_highlighted_rows_own_key() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        help_line = screen.query_one("#settings-help", Static)
        assert str(help_line.render()) == "Enter opens · Click a value to change it"
        screen.highlight("keepalive")  # a switch Delete returns to its default
        await pilot.pause()
        assert str(help_line.render()) == (
            "Space switches · Delete clears · Click a value to change it"
        )
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        assert str(help_line.render()) == "Enter applies · Esc cancels"


def _is_default(screen: SettingsScreen, key: str) -> bool:
    return screen.row_view(key).has_class("-default")


@pytest.mark.anyio
async def test_settings_marks_a_value_left_at_its_default() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        for key in ("thinking", "auto-compact", "timed-compaction", "keepalive"):
            assert _is_default(screen, key), key
        assert not _is_default(screen, "model")  # nothing to return to
        marker = screen.row_view("keepalive").query_one(".setting-default", Label)
        assert str(marker.render()) == " · default"

        screen.highlight("keepalive")
        await pilot.press("space")
        await pilot.pause()
        assert _value(screen, "keepalive") == "on"
        assert not _is_default(screen, "keepalive")
        assert str(marker.render()) == ""

        screen.highlight("thinking")
        await pilot.press("right")
        await pilot.pause()
        assert not _is_default(screen, "thinking")


@pytest.mark.anyio
@pytest.mark.parametrize("key", ["delete", "backspace"])
async def test_settings_delete_returns_a_row_to_its_default(key: str) -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("keepalive")
        await pilot.press("space")
        await pilot.pause()
        assert session.cache_keepalive_enabled

        await pilot.press(key)
        await pilot.pause()
        assert session.cleared == ["keepalive"]
        assert _value(screen, "keepalive") == "off"
        assert _is_default(screen, "keepalive")

        await pilot.press(key)  # already the default: nothing to clear
        await pilot.pause()
        assert session.cleared == ["keepalive"]

        screen.highlight("thinking")
        await pilot.press("right")
        await pilot.pause()
        assert session.thinking_level == "high"
        await pilot.press(key)
        await pilot.pause()
        assert session.thinking_level == "medium"
        assert _is_default(screen, "thinking")


@pytest.mark.anyio
async def test_settings_delete_in_an_edit_deletes_text_not_the_setting() -> None:
    session = SettingsSession()
    session.changed.add("auto-compact")
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter", "end", "backspace")
        await pilot.pause()
        assert screen.editing == "auto-compact"
        assert screen.query_one("#settings-input", Input).value == "20000"
        assert session.cleared == []


@pytest.mark.anyio
async def test_settings_delete_leaves_a_row_with_no_default_alone() -> None:
    session = SettingsSession()
    session.default_thinking_level = None  # a session that does not say
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        assert not _is_default(screen, "thinking")
        screen.highlight("thinking")
        await pilot.press("delete")
        await pilot.pause()
        assert session.thinking_level == "medium"
        assert "does not say which level" in _error(screen, "thinking")
        await pilot.press("escape")  # Delete on the model row does nothing
        await pilot.pause()


@pytest.mark.anyio
async def test_settings_close_is_the_lists_only_button_and_an_edit_has_its_own() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        assert [button.label for button in _buttons(screen).buttons] == ["Close"]
        # Enter belongs to the rows, so the lone Close is not drawn as a default.
        assert not _buttons(screen).query(RowButton).first().has_class("-highlight")

        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        assert [button.label for button in _edit_buttons(screen).buttons] == ["Cancel", "Apply"]
        assert [button.label for button in _buttons(screen).buttons] == ["Close"]
        await pilot.press("escape")
        await pilot.pause()
        assert not screen.query("#settings-edit-buttons")


@pytest.mark.anyio
async def test_settings_an_unavailable_row_edits_once_it_can_change() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)
    rows = (
        SettingRow(
            key="gated",
            section="Test",
            label="Gated",
            kind="typed",
            explanation="Only sometimes.",
            show=lambda view: "x",
            current=lambda view: "x",
            unavailable=lambda view: None if session.cache_keepalive_enabled else "not now",
        ),
    )

    async with app.run_test(size=(100, 60)) as pilot:
        screen = SettingsScreen(
            state=app.session_state,
            client=app.client,
            theme_name=lambda: "tau-dark",
            open_screen=lambda key: None,
            rows=rows,
        )
        app.push_screen(screen)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert screen.editing is None

        session.cache_keepalive_enabled = True
        screen.refresh_values()
        await pilot.press("enter")
        await pilot.pause()
        assert screen.editing == "gated"


@pytest.mark.anyio
async def test_settings_clicking_a_screens_value_opens_the_screen() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        await screen.click_value("theme")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerScreen)


@pytest.mark.anyio
async def test_settings_clicking_a_typed_value_edits_it() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        await screen.click_value("auto-compact")
        await pilot.pause()
        assert screen.editing == "auto-compact"
        assert screen.query("#settings-input")


@pytest.mark.anyio
async def test_settings_space_edits_a_typed_row_and_opens_a_screens() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("space")
        await pilot.pause()
        assert screen.editing == "auto-compact"
        await pilot.press("escape")
        await pilot.pause()

        screen.highlight("theme")
        await pilot.press("space")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerScreen)


@pytest.mark.anyio
async def test_settings_enter_twice_on_a_screens_row_opens_one_screen() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("theme")
        await screen.action_activate()
        await screen.action_activate()
        await pilot.pause()
        await pilot.pause()

        assert isinstance(app.screen, ThemePickerScreen)
        assert sum(isinstance(item, ThemePickerScreen) for item in app.screen_stack) == 1


@pytest.mark.anyio
async def test_settings_two_spaces_back_to_back_switch_twice() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("keepalive")
        app.post_message(events.Key("space", " "))
        app.post_message(events.Key("space", " "))
        await pilot.pause()
        await pilot.pause()

        assert session.cache_keepalive_enabled is False
        assert _value(screen, "keepalive") == "off"


@pytest.mark.anyio
async def test_settings_clicking_apply_and_cancel_during_an_edit() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        screen.query_one("#settings-input", Input).value = "50%"
        await pilot.click(_edit_buttons(screen).query(RowButton).last())
        await pilot.pause()
        assert session.auto_compact_token_threshold == 100_000
        assert screen.editing is None

        await pilot.press("enter")
        await pilot.pause()
        screen.query_one("#settings-input", Input).value = "off"
        await pilot.click(_edit_buttons(screen).query(RowButton).first())
        await pilot.pause()
        assert screen.editing is None
        assert session.auto_compaction_enabled is True
        assert app.screen is screen


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("refusal", "notices"), [("no cache here", ["Keepalive: no cache here"]), (None, [])]
)
async def test_settings_a_write_finishing_after_close_still_counts(
    refusal: str | None, notices: list[str]
) -> None:
    session = SettingsSession()
    app = TauTuiApp(session)
    shown: list[str] = []
    changes: list[None] = []

    async with app.run_test(size=(100, 60)) as pilot:
        app.notify = lambda message, **_: shown.append(message)  # type: ignore[method-assign,assignment,misc]
        screen = await _open(app, pilot)
        screen.changed = lambda: changes.append(None)
        row = next(row for row in screen.rows if row.key == "keepalive")

        async def write(client: object, view: object, value: str) -> None:
            screen.dismiss(None)
            await pilot.pause()
            if refusal is not None:
                raise ValueError(refusal)

        await screen._apply(replace(row, write=write), "on")

        assert shown == notices
        assert changes == [None]
        assert not isinstance(app.screen, SettingsScreen)


@pytest.mark.anyio
async def test_settings_enter_on_a_choice_does_nothing() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("thinking")
        before = _value(screen, "thinking")
        await pilot.press("enter")
        await pilot.pause()
        assert _value(screen, "thinking") == before
        assert screen.editing is None
        assert app.screen is screen

        await pilot.press("right")
        await pilot.pause()
        assert _value(screen, "thinking") != before


@pytest.mark.anyio
async def test_settings_clicking_a_switchs_value_switches_it() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        view = screen.row_view("keepalive")
        await pilot.click(view.query_one(".setting-label", Label))
        await pilot.pause()
        assert screen.current_row.key == "keepalive"
        assert session.cache_keepalive_enabled is False

        screen.highlight("model")
        await pilot.click(view.query_one(".setting-value", Label))
        await pilot.pause()
        assert screen.current_row.key == "keepalive"
        assert session.cache_keepalive_enabled is True
        assert _value(screen, "keepalive") == "on"


@pytest.mark.anyio
async def test_settings_clicking_a_choices_value_steps_it() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        before = _value(screen, "thinking")
        await pilot.click(screen.row_view("thinking").query_one(".setting-value", Label))
        await pilot.pause()
        assert screen.current_row.key == "thinking"
        assert _value(screen, "thinking") != before


@pytest.mark.anyio
async def test_settings_acts_only_while_on_top() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("theme")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerScreen)
        thinking = _value(screen, "thinking")

        screen.highlight("keepalive")
        await screen.action_switch()
        await screen.click_value("keepalive")
        screen.highlight("thinking")
        await screen.action_next_value()
        await screen.action_previous_value()
        screen.highlight("auto-compact")
        await screen.action_activate()
        await screen.action_close()
        await pilot.pause()

        assert session.cache_keepalive_enabled is False
        assert _value(screen, "thinking") == thinking
        assert screen.editing is None
        assert isinstance(app.screen, ThemePickerScreen)
        assert screen in app.screen_stack


@pytest.mark.anyio
async def test_settings_apply_pressed_twice_applies_once_and_closes_the_edit() -> None:
    session = SettingsSession()
    writes: list[str] = []
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        screen.query_one("#settings-input", Input).value = "50%"
        original = session.set_auto_compact_token_threshold

        def counted(threshold: int) -> None:
            writes.append("write")
            original(threshold)

        session.set_auto_compact_token_threshold = counted  # type: ignore[method-assign]
        row = _edit_buttons(screen)
        row.press_value("apply_edit")
        row.press_value("apply_edit")
        for _ in range(3):
            await pilot.pause()

        assert screen.editing is None
        assert not screen.query("#settings-input")
        assert session.auto_compact_token_threshold == 100_000
        assert writes == ["write"]
        assert app.screen is screen


@pytest.mark.anyio
async def test_settings_cancel_pressed_twice_abandons_the_edit_and_stays_open() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter")
        await pilot.pause()
        row = _edit_buttons(screen)
        row.press_value("cancel_edit")
        row.press_value("cancel_edit")
        await pilot.pause()
        await pilot.pause()

        assert screen.editing is None
        assert app.screen is screen


@pytest.mark.anyio
async def test_settings_enter_three_times_on_an_edit_never_doubles_the_input() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        for _ in range(3):
            app.post_message(events.Key("enter", None))
        for _ in range(3):
            await pilot.pause()

        assert len(screen.query("#settings-input")) == (1 if screen.editing else 0)


@pytest.mark.anyio
async def test_settings_a_refusal_marks_the_row_at_once() -> None:
    session = SettingsSession()
    session.auto_compaction_enabled = False
    rows = (
        SettingRow(
            key="gated",
            section="Test",
            label="Gated",
            kind="typed",
            explanation="Only sometimes.",
            show=lambda view: "x",
            current=lambda view: "x",
            unavailable=lambda view: None if session.auto_compaction_enabled else "not now",
        ),
    )
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = SettingsScreen(
            state=app.session_state,
            client=app.client,
            theme_name=lambda: "tau-dark",
            open_screen=lambda key: None,
            rows=rows,
        )
        app.push_screen(screen)
        await pilot.pause()
        screen._unavailable.clear()
        screen.row_view("gated").remove_class("-unavailable")
        await screen.action_activate()
        assert "gated" in screen._unavailable
        assert screen.row_view("gated").has_class("-unavailable")


def _marks(screen: SettingsScreen) -> list[str]:
    return [str(button.render()).strip() for button in _buttons(screen).query(RowButton)]


@pytest.mark.anyio
async def test_settings_tab_reaches_close_and_enter_presses_it() -> None:
    app = TauTuiApp(SettingsSession())

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        await pilot.press("tab")
        await pilot.pause()
        assert _marks(screen) == ["▸Close"]  # marked as the focus arrives

        await pilot.press("tab")  # back to the list: the mark goes
        await pilot.pause()
        assert _marks(screen) == ["Close"]

        await pilot.press("tab", "enter")
        await pilot.pause()
        assert not isinstance(app.screen, SettingsScreen)


@pytest.mark.anyio
async def test_settings_tab_reaches_cancel_during_an_edit() -> None:
    session = SettingsSession()
    app = TauTuiApp(session)

    async with app.run_test(size=(100, 60)) as pilot:
        screen = await _open(app, pilot)
        screen.highlight("auto-compact")
        await pilot.press("enter", "tab", "left")
        await pilot.pause()
        marks = [str(b.render()).strip() for b in _edit_buttons(screen).query(RowButton)]
        assert marks == ["▸Cancel", "Apply"]
        await pilot.press("enter")
        await pilot.pause()
        assert screen.editing is None
        assert app.screen is screen
        assert session.auto_compact_token_threshold == 200000
