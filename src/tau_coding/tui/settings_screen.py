"""One list of every session setting, for the TUI.

Each row has the setting's name on the left, its value on the right, and a
line of explanation underneath. How a row changes depends on its kind:

- Space turns a switch on or off at once;
- Left and Right move a choice to its previous or next value;
- Enter turns a typed row's value into an input, parsed by the same
  function its slash command uses, and Enter again applies it;
- Enter opens a screen row's screen, on top of the list.

Enter never changes a value in place, so on a switch or a choice the default
button is dimmed and Enter does nothing.

Delete (or Backspace) returns a session setting to its default: the value the
session started with, from a launch flag, the environment, the model or Tau.
A row left at its default shows its value dimmed, followed by "default".

The rows write through the `SessionClient` setters, so a refusal arrives as an
exception and its message shows in red under the row. They do not run slash
commands. See `dev-notes/design/settings-and-command-args.md`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Click
from textual.screen import ModalScreen
from textual.widgets import Input, Label, Static

from tau_coding.context_window import parse_auto_compaction_threshold
from tau_coding.reasoning_guard import parse_reasoning_guard
from tau_coding.session_types import SessionSetting
from tau_coding.tui.dialogs import ButtonActions, ButtonRow, DialogButton, key_help

if TYPE_CHECKING:
    from tau_coding.session_client import SessionClient
    from tau_coding.session_state import SessionState

RowKind = Literal["switch", "choice", "typed", "screen"]


@dataclass(frozen=True, slots=True)
class SettingsView:
    """What the rows read their values from."""

    state: SessionState
    theme_name: str


@dataclass(frozen=True, slots=True)
class SettingRow:
    """One setting in the list."""

    key: str
    section: str
    label: str
    kind: RowKind
    explanation: str
    #: The value as the row shows it.
    show: Callable[[SettingsView], str]
    #: A typed row's text when its input opens, a switch's or choice's value.
    current: Callable[[SettingsView], str] | None = None
    #: The values a choice steps through.
    values: Callable[[SettingsView], tuple[str, ...]] | None = None
    #: Applies a new value: the text typed, `on`/`off`, or the chosen value.
    write: Callable[[SessionClient, SettingsView, str], Awaitable[None]] | None = None
    #: Why the row cannot be changed now, or `None` when it can.
    unavailable: Callable[[SettingsView], str | None] | None = None
    #: Whether the row holds its default; `None` for a row Delete cannot clear.
    is_default: Callable[[SettingsView], bool] | None = None
    #: Returns the row to its default.
    clear: Callable[[SessionClient, SettingsView], Awaitable[None]] | None = None


# -- reading -----------------------------------------------------------------------


def _on_off(enabled: bool) -> str:
    return "on" if enabled else "off"


def _auto_compact_show(view: SettingsView) -> str:
    state = view.state
    threshold = state.auto_compact_token_threshold
    if not state.auto_compaction_enabled or threshold is None:
        return "off"
    window = state.declared_context_window_tokens
    share = f" ({threshold * 100 // window}%)" if window else ""
    return f"{threshold} tokens{share}"


def _auto_compact_current(view: SettingsView) -> str:
    state = view.state
    threshold = state.auto_compact_token_threshold
    if not state.auto_compaction_enabled or threshold is None:
        return "off"
    return str(threshold)


def _guard_show(view: SettingsView) -> str:
    state = view.state
    if not state.reasoning_guard_enabled:
        return "off"
    budget = state.reasoning_budget_chars
    return f"on, {budget} characters" if budget else "on, no budget"


def _guard_current(view: SettingsView) -> str:
    state = view.state
    budget = state.reasoning_budget_chars
    # The budget in force, so applying the text unchanged keeps it.
    if state.reasoning_guard_enabled and budget:
        return str(budget)
    return _on_off(state.reasoning_guard_enabled)


def _timed_show(view: SettingsView) -> str:
    state = view.state
    if state.timed_compaction_enabled and not state.auto_compaction_enabled:
        return "on (does nothing while auto-compact is off)"
    return _on_off(state.timed_compaction_enabled)


def _thinking_levels(view: SettingsView) -> tuple[str, ...]:
    return tuple(view.state.available_thinking_levels or ())


def _thinking_unavailable(view: SettingsView) -> str | None:
    if not view.state.can("set_thinking_level"):
        return "this session has no thinking controls"
    if view.state.available_thinking_levels is None:
        return "the session does not list the model's thinking levels"
    if not _thinking_levels(view):
        return "the model has no thinking levels"
    return None


def _model_show(view: SettingsView) -> str:
    state = view.state
    model = "none"
    if state.model:
        model = f"{state.provider_name}:{state.model}" if state.provider_name else state.model
    starred = len(state.scoped_model_choices)
    return f"{model} · {starred} starred" if starred else model


def _extensions_show(view: SettingsView) -> str:
    choices = view.state.available_extensions
    if not choices:
        return "none"
    enabled = sum(1 for choice in choices if choice.enabled)
    return f"{enabled} of {len(choices)} on"


# -- writing -----------------------------------------------------------------------


async def _write_auto_compact(client: SessionClient, view: SettingsView, text: str) -> None:
    threshold = parse_auto_compaction_threshold(text, view.state.declared_context_window_tokens)
    if threshold is None:
        await client.set_auto_compaction_enabled(False)
    else:
        await client.set_auto_compact_token_threshold(threshold)


async def _write_timed(client: SessionClient, view: SettingsView, value: str) -> None:
    await client.set_timed_compaction(value == "on")


async def _write_keepalive(client: SessionClient, view: SettingsView, value: str) -> None:
    await client.set_cache_keepalive(value == "on")


async def _write_guard(client: SessionClient, view: SettingsView, text: str) -> None:
    await client.set_reasoning_guard(parse_reasoning_guard(text))


async def _write_thinking(client: SessionClient, view: SettingsView, value: str) -> None:
    await client.set_thinking_level(value)


def _thinking_is_default(view: SettingsView) -> bool:
    default = view.state.default_thinking_level
    return default is not None and view.state.thinking_level == default


async def _clear_thinking(client: SessionClient, view: SettingsView) -> None:
    default = view.state.default_thinking_level
    if default is None:
        raise ValueError("the session does not say which level is the default")
    await client.set_thinking_level(default)


def _session_default(key: SessionSetting) -> Callable[[SettingsView], bool]:
    """Whether `key` is as the session started, unchanged since."""
    return lambda view: key not in view.state.changed_settings


def _session_clear(key: SessionSetting) -> Callable[[SessionClient, SettingsView], Awaitable[None]]:
    async def clear(client: SessionClient, view: SettingsView) -> None:
        await client.clear_setting(key)

    return clear


SETTING_ROWS: tuple[SettingRow, ...] = (
    SettingRow(
        key="model",
        section="Model",
        label="Model",
        kind="screen",
        explanation=(
            "The model the next message goes to, and the starred models Ctrl+P cycles through."
        ),
        show=_model_show,
    ),
    SettingRow(
        key="thinking",
        section="Model",
        label="Thinking level",
        kind="choice",
        explanation="How much the model thinks before it answers.",
        show=lambda view: view.state.thinking_level or "none",
        current=lambda view: view.state.thinking_level or "",
        values=_thinking_levels,
        write=_write_thinking,
        unavailable=_thinking_unavailable,
        is_default=_thinking_is_default,
        clear=_clear_thinking,
    ),
    SettingRow(
        key="auto-compact",
        section="Context",
        label="Auto-compact",
        kind="typed",
        explanation=(
            "Compact the conversation when it reaches this size: a token count, "
            "a percentage of the context window (80%), or off."
        ),
        show=_auto_compact_show,
        current=_auto_compact_current,
        write=_write_auto_compact,
        is_default=_session_default("auto-compact"),
        clear=_session_clear("auto-compact"),
    ),
    SettingRow(
        key="timed-compaction",
        section="Context",
        label="Timed compaction",
        kind="switch",
        explanation=(
            "Compact before an idle session's prompt cache lapses, if the context "
            "is already near the auto-compact threshold."
        ),
        show=_timed_show,
        current=lambda view: _on_off(view.state.timed_compaction_enabled),
        write=_write_timed,
        is_default=_session_default("timed-compaction"),
        clear=_session_clear("timed-compaction"),
    ),
    SettingRow(
        key="keepalive",
        section="Context",
        label="Keepalive",
        kind="switch",
        explanation="Keep an idle session's 1-hour prompt cache warm.",
        show=lambda view: _on_off(view.state.cache_keepalive_enabled),
        current=lambda view: _on_off(view.state.cache_keepalive_enabled),
        write=_write_keepalive,
        is_default=_session_default("keepalive"),
        clear=_session_clear("keepalive"),
    ),
    SettingRow(
        key="reasoning-guard",
        section="Context",
        label="Reasoning guard",
        kind="typed",
        explanation=(
            "Stop thinking that loops or runs past its budget: on, off, or a "
            "budget in characters per turn."
        ),
        show=_guard_show,
        current=_guard_current,
        write=_write_guard,
        is_default=_session_default("reasoning-guard"),
        clear=_session_clear("reasoning-guard"),
    ),
    SettingRow(
        key="theme",
        section="Appearance",
        label="Theme",
        kind="screen",
        explanation="The colours of this TUI.",
        show=lambda view: view.theme_name,
    ),
    SettingRow(
        key="extensions",
        section="Extensions and providers",
        label="Extensions",
        kind="screen",
        explanation="Switch your extensions off and on.",
        show=_extensions_show,
    ),
    SettingRow(
        key="local",
        section="Extensions and providers",
        label="Local backends",
        kind="screen",
        explanation="Run a model on this machine.",
        show=lambda view: "",
    ),
    SettingRow(
        key="providers",
        section="Extensions and providers",
        label="Providers",
        kind="screen",
        explanation="See, edit and probe your providers.",
        show=lambda view: "",
    ),
    SettingRow(
        key="login",
        section="Extensions and providers",
        label="Log in to a provider",
        kind="screen",
        explanation="With a subscription or an API key.",
        show=lambda view: "",
    ),
    SettingRow(
        key="custom-provider",
        section="Extensions and providers",
        label="Add an API endpoint",
        kind="screen",
        explanation="Any OpenAI-compatible server, by its URL.",
        show=lambda view: "",
    ),
)

#: The row a setting's command opens when given no arguments.
COMMAND_ROWS: dict[str, str] = {
    "/autocompact": "auto-compact",
    "/autocompact timed": "timed-compaction",
    "/keepalive": "keepalive",
    "/reasoning-guard": "reasoning-guard",
}


def command_row(text: str) -> str | None:
    """The row a bare setting command such as `/keepalive` opens, if any."""
    return COMMAND_ROWS.get(" ".join(text.split()).casefold())


# -- the screen --------------------------------------------------------------------


class SettingRowView(Vertical):
    """One row: label and value, explanation, and any error."""

    def __init__(self, row: SettingRow) -> None:
        super().__init__(classes="setting-row")
        self.row = row

    def compose(self) -> ComposeResult:
        """Compose the row."""
        with Horizontal(classes="setting-line"):
            yield Label(self.row.label, classes="setting-label", markup=False)
            yield SettingValue(self.row.key)
            yield Label("", classes="setting-default", markup=False)
        yield Static(self.row.explanation, classes="setting-explanation", markup=False)
        yield Static("", classes="setting-error", markup=False)

    def show_value(self, value: str, *, default: bool = False) -> None:
        """Show `value` on the right, dimmed and marked when it is the default."""
        self.query_one(".setting-value", Label).update(value)
        # Text rather than display, so moving the highlight lays nothing out.
        self.query_one(".setting-default", Label).update(" · default" if default else "")
        self.set_class(default, "-default")

    def show_error(self, message: str | None) -> None:
        """Show `message` in red under the row, or clear it."""
        error = self.query_one(".setting-error", Static)
        error.update(message or "")
        error.display = bool(message)

    async def on_click(self, event: Click) -> None:
        """Highlight this row, abandoning an edit of another."""
        screen = self.screen
        if not isinstance(screen, SettingsScreen):
            return
        if screen.editing == self.row.key:
            for editor in self.query("#settings-input"):
                editor.focus()
            return
        if screen.editing is not None:
            await screen.action_close()
        screen.highlight(self.row.key)


class SettingsList(VerticalScroll, can_focus=True, inherit_bindings=False):
    """The settings rows: one stop of the dialog's Tab order.

    It takes no keys of its own: the screen moves the highlight and changes
    values, so ←/→ choose a value rather than scroll. While a row is edited in
    place the edit keeps the focus, even when a click lands on the list.
    """

    def allow_focus(self) -> bool:
        """Whether the list may take the focus: not while a row is edited."""
        screen = self.screen
        return not (isinstance(screen, SettingsScreen) and screen.editing is not None)


class SettingValue(Label):
    """A row's value, on the right. Clicking a switch's or a choice's changes it."""

    def __init__(self, key: str) -> None:
        super().__init__("", classes="setting-value", markup=False)
        self.key = key

    async def on_click(self, event: Click) -> None:
        """Change the value in place, as a checkbox does, or only highlight."""
        event.stop()
        screen = self.screen
        if isinstance(screen, SettingsScreen):
            await screen.click_value(self.key)


class SettingsScreen(ButtonActions, ModalScreen[None]):
    """Every setting in one list. Escape closes it."""

    DEFAULT_CSS = """
    SettingsScreen {
        align: center middle;
    }
    #settings-screen {
        width: 84;
        max-width: 95%;
        height: 85%;
        padding: 1 2;
        background: $tau-chrome-background;
        color: $tau-chrome-text;
        border: solid $tau-border;
    }
    #settings-title {
        height: 1;
        text-style: bold;
    }
    #settings-note {
        margin-top: 1;
        max-height: 5;
        overflow-y: auto;
    }
    #settings-list {
        height: 1fr;
    }
    .settings-heading {
        text-style: bold;
        margin-top: 1;
    }
    .setting-row {
        height: auto;
        padding: 0 1;
    }
    .setting-row.-highlight .setting-line,
    .setting-row.-highlight .setting-line Label {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }
    .setting-row.-unavailable .setting-label,
    .setting-row.-unavailable .setting-value,
    .setting-row.-default .setting-value,
    .setting-default {
        color: $tau-muted-text;
    }
    .setting-default {
        width: auto;
    }
    .setting-row.-highlight.-default .setting-value,
    .setting-row.-highlight .setting-default {
        text-style: italic;
    }
    .setting-line {
        height: 1;
    }
    .setting-label {
        width: 1fr;
    }
    .setting-value {
        width: auto;
        text-align: right;
    }
    #settings-list .setting-line Input,
    #settings-list .setting-line Input:focus {
        width: 30;
        height: 1;
        border: none;
        padding: 0 1;
        background: $tau-transcript-background;
        color: $tau-screen-text;
    }
    .setting-explanation {
        color: $tau-muted-text;
        padding-left: 2;
    }
    .setting-error {
        color: $error;
        padding-left: 2;
        display: none;
    }
    #settings-help {
        color: $tau-muted-text;
    }
    /* An edit's own buttons sit on the highlighted line but keep the look
       of a dialog's buttons, which the line's colours would otherwise take. */
    #settings-edit-buttons {
        width: auto;
        margin-top: 0;
        background: $tau-chrome-background;
    }
    #settings-edit-buttons > .row-button {
        background: $tau-transcript-background;
        color: $tau-chrome-text;
    }
    #settings-edit-buttons > .row-button.-highlight {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "close", "Close", priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("enter", "activate", "Open or edit", show=False, priority=True),
        Binding("space", "switch", "Switch", show=False),
        Binding("left", "previous_value", "Previous", show=False),
        Binding("right", "next_value", "Next", show=False),
        Binding("delete,backspace", "clear_value", "Default", show=False),
    ]

    def __init__(
        self,
        *,
        state: SessionState,
        client: SessionClient,
        theme_name: Callable[[], str],
        open_screen: Callable[[str], None],
        changed: Callable[[], None] = lambda: None,
        start_row: str | None = None,
        note: str | None = None,
        rows: tuple[SettingRow, ...] = SETTING_ROWS,
    ) -> None:
        super().__init__()
        self.state = state
        self.client = client
        self.theme_name = theme_name
        self.open_screen = open_screen
        self.changed = changed
        self.rows = rows
        keys = [row.key for row in rows]
        self.index = keys.index(start_row) if start_row in keys else 0
        self.note = note
        self.editing: str | None = None
        self._edit_text = ""
        self._unavailable: set[str] = set()

    @property
    def view(self) -> SettingsView:
        """What the rows read now."""
        return SettingsView(state=self.state, theme_name=self.theme_name())

    @property
    def current_row(self) -> SettingRow:
        """The highlighted row."""
        return self.rows[self.index]

    def compose(self) -> ComposeResult:
        """Compose the list, a heading before each section."""
        with Vertical(id="settings-screen"):
            yield Static("Settings", id="settings-title")
            yield Static(self._help(), id="settings-help")
            if self.note:
                # What a setting's command said, such as the idle plan.
                yield Static(self.note, id="settings-note", markup=False)
            with SettingsList(id="settings-list"):
                section = None
                for row in self.rows:
                    if row.section != section:
                        section = row.section
                        yield Static(section, classes="settings-heading", markup=False)
                    yield SettingRowView(row)
            # The row of buttons is for the list as a whole; a row's own
            # buttons, Cancel and Apply, show beside it while it is edited.
            yield ButtonRow((DialogButton("Close", "close_list", "cancel"),), id="settings-buttons")

    def on_mount(self) -> None:
        """Show the values and highlight the starting row."""
        self.refresh_values()
        self._show_highlight()
        # Scrolling needs the rows laid out.
        self.call_after_refresh(self._scroll_to_current)

    def on_screen_resume(self) -> None:
        """Show the values a screen opened from a row may have changed."""
        self.refresh_values()

    def row_view(self, key: str) -> SettingRowView:
        """The widget of the row `key`."""
        return next(widget for widget in self.query(SettingRowView) if widget.row.key == key)

    def refresh_values(self) -> None:
        """Show each row's value as the session has it now."""
        if not self.is_mounted:
            return
        view = self.view
        for widget in self.query(SettingRowView):
            if widget.row.key == self.editing:
                continue
            row = widget.row
            widget.show_value(
                row.show(view), default=row.is_default is not None and row.is_default(view)
            )
            reason = widget.row.unavailable(view) if widget.row.unavailable else None
            widget.set_class(reason is not None, "-unavailable")
            if reason is not None:
                widget.show_error(f"Unavailable: {reason}.")
                self._unavailable.add(widget.row.key)
            elif widget.row.key in self._unavailable:
                widget.show_error(None)
                self._unavailable.discard(widget.row.key)
        self._update_help()

    def _update_help(self) -> None:
        self.query_one("#settings-help", Static).update(self._help())

    def _help(self) -> str:
        """The keys for the highlighted row, or for the edit in progress.

        Each row is its own control, so Enter's verb follows it: it opens a
        screen's row and edits a typed one. A switch and a choice change in
        place, with Space and ←/→.
        """
        if self.editing is not None:
            return key_help(("Enter", "applies"), ("Esc", "cancels"))
        row = self.current_row
        if row.key in self._unavailable:
            return key_help(status="This setting cannot change now")
        entries = {
            "switch": [("Space", "switches")],
            "choice": [("←/→", "chooses")],
            "typed": [("Enter", "edits")],
            "screen": [("Enter", "opens")],
        }[row.kind]
        if row.clear is not None:
            entries.append(("Delete", "clears"))
        entries.append(("Click", "a value to change it"))
        return key_help(*entries)

    def highlight(self, key: str) -> None:
        """Highlight the row `key`."""
        if self.editing is not None:
            return
        keys = [row.key for row in self.rows]
        if key in keys:
            self._move_to(keys.index(key))

    def _move_to(self, index: int) -> None:
        if index != self.index and self.current_row.key not in self._unavailable:
            # A problem belongs to the change that caused it; leave it behind.
            self.row_view(self.current_row.key).show_error(None)
        self.index = index
        self._show_highlight()

    def _show_highlight(self) -> None:
        for widget in self.query(SettingRowView):
            widget.set_class(widget.row.key == self.current_row.key, "-highlight")
        self._update_help()
        self._scroll_to_current()

    def _scroll_to_current(self) -> None:
        listing = self.query_one("#settings-list", VerticalScroll)
        if self.index == 0:
            listing.scroll_home(animate=False)  # with the first heading
            return
        listing.scroll_to_widget(self.row_view(self.current_row.key), animate=False)

    # -- keys --------------------------------------------------------------------

    def action_cursor_up(self) -> None:
        """Move to the previous row."""
        if self.editing is None and self.index > 0:
            self._move_to(self.index - 1)

    def action_cursor_down(self) -> None:
        """Move to the next row."""
        if self.editing is None and self.index < len(self.rows) - 1:
            self._move_to(self.index + 1)

    async def click_value(self, key: str) -> None:
        """Highlight `key`'s row and change it, as its key does.

        A switch switches and a choice moves to its next value; a typed row
        is edited and a screen's row opens its screen.
        """
        if not self._on_top():
            return
        if self.editing is not None:
            await self._end_edit()
        self.highlight(key)
        row = self.current_row
        if row.kind == "switch":
            await self.action_switch()
        elif row.kind == "choice":
            await self._choose(1)
        else:
            await self.action_activate()

    def _on_top(self) -> bool:
        """Whether the list is the screen in front, the one keys reach."""
        return self.is_attached and self.app.screen is self

    async def action_activate(self) -> None:
        """Apply an edit, or open or edit the highlighted row.

        Enter does nothing to a switch or a choice: it opens and commits,
        and Space and ←/→ change values in place.
        """
        if not self._on_top():
            return
        if self.editing is not None:
            await self._finish_edit()
            return
        row = self.current_row
        if row.kind in ("switch", "choice") or self._refused(row):
            return
        if row.kind == "screen":
            self.open_screen(row.key)
        else:
            self._start_edit(row)

    async def action_switch(self) -> None:
        """Press the highlighted row with Space: switch it, or open or edit it.

        Space does nothing to a choice, which ←/→ change.
        """
        row = self.current_row
        if not self._on_top() or self.editing is not None or row.kind == "choice":
            return
        if row.kind != "switch":
            await self.action_activate()
        elif not self._refused(row):
            await self._toggle(row)

    async def action_previous_value(self) -> None:
        """Choose the previous value of a choice row."""
        await self._choose(-1)

    async def action_next_value(self) -> None:
        """Choose the next value of a choice row."""
        await self._choose(1)

    async def _choose(self, step: int) -> None:
        row = self.current_row
        if not self._on_top() or self.editing is not None or row.kind != "choice":
            return
        if not self._refused(row):
            await self._step(row, step)

    async def action_clear_value(self) -> None:
        """Return the highlighted row to its default, if it has one."""
        row = self.current_row
        if not self._on_top() or self.editing is not None or row.clear is None:
            return
        assert row.is_default is not None
        if self._refused(row) or row.is_default(self.view):
            return
        await self._apply(row, None)

    async def action_close(self) -> None:
        """Abandon an edit, or close the list: Escape's innermost step."""
        if not self._on_top():
            return
        if self.editing is not None:
            await self._end_edit()
            return
        self.dismiss(None)

    async def action_close_list(self) -> None:
        """Close the list, abandoning any edit: the `Close` button."""
        if not self._on_top():
            return
        if self.editing is not None:
            await self._end_edit()
        self.dismiss(None)

    async def action_apply_edit(self) -> None:
        """Apply the edit in progress: its `Apply` button."""
        if self._on_top() and self.editing is not None:
            await self._finish_edit()

    async def action_cancel_edit(self) -> None:
        """Abandon the edit in progress: its `Cancel` button."""
        if self._on_top() and self.editing is not None:
            await self._end_edit()

    # -- changing ----------------------------------------------------------------

    def _refused(self, row: SettingRow) -> bool:
        reason = row.unavailable(self.view) if row.unavailable else None
        if reason is None:
            return False
        widget = self.row_view(row.key)
        widget.show_error(f"Unavailable: {reason}.")
        widget.add_class("-unavailable")
        self._unavailable.add(row.key)
        self._update_help()
        return True

    async def _toggle(self, row: SettingRow) -> None:
        assert row.current is not None
        await self._apply(row, "off" if row.current(self.view) == "on" else "on")

    async def _step(self, row: SettingRow, step: int) -> None:
        assert row.values is not None and row.current is not None
        view = self.view
        values = row.values(view)
        if not values:
            return
        current = row.current(view)
        index = values.index(current) + step if current in values else 0
        await self._apply(row, values[index % len(values)])

    async def _apply(self, row: SettingRow, value: str | None) -> None:
        """Write `value` to `row`, or clear it to its default when `None`."""
        error: str | None = None
        try:
            if value is None:
                assert row.clear is not None
                await row.clear(self.client, self.view)
            else:
                assert row.write is not None
                await row.write(self.client, self.view, value)
        except Exception as exc:  # noqa: BLE001 - every refusal shows under its row
            error = str(exc) or type(exc).__name__
        self.changed()
        if self not in self.app.screen_stack:
            # Closed while the write ran: there is no row to show it under.
            if error is not None:
                self.app.notify(f"{row.label}: {error}", severity="error")
            return
        self.row_view(row.key).show_error(error)
        self.refresh_values()
        self.call_after_refresh(self._scroll_to_current)

    def _start_edit(self, row: SettingRow) -> None:
        if self.query("#settings-input, #settings-edit-buttons"):
            return  # the last edit's input is still being taken away
        widget = self.row_view(row.key)
        widget.show_error(None)  # the edit starts afresh
        value = widget.query_one(".setting-value", Label)
        value.display = False
        text = row.current(self.view) if row.current else ""
        self._edit_text = text
        editor = Input(value=text, id="settings-input", select_on_focus=True)
        buttons = ButtonRow(
            (
                DialogButton("Cancel", "cancel_edit", "cancel"),
                DialogButton("Apply", "apply_edit", "default"),
            ),
            id="settings-edit-buttons",
        )
        widget.query_one(".setting-line", Horizontal).mount(editor, buttons)
        self.editing = row.key
        self._update_help()
        editor.focus()

    async def _finish_edit(self) -> None:
        row = self.current_row
        text = self.query_one("#settings-input", Input).value
        await self._end_edit()
        if text.strip() == self._edit_text:
            return  # unchanged: writing it back could only lose detail
        await self._apply(row, text)

    async def _end_edit(self) -> None:
        key = self.editing
        self.editing = None
        if key is None:
            return
        widget = self.row_view(key)
        await widget.query("#settings-input, #settings-edit-buttons").remove()
        widget.query_one(".setting-value", Label).display = True
        self.query_one(SettingsList).focus()
        self.refresh_values()
        self._update_help()
