"""Shared dialog parts: the button row, the alert, and the help line.

The rules these follow are in ``dev-notes/design/dialog-consistency.md``. Every
dialog ends with a row of buttons named for what they do, the default rightmost
and highlighted. An alert states a question, offers two or three buttons,
starts on a safe default, and treats Escape as a Cancel with no effect.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import ClassVar, Literal, cast

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.css.scalar import Scalar, Unit
from textual.dom import NoScreen
from textual.events import Click, Event, Key, Resize
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import Static

#: What a button does when chosen. Enter starts on the ``default`` button, or
#: on ``cancel`` when there is none; Escape is always ``cancel``. A
#: ``destructive`` button is never where Enter starts.
ButtonRole = Literal["default", "cancel", "destructive", "plain"]

#: How many buttons fit in an alert's row. More answers than this belong in a
#: list, as in a picker.
MAX_ALERT_BUTTONS = 3

HELP_SEPARATOR = " · "

#: Columns inside an alert for its button row: the dialog's width less its
#: border and padding.
_ROW_WIDTH = 62
#: Columns each button adds to its label: a space either side and the gap
#: before it.
_BUTTON_CHROME = 4


@dataclass(frozen=True, slots=True)
class DialogButton:
    """One answer to an alert: what it reads and what choosing it returns."""

    label: str
    value: str
    role: ButtonRole = "plain"


#: The value a confirmation's confirming button returns.
CONFIRM = "confirm"
#: The value every Cancel button returns.
CANCEL = "cancel"


def confirm_buttons(
    label: str = "OK", *, destructive: bool = False
) -> tuple[DialogButton, DialogButton]:
    """Cancel and a confirming button named `label`, in that order.

    The confirming button is the default unless it is `destructive`, when
    Cancel is where Enter starts.
    """
    return (
        DialogButton("Cancel", CANCEL, "cancel"),
        DialogButton(label, CONFIRM, "destructive" if destructive else "default"),
    )


def key_help(*entries: tuple[str, str], status: str | Sequence[str] | None = None) -> str:
    """Write a help line: any statuses, then each key and its verb.

    ``key_help(("Enter", "selects"), ("Esc", "cancels"))`` reads
    ``Enter selects · Esc cancels``. Esc is written last by convention, so
    callers list it last. `status` is one status or several, in order.
    """
    if status is None:
        parts: list[str] = []
    elif isinstance(status, str):
        parts = [status]
    else:
        parts = list(status)
    # An empty status is no status, not a leading separator.
    parts = [part for part in parts if part]
    parts.extend(f"{key} {verb}" for key, verb in entries)
    return HELP_SEPARATOR.join(parts)


def fits_alert(labels: Sequence[str]) -> bool:
    """Whether these answers fit an alert's row of buttons.

    An alert holds two or three buttons on one line. Answers that are fewer,
    more, or too long to share the line belong in a list.
    """
    if not 2 <= len(labels) <= MAX_ALERT_BUTTONS:
        return False
    return sum(len(label) + _BUTTON_CHROME for label in labels) <= _ROW_WIDTH


def _start_index(buttons: Sequence[DialogButton]) -> int:
    """Where Enter starts: the default button, else Cancel, else the first."""
    for role in ("default", "cancel"):
        for index, button in enumerate(buttons):
            if button.role == role:
                return index
    return 0


#: What marks the button that has the keyboard focus, either side of its label.
#: They take the place of the spaces that pad every label, so a button keeps its
#: width as the focus moves.
FOCUS_MARK = "▸"

#: Keys a focused button row takes before any binding of its dialog: Enter and
#: Space press the focused button, and ←/→ move the focus along the row.
ROW_KEYS = frozenset({"enter", "space", "left", "right"})


def _button_text(label: str, focused: bool) -> str:
    # One pointer on the left; the space on the right keeps the label centred.
    mark = FOCUS_MARK if focused else " "
    return f"{mark}{label} "


class RowButton(Static):
    """One button in a `ButtonRow`; clicking it presses it."""

    def __init__(self, button: DialogButton, index: int) -> None:
        super().__init__(
            _button_text(button.label, False),
            markup=False,
            classes=f"row-button -{button.role}",
        )
        # Only its place: the row holds the button, so a rename is in one place.
        self.index = index

    def on_click(self, event: Click) -> None:
        """Press this button."""
        event.stop()
        row = self.parent
        if isinstance(row, ButtonRow):
            row.press(self.index)


class ButtonRow(Horizontal, can_focus=True):
    """A dialog's buttons, in one row at the bottom right.

    Buttons are given in reading order with the default last, so it sits
    rightmost. The default (or Cancel, when the confirmed action is
    destructive) is drawn highlighted: it is what Enter presses while the focus
    is elsewhere in the dialog. While the row has the focus, the highlight
    moves with the mark, as Windows' Common User Access has it, so the
    highlighted button is always the one Enter presses. The row is one stop of
    the dialog's Tab order. While it has the focus, the focused button is
    marked ``▸Label``, ←/→ move that mark and Enter or Space press the marked
    button; a dialog's app routes those keys here with `RowKeys`. The mark
    starts on the default (or, while the default is dimmed, the button before
    it) and goes back to it when the focus leaves. Each button has its own
    value. A dimmed button cannot be pressed, and the mark passes over it. A
    row with neither a default nor a destructive button, such as a lone
    `Close`, draws no default until it has the focus: Enter belongs to the
    dialog's rows then. While another row of the dialog has the focus, such as
    `item_buttons`, this row draws no default either: there is one at a time.
    Pressing a button posts `ButtonRow.Pressed`; a dialog whose button values
    are action names can leave the message to `ButtonActions`.
    """

    DEFAULT_CSS = """
    ButtonRow {
        height: 1;
        width: 1fr;
        margin-top: 1;
        align-horizontal: right;
    }
    ButtonRow.-item {
        margin-top: 0;
        align-horizontal: left;
    }
    ButtonRow > .row-button {
        width: auto;
        height: 1;
        margin-left: 2;
        background: $tau-transcript-background;
    }
    ButtonRow > .row-button.-destructive {
        color: $error;
    }
    ButtonRow > .row-button.-highlight {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
        text-style: bold;
    }
    ButtonRow:focus > .row-button.-focus {
        text-style: bold;
    }
    ButtonRow > .row-button.-dimmed {
        background: $tau-transcript-background;
        color: $tau-muted-text;
        text-style: none;
    }
    """

    class Pressed(Message):
        """A button in the row was pressed."""

        def __init__(self, row: ButtonRow, button: DialogButton) -> None:
            super().__init__()
            self.row = row
            self.button = button

        @property
        def control(self) -> ButtonRow:
            """The row the button is in."""
            return self.row

    def __init__(
        self, buttons: Sequence[DialogButton], *, id: str | None = None, classes: str | None = None
    ) -> None:
        if not buttons:
            raise ValueError("A button row holds at least one button")
        if len({button.value for button in buttons}) != len(buttons):
            raise ValueError("Each button in a row needs its own value")
        super().__init__(id=id, classes=classes)
        self.buttons = tuple(buttons)
        #: The button drawn as the default, which Enter presses from elsewhere.
        self.default_index = _start_index(self.buttons)
        # A row with nothing to commit, such as a lone Close beside a list
        # whose rows take Enter, draws no default while it lacks the focus.
        self._draws_default = any(b.role in ("default", "destructive") for b in self.buttons)
        #: The button the row presses: the focused one, else the default.
        self.index = self.default_index
        self._dimmed: set[str] = set()
        # Whether another row of the dialog has the focus, and with it the
        # highlight: a dialog draws one default at a time.
        self._yielded = False

    def compose(self) -> ComposeResult:
        """Compose one widget per button."""
        for index, button in enumerate(self.buttons):
            yield RowButton(button, index)

    def on_mount(self) -> None:
        """Show where Enter starts."""
        self._show_state()

    def on_focus(self) -> None:
        """Mark the focused button: the default, or the next one that can be pressed.

        This runs before Textual sets `has_focus`, so the state is passed in.
        """
        if self.buttons[self.index].value in self._dimmed:
            self.move(-1)
        self._show_state(focused=True)
        self._tell_others(yielded=True)

    def on_blur(self) -> None:
        """Take the mark away, and let Enter press the default again."""
        self.index = self.default_index
        self._show_state(focused=False)
        self._tell_others(yielded=False)

    def _tell_others(self, *, yielded: bool) -> None:
        """Have the dialog's other rows give up their default, or take it back."""
        with suppress(NoScreen):
            for row in self.screen.query(ButtonRow):
                if row is not self:
                    row._yielded = yielded
                    row._show_state()

    def take_key(self, key: str) -> bool:
        """Act on one of `ROW_KEYS` while the row has the focus.

        Returns whether the key was the row's.
        """
        if key not in ROW_KEYS:
            return False
        if key in ("left", "right"):
            self.move(-1 if key == "left" else 1)
        else:
            self.press()
        return True

    @property
    def highlighted(self) -> DialogButton:
        """The button Enter presses."""
        return self.buttons[self.index]

    def move(self, step: int) -> None:
        """Move the highlight one button right, or left for a negative `step`.

        It wraps round and passes over dimmed buttons; when every other button
        is dimmed it stays where it is.
        """
        direction = 1 if step > 0 else -1
        for offset in range(1, len(self.buttons)):
            index = (self.index + direction * offset) % len(self.buttons)
            if self.buttons[index].value not in self._dimmed:
                self.index = index
                break
        self._show_state()

    def set_dimmed(self, value: str, dimmed: bool = True) -> None:
        """Dim the button whose value is `value`, or bring it back."""
        if dimmed:
            self._dimmed.add(value)
        else:
            self._dimmed.discard(value)
        self._show_state()

    def is_dimmed(self, value: str) -> bool:
        """Whether the button whose value is `value` is dimmed."""
        return value in self._dimmed

    def press(self, index: int | None = None) -> bool:
        """Press the button at `index`, or the highlighted one.

        Returns whether it was pressed: a dimmed button is not.
        """
        button = self.buttons[self.index if index is None else index]
        if button.value in self._dimmed:
            return False
        self.post_message(self.Pressed(self, button))
        return True

    def press_value(self, value: str) -> bool:
        """Press the button whose value is `value`, if it is in the row."""
        for index, button in enumerate(self.buttons):
            if button.value == value:
                return self.press(index)
        return False

    def _show_state(self, *, focused: bool | None = None) -> None:
        has_focus = self.has_focus if focused is None else focused
        for widget in self.query(RowButton):
            button = self.buttons[widget.index]
            marked = has_focus and widget.index == self.index
            widget.update(_button_text(button.label, marked))
            # As in CUA, the drawn default follows the focus along the row, so
            # the highlighted button is always the one Enter presses.
            if has_focus:
                default: int | None = self.index
            elif self._draws_default and not self._yielded:
                default = self.default_index
            else:
                default = None
            widget.set_class(widget.index == default, "-highlight")
            widget.set_class(marked, "-focus")
            widget.set_class(button.value in self._dimmed, "-dimmed")


def item_buttons(*buttons: DialogButton, id: str) -> ButtonRow:
    """A row of commands on a list's highlighted item, to sit just under the list.

    A dialog's bottom row is for the dialog as a whole: its cancel button and
    the default, which commits with the highlighted item. A command on the
    item alone, such as archiving a session or editing a template, belongs
    beside the item instead, in this row. Its buttons are plain, so it draws
    no default until it has the focus, and it is its own stop in the Tab
    order, between the list and the dialog's buttons.
    """
    if any(button.role != "plain" for button in buttons):
        raise ValueError("An item's commands are plain buttons")
    return ButtonRow(buttons, id=id, classes="-item")


class RowKeys:
    """Give a focused `ButtonRow` its keys before any dialog binding.

    Mixed into an `App` ahead of it. Dialogs bind Enter, and lists bind ←/→,
    as priority bindings, which Textual checks before the focused widget; so
    the app hands `ROW_KEYS` to a focused row first.
    """

    async def on_event(self, event: Event) -> None:
        """Route a key to the focused button row, else dispatch it as usual."""
        if isinstance(event, Key) and not event.is_forwarded:
            focused = cast("App[object]", self).focused
            if isinstance(focused, ButtonRow) and focused.take_key(event.key):
                event.stop()
                event.prevent_default()
                return
        await super().on_event(event)  # type: ignore[misc]


class ButtonActions:
    """Run a pressed button's value as an action of the dialog.

    Mixed into a screen whose buttons are named after its actions, such as
    ``DialogButton("Cancel", "cancel", "cancel")`` for ``action_cancel``, so a
    click does what the key bound to the same action does.
    """

    async def on_button_row_pressed(self, event: ButtonRow.Pressed) -> None:
        """Run the pressed button's action, unless the dialog has already closed."""
        event.stop()
        if not cast("Screen[object]", self).is_active:
            return
        await cast("Widget", self).run_action(event.button.value)


class FitsTerminal:
    """Let a dialog's long parts give way so its buttons stay in the box.

    Mixed into a screen whose list, output or fields can grow long. On each
    resize every part named in `FIT_HEIGHTS` is capped so that the dialog's
    box holds everything else in it as well, and never above its usual cap;
    on a tall terminal the usual cap binds. The rows are shared out by need:
    a part shorter than its share keeps all it needs, and what it leaves
    goes to the longer parts. Parts named in `FIT_LAST` are given what the
    others leave. Parts side by side, starting on the same line, share their
    rows. Textual's ``vh`` unit would say part of this in CSS, but a
    container beside the capped widget, such as the button row, makes the
    box's auto height ignore a ``vh`` cap and stretch.
    """

    #: Selector to the most rows the part takes on a tall terminal.
    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {}

    #: The fewest rows a part is given, however short the terminal.
    FIT_LEAST: ClassVar[int] = 3

    #: Selector to the fewest rows of a part that can go below `FIT_LEAST`.
    FIT_LEAST_OF: ClassVar[Mapping[str, int]] = {}

    #: Selectors of the parts filled after the others, from what they leave.
    FIT_LAST: ClassVar[frozenset[str]] = frozenset()

    def on_resize(self, event: Resize) -> None:
        """Fit the parts once the dialog is laid out at its new size."""
        del event
        cast("Widget", self).call_after_refresh(self._fit_heights)

    def _fit_heights(self) -> None:
        screen = cast("Screen[object]", self)
        if not screen.is_attached or not screen.children:
            return
        box = screen.children[0]
        parts = [
            _FitPart(
                widget,
                most=most,
                least=self.FIT_LEAST_OF.get(selector, self.FIT_LEAST),
                last=selector in self.FIT_LAST,
            )
            for selector, most in self.FIT_HEIGHTS.items()
            for widget in screen.query(selector)
            if widget.display
        ]
        shown = [child for child in box.children if child.display]
        if not parts or not shown:
            return
        # Parts that start on the same line, like two columns, sit side by
        # side and share their rows.
        lines: dict[int, list[_FitPart]] = {}
        for part in parts:
            lines.setdefault(part.widget.region.y, []).append(part)
        # The box's children, top to bottom with their margins, whatever
        # the box clips; less the parts, that is the rest of the dialog.
        span = max(child.region.bottom for child in shown) - min(child.region.y for child in shown)
        rest = span - sum(
            max(part.widget.outer_size.height for part in line) for line in lines.values()
        )
        left = _rows_allowed(box.styles.max_height, screen.size.height)
        left -= box.styles.gutter.height + rest
        width = box.content_size.width
        first = [line for line in lines.values() if not any(part.last for part in line)]
        then = [line for line in lines.values() if any(part.last for part in line)]
        # The last parts keep their fewest rows while the others are served.
        held = sum(max(part.least for part in line) for line in then)
        left -= held
        for group, shared in ((first, True), (then, False)):
            if group is then:
                left += held
            # Water-fill: the line that needs least is served first, so what
            # it leaves of its share goes to the lines that need more. The
            # last parts share nothing: each takes what is left.
            group.sort(key=lambda line: max(part.need(screen, width) for part in line))
            for count, line in enumerate(group):
                remaining = len(group) - count if shared else 1
                least = max(part.least for part in line)
                need = max(part.need(screen, width) for part in line)
                given = max(least, min(need, left // remaining))
                for part in line:
                    part.widget.styles.max_height = max(part.least, given)
                left -= given


class _FitPart:
    """A part `FitsTerminal` caps, with what it needs and may be given."""

    def __init__(self, widget: Widget, *, most: int, least: int, last: bool) -> None:
        self.widget = widget
        self.most = most
        self.least = least
        self.last = last

    def need(self, screen: Screen[object], width: int) -> int:
        """The rows the part would take uncapped, up to its usual cap."""
        widget = self.widget
        gutter = widget.styles.gutter
        height = widget.styles.height
        if height is not None and height.unit is Unit.CELLS:
            # Its height is set, whatever it holds now.
            return max(self.least, min(self.most, int(height.value)))
        inner = widget.content_size.width or max(1, width - gutter.width)
        content = widget.get_content_height(screen.size, screen.size, inner)
        return max(self.least, min(self.most, content + gutter.height))


def _rows_allowed(limit: Scalar | None, screen_rows: int) -> int:
    """The rows a box's `max-height` allows it on a screen this tall."""
    if limit is None or limit.unit is Unit.AUTO:
        return screen_rows
    if limit.unit is Unit.CELLS:
        return int(limit.value)
    # A share of the screen: `%`, `h` and `vh` all read the screen's height
    # for a dialog box, which fills its modal screen.
    return int(limit.value * screen_rows / 100)


class ChoiceDialog(FitsTerminal, ModalScreen[str | None]):
    """An alert: a title, a message and a row of named buttons.

    Dismisses with the chosen button's value, or ``None`` on Escape. Callers
    give the buttons in reading order, Cancel before the confirming button,
    so the default sits rightmost as on the Macintosh.
    """

    DEFAULT_CSS = """
    ChoiceDialog {
        align: center middle;
    }
    #choice-dialog {
        width: 68;
        max-width: 90%;
        height: auto;
        max-height: 80%;
        padding: 1 2;
        background: $tau-chrome-background;
        color: $tau-chrome-text;
        border: solid $tau-border;
    }
    #choice-dialog-title {
        height: auto;
        text-style: bold;
        margin-bottom: 1;
    }
    #choice-dialog-message {
        height: auto;
        max-height: 10;
        overflow-y: auto;
        margin-bottom: 1;
    }
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#choice-dialog-message": 10}

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("left,shift+tab", "cursor_up", "Previous", show=False),
        Binding("right", "cursor_down", "Next", show=False),
        Binding("enter", "select_cursor", "Select", show=False),
    ]

    def __init__(
        self,
        title: str,
        message: str,
        buttons: Sequence[DialogButton],
        *,
        dialog_id: str | None = None,
    ) -> None:
        if not 2 <= len(buttons) <= MAX_ALERT_BUTTONS:
            raise ValueError(f"A choice dialog holds 2 to {MAX_ALERT_BUTTONS} buttons")
        super().__init__(id=dialog_id)
        self.title_text = title
        self.message = message
        self.row = ButtonRow(buttons, id="choice-dialog-buttons")

    @property
    def buttons(self) -> tuple[DialogButton, ...]:
        """The alert's buttons, in reading order."""
        return self.row.buttons

    def compose(self) -> ComposeResult:
        """Compose the title, message and buttons."""
        with Vertical(id="choice-dialog"):
            yield Static(self.title_text, id="choice-dialog-title", markup=False)
            if self.message:
                yield Static(self.message, id="choice-dialog-message", markup=False)
            yield self.row

    @property
    def highlighted(self) -> DialogButton:
        """The button Enter would choose."""
        return self.row.highlighted

    def on_key(self, event: Key) -> None:
        """Keep Up, Down, Tab and Enter here when the app binds them first."""
        actions = {
            "up": self.action_cursor_up,
            "down": self.action_cursor_down,
            "tab": self.action_cursor_down,
            "enter": self.action_select_cursor,
        }
        action = actions.get(event.key)
        if action is not None:
            event.stop()
            action()

    def action_cursor_up(self) -> None:
        """Move to the button on the left."""
        self.row.move(-1)

    def action_cursor_down(self) -> None:
        """Move to the button on the right."""
        self.row.move(1)

    def action_select_cursor(self) -> None:
        """Choose the highlighted button."""
        self.row.press()

    def on_button_row_pressed(self, event: ButtonRow.Pressed) -> None:
        """Dismiss with the pressed button's value.

        A second press queued behind the first finds the alert closed, and must
        not dismiss the screen beneath it.
        """
        event.stop()
        if self.is_active:
            self.dismiss(event.button.value)

    def action_cancel(self) -> None:
        """Dismiss with nothing chosen."""
        self.dismiss(None)


__all__ = [
    "CANCEL",
    "CONFIRM",
    "MAX_ALERT_BUTTONS",
    "ButtonActions",
    "ButtonRole",
    "ButtonRow",
    "ChoiceDialog",
    "DialogButton",
    "FOCUS_MARK",
    "ROW_KEYS",
    "RowButton",
    "RowKeys",
    "confirm_buttons",
    "fits_alert",
    "key_help",
]
