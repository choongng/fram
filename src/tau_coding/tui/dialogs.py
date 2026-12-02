"""Shared dialog parts: the alert every confirmation uses, and the help line.

The rules these follow are in ``dev-notes/design/dialog-consistency.md``. An
alert states a question, offers two or three buttons named for what they do,
starts on a safe default, and treats Escape as a Cancel with no effect.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.events import Click, Key
from textual.screen import ModalScreen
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


class ChoiceButton(Static):
    """A button in an alert's row; the highlighted one is where Enter goes."""

    def __init__(self, button: DialogButton, index: int) -> None:
        super().__init__(f" {button.label} ", markup=False, classes=f"choice-button -{button.role}")
        self.button = button
        self.index = index

    def on_click(self, event: Click) -> None:
        """Choose this button."""
        event.stop()
        screen = self.screen
        if isinstance(screen, ChoiceDialog):
            screen.choose(self.index)


class ChoiceDialog(ModalScreen[str | None]):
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
        margin-bottom: 1;
    }
    #choice-dialog-buttons {
        height: 1;
        align-horizontal: right;
    }
    .choice-button {
        width: auto;
        height: 1;
        margin-left: 2;
        background: $tau-transcript-background;
    }
    .choice-button.-destructive {
        color: $error;
    }
    .choice-button.-highlight {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
        text-style: bold;
    }
    #choice-dialog-help {
        height: 1;
        margin-top: 1;
        color: $tau-muted-text;
    }
    """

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
        self.buttons = tuple(buttons)
        self.index = _start_index(self.buttons)

    def compose(self) -> ComposeResult:
        """Compose the title, message, buttons and help line."""
        with Vertical(id="choice-dialog"):
            yield Static(self.title_text, id="choice-dialog-title", markup=False)
            if self.message:
                yield Static(self.message, id="choice-dialog-message", markup=False)
            with Horizontal(id="choice-dialog-buttons"):
                for index, button in enumerate(self.buttons):
                    yield ChoiceButton(button, index)
            yield Static(
                key_help(("Enter", "selects"), ("Esc", "cancels")),
                id="choice-dialog-help",
            )

    def on_mount(self) -> None:
        """Highlight the button Enter starts on."""
        self._show_highlight()

    @property
    def highlighted(self) -> DialogButton:
        """The button Enter would choose."""
        return self.buttons[self.index]

    def _show_highlight(self) -> None:
        for widget in self.query(ChoiceButton):
            widget.set_class(widget.index == self.index, "-highlight")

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
        self.index = (self.index - 1) % len(self.buttons)
        self._show_highlight()

    def action_cursor_down(self) -> None:
        """Move to the button on the right."""
        self.index = (self.index + 1) % len(self.buttons)
        self._show_highlight()

    def action_select_cursor(self) -> None:
        """Choose the highlighted button."""
        self.choose(self.index)

    def choose(self, index: int) -> None:
        """Dismiss with the value of the button at `index`."""
        self.dismiss(self.buttons[index].value)

    def action_cancel(self) -> None:
        """Dismiss with nothing chosen."""
        self.dismiss(None)


__all__ = [
    "CANCEL",
    "CONFIRM",
    "MAX_ALERT_BUTTONS",
    "ButtonRole",
    "ChoiceDialog",
    "DialogButton",
    "confirm_buttons",
    "fits_alert",
    "key_help",
]
