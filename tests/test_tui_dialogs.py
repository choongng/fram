"""The shared button row, alert and help line every dialog is built from."""

import ast
import importlib
import inspect
import pkgutil
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from textual.app import ComposeResult
from textual.binding import Binding
from textual.dom import DOMNode
from textual.pilot import Pilot
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from tau_coding import tui
from tau_coding.tui.dialogs import (
    CONFIRM,
    ButtonActions,
    ButtonRow,
    ChoiceDialog,
    DialogButton,
    RowButton,
    confirm_buttons,
    fits_alert,
    item_buttons,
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


def test_key_help_puts_several_statuses_first_in_order() -> None:
    assert key_help(("Esc", "closes"), status=("All models", "3 scoped")) == (
        "All models · 3 scoped · Esc closes"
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
        buttons = list(screen.query(RowButton))
        # The alert's row has the focus, and the mark starts on the default.
        assert [str(b.render()).strip() for b in buttons] == ["▸Cancel", "Reset"]
        assert buttons[0].has_class("-highlight")
        assert buttons[0].has_class("-focus")
        assert buttons[1].has_class("-destructive")
        # The buttons say what Enter and Escape do, so an alert has no help line.
        assert not screen.query("#choice-dialog-help")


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
        await pilot.click("RowButton.-plain")
        await pilot.pause()
    assert chosen == ["discard"]


class _RowHost(ButtonActions, ModalScreen[str | None]):
    """A dialog whose buttons run its actions, as forms and pickers do."""

    def __init__(self) -> None:
        super().__init__()
        self.row = ButtonRow(
            (
                DialogButton("Cancel", "cancel", "cancel"),
                DialogButton("Later", "later"),
                DialogButton("Save", "save", "default"),
            )
        )

    def compose(self) -> ComposeResult:
        yield self.row

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_later(self) -> None:
        self.dismiss("later")

    def action_save(self) -> None:
        self.dismiss("save")


async def _press_in_row(
    *steps: Callable[[_RowHost, Pilot[None]], Awaitable[object]],
) -> list[str | None]:
    app = TauTuiApp(FakeSession())
    chosen: list[str | None] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        host = _RowHost()
        app.push_screen(host, chosen.append)
        await pilot.pause()
        for step in steps:
            await step(host, pilot)
            await pilot.pause()
    return chosen


@pytest.mark.anyio
async def test_a_row_starts_on_its_default_button() -> None:
    async def check(host: _RowHost, pilot: Pilot[None]) -> None:
        assert host.row.highlighted.value == "save"
        widgets = list(host.query(RowButton))
        assert [w.has_class("-highlight") for w in widgets] == [False, False, True]

    assert await _press_in_row(check) == []


@pytest.mark.anyio
async def test_the_default_highlight_follows_the_focus_along_the_row() -> None:
    async def move(host: _RowHost, pilot: Pilot[None]) -> None:
        host.row.focus()
        await pilot.pause()
        await pilot.press("left")
        await pilot.pause()
        widgets = list(host.query(RowButton))
        # One button is drawn as the default: the marked one Enter presses.
        assert [w.has_class("-highlight") for w in widgets] == [False, True, False]
        assert str(widgets[1].render()).startswith("▸")

        host.row.blur()
        await pilot.pause()
        assert [w.has_class("-highlight") for w in widgets] == [False, False, True]

    assert await _press_in_row(move) == []


class _ItemHost(ButtonActions, ModalScreen[str | None]):
    """A dialog with a command on its item as well as its own buttons."""

    def __init__(self) -> None:
        super().__init__()
        self.item = item_buttons(DialogButton("Edit…", "edit"), id="item")
        self.row = ButtonRow(
            (
                DialogButton("Cancel", "cancel", "cancel"),
                DialogButton("Insert", "insert", "default"),
            )
        )

    def compose(self) -> ComposeResult:
        yield Input(id="field")  # where the focus starts, as in a picker's search
        yield self.item
        yield self.row

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_edit(self) -> None:
        self.dismiss("edit")

    def action_insert(self) -> None:
        self.dismiss("insert")


@pytest.mark.anyio
async def test_a_dialog_draws_one_default_as_the_focus_reaches_an_items_command() -> None:
    app = TauTuiApp(FakeSession())
    chosen: list[str | None] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        host = _ItemHost()
        app.push_screen(host, chosen.append)
        await pilot.pause()

        def highlights() -> list[bool]:
            return [w.has_class("-highlight") for w in host.query(RowButton)]

        assert highlights() == [False, False, True]  # an item's row has no default
        host.item.focus()
        await pilot.pause()
        assert highlights() == [True, False, False]  # Edit… alone, as Enter presses it
        host.item.blur()
        await pilot.pause()
        assert highlights() == [False, False, True]
        host.item.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
    assert chosen == ["edit"]


def test_an_items_commands_are_plain_buttons() -> None:
    with pytest.raises(ValueError, match="plain"):
        item_buttons(DialogButton("Go", "go", "default"), id="item")


@pytest.mark.anyio
async def test_clicking_a_row_button_runs_its_action() -> None:
    async def click(host: _RowHost, pilot: Pilot[None]) -> None:
        await pilot.click("RowButton.-plain")

    assert await _press_in_row(click) == ["later"]


@pytest.mark.anyio
async def test_a_dimmed_button_cannot_be_pressed() -> None:
    async def dim(host: _RowHost, pilot: Pilot[None]) -> None:
        host.row.set_dimmed("save")
        assert host.query(RowButton)[2].has_class("-dimmed")
        assert host.row.press() is False
        await pilot.click("RowButton.-default")

    async def undim(host: _RowHost, pilot: Pilot[None]) -> None:
        assert host.is_attached
        host.row.set_dimmed("save", False)
        assert host.row.press_value("save") is True

    assert await _press_in_row(dim, undim) == ["save"]


@pytest.mark.anyio
async def test_the_highlight_passes_over_a_dimmed_button() -> None:
    async def move(host: _RowHost, pilot: Pilot[None]) -> None:
        host.row.set_dimmed("later")
        host.row.move(-1)
        assert host.row.highlighted.value == "cancel"
        host.row.move(1)
        assert host.row.highlighted.value == "save"
        host.row.set_dimmed("cancel")
        host.row.move(1)
        assert host.row.highlighted.value == "save"

    assert await _press_in_row(move) == []


@pytest.mark.anyio
async def test_a_second_queued_press_does_not_close_the_screen_beneath() -> None:
    app = TauTuiApp(FakeSession())
    chosen: list[str | None] = []
    async with app.run_test() as pilot:
        host = _RowHost()
        app.push_screen(host)
        await pilot.pause()
        alert = ChoiceDialog("Reset?", "", confirm_buttons("Reset"))
        app.push_screen(alert, chosen.append)
        await pilot.pause()
        alert.row.press()
        alert.row.press()
        await pilot.pause()
        assert chosen == [CONFIRM]
        assert app.screen is host


def test_a_row_refuses_no_buttons_or_shared_values() -> None:
    with pytest.raises(ValueError, match="at least one"):
        ButtonRow(())
    with pytest.raises(ValueError, match="its own value"):
        ButtonRow((DialogButton("A", "x"), DialogButton("B", "x")))


def _escape_descriptions() -> list[tuple[str, str]]:
    """Every Escape binding declared in the TUI, as (class, description)."""
    found: list[tuple[str, str]] = []
    for info in pkgutil.walk_packages(tui.__path__, f"{tui.__name__}."):
        module = importlib.import_module(info.name)
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__ or not issubclass(cls, DOMNode):
                continue
            for entry in cls.__dict__.get("BINDINGS", ()):
                binding = entry if isinstance(entry, Binding) else Binding(*entry)
                keys = {key.strip() for key in binding.key.split(",")}
                if "escape" in keys:
                    found.append((name, binding.description))
    return found


def test_every_escape_binding_says_cancel_close_or_back() -> None:
    found = _escape_descriptions()
    assert len(found) > 20
    wrong = [(name, text) for name, text in found if text not in {"Cancel", "Close", "Back"}]
    assert wrong == []
    # The template picker borrows the session picker's input, but cancels.
    assert ("PromptTemplateSearchInput", "Cancel") in found


#: A key as help lines name it, old spelling or new.
_KEY = r"(Enter|Esc|Escape|Tab|Space|Ctrl\+\w+|Alt\+\w+|F\d+|Left|Right|Up|Down|[←→↑↓])"
#: Text in the old ``Enter selects - Escape cancels`` format: a key on either
#: side of a `` - `` joiner.
_OLD_HELP = re.compile(rf"\b{_KEY}\b[^\n]* - | - [^\n]*\b{_KEY}\b")
#: Escape spelled out where a help line would write Esc.
_SPELLED_ESCAPE = re.compile(r"\bEscape\b(?! to )")
#: Statics with these ids hold an instruction, not key help.
_INSTRUCTION_IDS = frozenset(
    {
        "custom-provider-help",
        "local-backend-picker-help",
        "local-search-results-help",
        "login-help",
        "provider-probe-help",
    }
)


def _tui_modules() -> list[tuple[str, ast.Module]]:
    root = Path(tui.__file__).parent
    return [
        (str(path.relative_to(root)), ast.parse(path.read_text(encoding="utf-8")))
        for path in sorted(root.rglob("*.py"))
    ]


def _docstrings(tree: ast.Module) -> set[int]:
    """The ids of the docstring constants in a module, which are not UI text."""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                found.add(id(body[0].value))
    return found


def _calls(tree: ast.Module, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (getattr(node.func, "id", None) == name or getattr(node.func, "attr", None) == name)
    ]


def test_no_tui_string_uses_the_old_help_line_format() -> None:
    """No string in the TUI joins keys with `` - `` or writes Escape for Esc."""
    offenders: list[str] = []
    for name, tree in _tui_modules():
        docstrings = _docstrings(tree)
        for node in ast.walk(tree):
            # The joiner alone between two placeholders, as in an old
            # ``f"{help_text} - {escape}"``.
            if isinstance(node, ast.JoinedStr) and any(
                isinstance(part, ast.Constant) and part.value == " - " for part in node.values
            ):
                offenders.append(f"{name}:{node.lineno}: f-string joined with ' - '")
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and (_OLD_HELP.search(node.value) or _SPELLED_ESCAPE.search(node.value))
            ):
                offenders.append(f"{name}:{node.lineno}: {node.value!r}")
    assert offenders == []


def test_every_help_static_is_built_by_key_help() -> None:
    """A help or footer Static starts empty, or takes its text from code, never a literal."""
    offenders: list[str] = []
    for name, tree in _tui_modules():
        for call in _calls(tree, "Static"):
            ids = [kw.value for kw in call.keywords if kw.arg == "id"]
            if not ids or not isinstance(ids[0], ast.Constant):
                continue
            widget_id = str(ids[0].value)
            if not widget_id.endswith(("-help", "-footer")) or widget_id in _INSTRUCTION_IDS:
                continue
            text = call.args[0] if call.args else None
            literal = isinstance(text, ast.Constant | ast.JoinedStr)
            if literal and not (isinstance(text, ast.Constant) and text.value == ""):
                offenders.append(f"{name}:{call.lineno}: {widget_id}")
    assert offenders == []


def test_every_key_help_call_puts_esc_last() -> None:
    offenders: list[str] = []
    for name, tree in _tui_modules():
        for call in _calls(tree, "key_help"):
            keys = [
                arg.elts[0].value
                for arg in call.args
                if isinstance(arg, ast.Tuple) and isinstance(arg.elts[0], ast.Constant)
            ]
            if "Esc" in keys[:-1]:
                offenders.append(f"{name}:{call.lineno}: {keys}")
    assert offenders == []
