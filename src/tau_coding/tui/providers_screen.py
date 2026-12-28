"""The providers screen: every provider the session's home knows, to edit and probe.

`ProvidersScreen` lists the providers, custom ones first, with the highlighted
one's settings beside the list. Enter edits it in `ProviderEditScreen`; `p`
asks a custom server what it serves and shows the answer in
`ProviderProbeScreen`, where the models to add are ticked; `a` adds an API
endpoint with the form the settings already have. The screen asks the
session's client, never the home itself, so `tau attach` edits the served
session's providers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import ClassVar, Protocol

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import Key, ScreenResume
from textual.screen import ModalScreen
from textual.visual import visualize
from textual.widgets import Input, Label, ListItem, ListView, Select, SelectionList, Static

from tau_coding.provider_admin import (
    ProviderEdit,
    ProviderInfo,
    ProviderProbe,
    ServedModel,
    provider_edit_problem,
)
from tau_coding.tui.config import TuiTheme
from tau_coding.tui.dialogs import (
    CANCEL,
    ButtonActions,
    ButtonRow,
    DialogButton,
    FitsTerminal,
    key_help,
)

BindingEntry = Binding | tuple[str, str] | tuple[str, str, str]

#: How many of a provider's models the pane names before it counts the rest.
_MODELS_SHOWN = 8


class ProviderCalls(Protocol):
    """The calls of a `SessionClient` the providers screen makes."""

    async def list_providers(self) -> Sequence[ProviderInfo]: ...

    async def save_provider_edit(self, edit: ProviderEdit) -> None: ...

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe: ...

    async def add_provider_models(
        self, provider_name: str, served: Sequence[ServedModel]
    ) -> None: ...


class ProvidersScreen(FitsTerminal, ButtonActions, ModalScreen[None]):
    """List the providers; edit, probe or add one.

    A save is made in a worker as the edit or probe dialog closes, and what
    goes wrong is said on the screen's status line. The list is read again
    whenever the screen is shown, so a provider added from it appears. While
    a probe is under way the provider is not edited, and a probe that ends
    after the screen was closed or covered opens nothing.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#providers-list": 14, "#providers-detail": 12}
    FIT_LEAST: ClassVar[int] = 1

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Close"),
        Binding("enter", "edit", "Edit", show=False),
        Binding("p", "probe", "Probe", show=False),
        Binding("a", "add", "Add", show=False),
    ]

    def __init__(
        self,
        client: ProviderCalls,
        *,
        theme: TuiTheme,
        add_provider: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.client = client
        self.theme = theme
        self.add_provider = add_provider
        self.providers: tuple[ProviderInfo, ...] = ()
        self.loaded = False
        #: Set while a probe is under way, to say so in the pane.
        self.probing: str | None = None

    def compose(self) -> ComposeResult:
        buttons = [DialogButton("Close", CANCEL, "cancel")]
        if self.add_provider is not None:
            buttons.append(DialogButton("Add endpoint", "add"))
        buttons += [DialogButton("Probe models", "probe"), DialogButton("Edit", "edit", "default")]
        with Vertical(id="providers-screen"):
            yield Static("Providers", id="providers-title")
            yield ListView(id="providers-list")
            yield Static("Reading the providers…", id="providers-detail", markup=False)
            yield Static("", id="providers-status", markup=False)
            yield ButtonRow(tuple(buttons), id="providers-buttons")
            keys = [("Enter", "edits"), ("p", "probes a custom server")]
            if self.add_provider is not None:
                keys.append(("a", "adds an endpoint"))
            yield Static(key_help(*keys), id="providers-footer")

    def on_mount(self) -> None:
        self.query_one("#providers-list", ListView).focus()
        self._show_buttons()

    def on_screen_resume(self, event: ScreenResume) -> None:
        # Shown first, or again over a dialog it opened: read what is there now.
        self.run_worker(self.reload(), group="providers-load", exclusive=True)

    async def reload(self) -> None:
        """Read the providers again, keeping the highlighted one."""
        try:
            providers = tuple(await self.client.list_providers())
        except Exception as exc:  # noqa: BLE001 - a dialog says what went wrong
            self._detail(Text(f"Could not read the providers: {exc}"))
            return
        highlighted = self.highlighted
        self.providers = providers
        self.loaded = True
        names = [info.name for info in providers]
        index = names.index(highlighted.name) if highlighted and highlighted.name in names else 0
        with suppress(NoMatches):
            listing = self.query_one("#providers-list", ListView)
            await listing.clear()
            await listing.extend(ListItem(Label(self._row(info))) for info in providers)
            listing.index = index if providers else None
        self._show_highlighted()
        self.call_after_refresh(self._fit_heights)

    def _fit_heights(self) -> None:
        self._reserve_detail()
        super()._fit_heights()

    def _reserve_detail(self) -> None:
        """Give the pane the rows its longest provider needs, whichever it shows.

        With a height of its own for each provider, the pane would resize the
        dialog, and so move the list, at every step through it.
        """
        with suppress(NoMatches):
            detail = self.query_one("#providers-detail", Static)
            width = detail.content_size.width
            if not self.providers or not width:
                detail.styles.height = "auto"
                return
            detail.styles.height = min(
                self.FIT_HEIGHTS["#providers-detail"],
                max(
                    visualize(
                        # A probe adds a line to what a server's pane says.
                        detail,
                        self._describe(info, probing=info.probeable),
                        markup=False,
                    ).get_height(detail.styles.get_rules(), width)
                    for info in self.providers
                ),
            )

    @property
    def highlighted(self) -> ProviderInfo | None:
        """The provider the list highlights, or None with no providers."""
        with suppress(NoMatches):
            index = self.query_one("#providers-list", ListView).index
            if index is not None and 0 <= index < len(self.providers):
                return self.providers[index]
        return None

    # -- showing -------------------------------------------------------------

    def _row(self, info: ProviderInfo) -> Text:
        muted = self.theme.muted_text
        text = Text(info.display_name)
        notes = []
        if info.display_name != info.name:
            notes.append(info.name)
        if info.custom:
            notes.append("custom")
        notes.append(f"{len(info.models)} model{'' if len(info.models) == 1 else 's'}")
        if info.has_key:
            notes.append("key")
        text.append("  " + " · ".join(notes), style=muted)
        return text

    def _describe(self, info: ProviderInfo, *, probing: bool) -> Text:
        muted = self.theme.muted_text
        text = Text()
        text.append(info.display_name, style="bold")
        kind = f"{info.kind} · custom" if info.custom else info.kind
        text.append(f"  {info.name} · {kind}\n", style=muted)

        def line(label: str, value: str) -> None:
            text.append(f"{label:<10}", style=muted)
            text.append(f"{value}\n")

        if info.base_url:
            line("URL", info.base_url)
        if info.has_key:
            line("Key", "set")
        elif info.api_key_env:
            line("Key", f"none: save one, or set {info.api_key_env}")
        else:
            line("Key", "none")
        line("Default", info.default_model or "none")
        shown = ", ".join(info.models[:_MODELS_SHOWN])
        more = len(info.models) - _MODELS_SHOWN
        line("Models", shown + (f" and {more} more" if more > 0 else ""))
        if probing:
            text.append(f"Asking {info.name} what it serves…", style=muted)
        elif not info.probeable:
            text.append("Its models come from the catalog.", style=muted)
        return text

    def _detail(self, text: Text) -> None:
        with suppress(NoMatches):
            self.query_one("#providers-detail", Static).update(text)

    def _show_highlighted(self) -> None:
        info = self.highlighted
        if info is not None:
            self._detail(self._describe(info, probing=self.probing == info.name))
        elif self.loaded:
            self._detail(Text("No providers."))
        self._show_buttons()

    def _status(self, text: str) -> None:
        """Say what went wrong on the status line; empty text clears it."""
        with suppress(NoMatches):
            self.query_one("#providers-status", Static).update(text)

    def _show_buttons(self) -> None:
        info = self.highlighted
        try:
            row = self.query_one(ButtonRow)
        except NoMatches:
            # Closed while a worker ran: there is nothing to show.
            return
        row.set_dimmed("edit", info is None or self.probing is not None)
        row.set_dimmed("probe", info is None or not info.probeable or self.probing is not None)

    @on(ListView.Highlighted, "#providers-list")
    def _highlighted(self, event: ListView.Highlighted) -> None:
        event.stop()
        self._show_highlighted()

    @on(ListView.Selected, "#providers-list")
    def _selected(self, event: ListView.Selected) -> None:
        event.stop()
        self.action_edit()

    def on_key(self, event: Key) -> None:
        # The list takes Enter itself, as a selection; the rest are the screen's.
        if event.key in ("up", "down") and not self.query_one(ButtonRow).has_focus:
            listing = self.query_one("#providers-list", ListView)
            if not listing.has_focus:
                event.stop()
                listing.focus()
                getattr(listing, f"action_cursor_{event.key}")()

    # -- actions -------------------------------------------------------------

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_add(self) -> None:
        if self.add_provider is not None:
            self.add_provider()

    def action_edit(self) -> None:
        info = self.highlighted
        if info is None:
            return
        if self.probing is not None:
            self.notify(f"Wait for the probe of {self.probing} to end.", severity="warning")
            return

        def save(edit: ProviderEdit | None) -> None:
            if edit is not None:
                self.run_worker(self._save(info, edit), group="providers-save")

        self.app.push_screen(ProviderEditScreen(info, theme=self.theme), callback=save)

    async def _save(self, info: ProviderInfo, edit: ProviderEdit) -> None:
        self._status("")
        try:
            await self.client.save_provider_edit(edit)
        except Exception as exc:  # noqa: BLE001 - the screen says what went wrong
            self._status(f"Could not save {info.name}: {exc}")
            return
        self.notify(f"Saved {info.name}.")
        await self.reload()

    def action_probe(self) -> None:
        info = self.highlighted
        if info is None or self.probing is not None:
            return
        if not info.probeable:
            self.notify(
                f"{info.display_name}'s models come from the catalog: only a custom "
                "OpenAI-compatible server is probed.",
                severity="warning",
            )
            return
        self.run_worker(self._probe(info), group="providers-probe", exclusive=True)

    async def _probe(self, info: ProviderInfo) -> None:
        self.probing = info.name
        self._status("")
        self._show_highlighted()
        try:
            probe = await self.client.probe_provider_models(info.name)
        except Exception as exc:  # noqa: BLE001 - the screen says what went wrong
            self._status(f"Could not probe {info.name}: {exc}")
            return
        finally:
            self.probing = None
            self._show_highlighted()
        if not self.is_attached or self.app.screen is not self:
            # Closed, or covered by another dialog, while the server answered.
            return

        def add(served: tuple[ServedModel, ...] | None) -> None:
            if served is not None:
                self.run_worker(self._add(info, probe, served), group="providers-save")

        self.app.push_screen(ProviderProbeScreen(probe, theme=self.theme), callback=add)

    async def _add(
        self, info: ProviderInfo, probe: ProviderProbe, served: tuple[ServedModel, ...]
    ) -> None:
        try:
            await self.client.add_provider_models(info.name, served)
        except Exception as exc:  # noqa: BLE001 - the screen says what went wrong
            self._status(f"Could not save {info.name}'s models: {exc}")
            return
        added = sum(1 for item in served if item.model in probe.new)
        self.notify(
            f"Added {added} model{'' if added == 1 else 's'} to {info.name}."
            if added
            else f"Saved the windows {info.name} reports."
        )
        await self.reload()


class ProviderEditScreen(FitsTerminal, ButtonActions, ModalScreen[ProviderEdit | None]):
    """Edit one provider: all of a custom one, a built-in one's default and key.

    Enter saves from a text field; Tab moves to the next field. What
    `provider_edit_problem` finds is named below the fields, and the
    dialog stays open.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#provider-edit-fields": 16}
    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "save", "Save", show=False),
    ]

    def __init__(self, info: ProviderInfo, *, theme: TuiTheme) -> None:
        super().__init__()
        self.info = info
        self.theme = theme

    def compose(self) -> ComposeResult:
        info = self.info
        with Vertical(id="provider-edit-screen"):
            yield Static(f"Edit {info.display_name}", id="provider-edit-title", markup=False)
            with VerticalScroll(id="provider-edit-fields", can_focus=False):
                if info.custom:
                    yield Label("Name")
                    yield Input(info.display_name, id="provider-edit-display-name")
                    yield Label("Base URL")
                    yield Input(info.base_url, id="provider-edit-base-url")
                    yield Label("Key variable")
                    yield Input(info.api_key_env, id="provider-edit-api-key-env")
                yield Label("Default model")
                yield Select(
                    [(model, model) for model in info.models],
                    value=info.default_model if info.default_model in info.models else Select.BLANK,
                    allow_blank=False,
                    id="provider-edit-default-model",
                )
                if info.takes_key:
                    yield Label("API key")
                    yield Input(
                        placeholder=(
                            "Leave empty to keep the key" if info.has_key else "Paste API key"
                        ),
                        password=True,
                        id="provider-edit-api-key",
                    )
            yield Static("", id="provider-edit-problem", markup=False)
            yield ButtonRow(
                (DialogButton("Cancel", CANCEL, "cancel"), DialogButton("Save", "save", "default")),
                id="provider-edit-buttons",
            )
            yield Static(
                key_help(("Tab", "moves to the next field"), ("Ctrl+S", "saves")),
                id="provider-edit-footer",
            )

    def on_mount(self) -> None:
        first = "display-name" if self.info.custom else "default-model"
        self.query_one(f"#provider-edit-{first}").focus()

    def _value(self, name: str, default: str = "") -> str:
        with suppress(NoMatches):
            return self.query_one(f"#provider-edit-{name}", Input).value
        return default

    @property
    def edit(self) -> ProviderEdit:
        """What the fields say."""
        info = self.info
        chosen = self.query_one("#provider-edit-default-model", Select).value
        return ProviderEdit(
            name=info.name,
            display_name=self._value("display-name", info.display_name),
            base_url=self._value("base-url", info.base_url),
            api_key_env=self._value("api-key-env", info.api_key_env),
            default_model=chosen if isinstance(chosen, str) else "",
            api_key=self._value("api-key"),
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_save()

    def on_input_changed(self, event: Input.Changed) -> None:
        self.query_one("#provider-edit-problem", Static).update("")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        edit = self.edit
        problem = provider_edit_problem(edit, self.info)
        if problem is not None:
            self.query_one("#provider-edit-problem", Static).update(problem)
            return
        self.dismiss(edit)


class ProviderProbeScreen(FitsTerminal, ButtonActions, ModalScreen[tuple[ServedModel, ...] | None]):
    """Say what a server serves; tick the models it serves to add.

    Every new model starts ticked: untick one that is not for chat, such as
    an embedding model. The dialog closes with the models ticked and the
    listed ones the server serves, whose windows are saved with them.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#provider-probe-list": 14}
    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "save", "Save", show=False),
    ]

    def __init__(self, probe: ProviderProbe, *, theme: TuiTheme) -> None:
        super().__init__()
        self.probe = probe
        self.theme = theme

    def compose(self) -> ComposeResult:
        probe = self.probe
        windows = {item.model: item.window for item in probe.served}
        with Vertical(id="provider-probe-screen"):
            yield Static(f"Models of {probe.provider}", id="provider-probe-title", markup=False)
            yield Static(probe.summary(), id="provider-probe-summary", markup=False)
            if probe.new:
                yield Static(
                    "Untick a model that is not for chat, such as an embedding model.",
                    id="provider-probe-help",
                )
                yield SelectionList[str](
                    *[
                        (_served_label(model, windows.get(model)), model, True)
                        for model in probe.new
                    ],
                    id="provider-probe-list",
                )
                label = "Add"
            else:
                yield Static(
                    "Save keeps the context windows the server reports.", id="provider-probe-help"
                )
                label = "Save"
            yield ButtonRow(
                (DialogButton("Cancel", CANCEL, "cancel"), DialogButton(label, "save", "default")),
                id="provider-probe-buttons",
            )
            keys = [("Space", "ticks a model"), ("Ctrl+S", "adds")] if probe.new else []
            yield Static(key_help(*keys) if keys else "", id="provider-probe-footer")

    def on_mount(self) -> None:
        target = "#provider-probe-list" if self.probe.new else "#provider-probe-buttons"
        self.query_one(target).focus()

    @property
    def chosen(self) -> tuple[ServedModel, ...]:
        """The models ticked, and the listed ones served."""
        ticked: set[str] = set()
        with suppress(NoMatches):
            ticked = set(self.query_one("#provider-probe-list", SelectionList).selected)
        new = set(self.probe.new)
        return tuple(
            item for item in self.probe.served if item.model not in new or item.model in ticked
        )

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        self.dismiss(self.chosen)


def _served_label(model: str, window: int | None) -> str:
    return f"{model}  ({window:,} tokens)" if window else model


PROVIDERS_CSS = """
ProvidersScreen,
ProviderEditScreen,
ProviderProbeScreen {
    align: center middle;
}

#providers-screen,
#provider-edit-screen,
#provider-probe-screen {
    width: 90;
    max-width: 94%;
    height: auto;
    max-height: 90%;
    padding: 1 2;
    background: $tau-chrome-background;
    border: solid $tau-border;
}

#providers-title,
#provider-edit-title,
#provider-probe-title {
    height: auto;
    color: $tau-chrome-text;
    text-style: bold;
    margin-bottom: 1;
}

#providers-list,
#provider-probe-list,
#provider-edit-screen Input,
#provider-edit-screen Select {
    background: $tau-transcript-background;
    border: solid $tau-border;
}

#providers-list,
#provider-probe-list {
    height: auto;
    max-height: 14;
}

#providers-list:focus,
#provider-probe-list:focus {
    border: solid $tau-accent;
}

#providers-detail {
    height: auto;
    max-height: 12;
    margin-top: 1;
}

#providers-status {
    height: auto;
    color: $error;
}

#provider-edit-fields {
    height: auto;
}

#provider-edit-screen Label,
#provider-probe-help,
#providers-footer,
#provider-edit-footer,
#provider-probe-footer {
    color: $tau-muted-text;
}

#provider-probe-help {
    margin-top: 1;
}

#provider-edit-problem {
    height: auto;
    color: $error;
}
"""


__all__ = [
    "PROVIDERS_CSS",
    "ProviderCalls",
    "ProviderEditScreen",
    "ProviderProbeScreen",
    "ProvidersScreen",
]
