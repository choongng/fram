"""Generic Textual host screens for local backends.

This module intentionally knows only the local-backend contracts. Protocol
names and provider-specific management concepts stay in backend extensions.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from typing import ClassVar, Literal, cast

from rich.console import Console, ConsoleOptions, RenderResult
from rich.style import StyleType
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import DescendantFocus, Key
from textual.renderables.bar import Bar as BarRenderable
from textual.screen import ModalScreen
from textual.widgets import Input, Label, ListItem, ListView, ProgressBar, Select, Static

from tau_coding.branding import BRANDING
from tau_coding.local_backends import (
    LocalAction,
    LocalBackendRegistry,
    LocalBackendStatus,
    LocalConfigureSpec,
    LocalConfigValues,
    LocalConfirmationChoice,
    LocalConfirmationRequest,
    LocalModel,
    LocalOperationResult,
    LocalProgress,
    LocalSearchResult,
    ProgressCallback,
)
from tau_coding.tui.config import TuiTheme
from tau_coding.tui.dialogs import (
    CANCEL,
    CONFIRM,
    ButtonActions,
    ButtonRole,
    ButtonRow,
    ChoiceDialog,
    DialogButton,
    FitsTerminal,
    confirm_buttons,
    fits_alert,
    key_help,
)

LocalUseCallback = Callable[[str, str], Awaitable[None] | None]
LocalNotifyCallback = Callable[[str, str], None]
LocalIdleCallback = Callable[[], bool]

#: The cancel button of a picker or form; Escape presses it.
_CANCEL_BUTTON = DialogButton("Cancel", CANCEL, "cancel")


class _BlockProgressRenderable(BarRenderable):
    """Render determinate progress as solid blocks over a thin track."""

    def __init__(
        self,
        highlight_range: tuple[float, float] = (0, 0),
        highlight_style: StyleType = "default",
        background_style: StyleType = "default",
        **_: object,
    ) -> None:
        self.highlight_range = highlight_range
        self.highlight_style = highlight_style
        self.background_style = background_style

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        del console
        width = options.max_width
        start, end = self.highlight_range
        bar = Text(end="")
        for cell in range(width):
            highlighted = cell + 0.5 >= start and cell + 0.5 < end
            bar.append(
                "█" if highlighted else "─",
                style=self.highlight_style if highlighted else self.background_style,
            )
        yield bar


class _LocalDownloadProgressBar(ProgressBar):
    BAR_RENDERABLE = _BlockProgressRenderable


class LocalBackendPickerScreen(FitsTerminal, ButtonActions, ModalScreen[str | None]):
    """Explicitly confirm a backend choice, including when there is one."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#local-backend-list": 16,
    }
    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("enter", "confirm", "Select", show=False),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
    ]

    def __init__(self, registry: LocalBackendRegistry, *, theme: TuiTheme) -> None:
        super().__init__()
        self.registry = registry
        self.theme = theme
        self.views = registry.effective_backends()
        recommended = next((view for view in self.views if view.recommended), None)
        self.selected = (
            recommended.backend.id
            if recommended is not None
            else self.views[0].backend.id
            if self.views
            else None
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="local-backend-picker"):
            yield Static("Local backends", id="local-backend-picker-title")
            if not self.views:
                yield Static("No local backends are available.", id="local-backend-empty")
            else:
                yield Static(
                    "Choose a backend. The recommended choice is marked.",
                    id="local-backend-picker-help",
                )
                yield ListView(
                    *[ListItem(Label(self._label(view), markup=False)) for view in self.views],
                    id="local-backend-list",
                )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Open", "select_cursor", "default")),
                id="local-backend-picker-buttons",
            )

    def on_mount(self) -> None:
        self.query_one(ButtonRow).set_dimmed("select_cursor", not self.views)
        if self.views:
            backend_list = self.query_one("#local-backend-list", ListView)
            backend_list.index = self._selected_index()
            backend_list.focus()

    def on_key(self, event: Key) -> None:
        if event.key == "up":
            event.stop()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            self.action_cursor_down()
        elif event.key == "enter":
            event.stop()
            self.query_one(ButtonRow).press_value("select_cursor")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        event.stop()
        self.selected = self.views[event.index].backend.id
        self.dismiss(self.selected)

    def action_cursor_up(self) -> None:
        self.query_one("#local-backend-list", ListView).action_cursor_up()
        self._sync_selected()

    def action_cursor_down(self) -> None:
        self.query_one("#local-backend-list", ListView).action_cursor_down()
        self._sync_selected()

    def action_select_cursor(self) -> None:
        if self.views:
            self.query_one("#local-backend-list", ListView).action_select_cursor()

    def action_confirm(self) -> None:
        self.action_select_cursor()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _sync_selected(self) -> None:
        if not self.views:
            self.selected = None
            return
        index = self.query_one("#local-backend-list", ListView).index
        if index is not None and 0 <= index < len(self.views):
            self.selected = self.views[index].backend.id

    def _selected_index(self) -> int:
        if self.selected is None:
            return 0
        return next(
            (index for index, view in enumerate(self.views) if view.backend.id == self.selected),
            0,
        )

    @staticmethod
    def _label(view) -> str:  # type: ignore[no-untyped-def]
        marker = " — Recommended" if view.recommended else ""
        effective = "" if view.use_available else " — unavailable"
        return f"{view.backend.display_name}{marker}{effective}"


#: What the default button says on each action row: the action's name.
#: What Enter does on each row of the actions list, for the help line.
_ACTION_VERBS: Mapping[str, str] = {
    "search_models": "searches for models",
    "download_model": "downloads a model",
    "configure": "configures the server",
    "refresh": "refreshes",
    "doctor": "runs Doctor",
    "reset": "resets the server",
    "add_server": "adds a server",
    "remove_server": "removes the server",
    "cancel_download": "cancels the download",
}

#: Model states whose row opens a choice of using or unloading the model.
_OPEN_MODEL_STATES = frozenset({"loaded", "sleeping", "available", None})


class LocalBackendScreen(FitsTerminal, ButtonActions, ModalScreen[None]):
    """Generic local-backend action screen.

    Enter, or the default button, runs the highlighted row: it opens a
    loaded model's choices, loads one that is not, or runs an action. The
    button is named after what it does and dimmed where the row can do
    nothing. Tab moves from the models to the actions to the buttons.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#local-model-list": 10,
        "#local-action-menu": 10,
        "#local-backend-status": 6,
    }
    # The status scrolls, so on a short terminal the lists come first and it
    # keeps a line.
    FIT_LAST: ClassVar[frozenset[str]] = frozenset({"#local-backend-status"})
    FIT_LEAST_OF: ClassVar[Mapping[str, int]] = {"#local-backend-status": 1}
    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("escape", "cancel", "Close"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "activate", "Open", show=False, priority=True),
        Binding("tab", "toggle_section", "Next section", show=False),
        Binding("shift+tab", "toggle_section(-1)", "Previous section", show=False),
    ]

    def __init__(
        self,
        registry: LocalBackendRegistry,
        backend_id: str,
        *,
        theme: TuiTheme,
        on_use: LocalUseCallback | None = None,
        notify_callback: LocalNotifyCallback | None = None,
        is_idle: LocalIdleCallback | None = None,
    ) -> None:
        super().__init__()
        self.registry = registry
        self.backend_id = backend_id
        self.theme = theme
        self.on_use = on_use
        self._notify_callback = notify_callback or (lambda message, level: None)
        self._is_idle = is_idle or (lambda: True)
        self.status: LocalBackendStatus | None = None
        self._selected_model_id: str | None = None
        self._model_items: tuple[str, ...] = ()
        # The list the buttons act on: the focused one, or the last one focused
        # while the focus is on the buttons.
        self._models_section = True
        self._action_items: tuple[tuple[str, str], ...] = ()
        self._worker: asyncio.Task[None] | None = None
        self._active_action: LocalAction | None = None
        self._use_task: asyncio.Task[None] | None = None
        self._download_watch_task: asyncio.Task[None] | None = None
        self._progress_unsubscribe: Callable[[], None] | None = None
        self._progress_fraction: float | None = None
        self._closing = False

    def compose(self) -> ComposeResult:
        with Vertical(id="local-backend-screen"):
            yield Static(self._title(), id="local-backend-title", markup=False)
            yield Static("Looking for a local server…", id="local-backend-status")
            # Each list's heading is its border title, which saves the rows a
            # short terminal needs for the buttons.
            models = ListView(id="local-model-list")
            models.border_title = "Models"
            yield models
            actions = ListView(id="local-action-menu")
            actions.border_title = "Actions"
            yield actions
            yield Static("", id="local-backend-progress")
            progress_bar = _LocalDownloadProgressBar(
                total=1,
                show_percentage=False,
                show_eta=False,
                id="local-backend-progress-bar",
            )
            progress_bar.styles.width = "100%"
            yield progress_bar
            yield Static(key_help(("Tab", "moves to the next section")), id="local-backend-footer")
            # Each row is a command that Enter or a click runs, as in the
            # settings list, so the dialog's one button is Close.
            yield ButtonRow(
                (DialogButton("Close", CANCEL, "cancel"),),
                id="local-backend-buttons",
            )

    def _title(self) -> str:
        view = self.registry.effective(self.backend_id)
        name = f": {view.backend.display_name}" if view is not None else ""
        return f"Local backend{name}"

    async def _show_backend(self, backend_id: str) -> None:
        """Turn the screen to another backend, letting go of this one."""
        if self._progress_unsubscribe is not None:
            self._progress_unsubscribe()
            self._progress_unsubscribe = None
        if self._download_watch_task is not None:
            self._download_watch_task.cancel()
            self._download_watch_task = None
        self.backend_id = backend_id
        self.status = None
        self._selected_model_id = None
        self._progress_fraction = None
        self.query_one("#local-backend-title", Static).update(self._title())
        self.query_one("#local-backend-status", Static).update("")
        await self._render_sections(None)

    async def on_mount(self) -> None:
        await self._render_sections(None)
        self.query_one("#local-action-menu", ListView).focus()
        self.query_one("#local-backend-progress", Static).styles.display = "none"
        progress_bar = self.query_one("#local-backend-progress-bar", ProgressBar)
        progress_bar.styles.display = "none"
        progress_bar.query_one("#bar").styles.width = "1fr"
        # Reattach to a server-owned download before probing so refresh output
        # cannot hide its replayed byte progress.
        if self._attach_download_progress():
            self._download_watch_task = asyncio.create_task(self._watch_download_completion())
        # Opening a backend is an explicit user action, so probe its effective
        # saved/environment/default endpoint immediately. Backends still own
        # which endpoint that means; the generic host never scans. A detached
        # download observer keeps its progress visible during this refresh.
        self._start_operation("refresh")

    def on_unmount(self) -> None:
        """Stop host-owned tasks before Textual detaches this modal."""
        self._closing = True
        # A server-side download belongs to llama.cpp, not this modal. Closing
        # the UI only detaches from it; explicit cancellation remains available
        # from the Actions section after reopening /local.
        if self._active_action is not None and self._active_action != "download_model":
            self.registry.cancel(self.backend_id, self._active_action)
            if self._worker is not None and not self._worker.done():
                self._worker.cancel()
        if self._progress_unsubscribe is not None:
            self._progress_unsubscribe()
            self._progress_unsubscribe = None
        if self._download_watch_task is not None and not self._download_watch_task.done():
            self._download_watch_task.cancel()
        if self._use_task is not None and not self._use_task.done():
            self._use_task.cancel()

    def _attach_download_progress(self) -> bool:
        def progress(item: LocalProgress) -> None:
            self.call_after_refresh(self._render_observed_download_progress, item)

        self._progress_unsubscribe = self.registry.observe_progress(
            self.backend_id,
            "download_model",
            cast(ProgressCallback, progress),
        )
        return self._progress_unsubscribe is not None

    def _render_observed_download_progress(self, item: LocalProgress) -> None:
        # A replay queued during mount can run after the operation finishes.
        # Never let that stale callback restore downloading text over refreshed
        # available-model state.
        if self._progress_unsubscribe is not None and self.registry.operation_running(
            self.backend_id, "download_model"
        ):
            self._set_progress(item.message, fraction=item.fraction, show_bar=True)

    async def _watch_download_completion(self) -> None:
        try:
            while self.registry.operation_running(self.backend_id, "download_model"):
                await asyncio.sleep(0.25)
        except asyncio.CancelledError:
            return
        if self._progress_unsubscribe is not None:
            self._progress_unsubscribe()
            self._progress_unsubscribe = None
        if self._can_update_ui:
            worker = self._worker
            if worker is not None and not worker.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(worker)
            if self._can_update_ui:
                self._progress_fraction = None
                self._start_operation("refresh")

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        if event.widget.id in {"local-model-list", "local-action-menu"} or isinstance(
            event.widget, ButtonRow
        ):
            self._update_section_focus()

    def on_key(self, event: Key) -> None:
        if event.key == "up":
            event.stop()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            self.action_cursor_down()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "local-model-list":
            self._sync_selected_model()
        self._update_help()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        """Run a clicked row, as Enter runs the highlighted one."""
        event.stop()
        if self._on_top():
            self._activate_row(event.list_view)

    def _on_top(self) -> bool:
        """Whether this screen is in front, the one keys and clicks reach."""
        return self.is_attached and self.app.screen is self

    def action_activate(self) -> None:
        """Run the highlighted row of the focused list."""
        if self._on_top():
            self._activate_row(self._focused_list())

    def _activate_row(self, list_view: ListView) -> None:
        if self._row_verb(list_view) is None:
            return  # this row does nothing now
        index = list_view.index
        if list_view.id == "local-model-list":
            if index is not None and 0 <= index < len(self._model_items):
                self._selected_model_id = self._model_items[index]
                self._activate_selected_model()
        elif index is not None:
            self._activate_action(index)

    def _row_verb(self, list_view: ListView) -> str | None:
        """What Enter does on `list_view`'s highlighted row, or None if nothing."""
        index = list_view.index
        if list_view.id == "local-model-list":
            status = self.status
            if status is None or index is None or not 0 <= index < len(self._model_items):
                return None
            model_id = self._model_items[index]
            model = next((model for model in status.models if model.id == model_id), None)
            if model is None:
                return None
            if model.state in _OPEN_MODEL_STATES:
                return "opens the model"
            if model.state in {"loading", "downloading", "unknown"}:
                return None
            return "loads the model" if "load_model" in status.actions else None
        if index is None or not 0 <= index < len(self._action_items):
            return None
        return _ACTION_VERBS.get(self._action_items[index][0], "opens")

    def _update_help(self) -> None:
        """Name in the help line what Enter does on the highlighted row."""
        if not self.is_mounted:
            return
        verb = self._row_verb(self._focused_list())
        entries = [("Tab", "moves to the next section")]
        if verb is not None:
            entries.insert(0, ("Enter", verb))
        with suppress(NoMatches):
            self.query_one("#local-backend-footer", Static).update(key_help(*entries))

    def action_cursor_up(self) -> None:
        if not self._on_top():
            return
        models = self.query_one("#local-model-list", ListView)
        actions = self.query_one("#local-action-menu", ListView)
        if actions.has_focus and self._model_items and actions.index in {None, 0}:
            models.index = len(self._model_items) - 1
            models.focus()
            self._sync_selected_model()
            return
        self._focused_list().action_cursor_up()
        self._sync_selected_model()

    def action_cursor_down(self) -> None:
        if not self._on_top():
            return
        models = self.query_one("#local-model-list", ListView)
        actions = self.query_one("#local-action-menu", ListView)
        if models.has_focus and self._action_items and models.index == len(self._model_items) - 1:
            actions.index = 0
            actions.focus()
            return
        self._focused_list().action_cursor_down()
        self._sync_selected_model()

    def action_toggle_section(self, step: int = 1) -> None:
        """Move to the next section, or the previous for a negative `step`."""
        if not self._on_top():
            return
        if step > 0:
            self.focus_next()
        else:
            self.focus_previous()
        self._update_section_focus()

    def _update_section_focus(self) -> None:
        models = self.query_one("#local-model-list", ListView)
        actions = self.query_one("#local-action-menu", ListView)
        models_focused = models.has_focus
        actions_focused = actions.has_focus
        models.set_class(not models_focused, "local-section-inactive")
        actions.set_class(not actions_focused, "local-section-inactive")
        models.border_title = "Models — focused" if models_focused else "Models"
        actions.border_title = "Actions — focused" if actions_focused else "Actions"
        self._update_help()

    def _focused_list(self) -> ListView:
        models = self.query_one("#local-model-list", ListView)
        actions = self.query_one("#local-action-menu", ListView)
        if models.has_focus or actions.has_focus:
            self._models_section = models.has_focus
        return models if self._models_section else actions

    def _activate_action(self, index: int) -> None:
        if not 0 <= index < len(self._action_items):
            return
        token = self._action_items[index][0]
        if token == "configure":
            self._open_configure()
        elif token == "refresh":
            self._start_operation("refresh")
        elif token == "doctor":
            self._start_operation("doctor")
        elif token == "reset":
            self._confirm_reset()
        elif token == "add_server":
            self._open_add_server()
        elif token == "remove_server":
            self._confirm_remove_server()
        elif token in {"download_model", "search_models"}:
            self._open_model_action(cast(LocalAction, token))
        elif token == "cancel_download":
            self._confirm_cancel_download()

    def action_cancel(self) -> None:
        """Close the screen; a download carries on without it."""
        if not self._on_top():
            return
        # on_unmount owns cancellation; let Textual begin the screen pop first.
        self.dismiss(None)

    def _stop_refresh(self) -> None:
        """Stop a probe, so that nobody waits for one that cannot answer."""
        if self._active_action == "refresh" and self._worker is not None:
            self.registry.cancel(self.backend_id, "refresh")
            self._worker.cancel()

    def _open_add_server(self) -> None:
        view = self.registry.effective(self.backend_id)
        if view is None or view.backend.add_server_spec is None:
            self._show_message("This backend is no longer available.", "error")
            return
        self._stop_refresh()
        self.app.push_screen(
            LocalConfigureScreen(
                view.backend.add_server_spec, theme=self.theme, title="Add another server"
            ),
            callback=self._handle_add_server,
        )

    def _handle_add_server(self, values: LocalConfigValues | None) -> None:
        if values is not None:
            self._start_operation("add_server", values=values)

    def _confirm_remove_server(self) -> None:
        view = self.registry.effective(self.backend_id)
        if view is None:
            self._show_message("This backend is no longer available.", "error")
            return
        self._stop_refresh()
        self.app.push_screen(
            ChoiceDialog(
                f"Remove {view.backend.display_name}?",
                "Its saved address and stored API key are deleted, and its models "
                "leave the model list. The server itself is not touched.",
                confirm_buttons("Remove", destructive=True),
            ),
            callback=self._handle_remove_confirmation,
        )

    def _handle_remove_confirmation(self, choice: str | None) -> None:
        if choice == CONFIRM:
            self._start_operation("remove_server")

    def _open_configure(self) -> None:
        # Do not make users wait for an unavailable default probe before they
        # can enter a custom endpoint.
        if self._worker is not None and not self._worker.done():
            self.registry.cancel(self.backend_id, "refresh")
            self._worker.cancel()
        view = self.registry.effective(self.backend_id)
        if view is None:
            self._show_message("This backend is no longer available.", "error")
            return
        try:
            spec = view.backend.read_configure_spec()
        except Exception:  # noqa: BLE001 - a backend must not crash the host
            self._show_message("Could not read the backend configuration.", "error")
            return
        self.app.push_screen(
            LocalConfigureScreen(spec, theme=self.theme),
            callback=self._handle_configuration,
        )

    def _handle_configuration(self, values: LocalConfigValues | None) -> None:
        if values is None:
            return
        self._start_operation("configure", values=values)

    def _confirm_reset(self) -> None:
        if not self._is_idle():
            self._show_message(
                f"{BRANDING.product_name} must be idle before resetting local backend settings.",
                "warning",
            )
            return
        self.app.push_screen(
            ChoiceDialog(
                "Reset local backend?",
                "This backend's saved integration settings are removed. Stored "
                "credentials ask for a separate confirmation.",
                confirm_buttons("Reset", destructive=True),
            ),
            callback=self._handle_reset_confirmation,
        )

    def _handle_reset_confirmation(self, choice: str | None) -> None:
        if choice == CONFIRM:
            self._start_operation("reset")

    def _open_model_action(self, action: LocalAction) -> None:
        if not self._is_idle():
            self._show_message(
                f"{BRANDING.product_name} must be idle before changing local backend models.",
                "warning",
            )
            return
        labels = {
            "download_model": "Download model",
            "search_models": "Search Hugging Face models",
        }
        placeholders = {
            "download_model": "owner/repository[:quantization]",
            "search_models": "Hugging Face model ID or search query",
        }
        if action not in labels:
            self._show_message("Select a model from the model list first.", "warning")
            return
        self.app.push_screen(
            LocalModelActionScreen(
                labels[action],
                placeholder=placeholders[action],
                theme=self.theme,
            ),
            callback=lambda model_id: self._handle_model_action(action, model_id),
        )

    def _handle_model_action(self, action: LocalAction, model_id: str | None) -> None:
        if model_id is not None:
            self._start_operation(action, model_id=model_id)

    def _activate_selected_model(self) -> None:
        model = self._selected_model()
        if model is None or self.status is None:
            return
        if model.state in {"loaded", "sleeping", "available", None}:
            self._choose_loaded_model_action(model.id)
            return
        if model.state in {"loading", "downloading", "unknown"}:
            self._show_message(f"{model.id} is currently {model.state}.", "warning")
            return
        if "load_model" in self.status.actions:
            self._start_operation("load_model", model_id=model.id)
        else:
            self._show_message(f"{model.id} is not currently available to use.", "warning")

    def _selected_model(self) -> LocalModel | None:
        if self.status is None or self._selected_model_id is None:
            return None
        return next(
            (model for model in self.status.models if model.id == self._selected_model_id),
            None,
        )

    def _choose_loaded_model_action(self, model_id: str) -> None:
        request = LocalConfirmationRequest(
            f"Choose an action for {model_id!r}.",
            (
                LocalConfirmationChoice("use", "Use model", True),
                LocalConfirmationChoice("unload", "Unload model"),
                LocalConfirmationChoice("cancel", "Cancel"),
            ),
        )
        self.app.push_screen(
            confirmation_screen(request, theme=self.theme),
            callback=lambda choice: self._handle_loaded_model_action(model_id, choice),
        )

    def _handle_loaded_model_action(self, model_id: str, choice: str | None) -> None:
        if choice == "use":
            self._use_model(model_id)
        elif choice == "unload":
            self._start_operation("unload_model", model_id=model_id)

    def _sync_selected_model(self) -> None:
        models = self.query_one("#local-model-list", ListView)
        index = models.index
        if index is not None and 0 <= index < len(self._model_items):
            self._selected_model_id = self._model_items[index]

    def _start_operation(
        self,
        action: LocalAction,
        *,
        values: Mapping[str, str] | LocalConfigValues | None = None,
        model_id: str | None = None,
        confirmation: str | None = None,
    ) -> None:
        if not self._is_idle():
            self._show_message(
                f"{BRANDING.product_name} must be idle before changing local backend settings.",
                "warning",
            )
            return
        if self._worker is not None and not self._worker.done():
            self._show_message("An operation is already in progress.", "warning")
            return
        self._active_action = action
        self._worker = asyncio.create_task(
            self._run_operation(action, values, model_id, confirmation)
        )

    def _confirm_cancel_download(self) -> None:
        self.app.push_screen(
            ChoiceDialog(
                "Cancel the download?",
                "The server stops the active download. Data already transferred may be discarded.",
                (
                    DialogButton("Keep downloading", CANCEL, "cancel"),
                    DialogButton("Cancel download", CONFIRM, "destructive"),
                ),
            ),
            callback=self._cancel_download,
        )

    def _cancel_download(self, choice: str | None) -> None:
        if choice != CONFIRM:
            return
        if self.registry.cancel(self.backend_id, "download_model"):
            self._show_message("Download cancellation requested.", "warning")
        else:
            self._show_message("No active download was found.", "warning")

    async def _run_operation(
        self,
        action: LocalAction,
        values: Mapping[str, str] | LocalConfigValues | None,
        model_id: str | None,
        confirmation: str | None = None,
    ) -> None:
        self._active_action = action
        preserve_download_progress = action == "refresh" and self._progress_unsubscribe is not None
        if not preserve_download_progress:
            self._progress_fraction = None
            self._set_progress("Working…", show_bar=action == "download_model")
        if action == "download_model" and confirmation == "download":
            await self._render_sections(self.status)

        def progress(item: LocalProgress) -> None:
            if not preserve_download_progress:
                self._set_progress(
                    item.message,
                    fraction=item.fraction,
                    show_bar=action == "download_model",
                )

        try:
            if action == "configure":
                assert values is not None
                result = await self.registry.configure(
                    self.backend_id,
                    values,
                    progress=cast(ProgressCallback, progress),
                )
            elif action == "refresh":
                result = await self.registry.refresh(
                    self.backend_id,
                    progress=cast(ProgressCallback, progress),
                )
            elif action == "doctor":
                result = await self.registry.doctor(
                    self.backend_id,
                    progress=cast(ProgressCallback, progress),
                )
            elif action == "reset":
                result = await self.registry.reset(
                    self.backend_id,
                    progress=cast(ProgressCallback, progress),
                )
            elif action == "add_server":
                assert values is not None
                result = await self.registry.add_server(
                    self.backend_id,
                    values,
                    progress=cast(ProgressCallback, progress),
                )
            elif action == "remove_server":
                result = await self.registry.remove_server(
                    self.backend_id,
                    progress=cast(ProgressCallback, progress),
                )
            elif action in {"load_model", "unload_model", "download_model"}:
                assert model_id is not None
                manage_action = cast(
                    Literal["load_model", "unload_model", "download_model"], action
                )
                result = await self.registry.manage_model(
                    self.backend_id,
                    manage_action,
                    model_id,
                    progress=cast(ProgressCallback, progress),
                    confirmation=confirmation,
                )
            elif action == "search_models":
                assert model_id is not None
                result = await self.registry.search_models(
                    self.backend_id,
                    model_id,
                    progress=cast(ProgressCallback, progress),
                )
            else:
                result = LocalOperationResult(message="Unsupported action.")
        except asyncio.CancelledError:
            self._active_action = None
            return
        except Exception as exc:  # noqa: BLE001 - host keeps modal alive
            self._active_action = None
            message = f"Could not complete action: {type(exc).__name__}"
            if self._can_update_ui:
                self._show_message(message, "error")
            elif action == "download_model":
                self._notify_callback(message, "error")
            return
        self._active_action = None
        if not self._can_update_ui:
            if action == "download_model":
                self._notify_closed_download(result)
            return
        if result.stale:
            self._show_message("The backend changed while this action was running.", "warning")
            return
        if result.cancelled:
            self._show_message("Action cancelled.", "warning")
            return
        if result.added_backend_id is not None:
            await self._show_backend(result.added_backend_id)
        if result.backend_status is not None:
            self.status = result.backend_status
            await self._render_status(result.backend_status)
        if result.confirmation is not None:
            if not self._on_top():
                self._show_message(
                    "The backend asked for a confirmation. Run the action again to answer it.",
                    "warning",
                )
                return
            self._open_operation_confirmation(result.confirmation, action, values, model_id)
            self._set_progress("")
            return
        if result.field_errors:
            self._show_message(
                "Configuration was not saved. Review the fields and try again.",
                "error",
            )
        elif result.message:
            self._show_message(result.message, "info")
        elif action == "refresh" and not preserve_download_progress:
            self._set_progress("")
        if result.search_results and not self._on_top():
            self._show_message("Search finished. Search again to choose a model.", "info")
        elif result.search_results:
            self._set_progress("Select a model and quantization to download.")
            self.app.push_screen(
                LocalSearchResultsScreen(result.search_results, theme=self.theme),
                callback=self._download_search_result,
            )
        for diagnostic in result.diagnostics:
            message = (
                f"{diagnostic.stage}: {diagnostic.message}"
                if diagnostic.stage
                else diagnostic.message
            )
            self._show_message(message, diagnostic.severity)
        if result.credential_orphaned:
            self._set_progress("Credential cleanup needs attention.")
        if action == "remove_server" and result.committed and self._on_top():
            self.dismiss(None)  # there is nothing left to show

    def _download_search_result(self, model_id: str | None) -> None:
        if model_id is not None:
            self._start_operation("download_model", model_id=model_id)

    def _open_operation_confirmation(
        self,
        request: LocalConfirmationRequest,
        action: LocalAction,
        values: Mapping[str, str] | LocalConfigValues | None,
        model_id: str | None,
    ) -> None:
        self.app.push_screen(
            confirmation_screen(request, theme=self.theme),
            callback=lambda choice: self._resume_confirmed_operation(
                choice, action, values, model_id
            ),
        )

    def _resume_confirmed_operation(
        self,
        choice: str | None,
        action: LocalAction,
        values: Mapping[str, str] | LocalConfigValues | None,
        model_id: str | None,
    ) -> None:
        if choice is not None:
            self._start_operation(action, values=values, model_id=model_id, confirmation=choice)

    def _use_selected(self) -> None:
        model = self._selected_model()
        model_id = (
            model.id if model is not None else self.status.selected_model if self.status else None
        )
        if model_id is None:
            self._show_message(
                "Refresh this backend and select an available model first.",
                "warning",
            )
            return
        if model is not None and model.state not in {"loaded", "sleeping", "available", None}:
            self._show_message(f"{model.id} must be loaded before it can be used.", "warning")
            return
        self._use_model(model_id)

    def _use_model(self, model_id: str) -> None:
        if not self._is_idle():
            self._show_message(
                f"{BRANDING.product_name} must be idle before switching models.", "warning"
            )
            return
        if self._worker is not None and not self._worker.done():
            self._show_message("An operation is already in progress.", "warning")
            return
        if self._use_task is not None and not self._use_task.done():
            self._show_message("A model switch is already in progress.", "warning")
            return
        if self.on_use is None:
            self._show_message("Model selection is unavailable in this host.", "warning")
            return
        view = self.registry.effective(self.backend_id)
        if view is None or not view.use_available:
            self._show_message(
                "Using this backend is unavailable while it is shadowed.",
                "warning",
            )
            return
        result = self.on_use(view.backend.provider_id, model_id)
        if result is not None:
            self._use_task = asyncio.create_task(self._await_use(result))

    async def _await_use(self, result: Awaitable[None]) -> None:
        try:
            await result
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001 - keep host modal alive
            if self._can_update_ui:
                self._show_message("Could not switch to the selected model.", "error")

    async def _render_status(self, status: LocalBackendStatus) -> None:
        lines = [f"State: {status.state}"]
        if status.endpoint_display:
            lines.append(f"Endpoint: {status.endpoint_display}")
        lines.append(f"Authentication: {status.authentication_source}")
        if not status.models:
            lines.append("Models: none discovered")
        if status.selected_model:
            lines.append(f"Selected: {status.selected_model}")
        if status.cached:
            lines.append("Using cached results.")
        if status.stale:
            lines.append("Results may be stale.")
        for diagnostic in status.diagnostics:
            lines.append(
                f"{diagnostic.stage}: {diagnostic.message}"
                if diagnostic.stage
                else diagnostic.message
            )
        self.query_one("#local-backend-status", Static).update("\n".join(lines))
        self.call_after_refresh(self._fit_heights)
        await self._render_sections(status)

    async def _render_sections(self, status: LocalBackendStatus | None) -> None:
        model_list = self.query_one("#local-model-list", ListView)
        action_menu = self.query_one("#local-action-menu", ListView)
        action_focused = action_menu.has_focus
        had_models = bool(self._model_items)
        prior_action = None
        if action_menu.index is not None and 0 <= action_menu.index < len(self._action_items):
            prior_action = self._action_items[action_menu.index][0]

        actions = set(status.actions) if status is not None else {"configure", "refresh"}
        models = status.models if status is not None else ()
        selected_model = status.selected_model if status is not None else None
        self._model_items = tuple(model.id for model in models)
        await model_list.clear()
        await model_list.extend(
            ListItem(Label(_model_label(model, selected_model), markup=False)) for model in models
        )
        model_list.styles.display = "block" if models else "none"
        if models:
            preferred_model = self._selected_model_id or selected_model or models[0].id
            model_list.index = next(
                (index for index, model in enumerate(models) if model.id == preferred_model),
                0,
            )
            self._sync_selected_model()
        else:
            model_list.index = None
            self._selected_model_id = None

        action_labels = (
            ("search_models", "Search Hugging Face models…"),
            ("download_model", "Download an exact Hugging Face model…"),
            ("configure", "Configure connection…"),
            ("refresh", "Refresh server state"),
            ("doctor", "Run Doctor"),
            ("reset", "Reset integration settings…"),
        )
        self._action_items = tuple(
            (action, label) for action, label in action_labels if action in actions
        )
        # These depend on the kind of backend, not on what its server says.
        view = self.registry.effective(self.backend_id)
        if view is not None and view.backend.add_server is not None:
            self._action_items += (("add_server", "Add another server…"),)
        if view is not None and view.backend.remove_server is not None:
            self._action_items += (("remove_server", "Remove this server…"),)
        if self._active_action == "download_model" or self.registry.operation_running(
            self.backend_id, "download_model"
        ):
            self._action_items = (
                ("cancel_download", "Cancel active download…"),
                *self._action_items,
            )
        await action_menu.clear()
        await action_menu.extend(
            ListItem(Label(label, markup=False)) for _, label in self._action_items
        )
        action_menu.styles.display = "block" if self._action_items else "none"
        if self._action_items:
            action_menu.index = next(
                (
                    index
                    for index, (token, _) in enumerate(self._action_items)
                    if token == prior_action
                ),
                0,
            )
        else:
            action_menu.index = None

        if models and (not had_models or not action_focused):
            model_list.focus()
        elif self._action_items:
            action_menu.focus()
        elif models:
            model_list.focus()
        self._update_help()
        self.call_after_refresh(self._fit_heights)

    @property
    def _can_update_ui(self) -> bool:
        """Whether the screen is still open, though perhaps under a dialog."""
        return (
            not self._closing
            and self.is_mounted
            and self.is_attached
            and self in self.app.screen_stack
        )

    def _notify_closed_download(self, result: LocalOperationResult) -> None:
        """Say how a download ended after the screen closed.

        Closing cancels every operation but a download, which carries on
        without the screen; its outcome only has the notices left to show.
        """
        notify = self._notify_callback
        errors = [d for d in result.diagnostics if d.severity == "error"]
        if result.cancelled:
            notify("Download cancelled.", "warning")
        elif result.stale:
            notify("The backend changed while the download ran.", "warning")
        elif result.confirmation is not None:
            notify(
                "The download was not started: it needs a confirmation. "
                "Run it again from the local backend screen.",
                "warning",
            )
        elif errors:
            for diagnostic in errors:
                stage = f"{diagnostic.stage}: " if diagnostic.stage else ""
                notify(f"Download failed. {stage}{diagnostic.message}", "error")
        else:
            notify(result.message or "Download finished.", "info")

    def _set_progress(
        self,
        message: str,
        *,
        fraction: float | None = None,
        show_bar: bool = False,
    ) -> None:
        if not self._can_update_ui:
            return
        if show_bar and fraction is None and self._progress_fraction is not None:
            # Catalog polling only knows that a download is active. Do not let
            # that coarser update erase newer byte progress from the SSE stream.
            return
        if fraction is not None:
            self._progress_fraction = fraction
        elif not show_bar:
            self._progress_fraction = None
        with suppress(NoMatches):
            progress_message = self.query_one("#local-backend-progress", Static)
            progress_message.update(message)
            progress_message.styles.display = "block" if message else "none"
            progress_bar = self.query_one("#local-backend-progress-bar", ProgressBar)
            progress_bar.styles.display = "block" if show_bar or fraction is not None else "none"
            if fraction is None:
                progress_bar.update(total=None, progress=0)
            else:
                progress_bar.update(total=1, progress=fraction)
        self.call_after_refresh(self._fit_heights)

    def _show_message(self, message: str, level: str) -> None:
        if not self._can_update_ui:
            return
        self._notify_callback(message, level)
        self._set_progress(message)


class LocalConfigureScreen(FitsTerminal, ButtonActions, ModalScreen[LocalConfigValues | None]):
    """Render arbitrary text, secret, and choice fields without backend UI code.

    Enter saves from any text field; Tab moves to the next field. A drop-down
    takes Enter itself, to open.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#local-configure-fields": 20,
    }
    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "save", "Save", show=False),
    ]

    def __init__(
        self,
        spec: LocalConfigureSpec,
        *,
        theme: TuiTheme,
        title: str = "Configure local backend",
    ) -> None:
        super().__init__()
        self.spec = spec
        self.form_title = title
        self.theme = theme
        self._field_ids = {
            field.key: f"local-config-input-{index}" for index, field in enumerate(spec.fields)
        }

    def compose(self) -> ComposeResult:
        with Vertical(id="local-configure-screen"):
            yield Static(self.form_title, id="local-configure-title")
            # The fields scroll, so the buttons stay in the box.
            with VerticalScroll(id="local-configure-fields", can_focus=False):
                for field in self.spec.fields:
                    field_id = self._field_ids[field.key]
                    yield Label(field.label, id=f"local-config-label-{field_id}")
                    if field.kind == "choice":
                        yield Select(
                            [(choice, choice) for choice in field.choices],
                            allow_blank=not field.required,
                            id=field_id,
                        )
                    else:
                        yield Input(
                            placeholder=field.placeholder or "",
                            password=field.kind == "secret",
                            id=field_id,
                        )
            yield ButtonRow(
                (
                    DialogButton("Cancel", CANCEL, "cancel"),
                    DialogButton("Save", "save", "default"),
                ),
                id="local-configure-buttons",
            )
            keys: list[tuple[str, str]] = []
            if len(self.spec.fields) > 1:
                keys.append(("Tab", "moves to the next field"))
            if any(field.kind == "choice" for field in self.spec.fields):
                # A drop-down takes Enter to open, so Ctrl+S saves from it.
                keys.append(("Ctrl+S", "saves"))
            if keys:
                yield Static(key_help(*keys), id="local-configure-footer")

    def on_mount(self) -> None:
        if self.spec.fields:
            self.query_one(f"#{self._field_ids[self.spec.fields[0].key]}").focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id not in self._field_ids.values():
            return
        event.stop()
        self.action_save()

    def on_input_changed(self, event: Input.Changed) -> None:
        event.input.remove_class("-invalid")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        """Dismiss with the values, or mark the first required field left empty."""
        values: dict[str, str] = {}
        secret_keys: set[str] = set()
        for field in self.spec.fields:
            widget = self.query_one(f"#{self._field_ids[field.key]}")
            if field.kind == "choice":
                selected = cast(Select[str], widget).value
                value = selected if isinstance(selected, str) else ""
            else:
                value = cast(Input, widget).value
                if field.required and not value.strip():
                    widget.add_class("-invalid")
                    widget.focus()
                    return
            values[field.key] = value
            if field.kind == "secret":
                secret_keys.add(field.key)
        self.dismiss(LocalConfigValues(values, secret_keys=frozenset(secret_keys)))


class LocalChoiceConfirmScreen(FitsTerminal, ButtonActions, ModalScreen[str | None]):
    """Render an arbitrary backend confirmation without protocol knowledge."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#local-choice-list": 16,
    }
    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "select_cursor", "Select", show=False),
    ]

    def __init__(self, request: LocalConfirmationRequest, *, theme: TuiTheme) -> None:
        super().__init__()
        self.request = request
        self.theme = theme

    def compose(self) -> ComposeResult:
        with Vertical(id="local-confirm-screen"):
            yield Static("Confirm backend action", id="local-confirm-title", markup=False)
            yield Static(self.request.message, id="local-confirm-message", markup=False)
            yield ListView(
                *[
                    ListItem(
                        Label(
                            f"{choice.label} — recommended" if choice.recommended else choice.label,
                            markup=False,
                        )
                    )
                    for choice in self.request.choices
                ],
                id="local-choice-list",
            )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Choose", "select_cursor", "default")),
                id="local-confirm-buttons",
            )

    def on_mount(self) -> None:
        choices = self.query_one("#local-choice-list", ListView)
        choices.index = next(
            (index for index, choice in enumerate(self.request.choices) if choice.recommended),
            next(
                (
                    index
                    for index, choice in enumerate(self.request.choices)
                    if choice.value == "cancel"
                ),
                0,
            ),
        )
        choices.focus()
        self.query_one(ButtonRow).set_dimmed("select_cursor", not self.request.choices)

    def on_key(self, event: Key) -> None:
        if event.key == "up":
            event.stop()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            self.action_cursor_down()
        elif event.key == "enter":
            event.stop()
            self.query_one(ButtonRow).press_value("select_cursor")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        event.stop()
        self.dismiss(self.request.choices[event.index].value)

    def action_cursor_up(self) -> None:
        self.query_one("#local-choice-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        self.query_one("#local-choice-list", ListView).action_cursor_down()

    def action_select_cursor(self) -> None:
        self.query_one("#local-choice-list", ListView).action_select_cursor()

    def action_cancel(self) -> None:
        self.dismiss(None)


class LocalSearchResultsScreen(FitsTerminal, ButtonActions, ModalScreen[str | None]):
    """Choose one backend-provided artifact variant for download."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#local-search-results-list": 16}
    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("enter", "confirm", "Download", show=False),
    ]

    def __init__(
        self,
        results: tuple[LocalSearchResult, ...],
        *,
        theme: TuiTheme,
    ) -> None:
        super().__init__()
        self.results = results
        self.theme = theme
        self.options = tuple(
            option for result in results for option in _search_result_options(result)
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="local-search-results-screen"):
            yield Static("Download model", id="local-search-results-title", markup=False)
            yield Static(
                "Choose a Hugging Face model variant. llama.cpp performs the download.",
                id="local-search-results-help",
                markup=False,
            )
            yield ListView(
                *[ListItem(Label(label, markup=False)) for _, label, _ in self.options],
                id="local-search-results-list",
            )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Continue", "confirm", "default")),
                id="local-search-results-buttons",
            )

    def on_mount(self) -> None:
        self.query_one(ButtonRow).set_dimmed("confirm", not self.options)
        if not self.options:
            return
        index = next(
            (index for index, (_, _, recommended) in enumerate(self.options) if recommended),
            0,
        )
        model_list = self.query_one("#local-search-results-list", ListView)
        model_list.index = index
        model_list.focus()

    def on_key(self, event: Key) -> None:
        if event.key == "up":
            event.stop()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            self.action_cursor_down()
        elif event.key == "enter":
            event.stop()
            self.query_one(ButtonRow).press_value("confirm")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        event.stop()
        self.action_confirm()

    def action_cursor_up(self) -> None:
        self.query_one("#local-search-results-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        self.query_one("#local-search-results-list", ListView).action_cursor_down()

    def action_select_cursor(self) -> None:
        self.query_one("#local-search-results-list", ListView).action_select_cursor()

    def action_confirm(self) -> None:
        if not self.options:
            return
        index = self.query_one("#local-search-results-list", ListView).index
        if index is not None and 0 <= index < len(self.options):
            self.dismiss(self.options[index][0])

    def action_cancel(self) -> None:
        self.dismiss(None)


class LocalModelActionScreen(ButtonActions, ModalScreen[str | None]):
    """Collect one opaque model reference for a backend-provided action."""

    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(
        self,
        title: str,
        *,
        placeholder: str = "Model identifier",
        theme: TuiTheme,
    ) -> None:
        super().__init__()
        self.title_text = title
        self.placeholder = placeholder
        self.theme = theme

    def compose(self) -> ComposeResult:
        with Vertical(id="local-model-action-screen"):
            yield Static(self.title_text, id="local-model-action-title", markup=False)
            yield Input(placeholder=self.placeholder, id="local-model-action-input")
            yield ButtonRow(
                (
                    DialogButton("Cancel", CANCEL, "cancel"),
                    DialogButton("Continue", "submit", "default"),
                ),
                id="local-model-action-buttons",
            )

    def on_mount(self) -> None:
        self.query_one("#local-model-action-input", Input).focus()
        self.query_one(ButtonRow).set_dimmed("submit")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Offer Continue once there is a model to act on."""
        self.query_one(ButtonRow).set_dimmed("submit", not event.value.strip())

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.query_one(ButtonRow).press_value("submit")

    def action_submit(self) -> None:
        value = self.query_one("#local-model-action-input", Input).value.strip()
        if value:
            self.dismiss(value)

    def action_cancel(self) -> None:
        self.dismiss(None)


def confirmation_screen(
    request: LocalConfirmationRequest, *, theme: TuiTheme
) -> ModalScreen[str | None]:
    """The dialog that asks a backend's question.

    Two or three short answers are an alert's buttons. The recommended one is
    the default and sits rightmost, with a ``cancel`` answer to its left; with
    no recommended answer, ``cancel`` comes first and Enter starts on it. Any
    other set of answers, or answers too long to share a row, is a list.
    """
    if not fits_alert([choice.label for choice in request.choices]):
        return LocalChoiceConfirmScreen(request, theme=theme)

    def role(choice: LocalConfirmationChoice) -> ButtonRole:
        if choice.recommended:
            return "default"
        return "cancel" if choice.value == CANCEL else "plain"

    if any(choice.recommended for choice in request.choices):
        rank = {"plain": 0, "cancel": 1, "default": 2}
    else:
        rank = {"cancel": 0, "plain": 1}
    choices = sorted(request.choices, key=lambda choice: rank[role(choice)])
    return ChoiceDialog(
        "Confirm backend action",
        request.message,
        [DialogButton(choice.label, choice.value, role(choice)) for choice in choices],
    )


def _model_label(model: LocalModel, selected_model: str | None) -> str:
    label = model.display_name or model.id
    if label != model.id:
        label = f"{label} ({model.id})"
    details = []
    if model.state:
        details.append("available to load" if model.state == "unloaded" else model.state)
    if model.id == selected_model:
        details.append("active")
    return label + (" — " + " · ".join(details) if details else "")


def _search_result_options(
    result: LocalSearchResult,
) -> tuple[tuple[str, str, bool], ...]:
    if not result.options:
        restricted = " — restricted" if result.restricted else ""
        return ((result.id, result.label + restricted, False),)
    options: list[tuple[str, str, bool]] = []
    for option in result.options:
        details = [option.label]
        if option.size_bytes is not None:
            details.append(_format_bytes(option.size_bytes))
        if option.recommended:
            details.append("recommended")
        if result.restricted:
            details.append("restricted")
        options.append((option.id, f"{result.label} — " + " · ".join(details), option.recommended))
    return tuple(options)


def _format_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{value} B"


__all__ = [
    "LocalBackendPickerScreen",
    "LocalBackendScreen",
    "LocalConfigureScreen",
    "LocalChoiceConfirmScreen",
    "LocalModelActionScreen",
    "LocalSearchResultsScreen",
    "confirmation_screen",
]
