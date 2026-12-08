"""Minimal Textual app for Tau coding sessions."""

from __future__ import annotations

import asyncio
import gc
import os
import re
import signal
import sys
import threading
import traceback
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum, auto
from functools import partial
from io import StringIO
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, TypeVar, cast

from rich.console import Console, Group, RenderableType
from rich.style import Style
from rich.terminal_theme import TerminalTheme
from rich.text import Text
from textual import constants as textual_constants
from textual import events, on
from textual.actions import SkipAction
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingsMap
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import Click, Key, Resize
from textual.geometry import Offset, Region
from textual.notifications import Notification
from textual.screen import ModalScreen, Screen
from textual.strip import Strip
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import (
    Button,
    Input,
    Label,
    ListItem,
    ListView,
    OptionList,
    Static,
    TextArea,
    Tree,
)
from textual.widgets.text_area import Location, Selection
from textual.widgets.tree import TreeNode
from textual.worker import Worker

from tau_agent.events import (
    AgentEndEvent,
    AgentStartEvent,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ProviderRetryEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
)
from tau_agent.messages import (
    AgentMessage,
    AssistantMessage,
    CustomMessage,
    TextContent,
    ThinkingContent,
    UserMessage,
)
from tau_agent.provider import CancellationToken
from tau_agent.provider_events import (
    AssistantErrorEvent,
    AssistantMessageEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
)
from tau_agent.tools import AgentTool
from tau_agent.types import JSONValue
from tau_coding.branding import BRANDING
from tau_coding.commands import (
    LOGIN_PROVIDER_ALIASES,
    CommandRegistry,
    create_default_command_registry,
    format_reload_summary,
    with_reload_summary,
)
from tau_coding.credentials import OAuthCredential
from tau_coding.events import (
    AgentSettledEvent,
    AutoRetryStartEvent,
    CodingSessionEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    PromptCacheMissEvent,
    QueueUpdateEvent,
)
from tau_coding.extensions.api import (
    KeyInterceptor,
    MainViewFactory,
    MainViewHandle,
    Placement,
    SidebarContent,
    SlotWidgetContent,
    SlotWidgetFactory,
)
from tau_coding.local_session_client import local_session_client
from tau_coding.oauth import login_openai_codex
from tau_coding.oauth_registry import get_oauth_provider, oauth_provider_ids
from tau_coding.oauth_types import (
    OAuthAuthInfo,
    OAuthDeviceCodeInfo,
    OAuthLoginCallbacks,
    OAuthPrompt,
    OAuthSelectPrompt,
)
from tau_coding.project_trust import ProjectTrustRequest, TrustChoice
from tau_coding.prompt_templates import PromptTemplate
from tau_coding.provider_catalog import (
    BUILTIN_PROVIDER_CATALOG,
    ProviderCatalogEntry,
    builtin_provider_entry,
)
from tau_coding.provider_login import (
    CustomProviderField,
    CustomProviderLogin,
    CustomProviderProblem,
    custom_provider_problem,
)
from tau_coding.session_client import FrontendHost, ModelInfo, SessionClient
from tau_coding.session_state import SessionState
from tau_coding.session_types import (
    TERMINAL_COMMAND_PREFIX,
    TREE_RUNNING_MESSAGE,
    ExtensionChoice,
    ModelChoice,
    PrefixedPrompt,
    PromptCompletion,
    PromptPrefixResult,
    SessionTreeBranchResult,
    SessionTreeChoice,
    is_context_overflow_error,
    parse_prompt_prefix,
)
from tau_coding.skills import Skill
from tau_coding.system_prompt import SystemPromptInspection
from tau_coding.tui.adapter import TuiEventAdapter
from tau_coding.tui.autocomplete import (
    ChoiceSource,
    CompletionFiles,
    CompletionItem,
    CompletionKind,
    CompletionOption,
    CompletionState,
    HostFiles,
    build_completion_state,
)
from tau_coding.tui.config import (
    TAU_DARK_THEME,
    TuiKeybindings,
    TuiSettings,
    TuiTheme,
    TuiThemeName,
    save_tui_settings,
)
from tau_coding.tui.dialogs import (
    CANCEL,
    CONFIRM,
    ButtonActions,
    ButtonRow,
    ChoiceDialog,
    DialogButton,
    FitsTerminal,
    RowKeys,
    confirm_buttons,
    item_buttons,
    key_help,
)
from tau_coding.tui.file_drop import normalize_dropped_paths
from tau_coding.tui.file_index import WorkspaceFileIndex
from tau_coding.tui.git_branch import NO_GIT_BRANCH, WorkspaceGitBranch
from tau_coding.tui.local_backends import (
    LocalBackendPickerScreen,
    LocalBackendScreen,
    LocalChoiceConfirmScreen,
    LocalSearchResultsScreen,
)
from tau_coding.tui.project_trust import ProjectTrustScreen
from tau_coding.tui.providers_screen import (
    PROVIDERS_CSS,
    ProviderEditScreen,
    ProviderProbeScreen,
    ProvidersScreen,
)
from tau_coding.tui.settings_screen import SettingsScreen, command_row
from tau_coding.tui.state import (
    TuiState,
    assistant_block_is_visible,
    format_terminal_command_result_block,
    typed_prompt_text,
)
from tau_coding.tui.terminal_background import (
    install_modal_backdrop,
    install_terminal_background_filter,
)
from tau_coding.tui.terminal_notification import TerminalNotificationController
from tau_coding.tui.terminal_title import TerminalTitleController
from tau_coding.tui.themes import (
    available_tui_theme_names,
    parse_custom_tui_themes,
    set_custom_tui_themes,
    textual_theme_for_tui_theme,
    theme_css_variables,
)
from tau_coding.tui.widgets import (
    CompactSessionInfo,
    SessionSidebar,
    SidebarFileItem,
    TranscriptView,
    _custom_markup_to_text,
    _sidebar_separator,
    render_completion_suggestions,
)

_textual_theme_for_tau_theme = textual_theme_for_tui_theme
_theme_css_variables = theme_css_variables

type BindingEntry = Binding | tuple[str, str] | tuple[str, str, str]
SIDEBAR_MIN_WIDTH = 96
SIDEBAR_MIN_HEIGHT = 38
ACTIVITY_TICK_SECONDS = 0.15
TOAST_REMOVAL_POLL_SECONDS = 0.05
# Shown while the model thinks with thinking hidden, over the transcript's blank
# placeholder row (see `ThinkingPlaceholder`), so the reply takes its place.
HIDDEN_THINKING_NOTICE = "Thinking… Press Ctrl+T to show thinking tokens."
ACTIVITY_COLOR_FADE_STEPS = 24
ACTIVITY_SPINNER_FRAMES = ("⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷")
ACTIVITY_SPINNER_MAX_FADE = 0.55
COMPLETION_MAX_VISIBLE_LINES = 16
# Transcript rows the floating completion list leaves uncovered above it.
COMPLETION_MIN_TRANSCRIPT_LINES = 4
# The completion list's top and bottom border.
COMPLETION_WIDGET_CHROME_LINES = 2
#: The worker groups of a `!` command and of a prompt sent with an extension's
#: prefix. One of each runs at a time, and Esc cancels them.
_TERMINAL_COMMAND_GROUP = "terminal-command"
_PROMPT_PREFIX_GROUP = "prompt-prefix"
LOGIN_REFUSED_MESSAGE = (
    "This session does not save provider settings, so it cannot keep a login; "
    "log in from a session that does."
)
NO_STORED_CREDENTIALS_MESSAGE = (
    "No stored credentials to remove. /logout only removes credentials saved by /login; "
    "environment variables and providers.json config are unchanged."
)


def _configure_herdr_textual_mouse() -> None:
    """Keep Textual on cell mouse coordinates inside affected Herdr versions."""
    if os.environ.get("HERDR_ENV") != "1" or "TEXTUAL_SMOOTH_SCROLL" in os.environ:
        return
    os.environ["TEXTUAL_SMOOTH_SCROLL"] = "0"
    # Textual reads this environment variable while importing constants, before
    # Tau reaches the TUI runner. Update the loaded value for this process too.
    textual_constants.SMOOTH_SCROLL = False  # type: ignore[misc]


class LoginRequiredProvider:
    """Placeholder provider used so the TUI can open before login."""

    def __init__(self, message: str) -> None:
        self.message = message

    async def aclose(self) -> None:
        """Close provider resources."""

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        """Surface a login-needed provider error."""
        del system, messages, tools, signal, session_id

        async def iterator() -> AsyncIterator[AssistantMessageEvent]:
            error = AssistantMessage(
                model=model,
                stop_reason="error",
                error_message=self.message,
            )
            yield AssistantErrorEvent(reason="error", error=error)

        return iterator()


_DialogResult = TypeVar("_DialogResult")


@dataclass(frozen=True, slots=True)
class _HeldPrompt:
    """A message waiting for the session to take it, as a queued message or a run."""

    text: str
    streaming_behavior: Literal["steer", "follow_up"]
    source: Literal["interactive", "extension"] = "interactive"
    custom_type: str | None = None
    details: dict[str, JSONValue] | None = None
    # What to deliver in place of ``text``, once the session has run its
    # `input` hooks and expansion on it and then refused it. ``text`` stays
    # what the user typed, for the waiting row and for editing.
    prepared_text: str | None = None


@dataclass(frozen=True, slots=True)
class _PrefixCompletion:
    """What a prompt prefix's completer answered, and the prompt it answered.

    `start` and `end` are offsets in the whole prompt, prefix included.
    """

    text: str
    cursor: int
    start: int
    end: int
    answer: PromptCompletion


@dataclass(frozen=True, slots=True)
class _SidebarContribution:
    """One extension-owned sidebar section retained for theme rebuilds."""

    title: str
    content: SidebarContent


# The slot key of the status line. An extension's own widget keys are its own
# words; this one cannot be typed by accident.
_EXTENSION_STATUS_SLOT = "\x00tau-status"

#: The cancel button of a form, editor or picker; Escape presses it.
_CANCEL_BUTTON = DialogButton("Cancel", CANCEL, "cancel")
#: A step's way back to the step before it, beside Cancel. Only a button:
#: Escape cancels the whole flow.
_BACK_BUTTON = DialogButton("Back", "back")
#: A form's default button, running its ``action_save``.
_SAVE_BUTTON = DialogButton("Save", "save", "default")


class _TuiExtensionUiBridge:
    """Route extension UI requests to the running Textual app."""

    _SEVERITIES: ClassVar[dict[str, Literal["information", "warning", "error"]]] = {
        "info": "information",
        "warning": "warning",
        "error": "error",
    }

    def __init__(self, app: TauTuiApp) -> None:
        self._app = app

    @property
    def has_ui(self) -> bool:
        """Return True: an interactive TUI is attached."""
        return True

    def notify(self, message: str, level: str = "info") -> None:
        """Show an extension notification through the app's dedupe path."""
        self._app._notify(message, severity=self._SEVERITIES.get(level, "information"))

    async def select(
        self,
        title: str,
        options: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Show a modal picker; return the choice, or None on cancel/timeout."""
        theme = self._app.tui_settings.resolved_theme
        screen: ModalScreen[str | None] = ExtensionSelectScreen(title, options, theme=theme)
        return await self._run_dialog(screen, default=None, timeout=timeout)

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        """Show a modal confirmation; True only if confirmed."""
        buttons = confirm_buttons(confirm_label or "OK", destructive=destructive)
        screen = ChoiceDialog(title, message, buttons)
        return await self._run_dialog(screen, default=None, timeout=timeout) == CONFIRM

    async def input(
        self,
        title: str,
        placeholder: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Show a modal text prompt; return the text, or None on cancel/timeout."""
        theme = self._app.tui_settings.resolved_theme
        screen: ModalScreen[str | None] = ExtensionInputScreen(title, placeholder, theme=theme)
        return await self._run_dialog(screen, default=None, timeout=timeout)

    async def editor(
        self,
        title: str,
        prefill: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Show a modal multi-line editor; return its text, or None on cancel/timeout."""
        theme = self._app.tui_settings.resolved_theme
        screen: ModalScreen[str | None] = ExtensionEditorScreen(title, prefill, theme=theme)
        return await self._run_dialog(screen, default=None, timeout=timeout)

    def set_status(self, key: str, text: str | None) -> None:
        """Show or remove one entry of the status line under the prompt."""
        self._app._set_extension_status(key, text)

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Show or remove lines of text beside the prompt."""
        self._app._set_extension_slot_widget(
            key, None if lines is None else _plain_slot_widget(list(lines)), placement
        )

    def set_title(self, title: str) -> None:
        """Name the terminal tab; an empty title gives it back to the session."""
        self._app._set_extension_title(title)

    def set_editor_text(self, text: str) -> None:
        """Replace the text of the prompt editor."""
        self._app._set_prompt_text(text)

    # -- component seam -- pass-through to the app ----------------------------

    @property
    def supports_components(self) -> bool:
        """Return True: a Textual TUI can host extension widgets."""
        return True

    @property
    def theme(self) -> TuiTheme:
        """Return the live TUI theme handed to widget factories."""
        return self._app.tui_settings.resolved_theme

    def get_prompt_text(self) -> str:
        """Return the current prompt-editor text (Pi's getEditorText).

        Interceptors do not need this — the host passes the prompt text as
        their second argument; it exists for reads outside the key path.
        """
        return self._app._current_prompt_text()

    def request_render(self) -> None:
        """Re-render mounted extension widgets (analog of Pi's requestRender)."""
        self._app._refresh_extension_components()

    def set_slot_widget(
        self,
        key: str,
        content: SlotWidgetContent | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Mount or remove an extension slot widget by key (factory or lines)."""
        self._app._set_extension_slot_widget(key, content, placement)

    def open_main_view(self, factory: MainViewFactory) -> MainViewHandle:
        """Open a full main-area extension view (display-toggled, not modal)."""
        return self._app._open_extension_main_view(factory)

    def register_key_interceptor(self, handler: KeyInterceptor) -> Callable[[], None]:
        """Register a pre-dispatch key hook; return an unsubscribe callable.

        Ports Pi's ``onTerminalInput``. The handler is consulted in
        ``TauTuiApp.on_event`` before Textual's app-level priority bindings and
        before the focused widget receives the key, so it can own navigation
        keys (``up``/``down``/``tab``/…) that tau otherwise binds with
        ``priority=True``. Because it fires for EVERY main-screen key regardless
        of which widget holds focus, the handler MUST self-gate (e.g. on the
        prompt text and its own state) and return ``True`` only for keys it
        actually consumes. It is never consulted while a modal screen (dialog,
        picker, command palette) is on top.
        """
        return self._app._register_extension_key_interceptor(handler)

    @property
    def supports_sidebar(self) -> bool:
        """Return whether the configured TUI sidebar can host sections."""
        return self._app.tui_settings.sidebar_position != "off"

    def set_sidebar_section(
        self,
        extension_name: str,
        key: str,
        *,
        title: str,
        content: SidebarContent,
    ) -> None:
        """Add or replace one host-framed extension sidebar section."""
        self._app._set_extension_sidebar_section(
            extension_name,
            key,
            title=title,
            content=content,
        )

    def remove_sidebar_section(self, extension_name: str, key: str) -> None:
        """Remove one extension-owned sidebar section."""
        self._app._remove_extension_sidebar_section(extension_name, key)

    def clear_components(self) -> None:
        """Tear down all extension-owned UI (runtime-driven: /reload, rebind)."""
        self._app._clear_extension_components()

    async def _run_dialog(
        self,
        screen: ModalScreen[_DialogResult],
        *,
        default: _DialogResult,
        timeout: float | None,
    ) -> _DialogResult:
        """Push a modal and await its dismissal via a callback-resolved future.

        Uses ``push_screen(screen, callback)`` + an ``asyncio.Future`` rather
        than ``push_screen_wait`` (which requires a Textual worker context);
        this pattern works from any coroutine on the app's event loop,
        including a task spawned by a sync ``/command`` handler. On ``timeout``
        (seconds) the dialog auto-dismisses and the no-op ``default`` returns.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[_DialogResult] = loop.create_future()

        def _resolve(result: _DialogResult | None) -> None:
            # Textual passes None when a screen is dismissed with no value;
            # map that (and any explicit cancel) to the no-op default.
            if not future.done():
                future.set_result(default if result is None else result)

        self._app.push_screen(screen, _resolve)
        if timeout is None:
            return await future
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            # `Screen.dismiss` only works while the dialog is the top screen.
            # Known limitation: if another screen was pushed on top before the
            # timeout fired, the stale dialog stays on the stack (its future
            # result is discarded by `_resolve` racing `future.done()`) until
            # the covering screen closes and the user dismisses it manually.
            if screen.is_current:
                with suppress(Exception):
                    screen.dismiss(default)
            return default


class _MainViewHandle:
    """Host-side handle to an open extension main view.

    ``close(result)`` is idempotent and routes back to the app, which unmounts
    the widget and restores the main transcript; it also resolves ``wait()``
    with ``result`` (Pi's ``done(result)``). Every other teardown path the host
    owns — session rebind, quarantine, being superseded by a later
    ``open_main_view`` — resolves ``wait()`` with ``None`` via
    :meth:`_resolve`, so an awaiting extension task never hangs.
    """

    def __init__(self, app: TauTuiApp, result: asyncio.Future[object | None]) -> None:
        self._app = app
        self._open = True
        self.widget: Widget | None = None
        # Created on the app's event loop at open time; resolved exactly once by
        # the first teardown (close/clear/quarantine/supersede) to wake wait().
        self._result = result

    def close(self, result: object | None = None) -> None:
        """Close the view, resolving ``wait()`` with ``result`` (safe to repeat)."""
        if not self._open:
            return
        self._open = False
        self._resolve(result)
        self._app._close_extension_main_view(self)

    def _resolve(self, result: object | None) -> None:
        """Resolve the pending ``wait()`` future once; later calls are no-ops."""
        if not self._result.done():
            self._result.set_result(result)

    async def wait(self) -> object | None:
        """Await teardown and return the ``close`` result (``None`` if cleared)."""
        return await self._result

    @property
    def is_open(self) -> bool:
        """Return whether the view is still open."""
        return self._open


class _DeadMainViewHandle:
    """A no-op main-view handle returned when a view could not be opened."""

    def close(self, result: object | None = None) -> None:
        """Do nothing: there is no view to close (``result`` is ignored)."""

    async def wait(self) -> object | None:
        """Return None immediately: a dead handle never opens a view."""
        return None

    @property
    def is_open(self) -> bool:
        """Return False: a dead handle is never open."""
        return False


class CompletionActionTarget(Protocol):
    """App actions used by the prompt input completion bindings."""

    def action_accept_completion(self) -> None: ...

    def action_cancel(self) -> None: ...

    def action_completion_next(self) -> None: ...

    async def action_completion_previous(self) -> None: ...

    def action_open_command_palette(self) -> None: ...

    def action_open_session_picker(self) -> None: ...

    async def action_cycle_thinking(self) -> None: ...

    async def action_cycle_model(self) -> None: ...

    async def action_cycle_model_reverse(self) -> None: ...

    def action_toggle_tool_results(self) -> None: ...

    def action_toggle_thinking(self) -> None: ...

    def action_toggle_sidebar(self) -> None: ...

    def action_page_transcript_up(self) -> None: ...

    def action_page_transcript_down(self) -> None: ...

    async def action_edit_queued_message(self) -> bool: ...

    async def action_submit_prompt(self) -> None: ...


class SessionCompletionRecord(Protocol):
    """Session metadata needed to render resume picker completions."""

    @property
    def id(self) -> str: ...

    @property
    def title(self) -> str | None: ...

    @property
    def model(self) -> str: ...

    @property
    def cwd(self) -> Path: ...

    @property
    def updated_at(self) -> float: ...


PASTE_DISPLAY_THRESHOLD = 2_000


class EditorTextArea(TextArea):
    """A text area that undoes with the configured key, as Ctrl+Z suspends."""

    def on_mount(self) -> None:
        settings = getattr(self.app, "tui_settings", None)
        if isinstance(settings, TuiSettings):
            self._bindings.bind(settings.keybindings.undo, "undo", show=False)


class PromptInput(TextArea):
    """Multiline prompt input with completion key bindings."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        # Herdr may re-encode terminal Esc+b/f word motion as Kitty Alt+b/f.
        Binding("alt+left,alt+b", "cursor_word_left", show=False),
        Binding("alt+right,alt+f", "cursor_word_right", show=False),
        Binding("alt+shift+left", "cursor_word_left(True)", show=False),
        Binding("alt+shift+right", "cursor_word_right(True)", show=False),
        # Page keys scroll the transcript, not the prompt's own lines.
        Binding("pageup", "page_transcript_up", show=False),
        Binding("pagedown", "page_transcript_down", show=False),
    ]
    shell_mode_style: str = ""
    #: The characters that start a prompt sent elsewhere than the model.
    prompt_prefixes: tuple[str, ...] = ("!",)

    def __init__(
        self,
        *,
        tui_keybindings: TuiKeybindings | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("highlight_cursor_line", False)
        super().__init__(**kwargs)
        self.tui_keybindings = tui_keybindings or TuiKeybindings()
        self._base_bindings = self._bindings.copy()
        self._footer_mode: Literal["normal", "completion", "file_completion", "running"] = "normal"
        self._pending_pastes: list[tuple[str, str]] = []
        self._paste_placeholder_counter = 0
        self._apply_prompt_bindings()

    def set_footer_mode(
        self,
        mode: Literal["normal", "completion", "file_completion", "running"],
    ) -> None:
        """Switch the prompt bindings shown by Textual's built-in footer."""
        if mode == self._footer_mode:
            return
        self._footer_mode = mode
        self._apply_prompt_bindings()
        self.refresh_bindings()

    def _apply_prompt_bindings(self) -> None:
        self._bindings = BindingsMap.merge(
            [
                self._base_bindings,
                BindingsMap(_prompt_bindings(self.tui_keybindings, mode=self._footer_mode)),
            ]
        )

    @property
    def value(self) -> str:
        """Compatibility alias for tests and code that previously used Input.value."""
        return self.text

    @value.setter
    def value(self, text: str) -> None:
        self.text = text

    @property
    def cursor_position(self) -> int:
        """Return a flat cursor offset for Input compatibility."""
        row, column = self.cursor_location
        lines = self.text.split("\n")
        return sum(len(line) + 1 for line in lines[:row]) + column

    @cursor_position.setter
    def cursor_position(self, offset: int) -> None:
        text = self.text
        bounded = max(0, min(offset, len(text)))
        before = text[:bounded]
        self.move_cursor((before.count("\n"), len(before.rsplit("\n", 1)[-1])))

    def action_accept_completion(self) -> None:
        """Accept the selected app-level completion."""
        self._completion_target().action_accept_completion()

    def action_completion_next(self) -> None:
        """Select the next app-level completion or move down in the prompt."""
        if self._has_completion_options():
            self._completion_target().action_completion_next()
        else:
            self.action_cursor_down()

    async def action_completion_previous(self) -> None:
        """Select the previous app-level completion or move up in the prompt."""
        if self._has_completion_options():
            await self._completion_target().action_completion_previous()
        elif await self._completion_target().action_edit_queued_message():
            return
        else:
            self.action_cursor_up()

    def action_cancel(self) -> None:
        """Run the app-level cancel action."""
        self._completion_target().action_cancel()

    def action_open_command_palette(self) -> None:
        """Open the app-level command palette."""
        self._completion_target().action_open_command_palette()

    def action_open_session_picker(self) -> None:
        """Open the app-level session picker."""
        self._completion_target().action_open_session_picker()

    async def action_cycle_thinking(self) -> None:
        """Cycle the app-level thinking mode."""
        await self._completion_target().action_cycle_thinking()

    async def action_cycle_model(self) -> None:
        """Cycle the app-level starred model forward."""
        await self._completion_target().action_cycle_model()

    async def action_cycle_model_reverse(self) -> None:
        """Cycle the app-level starred model backward."""
        await self._completion_target().action_cycle_model_reverse()

    def action_toggle_tool_results(self) -> None:
        """Toggle app-level tool result display."""
        self._completion_target().action_toggle_tool_results()

    def action_toggle_thinking(self) -> None:
        """Toggle app-level thinking-token display."""
        self._completion_target().action_toggle_thinking()

    def action_toggle_sidebar(self) -> None:
        """Toggle app-level sidebar visibility."""
        self._completion_target().action_toggle_sidebar()

    def action_page_transcript_up(self) -> None:
        """Scroll the app-level transcript up one page."""
        self._completion_target().action_page_transcript_up()

    def action_page_transcript_down(self) -> None:
        """Scroll the app-level transcript down one page."""
        self._completion_target().action_page_transcript_down()

    def action_clear_prompt(self) -> None:
        """Clear the current prompt."""
        if self.selected_text:
            return
        if self.text:
            self.text = ""
            self.move_cursor((0, 0))
            self._clear_pending_paste()

    def render_line(self, y: int) -> Strip:
        """Render safely while a narrow terminal leaves no content width.

        Textual's placeholder wrapping currently raises when the content width
        is zero. This can happen briefly while a narrow terminal pane is
        switching from the sidebar layout to compact mode.
        """
        if self.content_size.width <= 0:
            return Strip.blank(0, self.visual_style.rich_style)
        return super().render_line(y)

    # The prefix that starts the prompt, such as `!` or `%%`, stays in its
    # text, so the usual keys edit it, but is drawn in the indicator column
    # beside the prompt instead of in it. Its columns are cut from the first
    # row, and the cursor is kept after it.
    #
    # This relies on Textual internals that may change between releases:
    # TextArea's `_validate_selection`, `_render_line` and `_line_cache`, and
    # MouseEvent's `_apply_offset`. A Textual upgrade should check them.

    def hidden_prefix_width(self) -> int:
        """How many leading characters the indicator shows instead of the prompt."""
        span = _prompt_prefix_span(self.text, self.prompt_prefixes)
        return 0 if span is None else span[1]

    def _validate_selection(self, selection: Selection) -> Selection:
        selection = super()._validate_selection(selection)
        width = self.hidden_prefix_width()
        if not width:
            return selection
        start, end = selection

        def after_prefix(location: Location) -> Location:
            return (0, width) if location[0] == 0 and location[1] < width else location

        # A selection that starts in the prefix keeps it, so Ctrl+A and
        # Delete clear the mode; the cursor itself never stands in it.
        return Selection(after_prefix(start) if start == end else start, after_prefix(end))

    def _render_line(self, y: int) -> Strip:
        strip = super()._render_line(y)
        width = self.hidden_prefix_width()
        if not width or y + self.scroll_offset.y != 0:
            return strip
        cells = Text(self.text[:width]).cell_len
        length = strip.cell_length
        return strip.crop(cells, length).extend_cell_length(length)

    def get_target_document_location(self, event: events.MouseEvent) -> Location:
        if event.y + self.scroll_offset.y - self.gutter.top == 0:
            width = Text(self.text[: self.hidden_prefix_width()]).cell_len
            event = event._apply_offset(width, 0)
        return super().get_target_document_location(event)

    @property
    def cursor_screen_offset(self) -> Offset:
        offset = super().cursor_screen_offset
        if self._cursor_offset[1] != 0:
            return offset
        width = Text(self.text[: self.hidden_prefix_width()]).cell_len
        return Offset(offset.x - width, offset.y)

    def get_line(self, line_index: int) -> Text:
        """Retrieve one prompt line, coloring terminal commands like a running tool."""
        line = super().get_line(line_index)
        if not self.shell_mode_style:
            return line
        span = _prompt_prefix_span(self.text, self.prompt_prefixes)
        if span is None:
            return line
        start, _ = span
        line.stylize(self.shell_mode_style, start if line_index == 0 else 0)
        return line

    async def action_submit_prompt(self) -> None:
        """Submit the prompt through the app-level action."""
        await self._completion_target().action_submit_prompt()

    def action_insert_newline(self) -> None:
        """Insert a newline in the prompt."""
        self.insert("\n")

    async def action_quit(self) -> None:
        """Quit the app through the app-level action."""
        await self.app.action_quit()

    def action_scroll_down(self) -> None:
        """Use down arrow for completion selection while focused."""
        self.action_completion_next()

    # Textual awaits what an action returns; its own `action_scroll_up` just
    # has nothing to wait for.
    async def action_scroll_up(self) -> None:  # type: ignore[override]
        """Use up arrow for completion selection while focused."""
        await self.action_completion_previous()

    def on_paste(self, event: events.Paste) -> None:
        """Handle file drops and collapse very large pastes to a placeholder.

        Terminals deliver OS drag-and-drop as typed text, which Textual reports
        as a paste; when the pasted text is only existing file paths, insert the
        normalized paths instead of the raw (possibly escaped) drop text.
        """
        if self.handle_pasted_text(event.text):
            event.stop()
            event.prevent_default()

    def handle_pasted_text(self, text: str) -> bool:
        """Apply Tau's paste rules to *text*.

        Returns ``True`` when the text was inserted here (file drop or large
        paste placeholder) and ``False`` when it should be inserted verbatim by
        the caller (or by Textual's default paste handling).
        """
        dropped_paths = normalize_dropped_paths(text)
        if dropped_paths is not None:
            self._insert_dropped_paths(dropped_paths)
            return True
        if len(text) <= PASTE_DISPLAY_THRESHOLD:
            return False
        self._show_large_paste_placeholder(text)
        return True

    def insert_pasted_text(self, text: str) -> None:
        """Insert pasted text that Textual could not deliver to this widget.

        Used for drops that arrive while the terminal is unfocused, where no
        default paste handler runs, so verbatim insertion is done here.
        """
        if not self.handle_pasted_text(text):
            self.insert(text)

    def _insert_dropped_paths(self, insertion: str) -> None:
        """Insert dropped paths at the cursor, separated from surrounding text."""
        position = self.cursor_position
        before = self.text[:position]
        after = self.text[position:]
        if before and not before[-1].isspace():
            insertion = f" {insertion}"
        if not after or not after[0].isspace():
            insertion = f"{insertion} "
        self.insert(insertion)

    def _show_large_paste_placeholder(self, content: str) -> None:
        """Store large pasted text and render a compact placeholder."""
        self._paste_placeholder_counter += 1
        placeholder = self._large_paste_placeholder(content, self._paste_placeholder_counter)
        self._pending_pastes.append((placeholder, content))
        self.insert(placeholder)

    def _large_paste_placeholder(self, content: str, paste_number: int) -> str:
        """Build the display text for a large paste."""
        char_count = len(content)
        line_count = content.count("\n") + 1
        kb = char_count / 1024
        parts: list[str] = [f"{char_count:,} characters"]
        if line_count > 1:
            parts.append(f"{line_count} lines")
        if kb >= 1:
            parts.append(f"{kb:.1f} KB")
        return f"[Pasted content #{paste_number}: {', '.join(parts)}]"

    def _clear_pending_paste(self) -> None:
        """Forget any stored large paste content."""
        self._pending_pastes.clear()

    def sync_pending_paste(self) -> None:
        """Invalidate stored paste content when its placeholder is edited away."""
        self._pending_pastes = [
            (placeholder, content)
            for placeholder, content in self._pending_pastes
            if placeholder in self.text
        ]

    def text_for_submission(self) -> str:
        """Return the prompt text, expanding intact large-paste placeholders."""
        self.sync_pending_paste()
        text = self.text
        for placeholder, content in self._pending_pastes:
            text = text.replace(placeholder, content, 1)
        return text

    async def on_key(self, event: Key) -> None:
        """Route completion and submission keys before default input handling.

        Extension key interceptors are consulted upstream in
        :meth:`TauTuiApp.on_event` (pre-dispatch, before app-level priority
        bindings), so there is no interceptor splice here.
        """
        keybindings = self.tui_keybindings
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            await self._completion_target().action_submit_prompt()
        elif event.key == keybindings.insert_newline:
            event.stop()
            event.prevent_default()
            self.insert("\n")
        elif event.key == keybindings.accept_completion:
            event.stop()
            self._completion_target().action_accept_completion()
        elif event.key == keybindings.cancel:
            event.stop()
            self._completion_target().action_cancel()
        elif event.key == keybindings.command_palette:
            event.stop()
            self._completion_target().action_open_command_palette()
        elif event.key == keybindings.session_picker:
            event.stop()
            self._completion_target().action_open_session_picker()
        elif _is_thinking_cycle_key(event.key, keybindings.thinking_cycle):
            event.stop()
            await self._completion_target().action_cycle_thinking()
        elif event.key == keybindings.model_cycle:
            event.stop()
            await self._completion_target().action_cycle_model()
        elif event.key == keybindings.model_cycle_reverse:
            event.stop()
            await self._completion_target().action_cycle_model_reverse()
        elif event.key == keybindings.toggle_tool_results:
            event.stop()
            self._completion_target().action_toggle_tool_results()
        elif event.key == keybindings.toggle_thinking:
            event.stop()
            self._completion_target().action_toggle_thinking()
        elif event.key == keybindings.toggle_sidebar:
            event.stop()
            self._completion_target().action_toggle_sidebar()
        elif event.key == keybindings.copy_message:
            if self.selected_text:
                return
            event.stop()
            event.prevent_default()
            if self.text:
                self.text = ""
                self.move_cursor((0, 0))
        elif event.key == keybindings.completion_next:
            event.stop()
            if self._has_completion_options():
                self._completion_target().action_completion_next()
            else:
                self.action_cursor_down()
        elif event.key == keybindings.completion_previous:
            event.stop()
            await self.action_completion_previous()
        elif event.key == keybindings.quit:
            event.stop()
            await self.action_quit()

    def _has_completion_options(self) -> bool:
        completion_state = getattr(self.app, "_completion_state", None)
        return bool(getattr(completion_state, "items", ()))

    def _completion_target(self) -> CompletionActionTarget:
        return cast(CompletionActionTarget, self.app)


class ExtensionSelectScreen(FitsTerminal, ButtonActions, ModalScreen[str | None]):
    """Modal option picker backing `context.ui.select`.

    Binding/key wiring mirrors `SessionPickerScreen`. Note: the app binds
    Up/Down globally with priority (completion navigation), so this screen
    must also be listed in the `action_completion_next/previous` and
    `action_accept_completion` screen allowlists for arrow keys to reach
    the option list.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#extension-select-list": 16,
    }

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "select_cursor", "Select", show=False),
    ]

    def __init__(
        self,
        title: str,
        options: Sequence[str],
        *,
        theme: TuiTheme,
    ) -> None:
        super().__init__()
        self.title_text = title
        self.options = tuple(options)
        self.theme = theme

    def compose(self) -> ComposeResult:
        """Compose the option picker."""
        with Vertical(id="extension-select"):
            yield Static(self.title_text, id="extension-select-title", markup=False)
            yield ListView(
                *[ListItem(Label(option, markup=False)) for option in self.options],
                id="extension-select-list",
            )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Select", "select_cursor", "default")),
                id="extension-select-buttons",
            )

    def on_mount(self) -> None:
        """Focus the option list for keyboard navigation."""
        option_list = self.query_one("#extension-select-list", ListView)
        option_list.index = 0
        option_list.focus()
        self.query_one(ButtonRow).set_dimmed("select_cursor", not self.options)

    def on_key(self, event: Key) -> None:
        """Route arrow and enter keys to the option list."""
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
        """Dismiss with the chosen option."""
        self.dismiss(self.options[event.index])

    def action_cursor_up(self) -> None:
        """Move to the previous option."""
        self.query_one("#extension-select-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move to the next option."""
        self.query_one("#extension-select-list", ListView).action_cursor_down()

    def action_select_cursor(self) -> None:
        """Select the highlighted option."""
        self.query_one("#extension-select-list", ListView).action_select_cursor()

    def action_cancel(self) -> None:
        """Close without choosing an option."""
        self.dismiss(None)


class ExtensionInputScreen(ButtonActions, ModalScreen[str | None]):
    """Modal single-line text prompt backing `context.ui.input`."""

    BINDINGS: ClassVar[list[BindingEntry]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        title: str,
        placeholder: str = "",
        *,
        theme: TuiTheme,
        value: str = "",
    ) -> None:
        super().__init__()
        self.title_text = title
        self.placeholder = placeholder
        self.theme = theme
        self.value = value

    def compose(self) -> ComposeResult:
        """Compose the text prompt."""
        with Vertical(id="extension-input"):
            yield Static(self.title_text, id="extension-input-title", markup=False)
            yield Input(
                value=self.value,
                placeholder=self.placeholder,
                id="extension-input-field",
            )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Submit", "submit", "default")),
                id="extension-input-buttons",
            )

    def on_mount(self) -> None:
        """Focus the text field."""
        self.query_one("#extension-input-field", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Dismiss with the entered text."""
        if event.input.id != "extension-input-field":
            return
        event.stop()
        self.action_submit()

    def action_submit(self) -> None:
        """Dismiss with the entered text."""
        self.dismiss(self.query_one("#extension-input-field", Input).value)

    def action_cancel(self) -> None:
        """Close without submitting text."""
        self.dismiss(None)


class ExtensionEditorScreen(FitsTerminal, ButtonActions, ModalScreen[str | None]):
    """Modal multi-line editor backing `context.ui.editor`."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#extension-editor-field": 12,
    }

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "submit", "Submit", show=False, priority=True),
    ]

    def __init__(self, title: str, prefill: str = "", *, theme: TuiTheme) -> None:
        super().__init__()
        self.title_text = title
        self.prefill = prefill
        self.theme = theme

    def compose(self) -> ComposeResult:
        """Compose the editor."""
        with Vertical(id="extension-editor"):
            yield Static(self.title_text, id="extension-editor-title", markup=False)
            yield EditorTextArea(self.prefill, id="extension-editor-field")
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Submit", "submit", "default")),
                id="extension-editor-buttons",
            )
            yield Static(key_help(("Ctrl+S", "submits")), id="extension-editor-help")

    def on_mount(self) -> None:
        """Focus the text."""
        self.query_one("#extension-editor-field", TextArea).focus()

    def action_submit(self) -> None:
        """Dismiss with the edited text."""
        self.dismiss(self.query_one("#extension-editor-field", TextArea).text)

    def action_cancel(self) -> None:
        """Close without submitting text."""
        self.dismiss(None)


class ToolsReferenceSearchInput(Input):
    """Search input that keeps tool-reference navigation local."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Close", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("enter", "open_selected", "Open", show=False, priority=True),
    ]

    def _reference(self) -> ToolsReferenceScreen:
        return cast(ToolsReferenceScreen, self.screen)

    def on_key(self, event: Key) -> None:
        """Route navigation without changing the search text."""
        if event.key == "up":
            event.stop()
            event.prevent_default()
            self._reference().action_cursor_up()
        elif event.key == "down":
            event.stop()
            event.prevent_default()
            self._reference().action_cursor_down()
        elif event.key == "escape":
            event.stop()
            event.prevent_default()
            self._reference().action_cancel()
        elif event.key == "enter":
            event.stop()
            event.prevent_default()
            self._reference().action_open_selected()

    def action_open_selected(self) -> None:
        self._reference().action_open_selected()


class ToolsReferenceScreen(FitsTerminal, ButtonActions, ModalScreen[None]):
    """Searchable tool table with navigable description details."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#tools-reference-list": 16,
    }

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Close"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "open_selected", "Open", show=False),
    ]

    def __init__(
        self,
        tools: Sequence[AgentTool],
        *,
        extension_sources: Mapping[str, str],
        theme: TuiTheme,
    ) -> None:
        super().__init__()
        self.extension_sources = dict(extension_sources)
        self.tools = self._order_tools(tools)
        self.visible_tools = self.tools
        self.theme = theme

    def compose(self) -> ComposeResult:
        """Compose the tool reference."""
        with Vertical(id="tools-reference"):
            yield Static("Available tools", id="tools-reference-title")
            yield ToolsReferenceSearchInput(placeholder="Search tools", id="tools-reference-search")
            yield Static(
                self._table_row("Tool", "Origin", "Description"),
                id="tools-reference-header",
            )
            yield ListView(id="tools-reference-list")
            yield ButtonRow(
                (
                    DialogButton("Close", CANCEL, "cancel"),
                    DialogButton("Open", "open_selected", "default"),
                ),
                id="tools-reference-buttons",
            )

    def on_mount(self) -> None:
        """Populate the list and focus search on open."""
        self._refresh_tools("")
        self.query_one("#tools-reference-search", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "tools-reference-search":
            event.stop()
            self._refresh_tools(event.value)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        """Open the selected tool's full description."""
        event.stop()
        self._open_tool(event.index)

    def action_cursor_up(self) -> None:
        self.query_one("#tools-reference-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        self.query_one("#tools-reference-list", ListView).action_cursor_down()

    def action_open_selected(self) -> None:
        tool_list = self.query_one("#tools-reference-list", ListView)
        if tool_list.index is not None:
            self._open_tool(tool_list.index)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _open_tool(self, index: int) -> None:
        if index >= len(self.visible_tools):
            return
        tool = self.visible_tools[index]
        self.app.push_screen(
            CommandOutputScreen(
                f"{tool.name} — {self._source_label(tool)}",
                tool.description or "No description",
                theme=self.theme,
            )
        )

    def _refresh_tools(self, query: str) -> None:
        needle = query.casefold().strip()
        self.visible_tools = tuple(
            tool
            for tool in self.tools
            if not needle
            or needle in tool.name.casefold()
            or needle in tool.label.casefold()
            or needle in tool.description.casefold()
            or needle in self._source_label(tool).casefold()
        )
        tool_list = self.query_one("#tools-reference-list", ListView)
        tool_list.clear()
        self.query_one(ButtonRow).set_dimmed("open_selected", not self.visible_tools)
        if not self.visible_tools:
            message = "No tools available." if not self.tools else "No tools match your search."
            tool_list.append(ListItem(Label(message, markup=False), disabled=True))
            return
        tool_list.extend(
            [
                ListItem(
                    Label(
                        self._table_row(
                            tool.name,
                            self._source_label(tool),
                            f"{len(tool.description)} chars",
                        ),
                        markup=False,
                    )
                )
                for tool in self.visible_tools
            ]
        )
        tool_list.index = 0

    def _order_tools(self, tools: Sequence[AgentTool]) -> tuple[AgentTool, ...]:
        tools_by_name = {tool.name: tool for tool in tools}
        builtins = sorted(
            (tool for tool in tools if tool.name not in self.extension_sources),
            key=lambda tool: tool.name.casefold(),
        )
        extension_tools: list[AgentTool] = []
        seen_extensions: set[str] = set()
        for extension in self.extension_sources.values():
            if extension in seen_extensions:
                continue
            seen_extensions.add(extension)
            extension_tools.extend(
                tools_by_name[tool_name]
                for tool_name, source in self.extension_sources.items()
                if source == extension and tool_name in tools_by_name
            )
        return tuple([*builtins, *extension_tools])

    def _table_row(self, name: str, source: str, description: str) -> str:
        name_width = max((len(tool.name) for tool in self.tools), default=len("Tool"))
        source_width = max(
            (len(self._source_label(tool)) for tool in self.tools),
            default=len("Origin"),
        )
        return (
            f"{name:<{max(name_width, len('Tool'))}}  "
            f"{source:<{max(source_width, len('Origin'))}}  {description}"
        )

    def _source_label(self, tool: AgentTool) -> str:
        extension = self.extension_sources.get(tool.name)
        return extension if extension is not None else "Built in"


class SessionPickerSearchInput(Input):
    """Search input that keeps session-picker navigation local to the picker."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Close", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("ctrl+f", "show_archived", "Archived", show=False, priority=True),
    ]

    def _picker(self) -> SessionPickerScreen:
        return cast(SessionPickerScreen, self.screen)

    async def _on_key(self, event: Key) -> None:
        """Switch views before Ctrl+F deletes a word, as it does in an input."""
        if event.key == "ctrl+f" and isinstance(self.screen, SessionPickerScreen):
            event.stop()
            event.prevent_default()
            self.screen.action_show_archived()
            return
        await super()._on_key(event)

    def on_key(self, event: Key) -> None:
        """Route picker control keys before the input edits its text."""
        if event.key == "up":
            event.stop()
            event.prevent_default()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            event.prevent_default()
            self.action_cursor_down()
        elif event.key in {"left", "right"} and isinstance(self.screen, SessionPickerScreen):
            event.stop()
            event.prevent_default()
            if event.key == "left":
                self.screen.action_focus_projects()
            else:
                self.screen.action_focus_sessions()
        elif event.key == "escape":
            event.stop()
            event.prevent_default()
            self.action_cancel()

    def action_cursor_up(self) -> None:
        """Move the session picker selection up."""
        self._picker().action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move the session picker selection down."""
        self._picker().action_cursor_down()

    def action_cancel(self) -> None:
        """Close the session picker."""
        self._picker().action_cancel()


@dataclass(frozen=True, slots=True)
class PromptTemplatePickerResult:
    """Action selected from the prompt-template picker."""

    action: Literal["insert", "edit"]
    template: PromptTemplate


class PromptTemplateSearchInput(SessionPickerSearchInput):
    """The session picker's search input, in a picker whose Escape cancels."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]


class PromptTemplatePickerScreen(
    FitsTerminal, ButtonActions, ModalScreen[PromptTemplatePickerResult | None]
):
    """Searchable picker for loaded prompt templates."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#prompt-template-picker-list": 16}

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "select_cursor", "Select", show=False),
        Binding("ctrl+e", "edit_cursor", "Edit", show=False, priority=True),
    ]

    def __init__(self, templates: Sequence[PromptTemplate]) -> None:
        super().__init__()
        self.templates = tuple(sorted(templates, key=lambda item: item.name.lower()))
        self.visible_templates = self.templates

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-template-picker"):
            yield Static("Prompt templates", id="prompt-template-picker-title")
            yield PromptTemplateSearchInput(
                placeholder="Search prompt templates", id="prompt-template-picker-search"
            )
            yield ListView(id="prompt-template-picker-list")
            yield item_buttons(
                DialogButton("Edit…", "edit_cursor"), id="prompt-template-picker-item-buttons"
            )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Insert", "select_cursor", "default")),
                id="prompt-template-picker-buttons",
            )
            yield Static("", id="prompt-template-picker-help")

    def on_mount(self) -> None:
        self.query_one("#prompt-template-picker-search", Input).focus()
        self._refresh_list()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "prompt-template-picker-search":
            return
        event.stop()
        query = event.value.casefold()
        self.visible_templates = tuple(
            template
            for template in self.templates
            if query in template.name.casefold() or query in (template.description or "").casefold()
        )
        self._refresh_list()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "prompt-template-picker-search":
            event.stop()
            self.action_select_cursor()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        event.stop()
        self.action_select_cursor()

    def action_cursor_up(self) -> None:
        self.query_one("#prompt-template-picker-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        self.query_one("#prompt-template-picker-list", ListView).action_cursor_down()

    def action_select_cursor(self) -> None:
        template = self._selected_template()
        if template is not None:
            self.dismiss(PromptTemplatePickerResult(action="insert", template=template))

    def action_edit_cursor(self) -> None:
        """Open the selected template in Tau's prompt editor."""
        template = self._selected_template()
        if template is not None:
            self.dismiss(PromptTemplatePickerResult(action="edit", template=template))

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _selected_template(self) -> PromptTemplate | None:
        picker_list = self.query_one("#prompt-template-picker-list", ListView)
        index = picker_list.index
        if index is None or index >= len(self.visible_templates):
            return None
        return self.visible_templates[index]

    def _refresh_list(self) -> None:
        picker_list = self.query_one("#prompt-template-picker-list", ListView)
        picker_list.clear()
        picker_list.extend(
            ListItem(
                Label(
                    f"/{template.name} — {template.description or 'No description'}",
                    markup=False,
                )
            )
            for template in self.visible_templates
        )
        picker_list.index = 0 if self.visible_templates else None
        none = not self.visible_templates
        self.query_one("#prompt-template-picker-item-buttons", ButtonRow).set_dimmed(
            "edit_cursor", none
        )
        self.query_one("#prompt-template-picker-buttons", ButtonRow).set_dimmed(
            "select_cursor", none
        )
        if self.visible_templates:
            help_text = key_help(("Ctrl+E", "edits"))
        elif self.templates:
            help_text = key_help(status="No matching prompt templates")
        else:
            help_text = key_help(status="No prompt templates loaded")
        self.query_one("#prompt-template-picker-help", Static).update(help_text)


class PromptTemplateEditorScreen(ButtonActions, ModalScreen[str | None]):
    """Edit one prompt-template Markdown file inside the TUI."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "save", "Save", show=False, priority=True),
    ]

    def __init__(self, template: PromptTemplate, source: str) -> None:
        super().__init__()
        self.template = template
        self.source = source

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-template-editor"):
            yield Static(f"Edit /{self.template.name}", id="prompt-template-editor-title")
            yield Static(str(self.template.path), id="prompt-template-editor-path")
            yield EditorTextArea(self.source, id="prompt-template-editor-input")
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Save", "save", "default")),
                id="prompt-template-editor-buttons",
            )
            yield Static(key_help(("Ctrl+S", "saves")), id="prompt-template-editor-help")

    def on_mount(self) -> None:
        self.query_one("#prompt-template-editor-input", TextArea).focus()

    def action_save(self) -> None:
        source = self.query_one("#prompt-template-editor-input", TextArea).text
        self.dismiss(source)

    def action_cancel(self) -> None:
        self.dismiss(None)


class SidebarFileEditor(Vertical):
    """Main-area editor for a file selected from the session sidebar.

    A panel: Save writes the file in place and the editor stays open, so Close
    is the way out. Enter is the editor's own new line; Ctrl+S and the Save
    button save, Escape and the Close button close.
    """

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "close", "Close", show=False, priority=True),
        Binding("ctrl+s", "save", "Save", show=False, priority=True),
    ]

    def __init__(
        self,
        *,
        handle: MainViewHandle,
        path: Path,
        label: str,
        kind: str,
        source: str,
        content: bytes,
    ) -> None:
        super().__init__(id="sidebar-file-editor")
        self.handle = handle
        self.path = path
        self.label = label
        self.kind = kind
        self.source = source
        self._saved_source = source
        # The exact bytes read, which a save must still find in the file.
        self._content = content
        self._saving = False
        self._close_alert: ChoiceDialog | None = None

    def compose(self) -> ComposeResult:
        yield Static(f"Edit {self.kind}: {self.label}", id="sidebar-file-editor-title")
        yield Static(str(self.path), id="sidebar-file-editor-path")
        yield EditorTextArea(self.source, id="sidebar-file-editor-input")
        yield ButtonRow(
            (DialogButton("Close", "close", "cancel"), DialogButton("Save", "save", "default")),
            id="sidebar-file-editor-buttons",
        )
        yield Static(
            key_help(("Ctrl+S", "saves"), ("Esc", "closes")),
            id="sidebar-file-editor-help",
        )
        yield Static("", id="sidebar-file-editor-status")

    def on_mount(self) -> None:
        self.query_one("#sidebar-file-editor-input", TextArea).focus()

    @property
    def is_dirty(self) -> bool:
        """Return whether the mounted editor differs from its last saved source."""
        try:
            source = self.query_one("#sidebar-file-editor-input", TextArea).text
        except NoMatches:
            return False
        return source != self._saved_source

    def _on_top(self) -> bool:
        """Whether the editor's screen is the one in front, with no dialog over it."""
        return self.is_attached and self.app.screen is self.screen

    def _refuse_while_saving(self) -> bool:
        """Say so and return True when a save is still running."""
        if not self._saving:
            return False
        cast(TauTuiApp, self.app)._notify(f"Still saving {self.label}.", severity="warning")
        return True

    def _update_buttons(self) -> None:
        """Dim both buttons while a save runs: each waits for it to end."""
        with suppress(NoMatches):
            row = self.query_one("#sidebar-file-editor-buttons", ButtonRow)
            for value in ("close", "save"):
                row.set_dimmed(value, self._saving)

    async def on_button_row_pressed(self, event: ButtonRow.Pressed) -> None:
        """Run the pressed button's action."""
        event.stop()
        await self.run_action(event.button.value)

    def action_save(self) -> None:
        """Write the current editor contents without closing the editor."""
        if not self._on_top() or self._refuse_while_saving():
            return
        self.app.run_worker(self._save(self._begin_save()), exclusive=False)

    def _set_status(self, message: str) -> None:
        # A save can finish after the editor was torn down; drop the status then.
        with suppress(NoMatches):
            self.query_one("#sidebar-file-editor-status", Static).update(message)

    def _begin_save(self) -> str:
        """Mark a save as running and return the text it writes."""
        text = self.query_one("#sidebar-file-editor-input", TextArea).text
        # Set before the worker starts, so a second Ctrl+S finds it saving.
        self._saving = True
        self._update_buttons()
        self._set_status("Saving…")
        return text

    async def _save(self, source: str) -> bool:
        """Write `source`; return whether the file was saved."""
        replacement = source.encode("utf-8")
        app = cast(TauTuiApp, self.app)
        try:
            await app.client.save_resource_file(str(self.path), replacement, expected=self._content)
        except Exception as exc:  # noqa: BLE001 - filesystem worker boundary
            message = f"Could not save {self.path}: {exc}"
            self._set_status(message)
            app._notify(message, severity="error")
            return False
        else:
            self._content = replacement
            self._saved_source = source
            message = f"Saved {self.path}"
            self._set_status(message)
            app._notify(message)
            return True
        finally:
            self._saving = False
            self._update_buttons()
            with suppress(NoMatches):
                self.query_one("#sidebar-file-editor-input", TextArea).read_only = False

    def action_close(self) -> None:
        """Close the editor, asking first when it holds unsaved edits."""
        if not self._on_top() or self._refuse_while_saving():
            return
        if not self.is_dirty:
            self.handle.close()
            return
        self._close_alert = ChoiceDialog(
            f"Save changes to {self.label}?",
            "Your changes are lost if you don't save them.",
            (
                DialogButton("Don't Save", "discard", "plain"),
                DialogButton("Cancel", CANCEL, "cancel"),
                DialogButton("Save", "save", "default"),
            ),
        )
        self.app.push_screen(self._close_alert, self._close_after)

    def on_unmount(self) -> None:
        # Torn down under its alert (a reload, a session switch, another main
        # view): the question no longer has anything to answer for.
        # Only from the top: `dismiss` pops whatever screen is on top. An alert
        # left under another modal is answered later, and harmlessly.
        alert, self._close_alert = self._close_alert, None
        if alert is not None and self.app.screen is alert:
            alert.dismiss(None)

    def _close_after(self, choice: str | None) -> None:
        self._close_alert = None
        if not self.is_attached:
            # Something else closed the editor while the alert was up.
            return
        if choice == "discard":
            self.handle.close()
        elif choice == "save":
            # Read-only until the save ends, so nothing typed meanwhile is
            # lost when the editor closes behind it.
            self.query_one("#sidebar-file-editor-input", TextArea).read_only = True
            self.app.run_worker(self._save_and_close(self._begin_save()), exclusive=False)
        else:
            self.query_one("#sidebar-file-editor-input", TextArea).focus()

    async def _save_and_close(self, source: str) -> None:
        if await self._save(source) and not self.is_dirty:
            self.handle.close()


class SessionPickerScreen(FitsTerminal, ButtonActions, ModalScreen[str | None]):
    """Project-and-session navigator for indexed sessions."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#session-picker-project-list": 16,
        "#session-picker-list": 16,
    }
    # On a short terminal each list gives way to a single row.
    FIT_LEAST: ClassVar[int] = 1

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Close"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("left", "focus_projects", "Projects", show=False),
        Binding("right", "focus_sessions", "Sessions", show=False),
        Binding("enter", "select_cursor", "Select", show=False),
        Binding("ctrl+f", "show_archived", "Archived", show=False, priority=True),
    ]

    CSS = """
    #session-picker {
        width: 110;
        max-width: 94%;
        height: auto;
        max-height: 90%;
    }

    #session-picker-title {
        margin-bottom: 0;
    }

    #session-picker-tabs {
        height: 1;
    }

    #session-picker-tabs Button {
        height: 1;
        min-width: 0;
        width: 1fr;
        border: none;
    }

    #session-picker-tabs Button.-active {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
        text-style: bold;
    }

    #session-picker-columns {
        height: auto;
        border: solid $tau-border;
        background: $tau-transcript-background;
    }

    .session-picker-column {
        height: auto;
        background: $tau-transcript-background;
    }

    #session-picker-project-column {
        width: 34;
        border-right: solid $tau-border;
    }

    #session-picker-session-column {
        width: 1fr;
    }

    .session-picker-column-title {
        height: 1;
        padding: 0 1;
        color: $tau-muted-text;
        text-style: bold;
    }

    .-active-column > .session-picker-column-title {
        color: $tau-accent;
    }

    #session-picker-project-list,
    #session-picker-list {
        height: auto;
        max-height: 16;
        border: none;
        background: $tau-transcript-background;
    }

    #session-picker-list {
        padding: 0 1;
    }

    #session-picker-foot {
        height: auto;
        margin-top: 1;
    }

    #session-picker-item-buttons {
        width: auto;
    }

    #session-picker-foot > #session-picker-help {
        width: 1fr;
        margin: 0 0 0 2;
    }
    """

    def __init__(
        self,
        records: Sequence[SessionCompletionRecord],
        *,
        archived_records: Sequence[SessionCompletionRecord] = (),
        local_cwd: Path,
        theme: TuiTheme,
        loading_other_projects: bool = False,
        current_project_loaded: bool = True,
    ) -> None:
        super().__init__()
        self.records = tuple(records)
        self.archived_records = tuple(archived_records)
        self.showing_archived = False
        # An archived session being restored on its way to resuming.
        self.resuming = False
        self.local_cwd = local_cwd.resolve()
        self.theme = theme
        self.search_value = ""
        self.active_column: Literal["projects", "sessions"] = "sessions"
        self.hidden_cwds: set[Path] = set()
        self.records_by_project = self._group_records_by_project()
        self.project_cwds = tuple(self.records_by_project)
        self.selected_project_index = 0
        self.visible_records: tuple[SessionCompletionRecord, ...] = ()
        self.loading_other_projects = loading_other_projects
        self.current_project_loaded = current_project_loaded

    def compose(self) -> ComposeResult:
        """Compose project and session columns under one search field."""
        with Vertical(id="session-picker"):
            yield Static("Sessions", id="session-picker-title")
            with Horizontal(id="session-picker-tabs"):
                yield Button("Active", id="session-picker-active-tab")
                yield Button("Archived", id="session-picker-archived-tab")
            yield SessionPickerSearchInput(
                placeholder="Search sessions in selected project",
                id="session-picker-search",
            )
            with Horizontal(id="session-picker-columns"):
                with Vertical(
                    id="session-picker-project-column",
                    classes="session-picker-column",
                ):
                    yield Static("Projects", classes="session-picker-column-title")
                    yield OptionList(id="session-picker-project-list", markup=False, compact=True)
                with Vertical(
                    id="session-picker-session-column",
                    classes="session-picker-column -active-column",
                ):
                    yield Static(
                        "",
                        id="session-picker-session-title",
                        classes="session-picker-column-title",
                    )
                    yield OptionList(id="session-picker-list", markup=False, compact=True)
            # Commands on the highlighted project or session, which leave the
            # picker open; the view decides which of the two applies. They
            # share their line with the help, so a short terminal keeps a row.
            with Horizontal(id="session-picker-foot"):
                yield item_buttons(
                    DialogButton("Archive", "archive_cursor"),
                    DialogButton("Unarchive", "unarchive_cursor"),
                    id="session-picker-item-buttons",
                )
                yield Static("", id="session-picker-help")
            yield ButtonRow(
                (
                    DialogButton("Close", CANCEL, "cancel"),
                    DialogButton("Resume", "select_cursor", "default"),
                ),
                id="session-picker-buttons",
            )

    def on_mount(self) -> None:
        """Start in the current project's recent-session column."""
        self.query_one("#session-picker-search", Input).focus()
        self._refresh_tabs()
        self._refresh_project_list()
        self._refresh_session_list()
        self._update_help()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "session-picker-active-tab":
            self._set_archive_view(False)
        elif event.button.id == "session-picker-archived-tab":
            self._set_archive_view(True)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter sessions in the selected project."""
        if event.input.id != "session-picker-search":
            return
        event.stop()
        self.search_value = event.value
        self._refresh_session_list()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "session-picker-search":
            return
        event.stop()
        self.action_select_cursor()

    def on_key(self, event: Key) -> None:
        """Route navigation while keeping typing focus in the search field."""
        actions = {
            "up": self.action_cursor_up,
            "down": self.action_cursor_down,
            "left": self.action_focus_projects,
            "right": self.action_focus_sessions,
            "enter": self.action_select_cursor,
            "delete": self._toggle_archived,
        }
        action = actions.get(event.key)
        if action is not None:
            event.stop()
            action()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        """Show sessions for the highlighted project immediately."""
        if event.option_list.id != "session-picker-project-list":
            return
        index = event.option_index
        if index == self.selected_project_index:
            return
        self.selected_project_index = index
        self._refresh_session_list()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if event.option_list.id == "session-picker-project-list":
            self.selected_project_index = event.option_index
            self._refresh_session_list()
            self.action_focus_sessions()
            return
        self._select_visible_record()

    def action_cursor_up(self) -> None:
        self._active_list().action_cursor_up()

    def action_cursor_down(self) -> None:
        self._active_list().action_cursor_down()

    def action_focus_projects(self) -> None:
        self._set_active_column("projects")

    def action_focus_sessions(self) -> None:
        self._set_active_column("sessions")

    def action_select_cursor(self) -> None:
        """Open the highlighted project's sessions, or resume the session."""
        if self.active_column == "projects":
            self.action_focus_sessions()
        else:
            self._select_visible_record()

    def action_show_active(self) -> None:
        self._set_archive_view(False)

    def action_show_archived(self) -> None:
        self._set_archive_view(not self.showing_archived)

    def _set_archive_view(self, show_archived: bool) -> None:
        if self.showing_archived == show_archived:
            return
        selected_cwd = self.project_cwds[self.selected_project_index] if self.project_cwds else None
        self.showing_archived = show_archived
        self.records_by_project = self._group_records_by_project()
        self.project_cwds = tuple(self.records_by_project)
        if selected_cwd in self.project_cwds:
            self.selected_project_index = self.project_cwds.index(selected_cwd)
        else:
            self.selected_project_index = 0
        self._refresh_tabs()
        self._refresh_project_list()
        self._refresh_session_list()

    def action_archive_cursor(self) -> None:
        """Archive the highlighted session or project, in the active view."""
        if not self.showing_archived:
            self._toggle_archived()

    def action_unarchive_cursor(self) -> None:
        """Unarchive the highlighted session or project, in the archived view."""
        if self.showing_archived:
            self._toggle_archived()

    def _toggle_archived(self) -> None:
        """Archive or unarchive the highlighted session or project, as the view has it."""
        app = cast(TauTuiApp, self.app)
        if not self._project_has_sessions():
            return
        if self.active_column == "projects":
            cwd = self.project_cwds[self.selected_project_index]
            worker = (
                app._unarchive_session_project(cwd, self)
                if self.showing_archived
                else app._archive_session_project(cwd, self)
            )
            app.run_worker(worker, exclusive=False)
            return
        index = self.query_one("#session-picker-list", OptionList).highlighted
        if index is not None and index < len(self.visible_records):
            record = self.visible_records[index]
            worker = (
                app._unarchive_session_record(record, self)
                if self.showing_archived
                else app._archive_session_record(record, self)
            )
            app.run_worker(worker, exclusive=False)

    async def _remove_records(self, cwd: Path, session_id: str | None = None) -> None:
        """Move newly archived metadata out of the active picker."""
        if self.app.screen is not self:
            return
        resolved_cwd = Path(cwd).resolve()
        if session_id is None:
            moved = tuple(
                record for record in self.records if Path(record.cwd).resolve() == resolved_cwd
            )
            self.records = tuple(
                record for record in self.records if Path(record.cwd).resolve() != resolved_cwd
            )
            self.archived_records = (*self.archived_records, *moved)
            self.hidden_cwds.add(resolved_cwd)
        else:
            record = self._record_by_id(session_id)
            self.records = tuple(item for item in self.records if item.id != session_id)
            self.archived_records = (*self.archived_records, record)
            if not any(Path(item.cwd).resolve() == resolved_cwd for item in self.records):
                self.hidden_cwds.add(resolved_cwd)
        self._rebuild_visible_records()

    async def _restore_records(self, cwd: Path, session_id: str | None = None) -> None:
        """Move restored metadata from the archived picker into the active list."""
        if self.app.screen is not self:
            return
        resolved_cwd = Path(cwd).resolve()
        if session_id is None:
            restored = tuple(
                record
                for record in self.archived_records
                if Path(record.cwd).resolve() == resolved_cwd
            )
            self.records = (*self.records, *restored)
            self.archived_records = tuple(
                record
                for record in self.archived_records
                if Path(record.cwd).resolve() != resolved_cwd
            )
        else:
            self.records = (*self.records, self._record_by_id(session_id))
            self.archived_records = tuple(
                record for record in self.archived_records if record.id != session_id
            )
        self.hidden_cwds.discard(resolved_cwd)
        self._rebuild_visible_records()

    def _record_by_id(self, session_id: str) -> SessionCompletionRecord:
        return next(
            record for record in (*self.records, *self.archived_records) if record.id == session_id
        )

    def _rebuild_visible_records(self) -> None:
        self.records_by_project = self._group_records_by_project()
        self.project_cwds = tuple(self.records_by_project)
        if self.project_cwds:
            self.selected_project_index = min(
                self.selected_project_index, len(self.project_cwds) - 1
            )
        else:
            self.selected_project_index = 0
        self._refresh_project_list()
        self._refresh_session_list()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def update_records(
        self,
        records: Sequence[SessionCompletionRecord],
        *,
        archived_records: Sequence[SessionCompletionRecord] | None = None,
        loading_other_projects: bool = False,
    ) -> None:
        """Replace records after background loading while preserving navigation."""
        selected_cwd = self.project_cwds[self.selected_project_index] if self.project_cwds else None
        session_list = self.query_one("#session-picker-list", OptionList)
        selected_session_id = None
        if session_list.highlighted is not None and session_list.highlighted < len(
            self.visible_records
        ):
            selected_session_id = self.visible_records[session_list.highlighted].id

        self.records = tuple(records)
        if archived_records is not None:
            self.archived_records = tuple(archived_records)
        self.records_by_project = self._group_records_by_project()
        self.project_cwds = tuple(self.records_by_project)
        try:
            self.selected_project_index = self.project_cwds.index(selected_cwd)
        except ValueError:
            self.selected_project_index = 0
        self.loading_other_projects = loading_other_projects
        self.current_project_loaded = True
        self._refresh_project_list()
        self._refresh_session_list()

        if selected_session_id is not None:
            for index, record in enumerate(self.visible_records):
                if record.id == selected_session_id:
                    session_list.highlighted = index
                    break

    def finish_loading(self) -> None:
        """Remove the loading state when a background refresh fails."""
        self.loading_other_projects = False
        self._update_help()

    def _active_list(self) -> OptionList:
        selector = (
            "#session-picker-project-list"
            if self.active_column == "projects"
            else "#session-picker-list"
        )
        return self.query_one(selector, OptionList)

    def _set_active_column(self, column: Literal["projects", "sessions"]) -> None:
        self.active_column = column
        projects = self.query_one("#session-picker-project-column", Vertical)
        sessions = self.query_one("#session-picker-session-column", Vertical)
        projects.set_class(column == "projects", "-active-column")
        sessions.set_class(column == "sessions", "-active-column")
        self._update_help()

    def _select_visible_record(self) -> None:
        index = self.query_one("#session-picker-list", OptionList).highlighted
        if index is None or index >= len(self.visible_records):
            return
        record = self.visible_records[index]
        if self.showing_archived:
            # Only the active index resumes: an archived session is restored
            # on the way back, as opening an archived item restores it.
            if self.resuming:
                return
            self.resuming = True
            app = cast(TauTuiApp, self.app)
            app.run_worker(app._restore_and_resume_session(record, self), exclusive=False)
            return
        self.dismiss(record.id)

    def _group_records_by_project(
        self,
    ) -> dict[Path, tuple[SessionCompletionRecord, ...]]:
        """Group the selected tab's records once for linear picker refreshes."""
        source = self.archived_records if self.showing_archived else self.records
        grouped: dict[Path, list[SessionCompletionRecord]] = {self.local_cwd: []}
        for record in source:
            cwd = Path(record.cwd).resolve()
            if not self.showing_archived and cwd in self.hidden_cwds:
                continue
            grouped.setdefault(cwd, []).append(record)
        return {cwd: tuple(records) for cwd, records in grouped.items()}

    def _refresh_tabs(self) -> None:
        active = self.query_one("#session-picker-active-tab", Button)
        archived = self.query_one("#session-picker-archived-tab", Button)
        active.set_class(not self.showing_archived, "-active")
        archived.set_class(self.showing_archived, "-active")
        self.query_one("#session-picker-search", Input).placeholder = (
            "Search archived sessions in selected project"
            if self.showing_archived
            else "Search sessions in selected project"
        )

    def _refresh_project_list(self) -> None:
        project_list = self.query_one("#session-picker-project-list", OptionList)
        items: list[str] = []
        for cwd in self.project_cwds:
            marker = "● " if cwd == self.local_cwd else "  "
            folder_name = cwd.name or str(cwd)
            items.append(f"{marker}{folder_name}")
        project_list.set_options(items)
        project_list.highlighted = self.selected_project_index if self.project_cwds else None

    def _refresh_session_list(self) -> None:
        label = "Archived sessions" if self.showing_archived else "Recent sessions"
        if not self.project_cwds:
            self.visible_records = ()
            self.query_one("#session-picker-session-title", Static).update(label)
        else:
            selected_cwd = self.project_cwds[self.selected_project_index]
            self.query_one("#session-picker-session-title", Static).update(
                f"{label} — {selected_cwd}"
            )
            project_records = self.records_by_project[selected_cwd]
            self.visible_records = _filter_session_records(project_records, self.search_value)
        session_list = self.query_one("#session-picker-list", OptionList)
        session_list.set_options(_session_picker_label(record) for record in self.visible_records)
        session_list.highlighted = 0 if self.visible_records else None
        self._update_help()

    def _update_help(self) -> None:
        other_view = ("Ctrl+F", "shows active" if self.showing_archived else "shows archived")
        if self.loading_other_projects and not self.current_project_loaded:
            text = key_help(status="Loading sessions…")
        elif self.loading_other_projects:
            text = key_help(status=("Loading other projects…", "Current sessions are ready"))
        elif not self.project_cwds:
            text = key_help(status="No active sessions or projects")
        elif not self.visible_records and self.active_column == "sessions":
            text = key_help(("←", "selects project"), other_view, status="No matching sessions")
        elif self.active_column == "projects":
            text = key_help(("↑/↓", "selects project"), ("→", "opens sessions"), other_view)
        else:
            text = key_help(("←", "selects project"), other_view)
        self.query_one("#session-picker-help", Static).update(text)
        self._update_buttons()

    def _update_buttons(self) -> None:
        """Dim the buttons that do nothing for the highlighted row.

        Resume is dimmed on a project, which Enter opens instead, as a tree
        opens a folder; Archive in the archived view and Unarchive in the
        active one.
        """
        row = self.query_one("#session-picker-buttons", ButtonRow)
        on_projects = self.active_column == "projects"
        row.set_dimmed("select_cursor", on_projects or not self.visible_records)
        nothing = (not self.project_cwds if on_projects else not self.visible_records) or (
            not self._project_has_sessions()
        )
        item = self.query_one("#session-picker-item-buttons", ButtonRow)
        item.set_dimmed("archive_cursor", nothing or self.showing_archived)
        item.set_dimmed("unarchive_cursor", nothing or not self.showing_archived)

    def _project_has_sessions(self) -> bool:
        """Whether the highlighted project has sessions in this view."""
        if not self.project_cwds:
            return False
        cwd = self.project_cwds[self.selected_project_index]
        return bool(self.records_by_project.get(cwd))


class SkillPickerSearchInput(Input):
    """Search input that keeps skill-picker navigation local."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
    ]

    def _picker(self) -> SkillPickerScreen:
        return cast(SkillPickerScreen, self.screen)

    def on_key(self, event: Key) -> None:
        """Route picker control keys before the input edits its text."""
        if event.key == "up":
            event.stop()
            event.prevent_default()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            event.prevent_default()
            self.action_cursor_down()
        elif event.key == "escape":
            event.stop()
            event.prevent_default()
            self.action_cancel()

    def action_cursor_up(self) -> None:
        self._picker().action_cursor_up()

    def action_cursor_down(self) -> None:
        self._picker().action_cursor_down()

    def action_cancel(self) -> None:
        self._picker().action_cancel()


@dataclass(frozen=True, slots=True)
class SkillPickerResult:
    """A skill selection and the requested inspection action."""

    skill: Skill
    action: Literal["insert", "transcript"]


class SkillPickerScreen(FitsTerminal, ButtonActions, ModalScreen[SkillPickerResult | None]):
    """Searchable modal containing every loaded skill."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#skill-picker-list": 16,
        "#skill-picker-detail": 8,
    }
    FIT_LEAST_OF: ClassVar[Mapping[str, int]] = {"#skill-picker-detail": 1}

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("enter", "select_cursor", "Insert", show=False, priority=True),
    ]

    def __init__(self, skills: Sequence[Skill], *, theme: TuiTheme) -> None:
        super().__init__()
        self.skills = tuple(sorted(skills, key=lambda skill: skill.name.casefold()))
        self.visible_skills = self.skills
        self.theme = theme

    def compose(self) -> ComposeResult:
        with Vertical(id="skill-picker"):
            yield Static("Skills", id="skill-picker-title")
            yield SkillPickerSearchInput(placeholder="Search skills", id="skill-picker-search")
            yield ListView(id="skill-picker-list")
            # The highlighted skill's whole description; the row cuts it short.
            # The mouse scrolls a long one, and Show Full shows the whole file.
            with VerticalScroll(id="skill-picker-detail", can_focus=False):
                yield Static("", id="skill-picker-detail-text", markup=False)
            yield ButtonRow(
                (
                    _CANCEL_BUTTON,
                    DialogButton("Show Full", "show_in_transcript"),
                    DialogButton("Insert", "select_cursor", "default"),
                ),
                id="skill-picker-buttons",
            )
            yield Static("", id="skill-picker-help")

    def on_mount(self) -> None:
        self.query_one("#skill-picker-search", Input).focus()
        self._refresh_skill_list("")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "skill-picker-search":
            event.stop()
            self._refresh_skill_list(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "skill-picker-search":
            event.stop()
            self._select_visible_skill()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        event.stop()
        self._select_visible_skill()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        event.stop()
        self._show_detail()

    def _show_detail(self) -> None:
        skill = self._selected_skill()
        detail = self.query_one("#skill-picker-detail", VerticalScroll)
        detail.display = skill is not None
        if skill is not None:
            text = skill.description or "No description"
            self.query_one("#skill-picker-detail-text", Static).update(text)
            detail.scroll_home(animate=False)

    def action_cursor_up(self) -> None:
        skill_list = self.query_one("#skill-picker-list", ListView)
        if skill_list.index is not None:
            skill_list.index = max(0, skill_list.index - 1)

    def action_cursor_down(self) -> None:
        skill_list = self.query_one("#skill-picker-list", ListView)
        if skill_list.index is not None:
            skill_list.index = min(len(self.visible_skills) - 1, skill_list.index + 1)

    def action_select_cursor(self) -> None:
        skill = self._selected_skill()
        if skill is not None:
            self.dismiss(SkillPickerResult(skill, "insert"))

    def action_show_in_transcript(self) -> None:
        skill = self._selected_skill()
        if skill is not None:
            self.dismiss(SkillPickerResult(skill, "transcript"))

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _selected_skill(self) -> Skill | None:
        index = self.query_one("#skill-picker-list", ListView).index
        if index is None or not self.visible_skills:
            return None
        return self.visible_skills[index]

    def _select_visible_skill(self) -> None:
        self.action_select_cursor()

    def _refresh_skill_list(self, search: str) -> None:
        query = search.casefold().strip()
        self.visible_skills = tuple(
            skill
            for skill in self.skills
            if not query
            or query in skill.name.casefold()
            or query in (skill.description or "").casefold()
        )
        skill_list = self.query_one("#skill-picker-list", ListView)
        skill_list.clear()
        skill_list.extend(
            ListItem(
                Horizontal(
                    Label(skill.name, classes="skill-picker-name", markup=False),
                    Label(
                        skill.description or "No description",
                        classes="skill-picker-description",
                        markup=False,
                    ),
                    classes="skill-picker-row",
                )
            )
            for skill in self.visible_skills
        )
        skill_list.index = 0 if self.visible_skills else None
        self._show_detail()
        row = self.query_one(ButtonRow)
        for value in ("show_in_transcript", "select_cursor"):
            row.set_dimmed(value, not self.visible_skills)
        if not self.skills:
            help_text = key_help(status="No skills loaded")
        elif not self.visible_skills:
            help_text = key_help(status="No matching skills")
        else:
            count = len(self.visible_skills)
            help_text = key_help(status=f"{count} skill{'' if count == 1 else 's'}")
        self.query_one("#skill-picker-help", Static).update(help_text)


@dataclass(frozen=True, slots=True)
class TreePickerResult:
    """Tree-picker branch selection."""

    entry_id: str
    summarize: bool = False
    custom_instructions: str | None = None


class _TreePickerListItem(ListItem):
    """Tree entry that keeps inline label colors readable when highlighted."""

    def __init__(
        self,
        choice: SessionTreeChoice,
        *,
        theme: TuiTheme,
        show_label_timestamp: bool = False,
    ) -> None:
        self.choice = choice
        self.theme = theme
        self.show_label_timestamp = show_label_timestamp
        super().__init__(
            Label(
                _tree_picker_label(
                    choice,
                    theme=theme,
                    show_label_timestamp=show_label_timestamp,
                ),
                markup=False,
            )
        )

    def watch_highlighted(self, value: bool) -> None:
        """Recolor inline label spans when the list highlight changes."""
        super().watch_highlighted(value)
        self.query_one(Label).update(
            _tree_picker_label(
                self.choice,
                theme=self.theme,
                highlighted=value,
                show_label_timestamp=self.show_label_timestamp,
            )
        )


#: Keys the session tree uses for its own actions, which the configured
#: tool-output key cannot take over.
_TREE_PICKER_KEYS = frozenset({"escape", "up", "down", "enter", "s", "c", "l", "ctrl+f", "ctrl+l"})


class TreePickerScreen(FitsTerminal, ButtonActions, ModalScreen[TreePickerResult | None]):
    """Modal picker for branching from a previous session entry."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#tree-picker-list": 16}

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Close"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "select_cursor", "Branch", show=False),
        Binding("s", "select_with_summary", "Summarize", show=False),
        Binding("c", "select_with_custom_summary", "Custom summary", show=False),
        Binding("l", "edit_label", "Label", show=False),
        Binding("ctrl+f", "toggle_labeled_only", "Labeled", show=False),
        Binding("ctrl+l", "toggle_label_timestamps", "Label time", show=False),
    ]

    def __init__(
        self,
        choices: Sequence[SessionTreeChoice],
        *,
        theme: TuiTheme,
        on_label_change: Callable[[str, str | None], Awaitable[float]] | None = None,
        tool_calls_key: str = "ctrl+o",
    ) -> None:
        super().__init__()
        self.choices = tuple(choices)
        self.theme = theme
        self.on_label_change = on_label_change
        # The transcript's tool-output key, unless it is one of the tree's own
        # keys. Ctrl+T, the tree's old key, still works for a release but is
        # not shown: everywhere else it is thinking.
        keys = [
            key
            for key in (part.strip() for part in tool_calls_key.split(","))
            if key and key not in _TREE_PICKER_KEYS
        ] or ["ctrl+o"]
        self.tool_calls_keys = frozenset(keys) | {"ctrl+t"}
        self.tool_calls_hint = _key_hint(keys[0])
        self.show_tool_calls = True
        self.labeled_only = False
        self.show_label_timestamps = False
        # A label being saved: Label… waits for it.
        self.saving_label = False

    def compose(self) -> ComposeResult:
        """Compose the tree picker."""
        with Vertical(id="tree-picker"):
            yield Static("Session tree", id="tree-picker-title")
            yield ListView(
                *self._list_items(),
                id="tree-picker-list",
            )
            # Labelling an entry leaves the tree open: it is the entry's own
            # command. The buttons below finish with the entry.
            yield item_buttons(DialogButton("Label…", "edit_label"), id="tree-picker-item-buttons")
            yield Static(
                self._help_text(),
                id="tree-picker-help",
            )
            yield ButtonRow(
                (
                    DialogButton("Close", CANCEL, "cancel"),
                    DialogButton("Branch with Summary", "select_with_summary", "plain"),
                    DialogButton("Branch", "select_cursor", "default"),
                ),
                id="tree-picker-buttons",
            )

    def on_mount(self) -> None:
        """Focus the tree list for keyboard navigation."""
        tree_list = self.query_one("#tree-picker-list", ListView)
        tree_list.index = _active_tree_choice_index(self.choices)
        tree_list.focus()
        self._update_buttons()

    def _update_buttons(self) -> None:
        """Dim the buttons when there is no entry, or no way, to act on."""
        row = self.query_one("#tree-picker-buttons", ButtonRow)
        nothing = not self._visible_choices()
        row.set_dimmed("select_cursor", nothing)
        row.set_dimmed("select_with_summary", nothing)
        self.query_one("#tree-picker-item-buttons", ButtonRow).set_dimmed(
            "edit_label", nothing or self.on_label_change is None or self.saving_label
        )

    def on_key(self, event: Key) -> None:
        """Route tree picker keys to the list."""
        if event.key == "up":
            event.stop()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            self.action_cursor_down()
        elif event.key == "enter":
            event.stop()
            self.action_select_cursor()
        elif event.key == "s":
            event.stop()
            self.action_select_with_summary()
        elif event.key == "c":
            event.stop()
            self.action_select_with_custom_summary()
        elif event.key in self.tool_calls_keys:
            event.stop()
            self.action_toggle_tool_calls()
        elif event.key == "l":
            event.stop()
            self.action_edit_label()
        elif event.key == "ctrl+f":
            event.stop()
            self.action_toggle_labeled_only()
        elif event.key == "ctrl+l":
            event.stop()
            self.action_toggle_label_timestamps()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        """Branch from the clicked or selected entry."""
        if isinstance(event.item, _TreePickerListItem):
            self._branch(event.item.choice)

    def action_cursor_up(self) -> None:
        """Move to the previous tree entry."""
        self.query_one("#tree-picker-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move to the next tree entry."""
        self.query_one("#tree-picker-list", ListView).action_cursor_down()

    def action_select_cursor(self) -> None:
        """Branch from the highlighted entry without a summary."""
        self._branch(self._highlighted_choice())

    def action_select_with_summary(self) -> None:
        """Branch from the highlighted entry with a branch summary."""
        self._branch(self._highlighted_choice(), summarize=True)

    def action_select_with_custom_summary(self) -> None:
        """Branch from the highlighted entry with custom summary instructions."""
        choice = self._highlighted_choice()
        if choice is None or self.app.screen is not self:
            return
        self.app.push_screen(
            BranchSummaryInstructionsScreen(theme=self.theme),
            callback=lambda instructions: (
                None
                if instructions is None
                else self._branch(choice, summarize=True, custom_instructions=instructions)
            ),
        )

    def _branch(
        self,
        choice: SessionTreeChoice | None,
        *,
        summarize: bool = False,
        custom_instructions: str | None = None,
    ) -> None:
        """Close the tree to branch from `choice`, once, while it is on top."""
        if choice is None or self.app.screen is not self:
            return
        self.dismiss(
            TreePickerResult(
                entry_id=choice.entry_id,
                summarize=summarize,
                custom_instructions=custom_instructions,
            )
        )

    def action_toggle_tool_calls(self) -> None:
        """Toggle tool-call entries in the tree picker."""
        selected_entry_id = self._selected_entry_id()
        self.show_tool_calls = not self.show_tool_calls
        self._update_buttons()
        self.run_worker(self._refresh_choices(selected_entry_id=selected_entry_id))

    def action_toggle_labeled_only(self) -> None:
        """Toggle the Pi-style labeled-entry filter."""
        selected_entry_id = self._selected_entry_id()
        self.labeled_only = not self.labeled_only
        self._update_buttons()
        self.run_worker(self._refresh_choices(selected_entry_id=selected_entry_id))

    def action_toggle_label_timestamps(self) -> None:
        """Toggle display of the latest label-change timestamp."""
        selected_entry_id = self._selected_entry_id()
        self.show_label_timestamps = not self.show_label_timestamps
        self.run_worker(self._refresh_choices(selected_entry_id=selected_entry_id))

    def action_edit_label(self) -> None:
        """Open a prefilled editor; submitting an empty value clears the label."""
        if self.on_label_change is None:
            self.app.notify("Session labels are not available.", severity="warning")
            return
        selected = self._selected_choice()
        if selected is None or self.saving_label:
            return
        self.app.push_screen(
            ExtensionInputScreen(
                "Label this session entry",
                "Empty clears the label",
                theme=self.theme,
                value=selected.bookmark_label or "",
            ),
            callback=lambda value: self._handle_label_input(selected.entry_id, value),
        )

    def _handle_label_input(self, entry_id: str, value: str | None) -> None:
        if value is None or self.saving_label:
            return
        self.saving_label = True
        self._update_buttons()
        self.run_worker(self._apply_label(entry_id, value))

    async def _apply_label(self, entry_id: str, value: str) -> None:
        normalized = value.strip() or None
        try:
            if self.on_label_change is None:
                raise RuntimeError("Session labels are not available.")
            timestamp = await self.on_label_change(entry_id, normalized)
        except Exception as exc:  # noqa: BLE001 - keep the tree open and surface persistence errors
            self.app.notify(f"Error: {exc}", severity="error")
            return
        finally:
            self.saving_label = False
            # Under another dialog the tree is still there to come back to.
            if self in self.app.screen_stack:
                self._update_buttons()
        self.choices = tuple(
            replace(
                choice,
                bookmark_label=normalized,
                label_timestamp=timestamp if normalized is not None else None,
            )
            if choice.entry_id == entry_id
            else choice
            for choice in self.choices
        )
        if self in self.app.screen_stack:
            await self._refresh_choices(selected_entry_id=entry_id)

    async def _refresh_choices(self, *, selected_entry_id: str | None = None) -> None:
        selected_entry_id = selected_entry_id or self._selected_entry_id()
        tree_list = self.query_one("#tree-picker-list", ListView)
        await tree_list.clear()
        await tree_list.extend(self._list_items())
        visible_choices = self._visible_choices()
        tree_list.index = (
            _tree_choice_index(visible_choices, selected_entry_id) if visible_choices else None
        )
        self.query_one("#tree-picker-help", Static).update(self._help_text())
        self._update_buttons()

    def _highlighted_choice(self) -> SessionTreeChoice | None:
        """The highlighted entry, if the current view still shows it.

        Read from the row itself: after a view toggle the list is rebuilt
        later, so an index into the new view may name another entry.
        """
        item = self.query_one("#tree-picker-list", ListView).highlighted_child
        if not isinstance(item, _TreePickerListItem):
            return None
        visible = self._visible_choices()
        return next((choice for choice in visible if choice.entry_id == item.choice.entry_id), None)

    def _selected_entry_id(self) -> str | None:
        choice = self._highlighted_choice()
        return None if choice is None else choice.entry_id

    def _selected_choice(self) -> SessionTreeChoice | None:
        entry_id = self._selected_entry_id()
        return next((choice for choice in self.choices if choice.entry_id == entry_id), None)

    def _visible_choices(self) -> tuple[SessionTreeChoice, ...]:
        return tuple(
            choice
            for choice in self.choices
            if (self.show_tool_calls or not choice.is_tool_call)
            and (not self.labeled_only or choice.bookmark_label is not None)
        )

    def _list_items(self) -> list[ListItem]:
        return [
            _TreePickerListItem(
                choice,
                theme=self.theme,
                show_label_timestamp=self.show_label_timestamps,
            )
            for choice in self._visible_choices()
        ]

    def _help_text(self) -> str:
        # A toggle names what pressing it does next, as a Show/Hide menu item does.
        tool_calls = "hides tool calls" if self.show_tool_calls else "shows tool calls"
        return key_help(
            ("S", "branches with summary"),
            ("C", "branches with instructions…"),
            ("L", "labels…"),
            (self.tool_calls_hint, tool_calls),
            ("Ctrl+F", "shows all entries" if self.labeled_only else "shows labeled only"),
            ("Ctrl+L", "hides times" if self.show_label_timestamps else "shows times"),
        )

    def action_cancel(self) -> None:
        """Close the picker without selecting an entry."""
        self.dismiss(None)


class BranchSummaryInstructionsScreen(ButtonActions, ModalScreen[str | None]):
    """Prompt for custom branch-summary instructions."""

    BINDINGS: ClassVar[list[BindingEntry]] = [Binding("escape", "cancel", "Back")]

    def __init__(self, *, theme: TuiTheme) -> None:
        super().__init__()
        self.theme = theme

    def compose(self) -> ComposeResult:
        """Compose the custom-instructions prompt."""
        with Vertical(id="branch-summary-instructions"):
            yield Static(
                "Custom summarization instructions",
                id="branch-summary-instructions-title",
            )
            yield EditorTextArea(id="branch-summary-instructions-input")
            yield ButtonRow(
                (
                    DialogButton("Back", "cancel", "cancel"),
                    DialogButton("Branch", "submit", "default"),
                ),
                id="branch-summary-instructions-buttons",
            )
            yield Static(
                key_help(("Ctrl+S", "branches")),
                id="branch-summary-instructions-help",
            )

    def on_mount(self) -> None:
        """Focus the instruction editor; Branch waits for some instructions."""
        self.query_one("#branch-summary-instructions-input", TextArea).focus()
        self.query_one(ButtonRow).set_dimmed("submit")

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Offer Branch once there are instructions to branch with."""
        self.query_one(ButtonRow).set_dimmed("submit", not event.text_area.text.strip())

    def on_key(self, event: Key) -> None:
        """Submit on Ctrl+S (or Ctrl+Enter) and cancel on Escape."""
        if event.key in {"ctrl+s", "ctrl+enter"}:
            event.stop()
            self.query_one(ButtonRow).press_value("submit")
        elif event.key == "escape":
            event.stop()
            self.action_cancel()

    def action_submit(self) -> None:
        """Submit custom instructions."""
        value = self.query_one("#branch-summary-instructions-input", TextArea).text.strip()
        self.dismiss(value or None)

    def action_cancel(self) -> None:
        """Cancel custom instructions."""
        self.dismiss(None)


class CommandOutputScroll(VerticalScroll):
    """Scrollable command output area with deterministic arrow-key scrolling."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("up", "scroll_up", "Scroll up", show=False, priority=True),
        Binding("down", "scroll_down", "Scroll down", show=False, priority=True),
    ]

    def action_scroll_up(self) -> None:
        """Scroll command output up."""
        self.scroll_y = max(0, self.scroll_y - 1)

    def action_scroll_down(self) -> None:
        """Scroll command output down."""
        self.scroll_y = min(self.max_scroll_y, self.scroll_y + 1)


class CommandOutputScreen(FitsTerminal, ButtonActions, ModalScreen[None]):
    """Dismissible modal for slash-command output."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#command-output-scroll": 18,
    }

    auto_copy_selection: bool = False

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "close", "Close"),
        Binding("enter", "close", "Close"),
        Binding("up", "scroll_up", "Scroll up", show=False, priority=True),
        Binding("down", "scroll_down", "Scroll down", show=False, priority=True),
    ]

    def __init__(
        self,
        title: str,
        message: str,
        *,
        theme: TuiTheme,
        auto_copy_selection: bool = False,
    ) -> None:
        super().__init__()
        self.title_text = title
        self.message = message
        self.theme = theme
        self.auto_copy_selection = auto_copy_selection

    def compose(self) -> ComposeResult:
        """Compose command output."""
        with Vertical(id="command-output"):
            yield Static(self.title_text, id="command-output-title")
            with CommandOutputScroll(id="command-output-scroll"):
                yield Static(self.message, id="command-output-body", markup=False)
            # Close is the default as well as the cancel button: there is
            # nothing else to do here.
            yield ButtonRow(
                (DialogButton("Close", "close", "default"),), id="command-output-buttons"
            )
            if self.auto_copy_selection:
                yield Static(key_help(status="Select text to copy"), id="command-output-help")

    def on_mount(self) -> None:
        """Focus the scroll area so arrow keys navigate long output."""
        self.query_one("#command-output-scroll", VerticalScroll).focus()

    def on_key(self, event: Key) -> None:
        """Route arrow keys to the command output scroll area."""
        if event.key == "up":
            event.stop()
            self.action_scroll_up()
        elif event.key == "down":
            event.stop()
            self.action_scroll_down()

    def action_close(self) -> None:
        """Close the command output modal."""
        self.dismiss(None)

    def action_scroll_up(self) -> None:
        """Scroll command output up."""
        self.query_one("#command-output-scroll", CommandOutputScroll).action_scroll_up()

    def action_scroll_down(self) -> None:
        """Scroll command output down."""
        self.query_one("#command-output-scroll", CommandOutputScroll).action_scroll_down()


class LoginProviderSearchInput(Input):
    """Search input that keeps provider-picker navigation local."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Back", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
    ]

    def _picker(self) -> LoginProviderPickerScreen:
        return cast(LoginProviderPickerScreen, self.screen)

    def on_key(self, event: Key) -> None:
        """Route picker control keys before the input edits its text."""
        if event.key == "up":
            event.stop()
            event.prevent_default()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            event.prevent_default()
            self.action_cursor_down()
        elif event.key == "escape":
            event.stop()
            event.prevent_default()
            self.action_cancel()

    def action_cursor_up(self) -> None:
        """Move the provider picker selection up."""
        self._picker().action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move the provider picker selection down."""
        self._picker().action_cursor_down()

    def action_cancel(self) -> None:
        """Close the provider picker."""
        self._picker().action_cancel()


class _LoginFlowAction(Enum):
    """Navigation actions returned by nested login screens."""

    BACK = auto()


def _step_buttons(default: DialogButton, can_go_back: bool) -> tuple[DialogButton, ...]:
    """A login step's buttons: Cancel, Back when there is a step to go back to, the default."""
    return (_CANCEL_BUTTON, *((_BACK_BUTTON,) if can_go_back else ()), default)


@dataclass(frozen=True, slots=True)
class LoginChoice:
    """One row of the login provider picker: a provider, and how to sign in to it.

    `method` is ``"api-key"``, ``"subscription"`` or ``"custom"``, or None in
    Logout's picker, which only names a provider. A `pinned` row stays in the
    list whatever the search, as "Other" does.
    """

    label: str
    provider_name: str
    display_name: str
    method: str | None = None
    pinned: bool = False


#: The last row of the login provider picker, for a provider Tau does not know.
OTHER_PROVIDER_CHOICE = LoginChoice(
    "Other (OpenAI-compatible)…", "", "Other", method="custom", pinned=True
)


class LoginProviderPickerScreen(FitsTerminal, ButtonActions, ModalScreen[LoginChoice | None]):
    """Searchable provider picker: the login flow's first step, and Logout's picker."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#login-provider-list": 12,
    }

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "select_cursor", "Select", show=False),
    ]

    def __init__(
        self,
        choices: Sequence[LoginChoice],
        *,
        theme: TuiTheme,
        title: str = "Add provider",
        highlight: LoginChoice | None = None,
    ) -> None:
        super().__init__()
        self.choices = tuple(choices)
        self.visible_choices = self.choices
        self.theme = theme
        self.title_text = title
        self._highlight = highlight

    def compose(self) -> ComposeResult:
        """Compose the provider picker."""
        with Vertical(id="login-provider-picker"):
            yield Static(self.title_text, id="login-provider-title")
            yield LoginProviderSearchInput(
                placeholder="Search providers",
                id="login-provider-search",
            )
            yield ListView(id="login-provider-list")
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Continue", "select_cursor", "default")),
                id="login-provider-buttons",
            )
            yield Static("", id="login-provider-help")

    async def on_mount(self) -> None:
        """Focus the provider search field."""
        self.query_one("#login-provider-search", Input).focus()
        await self._refresh_provider_list()

    async def on_input_changed(self, event: Input.Changed) -> None:
        """Filter providers as the search value changes."""
        if event.input.id != "login-provider-search":
            return
        event.stop()
        self.visible_choices = _filter_login_providers(self.choices, event.value)
        await self._refresh_provider_list()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Select the highlighted provider from the search field."""
        if event.input.id != "login-provider-search":
            return
        event.stop()
        self._select_visible_provider()

    def on_key(self, event: Key) -> None:
        """Route provider picker keys to the list."""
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
        """Dismiss with the selected provider name."""
        event.stop()
        self._select_visible_provider()

    def action_cursor_up(self) -> None:
        """Move to the previous provider."""
        self.query_one("#login-provider-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move to the next provider."""
        self.query_one("#login-provider-list", ListView).action_cursor_down()

    def action_select_cursor(self) -> None:
        """Select the highlighted provider."""
        self._select_visible_provider()

    def action_cancel(self) -> None:
        """Close the picker, and the login flow it begins."""
        self.dismiss(None)

    def _select_visible_provider(self) -> None:
        if not self.visible_choices:
            return
        provider_list = self.query_one("#login-provider-list", ListView)
        # Fall back to the first match: submitting from the search field can
        # land here before the refreshed list has applied its highlight.
        index = provider_list.index
        self.dismiss(self.visible_choices[0 if index is None else index])

    async def _refresh_provider_list(self) -> None:
        provider_list = self.query_one("#login-provider-list", ListView)
        # Await the mounts: assigning the index while the list is still empty
        # validates it back to None, leaving the first provider unreachable
        # with the down key (issue #494).
        await provider_list.clear()
        await provider_list.extend(
            [ListItem(Label(choice.label, markup=False)) for choice in self.visible_choices]
        )
        index: int | None = 0 if self.visible_choices else None
        if self._highlight in self.visible_choices:
            # Back from a provider returns to the row it was opened from.
            index = self.visible_choices.index(self._highlight)
            self._highlight = None
        provider_list.index = index
        self.query_one(ButtonRow).set_dimmed("select_cursor", not self.visible_choices)
        matched = any(not choice.pinned for choice in self.visible_choices)
        help_text = key_help(status=None if matched else "No matching providers")
        help_line = self.query_one("#login-provider-help", Static)
        help_line.update(help_text)
        help_line.display = bool(help_text)


@dataclass(frozen=True, slots=True)
class CustomProviderLoginResult:
    """Provider details collected by the custom-provider login flow."""

    provider_name: str
    display_name: str
    base_url: str
    api_key_env: str
    models: tuple[str, ...]
    default_model: str
    api_key: str


class ThemePickerScreen(FitsTerminal, ButtonActions, ModalScreen[TuiThemeName | None]):
    """Theme picker for the available TUI themes."""

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#theme-picker-list": 12,
    }

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("enter", "select_cursor", "Select", show=False, priority=True),
    ]

    def __init__(
        self,
        *,
        current_theme: TuiThemeName,
        theme: TuiTheme,
        theme_names: tuple[TuiThemeName, ...],
    ) -> None:
        super().__init__()
        self.current_theme = current_theme
        self.theme = theme
        self.theme_names = theme_names

    def compose(self) -> ComposeResult:
        """Compose the theme picker."""
        with Vertical(id="theme-picker"):
            yield Static("Theme", id="theme-picker-title")
            yield ListView(
                *[
                    ListItem(
                        Label(
                            _theme_picker_label(theme_name, current_theme=self.current_theme),
                            markup=False,
                        )
                    )
                    for theme_name in self.theme_names
                ],
                id="theme-picker-list",
            )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Use Theme", "select_cursor", "default")),
                id="theme-picker-buttons",
            )

    def on_mount(self) -> None:
        """Select the current theme."""
        theme_list = self.query_one("#theme-picker-list", ListView)
        try:
            theme_list.index = self.theme_names.index(self.current_theme)
        except ValueError:
            theme_list.index = 0
        theme_list.focus()

    def on_key(self, event: Key) -> None:
        """Route theme picker keys to the list."""
        if event.key == "up":
            event.stop()
            self.action_cursor_up()
        elif event.key == "down":
            event.stop()
            self.action_cursor_down()
        elif event.key == "enter":
            event.stop()
            self.action_select_cursor()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        """Dismiss with the selected theme name."""
        self.dismiss(self.theme_names[event.index])

    def action_cursor_up(self) -> None:
        """Move to the previous theme."""
        self.query_one("#theme-picker-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move to the next theme."""
        self.query_one("#theme-picker-list", ListView).action_cursor_down()

    def action_select_cursor(self) -> None:
        """Select the highlighted theme."""
        self.query_one("#theme-picker-list", ListView).action_select_cursor()

    def action_cancel(self) -> None:
        """Close without selecting a theme."""
        self.dismiss(None)


@dataclass(frozen=True, slots=True)
class ExtensionsApplied:
    """What an Apply on the extensions screen did.

    ``failed`` names the extensions that were not switched, each with the
    reason; ``choices`` is the session's extensions as they are afterwards.
    """

    failed: Mapping[str, str]
    choices: tuple[ExtensionChoice, ...]


#: Switches extensions on (True) or off (False), then reports what it did.
ApplyExtensionChanges = Callable[[Mapping[str, bool]], Awaitable[ExtensionsApplied]]


class ExtensionCheck(Label):
    """An extension row's ``[x]`` box. Clicking it switches the row."""

    def __init__(self, index: int, text: str) -> None:
        super().__init__(text, classes="extension-check", markup=False)
        self.index = index

    def on_click(self, event: Click) -> None:
        """Switch this row, as Space does."""
        event.stop()
        screen = self.screen
        if isinstance(screen, ExtensionsScreen):
            screen.click_switch(self.index)


class ExtensionsScreen(FitsTerminal, ButtonActions, ModalScreen[None]):
    """Switch the user's extensions off and on, then apply the switches at once.

    A form: Space, or a click on a row's ``[x]`` box, switches the extension in
    the dialog only, and the row says what Apply will do. A click elsewhere on
    a row only highlights it. Apply (Enter or
    Ctrl+S) switches every changed extension in one reload and closes; Cancel
    (Escape) throws the switches away. An extension that could not be
    switched stays marked on its row, and the screen stays open.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#extensions-list": 12}

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("enter", "apply", "Apply", show=False, priority=True),
        Binding("ctrl+s", "apply", "Apply", show=False, priority=True),
        Binding("space", "toggle_cursor", "Switch", show=False, priority=True),
    ]

    def __init__(
        self,
        choices: Sequence[ExtensionChoice],
        *,
        theme: TuiTheme,
        on_apply: ApplyExtensionChanges,
    ) -> None:
        super().__init__()
        self.choices = tuple(choices)
        self.theme = theme
        self._on_apply = on_apply
        # What the session has, and what Apply would give it.
        self.applied = {choice.name: choice.enabled for choice in self.choices}
        self.enabled = dict(self.applied)
        # Extensions the last Apply could not switch, with the reason.
        self.failed: dict[str, str] = {}
        self._applying = False

    def compose(self) -> ComposeResult:
        """Compose the extensions screen."""
        with Vertical(id="extensions-screen"):
            yield Static("Extensions", id="extensions-title")
            if self.choices:
                yield ListView(
                    *[
                        ListItem(
                            Horizontal(
                                ExtensionCheck(index, self._check(choice)),
                                Label(self._label(choice), classes="extension-text", markup=False),
                                classes="extension-line",
                            )
                        )
                        for index, choice in enumerate(self.choices)
                    ],
                    id="extensions-list",
                )
                yield Static(
                    key_help(("Space", "switches"), ("Ctrl+S", "applies")), id="extensions-help"
                )
            else:
                yield Static(
                    "No extensions to switch. None were found in your extensions"
                    " directory or installed packages, or this launch loads none"
                    " (--no-extensions).",
                    id="extensions-empty",
                )
            yield ButtonRow(
                (_CANCEL_BUTTON, DialogButton("Apply", "apply", "default")),
                id="extensions-buttons",
            )

    def on_mount(self) -> None:
        """Focus the first extension."""
        if self.choices:
            extension_list = self.query_one("#extensions-list", ListView)
            extension_list.index = 0
            extension_list.focus()
        self._update_buttons()

    @property
    def changes(self) -> dict[str, bool]:
        """The switches Apply would make: the rows that differ from the session."""
        return {
            choice.name: self.enabled[choice.name]
            for choice in self.choices
            if self.enabled[choice.name] != self.applied[choice.name]
        }

    def _check(self, choice: ExtensionChoice) -> str:
        return "[x]" if self.enabled[choice.name] else "[ ]"

    def _label(self, choice: ExtensionChoice) -> str:
        name = choice.name
        location = (
            _short_path(Path(choice.location)) if choice.source == "user" else choice.location
        )
        label = f" {name}  ({choice.source}: {location})"
        if name in self.failed:
            return f"{label}  — not switched: {self.failed[name]}"
        if self.enabled[name] != self.applied[name]:
            return f"{label}  — {'on' if self.enabled[name] else 'off'} when applied"
        return label

    def _show_rows(self) -> None:
        with suppress(NoMatches):
            extension_list = self.query_one("#extensions-list", ListView)
            for choice, item in zip(self.choices, extension_list.children, strict=False):
                item.query_one(ExtensionCheck).update(self._check(choice))
                item.query_one(".extension-text", Label).update(self._label(choice))

    def _update_buttons(self) -> None:
        """Dim Apply with nothing to apply, and both buttons while applying."""
        with suppress(NoMatches):
            row = self.query_one("#extensions-buttons", ButtonRow)
            row.set_dimmed("apply", self._applying or not self.changes)
            row.set_dimmed(CANCEL, self._applying)

    def _on_top(self) -> bool:
        return self.is_attached and self.app.screen is self

    def _refuse_while_applying(self) -> bool:
        """Say so and return True while an Apply is still running."""
        if not self._applying:
            return False
        cast(TauTuiApp, self.app)._notify("Still applying the switches.", severity="warning")
        return True

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        """A click on a row only highlights it; Enter applies, through its binding."""
        event.stop()

    def click_switch(self, index: int) -> None:
        """Highlight the row whose box was clicked and switch it."""
        if not self._on_top() or not 0 <= index < len(self.choices):
            return
        self.query_one("#extensions-list", ListView).index = index
        self._switch(index)

    def action_cursor_up(self) -> None:
        """Move to the previous extension."""
        if self.choices and self._on_top():
            self.query_one("#extensions-list", ListView).action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move to the next extension."""
        if self.choices and self._on_top():
            self.query_one("#extensions-list", ListView).action_cursor_down()

    def action_toggle_cursor(self) -> None:
        """Switch the highlighted extension, until Apply or Cancel."""
        if not self.choices or not self._on_top():
            return
        index = self.query_one("#extensions-list", ListView).index
        if index is not None:
            self._switch(index)

    def _switch(self, index: int) -> None:
        if not 0 <= index < len(self.choices) or self._refuse_while_applying():
            return
        name = self.choices[index].name
        self.enabled[name] = not self.enabled[name]
        self.failed.pop(name, None)
        self._show_rows()
        self._update_buttons()

    def action_apply(self) -> None:
        """Switch every changed extension in one reload, then close."""
        if not self._on_top() or self._refuse_while_applying():
            return
        changes = self.changes
        if not changes:
            return
        self._applying = True
        self._update_buttons()
        # On the app, so a screen closed meanwhile does not cut a reload short.
        self.app.run_worker(self._apply(changes), exclusive=False)

    async def _apply(self, changes: Mapping[str, bool]) -> None:
        notify = cast(TauTuiApp, self.app)._notify
        try:
            applied = await self._on_apply(changes)
        except Exception as exc:  # noqa: BLE001 - the screen stays open to try again
            reason = str(exc) or type(exc).__name__
            notify(f"Could not switch the extensions: {reason}", severity="error")
            applied = ExtensionsApplied(dict.fromkeys(changes, reason), self.choices)
        finally:
            self._applying = False
        if self not in self.app.screen_stack:
            return
        # Measured afresh: the session's state is what the rows compare with.
        fresh = {choice.name: choice.enabled for choice in applied.choices}
        for name in self.applied:
            self.applied[name] = fresh.get(name, self.applied[name])
        self.failed = {name: reason for name, reason in applied.failed.items() if name in changes}
        for name in self.enabled:
            if name not in self.failed:
                self.enabled[name] = self.applied[name]
        if not self.failed and self.app.screen is self:
            self.dismiss(None)
            return
        self._show_rows()
        self._update_buttons()
        if not self.failed:
            # A dialog came up over the screen meanwhile; closing now would close that.
            notify("The switches are applied. The Extensions screen is still open.")

    def action_cancel(self) -> None:
        """Close, throwing away the switches not yet applied."""
        if not self._on_top() or self._refuse_while_applying():
            return
        self.dismiss(None)


#: Save a model's star (True stars it); return why it was refused, or None.
SaveStar = Callable[[ModelChoice, bool], Awaitable[str | None]]
#: Save a model's default thinking level (None clears it); return why it was refused, or None.
SaveThinkingDefault = Callable[[ModelChoice, str | None], Awaitable[str | None]]


#: The Models tree's group of starred models, ahead of one group per provider.
_STARRED_GROUP = ""


@dataclass(frozen=True, slots=True)
class ModelRow:
    """A row of the Models tree: a group's header, or a model in a group.

    `group` is a provider's name, or `_STARRED_GROUP` for the starred models;
    `choice` is None on a group's header.
    """

    group: str
    choice: ModelChoice | None = None


class ModelsList(Tree[ModelRow], can_focus=False):
    """The Models dialog's tree: starred models, then each provider's models.

    The search field keeps the focus; the dialog moves the cursor. A click on
    a group's header opens or closes it; a click on a model highlights it.
    """

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__("Models", id=id)
        self.show_root = False
        self.guide_depth = 2

    def rows(self) -> list[TreeNode[ModelRow]]:
        """The nodes shown, top to bottom."""
        return [
            node
            for line in range(self.last_line + 1)
            if (node := self.get_node_at_line(line)) is not None
        ]


class ModelDetailPane(VerticalScroll, can_focus=True):
    """The Models dialog's pane for the highlighted model.

    ↑/↓ (through the dialog) move between its two controls; Space ticks
    `Starred` and ←/→ choose the default thinking level.
    """

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("space", "tick", "Star", show=False),
        Binding("left", "choose(-1)", "Previous level", show=False),
        Binding("right", "choose(1)", "Next level", show=False),
    ]

    def _dialog(self) -> ModelsScreen | None:
        screen = self.screen
        return screen if isinstance(screen, ModelsScreen) else None

    def action_tick(self) -> None:
        """Tick or untick `Starred`, when it is the selected control."""
        if (dialog := self._dialog()) is not None:
            dialog.action_tick_control()

    def action_choose(self, step: int) -> None:
        """Choose the previous or next default level, when it is the selected control."""
        if (dialog := self._dialog()) is not None:
            dialog.action_choose_level(step)

    def on_focus(self) -> None:
        """Show the selected control and the pane's keys."""
        if (dialog := self._dialog()) is not None:
            dialog.show_details()

    def on_blur(self) -> None:
        """Show the list's keys again."""
        if (dialog := self._dialog()) is not None:
            dialog.show_details()


class ModelStarBox(Static):
    """The detail pane's ``[x] Starred`` box. Clicking it ticks it."""

    def on_click(self, event: Click) -> None:
        """Tick or untick, as Space does."""
        event.stop()
        screen = self.screen
        if isinstance(screen, ModelsScreen):
            screen.click_star()


class ModelThinkingValue(Static):
    """The detail pane's default thinking value. Clicking it chooses the next."""

    def on_click(self, event: Click) -> None:
        """Choose the next level, as → does."""
        event.stop()
        screen = self.screen
        if isinstance(screen, ModelsScreen):
            screen.click_thinking()


#: The detail pane's controls, in the order ↑/↓ move through them.
_MODEL_CONTROLS: tuple[str, ...] = ("star", "thinking")


class ModelsScreen(FitsTerminal, ButtonActions, ModalScreen[ModelChoice | None]):
    """Choose the active model, star models and set their default thinking.

    A star or a default is saved as it is made, as a control panel saves its
    settings, so the buttons are only for the dialog: `Use Model` (Enter)
    closes it with the highlighted model to switch to, and `Close` (Escape)
    closes it keeping the active one. A refused save is undone in the dialog
    and named in a notice. The tree shows the starred models, then every usable
    provider's models, a starred model in both places. Enter on a group's
    header opens or closes it. The pane beside the tree (below it on a narrow
    terminal) shows the highlighted model.
    """

    #: Under this many columns the pane sits below the list.
    NARROW_COLUMNS: ClassVar[int] = 90

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#models-list": 14, "#models-detail": 12}
    # On a short terminal the list and pane give way to a row each.
    FIT_LEAST: ClassVar[int] = 1

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Close", priority=True),
        Binding("enter", "use_model", "Use Model", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
    ]

    def __init__(
        self,
        choices: Sequence[ModelChoice],
        *,
        starred: Sequence[ModelChoice],
        current: ModelChoice,
        theme: TuiTheme,
        save_star: SaveStar,
        save_thinking_default: SaveThinkingDefault,
        infos: Sequence[ModelInfo] = (),
    ) -> None:
        super().__init__()
        self.save_star = save_star
        self.save_thinking_default = save_thinking_default
        # The saves go one at a time, in the order they were made.
        self._saving = asyncio.Lock()
        self.on_first_refresh: Callable[[], None] | None = None
        self.refresh_worker: Worker[None] | None = None
        self.current = current
        self.theme = theme
        self.search_value = ""
        self.visible_choices: tuple[ModelChoice, ...] = ()
        # The groups open while nothing is searched: the starred models and the
        # active model's provider at first, then as the user opens and closes them.
        self.open_groups: set[str] = {_STARRED_GROUP, current.provider_name}
        # Models starred while the dialog is open, which the Starred group lists
        # until it closes, starred or not.
        self.starred_here: set[ModelChoice] = set()
        self.infos: dict[ModelChoice, ModelInfo] = {}
        # The session's stars as last read, and the changes still being saved.
        self.applied_stars: tuple[ModelChoice, ...] = ()
        self.pending_stars: dict[ModelChoice, bool] = {}
        self.pending_defaults: dict[ModelChoice, str | None] = {}
        # Set when the session could not say what the models' settings are.
        self.settings_failed = False
        self.can_star_without_settings = False
        self.control = 0
        self.choices: tuple[ModelChoice, ...] = ()
        self.unavailable_choices: frozenset[ModelChoice] = frozenset()
        self._take_choices(choices, starred)
        self._take_infos(infos)

    # -- state ---------------------------------------------------------------

    def _take_choices(self, choices: Sequence[ModelChoice], starred: Sequence[ModelChoice]) -> bool:
        """Take a catalog and the session's stars; return whether the rows changed."""
        available = tuple(dict.fromkeys(choices))
        stars = tuple(dict.fromkeys(starred))
        updated = tuple(dict.fromkeys((*available, *stars)))
        unavailable = frozenset(stars) - frozenset(available)
        if (
            stars == self.applied_stars
            and updated == self.choices
            and unavailable == self.unavailable_choices
        ):
            return False
        self.applied_stars = stars
        self.choices = updated
        self.unavailable_choices = unavailable
        # A star being saved that the session now has is no longer pending, and
        # a model the catalog no longer lists (and is not starred) takes its saves along.
        for choice, star in list(self.pending_stars.items()):
            if star == (choice in self.applied_stars) or choice not in self.choices:
                del self.pending_stars[choice]
        for choice in list(self.pending_defaults):
            if choice not in self.choices:
                del self.pending_defaults[choice]
        return True

    def _take_infos(self, infos: Sequence[ModelInfo]) -> None:
        for info in infos:
            choice = ModelChoice(provider_name=info.provider_name, model=info.model)
            self.infos[choice] = info
            if self.pending_defaults.get(choice, info.thinking_default) == info.thinking_default:
                self.pending_defaults.pop(choice, None)

    def is_starred(self, choice: ModelChoice) -> bool:
        """Whether the model is starred in the dialog, saves under way included."""
        return self.pending_stars.get(choice, choice in self.applied_stars)

    def thinking_default(self, choice: ModelChoice) -> str | None:
        """The model's default thinking level in the dialog, saves under way included."""
        info = self.infos.get(choice)
        saved = info.thinking_default if info is not None else None
        return self.pending_defaults.get(choice, saved)

    @property
    def highlighted_row(self) -> ModelRow | None:
        """The highlighted row, a model or a group's header; None with no rows."""
        with suppress(NoMatches):
            node = self.query_one("#models-list", ModelsList).cursor_node
            if node is not None:
                return node.data
        return None

    @property
    def highlighted_choice(self) -> ModelChoice | None:
        """The highlighted model, or None on a group's header or with no rows."""
        row = self.highlighted_row
        return row.choice if row is not None else None

    def _can_star(self, choice: ModelChoice) -> bool:
        info = self.infos.get(choice)
        if info is None:
            return self.settings_failed and self.can_star_without_settings
        return info.can_star

    def _levels(self, choice: ModelChoice) -> tuple[str | None, ...]:
        """The defaults to choose among: none saved, or a level; empty when no choice."""
        info = self.infos.get(choice)
        if info is None or len(info.thinking_levels) < 2:
            return ()
        return (None, *info.thinking_levels)

    def _can_choose_level(self, choice: ModelChoice) -> bool:
        info = self.infos.get(choice)
        return info is not None and info.can_set_thinking_default and bool(self._levels(choice))

    # -- composition -----------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Compose the search field, the list and pane, the help line and buttons."""
        with Vertical(id="models-dialog"):
            yield Static("Models", id="models-title")
            yield Input(placeholder="Search models", id="models-search")
            with Container(id="models-body"):
                yield ModelsList(id="models-list")
                with ModelDetailPane(id="models-detail"):
                    yield Static("", id="models-detail-name", markup=False)
                    yield Static("", id="models-detail-provider", markup=False)
                    yield ModelStarBox("", id="models-star", classes="models-control", markup=False)
                    with Horizontal(id="models-thinking-line"):
                        yield Static("Default thinking  ", id="models-thinking-label")
                        yield ModelThinkingValue(
                            "", id="models-thinking", classes="models-control", markup=False
                        )
                    yield Static("", id="models-detail-facts", markup=False)
            yield Static("", id="models-help")
            yield ButtonRow(
                (
                    DialogButton("Close", CANCEL, "cancel"),
                    DialogButton("Use Model", "use_model", "default"),
                ),
                id="models-buttons",
            )

    def on_mount(self) -> None:
        """Fill the list, focus the search field and lay out for the terminal."""
        self._set_layout(self.app.size.width)
        self.query_one("#models-search", Input).focus()
        self._refresh_list()
        if self.on_first_refresh is not None:
            self.call_after_refresh(self.on_first_refresh)

    def on_resize(self, event: Resize) -> None:
        """Put the pane below the list on a narrow terminal, then fit."""
        self._set_layout(event.size.width)
        super().on_resize(event)

    def _set_layout(self, width: int) -> None:
        with suppress(NoMatches):
            dialog = self.query_one("#models-dialog", Vertical)
            dialog.set_class(width < self.NARROW_COLUMNS, "-stacked")

    def _label(self, row: ModelRow) -> Text:
        choice = row.choice
        if choice is None:
            if row.group == _STARRED_GROUP:
                return Text("Starred · Ctrl+P cycles these", style="bold")
            return Text(row.group, style="bold")
        star = "★" if self.is_starred(choice) else " "
        active = "●" if choice == self.current else " "
        name = choice.model if row.group else f"{choice.provider_name}:{choice.model}"
        suffix = "  (unavailable)" if choice in self.unavailable_choices else ""
        return Text(f"{star} {active} {name}{suffix}")

    def _starred_rows(self) -> tuple[ModelChoice, ...]:
        """The models the Starred group lists.

        Starred when the dialog opened or since, in the order Ctrl+P cycles
        them: a model unstarred here keeps its row until the dialog closes, so
        the rows below it stay put.
        """
        listed = set(self.choices)
        rows = [choice for choice in self.applied_stars if choice in listed]
        rows += [
            choice
            for choice in self.choices
            if choice in self.starred_here and choice not in self.applied_stars
        ]
        return tuple(rows)

    def _groups(self) -> list[tuple[str, tuple[ModelChoice, ...]]]:
        """Each group shown, with its models that match the search."""
        groups: dict[str, list[ModelChoice]] = {}
        for choice in self.choices:
            groups.setdefault(choice.provider_name, []).append(choice)
        listed = [(_STARRED_GROUP, self._starred_rows())]
        listed += [(provider, tuple(models)) for provider, models in groups.items()]
        shown = [
            (group, _filter_model_choices(models, self.search_value)) for group, models in listed
        ]
        return [(group, models) for group, models in shown if models]

    def _refresh_list(self, *, keep: ModelRow | None = None) -> None:
        """Rebuild the tree for the search, highlighting `keep` if it is shown.

        A search opens every group with a match and leaves out the others;
        with no search the groups are open as the user left them.
        """
        tree = self.query_one("#models-list", ModelsList)
        tree.clear()
        searching = bool(self.search_value.strip())
        visible: list[ModelChoice] = []
        for group, models in self._groups():
            header = ModelRow(group)
            branch = tree.root.add(
                self._label(header),
                header,
                expand=searching or group in self.open_groups,
            )
            for choice in models:
                branch.add_leaf(self._label(ModelRow(group, choice)), ModelRow(group, choice))
            visible.extend(models)
        self.visible_choices = tuple(dict.fromkeys(visible))
        nodes = tree.rows()
        tree.move_cursor(self._row_to_highlight(nodes, keep))
        self.show_details()

    def _row_to_highlight(
        self, nodes: Sequence[TreeNode[ModelRow]], keep: ModelRow | None
    ) -> TreeNode[ModelRow] | None:
        """`keep` if shown; else its model, or the active model, wherever shown first."""
        rows = [node.data for node in nodes]
        wanted: list[Callable[[ModelRow | None], bool]] = []
        if keep is not None:
            wanted.append(lambda row: row == keep)
            if keep.choice is not None:
                wanted.append(lambda row: row is not None and row.choice == keep.choice)
        wanted.append(lambda row: row is not None and row.choice == self.current)
        wanted.append(lambda row: row is not None and row.choice is not None)
        for test in wanted:
            for node, row in zip(nodes, rows, strict=True):
                if test(row):
                    return node
        return nodes[0] if nodes else None

    def _relabel_rows(self) -> None:
        """Redraw each row's marks in place; the rows stay where they are."""
        tree = self.query_one("#models-list", ModelsList)
        for group in tree.root.children:
            for node in (group, *group.children):
                if node.data is not None:
                    node.set_label(self._label(node.data))

    def _pane_focused(self) -> bool:
        return isinstance(self.focused, ModelDetailPane)

    def _tab_hint(self) -> str:
        """Where Tab goes next: the list, then details, then the buttons."""
        if self._pane_focused():
            return "moves to the buttons"
        if isinstance(self.focused, ButtonRow):
            return "moves to the list"
        return "moves to details"

    def on_descendant_focus(self) -> None:
        """Say where Tab goes from the part that has the focus now."""
        self.show_details()

    def show_details(self) -> None:
        """Show the highlighted model in the pane, with the dims, help and buttons."""
        with suppress(NoMatches):
            self._show_pane()
            self._show_help()
            self._update_buttons()
        # The pane's and help line's heights follow the model; share the rows again.
        self.call_after_refresh(self._fit_heights)

    def _show_pane(self) -> None:
        choice = self.highlighted_choice
        name = self.query_one("#models-detail-name", Static)
        provider = self.query_one("#models-detail-provider", Static)
        star = self.query_one("#models-star", ModelStarBox)
        thinking_line = self.query_one("#models-thinking-line", Horizontal)
        thinking = self.query_one("#models-thinking", ModelThinkingValue)
        facts = self.query_one("#models-detail-facts", Static)
        star.display = thinking_line.display = choice is not None
        if choice is None:
            row = self.highlighted_row
            if row is None:
                name.update("No model")
                provider.update("")
                facts.update("")
            elif row.group == _STARRED_GROUP:
                name.update("Starred")
                provider.update(_count_models(len(self._starred_rows())))
                facts.update("Ctrl+P cycles through the starred models.")
            else:
                name.update(row.group)
                count = sum(1 for model in self.choices if model.provider_name == row.group)
                provider.update(_count_models(count))
                facts.update("")
            return
        info = self.infos.get(choice)
        name.update(info.name if info is not None and info.name else choice.model)
        provider.update(choice.provider_name)
        star.update(f"{'[x]' if self.is_starred(choice) else '[ ]'} Starred")
        star.set_class(not self._can_star(choice), "-dimmed")
        thinking.update(self._thinking_text(choice))
        thinking.set_class(not self._can_choose_level(choice), "-dimmed")
        focused = self._pane_focused()
        controls = (star, thinking)
        for index, control in enumerate(controls):
            control.set_class(focused and index == self.control, "-selected")
        if focused:
            controls[self.control].scroll_visible(animate=False)
        facts.update(self._facts(choice, info))

    def _thinking_text(self, choice: ModelChoice) -> str:
        info = self.infos.get(choice)
        if info is None:
            return "unknown" if self.settings_failed else "…"
        level = self.thinking_default(choice)
        if not self._levels(choice):
            # One level or none: shown, with nothing to choose.
            return level or (info.thinking_levels[0] if info.thinking_levels else "none")
        return f"‹ {level or 'not set'} ›"

    def _facts(self, choice: ModelChoice, info: ModelInfo | None) -> str:
        if choice in self.unavailable_choices:
            return "Unavailable: its provider no longer lists it."
        if info is None:
            if self.settings_failed:
                return "Could not read the models' settings."
            return "Reading the model's details…"
        lines = [
            f"Context   {info.context_window:,}" if info.context_window else "Context   unknown",
            f"Output    {info.max_tokens:,}",
            f"Input     {', '.join(info.input)}",
        ]
        cost_in = info.cost.get("input", 0.0)
        cost_out = info.cost.get("output", 0.0)
        if cost_in or cost_out:
            lines.append(f"Cost      ${cost_in:g} in · ${cost_out:g} out")
        return "\n".join(lines)

    def _show_help(self) -> None:
        choice = self.highlighted_choice
        count = sum(1 for model in self.choices if self.is_starred(model))
        statuses = [f"{count} starred"]
        if not self.visible_choices:
            statuses.append("No matching models")
        starred = choice is not None and self.is_starred(choice)
        star_verb = "unstars" if starred else "stars"
        entries: list[tuple[str, str]] = []
        if self._pane_focused():
            if _MODEL_CONTROLS[self.control] == "star":
                entries.append(("Space", star_verb))
            else:
                entries.append(("←/→", "chooses the default"))
        entries.append(("Tab", self._tab_hint()))
        self.query_one("#models-help", Static).update(key_help(*entries, status=statuses))

    def _update_buttons(self) -> None:
        """Dim `Use Model` while no usable model is highlighted.

        Its label never changes: on a group's header it is dimmed, and Enter
        opens or closes the group as a tree's Enter does.
        """
        choice = self.highlighted_choice
        row = self.query_one("#models-buttons", ButtonRow)
        row.set_dimmed("use_model", choice is None or choice in self.unavailable_choices)

    # -- updates from the app --------------------------------------------------

    def update_choices(
        self, choices: Sequence[ModelChoice], starred: Sequence[ModelChoice]
    ) -> None:
        """Publish a refreshed catalog without replacing the open dialog."""
        keep = self.highlighted_row
        if self._take_choices(choices, starred) and self.is_mounted:
            self._refresh_list(keep=keep)

    def update_infos(self, infos: Sequence[ModelInfo]) -> None:
        """Publish what the session says of the models: limits, stars and defaults."""
        self._take_infos(infos)
        self.settings_failed = False
        if self.is_mounted:
            self.show_details()

    def settings_unread(self, *, can_star: bool) -> None:
        """Say the session could not read the models' settings.

        Starring then follows `can_star`, the session's own say, and the
        default thinking control stays dimmed for models it has not described.
        """
        self.settings_failed = True
        self.can_star_without_settings = can_star
        if self.is_mounted:
            self.show_details()

    def cancel_refresh(self) -> None:
        """Stop work owned by this dialog when it is no longer shown."""
        if self.refresh_worker is not None and not self.refresh_worker.is_finished:
            self.refresh_worker.cancel()

    def on_unmount(self) -> None:
        """Also cancel when a caller removes the dialog without dismissing it."""
        self.cancel_refresh()

    # -- events ----------------------------------------------------------------

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter the list as the search changes."""
        if event.input.id != "models-search":
            return
        event.stop()
        if self.search_value == event.value:
            return
        self.search_value = event.value
        self._refresh_list(keep=self.highlighted_row)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter is the Use Model binding's; the field submits nothing."""
        event.stop()

    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted[ModelRow]) -> None:
        """Follow the highlight with the pane."""
        event.stop()
        self.show_details()

    def on_tree_node_selected(self, event: Tree.NodeSelected[ModelRow]) -> None:
        """A click on a model only highlights it; Enter uses it, through its binding."""
        event.stop()

    def on_tree_node_expanded(self, event: Tree.NodeExpanded[ModelRow]) -> None:
        self._group_toggled(event.node, opened=True)

    def on_tree_node_collapsed(self, event: Tree.NodeCollapsed[ModelRow]) -> None:
        self._group_toggled(event.node, opened=False)

    def _group_toggled(self, node: TreeNode[ModelRow], *, opened: bool) -> None:
        """Remember a group the user opened or closed, for when the search clears."""
        if node.data is not None and not self.search_value.strip():
            if opened:
                self.open_groups.add(node.data.group)
            else:
                self.open_groups.discard(node.data.group)
        self.show_details()

    def _on_top(self) -> bool:
        return self.is_attached and self.app.screen is self

    def _notify(self, message: str, *, severity: Literal["information", "warning"]) -> None:
        notify = getattr(self.app, "_notify", None)
        if callable(notify):
            notify(message, severity=severity)
        else:
            self.app.notify(message, severity=severity)

    # -- actions ---------------------------------------------------------------

    def action_cursor_up(self) -> None:
        """Move to the previous model, or the pane's previous control."""
        if not self._on_top():
            return
        if self._pane_focused():
            self._select_control(0)
        else:
            self.query_one("#models-list", ModelsList).action_cursor_up()

    def action_cursor_down(self) -> None:
        """Move to the next model, or the pane's next control."""
        if not self._on_top():
            return
        if self._pane_focused():
            self._select_control(len(_MODEL_CONTROLS) - 1)
        else:
            self.query_one("#models-list", ModelsList).action_cursor_down()

    def _select_control(self, index: int) -> None:
        self.control = index
        self.show_details()

    def action_tick_control(self) -> None:
        """Tick or untick `Starred`, when the pane has it selected."""
        if not self._on_top() or not self._pane_focused():
            return
        if _MODEL_CONTROLS[self.control] == "star" and (choice := self.highlighted_choice):
            self._toggle_star(choice)

    def action_choose_level(self, step: int) -> None:
        """Choose the default thinking level, when the pane has it selected."""
        if not self._on_top() or not self._pane_focused():
            return
        if _MODEL_CONTROLS[self.control] == "thinking" and (choice := self.highlighted_choice):
            self._choose_level(choice, step)

    def click_star(self) -> None:
        """Tick or untick the clicked `Starred` box."""
        if self._on_top() and (choice := self.highlighted_choice) is not None:
            self.control = _MODEL_CONTROLS.index("star")
            self._toggle_star(choice)

    def click_thinking(self) -> None:
        """Choose the next default level, for a click on the value."""
        if self._on_top() and (choice := self.highlighted_choice) is not None:
            self.control = _MODEL_CONTROLS.index("thinking")
            self._choose_level(choice, 1)

    def _toggle_star(self, choice: ModelChoice) -> None:
        if choice not in self.infos and not self.settings_failed:
            self._notify("Still reading the models' settings.", severity="warning")
            return
        if not self._can_star(choice):
            self._notify(
                f"{choice.provider_name}:{choice.model} cannot be starred in this session.",
                severity="warning",
            )
            return
        star = not self.is_starred(choice)
        self.pending_stars[choice] = star
        self._save(self._save_star(choice, star))
        if star and choice not in self._starred_rows():
            # Starred here for the first time: the Starred group lists it now.
            self.starred_here.add(choice)
            self._refresh_list(keep=self.highlighted_row)
        else:
            self._relabel_rows()
        self.show_details()

    def _choose_level(self, choice: ModelChoice, step: int) -> None:
        info = self.infos.get(choice)
        label = f"{choice.provider_name}:{choice.model}"
        if info is None:
            self._notify(
                f"Could not read the settings of {label}, so its default cannot be chosen."
                if self.settings_failed
                else "Still reading the models' settings.",
                severity="warning",
            )
            return
        levels = self._levels(choice)
        if not levels:
            self._notify(f"{label} offers no choice of thinking level.", severity="warning")
            return
        if not info.can_set_thinking_default:
            self._notify(
                f"A default thinking level cannot be saved for {label} in this session.",
                severity="warning",
            )
            return
        current = self.thinking_default(choice)
        index = levels.index(current) if current in levels else 0
        level = levels[(index + step) % len(levels)]
        self.pending_defaults[choice] = level
        self._save(self._save_default(choice, level))
        self.show_details()

    # -- saving ------------------------------------------------------------------

    def _save(self, save: Coroutine[Any, Any, None]) -> None:
        """Save on the app, so a save made just before the dialog closes still lands."""
        self.app.run_worker(save, exclusive=False)

    async def _save_star(self, choice: ModelChoice, star: bool) -> None:
        async with self._saving:
            refusal = await self.save_star(choice, star)
        if refusal is None and star != (choice in self.applied_stars):
            stars = [model for model in self.applied_stars if model != choice]
            self.applied_stars = (*stars, choice) if star else tuple(stars)
        if self.pending_stars.get(choice) == star:
            # The last change made to this star: the dialog now shows the saved one.
            del self.pending_stars[choice]
        self._saved(refusal)

    async def _save_default(self, choice: ModelChoice, level: str | None) -> None:
        async with self._saving:
            refusal = await self.save_thinking_default(choice, level)
        info = self.infos.get(choice)
        if refusal is None and info is not None:
            self.infos[choice] = replace(info, thinking_default=level)
        if self.pending_defaults.get(choice, level) == level:
            self.pending_defaults.pop(choice, None)
        self._saved(refusal)

    def _saved(self, refusal: str | None) -> None:
        """Show the saved state; name a refusal, whose change is now undone."""
        if not self.is_mounted:
            # Closed meanwhile: the app names a refusal in an alert of its own.
            return
        if refusal is not None:
            self._notify(f"Not saved: {refusal}", severity="warning")
        self._relabel_rows()
        self.show_details()

    def action_use_model(self) -> None:
        """Close with the highlighted model, to switch to it.

        On a group's header, where `Use Model` is dimmed, open or close the
        group instead.
        """
        if not self._on_top():
            return
        node = self.query_one("#models-list", ModelsList).cursor_node
        if node is not None and node.data is not None and node.data.choice is None:
            node.toggle()
            return
        choice = self.highlighted_choice
        if choice is None or choice in self.unavailable_choices:
            return
        self.cancel_refresh()
        self.dismiss(choice)

    def action_cancel(self) -> None:
        """Close, keeping the active model; the stars and defaults are saved."""
        if not self._on_top():
            return
        self.cancel_refresh()
        self.dismiss(None)


#: The dialog's control for each field a custom provider's check can fault.
_CUSTOM_PROVIDER_INPUTS: dict[CustomProviderField, str] = {
    "provider_name": "custom-provider-name",
    "base_url": "custom-provider-base-url",
    "api_key_env": "custom-provider-api-key-env",
    "models": "custom-provider-models",
    "default_model": "custom-provider-default-model",
    "api_key": "custom-provider-api-key",
}


def custom_provider_id(name: str) -> str:
    """The id a custom provider named `name` is used by in commands and config.

    ``Nebius AI Studio`` becomes ``nebius-ai-studio``; a name that is already
    an id, such as ``nebius``, is kept.
    """
    return re.sub(r"[^a-z0-9_-]+", "-", name.strip().casefold()).strip("-")


def custom_provider_key_env(provider_id: str) -> str:
    """The environment variable a custom provider's key is also read from."""
    return re.sub(r"[^A-Z0-9]+", "_", provider_id.upper()).strip("_") + "_API_KEY"


class DefaultModelChoice(Static, can_focus=True):
    """A choice among the models the form lists: ←/→ change it, Enter submits the form."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("left", "step(-1)", "Previous", show=False),
        Binding("right", "step(1)", "Next", show=False),
        Binding("enter", "screen.submit", "Add", show=False),
    ]

    def __init__(self, *, id: str) -> None:
        super().__init__("", id=id, markup=False)
        self.models: tuple[str, ...] = ()
        self.index = 0

    @property
    def value(self) -> str:
        """The chosen model, or "" while no model is listed."""
        return self.models[self.index] if self.models else ""

    def set_models(self, models: tuple[str, ...]) -> None:
        """Offer `models`, keeping the chosen one while it is still listed."""
        current = self.value
        self.models = models
        self.index = models.index(current) if current in models else 0
        self._show()

    def action_step(self, offset: int) -> None:
        """Choose the previous or next model, stopping at either end."""
        if self.models:
            self.index = max(0, min(len(self.models) - 1, self.index + offset))
            self._show()

    def on_mount(self) -> None:
        """Show the empty choice."""
        self._show()

    def _show(self) -> None:
        if not self.models:
            self.update("  The first model listed")
            self.add_class("-empty")
            return
        self.remove_class("-empty")
        before = "‹ " if self.index > 0 else "  "
        after = " ›" if self.index < len(self.models) - 1 else ""
        self.update(f"{before}{self.value}{after}")


class CustomProviderLoginScreen(
    FitsTerminal, ButtonActions, ModalScreen[CustomProviderLoginResult | _LoginFlowAction | None]
):
    """Form for adding an OpenAI-compatible provider: Settings' "Add an API endpoint".

    Add is dimmed until the form can be saved. Enter adds from any field once
    it can, and otherwise moves to the field that still needs something; Tab
    moves to the next field.
    """

    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {
        "#custom-provider-fields": 20,
    }

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
    ]

    _INPUT_IDS: ClassVar[tuple[str, ...]] = (
        "custom-provider-name",
        "custom-provider-base-url",
        "custom-provider-models",
        "custom-provider-api-key",
        "custom-provider-api-key-env",
    )

    def __init__(self, *, theme: TuiTheme, can_go_back: bool = False) -> None:
        super().__init__()
        self.theme = theme
        self.can_go_back = can_go_back

    def compose(self) -> ComposeResult:
        """Compose the form: a label beside each field."""

        def row(label: str, field: Widget) -> Horizontal:
            return Horizontal(
                Label(label, classes="custom-provider-label"), field, classes="custom-provider-row"
            )

        with Vertical(id="login-screen"):
            yield Static("Add an API endpoint", id="login-title")
            yield Static("Any OpenAI-compatible server, by its URL.", id="custom-provider-help")
            with VerticalScroll(id="custom-provider-fields", can_focus=False):
                yield row(
                    "Name", Input(placeholder="e.g. Nebius AI Studio", id="custom-provider-name")
                )
                yield Static("", id="custom-provider-id", classes="custom-provider-note")
                yield row(
                    "URL",
                    Input(
                        placeholder="e.g. https://api.studio.nebius.ai/v1",
                        id="custom-provider-base-url",
                    ),
                )
                yield row(
                    "Models",
                    Input(
                        placeholder="Model ids, separated by commas",
                        id="custom-provider-models",
                    ),
                )
                yield row("Default", DefaultModelChoice(id="custom-provider-default-model"))
                yield row(
                    "API key",
                    Input(placeholder="Paste API key", password=True, id="custom-provider-api-key"),
                )
                yield row("Key variable", Input(id="custom-provider-api-key-env"))
                yield Static("", id="custom-provider-problem", classes="custom-provider-note")
            yield ButtonRow(
                _step_buttons(DialogButton("Add", "save", "default"), self.can_go_back),
                id="login-buttons",
            )
            yield Static(
                key_help(("Tab", "moves to the next field"), ("←/→", "choose the default")),
                id="login-footer",
            )

    def on_mount(self) -> None:
        """Focus the first field, with Add dimmed until there is something to add."""
        self._revalidate()
        self.query_one("#custom-provider-name", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Recheck the form as it is typed."""
        if event.input.id in self._INPUT_IDS:
            event.stop()
            self._revalidate()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter in any field: add, or go to the field that needs something."""
        if event.input.id in self._INPUT_IDS:
            event.stop()
            self.action_submit()

    def action_submit(self) -> None:
        """Add when the form can be saved, else focus the field at fault."""
        login, problem = self._check()
        if problem is None:
            self.dismiss(self._result(login))
            return
        self.query_one(f"#{_CUSTOM_PROVIDER_INPUTS[problem.field]}").focus()

    def action_save(self) -> None:
        """The Add button: dimmed, it is not pressed while there is a problem."""
        login, problem = self._check()
        if problem is None:
            self.dismiss(self._result(login))

    def _login(self) -> CustomProviderLogin:
        def value(input_id: str) -> str:
            return self.query_one(f"#{input_id}", Input).value.strip()

        name = value("custom-provider-name")
        provider_id = custom_provider_id(name)
        models = tuple(
            dict.fromkeys(
                item.strip() for item in value("custom-provider-models").split(",") if item.strip()
            )
        )
        return CustomProviderLogin(
            provider_name=provider_id,
            display_name=name,
            base_url=value("custom-provider-base-url"),
            api_key_env=value("custom-provider-api-key-env")
            or (custom_provider_key_env(provider_id) if provider_id else ""),
            models=models,
            default_model=self.query_one(DefaultModelChoice).value,
            api_key=value("custom-provider-api-key"),
        )

    def _check(self) -> tuple[CustomProviderLogin, CustomProviderProblem | None]:
        # The session refuses the same, so the dialog and it cannot disagree.
        login = self._login()
        return login, custom_provider_problem(login)

    def _revalidate(self) -> None:
        """Dim Add while the form cannot be saved; name a problem in what was typed."""
        name = self.query_one("#custom-provider-name", Input).value.strip()
        provider_id = custom_provider_id(name)
        self.query_one("#custom-provider-id", Static).update(
            f"Used in commands as {provider_id}" if provider_id else ""
        )
        self.query_one("#custom-provider-api-key-env", Input).placeholder = (
            f"{custom_provider_key_env(provider_id)} (optional)" if provider_id else "Optional"
        )
        self.query_one(DefaultModelChoice).set_models(self._login().models)
        _, problem = self._check()
        self.query_one(ButtonRow).set_dimmed("save", problem is not None)
        for widget_id in _CUSTOM_PROVIDER_INPUTS.values():
            self.query_one(f"#{widget_id}").remove_class("-invalid")
        message = ""
        if problem is not None:
            # A field not yet filled in is not a problem to name: Add is dimmed.
            field = self.query_one(f"#{_CUSTOM_PROVIDER_INPUTS[problem.field]}")
            if not isinstance(field, Input) or field.value.strip():
                message = problem.message
                field.add_class("-invalid")
        self.query_one("#custom-provider-problem", Static).update(message)

    @staticmethod
    def _result(login: CustomProviderLogin) -> CustomProviderLoginResult:
        return CustomProviderLoginResult(
            provider_name=login.provider_name,
            display_name=login.display_name,
            base_url=login.base_url,
            api_key_env=login.api_key_env,
            models=login.models,
            default_model=login.default_model,
            api_key=login.api_key,
        )

    def action_back(self) -> None:
        """Return to the step before this one."""
        self.dismiss(_LoginFlowAction.BACK)

    def action_cancel(self) -> None:
        """Close the login flow without saving."""
        self.dismiss(None)


class LoginScreen(ButtonActions, ModalScreen[str | _LoginFlowAction | None]):
    """Password prompt for saving a provider API key."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(
        self, provider: ProviderCatalogEntry, *, theme: TuiTheme, can_go_back: bool = False
    ) -> None:
        super().__init__()
        self.provider = provider
        self.theme = theme
        self.can_go_back = can_go_back

    def compose(self) -> ComposeResult:
        """Compose the provider login prompt."""
        with Vertical(id="login-screen"):
            yield Static(f"Sign in to {self.provider.display_name}", id="login-title")
            yield Static("Paste this provider's API key.", id="login-help")
            yield Input(placeholder="Paste API key", password=True, id="login-api-key")
            yield ButtonRow(_step_buttons(_SAVE_BUTTON, self.can_go_back), id="login-buttons")

    def on_mount(self) -> None:
        """Focus the API key field; Save waits for a key."""
        self.query_one("#login-api-key", Input).focus()
        self.query_one(ButtonRow).set_dimmed("save")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Offer Save once there is a key to save."""
        if event.input.id == "login-api-key":
            self.query_one(ButtonRow).set_dimmed("save", not event.value.strip())

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter presses Save."""
        if event.input.id != "login-api-key":
            return
        event.stop()
        self.query_one(ButtonRow).press_value("save")

    def action_save(self) -> None:
        """Dismiss with the API key."""
        key = self.query_one("#login-api-key", Input).value.strip()
        if key:
            self.dismiss(key)

    def action_back(self) -> None:
        """Return to the step before this one without saving."""
        self.dismiss(_LoginFlowAction.BACK)

    def action_cancel(self) -> None:
        """Close the login flow without saving."""
        self.dismiss(None)


#: What the OAuth code field asks for, unless the provider's prompt says otherwise.
_OAUTH_CODE_PLACEHOLDER = "Paste redirect URL or authorization code"


class OAuthLoginScreen(ButtonActions, ModalScreen[OAuthCredential | _LoginFlowAction | None]):
    """OAuth login flow for providers backed by subscription auth."""

    BINDINGS: ClassVar[list[BindingEntry]] = [
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(
        self,
        provider: ProviderCatalogEntry,
        *,
        theme: TuiTheme,
        login: Callable[[OAuthLoginCallbacks], Awaitable[OAuthCredential]] | None = None,
        can_go_back: bool = False,
    ) -> None:
        super().__init__()
        self.provider = provider
        self.theme = theme
        self.can_go_back = can_go_back
        self._login = login
        self._manual_code_future: asyncio.Future[str] | None = None
        self._manual_code_value: str | None = None
        self._prompt_allows_empty = False

    def compose(self) -> ComposeResult:
        """Compose the OAuth login prompt."""
        with Vertical(id="login-screen"):
            yield Static(f"Sign in to {self.provider.display_name}", id="login-title")
            yield Static("Follow the provider instructions to complete login.", id="login-help")
            yield Static("", id="login-oauth-url")
            # Shown only while the flow waits for something typed: a device
            # flow's code goes into the browser, not here.
            yield Input(placeholder=_OAUTH_CODE_PLACEHOLDER, id="login-oauth-code")
            yield ButtonRow(
                _step_buttons(
                    DialogButton("Submit Code", "submit_code", "default"), self.can_go_back
                ),
                id="login-buttons",
            )

    def on_mount(self) -> None:
        """Start OAuth, with the code field hidden until the flow asks for one."""
        self.query_one("#login-oauth-code", Input).display = False
        self._dim_submit()
        self.run_worker(self._run_login(), exclusive=True)

    def _dim_submit(self) -> None:
        """Dim Submit Code while nothing is asked, or the field is empty and must not be."""
        code = self.query_one("#login-oauth-code", Input)
        empty = not code.value.strip()
        self.query_one(ButtonRow).set_dimmed(
            "submit_code", not code.display or (empty and not self._prompt_allows_empty)
        )

    def _show_code_field(self, placeholder: str | None = None) -> None:
        code = self.query_one("#login-oauth-code", Input)
        code.placeholder = placeholder or _OAUTH_CODE_PLACEHOLDER
        code.display = True
        code.focus()
        self._dim_submit()

    def _hide_code_field(self) -> None:
        code = self.query_one("#login-oauth-code", Input)
        code.value = ""
        code.display = False
        self._dim_submit()

    async def _run_login(self) -> None:
        try:
            oauth_provider = get_oauth_provider(self.provider.name)
            login = self._login or (oauth_provider.login if oauth_provider is not None else None)
            if login is None:
                raise RuntimeError(f"No OAuth implementation for {self.provider.name}")
            credential = await login(
                OAuthLoginCallbacks(
                    on_auth=self._show_auth,
                    on_device_code=self._show_device_code,
                    on_prompt=self._prompt_for_code,
                    on_select=self._select_option,
                    on_progress=self._show_progress,
                    on_manual_code_input=self._manual_code_input,
                )
            )
        except Exception as exc:  # noqa: BLE001 - surface OAuth failures in the TUI
            self.query_one("#login-help", Static).update(f"OAuth failed: {exc}")
            return
        self.dismiss(credential)

    def _show_auth(self, info: OAuthAuthInfo) -> None:
        self._show_url(info.url)
        # Copy only the browser-flow URL. It is hundreds of characters long and
        # wraps across the dialog, so hand-selecting it is what corrupts it;
        # taking over the clipboard is worth it there and nowhere else.
        with suppress(Exception):
            self.app.copy_to_clipboard(info.url)
        self.notify("Authorization URL copied to clipboard.")
        if info.instructions:
            self.query_one("#login-help", Static).update(info.instructions)

    def _show_url(self, url: str) -> None:
        """Display a URL as one clickable unit.

        Authorization URLs are far wider than the dialog, so they render across
        several wrapped lines. Selecting those lines by hand tends to corrupt
        the URL — a query parameter split across a wrap picks up the line break
        or trailing padding and the provider rejects the request. An OSC 8
        hyperlink keeps a click on any wrapped line opening the intact URL.
        """
        self.query_one("#login-oauth-url", Static).update(Text(url, style=Style(link=url)))

    def _show_device_code(self, info: OAuthDeviceCodeInfo) -> None:
        # No clipboard copy here: the verification URI is short and clickable,
        # and the thing the user carries to the browser is the code below it.
        self._show_url(info.verification_uri)
        self.query_one("#login-help", Static).update(
            f"Open the URL and enter code: {info.user_code}"
        )

    def _show_progress(self, message: str) -> None:
        self.query_one("#login-help", Static).update(message)

    async def _prompt_for_code(self, prompt: OAuthPrompt) -> str:
        self.query_one("#login-help", Static).update(prompt.message)
        self._prompt_allows_empty = prompt.allow_empty
        try:
            return await self._manual_code_input(prompt.placeholder)
        finally:
            self._prompt_allows_empty = False
            if self.is_attached:
                # Answered: what the flow does next needs nothing typed here.
                self._hide_code_field()

    async def _select_option(self, prompt: OAuthSelectPrompt) -> str | None:
        self.query_one("#login-help", Static).update(prompt.message)
        return prompt.options[0].id if prompt.options else None

    async def _manual_code_input(self, placeholder: str | None = None) -> str:
        if self._manual_code_value is not None:
            return self._manual_code_value
        self._show_code_field(placeholder)
        loop = asyncio.get_running_loop()
        self._manual_code_future = loop.create_future()
        try:
            return await self._manual_code_future
        finally:
            self._manual_code_future = None

    def on_input_changed(self, event: Input.Changed) -> None:
        """Offer Submit Code once there is a code."""
        if event.input.id == "login-oauth-code":
            self._dim_submit()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter presses Submit Code."""
        if event.input.id != "login-oauth-code":
            return
        event.stop()
        self.query_one(ButtonRow).press_value("submit_code")

    def action_submit_code(self) -> None:
        """Resolve the manual OAuth code fallback."""
        value = self.query_one("#login-oauth-code", Input).value.strip()
        if not value and not self._prompt_allows_empty:
            return
        self._manual_code_value = value
        if self._manual_code_future is not None and not self._manual_code_future.done():
            self._manual_code_future.set_result(value)

    def action_back(self) -> None:
        """Return to the step before this one without saving credentials."""
        self._cancel_manual_code_input()
        self.dismiss(_LoginFlowAction.BACK)

    def action_cancel(self) -> None:
        """Close the login flow without saving credentials."""
        self._cancel_manual_code_input()
        self.dismiss(None)

    def _cancel_manual_code_input(self) -> None:
        if self._manual_code_future is not None and not self._manual_code_future.done():
            self._manual_code_future.cancel()


#: Keys an extension key interceptor is never consulted for. These flow
#: straight to normal dispatch so a buggy interceptor (one that returns True
#: too broadly) cannot swallow the session's hard interrupt/exit reflexes and
#: brick the TUI. Deliberately minimal — only the always-available escape
#: hatches: ``ctrl+d`` (the ``quit`` action, exits the app) and ``ctrl+c``
#: (Tau binds it to ``clear_prompt``, but it is the terminal-standard
#: SIGINT/interrupt reflex users hit to bail). NOT reserved: escape/enter/
#: arrows/tab/left/right — those are load-bearing for the tau-subagents
#: extension and must stay interceptable. This is Tau's counterpart to Pi's
#: ``RESERVED_KEYBINDINGS_FOR_EXTENSION_CONFLICTS`` (runner.ts:69), applied
#: here to the pre-dispatch interceptor rather than a registerShortcut API.
RESERVED_EXTENSION_INTERCEPTOR_KEYS: frozenset[str] = frozenset({"ctrl+c", "ctrl+d"})


def _collect_garbage_while_idle() -> None:
    """Run a full collection and freeze the survivors.

    Keeps automatic gen-2 passes (100-400ms in a long session) out of streaming.
    Unfreezing first means cycles among older objects are still collected.
    """
    gc.unfreeze()
    gc.collect()
    gc.freeze()


class TauTuiApp(RowKeys, App[None]):
    """Interactive Textual frontend for a coding session, held as a `SessionClient`."""

    TITLE = BRANDING.product_name
    CSS = (
        """
    Screen {
        layout: vertical;
        background: $tau-screen-background;
        color: $tau-screen-text;
    }

    Toast {
        background: $tau-chrome-background;
        color: $tau-chrome-text;
    }

    Toast .toast--title {
        color: $tau-accent;
    }

    /* Textual's Toast severity classes use the 'outer' box, whose edges are
       half-block glyphs (▌▛▜) that some terminal fonts draw shorter than the
       full cell, leaving gaps in the left bar. Use solid box-drawing borders
       with the same severity colors. */
    Toast.-information {
        border-left: solid $success;
    }

    Toast.-warning {
        border-left: solid $warning;
    }

    Toast.-error {
        border-left: solid $error;
    }

    #workspace {
        height: 1fr;
    }

    #sidebar {
        width: 40;
        min-width: 36;
        height: 1fr;
        padding: 1 1 1 2;
        background: $tau-prompt-background;
        border: none;
    }

    #sidebar-scroll {
        height: 1fr;
        scrollbar-size-vertical: 1;
    }

    #sidebar-content {
        height: auto;
    }

    #sidebar .sidebar-separator {
        height: auto;
    }

    #sidebar .sidebar-resource-section {
        width: 1fr;
        height: auto;
        padding: 0;
        background: transparent;
        border: none;
    }

    #sidebar .sidebar-resource-section:focus-within {
        background-tint: transparent;
    }

    #sidebar .sidebar-resource-section CollapsibleTitle {
        width: 1fr;
        padding: 0 0 0 1;
        color: $tau-prompt-text;
        text-style: none;
        background: transparent;
    }

    #sidebar .sidebar-resource-section CollapsibleTitle:hover,
    #sidebar .sidebar-resource-section CollapsibleTitle:focus {
        color: $tau-prompt-text;
        text-style: none;
        background: transparent;
    }

    #sidebar .sidebar-resource-section Contents {
        padding: 1 0 0 1;
    }

    #sidebar .sidebar-section-title {
        height: 1;
        padding: 0 0 0 1;
        color: $tau-prompt-text;
        text-style: bold;
    }

    #sidebar .sidebar-file-list {
        width: 1fr;
        height: auto;
    }

    #sidebar .sidebar-resource-origin,
    #sidebar .sidebar-file-empty,
    #sidebar .sidebar-file-overflow {
        width: 1fr;
        height: auto;
        color: $tau-muted-text;
    }

    #sidebar .sidebar-file-item {
        width: 1fr;
        height: auto;
        color: $tau-muted-text;
        background: transparent;
    }

    #sidebar .sidebar-file-item:hover,
    #sidebar .sidebar-file-item:focus {
        color: $tau-highlight-text;
        background: $tau-highlight-background;
        text-style: underline;
    }

    #sidebar-extension-sections,
    #sidebar .extension-sidebar-section,
    #sidebar .extension-sidebar-body {
        width: 1fr;
        height: auto;
    }

    #sidebar .extension-sidebar-title {
        height: auto;
        padding: 0 0 0 1;
    }

    #sidebar .extension-sidebar-body {
        padding: 1 0 0 1;
    }

    #sidebar-brand {
        height: auto;
        color: $tau-prompt-text;
    }

    TauTuiApp.-hide-sidebar #sidebar {
        display: none;
    }

    TauTuiApp.-sidebar-right #sidebar {
        dock: right;
    }

    #main-pane {
        width: 1fr;
    }

    #transcript {
        /* `100%`, not the default `1fr`: in a vertical layout Textual sizes
           `1fr` widths against the container minus the widest sibling
           margin (#above-prompt-slot's `0 1`), which left two dead columns
           down the transcript's right edge. */
        width: 100%;
        height: 1fr;
        border: none;
        background: $tau-transcript-background;
        padding: 0;
        overflow-x: auto;
        scrollbar-size-vertical: 0;
        scrollbar-size-horizontal: 1;
    }

    /* Component seam: generic extension mount points. */
    #main-slot {
        display: none;
        height: 1fr;
        border: none;
        background: $tau-transcript-background;
        padding: 0 0 0 2;
        overflow-x: auto;
        scrollbar-size-vertical: 0;
        scrollbar-size-horizontal: 1;
    }

    #sidebar-file-editor {
        width: 1fr;
        height: 1fr;
        padding: 0 1;
    }

    #sidebar-file-editor-title {
        height: 1;
        color: $tau-accent;
        text-style: bold;
    }

    #sidebar-file-editor-path,
    #sidebar-file-editor-help,
    #sidebar-file-editor-status {
        height: 1;
        color: $tau-muted-text;
    }

    #sidebar-file-editor-path {
        margin-bottom: 1;
    }

    #sidebar-file-editor-input {
        height: 1fr;
        background: $tau-prompt-background;
        color: $tau-prompt-text;
        border: solid $tau-prompt-border;
    }

    #above-prompt-slot {
        height: auto;
        max-height: 8;
        margin: 0 1 0 1;
        padding: 0;
        background: $tau-screen-background;
    }

    #below-prompt-slot {
        height: auto;
        max-height: 8;
        margin: 0 1 0 1;
        padding: 0;
        background: $tau-screen-background;
    }

    #queued-messages {
        height: auto;
        max-height: 8;
        margin: 0 1 1 1;
        padding: 0 1;
        background: $tau-screen-background;
        color: $tau-muted-text;
    }

    /* Always one row tall, so the notice appearing moves nothing. It is
       hidden unless hidden thinking is in progress. While the transcript
       follows the newest output, `_apply_activity_indicator` lifts it one row,
       over the transcript's thinking placeholder. The left padding puts its
       text in the prompt's text column. */
    #thinking-notice {
        height: 1;
        margin: 0;
        padding: 0 0 0 2;
        color: $tau-muted-text;
    }

    /* The prompt's rules run the full width of the main pane, across the
       logo column too. `_apply_activity_indicator` recolours them while a
       turn runs and in shell mode. */
    #prompt-row {
        height: auto;
        margin: 0;
        border-top: solid $tau-prompt-border;
        border-bottom: solid $tau-prompt-border;
    }

    #prompt-row.-shell-mode {
        border-top: solid $tau-tool-running;
        border-bottom: solid $tau-tool-running;
    }

    /* The logo or spinner sits in column 0; one blank column follows it, and
       typed text starts in column 2, the same column as transcript text. */
    #prompt-prefix {
        width: 2;
        height: 1;
        padding: 0;
        margin: 0;
        content-align: left top;
        color: $tau-accent;
        text-style: bold;
    }

    #prompt {
        width: 1fr;
        height: auto;
        background: $tau-screen-background;
        color: $tau-prompt-text;
        border: none;
        margin: 0;
        padding: 0 1 0 0;
        max-height: 6;
    }

    /* No inset: the path and model start in column 0 and the token count
       ends in the last column, like the prompt's full-width rules. */
    #compact-session-info {
        height: auto;
        max-height: 3;
        margin: 0;
        padding: 0;
        color: $tau-muted-text;
    }

    /* Floats over the transcript, its bottom edge on the prompt's top edge.
       Taking no room in the layout, it moves nothing when it opens or
       closes. `_place_completions` sets its size and offset. */
    #autocomplete {
        overlay: screen;
        position: absolute;
        height: auto;
        margin: 0;
        padding: 0 1;
        background: $tau-autocomplete-background;
        color: $tau-screen-text;
        border: solid $tau-border;
        overflow-y: auto;
    }

    SessionPickerScreen,
    PromptTemplatePickerScreen,
    PromptTemplateEditorScreen,
    SkillPickerScreen,
    TreePickerScreen,
    ToolsReferenceScreen,
    CommandOutputScreen {
        align: center middle;
    }

    #session-picker,
    #prompt-template-picker,
    #prompt-template-editor,
    #skill-picker,
    #tree-picker,
    #tools-reference {
        width: 76;
        max-width: 90%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $tau-chrome-background;
        border: solid $tau-border;
    }

    #session-picker-title,
    #prompt-template-picker-title,
    #prompt-template-editor-title,
    #skill-picker-title,
    #tree-picker-title,
    #tools-reference-title {
        height: 1;
        color: $tau-chrome-text;
        text-style: bold;
        margin-bottom: 1;
    }

    #session-picker-search,
    #prompt-template-picker-search,
    #skill-picker-search,
    #tools-reference-search {
        height: 3;
        margin-bottom: 1;
        background: $tau-prompt-background;
        color: $tau-prompt-text;
        border: solid $tau-prompt-border;
    }

    #tools-reference-header {
        height: 1;
        color: $tau-muted-text;
        text-style: bold;
    }

    #prompt-template-editor {
        height: 80%;
    }

    #prompt-template-editor-path {
        height: 1;
        margin-bottom: 1;
        color: $tau-muted-text;
    }

    #prompt-template-editor-input {
        height: 1fr;
        background: $tau-prompt-background;
        color: $tau-prompt-text;
        border: solid $tau-prompt-border;
    }

    #session-picker-list,
    #prompt-template-picker-list,
    #skill-picker-list,
    #tree-picker-list,
    #tools-reference-list {
        height: auto;
        max-height: 16;
        background: $tau-transcript-background;
        border: solid $tau-border;
    }

    ListView,
    OptionList {
        scrollbar-background: $tau-transcript-background;
        scrollbar-color: $tau-border;
        scrollbar-color-hover: $tau-highlight-background;
        scrollbar-background-hover: $tau-transcript-background;
        scrollbar-color-active: $tau-accent;
        scrollbar-background-active: $tau-transcript-background;
        scrollbar-size-vertical: 2;
    }

    ListView > ListItem.-highlight {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }

    ListView > ListItem.-highlight Label {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }

    OptionList > .option-list--option-highlighted {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }

    #skill-picker-list .skill-picker-row {
        height: 1;
    }

    #skill-picker-list .skill-picker-name {
        width: 35%;
        text-style: bold;
    }

    #skill-picker-list .skill-picker-description {
        width: 65%;
        color: $tau-muted-text;
    }

    #skill-picker-list ListItem.-highlight .skill-picker-description {
        color: $tau-highlight-text;
    }

    #skill-picker-detail {
        height: auto;
        max-height: 8;
        color: $tau-chrome-text;
    }

    #skill-picker-detail-text {
        height: auto;
    }

    #session-picker-help,
    #prompt-template-picker-help,
    #prompt-template-editor-help,
    #skill-picker-help,
    #tree-picker-help {
        height: 1;
        margin-top: 1;
        color: $tau-muted-text;
    }

    #tree-picker-help {
        height: auto;
    }

    ExtensionSelectScreen,
    ExtensionInputScreen,
    ExtensionEditorScreen,
    LocalBackendPickerScreen,
    LocalBackendScreen,
    LocalChoiceConfirmScreen,
    LocalConfigureScreen,
    LocalModelActionScreen,
    LocalSearchResultsScreen,
    ProjectTrustScreen {
        align: center middle;
    }

    ProjectTrustScreen {
        /* Textual's background stays a real color; Tau's screen background
           can be the terminal's default, which would tint as black. */
        background: $background 60%;
    }

    #extension-select,
    #extension-input,
    #extension-editor {
        width: 76;
        max-width: 90%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $tau-chrome-background;
        border: solid $tau-border;
    }

    #extension-select-title,
    #extension-input-title,
    #extension-editor-title {
        height: auto;
        color: $tau-chrome-text;
        text-style: bold;
        margin-bottom: 1;
    }

    #extension-select-list {
        height: auto;
        max-height: 16;
        background: $tau-transcript-background;
        border: solid $tau-border;
    }

    #extension-input-field {
        background: $tau-transcript-background;
        border: solid $tau-border;
    }

    #extension-editor-field {
        height: 12;
        background: $tau-transcript-background;
        border: solid $tau-border;
    }

    #extension-editor-help {
        height: 1;
        margin-top: 1;
        color: $tau-muted-text;
    }

    #local-backend-picker,
    #local-backend-screen,
    #local-configure-screen,
    #local-confirm-screen,
    #local-model-action-screen,
    #local-search-results-screen {
        width: 82;
        max-width: 92%;
        height: auto;
        max-height: 82%;
        padding: 1 2;
        background: $tau-chrome-background;
        border: solid $tau-border;
    }

    #local-backend-picker-title,
    #local-backend-title,
    #local-configure-title,
    #local-confirm-title,
    #local-model-action-title,
    #local-search-results-title {
        height: auto;
        color: $tau-chrome-text;
        text-style: bold;
        margin-bottom: 1;
    }

    #local-backend-picker-help,
    #local-configure-screen Label,
    #local-confirm-message,
    #local-search-results-help {
        color: $tau-muted-text;
    }

    #local-backend-list,
    #local-backend-status,
    #local-backend-progress,
    #local-model-list,
    #local-action-menu,
    #local-choice-list,
    #local-search-results-list,
    #local-configure-screen Input,
    #local-configure-screen Select,
    #local-model-action-input {
        background: $tau-transcript-background;
        border: solid $tau-border;
        margin-top: 1;
    }

    #local-configure-screen Input.-invalid {
        border: solid $error;
    }

    #local-backend-list,
    #local-model-list,
    #local-action-menu,
    #local-choice-list,
    #local-search-results-list {
        height: auto;
        max-height: 16;
    }

    #local-configure-fields,
    #custom-provider-fields {
        height: auto;
    }

    #local-model-list,
    #local-action-menu {
        max-height: 10;
    }

    #local-model-list:focus,
    #local-action-menu:focus {
        border: solid $tau-accent;
    }

    #local-model-list.local-section-inactive > ListItem.-highlight,
    #local-action-menu.local-section-inactive > ListItem.-highlight,
    #local-model-list.local-section-inactive > ListItem.-highlight Label,
    #local-action-menu.local-section-inactive > ListItem.-highlight Label {
        background: $tau-transcript-background;
        color: $tau-chrome-text;
    }

    #local-backend-screen {
        max-height: 90%;
    }

    /* The lists' headings are their border titles, and the status and the
       progress line have no border, so the panel's parts stack without gaps
       and leave a short terminal room for the buttons. */
    #local-backend-screen #local-backend-status {
        border: none;
        padding: 0 1;
        overflow-y: auto;
    }

    #local-backend-screen #local-backend-progress {
        border: none;
        height: 1;
        padding: 0 1;
    }

    #local-backend-screen #local-backend-status,
    #local-backend-screen #local-backend-progress,
    #local-backend-screen #local-backend-progress-bar,
    #local-model-list,
    #local-action-menu,
    #local-backend-screen #local-backend-footer {
        margin-top: 0;
    }

    #local-model-list,
    #local-action-menu {
        border-title-color: $tau-chrome-text;
        border-title-style: bold;
    }

    #local-backend-progress-bar {
        width: 100%;
        margin-top: 1;
    }

    #local-backend-progress-bar Bar {
        width: 1fr;
    }

    #local-backend-progress-bar Bar > .bar--bar,
    #local-backend-progress-bar Bar > .bar--complete,
    #local-backend-progress-bar Bar > .bar--indeterminate {
        color: $tau-accent;
        background: $tau-border;
    }

    #local-backend-footer,
    #local-configure-footer {
        height: 1;
        margin-top: 1;
        color: $tau-muted-text;
    }

    #local-backend-progress {
        min-height: 1;
        color: $tau-muted-text;
    }

    #project-trust-dialog {
        width: 76;
        max-width: 92%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $tau-chrome-background;
        color: $tau-chrome-text;
        border: solid $tau-border;
    }

    #project-trust-title {
        color: $tau-chrome-text;
    }

    #project-trust-path-label,
    #project-trust-summary-label,
    #project-trust-boundary,
    #project-trust-help {
        color: $tau-muted-text;
    }

    #project-trust-list {
        background: $tau-transcript-background;
        color: $tau-screen-text;
        border: solid $tau-border;
    }

    #project-trust-list ListItem.-highlight,
    #project-trust-list ListItem.-highlight Label {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }

    #command-output {
        width: 76;
        max-width: 90%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $tau-chrome-background;
        color: $tau-chrome-text;
        border: solid $tau-border;
    }

    #command-output-title {
        height: 1;
        color: $tau-chrome-text;
        text-style: bold;
        margin-bottom: 1;
    }

    #command-output-scroll {
        height: auto;
        max-height: 18;
        background: $tau-transcript-background;
        border: solid $tau-border;
    }

    #command-output-body {
        color: $tau-screen-text;
        padding: 1;
    }

    #command-output-help {
        height: 1;
        margin-top: 1;
        color: $tau-muted-text;
    }

    LoginProviderPickerScreen,
    ThemePickerScreen,
    ExtensionsScreen,
    ModelsScreen {
        align: center middle;
    }

    #login-provider-picker,
    #theme-picker,
    #extensions-screen {
        width: 76;
        max-width: 90%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $tau-chrome-background;
        color: $tau-chrome-text;
        border: solid $tau-border;
    }

    #login-provider-title,
    #theme-picker-title,
    #extensions-title,
    #models-title {
        height: 1;
        color: $tau-chrome-text;
        text-style: bold;
        margin-bottom: 1;
    }

    #login-provider-list,
    #theme-picker-list,
    #extensions-list,
    #models-list {
        height: auto;
        max-height: 12;
        background: $tau-transcript-background;
        color: $tau-screen-text;
        border: solid $tau-border;
    }

    #extensions-list .extension-line {
        height: auto;
    }

    #extensions-list .extension-line Label {
        width: auto;
    }

    #login-provider-list ListItem Label,
    #theme-picker-list ListItem Label,
    #extensions-list ListItem Label,
    #models-list {
        color: $tau-screen-text;
    }

    #login-provider-list ListItem.-highlight Label,
    #theme-picker-list ListItem.-highlight Label,
    #extensions-list ListItem.-highlight Label {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }

    #models-list {
        background: $tau-transcript-background;
    }

    #models-list > .tree--cursor {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
        text-style: none;
    }

    #models-list > .tree--guides,
    #models-list > .tree--guides-hover,
    #models-list > .tree--guides-selected {
        color: $tau-border;
    }

    #login-provider-search,
    #models-search {
        height: 3;
        margin-bottom: 1;
        background: $tau-prompt-background;
        color: $tau-prompt-text;
        border: solid $tau-prompt-border;
    }

    #login-provider-help,
    #extensions-help {
        height: 1;
        margin-top: 1;
        color: $tau-muted-text;
    }

    #models-dialog {
        width: 110;
        max-width: 94%;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: $tau-chrome-background;
        color: $tau-chrome-text;
        border: solid $tau-border;
    }

    #models-body {
        layout: horizontal;
        height: auto;
    }

    #models-dialog.-stacked #models-body {
        layout: vertical;
    }

    #models-dialog.-stacked #models-search {
        margin-bottom: 0;
    }

    #models-list {
        width: 1fr;
        max-height: 14;
    }

    #models-detail {
        width: 44;
        height: auto;
        max-height: 12;
        padding: 0 0 0 2;
        scrollbar-size-vertical: 1;
    }

    #models-dialog.-stacked #models-list,
    #models-dialog.-stacked #models-detail {
        width: 100%;
    }

    #models-dialog.-stacked #models-detail {
        padding: 0 1;
    }

    #models-detail Static {
        height: auto;
    }

    #models-detail-name {
        text-style: bold;
    }

    #models-detail-provider,
    #models-thinking-label {
        color: $tau-muted-text;
    }

    #models-detail #models-star {
        width: auto;
        margin-top: 1;
    }

    #models-thinking-line {
        height: 1;
    }

    #models-thinking-line Static {
        width: auto;
    }

    #models-detail .models-control.-dimmed {
        color: $tau-muted-text;
    }

    #models-detail .models-control.-selected {
        background: $tau-highlight-background;
        color: $tau-highlight-text;
    }

    #models-detail #models-detail-facts {
        margin-top: 1;
    }

    #models-help {
        height: auto;
        margin-top: 1;
        color: $tau-muted-text;
    }

    CustomProviderLoginScreen,
    LoginScreen,
    OAuthLoginScreen {
        align: center middle;
    }

    #login-screen {
        width: 72;
        max-width: 92%;
        height: auto;
        /* A wrapped authorization URL makes this dialog taller than a short
           terminal. Cap it at the screen and scroll instead of overflowing:
           overflowing centers the excess, which pushes the paste field and
           the footer off the bottom and the title off the top. */
        max-height: 100%;
        overflow-y: auto;
        padding: 1 2;
        background: $tau-chrome-background;
        border: solid $tau-border;
    }

    #login-title {
        height: 1;
        color: $tau-chrome-text;
        text-style: bold;
        margin-bottom: 1;
    }

    #login-help,
    #custom-provider-help {
        height: 1;
        color: $tau-muted-text;
        margin-bottom: 1;
    }

    #login-api-key,
    #login-oauth-code {
        background: $tau-prompt-background;
        color: $tau-prompt-text;
        border: solid $tau-prompt-border;
        margin-bottom: 1;
    }

    .custom-provider-row {
        height: 3;
    }

    .custom-provider-label {
        width: 13;
        padding-top: 1;
        color: $tau-chrome-text;
    }

    .custom-provider-row Input,
    #custom-provider-default-model {
        width: 1fr;
        background: $tau-prompt-background;
        color: $tau-prompt-text;
        border: solid $tau-prompt-border;
    }

    .custom-provider-row Input.-invalid,
    #custom-provider-default-model.-invalid {
        border: solid $error;
    }

    #custom-provider-default-model {
        height: 3;
        /* With its two-character "‹ " marker, the model's name lines up
           with the text typed above and below it. */
        padding: 0 1;
    }

    #custom-provider-default-model:focus {
        border: solid $tau-accent;
    }

    #custom-provider-default-model.-empty {
        color: $tau-muted-text;
    }

    .custom-provider-note {
        height: 1;
        margin-left: 13;
        color: $tau-muted-text;
    }

    #custom-provider-problem {
        color: $error;
    }

    #login-oauth-url {
        /* Authorization URLs run ~470 chars (Anthropic); clipping them means a
           user copying the URL out of the TUI loses the trailing query
           parameters and the provider rejects the request. Keep every line. */
        min-height: 1;
        height: auto;
        color: $tau-chrome-text;
        margin-bottom: 1;
    }

    #login-footer {
        height: 1;
        color: $tau-muted-text;
    }
    """
        + PROVIDERS_CSS
    )
    BINDINGS: ClassVar[list[BindingEntry]] = []

    def __init__(
        self,
        session: SessionClient | object,
        *,
        session_state: SessionState | None = None,
        tui_settings: TuiSettings | None = None,
        startup_message: str | None = None,
        startup_notice: str | None = None,
        startup_update_notice: str | None = None,
        deferred_update_notice: Callable[[], str | None] | None = None,
        startup_alerts: Sequence[str] = (),
        startup_notices: Sequence[str] = (),
        initial_prompt: str | None = None,
    ) -> None:
        self.tui_settings = tui_settings or TuiSettings()
        self.startup_message = startup_message
        self._deferred_update_notice = deferred_update_notice
        legacy_notices = (startup_notice,) if startup_notice else ()
        self.startup_notices = tuple((*startup_notices, *legacy_notices))
        self.initial_prompt = initial_prompt
        # This override is deliberately separate from durable settings. It is
        # reset with every app instance and never participates in tui.json.
        self._sidebar_visibility_override: bool | None = None
        super().__init__()
        install_terminal_background_filter(self)
        install_modal_backdrop()
        self._register_tau_textual_themes()
        # Assign the resolved theme's name: it is always registered, while the
        # raw settings value may name a custom theme that failed to load. The
        # guard keeps the watcher from persisting the fallback over the user's
        # configured theme.
        self._applying_settings_theme = True
        self.theme = self.tui_settings.resolved_theme.name
        self._applying_settings_theme = False
        self._bindings = BindingsMap(_app_bindings(self.tui_settings.keybindings))
        # The session is reached through a client, and read through the copy
        # of its state that the client keeps current. A session passed as it
        # is gets a client in this process.
        client = local_session_client(session)
        self.client: SessionClient = client
        if session_state is None:
            # Only a client in the session's process can open a state that
            # reads the session; any other is given one its events feed.
            open_state = getattr(client, "open_state", None)
            if open_state is None:
                raise TypeError("A client of a session elsewhere needs its `session_state`.")
            session_state = open_state()
        self.session_state: SessionState = session_state
        self.state = TuiState(skills=self.session_state.skills, cwd=self.session_state.cwd)
        if startup_update_notice is not None:
            self.state.add_item("status", startup_update_notice, highlight="update")
        for alert in startup_alerts:
            self.state.add_item("status", alert, highlight="alert")
        for notice in self.startup_notices:
            self.state.add_item("status", notice)
        if self.tui_settings.theme != self.tui_settings.resolved_theme.name:
            self.state.add_item(
                "status",
                f"Theme '{self.tui_settings.theme}' was not found; "
                f"using {self.tui_settings.resolved_theme.name}.",
            )
        self._prompt_history: tuple[str, ...] = ()
        self._prompt_history_return_value: str | None = None
        self._load_session_messages_from_session()
        self.adapter = TuiEventAdapter(self.state)
        # Component seam: host-owned tracking of extension
        # widgets so a reload/rebind can force-clear them and a crash can
        # quarantine them. Must exist before _connect_extension_runtime, which
        # clears them on every bind.
        # `_extension_slot_widgets` holds the *intended* widget per key (the swap
        # target, set synchronously); `_extension_slot_mounted` tracks what is
        # actually mounted. A deferred remove() must fully drain before the next
        # mount of the same-id widget, so slot/main-view swaps run on a serialized
        # async continuation (see `_reconcile_slot`/`_reconcile_main_view`).
        self._extension_slot_widgets: dict[str, Widget] = {}
        self._extension_slot_mounted: dict[str, Widget] = {}
        self._extension_slot_slot_ids: dict[str, str] = {}
        self._extension_slot_locks: dict[str, asyncio.Lock] = {}
        self._extension_key_interceptors: list[KeyInterceptor] = []
        # What the loop's `ui.set_status` and `ui.set_title` last asked for.
        self._extension_statuses: dict[str, str] = {}
        self._extension_title: str | None = None
        self._extension_sidebar_contributions: dict[tuple[str, str], _SidebarContribution] = {}
        self._extension_sidebar_widgets: dict[tuple[str, str], Widget] = {}
        self._extension_sidebar_mounted: dict[tuple[str, str], Widget] = {}
        self._extension_sidebar_lock = asyncio.Lock()
        self._extension_sidebar_theme: TuiTheme | None = None
        self._extension_main_view: _MainViewHandle | None = None
        self._extension_main_view_mounted: Widget | None = None
        self._extension_main_view_lock = asyncio.Lock()
        self._extension_swap_tasks: set[asyncio.Task[None]] = set()
        self._extension_component_failures_reported: set[str] = set()
        self._connect_extension_runtime(self.client.frontend_host)
        self._prompt_worker: Worker[None] | None = None
        # The run that owns the session, from its submit call until its worker
        # finishes or is interrupted. The session accepts queued messages only
        # while its agent runs, which is a shorter span: not before the first
        # event, not while the run compacts or fails over, and not while it
        # settles. Prompts submitted in those gaps are held here, in order,
        # until the session can queue them or the run finishes. Starting them
        # at once would abandon or overlap the live run, and waiting for it in
        # the key handler would stop input.
        self._active_prompt_run_id: int | None = None
        # The run whose worker is inside `session.prompt`. Cancelling a worker
        # there does not end the run at once: the session still stops its
        # agent, saves what the run produced and runs settle hooks, all in
        # that worker. A worker cancelled anywhere else has nothing to undo.
        self._session_prompt_run_id: int | None = None
        # The run an interrupt cancelled inside the session, and its worker,
        # until that worker is done. The run keeps the session meanwhile, so a
        # prompt sent after the interrupt is held and cannot start a run on a
        # session that is still finishing the old one.
        self._interrupted_run_id: int | None = None
        self._held_prompts: deque[_HeldPrompt] = deque()
        # The held prompt being offered to the session right now. It is out of
        # the deque so nothing else can take it, and still counts as held so
        # later submissions line up behind it.
        self._queueing_prompt: _HeldPrompt | None = None
        self._compaction_worker: Worker[None] | None = None
        self._compacting = False
        self._suspended_while_working = False
        self._compaction_run_id = 0
        self._prompt_run_id = 0
        self._optimistic_user_messages: list[tuple[int, str]] = []
        self._completion_state = CompletionState()
        # The answer the prompt prefix's completer last gave, while its list is
        # open: typing filters it at once and asks the completer again.
        self._prefix_completion: _PrefixCompletion | None = None
        # The workspace's files, for completion. Made on first use, and again
        # if the session comes to act on another workspace.
        self._file_index: WorkspaceFileIndex | None = None
        # The branch checked out in the workspace, for the session chrome.
        self._git_branch_watch: WorkspaceGitBranch | None = None
        # Whether the prompt's completion came up empty while the index was
        # still looking, so that what it finds should open the list.
        self._completion_awaits_files = False
        # Prompt-row and main-pane regions the completion list was placed for.
        self._completion_anchor: tuple[Region, Region] | None = None
        self._activity_frame = 0
        self._activity_timer: Timer | None = None
        self._last_tool_timer_refresh_at = 0.0
        self._last_activity_indicator_key: tuple[object, ...] | None = None
        self._last_thinking_notice: bool | None = None
        self._last_queue_render_key: tuple[object, ...] | None = None
        self._terminal_title = TerminalTitleController(writer=self._write_terminal_sequence)
        self._terminal_notification = TerminalNotificationController(
            self.tui_settings.turn_notification, writer=self._write_terminal_sequence
        )
        self._app_has_focus = True
        self._active_notification_keys: set[tuple[str, str]] = set()
        self._supports_pyperclip: bool | None = None
        self._terminal_session_title: str | None = None
        self._sync_session_title()

    async def prompt_project_trust(self, request: ProjectTrustRequest) -> TrustChoice | None:
        """Resolve a trust request through the active Textual modal stack."""
        return await self.push_screen_wait(ProjectTrustScreen(request))

    def _sync_session_title(self) -> None:
        """Reflect the active session name in the terminal tab title."""
        self._terminal_session_title = self.session_state.session_title
        self._sync_terminal_title()

    def _is_working(self) -> bool:
        """Return whether the app should show working affordances (agent turn or compaction)."""
        return self.state.running or self._compacting

    def _write_terminal_sequence(self, sequence: str) -> None:
        """Send a title or attention sequence to the terminal in order with frames.

        Textual writes each frame from a background thread, in chunks. A
        sequence written straight to stdout could land between two chunks, in
        the middle of one of Textual's escape sequences. The terminal then
        abandons that sequence and prints its tail, with the row text after it,
        wherever the cursor stood, and it stays there until a full repaint.
        Queueing through the driver keeps them apart. Before the app starts,
        nothing else is drawing, so stdout is safe.
        """
        driver = self._driver
        if driver is not None:
            driver.write(sequence)
            return
        stream = sys.__stdout__
        if stream is None:
            raise OSError("no terminal to write to")
        stream.write(sequence)
        stream.flush()

    def _sync_terminal_title(self) -> None:
        """Reflect the active session name and running state in the terminal tab title."""
        # Spinner ticks call this several times per second; the session title
        # is re-read only by `_sync_session_title`, which hits the index.
        self._terminal_title.update(
            self._extension_title or self._terminal_session_title,
            running=self._is_working(),
            frame=self._activity_frame,
        )

    def _sync_text_selection_state(self) -> None:
        """Disable native text selection while the transcript is mutating."""
        type(self).ALLOW_SELECT = not self.state.running
        if self.state.running and self.screen_stack:
            with suppress(Exception):
                self.screen.clear_selection()

    def copy_to_clipboard(self, text: str) -> None:
        """Copy text using pyperclip when available, then Textual's fallback."""
        if self._supports_pyperclip is None:
            try:
                import pyperclip  # type: ignore[import-untyped]
            except ImportError:
                self._supports_pyperclip = False
            else:
                self._supports_pyperclip = True
        if self._supports_pyperclip:
            import pyperclip

            with suppress(Exception):
                pyperclip.copy(text)
        super().copy_to_clipboard(text)

    def _register_tau_textual_themes(self) -> None:
        """Register Tau themes with Textual's theme system.

        Textual exposes its own theme menu and command palette entries. Registering
        Tau's built-in themes there makes those controls update the same theme as
        `/theme` instead of changing only Textual's chrome.
        """
        self._registered_themes.clear()
        for theme_name in available_tui_theme_names():
            self.register_theme(_textual_theme_for_tau_theme(theme_name))

    async def _reload_session_themes(self) -> None:
        """Rebind custom themes to the active session's accepted trust snapshot."""
        try:
            custom_themes, diagnostics = parse_custom_tui_themes(
                await self.client.read_theme_files()
            )
        except (OSError, RuntimeError) as exc:
            # Theme discovery must fail closed after a trust/cwd transition:
            # never retain themes from the previous project snapshot.
            custom_themes = {}
            diagnostics = []
            self._notify(f"Could not reload custom themes: {exc}", severity="error")

        set_custom_tui_themes(custom_themes)
        self._register_tau_textual_themes()
        resolved_theme = self.tui_settings.resolved_theme.name
        self._applying_settings_theme = True
        try:
            if self.theme == resolved_theme:
                # Re-apply CSS when a same-named custom theme changed in place.
                self._watch_theme(resolved_theme)
            else:
                self.theme = resolved_theme
        finally:
            self._applying_settings_theme = False
        for diagnostic in diagnostics:
            severity: Literal["information", "warning", "error"] = (
                "error"
                if diagnostic.severity == "error"
                else "warning"
                if diagnostic.severity == "warning"
                else "information"
            )
            self._notify(diagnostic.format(), severity=severity)

    def _refresh_truecolor_filter(self, theme: TerminalTheme) -> None:
        # Textual rebuilds its ANSI filter on a theme change; keep ours in place.
        super()._refresh_truecolor_filter(theme)
        install_terminal_background_filter(self)

    def _watch_theme(self, theme_name: str) -> None:
        """Keep Textual theme changes synchronized with Tau's durable TUI theme."""
        super()._watch_theme(theme_name)
        if theme_name not in available_tui_theme_names():
            return
        if getattr(self, "_applying_settings_theme", False):
            return
        tau_theme: TuiThemeName = theme_name
        if self.tui_settings.theme == tau_theme:
            return
        self._replace_tui_settings(theme=tau_theme)
        save_tui_settings(self.tui_settings)

    def get_theme_variable_defaults(self) -> dict[str, str]:
        """Return Tau-specific CSS variables for the selected TUI theme."""
        variables = super().get_theme_variable_defaults()
        return {**variables, **_theme_css_variables(self.tui_settings.resolved_theme)}

    def compose(self) -> ComposeResult:
        """Compose the TUI widgets."""
        with Horizontal(id="workspace"):
            yield SessionSidebar(id="sidebar")
            with Vertical(id="main-pane"):
                yield TranscriptView(
                    id="transcript",
                    min_width=1,
                    wrap=True,
                    highlight=True,
                    markup=False,
                )
                # Component seam: host-managed mount points for
                # extension widgets. Empty until an extension mounts into them.
                yield Container(id="main-slot")
                yield Container(id="above-prompt-slot")
                yield Static("", id="queued-messages")
                yield Static("", id="thinking-notice")
                with Horizontal(id="prompt-row"):
                    yield Static(BRANDING.mark, id="prompt-prefix")
                    yield PromptInput(
                        placeholder=(
                            f"Ask {BRANDING.product_name}…  Enter submits, "
                            f"{_key_hint(self.tui_settings.keybindings.insert_newline)} "
                            "inserts a newline"
                        ),
                        id="prompt",
                        tui_keybindings=self.tui_settings.keybindings,
                    )
                yield CompactSessionInfo(id="compact-session-info")
                yield Static("", id="autocomplete")
                yield Container(id="below-prompt-slot")

    async def on_mount(self) -> None:
        """Focus the prompt when the app starts."""
        prompt = self.query_one(PromptInput)
        prompt.shell_mode_style = self.tui_settings.resolved_theme.role_styles["tool"].border
        self._sync_prompt_shell_mode(prompt.text)
        prompt.focus()
        self.app_resume_signal.subscribe(self, self._on_resumed_from_suspend)
        self.screen.screen_layout_refresh_signal.subscribe(self, self._on_screen_layout)
        self._update_responsive_layout(self.size.width, self.size.height)
        self._apply_sidebar_position()
        self._refresh()
        self._sync_text_selection_state()
        self._refresh_completions()
        files = self._completion_files()
        if isinstance(files, WorkspaceFileIndex):
            # Walk the workspace now, so the first `@` finds its files ready.
            files.refresh()
        if self.startup_message:
            self._notify(self.startup_message, severity="warning")
        if self._deferred_update_notice is not None:
            self.run_worker(self._show_deferred_update_notice(), group="update-check")
        if self.client.frontend_host is None:
            # The session's extensions run out of reach. Its questions and
            # what it shows still come here, as calls that carry only data.
            await self.client.attach_frontend(_TuiExtensionUiBridge(self))
        # UI is live and the bridge is installed (__init__, or just above) —
        # release the deferred session_start so handlers can notify / open
        # dialogs.
        await self.client.emit_pending_session_start()
        if self.initial_prompt and self.initial_prompt.strip():
            await self._submit_prompt(self.initial_prompt.strip())
        else:
            # Freeze import-time objects; an initial prompt collects when it settles.
            self.call_after_refresh(_collect_garbage_while_idle)

    async def _show_deferred_update_notice(self) -> None:
        """Run a due PyPI update check off the event loop and show any notice."""
        check = self._deferred_update_notice
        self._deferred_update_notice = None
        if check is None:
            return
        message = await _run_in_daemon_thread(check)
        if message is None or not self.screen_stack:
            return
        if self._is_working():
            # Appending a transcript row would cut into the streaming reply.
            self._notify(message)
            return
        self.state.add_item("status", message, highlight="update")
        try:
            transcript = self.query_one("#transcript", TranscriptView)
        except NoMatches:
            return
        await transcript.append_item(
            self.state.items[-1],
            theme=self.tui_settings.resolved_theme,
            show_tool_results=self.state.show_tool_results,
        )

    async def on_event(self, event: events.Event) -> None:
        """Consult extension key interceptors before Textual's dispatch.

        Ports Pi's ``onTerminalInput``: a registered interceptor sees a key at
        the earliest point in key processing — before tau's app-level priority
        bindings (``down``/``up``/``tab`` in ``_app_bindings``)
        and before the focused widget. Textual's ``App.on_event`` runs
        ``_check_bindings(key, priority=True)`` ahead of forwarding a key to the
        focused widget, so a focused extension widget would otherwise never
        receive those keys; this pre-dispatch hook is the only place an
        extension can own them.

        Interceptors are consulted only on the main screen (never while a modal
        dialog/picker sits on the screen stack) and only when at least one is
        registered, so the default path is untouched. Interceptors therefore
        see EVERY main-screen key regardless of focus and must self-gate.

        The hard interrupt/exit keys in
        :data:`RESERVED_EXTENSION_INTERCEPTOR_KEYS` are skipped entirely, so
        they always reach normal dispatch even behind a misbehaving interceptor.
        """
        if (
            isinstance(event, events.Key)
            and not event.is_forwarded
            and event.key not in RESERVED_EXTENSION_INTERCEPTOR_KEYS
            and self._extension_key_interceptors
            and len(self.screen_stack) <= 1
            and self._run_extension_key_interceptors(event, self._current_prompt_text())
        ):
            event.stop()
            event.prevent_default()
            return
        await super().on_event(event)

    def on_unmount(self) -> None:
        """Stop activity animations and drop extension widgets on teardown."""
        if self._activity_timer is not None:
            self._activity_timer.stop()
            self._activity_timer = None
        self._terminal_title.restore()
        self._clear_extension_components()
        if self._file_index is not None:
            self._file_index.close()
            self._file_index = None
        if self._git_branch_watch is not None:
            self._git_branch_watch.close()
            self._git_branch_watch = None
        gc.unfreeze()

    def on_app_blur(self) -> None:
        """Remember that terminal attention should be requested when the run settles."""
        self._app_has_focus = False

    def on_app_focus(self) -> None:
        """Suppress turn notifications while the Tau terminal surface is active."""
        self._app_has_focus = True

    def on_paste(self, event: events.Paste) -> None:
        """Route pastes that arrive while no widget holds keyboard focus.

        Textual clears widget focus whenever the terminal reports lost focus
        (``CSI ? 1004 h``), and pastes are dropped when nothing is focused. OS
        drag-and-drop from sources that never hand focus back to the terminal --
        notably the macOS Dock -- delivers the dropped paths in exactly that
        state, so the paste bubbles up here instead of reaching the prompt.
        Clipboard pastes always require terminal focus, so this only reroutes
        drops that would otherwise be silently discarded.
        """
        if self.focused is not None:
            return
        try:
            prompt = self.screen.query_one("#prompt", PromptInput)
        except NoMatches:
            # A modal screen owns the input; leave its own handling alone.
            return
        event.stop()
        prompt.insert_pasted_text(event.text)

    def on_resize(self, event: Resize) -> None:
        """Update responsive chrome when the terminal changes size."""
        self._update_responsive_layout(event.size.width, event.size.height)

    @on(SidebarFileItem.OpenRequested)
    async def on_sidebar_file_open_requested(self, event: SidebarFileItem.OpenRequested) -> None:
        """Open a sidebar resource file in the main-area editor."""
        event.stop()
        item = event.item
        current = self._extension_main_view
        if (
            current is not None
            and isinstance(current.widget, SidebarFileEditor)
            and current.widget.is_dirty
        ):
            message = "Save or close the current file before opening another."
            self._notify(message, severity="warning")
            current.widget.query_one("#sidebar-file-editor-status", Static).update(message)
            current.widget.query_one("#sidebar-file-editor-input", TextArea).focus()
            return
        try:
            content = await self.client.read_resource_file(str(item.path))
            source = content.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self._notify(f"Could not read {item.path}: {exc}", severity="error")
            return
        self._open_extension_main_view(
            lambda handle, theme: SidebarFileEditor(
                handle=handle,
                path=item.path,
                label=item.file_label,
                kind=item.kind,
                source=source,
                content=content,
            )
        )

    def on_click(self, event: events.Click) -> None:
        """Return keyboard focus to the prompt after clicks in the main TUI."""
        if event.button != 1:
            return
        if self._extension_main_view is not None:
            # An extension main view (e.g. a subagent conversation viewer) owns
            # the main area and its keyboard; yanking focus back to the prompt
            # would silently reroute every key — esc, toggles, typed text — to
            # the main chat. Clicking the prompt itself still focuses it via
            # Textual's native mouse-down focus.
            return
        with suppress(NoMatches):
            self.screen.query_one("#prompt", PromptInput).focus()

    @on(events.TextSelected)
    async def on_text_selected(self) -> None:
        """Optionally copy selected text automatically."""
        active_screen = self.screen
        if not (
            self.tui_settings.auto_copy_selection
            or getattr(active_screen, "auto_copy_selection", False)
        ):
            return
        selection = active_screen.get_selected_text()
        if selection:
            self.copy_to_clipboard(selection)
            self._notify("Copied selection to clipboard.")

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Update prompt autocomplete when the prompt text changes."""
        if event.text_area.id != "prompt":
            return
        prompt = self.query_one("#prompt", PromptInput)
        prompt.sync_pending_paste()
        # Read text and cursor from the widget so both come from one snapshot.
        text = prompt.text
        self._sync_prompt_shell_mode(text)
        self._completion_state = self._build_completion_state(text, cursor=prompt.cursor_position)
        self._completion_awaits_files = (
            not self._completion_state.items
            and self._file_index is not None
            and self._file_index.busy
        )
        self._follow_prefix_completion(text, prompt.cursor_position)
        self._refresh_completions()

    def _on_completion_files_changed(self) -> None:
        """Rebuild the prompt's completion from what the file index now knows."""
        if not (self._completion_state.items or self._completion_awaits_files):
            return
        try:
            prompt = self.query_one("#prompt", PromptInput)
        except NoMatches:
            return
        selected = self._completion_state.selected
        state = self._build_completion_state(prompt.text, cursor=prompt.cursor_position)
        if state.items == self._completion_state.items:
            return
        if selected is not None and selected in state.items:
            # Keep the highlight on the entry the user had reached.
            state = replace(
                state,
                selected_index=state.items.index(selected),
                chosen=self._completion_state.chosen,
            )
        self._completion_state = state
        self._completion_awaits_files = False
        self._refresh_completions()

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        """Close prompt autocomplete when the caret leaves the completed token."""
        if event.text_area.id != "prompt":
            return
        # Edits post SelectionChanged before Changed; check after Changed has rebuilt.
        self.call_later(self._close_completions_if_caret_left_token)

    def _close_completions_if_caret_left_token(self) -> None:
        prompt = self.query_one("#prompt", PromptInput)
        cursor = prompt.cursor_position
        state = self._completion_state
        selected = state.selected
        if state.hint is not None or (
            _is_command_argument_text(prompt.text)
            and (selected is None or selected.kind is CompletionKind.ARGUMENT)
        ):
            # A command's arguments complete by the word the caret is in and
            # the text before the caret, so follow the caret both ways.
            rebuilt = self._build_completion_state(prompt.text, cursor=cursor)
            if (rebuilt.items, rebuilt.hint, rebuilt.typed) != (
                state.items,
                state.hint,
                state.typed,
            ):
                self._completion_state = rebuilt
                self._refresh_completions()
            return
        if not state.items:
            return
        item = state.items[0]
        # An empty word (`/theme ` with the caret after the space) still counts.
        if item.start <= cursor <= item.end:
            return
        self._prefix_completion = None
        self._completion_state = CompletionState()
        self._refresh_completions()

    async def action_submit_prompt(self) -> None:
        """Accept a changing non-file completion, or submit the current prompt text."""
        selected = self._completion_state.selected
        if selected is not None and self._completion_state.enter_accepts:
            prompt = self.query_one("#prompt", PromptInput)
            text_before_completion = prompt.text
            typed = text_before_completion[selected.start : selected.end]
            # `/keepalive ON` is already a value; only its case differs.
            if not (
                selected.kind is CompletionKind.ARGUMENT
                and typed.casefold() == selected.replacement.casefold()
            ):
                self.action_accept_completion()
                if prompt.text != text_before_completion:
                    return
        await self._submit_prompt_from_editor()

    async def _submit_prompt_from_editor(self) -> None:
        """Send the prompt, steering a running agent; `/queue` sends it later."""
        prompt = self.query_one("#prompt", PromptInput)
        raw_text = prompt.text_for_submission()

        text = raw_text.strip()
        if not text:
            prompt.text = ""
            prompt._clear_pending_paste()
            self._prefix_completion = None
            self._completion_state = CompletionState()
            self._refresh_completions()
            return

        if self._is_compaction_active():
            if text.startswith("/compact"):
                self._notify("A compaction is already running.", severity="warning")
            else:
                prompt.text = raw_text
                prompt.move_cursor(_text_end_location(raw_text))
                self._notify(
                    "Compaction is still running. You can keep editing, but wait to submit.",
                    severity="warning",
                )
            return

        prefixes = self.session_state.prompt_prefixes
        prefixed = parse_prompt_prefix(text, prefixes)
        if prefixed is not None and self._is_working():
            declared = next(prefix for prefix in prefixes if prefix.prefix == prefixed.prefix)
            if not declared.runs_during_run:
                # Kept in the prompt, to be sent once the agent is idle.
                self._notify(
                    f"A prompt starting with {prefixed.prefix} runs when the agent is idle.",
                    severity="warning",
                )
                return
        if prefixed is not None and self._prefix_run_going(prefixed.prefix):
            # Kept in the prompt: a new one would cancel the one running,
            # which then adds nothing to the session.
            self._notify(
                f"A {prefixed.prefix} prompt is still running; send this once it ends.",
                severity="warning",
            )
            return

        prompt.text = ""
        prompt._clear_pending_paste()
        self._prefix_completion = None
        self._completion_state = CompletionState()
        self._refresh_completions()

        if prefixed is not None:
            if prefixed.prefix == TERMINAL_COMMAND_PREFIX.prefix:
                self.run_worker(
                    self._run_terminal_command(
                        prefixed.text,
                        add_to_context=not prefixed.private,
                    ),
                    group=_TERMINAL_COMMAND_GROUP,
                    exclusive=True,
                )
            else:
                self.run_worker(
                    self._run_prompt_prefix(prefixed), group=_PROMPT_PREFIX_GROUP, exclusive=True
                )
            return

        command = await self.client.handle_command(text)
        # Steering joins the run at its next turn; `/queue <prompt>` holds the
        # prompt until the agent would otherwise stop.
        streaming_behavior: Literal["steer", "follow_up"] = "steer"
        if command.follow_up_prompt is not None:
            streaming_behavior = "follow_up"
        elif command.handled:
            if command.model_picker_requested:
                self._open_models_dialog()
                return
            if command.clear_requested:
                self.state.clear()
            if command.reload_requested:
                try:
                    summary = await self.client.reload()
                except ValueError as exc:
                    command = replace(command, message=f"Could not reload: {exc}")
                else:
                    await self._reload_session_themes()
                    command = replace(
                        command,
                        message=with_reload_summary(
                            command.message, format_reload_summary(summary)
                        ),
                    )
            if command.new_session_requested:
                await self._new_session()
            if command.compact_summary is not None:
                if self._is_compaction_active():
                    self._notify("A compaction is already running.", severity="warning")
                elif self._is_agent_or_queue_active():
                    prompt.text = raw_text
                    prompt.move_cursor(_text_end_location(raw_text))
                    self._notify(
                        "Wait for the current agent turn and queued messages to finish "
                        "before compacting.",
                        severity="warning",
                    )
                    return
                else:
                    self._compaction_worker = self.run_worker(
                        self._run_compaction(command.compact_summary),
                        exclusive=False,
                    )
            if command.export_requested:
                try:
                    exported_path = await self.client.export(
                        command.export_destination,
                        format=command.export_format,
                    )
                    self._append_command_message(
                        text,
                        f"Exported session to {exported_path}",
                    )
                except Exception as exc:  # noqa: BLE001 - surface command failures in the TUI
                    self._notify(f"Could not export session: {exc}", severity="error")
            if command.resume_session_id is not None:
                await self._resume_session(command.resume_session_id)
            if command.resume_picker_requested:
                self.action_open_session_picker()
            if command.prompts_picker_requested:
                self._open_prompt_template_picker()
            if command.tree_picker_requested:
                if self._is_agent_or_queue_active():
                    prompt.text = raw_text
                    prompt.move_cursor(_text_end_location(raw_text))
                    self._notify(TREE_RUNNING_MESSAGE, severity="warning")
                    return
                await self._open_tree_picker()
            if command.login_picker_requested:
                self._open_login_picker()
            if command.custom_provider_login_requested:
                self._open_custom_provider_login()
            if command.local_requested:
                self._open_local_backend_picker()
            if command.providers_requested:
                self._open_providers_screen()
            if command.sidebar_toggle_requested:
                self._toggle_sidebar_visibility()
            if command.login_provider is not None:
                self._open_login(command.login_provider, method=command.login_method)
            if command.logout_picker_requested:
                await self._open_logout_picker()
            if command.logout_provider is not None:
                await self._logout(command.logout_provider)
            if command.model_selection_model is not None:
                self.run_worker(
                    self._switch_model(
                        ModelChoice(
                            provider_name=command.model_selection_provider
                            or self.session_state.provider_name,
                            model=command.model_selection_model,
                        )
                    ),
                    exclusive=False,
                )
            if command.model_probe is not None:
                self.run_worker(
                    self._probe_model_window(text, command.model_probe), exclusive=False
                )
            if command.tools_picker_requested:
                self._open_tools_reference()
            if command.extensions_picker_requested:
                self._open_extensions_screen()
            if command.skills_picker_requested:
                self._open_skills_picker()
            if command.theme_picker_requested:
                self._open_theme_picker()
            if command.settings_requested:
                self._open_settings()
            if command.session_name is not None:
                try:
                    await self.client.set_session_name(command.session_name)
                except ValueError as exc:
                    self._notify(f"Could not rename session: {exc}", severity="error")
                    self._refresh()
                    return
                self._sync_session_title()
            if command.thinking_level is not None:
                await self._set_thinking_level(command.thinking_level)
            if command.theme is not None:
                self._set_tui_theme(command.theme)
            self.state.set_skills(self.session_state.skills)
            settings_row = command_row(text)
            if settings_row is not None:
                # A setting's command given no arguments: the list opens at
                # its row, showing the status the command reported, which
                # also stays in the transcript once the list closes.
                if command.message:
                    self._append_command_message(text, command.message)
                self._open_settings(start_row=settings_row, note=command.message)
            elif command.message:
                if _command_message_uses_notification(text, command.message):
                    self._notify(command.message)
                elif _command_message_uses_transcript(text):
                    self._append_command_message(
                        text,
                        command.message,
                        system_prompt_inspection=command.system_prompt_inspection,
                    )
                else:
                    self._show_command_message(text, command.message)
            self._refresh()
            if command.exit_requested:
                self.exit()
            return

        # As typed, so recalling `/queue …` from history queues it again.
        self._remember_prompt(text)
        if command.follow_up_prompt is not None:
            text = command.follow_up_prompt
        if (
            self._active_prompt_run_id is None
            and not self._has_held_prompts()
            and not self._is_session_running()
        ):
            await self._submit_prompt(text)
            return
        # A run owns the session, so this prompt joins it as a queued message
        # or follows it as the next run. Calling `session.prompt` here would
        # run a whole turn inside this key handler whenever the agent is not
        # running: between a run's agent runs, while it settles, or because
        # the agent stopped while the session's `input` hooks were awaited.
        self._hold_prompt(_HeldPrompt(text, streaming_behavior))
        await self._queue_held_prompts()

    def _is_session_running(self) -> bool:
        """Return whether the session's agent is running and can queue messages."""
        return self.session_state.is_running

    def _can_queue_with_session(self) -> bool:
        """Return whether a message queued now would be read by the running agent."""
        can_queue = self.session_state.can_queue_messages
        return self._is_session_running() if can_queue is None else bool(can_queue)

    def _has_held_prompts(self) -> bool:
        return bool(self._held_prompts) or self._queueing_prompt is not None

    def _waiting_prompt_texts(self) -> tuple[str, ...]:
        """Return the held prompts the user typed, oldest first."""
        offered = () if self._queueing_prompt is None else (self._queueing_prompt,)
        return tuple(
            held.text for held in (*offered, *self._held_prompts) if held.source == "interactive"
        )

    def _hold_prompt(self, held: _HeldPrompt) -> None:
        """Hold a message behind the ones already held, until it is delivered."""
        self._held_prompts.append(held)
        self._refresh_chrome_if_mounted()

    async def _queue_held_prompts(self) -> None:
        """Offer held prompts to the session, oldest first, while its agent runs."""
        if self._queueing_prompt is not None:
            # The offer in flight carries on with the rest when it returns.
            return
        while self._held_prompts and self._can_queue_with_session():
            held = self._held_prompts.popleft()
            self._queueing_prompt = held
            try:
                refused = await self._offer_held_prompt(held)
            finally:
                # An interrupt meanwhile has already dropped it.
                interrupted = self._queueing_prompt is not held
                if not interrupted:
                    self._queueing_prompt = None
            if interrupted:
                return
            if refused is not None:
                # The agent stopped first. The prompt keeps its place.
                self._held_prompts.appendleft(refused)
                break
        self._sync_queue_state()
        self._refresh_chrome_if_mounted()
        if self._held_prompts and self._active_prompt_run_id is None:
            # The run ended while an offer was in flight, so it could not
            # start the prompts that were left.
            self.call_later(self._start_next_held_prompt)

    async def _offer_held_prompt(self, held: _HeldPrompt) -> _HeldPrompt | None:
        """Queue one prompt with the running agent.

        Return None once nothing is left to deliver. If the session refused the
        prompt, return the entry to keep holding. It carries the text the
        session prepared, when the refusal came after the `input` hooks ran, so
        that the next delivery does not run them again.
        """
        try:
            if held.source == "extension":
                if self.session_state.can("queue_follow_up_message"):
                    await self.client.queue_follow_up_message(
                        held.text, custom_type=held.custom_type, details=held.details
                    )
                return None
            if held.prepared_text is None:
                result = await self.client.queue_prompt(
                    held.text, streaming_behavior=held.streaming_behavior
                )
            else:
                result = await self.client.queue_prompt(
                    held.prepared_text, streaming_behavior=held.streaming_behavior, prepared=True
                )
        except Exception as exc:  # noqa: BLE001 - surface queueing failures in the TUI
            self._notify(
                f"Could not queue {_quoted_prompt(held.text)}, so it was dropped: {exc}",
                severity="error",
            )
            return None
        if result.status != "refused":
            return None
        if result.prepared_text is None:
            return held
        return replace(held, prepared_text=result.prepared_text)

    async def _start_next_held_prompt(self) -> None:
        """Start the oldest held prompt once no run owns the session."""
        if (
            self._exit
            or self._active_prompt_run_id is not None
            or self._queueing_prompt is not None
            or not self._held_prompts
        ):
            return
        # Later held prompts stay held; the new run queues them when it starts.
        held = self._held_prompts.popleft()
        self._refresh_chrome_if_mounted()
        await self._submit_prompt(
            held.text,
            source=held.source,
            custom_type=held.custom_type,
            details=held.details,
            prepared_text=held.prepared_text,
        )

    def _release_prompt_run(self, run_id: int, *, start_held: bool) -> None:
        """Give up the session at the end of ``run_id``, if it still owns it."""
        if self._active_prompt_run_id != run_id:
            # An interrupt released the run and dropped the held prompts.
            return
        self._active_prompt_run_id = None
        if not start_held:
            # Nothing is left to deliver them. Say so, unless the app is
            # closing and nobody would read it.
            self._drop_held_prompts(announce=not self._exit)
        elif self._held_prompts:
            # Not from the run's own worker: a new run replaces that worker.
            self.call_later(self._start_next_held_prompt)

    def _drop_held_prompts(self, *, announce: bool = False) -> None:
        """Forget every held prompt, so none of them reaches the session."""
        dropped = [held.text for held in self._held_prompts if held.source == "interactive"]
        if self._queueing_prompt is not None and self._queueing_prompt.source == "interactive":
            dropped.insert(0, self._queueing_prompt.text)
        self._held_prompts.clear()
        self._queueing_prompt = None
        if announce and dropped:
            listed = ", ".join(_quoted_prompt(text) for text in dropped)
            self._notify(
                f"The run did not finish, so these waiting prompts were not sent: {listed}",
                severity="warning",
            )
        self._refresh_chrome_if_mounted()

    def _remember_prompt(self, text: str) -> None:
        """Remember a submitted user prompt for lightweight input recall."""
        if not text.strip():
            return
        self._prompt_history = (*self._prompt_history, text)
        self._prompt_history_return_value = None

    def _load_session_messages_from_session(self) -> None:
        """Load visible session messages and reseed prompt history from them."""
        self.state.load_messages(self.session_state.messages)
        typed = (
            typed_prompt_text(message.text)
            for message in self.session_state.messages
            if isinstance(message, UserMessage)
        )
        self._prompt_history = tuple(text for text in typed if text and text.strip())

    def _is_compaction_active(self) -> bool:
        """Return whether a manual compaction worker is still running."""
        worker = self._compaction_worker
        if worker is not None and not worker.is_finished and not worker.is_cancelled:
            return True
        return self._compacting

    def _is_agent_or_queue_active(self) -> bool:
        """Return whether compaction would race an active or queued agent turn."""
        self._sync_queue_state()
        worker = self._prompt_worker
        is_worker_active = worker is not None and not worker.is_finished and not worker.is_cancelled
        return (
            self.state.running
            or self._is_session_running()
            or is_worker_active
            # An interrupted run that is still cleaning up has no worker here.
            or self._active_prompt_run_id is not None
            or self.state.queued_message_count > 0
            or self._has_held_prompts()
        )

    async def _run_compaction(self, summary: str) -> None:
        """Run manual compaction without disabling prompt editing."""
        self._compaction_run_id += 1
        run_id = self._compaction_run_id
        self._compacting = True
        try:
            self.state.clear()
            self.state.add_item("status", "Compacting session…")
            self._refresh()
            compact_message = await self.client.compact(summary)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001 - surface command failures in the TUI
            self._notify(f"Error: {exc}", severity="error")
            return
        finally:
            # A cancelled run can tear down after a newer compaction started, so only
            # clear working state this run still owns.
            if self._compaction_run_id == run_id:
                self._compacting = False
                self._compaction_worker = None
                self._refresh_chrome_if_mounted()
        self.state.clear()
        self.state.set_skills(self.session_state.skills)
        self._load_session_messages_from_session()
        self._notify(compact_message)
        self._refresh()
        if not self._app_has_focus:
            self._terminal_notification.notify_turn_finished()

    async def _submit_prompt(
        self,
        text: str,
        *,
        source: Literal["interactive", "extension"] = "interactive",
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        prepared_text: str | None = None,
    ) -> None:
        """Add a prompt to the transcript and start the agent worker.

        ``text`` is what the user sent and what the transcript shows first.
        ``prepared_text``, when set, is what the session made of it before
        refusing to queue it, and is delivered in its place.
        """
        self._prompt_run_id += 1
        run_id = self._prompt_run_id
        # Take the session before any await: a submission arriving while this
        # one renders its optimistic row or waits for its first frame must be
        # held instead of replacing the exclusive worker, which would cancel
        # the prompt before it ever reaches the session.
        self._active_prompt_run_id = run_id
        try:
            # Custom messages are never rendered optimistically: the optimistic
            # dedupe matches on exact content equality with the post-expansion
            # event (see _consume_optimistic_user_event), and a mismatch would
            # double-render. They render once, from the confirmed user event,
            # which carries their custom_type/details.
            if custom_type is None and _should_optimistically_render_prompt(text):
                self._optimistic_user_messages.append((run_id, text))
                await self._append_optimistic_user_message(text)
            self._prompt_worker = self.run_worker(
                self._run_prompt_after_refresh(
                    text,
                    run_id,
                    source=source,
                    custom_type=custom_type,
                    details=details,
                    prepared_text=prepared_text,
                ),
                exclusive=True,
            )
        except BaseException:
            # The run never started, so its optimistic row has no confirming
            # event coming.
            self._release_prompt_run(run_id, start_held=False)
            self._clear_optimistic_user_messages(run_id=run_id)
            raise

    async def _run_prompt_after_refresh(
        self,
        text: str,
        run_id: int,
        *,
        source: Literal["interactive", "extension"],
        custom_type: str | None,
        details: dict[str, JSONValue] | None,
        prepared_text: str | None = None,
    ) -> None:
        """Start a prompt run once the optimistic prompt has been painted."""
        # Textual starts workers eagerly, so without this wait the session's
        # synchronous setup (input hooks, persistence) runs inside the submit
        # handler and delays the frame that shows the submitted prompt.
        # (`App.wait_for_refresh` cannot be used: it requires `App._task`,
        # which only `run_test` sets.)
        try:
            refreshed = asyncio.Event()
            if self.call_after_refresh(refreshed.set):
                await refreshed.wait()
        except asyncio.CancelledError:
            # The run never started, so its optimistic row has no confirming
            # event coming.
            self._release_prompt_run(run_id, start_held=False)
            self._clear_optimistic_user_messages(run_id=run_id)
            raise
        await self._run_prompt(
            text,
            run_id,
            source=source,
            custom_type=custom_type,
            details=details,
            prepared_text=prepared_text,
        )

    async def _append_optimistic_user_message(
        self,
        text: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> None:
        """Render a submitted user message immediately without rebuilding the transcript."""
        start_index = len(self.state.items)
        self.state.add_user_message(text, custom_type=custom_type, details=details)
        self._follow_transcript_output()
        if not self.screen_stack:
            self._refresh()
            return
        theme = self.tui_settings.resolved_theme
        try:
            transcript = self.query_one("#transcript", TranscriptView)
        except NoMatches:
            self._refresh()
            return
        for item in self.state.items[start_index:]:
            await transcript.append_item(
                item,
                theme=theme,
                show_tool_results=self.state.show_tool_results,
                scroll_end=True,
                custom_markup=self.state.resolve_custom_markup(
                    item, expanded=self.state.show_tool_results
                ),
            )
        self._refresh_chrome(theme=theme)

    def _consume_optimistic_user_event(self, event: CodingSessionEvent, *, run_id: int) -> bool:
        """Return whether a user event confirms an already-rendered optimistic message."""
        if not isinstance(event, MessageEndEvent) or not isinstance(event.message, UserMessage):
            return False
        for index, (pending_run_id, pending_text) in enumerate(self._optimistic_user_messages):
            if pending_run_id == run_id and pending_text == event.message.content:
                del self._optimistic_user_messages[index]
                return True
        return False

    def _replace_transformed_optimistic_user_message(
        self, event: CodingSessionEvent, *, run_id: int
    ) -> bool:
        """Reconcile a transformed prompt with its optimistic render.

        An extension `input` hook may transform the submitted text inside
        session.prompt, so the confirmed UserMessage no longer matches the
        optimistically rendered original (the exact-equality path above).
        Rewrite the optimistic item in place and redraw, instead of letting
        the confirmed event append a second user item alongside the stale
        original. Runs after _consume_optimistic_user_event, so it only fires
        when this run's pending optimistic text mismatches — the run's own
        prompt confirmation is the first user event of the run, so a queued
        steering/follow-up user message can never be mistaken for it.
        """
        if not isinstance(event, MessageEndEvent) or not isinstance(event.message, UserMessage):
            return False
        for index, (pending_run_id, pending_text) in enumerate(self._optimistic_user_messages):
            if pending_run_id != run_id:
                continue
            del self._optimistic_user_messages[index]
            for item in reversed(self.state.items):
                if item.role == "user" and item.text == pending_text:
                    item.text = event.message.text
                    break
            self._refresh()
            self._sync_session_title()
            return True
        return False

    def _drop_unadded_prompt_rows(self, run_id: int) -> None:
        """Take away the rows of the run's prompts that the session did not add.

        A run that ends without confirming the prompt it showed early left it
        out of the conversation: an extension's `input` hook answered it
        itself, and what the hook added is shown instead.
        """
        texts = [text for pending, text in self._optimistic_user_messages if pending == run_id]
        if not texts:
            return
        for text in texts:
            for index in range(len(self.state.items) - 1, -1, -1):
                item = self.state.items[index]
                if item.role == "user" and item.custom_type is None and item.text == text:
                    del self.state.items[index]
                    break
        self._clear_optimistic_user_messages(run_id=run_id)
        self._refresh()

    def _clear_optimistic_user_messages(self, *, run_id: int) -> None:
        """Drop unconfirmed optimistic messages once their run is no longer active."""
        self._optimistic_user_messages = [
            pending for pending in self._optimistic_user_messages if pending[0] != run_id
        ]

    async def _append_confirmed_user_message(self, message: AgentMessage) -> None:
        """Render a non-optimistic user/custom event incrementally when possible."""
        if isinstance(message, UserMessage):
            await self._append_optimistic_user_message(message.text)
            return
        if isinstance(message, CustomMessage):
            if message.display:
                await self._append_optimistic_user_message(
                    message.text,
                    custom_type=message.custom_type,
                    details=message.details if isinstance(message.details, dict) else None,
                )
            return
        self._refresh()

    def _connect_extension_runtime(self, runtime: FrontendHost | None) -> None:
        """Give the extension runtime a UI bridge and an idle-run entry point."""
        if runtime is None:
            return
        # Force-clear any extension widgets before installing the new bridge.
        # This runs once, at construction; later teardowns (/reload, resume,
        # new) come through the installed bridge's clear_components(), driven
        # by the runtime, so extension widgets and key interceptors never
        # survive a world they were mounted in.
        self._clear_extension_components()
        runtime.set_ui_bridge(_TuiExtensionUiBridge(self))
        runtime.set_turn_requested_callback(self._on_extension_turn_requested)
        # Let the transcript render custom messages via registered renderers.
        self.state.custom_renderer = runtime.render_custom_message
        # Let tool calls render through their tool's render_call, if any.
        self.state.tool_call_renderer = runtime.render_tool_call
        # And tool results through their tool's render_result, if any.
        self.state.tool_result_renderer = runtime.render_tool_result

    def _on_extension_turn_requested(
        self,
        content: str,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> None:
        """Deliver an extension message through the serialized prompt path."""
        self.call_later(self._deliver_extension_message, content, custom_type, details)

    async def _deliver_extension_message(
        self,
        content: str,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> None:
        if (
            self._active_prompt_run_id is None
            and self._prompt_worker is None
            and not self._has_held_prompts()
            and not self._is_session_running()
        ):
            await self._submit_prompt(
                content, source="extension", custom_type=custom_type, details=details
            )
            return
        # A run owns the session, or prompts are waiting for one. The message
        # takes its turn behind them instead of starting a run of its own,
        # which would replace the live run's worker or overtake the prompts.
        self._hold_prompt(
            _HeldPrompt(
                content,
                "follow_up",
                source="extension",
                custom_type=custom_type,
                details=details,
            )
        )
        await self._queue_held_prompts()

    # -- component seam ------------------------------------------------------

    def _current_prompt_text(self) -> str:
        """Return the prompt-editor text, or "" before the prompt exists."""
        try:
            return self.query_one("#prompt", PromptInput).text
        except NoMatches:
            return ""

    def _set_prompt_text(self, text: str) -> None:
        """Replace the prompt-editor text, leaving the cursor after it."""
        try:
            prompt = self.query_one("#prompt", PromptInput)
        except NoMatches:
            return
        prompt.text = text
        prompt.move_cursor(prompt.document.end)

    def _set_extension_status(self, key: str, text: str | None) -> None:
        """Show the loop's status entries as one line under the prompt.

        The entries are shown in the order of their keys, so the line does not
        reshuffle when one of them changes.
        """
        if text is None:
            self._extension_statuses.pop(key, None)
        else:
            self._extension_statuses[key] = text
        line = "  ".join(
            self._extension_statuses[name] for name in sorted(self._extension_statuses)
        )
        self._set_extension_slot_widget(
            _EXTENSION_STATUS_SLOT,
            _plain_slot_widget([line]) if self._extension_statuses else None,
            "below_prompt",
        )

    def _set_extension_title(self, title: str) -> None:
        """Name the terminal tab as the loop asked; "" returns to the session's title."""
        self._extension_title = title or None
        self._sync_terminal_title()

    def _register_extension_key_interceptor(self, handler: KeyInterceptor) -> Callable[[], None]:
        """Register a pre-dispatch key interceptor; return an unsubscribe fn."""
        self._extension_key_interceptors.append(handler)

        def unsubscribe() -> None:
            with suppress(ValueError):
                self._extension_key_interceptors.remove(handler)

        return unsubscribe

    def _run_extension_key_interceptors(self, event: Key, text: str) -> bool:
        """Consult interceptors; return True if one consumed the key.

        Each call is guarded: a raising interceptor is diagnosed once and
        treated as "not consumed", so a broken interceptor degrades to normal
        typing rather than a dead prompt.
        """
        for interceptor in tuple(self._extension_key_interceptors):
            try:
                if interceptor(event, text):
                    return True
            except Exception as exc:  # noqa: BLE001 - isolation boundary
                # Notify like the other failure classes so a broken interceptor
                # is not silently invisible, and dedup per-interceptor so a
                # second faulty handler still gets diagnosed.
                self._record_extension_component_failure(
                    f"key_interceptor:{id(interceptor)}", exc, notify=True
                )
        return False

    def _schedule_extension_swap(self, coro: Coroutine[object, object, None]) -> None:
        """Run a slot/main-view reconcile coroutine on the app loop.

        The task is retained until it finishes so it cannot be garbage-collected
        mid-flight (asyncio only holds a weak reference). If there is no running
        loop (only possible outside a live TUI), the coroutine is closed rather
        than left un-awaited.
        """
        try:
            task = asyncio.ensure_future(coro)
        except RuntimeError:  # no running loop — not a live TUI
            coro.close()
            return
        self._extension_swap_tasks.add(task)
        task.add_done_callback(self._extension_swap_tasks.discard)

    @staticmethod
    def _string_slot_widget(lines: Sequence[str]) -> Static:
        """Build a slot ``Static`` from display lines (Rich markup, safe fallback).

        Joins ``lines`` with newlines and parses them as Rich markup; if the
        markup is malformed the literal text is shown instead, mirroring the
        custom-message renderer's guard so a bad string never crashes the TUI.
        """
        content = "\n".join(lines)
        return Static(_custom_markup_to_text(content))

    def _set_extension_slot_widget(
        self,
        key: str,
        content: SlotWidgetContent | None,
        placement: Placement,
    ) -> None:
        """Mount an extension widget into a prompt-adjacent slot, or unmount it.

        ``content`` is a ``factory(theme)`` callable, a list of display lines
        the host renders into a ``Static``, or ``None`` to unmount. The string
        form is normalized into a factory here so the reconcile/quarantine/
        replace machinery below is untouched.

        The intended widget is recorded synchronously so mid-swap reads (clear,
        quarantine, refresh) see what *should* occupy the slot; the actual
        mount/unmount runs on a serialized continuation so a deferred remove()
        of a same-id widget fully drains before the replacement mounts (else the
        DOM briefly holds two widgets with one id -> ``DuplicateIds``).
        """
        factory: SlotWidgetFactory | None
        if content is None:
            factory = None
        elif callable(content):
            # Check callable() first: a Sequence[str] test must never swallow a
            # factory (and a factory is not a Sequence).
            factory = content
        else:
            # A plain list of display lines: build the widget host-side so the
            # extension needs no Textual import. A bare str is treated as one
            # line (never split into characters).
            lines = [content] if isinstance(content, str) else list(content)
            factory = lambda _theme: self._string_slot_widget(lines)  # noqa: E731
        new_widget: Widget | None = None
        if factory is not None:
            try:
                new_widget = factory(self.tui_settings.resolved_theme)
            except Exception as exc:  # noqa: BLE001 - isolation boundary
                self._record_extension_component_failure(f"slot:{key}", exc, notify=True)
                return
        slot_id = "above-prompt-slot" if placement == "above_prompt" else "below-prompt-slot"
        if new_widget is None:
            self._extension_slot_widgets.pop(key, None)
            self._extension_slot_slot_ids.pop(key, None)
        else:
            self._extension_slot_widgets[key] = new_widget
            self._extension_slot_slot_ids[key] = slot_id
        self._schedule_extension_swap(self._reconcile_slot(key))

    async def _reconcile_slot(self, key: str) -> None:
        """Make the mounted slot widget match the intended target (serialized).

        Reads the *live* target each time (not a snapshot), so a burst of set
        calls collapses to "last writer wins": the first continuation removes the
        stale mount, later ones find the target already satisfied and no-op.
        """
        lock = self._extension_slot_locks.setdefault(key, asyncio.Lock())
        async with lock:
            target = self._extension_slot_widgets.get(key)
            mounted = self._extension_slot_mounted.get(key)
            if mounted is not None and mounted is not target:
                with suppress(Exception):
                    await self._drop_from_layout(mounted)
                with suppress(Exception):
                    await mounted.remove()
                if self._extension_slot_mounted.get(key) is mounted:
                    self._extension_slot_mounted.pop(key, None)
            # Re-read after the await; the target may have changed meanwhile.
            target = self._extension_slot_widgets.get(key)
            if target is None or self._extension_slot_mounted.get(key) is target:
                return
            slot_id = self._extension_slot_slot_ids.get(key, "below-prompt-slot")
            try:
                self.query_one(f"#{slot_id}", Container).mount(target)
            except Exception as exc:  # noqa: BLE001 - isolation boundary
                if self._extension_slot_widgets.get(key) is target:
                    self._extension_slot_widgets.pop(key, None)
                    self._extension_slot_slot_ids.pop(key, None)
                self._record_extension_component_failure(f"slot:{key}", exc, notify=True)
                return
            self._extension_slot_mounted[key] = target

    def _build_extension_sidebar_widget(
        self,
        owner: tuple[str, str],
        contribution: _SidebarContribution,
        *,
        theme: TuiTheme,
    ) -> Widget | None:
        """Build one host-framed sidebar section, isolating its body factory."""
        content = contribution.content
        try:
            if callable(content):
                body = content(theme)
            else:
                lines = [content] if isinstance(content, str) else list(content)
                body = self._string_slot_widget(lines)
            if not isinstance(body, Widget):
                raise TypeError("sidebar factory must return a Textual Widget")
            header = Text(contribution.title, style=f"bold {theme.prompt_text}")
            return Vertical(
                Static(_sidebar_separator(theme=theme), classes="sidebar-separator"),
                Static(header, classes="extension-sidebar-title"),
                Container(body, classes="extension-sidebar-body"),
                classes="extension-sidebar-section",
            )
        except Exception as exc:  # noqa: BLE001 - isolation boundary
            extension_name, key = owner
            self._record_extension_component_failure(
                f"sidebar:{extension_name}:{key}",
                exc,
                notify=True,
                extension_name=extension_name,
            )
            return None

    def _set_extension_sidebar_section(
        self,
        extension_name: str,
        key: str,
        *,
        title: str,
        content: SidebarContent,
    ) -> None:
        """Add or update a sidebar contribution while preserving key order."""
        if self.tui_settings.sidebar_position == "off":
            return
        owner = (extension_name, key)
        normalized_content: SidebarContent
        if callable(content):
            normalized_content = content
        elif isinstance(content, str):
            normalized_content = (content,)
        else:
            normalized_content = tuple(content)
        contribution = _SidebarContribution(title=title, content=normalized_content)
        theme = self.tui_settings.resolved_theme
        previous = self._extension_sidebar_contributions.get(owner)
        if previous == contribution and self._extension_sidebar_theme == theme:
            return
        mounted = self._extension_sidebar_mounted.get(owner)
        target = self._extension_sidebar_widgets.get(owner)
        if (
            previous is not None
            and not callable(previous.content)
            and not callable(normalized_content)
            and mounted is not None
            and mounted is target
            and self._extension_sidebar_theme == theme
        ):
            try:
                header = Text(title, style=f"bold {theme.prompt_text}")
                mounted.query_one(".extension-sidebar-title", Static).update(header)
                body = mounted.query_one(".extension-sidebar-body", Container).query_one(Static)
                body.update(_custom_markup_to_text("\n".join(normalized_content)))
            except Exception as exc:  # noqa: BLE001 - isolation boundary
                self._record_extension_component_failure(
                    f"sidebar:{extension_name}:{key}",
                    exc,
                    notify=True,
                    extension_name=extension_name,
                )
                return
            self._extension_sidebar_contributions[owner] = contribution
            return
        widget = self._build_extension_sidebar_widget(owner, contribution, theme=theme)
        if widget is None:
            return
        self._extension_sidebar_contributions[owner] = contribution
        self._extension_sidebar_widgets[owner] = widget
        self._extension_sidebar_theme = theme
        self._schedule_extension_swap(self._reconcile_sidebar())

    def _remove_extension_sidebar_section(self, extension_name: str, key: str) -> None:
        """Forget and unmount one extension-owned sidebar contribution."""
        owner = (extension_name, key)
        if owner not in self._extension_sidebar_contributions:
            return
        self._extension_sidebar_contributions.pop(owner, None)
        self._extension_sidebar_widgets.pop(owner, None)
        self._schedule_extension_swap(self._reconcile_sidebar())

    def _rebuild_extension_sidebar_sections(self, *, theme: TuiTheme) -> None:
        """Recreate sidebar factories for a changed live theme."""
        if self.tui_settings.sidebar_position == "off":
            return
        changed = False
        for owner, contribution in tuple(self._extension_sidebar_contributions.items()):
            widget = self._build_extension_sidebar_widget(owner, contribution, theme=theme)
            if widget is not None:
                self._extension_sidebar_widgets[owner] = widget
                changed = True
        self._extension_sidebar_theme = theme
        if changed:
            self._schedule_extension_swap(self._reconcile_sidebar())

    async def _reconcile_sidebar(self) -> None:
        """Mount sidebar sections in registration order after removals drain."""
        async with self._extension_sidebar_lock:
            target_items = tuple(self._extension_sidebar_widgets.items())
            mounted_items = tuple(self._extension_sidebar_mounted.items())
            if mounted_items == target_items:
                return
            try:
                slot = self.query_one("#sidebar-extension-sections", Container)
            except NoMatches:
                return
            # Remove only stale roots. An unchanged Textual widget cannot be
            # removed and mounted again: removal prunes its composed children.
            # Keeping unchanged roots also avoids rerunning unrelated factories.
            for owner, mounted in mounted_items:
                if self._extension_sidebar_widgets.get(owner) is mounted:
                    continue
                with suppress(Exception):
                    await self._drop_from_layout(mounted)
                with suppress(Exception):
                    await mounted.remove()
                if self._extension_sidebar_mounted.get(owner) is mounted:
                    self._extension_sidebar_mounted.pop(owner, None)
            # Re-read after awaits: rapid updates collapse to the latest target.
            target_items = tuple(self._extension_sidebar_widgets.items())
            for index, (owner, target) in enumerate(target_items):
                if self._extension_sidebar_mounted.get(owner) is target:
                    continue
                later_mounted = next(
                    (
                        self._extension_sidebar_mounted.get(later_owner)
                        for later_owner, _ in target_items[index + 1 :]
                        if self._extension_sidebar_mounted.get(later_owner) is not None
                    ),
                    None,
                )
                try:
                    await slot.mount(target, before=later_mounted)
                except Exception as exc:  # noqa: BLE001 - isolation boundary
                    extension_name, key = owner
                    if self._extension_sidebar_widgets.get(owner) is target:
                        self._extension_sidebar_widgets.pop(owner, None)
                        self._extension_sidebar_contributions.pop(owner, None)
                    self._record_extension_component_failure(
                        f"sidebar:{extension_name}:{key}",
                        exc,
                        notify=True,
                        extension_name=extension_name,
                    )
                    continue
                self._extension_sidebar_mounted[owner] = target
            self._extension_sidebar_mounted = {
                owner: target
                for owner, target in target_items
                if self._extension_sidebar_mounted.get(owner) is target
            }

    def _open_extension_main_view(self, factory: MainViewFactory) -> MainViewHandle:
        """Open a display-toggled main-area view mounting ``factory(handle, theme)``.

        Prompt focus is intentionally left where it is (the extension widget can
        focus its own composer), so a registered key interceptor keeps firing
        while the prompt is focused and can close the view on Esc.

        The handle is returned synchronously (the factory needs it and callers
        store it at once), but the mount is sequenced after any previous view's
        remove() drains, so switching views never collides on the shared main
        slot. ``is_open`` reports the *intended* state: the new handle is open
        the instant it is returned even though its widget mounts a tick later.
        """
        handle = _MainViewHandle(self, asyncio.get_event_loop().create_future())
        try:
            widget = factory(handle, self.tui_settings.resolved_theme)
        except Exception as exc:  # noqa: BLE001 - isolation boundary
            self._record_extension_component_failure("main_view", exc, notify=True)
            # Nothing awaits this handle (the extension gets the dead one), but
            # resolve it anyway so no future leaks unresolved.
            handle._resolve(None)
            return _DeadMainViewHandle()
        handle.widget = widget
        previous = self._extension_main_view
        if previous is not None and previous is not handle:
            # Superseded (last writer wins): its close() becomes a no-op so a
            # stale Esc/unmount can't tear down the view that replaced it, and
            # its pending wait() resolves with None.
            self._release_main_view_handle(previous)
        self._extension_main_view = handle
        self._schedule_extension_swap(self._reconcile_main_view())
        return handle

    async def _reconcile_main_view(self) -> None:
        """Make the mounted main view match the intended handle (serialized)."""
        async with self._extension_main_view_lock:
            target = self._extension_main_view
            target_widget = target.widget if target is not None else None
            mounted = self._extension_main_view_mounted
            if mounted is not None and mounted is not target_widget:
                with suppress(Exception):
                    await self._drop_from_layout(mounted)
                with suppress(Exception):
                    await mounted.remove()
                if self._extension_main_view_mounted is mounted:
                    self._extension_main_view_mounted = None
            # Re-read after the await.
            target = self._extension_main_view
            target_widget = target.widget if target is not None else None
            if target_widget is not None and self._extension_main_view_mounted is not target_widget:
                try:
                    slot = self.query_one("#main-slot", Container)
                    slot.mount(target_widget)
                except Exception as exc:  # noqa: BLE001 - isolation boundary
                    if self._extension_main_view is target:
                        self._extension_main_view = None
                    self._release_main_view_handle(target)
                    self._record_extension_component_failure("main_view", exc, notify=True)
                    self._restore_main_transcript()
                    return
                self._extension_main_view_mounted = target_widget
                with suppress(NoMatches):
                    self.query_one("#transcript", TranscriptView).display = False
                slot.display = True
            elif self._extension_main_view is None and self._extension_main_view_mounted is None:
                # A close (target cleared) with nothing left to show.
                self._restore_main_transcript()

    async def _drop_from_layout(self, widget: Widget) -> None:
        """Take a widget out of the screen's layout before it is removed.

        Textual re-lays out a removed widget's parent only once the widget has
        finished pruning, and pruning clears its component styles. A repaint in
        between (a theme change repaints everything) still finds the widget in
        the old layout and renders it, and a ``TextArea`` then raises
        ``KeyError: No 'text-area--gutter' key in COMPONENT_CLASSES``. Hiding it
        and waiting for the screen to re-lay out first means no repaint can
        reach it once it starts pruning.

        The wait is bounded: a screen that is closing never runs the refresh
        callback, and the removal must not hang on it.
        """
        screen = widget.screen
        widget.display = False
        screen.refresh(layout=True)
        with suppress(TimeoutError):
            await asyncio.wait_for(screen.wait_for_refresh(), timeout=1.0)

    def _close_extension_main_view(self, handle: _MainViewHandle) -> None:
        """Unmount a main view and restore the main transcript (sequenced)."""
        if self._extension_main_view is not handle:
            return
        self._extension_main_view = None
        self._schedule_extension_swap(self._reconcile_main_view())

    def _release_main_view_handle(self, handle: _MainViewHandle | None) -> None:
        """Mark a host-torn-down handle closed and resolve its ``wait()`` with None.

        Used by the teardown paths the host drives itself (supersede, session
        rebind, mount failure, quarantine) — as opposed to an explicit
        ``handle.close(result)`` from the extension — so a pending ``wait()``
        never leaks unresolved and ``is_open`` reports False.
        """
        if handle is None:
            return
        handle._open = False
        handle._resolve(None)

    def _restore_main_transcript(self) -> None:
        """Hide the main slot and bring the main transcript back into focus."""
        if not self.screen_stack:
            return
        with suppress(NoMatches):
            self.query_one("#main-slot", Container).display = False
        with suppress(NoMatches):
            pane = self.query_one("#transcript", TranscriptView)
            pane.display = True
            # Re-anchor the restored main transcript so returning to a live
            # conversation lands at the bottom (mirrors _follow_transcript_output).
            pane.follow_output()
        with suppress(NoMatches):
            self.query_one("#prompt", PromptInput).focus()

    def _refresh_extension_components(self) -> None:
        """Re-render all mounted extension widgets (analog of requestRender)."""
        for widget in (
            *self._extension_slot_widgets.values(),
            *self._extension_sidebar_widgets.values(),
        ):
            with suppress(Exception):
                widget.refresh()
        handle = self._extension_main_view
        if handle is not None and handle.widget is not None:
            with suppress(Exception):
                handle.widget.refresh()

    def _clear_extension_components(self) -> None:
        """Force-clear every tracked extension widget, view, and interceptor.

        The runtime drives this through the UI bridge on `/reload` and session
        rebinds (resume/new); it also runs on app teardown, so a leaked
        extension widget never survives a session switch. Intent is cleared
        synchronously — mid-swap reads and in-flight continuations then see
        empty state — while the actual unmounts run on the same serialized
        per-key reconciles as ordinary swaps, so a clear followed immediately
        by a re-mount of a same-id widget (a session_start handler re-mounting
        after a rebind) can never hold two widgets with one id
        (``DuplicateIds``).
        """
        slot_keys = {*self._extension_slot_widgets, *self._extension_slot_mounted}
        self._extension_statuses.clear()
        if self._extension_title is not None:
            self._extension_title = None
            self._sync_terminal_title()
        self._extension_slot_widgets.clear()
        self._extension_slot_slot_ids.clear()
        for key in slot_keys:
            self._schedule_extension_swap(self._reconcile_slot(key))
        self._extension_sidebar_contributions.clear()
        self._extension_sidebar_widgets.clear()
        self._extension_sidebar_theme = None
        self._schedule_extension_swap(self._reconcile_sidebar())
        handle = self._extension_main_view
        self._extension_main_view = None
        self._release_main_view_handle(handle)
        self._schedule_extension_swap(self._reconcile_main_view())
        self._extension_key_interceptors.clear()
        # A recurring failure context must notify again in the new world.
        self._extension_component_failures_reported.clear()

    def _tracked_extension_widgets(self) -> tuple[Widget, ...]:
        """Return every extension widget the host currently tracks (intended or mounted)."""
        widgets: list[Widget] = []
        seen: set[int] = set()
        for widget in (
            *self._extension_slot_widgets.values(),
            *self._extension_slot_mounted.values(),
            *self._extension_sidebar_widgets.values(),
            *self._extension_sidebar_mounted.values(),
        ):
            if id(widget) not in seen:
                seen.add(id(widget))
                widgets.append(widget)
        handle = self._extension_main_view
        main_widgets = (
            handle.widget if handle is not None else None,
            self._extension_main_view_mounted,
        )
        for main_widget in main_widgets:
            if main_widget is not None and id(main_widget) not in seen:
                seen.add(id(main_widget))
                widgets.append(main_widget)
        return tuple(widgets)

    def _extension_root_for(self, widget: Widget, tracked: tuple[Widget, ...]) -> Widget | None:
        """Return the tracked extension root that owns ``widget``, if any."""
        node: Widget | None = widget
        while node is not None:
            for root in tracked:
                if node is root:
                    return root
            node = node.parent if isinstance(node.parent, Widget) else None
        return None

    def _quarantine_extension_widget(self, error: BaseException) -> bool:
        """Remove the tracked extension widget implicated in ``error``.

        Returns True when a culprit was found and torn down (so the app can
        swallow the exception and stay alive), False otherwise (so core bugs
        still surface). Textual runs ``render`` on the compositor's own reflow
        loop, so a child's render/compose/on_mount crash cannot be caught at the
        mount site; walking the traceback for a frame owned by a tracked widget
        is the only handle we get.
        """
        tracked = self._tracked_extension_widgets()
        if not tracked:
            return False
        tb = error.__traceback__
        culprit: Widget | None = None
        while tb is not None:
            candidate = tb.tb_frame.f_locals.get("self")
            if isinstance(candidate, Widget):
                root = self._extension_root_for(candidate, tracked)
                if root is not None:
                    culprit = root
                    break
            tb = tb.tb_next
        if culprit is None:
            return False
        # Suppress the ghost first: a widget that crashed in on_mount never
        # finished mounting, so remove() cannot fully prune it, but hiding and
        # disabling it makes it inert and invisible. A render-crash widget
        # removes cleanly. Either way the app keeps running.
        with suppress(Exception):
            culprit.display = False
        with suppress(Exception):
            culprit.disabled = True
        sidebar_owner: tuple[str, str] | None = None
        if (
            self._extension_main_view is not None and self._extension_main_view.widget is culprit
        ) or self._extension_main_view_mounted is culprit:
            if self._extension_main_view_mounted is culprit:
                self._extension_main_view_mounted = None
            handle = self._extension_main_view
            self._extension_main_view = None
            self._release_main_view_handle(handle)
            with suppress(Exception):
                culprit.remove()
            self._restore_main_transcript()
        else:
            sidebar_owner = next(
                (
                    owner
                    for owner, widget in (
                        *self._extension_sidebar_widgets.items(),
                        *self._extension_sidebar_mounted.items(),
                    )
                    if widget is culprit
                ),
                None,
            )
            if sidebar_owner is not None:
                self._extension_sidebar_widgets.pop(sidebar_owner, None)
                self._extension_sidebar_mounted.pop(sidebar_owner, None)
                self._extension_sidebar_contributions.pop(sidebar_owner, None)
            else:
                for tracker in (self._extension_slot_widgets, self._extension_slot_mounted):
                    key = next((k for k, w in tracker.items() if w is culprit), None)
                    if key is not None:
                        tracker.pop(key, None)
            with suppress(Exception):
                culprit.remove()
        extension_name = sidebar_owner[0] if sidebar_owner else None
        context = (
            f"sidebar:{sidebar_owner[0]}:{sidebar_owner[1]}"
            if sidebar_owner
            else f"render:{id(culprit)}"
        )
        self._record_extension_component_failure(
            context,
            error,
            notify=True,
            extension_name=extension_name,
        )
        return True

    def _handle_exception(self, error: Exception) -> None:
        """Quarantine a crashing extension widget instead of tearing down.

        Overrides Textual's private ``App._handle_exception`` (there is no
        public error hook — ``hasattr(App, "on_exception")`` is False on the
        pinned Textual). If the traceback touches a tracked extension widget we
        remove it and keep running; otherwise we defer to Textual's default so
        core's own bugs still surface. This private-API coupling is a contract
        cost the component-seam experiment deliberately accepts.
        """
        if self._quarantine_extension_widget(error):
            return
        super()._handle_exception(error)

    def _record_extension_component_failure(
        self,
        context: str,
        error: BaseException,
        *,
        notify: bool = False,
        extension_name: str | None = None,
    ) -> None:
        """Diagnose an extension-component failure once per context.

        The notification carries a short exception summary so the failure is
        identifiable at a glance; the full traceback goes to the app log for a
        post-mortem (the two together are what let us pin the deferred-remove
        ``DuplicateIds`` race).
        """
        # Always log the traceback, even on a duplicate context, so a repeating
        # failure leaves a full trail.
        with suppress(Exception):
            self.log.error(
                f"Extension component failed ({context}):\n"
                + "".join(traceback.format_exception(type(error), error, error.__traceback__))
            )
        if context in self._extension_component_failures_reported:
            return
        self._extension_component_failures_reported.add(context)
        if extension_name is not None:
            runtime = self.client.frontend_host
            if runtime is not None:
                runtime.record_ui_failure(extension_name, context, error)
        if notify:
            summary = f"{type(error).__name__}: {error}"
            if len(summary) > 120:
                summary = summary[:117] + "..."
            self._notify(
                f"An extension component failed ({context}) and was removed ({summary}).",
                severity="error",
            )

    def _follow_transcript_output(self) -> None:
        """Put the transcript back in follow mode for explicit user actions."""
        if not self.screen_stack:
            return
        with suppress(NoMatches):
            self.query_one("#transcript", TranscriptView).follow_output()

    async def _run_terminal_command(self, command: str, *, add_to_context: bool) -> None:
        if not self.session_state.can("run_terminal_command"):
            self._notify("Terminal commands are not available.", severity="error")
            return

        item_index = len(self.state.items)
        self.state.add_item(
            "tool",
            f"$ {command.strip()}",
            always_show_tool_result=True,
        )
        item = self.state.items[item_index]
        self._follow_transcript_output()
        transcript = self.query_one("#transcript", TranscriptView)
        await transcript.append_item(
            item,
            theme=self.tui_settings.resolved_theme,
            show_tool_results=True,
            scroll_end=True,
        )
        self._refresh_chrome()

        try:
            result = await self.client.run_terminal_command(command, add_to_context=add_to_context)
        except asyncio.CancelledError:
            # Cancelled with Esc: the output is added only once the command ends.
            if item_index < len(self.state.items):
                item = self.state.items[item_index]
                item.tool_result_text = format_terminal_command_result_block(
                    ok=False, added_to_context=False, output="Cancelled."
                )
                await transcript.update_item(
                    item, theme=self.tui_settings.resolved_theme, show_tool_results=True
                )
                self._refresh_chrome()
            raise
        except Exception as exc:  # noqa: BLE001 - surface command execution failures in the TUI
            if item_index < len(self.state.items):
                item = self.state.items[item_index]
                item.tool_result_text = format_terminal_command_result_block(
                    ok=False,
                    added_to_context=add_to_context,
                    output=str(exc),
                )
            self._notify(f"Could not run command: {exc}", severity="error")
            await transcript.update_item(
                item,
                theme=self.tui_settings.resolved_theme,
                show_tool_results=True,
            )
            self._refresh_chrome()
            return

        if item_index >= len(self.state.items):
            return
        item = self.state.items[item_index]
        item.text = f"$ {result.command}"
        item.tool_result_text = format_terminal_command_result_block(
            ok=result.ok,
            added_to_context=result.added_to_context,
            output=result.output,
        )
        self._follow_transcript_output()
        await transcript.update_item(
            item,
            theme=self.tui_settings.resolved_theme,
            show_tool_results=True,
        )
        self._refresh_chrome()

    def _prefix_run_going(self, prefix: str) -> bool:
        """Whether a prompt sent with `prefix` (`!` or an extension's) still runs."""
        group = (
            _TERMINAL_COMMAND_GROUP
            if prefix == TERMINAL_COMMAND_PREFIX.prefix
            else _PROMPT_PREFIX_GROUP
        )
        return any(worker.group == group and not worker.is_finished for worker in self.workers)

    async def _run_prompt_prefix(self, prefixed: PrefixedPrompt) -> None:
        """Run a prompt typed with an extension's prefix.

        A row shows the prompt while it runs. It is then replaced by the
        messages the prefix added, drawn as when the session is read back. A
        run cancelled with Esc takes its row away.
        """
        if not self.session_state.can("run_prompt_prefix"):
            self._notify(f"{prefixed.prefix} is not available here.", severity="error")
            return
        mark = prefixed.prefix * (2 if prefixed.private else 1)
        self.state.add_item("tool", f"{mark} {prefixed.text}")
        pending = self.state.items[-1]
        transcript = self.query_one("#transcript", TranscriptView)
        self._follow_transcript_output()
        await transcript.append_item(
            pending, theme=self.tui_settings.resolved_theme, scroll_end=True
        )
        self._refresh_chrome()
        try:
            result = await self.client.run_prompt_prefix(
                prefixed.prefix, prefixed.text, private=prefixed.private
            )
        except asyncio.CancelledError:
            self._remove_item(pending)
            raise
        except Exception as exc:  # noqa: BLE001 - surface the failure in the TUI
            result = PromptPrefixResult(notice=f"Could not run {prefixed.prefix}: {exc}", ok=False)
        self._remove_item(pending)
        for message in result.messages:
            await self._append_confirmed_user_message(message)
        if result.notice:
            self._notify(result.notice, severity="information" if result.ok else "warning")
        self._refresh_chrome()

    def _remove_item(self, target: object) -> None:
        """Take one row out of the transcript, if it is still there."""
        for index, item in enumerate(self.state.items):
            if item is target:
                del self.state.items[index]
                self._refresh()
                return

    def _replace_tui_settings(self, *, theme: TuiThemeName) -> None:
        """Replace the current immutable TUI settings with a new theme."""
        self.tui_settings = replace(self.tui_settings, theme=theme)

    def _set_tui_theme(self, theme: TuiThemeName) -> None:
        if theme not in available_tui_theme_names():
            self._notify(f"Unknown theme: {theme}", severity="error")
            return
        self._replace_tui_settings(theme=theme)
        save_tui_settings(self.tui_settings)
        self.theme = theme
        self._refresh()

    async def _run_prompt(
        self,
        text: str,
        run_id: int | None = None,
        *,
        source: Literal["interactive", "extension"] = "interactive",
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        prepared_text: str | None = None,
    ) -> None:
        """Run one prompt and stream session events into the TUI state."""
        active_run_id = self._prompt_run_id if run_id is None else run_id
        cancelled = False
        self._session_prompt_run_id = active_run_id
        try:
            # A prepared text has been through the session's `input` hooks
            # and expansion already.
            await self.client.prompt(
                text if prepared_text is None else prepared_text,
                _PromptRunSink(partial(self._apply_prompt_event, run_id=active_run_id)),
                source=source,
                custom_type=custom_type,
                details=details,
                prepared=prepared_text is not None,
            )
            self._drop_unadded_prompt_rows(active_run_id)
        except _PromptRunSuperseded:
            # A newer run owns the transcript; this one's events are dropped.
            pass
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as exc:  # noqa: BLE001 - surface unexpected worker errors in the TUI
            if active_run_id != self._prompt_run_id:
                return
            if self.session_state.has_pending_selection:
                prompt = self.query_one("#prompt", PromptInput)
                if not prompt.text:
                    prompt.text = text
                    prompt.move_cursor(_text_end_location(text))
                    prompt.focus()
            message = _format_prompt_error(exc, self.session_state.last_diagnostic_log_path)
            self.state.error = message
            self.state.add_item("error", message)
            self.state.running = False
            self._sync_text_selection_state()
            self._refresh()
        finally:
            self._clear_optimistic_user_messages(run_id=active_run_id)
            if active_run_id == self._prompt_run_id:
                self._prompt_worker = None
            if self._session_prompt_run_id == active_run_id:
                self._session_prompt_run_id = None
            interrupted = self._interrupted_run_id == active_run_id
            if interrupted:
                self._interrupted_run_id = None
            # Runs without events (for example an input hook that handled
            # the prompt) release the session here too. A run cancelled
            # without an interrupt (the app is exiting) takes the held
            # prompts with it. An interrupt dropped the prompts held before
            # it, so any held now were sent after it and start next.
            self._release_prompt_run(active_run_id, start_held=interrupted or not cancelled)

    async def _apply_prompt_event(self, event: CodingSessionEvent, *, run_id: int) -> None:
        """Show one event of the run `run_id`; the client puts each of them here."""
        if run_id != self._prompt_run_id:
            raise _PromptRunSuperseded
        if self._consume_optimistic_user_event(event, run_id=run_id):
            self._sync_text_selection_state()
            self._refresh_chrome()
            return
        if self._replace_transformed_optimistic_user_message(event, run_id=run_id):
            self._sync_text_selection_state()
            return
        if not (_is_user_message_end_event(event) and self.screen_stack):
            self.adapter.apply(event)
        self._sync_text_selection_state()
        if (
            isinstance(event, MessageEndEvent)
            and isinstance(event.message, AssistantMessage)
            and event.message.stop_reason == "error"
        ):
            _attach_diagnostic_log_path_to_error(
                self.state, self.session_state.last_diagnostic_log_path
            )
            if not await self.client.will_auto_retry(event.message):
                _attach_retry_hint_to_error(self.state, event.message)
        elif (
            isinstance(event, CompactionEndEvent)
            and event.reason == "overflow"
            and (event.aborted or event.error_message)
        ):
            _attach_diagnostic_log_path_to_error(
                self.state, self.session_state.last_diagnostic_log_path
            )
        await self._apply_streaming_transcript_event(event)
        if isinstance(event, AgentSettledEvent):
            self.call_after_refresh(_collect_garbage_while_idle)
            if not self._app_has_focus:
                self._terminal_notification.notify_turn_finished()
        if self._held_prompts and getattr(event, "type", None) != "agent_end":
            # The agent is running from the run's first event on, and
            # again when the run retries after compaction or failover.
            # Its last event is too late: it still reports running
            # until that event is consumed, but reads its queues no
            # more, so a message queued now would be stranded.
            await self._queue_held_prompts()

    async def _apply_streaming_transcript_event(self, event: CodingSessionEvent) -> None:
        """Apply an agent event to mounted transcript widgets without full redraws."""
        if not self.screen_stack:
            self._refresh()
            return
        theme = self.tui_settings.resolved_theme
        try:
            transcript = self.query_one("#transcript", TranscriptView)
        except NoMatches:
            self._refresh()
            return
        if isinstance(event, AgentStartEvent):
            self._refresh_chrome()
            return
        if isinstance(event, AgentEndEvent):
            await transcript.finish_assistant_message()
            self._refresh_chrome()
            return
        if isinstance(event, MessageStartEvent):
            return
        if isinstance(event, MessageUpdateEvent):
            nested = event.assistant_message_event
            if isinstance(nested, TextDeltaEvent):
                await transcript.append_assistant_delta(nested.delta, theme=theme)
            elif isinstance(nested, ThinkingEndEvent):
                await transcript.finish_thinking_message()
            elif isinstance(nested, ThinkingDeltaEvent):
                await transcript.append_thinking_delta(
                    nested.delta,
                    theme=theme,
                    show_thinking=self.state.show_thinking,
                )
            # Thinking starting or giving way to text changes the notice.
            self._apply_activity_indicator()
            return
        if isinstance(event, MessageEndEvent):
            if isinstance(event.message, (UserMessage, CustomMessage)):
                await self._append_confirmed_user_message(event.message)
                self._sync_session_title()
                return
            if isinstance(event.message, AssistantMessage):
                if event.message.stop_reason in {"error", "aborted"}:
                    # The adapter projected any partial response plus the error
                    # into canonical display state. Rebuild once at this terminal
                    # boundary so the mounted transcript cannot drop the error.
                    self._refresh()
                    return
                # Mirrors ``TuiState.add_assistant_message``: the two filters
                # must agree, or the canonical-item slice below misaligns.
                visible_blocks = [
                    block
                    for block in event.message.content
                    if isinstance(block, TextContent | ThinkingContent)
                    and assistant_block_is_visible(block)
                ]
                canonical_items = self.state.items[-len(visible_blocks) :] if visible_blocks else []
                if not visible_blocks:
                    # Tool-only message: it streamed a blank buffer (providers
                    # emit "\n\n" next to calls), so drop its provisional
                    # widgets without remounting the window, which would yank a
                    # user who scrolled back to earlier output.
                    await transcript.discard_provisional_assistant_message()
                elif (
                    any(isinstance(block, ThinkingContent) for block in event.message.content)
                    or len(visible_blocks) > 1
                ):
                    # Replace only this message's provisional streaming widgets,
                    # including thinking filtered out as whitespace-only;
                    # unrelated history remains mounted and selectable.
                    await transcript.finish_structured_assistant_message(
                        canonical_items,
                        theme=theme,
                        show_thinking=self.state.show_thinking,
                    )
                else:
                    canonical_item = canonical_items[-1] if canonical_items else None
                    await transcript.finish_assistant_message(
                        event.message.text,
                        item=canonical_item,
                    )
                self._refresh_chrome()
                return
            return
        if isinstance(event, ToolExecutionStartEvent):
            await transcript.finish_assistant_message()
            item = self.state.find_tool_item(event.tool_call_id)
            if item is not None:
                expanded = self.state.show_tool_results or item.always_show_tool_result
                updated = await transcript.update_item(
                    item,
                    theme=theme,
                    show_tool_results=expanded,
                    invocation=self.state.resolve_tool_invocation(item, expanded=expanded),
                    result_markup=self.state.resolve_tool_result(item, expanded=expanded),
                )
                if not updated:
                    await transcript.append_item(
                        item,
                        theme=theme,
                        show_tool_results=expanded,
                        invocation=self.state.resolve_tool_invocation(item, expanded=expanded),
                    )
            self._refresh_chrome()
            return
        if isinstance(event, ToolExecutionUpdateEvent):
            await transcript.finish_assistant_message()
            updated_item = self.state.find_tool_item(event.tool_call_id)
            if updated_item is not None:
                expanded = self.state.show_tool_results or updated_item.always_show_tool_result
                await transcript.update_item(
                    updated_item,
                    theme=theme,
                    show_tool_results=expanded,
                    invocation=self.state.resolve_tool_invocation(updated_item, expanded=expanded),
                    result_markup=self.state.resolve_tool_result(updated_item, expanded=expanded),
                )
            self._refresh_chrome()
            return
        if isinstance(
            event,
            (AutoRetryStartEvent, CompactionStartEvent, PromptCacheMissEvent, ProviderRetryEvent),
        ):
            await transcript.finish_assistant_message()
            if self.state.items and (
                isinstance(event, (AutoRetryStartEvent, PromptCacheMissEvent, ProviderRetryEvent))
                or event.reason in ("overflow", "threshold")
            ):
                await transcript.append_item(
                    self.state.items[-1],
                    theme=theme,
                    show_tool_results=self.state.show_tool_results,
                )
            self._refresh_chrome()
            return
        if isinstance(event, CompactionEndEvent):
            if event.reason == "overflow" and (event.aborted or event.error_message):
                self._refresh()
            else:
                self._refresh_chrome()
            return
        if isinstance(event, ToolExecutionEndEvent):
            updated_item = self.state.find_tool_item(event.tool_call_id)
            if updated_item is not None:
                expanded = self.state.show_tool_results or updated_item.always_show_tool_result
                await transcript.update_item(
                    updated_item,
                    theme=theme,
                    show_tool_results=expanded,
                    invocation=self.state.resolve_tool_invocation(updated_item, expanded=expanded),
                    result_markup=self.state.resolve_tool_result(updated_item, expanded=expanded),
                )
            self._refresh_chrome()
            return
        if isinstance(event, QueueUpdateEvent):
            self._refresh_chrome()
            return
        self._refresh_chrome()

    def action_cancel(self) -> None:
        """Close a prompt prefix's completions, or cancel what is running.

        A `!` command or a prompt sent with an extension's prefix is cancelled
        first, then compaction or the turn, one per press.
        """
        if self._close_prefix_completion():
            return
        if self._cancel_prefix_runs(notify=True):
            return
        if self._cancel_active_compaction(notify=True):
            return
        self._cancel_active_prompt(notify=True)

    def _cancel_prefix_runs(self, *, notify: bool) -> bool:
        """Cancel the `!` command and prefixed prompts still running, if any."""
        running = [
            worker
            for worker in self.workers
            if worker.group in (_TERMINAL_COMMAND_GROUP, _PROMPT_PREFIX_GROUP)
            and not worker.is_finished
        ]
        for worker in running:
            worker.cancel()
        if running and notify:
            self._notify("Cancelled.")
        return bool(running)

    def _cancel_active_compaction(self, *, notify: bool) -> bool:
        """Cancel the active manual compaction worker and restore visible session state."""
        worker = self._compaction_worker
        if worker is None or worker.is_finished or worker.is_cancelled:
            return False

        worker.cancel()
        self._compaction_run_id += 1
        self._compaction_worker = None
        self._compacting = False
        self.state.clear()
        self.state.set_skills(self.session_state.skills)
        self._load_session_messages_from_session()
        self._refresh()
        if notify:
            self._notify("Cancelled compaction.")
        return True

    def _cancel_active_prompt(self, *, notify: bool, interrupt: bool = False) -> None:
        """Cancel the active prompt worker and ignore any late events from it."""
        del interrupt
        worker = self._prompt_worker
        is_worker_active = worker is not None and not worker.is_cancelled
        if not (
            self.state.running
            or self._is_session_running()
            or is_worker_active
            or self._active_prompt_run_id is not None
            or self._has_held_prompts()
        ):
            return

        self._prompt_run_id += 1
        # Held prompts go with the run they were waiting on, so none of them
        # reaches the session after an interrupt.
        self._drop_held_prompts()
        self.client.cancel()
        run_id = self._active_prompt_run_id
        if run_id is not None and run_id == self._session_prompt_run_id:
            # The worker is inside the session, which finishes the run there
            # after the cancellation: it stops the agent, saves the run's
            # messages and runs settle hooks. Until the worker is done the run
            # keeps the session, so that the next prompt is held instead of
            # starting a run on top of that work.
            if self._interrupted_run_id != run_id:
                self._interrupted_run_id = run_id
                if worker is not None:
                    worker.cancel()
            else:
                # A second interrupt, during that work. Cancelling the worker
                # again would cut short whichever step it had reached, and
                # that may be the saving of the run's messages. Only settle
                # hooks are given up: one that never returns would otherwise
                # keep the session for good.
                self.client.abandon_settle_hooks()
        else:
            self._active_prompt_run_id = None
            if worker is not None and not worker.is_cancelled:
                worker.cancel()
        self._prompt_worker = None
        self.state.running = False
        self.state.assistant_buffer = ""
        self._sync_text_selection_state()
        self._refresh()
        if notify:
            self._notify("Interrupted current operation.")

    def action_accept_completion(self) -> None:
        """Accept the currently selected prompt completion.

        Over a dialog Tab is not a completion: it moves to the dialog's next
        part (its fields, lists and panes, then its buttons), and in an alert to
        the next button.
        """
        if isinstance(self.screen, ChoiceDialog):
            self.screen.action_cursor_down()
            return
        if self.screen is not self.screen_stack[0]:
            self.screen.focus_next()
            return
        prompt = self.query_one("#prompt", PromptInput)
        item = self._completion_state.selected
        if item is None:
            # Nothing listed: the prompt's prefix may complete what was typed.
            self._ask_prefix_completion(apply_one=True)
            return
        applied = self._apply_selected_completion(prompt.text)
        if applied is None:
            return
        self._prefix_completion = None
        prompt.text = applied
        cursor = item.cursor_after_apply()
        prompt.cursor_position = cursor
        self._completion_state = self._build_completion_state(prompt.text, cursor=cursor)
        self._refresh_completions()

    def action_completion_next(self) -> None:
        """Select the next prompt completion or move down in the active editor."""
        if isinstance(self.focused, TextArea) and self.focused.id == "sidebar-file-editor-input":
            self.focused.action_cursor_down()
            return
        if isinstance(self.screen, PromptTemplateEditorScreen):
            self.screen.query_one("#prompt-template-editor-input", TextArea).action_cursor_down()
            return
        if isinstance(self.screen, CommandOutputScreen):
            self.screen.action_scroll_down()
            return
        if isinstance(
            self.screen,
            SessionPickerScreen
            | PromptTemplatePickerScreen
            | SkillPickerScreen
            | TreePickerScreen
            | LoginProviderPickerScreen
            | ThemePickerScreen
            | ExtensionsScreen
            | SettingsScreen
            | ModelsScreen
            | ToolsReferenceScreen
            | ChoiceDialog
            | ExtensionSelectScreen
            | LocalBackendPickerScreen
            | LocalBackendScreen
            | LocalChoiceConfirmScreen
            | LocalSearchResultsScreen
            | ProjectTrustScreen,
        ):
            self.screen.action_cursor_down()
            return
        if isinstance(self.screen, ProvidersScreen | ProviderEditScreen | ProviderProbeScreen):
            # The key is the dialog's own, for its focused list or select.
            raise SkipAction
        if not self._completion_state.items:
            if self.action_return_to_blank_prompt():
                return
            self.query_one("#prompt", PromptInput).action_cursor_down()
            return
        self._completion_state = self._completion_state.select_next()
        self._refresh_completions()

    async def action_completion_previous(self) -> None:
        """Select the previous prompt completion or move up in the active editor."""
        if isinstance(self.focused, TextArea) and self.focused.id == "sidebar-file-editor-input":
            self.focused.action_cursor_up()
            return
        if isinstance(self.screen, PromptTemplateEditorScreen):
            self.screen.query_one("#prompt-template-editor-input", TextArea).action_cursor_up()
            return
        if isinstance(self.screen, CommandOutputScreen):
            self.screen.action_scroll_up()
            return
        if isinstance(
            self.screen,
            SessionPickerScreen
            | PromptTemplatePickerScreen
            | SkillPickerScreen
            | TreePickerScreen
            | LoginProviderPickerScreen
            | ThemePickerScreen
            | ExtensionsScreen
            | SettingsScreen
            | ModelsScreen
            | ToolsReferenceScreen
            | ChoiceDialog
            | ExtensionSelectScreen
            | LocalBackendPickerScreen
            | LocalBackendScreen
            | LocalChoiceConfirmScreen
            | LocalSearchResultsScreen
            | ProjectTrustScreen,
        ):
            self.screen.action_cursor_up()
            return
        if isinstance(self.screen, ProvidersScreen | ProviderEditScreen | ProviderProbeScreen):
            # The key is the dialog's own, for its focused list or select.
            raise SkipAction
        if not self._completion_state.items:
            if await self.action_edit_queued_message():
                return
            if self.action_recall_previous_prompt():
                return
            self.query_one("#prompt", PromptInput).action_cursor_up()
            return
        self._completion_state = self._completion_state.select_previous()
        self._refresh_completions()

    def action_recall_previous_prompt(self) -> bool:
        """Recall the most recent submitted prompt into an empty prompt input."""
        prompt = self.query_one("#prompt", PromptInput)
        # Only recall into an empty input so an accidental Up press does not
        # erase a prompt the user is still writing.
        if prompt.text.strip() or not self._prompt_history:
            return False
        previous_prompt = self._prompt_history[-1]
        prompt.text = previous_prompt
        prompt.move_cursor(_text_end_location(previous_prompt))
        # Remember where we entered history from so Down can return to it.
        self._prompt_history_return_value = ""
        self._completion_state = self._build_completion_state(prompt.text)
        self._refresh_completions()
        return True

    def action_return_to_blank_prompt(self) -> bool:
        """Return to the blank prompt after recalling a previous one.

        Only works if the current text is exactly what was recalled: if the
        user has edited it, Down should not erase their work.
        """
        prompt = self.query_one("#prompt", PromptInput)
        if not self._prompt_history:
            return False
        if prompt.text != self._prompt_history[-1]:
            return False
        if prompt.cursor_location != _text_end_location(prompt.text):
            return False
        return_value = self._prompt_history_return_value
        if return_value is None:
            return False
        prompt.text = return_value
        prompt.move_cursor(_text_end_location(return_value))
        self._prompt_history_return_value = None
        self._completion_state = self._build_completion_state(prompt.text)
        self._refresh_completions()
        return True

    async def action_edit_queued_message(self) -> bool:
        """Move the latest queued message back into the prompt for editing."""
        if not self.state.running and not self._has_held_prompts():
            return False
        prompt = self.query_one("#prompt", PromptInput)
        if prompt.text.strip():
            return False

        message = await self._pop_latest_queued_message()
        if not message:
            return False
        prompt.text = message
        prompt.move_cursor(_text_end_location(message))
        self._sync_queue_state()
        self._completion_state = self._build_completion_state(prompt.text)
        self._refresh()
        return True

    async def action_edit_queued_follow_up(self) -> bool:
        """Move the latest queued message back into the prompt for editing."""
        return await self.action_edit_queued_message()

    async def _pop_latest_queued_message(self) -> str | None:
        """Pop the latest held prompt, or queued follow-up or steering message."""
        # Held prompts were submitted after anything the session queued.
        for index in range(len(self._held_prompts) - 1, -1, -1):
            held = self._held_prompts[index]
            if held.source == "interactive":
                del self._held_prompts[index]
                return held.text
        if self._queueing_prompt is not None:
            # It is being offered to the session, which will queue it or hand
            # it back. Taking it now as well would deliver it twice.
            return None

        return (
            await self.client.pop_latest_follow_up_message()
            or await self.client.pop_latest_steering_message()
            or None
        )

    def action_open_command_palette(self) -> None:
        """Open the slash-command palette in the prompt."""
        prompt = self.query_one("#prompt", PromptInput)
        prompt.focus()
        prompt.text = "/"
        prompt.move_cursor((0, 1))
        self._completion_state = self._build_completion_state(prompt.text)
        self._refresh_completions()

    def action_open_session_picker(self) -> None:
        """Open local sessions immediately, then load other projects."""
        if self.state.running:
            self._notify(f"{BRANDING.product_name} is already working. Press Escape to cancel.")
            return
        if not self.session_state.can("sessions"):
            self._notify("No sessions found.")
            return
        picker = SessionPickerScreen(
            (),
            local_cwd=Path(self.session_state.cwd),
            theme=self.tui_settings.resolved_theme,
            loading_other_projects=True,
            current_project_loaded=False,
        )
        self.push_screen(picker, callback=self._handle_session_picker_result)
        self.run_worker(self._refresh_open_session_picker(picker), exclusive=False)

    async def _refresh_open_session_picker(self, picker: SessionPickerScreen) -> None:
        """Load session indexes without blocking Textual's event loop."""
        try:
            local_records = await self.client.list_sessions("local")
        except Exception as exc:  # noqa: BLE001 - still attempt the global index
            if self.screen is picker:
                self._notify(f"Could not load current project sessions: {exc}", severity="warning")
        else:
            if not await self._wait_for_open_session_picker(picker):
                return
            picker.update_records(local_records, loading_other_projects=True)

        try:
            records = await self.client.list_sessions("all")
            archived_records = await self.client.list_sessions("archived")
        except Exception as exc:  # noqa: BLE001 - keep local sessions usable
            if self.screen is picker:
                picker.finish_loading()
                self._notify(f"Could not load other projects: {exc}", severity="warning")
            return
        # A state fed by events has no listing but the one it is given, and
        # `/resume` completes its argument from it.
        self.session_state.note_sessions(tuple(records))
        if await self._wait_for_open_session_picker(picker):
            picker.update_records(records, archived_records=archived_records)

    async def _wait_for_open_session_picker(self, picker: SessionPickerScreen) -> bool:
        """Wait until this picker is mounted, or report that it was closed."""
        if self.screen is not picker:
            return False
        while not picker.is_mounted:
            await asyncio.sleep(0)
            if self.screen is not picker:
                return False
        return True

    def _open_prompt_template_picker(self) -> None:
        self.push_screen(
            PromptTemplatePickerScreen(self.session_state.prompt_templates),
            callback=self._handle_prompt_template_picker_result,
        )

    async def _handle_prompt_template_picker_result(
        self, result: PromptTemplatePickerResult | None
    ) -> None:
        prompt = self.query_one("#prompt", PromptInput)
        prompt.focus()
        if result is None:
            return
        if result.action == "edit":
            try:
                content = await self.client.read_resource_file(str(result.template.path))
                source = content.decode("utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                self._notify(f"Could not read /{result.template.name}: {exc}", severity="error")
                self._open_prompt_template_picker()
                return
            self._open_prompt_template_editor(result.template, source, content)
            return
        invocation = f"/{result.template.name}"
        prompt.text = invocation
        prompt.move_cursor(_text_end_location(invocation))
        self._completion_state = self._build_completion_state(invocation)
        self._refresh_completions()

    def _open_prompt_template_editor(
        self, template: PromptTemplate, source: str, shown: bytes
    ) -> None:
        """Edit `source`; `shown` is what the file held when it was read."""
        self.push_screen(
            PromptTemplateEditorScreen(template, source),
            callback=lambda edited: self._handle_prompt_template_edit(template, edited, shown),
        )

    def _handle_prompt_template_edit(
        self, template: PromptTemplate, source: str | None, shown: bytes
    ) -> None:
        if source is None:
            self._open_prompt_template_picker()
            return
        self.run_worker(self._save_prompt_template_edit(template, source, shown), exclusive=False)

    async def _save_prompt_template_edit(
        self, template: PromptTemplate, source: str, shown: bytes
    ) -> None:
        try:
            await self.client.save_resource_file(
                str(template.path), source.encode("utf-8"), expected=shown
            )
        except OSError as exc:
            self._notify(f"Could not save /{template.name}: {exc}", severity="error")
            # The editor was closed to save: it opens again on what was typed.
            self._open_prompt_template_editor(template, source, shown)
            return

        try:
            await self.client.reload()
        except Exception as exc:  # noqa: BLE001 - saved file remains valid; surface reload errors
            self._notify(
                f"Saved /{template.name}, but could not reload resources: {exc}",
                severity="error",
            )
        else:
            self.state.set_skills(self.session_state.skills)
            self._completion_state = self._build_completion_state("")
            self._refresh()
            self._notify(f"Saved /{template.name} and reloaded resources.")
        self._open_prompt_template_picker()

    def _open_skills_picker(self) -> None:
        """Open loaded-skill discovery."""
        self.push_screen(
            SkillPickerScreen(self.session_state.skills, theme=self.tui_settings.resolved_theme),
            callback=self._handle_skill_picker_result,
        )

    def _handle_skill_picker_result(self, result: SkillPickerResult | None) -> None:
        prompt = self.query_one("#prompt", PromptInput)
        if result is None:
            prompt.text = ""
        elif result.action == "insert":
            prompt.text = f"/skill:{result.skill.name}"
        else:
            prompt.text = ""
            self.state.add_item(
                "status",
                f"Skill: {result.skill.name} (not added to context)\n{result.skill.content}",
            )
            self._refresh()
        prompt.move_cursor(_text_end_location(prompt.text))
        prompt.focus()

    async def action_cycle_thinking(self) -> None:
        """Cycle the active thinking mode."""
        await self._cycle_thinking_level()

    async def action_cycle_model(self) -> None:
        """Cycle forward through starred models."""
        await self._cycle_model(reverse=False)

    async def action_cycle_model_reverse(self) -> None:
        """Cycle backward through starred models."""
        await self._cycle_model(reverse=True)

    async def _cycle_model(self, *, reverse: bool) -> None:
        if self.state.running:
            self._notify(f"{BRANDING.product_name} is already working. Press Escape to cancel.")
            return
        await self._cycle_scoped_model(reverse=reverse)

    def action_toggle_tool_results(self) -> None:
        """Toggle inline tool result details without rebuilding unrelated history."""
        self.state.toggle_tool_results()
        self.run_worker(self._update_tool_results_visibility(), exclusive=False)

    async def _update_tool_results_visibility(self) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        await transcript.update_tool_results_visibility(
            self.state,
            theme=self.tui_settings.resolved_theme,
        )

    def action_toggle_sidebar(self) -> None:
        """Toggle sidebar visibility for this session."""
        self._toggle_sidebar_visibility()

    def action_page_transcript_up(self) -> None:
        """Scroll the transcript up one page while the prompt keeps focus."""
        transcript = self.query_one("#transcript", TranscriptView)
        if transcript.display:
            transcript.action_page_up()

    def action_page_transcript_down(self) -> None:
        """Scroll the transcript down one page while the prompt keeps focus."""
        transcript = self.query_one("#transcript", TranscriptView)
        if transcript.display:
            transcript.action_page_down()

    def action_suspend_process(self) -> None:
        """Suspend tau to the shell as the terminal's own ctrl+z would.

        ``App.suspend`` restores the terminal first and re-enters application
        mode once the process continues (``fg`` sends SIGCONT), then publishes
        ``app_resume_signal`` for the redraw. SIGTSTP goes to the whole process
        group, as the tty sends it in cooked mode: a launcher such as
        ``uv run tau`` and any tool subprocess stop with tau, so the shell sees
        the job stopped. Its default action stops tau here, inside the
        ``with``; Textual's own SIGTSTP handler is set aside meanwhile because a
        launcher that forwards SIGTSTP would otherwise trip that handler again
        after ``fg`` and stop tau a second time. A turn in flight pauses with
        the process and carries on after ``fg``.
        """
        driver = self._driver
        if _WINDOWS or driver is None or not driver.can_suspend:
            self._notify("Suspend (ctrl+z) is not supported in this terminal.")
            return
        self._suspended_while_working = self._is_working()
        with self.suspend():
            handler = signal.signal(signal.SIGTSTP, signal.SIG_DFL)
            try:
                os.kill(0, signal.SIGTSTP)
            finally:
                signal.signal(signal.SIGTSTP, handler)

    def _on_resumed_from_suspend(self, _app: App[None]) -> None:
        """Redraw everything after ``fg``; the shell owned the screen meanwhile."""
        self.refresh(repaint=True, layout=True)
        if self._suspended_while_working:
            self._suspended_while_working = False
            self._notify("Resumed; the turn in flight was paused while suspended.")

    def action_toggle_thinking(self) -> None:
        """Toggle thinking-token display in the transcript."""
        self.state.toggle_thinking()
        transcript = self.query_one("#transcript", TranscriptView)
        transcript.update_thinking_visibility(
            self.state,
            theme=self.tui_settings.resolved_theme,
        )
        self._apply_activity_indicator()

    def _handle_session_picker_result(self, session_id: str | None) -> None:
        if session_id is None:
            return
        self.run_worker(self._resume_session(session_id), exclusive=False)

    async def _archive_session_record(
        self, record: SessionCompletionRecord, picker: SessionPickerScreen
    ) -> None:
        """Persist a session archive and update the open picker."""
        if not self.session_state.can("archive_session"):
            self._notify("This session manager does not support archiving.", severity="warning")
            return
        try:
            archived = await self.client.archive_session(record.id)
        except Exception as exc:  # noqa: BLE001 - surface filesystem failures in the TUI
            self._notify(f"Could not archive session: {exc}", severity="error")
            return
        if archived:
            await picker._remove_records(record.cwd, record.id)
            self._notify(f"Archived session: {record.id}")

    async def _archive_session_project(self, cwd: Path, picker: SessionPickerScreen) -> None:
        """Persist a project archive and update the open picker."""
        if not self.session_state.can("archive_project"):
            self._notify("This session manager does not support archiving.", severity="warning")
            return
        try:
            archived = await self.client.archive_project(cwd)
        except Exception as exc:  # noqa: BLE001 - surface filesystem failures in the TUI
            self._notify(f"Could not archive project: {exc}", severity="error")
            return
        if archived:
            await picker._remove_records(cwd)
            self._notify(f"Archived project: {_short_path(Path(cwd))}")

    async def _unarchive_session_record(
        self, record: SessionCompletionRecord, picker: SessionPickerScreen
    ) -> None:
        """Persist a session restore and update the open picker."""
        if not self.session_state.can("unarchive_session"):
            self._notify("This session manager does not support restoring.", severity="warning")
            return
        try:
            restored = await self.client.unarchive_session(record.id)
        except Exception as exc:  # noqa: BLE001 - surface filesystem failures in the TUI
            self._notify(f"Could not restore session: {exc}", severity="error")
            return
        if restored:
            await picker._restore_records(record.cwd, record.id)
            self._notify(f"Restored session: {record.id}")

    async def _restore_and_resume_session(
        self, record: SessionCompletionRecord, picker: SessionPickerScreen
    ) -> None:
        """Restore an archived session, then resume it from the picker."""
        if not self.session_state.can("unarchive_session"):
            picker.resuming = False
            self._notify("This session manager does not support restoring.", severity="warning")
            return
        try:
            restored = await self.client.unarchive_session(record.id)
        except Exception as exc:  # noqa: BLE001 - surface filesystem failures in the TUI
            picker.resuming = False
            self._notify(f"Could not restore session: {exc}", severity="error")
            return
        if not restored:
            picker.resuming = False
            self._notify(f"Session is no longer archived: {record.id}", severity="warning")
            return
        if self.screen is picker:
            picker.dismiss(record.id)
            return
        # The picker closed, or something opened over it, while restoring:
        # keep the restore, but resume nothing the user has moved on from.
        picker.resuming = False
        if picker.is_attached:
            await picker._restore_records(record.cwd, record.id)
        self._notify(f"Restored session: {record.id}")

    async def _unarchive_session_project(self, cwd: Path, picker: SessionPickerScreen) -> None:
        """Persist a project restore and update the open picker."""
        if not self.session_state.can("unarchive_project"):
            self._notify("This session manager does not support restoring.", severity="warning")
            return
        try:
            restored = await self.client.unarchive_project(cwd)
        except Exception as exc:  # noqa: BLE001 - surface filesystem failures in the TUI
            self._notify(f"Could not restore project: {exc}", severity="error")
            return
        if restored:
            await picker._restore_records(cwd)
            self._notify(f"Restored project: {_short_path(Path(cwd))}")

    async def _resume_session(self, session_id: str) -> None:
        if self._active_prompt_run_id is not None or self._has_held_prompts():
            # The session refuses to be replaced while its agent runs. A run
            # that is between agent runs or settling still owns it, and held
            # prompts were written for it, not for the session resumed.
            self._notify(
                f"Error: Cannot resume while {BRANDING.product_name} is working. "
                "Press Escape to interrupt and wait for it to finish.",
                severity="error",
            )
            return
        try:
            previous_cwd = Path(self.session_state.cwd).resolve()
            resume_message = await self.client.resume(session_id)
            await self._reload_session_themes()
            self.state.clear()
            self.state.set_skills(self.session_state.skills)
            self._load_session_messages_from_session()
            current_cwd = Path(self.session_state.cwd).resolve()
            if current_cwd != previous_cwd:
                resume_message = f"{resume_message} ({_short_path(current_cwd)})"
            self._notify(resume_message)
        except Exception as exc:  # noqa: BLE001 - surface command failures in the TUI
            self._notify(f"Error: {exc}", severity="error")
        self._refresh()

    async def _open_tree_picker(self) -> None:
        if self._is_agent_or_queue_active():
            self._notify(TREE_RUNNING_MESSAGE, severity="warning")
            return
        if not self.session_state.can("tree_choices"):
            self._notify("Session tree is not available.", severity="warning")
            return
        try:
            choices = await self.client.tree_choices()
        except Exception as exc:  # noqa: BLE001 - surface command failures in the TUI
            self._notify(f"Error: {exc}", severity="error")
            return
        if not choices:
            self._notify("No session entries are available for branching.", severity="warning")
            return
        self.push_screen(
            TreePickerScreen(
                choices,
                theme=self.tui_settings.resolved_theme,
                on_label_change=self._set_tree_label,
                tool_calls_key=self.tui_settings.keybindings.toggle_tool_results,
            ),
            callback=self._handle_tree_picker_result,
        )

    async def _set_tree_label(self, entry_id: str, label: str | None) -> float:
        if not self.session_state.can("set_label"):
            raise RuntimeError("Session labels are not available.")
        timestamp = await self.client.set_label(entry_id, label)
        self._notify("Label cleared." if label is None else f"Label set to [{label}].")
        return timestamp

    def _handle_tree_picker_result(self, result: TreePickerResult | None) -> None:
        if result is None:
            return
        self.run_worker(
            self._branch_to_tree_entry(
                result.entry_id,
                summarize=result.summarize,
                custom_instructions=result.custom_instructions,
            ),
            exclusive=False,
        )

    async def _branch_to_tree_entry(
        self,
        entry_id: str,
        *,
        summarize: bool,
        custom_instructions: str | None = None,
    ) -> None:
        if self._is_agent_or_queue_active():
            self._notify(TREE_RUNNING_MESSAGE, severity="warning")
            return
        if not self.session_state.can("branch_to_entry"):
            self._notify("Session tree is not available.", severity="warning")
            return
        try:
            if summarize:
                self.state.clear()
                self.state.add_item("status", "Summarizing branch…")
                self._refresh()

            result: object = await self.client.branch_to_entry(
                entry_id,
                summarize=summarize,
                custom_instructions=custom_instructions,
            )
            self.state.clear()
            self.state.set_skills(self.session_state.skills)
            self._load_session_messages_from_session()
            if isinstance(result, SessionTreeBranchResult):
                if result.input_prefill is not None:
                    prompt = self.query_one("#prompt", PromptInput)
                    prompt.value = result.input_prefill
                    prompt.move_cursor(_text_end_location(result.input_prefill))
                    prompt.focus()
                self._notify(result.message)
            elif isinstance(result, str):
                self._notify(result)
        except Exception as exc:  # noqa: BLE001 - surface command failures in the TUI
            self._notify(f"Error: {exc}", severity="error")
        self._refresh()

    async def _new_session(self) -> None:
        self._cancel_active_prompt(notify=False, interrupt=True)
        if not self.session_state.can("new_session"):
            self._notify("Session manager is not available.")
            return
        try:
            await self.client.new_session()
            await self._reload_session_themes()
            self.state.clear()
            self.state.set_skills(self.session_state.skills)
            self._load_session_messages_from_session()
        except Exception as exc:  # noqa: BLE001 - surface command failures in the TUI
            self._notify(f"Error: {exc}", severity="error")
        self._refresh()

    def _apply_selected_completion(self, value: str) -> str | None:
        item = self._completion_state.selected
        if item is None:
            return None
        return item.apply(value)

    def _append_command_message(
        self,
        command_text: str,
        message: str,
        *,
        system_prompt_inspection: SystemPromptInspection | None = None,
    ) -> None:
        """Append non-persistent command output to the visible transcript."""
        is_system_prompt = command_text.split(maxsplit=1)[0].casefold() == "/system"
        separator = "\n\n" if is_system_prompt else "\n"
        title = _command_output_title(command_text)
        if is_system_prompt:
            title = f"### {title}"
        self.state.add_item(
            "status",
            f"{title}{separator}{message}",
            system_prompt=is_system_prompt,
            system_prompt_sources=(
                system_prompt_inspection.sources if system_prompt_inspection is not None else None
            ),
        )

    async def _probe_model_window(self, command_text: str, model: str) -> None:
        """Run `/model-probe` off the key handler: loading a model can take minutes."""
        self._append_command_message(
            command_text, f"Asking the server about {model}; loading it can take a few minutes."
        )
        self._refresh()
        try:
            message = await self.client.probe_model_window(model)
        except Exception as exc:  # noqa: BLE001 - surface command failures in the TUI
            message = f"Could not probe {model}: {exc}"
        self._append_command_message(command_text, message)
        self._refresh()

    def _show_command_message(self, command_text: str, message: str) -> None:
        self.push_screen(
            CommandOutputScreen(
                _command_output_title(command_text),
                message,
                theme=self.tui_settings.resolved_theme,
                auto_copy_selection=command_text.strip().split(maxsplit=1)[0] == "/session",
            )
        )

    def _refuses_login(self) -> bool:
        """Say so, and return True, when the session would refuse a login.

        Asked before a dialog opens, so that a subscription login's browser
        flow is not run only for the session to refuse what it got.
        """
        if self.session_state.saves_provider_settings:
            return False
        self._notify(LOGIN_REFUSED_MESSAGE, severity="error")
        return True

    def _open_login_picker(self, *, highlight: LoginChoice | None = None) -> None:
        """Open the login flow's provider list, on `highlight` when going back to it."""
        if self._refuses_login():
            return
        self.push_screen(
            LoginProviderPickerScreen(
                _login_choices(BUILTIN_PROVIDER_CATALOG),
                theme=self.tui_settings.resolved_theme,
                highlight=highlight,
            ),
            callback=self._handle_login_provider_result,
        )

    def _handle_login_provider_result(self, choice: LoginChoice | None) -> None:
        if choice is None:
            return

        def back() -> None:
            self._open_login_picker(highlight=choice)

        if choice.method == "custom":
            self._open_custom_provider_login(back=back)
        else:
            self._open_login(choice.provider_name, method=choice.method, back=back)

    def _open_custom_provider_login(self, *, back: Callable[[], None] | None = None) -> None:
        """Open the custom provider form; `back` reopens the step it came from."""
        if self._refuses_login():
            return
        self.push_screen(
            CustomProviderLoginScreen(
                theme=self.tui_settings.resolved_theme, can_go_back=back is not None
            ),
            callback=lambda result: self._handle_custom_provider_login_result(result, back=back),
        )

    async def _handle_custom_provider_login_result(
        self,
        result: CustomProviderLoginResult | _LoginFlowAction | None,
        *,
        back: Callable[[], None] | None = None,
    ) -> None:
        if result is _LoginFlowAction.BACK:
            if back is not None:
                back()
            return
        if result is None:
            return
        try:
            # The session keeps the provider in its home, which is not this
            # process's when the TUI is attached to a served session.
            await self.client.save_custom_provider(
                CustomProviderLogin(
                    provider_name=result.provider_name,
                    display_name=result.display_name,
                    base_url=result.base_url,
                    api_key_env=result.api_key_env,
                    models=result.models,
                    default_model=result.default_model,
                    api_key=result.api_key,
                )
            )
            await self.client.set_provider(result.provider_name, persist_default=False)
        except Exception as exc:  # noqa: BLE001 - surface login failures in the TUI
            self._notify(f"Could not save custom provider: {exc}", severity="error")
            return
        self._notify(f"Saved custom provider {result.display_name}.")
        self._refresh()

    def _open_login(
        self,
        provider_name: str,
        *,
        method: str | None = None,
        back: Callable[[], None] | None = None,
    ) -> None:
        """Open the sign-in step for a provider; `back` reopens the step it came from."""
        if self._refuses_login():
            return
        entry = builtin_provider_entry(provider_name)
        if entry is None:
            self._notify(f"Unknown provider: {provider_name}", severity="error")
            return
        use_oauth = method == "subscription" or (
            method is None and "api_key" not in entry.auth_methods
        )
        if use_oauth and get_oauth_provider(entry.name) is not None:
            login = None
            if entry.name == "openai-codex":

                async def login(callbacks: OAuthLoginCallbacks) -> OAuthCredential:
                    return await login_openai_codex(
                        on_auth=callbacks.on_auth,
                        on_prompt=callbacks.on_prompt,
                        on_manual_code_input=callbacks.on_manual_code_input,
                        on_progress=callbacks.on_progress,
                    )

            self.push_screen(
                OAuthLoginScreen(
                    entry,
                    theme=self.tui_settings.resolved_theme,
                    login=login,
                    can_go_back=back is not None,
                ),
                callback=lambda credential: self._handle_oauth_login_navigation_result(
                    entry, credential, back=back
                ),
            )
            return
        self.push_screen(
            LoginScreen(
                entry, theme=self.tui_settings.resolved_theme, can_go_back=back is not None
            ),
            callback=lambda api_key: self._handle_api_key_login_navigation_result(
                entry, api_key, back=back
            ),
        )

    async def _handle_api_key_login_navigation_result(
        self,
        entry: ProviderCatalogEntry,
        result: str | _LoginFlowAction | None,
        *,
        back: Callable[[], None] | None = None,
    ) -> None:
        if result is _LoginFlowAction.BACK:
            if back is not None:
                back()
        else:
            await self._handle_login_result(entry, result)

    async def _handle_login_result(self, entry: ProviderCatalogEntry, api_key: str | None) -> None:
        if api_key is None:
            return
        if entry.credential_name is None:
            self._notify(
                f"Provider {entry.name} does not support saved credentials.",
                severity="error",
            )
            return
        try:
            await self.client.save_api_key_login(entry.name, api_key)
        except Exception as exc:  # noqa: BLE001 - surface login failures in the TUI
            self._notify(f"Could not save login: {exc}", severity="error")
            return
        try:
            await self.client.set_provider(entry.name, persist_default=False)
        except Exception as exc:  # noqa: BLE001 - the login is kept; say what failed
            self._notify(
                f"Saved login for {entry.display_name}, but could not switch to it: {exc}",
                severity="error",
            )
            self._refresh()
            return
        self._notify(f"Saved login for {entry.display_name}.")
        self._refresh()

    async def _handle_oauth_login_navigation_result(
        self,
        entry: ProviderCatalogEntry,
        result: OAuthCredential | _LoginFlowAction | None,
        *,
        back: Callable[[], None] | None = None,
    ) -> None:
        if result is _LoginFlowAction.BACK:
            if back is not None:
                back()
        else:
            await self._handle_oauth_login_result(entry, result)

    async def _handle_oauth_login_result(
        self,
        entry: ProviderCatalogEntry,
        credential: OAuthCredential | None,
    ) -> None:
        if credential is None:
            return
        if entry.credential_name is None:
            self._notify(
                f"Provider {entry.name} does not support saved credentials.",
                severity="error",
            )
            return
        try:
            # The browser flow ran here, where the browser is; the credential
            # it got is kept in the session's home.
            await self.client.save_oauth_login(entry.name, credential)
        except Exception as exc:  # noqa: BLE001 - surface login failures in the TUI
            self._notify(f"Could not save login: {exc}", severity="error")
            return
        try:
            await self.client.set_provider(entry.name, persist_default=False)
        except Exception as exc:  # noqa: BLE001 - the login is kept; say what failed
            self._notify(
                f"Saved login for {entry.display_name}, but could not switch to it: {exc}",
                severity="error",
            )
            self._refresh()
            return
        self._notify(f"Saved login for {entry.display_name}.")
        self._refresh()

    async def _open_logout_picker(self) -> None:
        try:
            names = await self.client.stored_credential_names()
        except Exception as exc:  # noqa: BLE001 - surface logout failures in the TUI
            self._notify(f"Could not list stored credentials: {exc}", severity="error")
            return
        providers = _stored_credential_providers(BUILTIN_PROVIDER_CATALOG, names)
        providers += _stored_custom_providers(BUILTIN_PROVIDER_CATALOG, names)
        if not providers:
            self._notify(NO_STORED_CREDENTIALS_MESSAGE, severity="warning")
            return
        self.push_screen(
            LoginProviderPickerScreen(
                [
                    LoginChoice(
                        _login_provider_label(provider), provider.name, provider.display_name
                    )
                    for provider in providers
                ],
                theme=self.tui_settings.resolved_theme,
                title="Log out",
            ),
            callback=self._handle_logout_provider_result,
        )

    async def _handle_logout_provider_result(self, choice: LoginChoice | None) -> None:
        if choice is not None:
            await self._logout(choice.provider_name)

    async def _logout(self, provider_name: str) -> None:
        # A name that is no built-in provider's may be a custom provider the
        # session's home defines, which only the session can tell.
        entry = builtin_provider_entry(provider_name) or _custom_provider_entry(provider_name)

        if entry.credential_name is None:
            self._notify(NO_STORED_CREDENTIALS_MESSAGE, severity="warning")
            return

        try:
            outcome = await self.client.forget_login(entry.name)
        except Exception as exc:  # noqa: BLE001 - surface logout failures in the TUI
            self._notify(f"Could not log out: {exc}", severity="error")
            return
        if not outcome.removed:
            if builtin_provider_entry(provider_name) is None:
                await self._notify_unknown_logout(provider_name)
            else:
                self._notify(NO_STORED_CREDENTIALS_MESSAGE, severity="warning")
            return

        if entry.kind == "openai-codex":
            message = f"Logged out of {entry.display_name}."
        else:
            message = (
                f"Removed stored API key for {entry.display_name}. "
                "Environment variables and providers.json config are unchanged."
            )
        if outcome.reload_error is None:
            self._notify(message)
        else:
            # The session kept its provider as it was built, with the key it
            # held, which may be the one just removed.
            failure = outcome.reload_error.rstrip(".")
            self._notify(
                f"{message} Provider settings could not be reloaded: {failure}. "
                "This session keeps using its provider's key until you switch provider "
                "or restart.",
                severity="warning",
            )
        self._refresh()

    async def _notify_unknown_logout(self, provider_name: str) -> None:
        """Say that nothing is stored under `provider_name`, and what is."""
        try:
            names = await self.client.stored_credential_names()
        except Exception:  # noqa: BLE001 - the listing only helps the message
            names = ()
        removable = _stored_credential_providers(BUILTIN_PROVIDER_CATALOG, names)
        removable += _stored_custom_providers(BUILTIN_PROVIDER_CATALOG, names)
        listing = ", ".join(provider.name for provider in removable) or "none"
        self._notify(
            f"Unknown logout provider: {provider_name}\nStored credentials: {listing}",
            severity="warning",
        )

    def _available_model_choices(self) -> tuple[ModelChoice, ...]:
        return self.session_state.available_model_choices

    def _open_local_backend_picker(self) -> None:
        """Open the generic local-backend chooser and require confirmation."""
        registry = getattr(self.client.frontend_host, "local_backend_registry", None)
        if registry is None:
            self._notify("Local backend controls are unavailable.", severity="warning")
            return
        self.push_screen(
            LocalBackendPickerScreen(registry, theme=self.tui_settings.resolved_theme),
            callback=self._handle_local_backend_picker_result,
        )

    def _handle_local_backend_picker_result(self, backend_id: str | None) -> None:
        # Screen.dismiss() invokes its result callback before popping the screen.
        # Defer the transition so the picker cannot pop the backend screen that
        # this callback opens.
        self.call_later(self._finish_local_backend_picker, backend_id)

    def _finish_local_backend_picker(self, backend_id: str | None) -> None:
        self._restore_prompt_focus()
        if backend_id is None:
            return
        registry = getattr(self.client.frontend_host, "local_backend_registry", None)
        if registry is None or registry.effective(backend_id) is None:
            self._notify("The selected local backend is no longer available.", severity="warning")
            return
        self.push_screen(
            LocalBackendScreen(
                registry,
                backend_id,
                theme=self.tui_settings.resolved_theme,
                on_use=self._use_local_model,
                notify_callback=self._notify_local_backend,
                is_idle=lambda: not self._is_agent_or_queue_active(),
            )
        )

    def _restore_prompt_focus(self) -> None:
        with suppress(NoMatches):
            self.query_one("#prompt", PromptInput).focus()

    def _notify_local_backend(self, message: str, level: str) -> None:
        severity: Literal["information", "warning", "error"] = {
            "info": "information",
            "warning": "warning",
            "error": "error",
        }.get(level, "information")  # type: ignore[assignment]
        self._notify(message, severity=severity)

    async def _use_local_model(self, provider_id: str, model_id: str) -> None:
        if self._is_agent_or_queue_active():
            self._notify(
                f"{BRANDING.product_name} is still working. Press "
                "Escape to interrupt before switching models.",
                severity="warning",
            )
            return
        await self._switch_model(ModelChoice(provider_name=provider_id, model=model_id))

    def _open_tools_reference(self) -> None:
        """Open a read-only view of tools from the active session."""
        self.push_screen(
            ToolsReferenceScreen(
                self.session_state.tools,
                extension_sources=self.session_state.extension_tool_sources or {},
                theme=self.tui_settings.resolved_theme,
            )
        )

    def _open_providers_screen(self) -> None:
        """Open the providers screen, which edits the session's home through its client."""
        if self._is_session_running():
            self._notify("Providers can be changed only between runs.", severity="warning")
            return
        self.push_screen(
            ProvidersScreen(
                self.client,
                theme=self.tui_settings.resolved_theme,
                add_provider=self._open_custom_provider_login,
            )
        )

    def _open_extensions_screen(self) -> None:
        """Open the screen that switches the user's extensions off and on."""
        if self._is_session_running():
            self._notify("Extensions can be switched only between runs.", severity="warning")
            return
        self.push_screen(
            ExtensionsScreen(
                self.session_state.available_extensions,
                theme=self.tui_settings.resolved_theme,
                on_apply=self._apply_extension_changes,
            )
        )

    async def _apply_extension_changes(self, changes: Mapping[str, bool]) -> ExtensionsApplied:
        """Switch each extension as `/extensions on|off` would, then reload once.

        Reports the extensions that were not switched, each with the reason,
        so the screen can keep them marked, and the extensions as they are
        afterwards. Each is switched on its own, so one refused leaves the
        others switched. An extension already in the wanted state, switched
        elsewhere, counts as switched: success is read from the session's
        state, not from the command's words.
        """
        failed: dict[str, str] = {}
        switched: dict[str, bool] = {}
        for name, enabled in changes.items():
            try:
                command = await self.client.handle_command(
                    f"/extensions {'on' if enabled else 'off'} {name}"
                )
            except Exception as exc:  # noqa: BLE001 - one refusal leaves the others
                failed[name] = str(exc) or type(exc).__name__
                continue
            now = {choice.name: choice.enabled for choice in self._extension_choices()}
            if command.reload_requested or now.get(name) == enabled:
                switched[name] = enabled
            else:
                failed[name] = command.message or "not switched"
        for name, reason in failed.items():
            self._notify(f"Could not switch {name}: {reason}", severity="warning")
        if not switched:
            self._refresh()
            return ExtensionsApplied(failed, self._extension_choices())
        words = ["/extensions"]
        parts = []
        for state in ("off", "on"):
            names = [name for name, enabled in switched.items() if enabled == (state == "on")]
            if names:
                words += [state, *names]
                parts.append(f"Switched {state}: {', '.join(names)}.")
        text = " ".join(words)
        message = " ".join(parts)
        self._notify(message)
        try:
            summary = await self.client.reload()
        except Exception as exc:  # noqa: BLE001 - the switches are saved all the same
            reload_message = f"Could not reload: {exc}"
            self._notify(
                f"{reload_message} The switches apply from the next reload.", severity="error"
            )
            message = f"{message}\n{reload_message}" if message else reload_message
        else:
            await self._reload_session_themes()
            message = with_reload_summary(message, format_reload_summary(summary))
        self._append_command_message(text, message)
        self._refresh()
        return ExtensionsApplied(failed, self._extension_choices())

    def _extension_choices(self) -> tuple[ExtensionChoice, ...]:
        """The session's extensions as they are now, or none if it cannot say."""
        try:
            return tuple(self.session_state.available_extensions)
        except Exception:  # noqa: BLE001 - a state read must not lose the outcome
            return ()

    def _open_models_dialog(self) -> None:
        """Open the Models dialog."""
        choices = self._available_model_choices()
        starred = self.session_state.scoped_model_choices
        if not choices and not starred and not self.session_state.has_stale_active_model:
            self._notify(
                "No configured providers are usable. Run /login to set up a provider.",
                severity="warning",
            )
            return
        dialog = ModelsScreen(
            choices,
            starred=starred,
            current=ModelChoice(
                provider_name=self.session_state.provider_name, model=self.session_state.model
            ),
            theme=self.tui_settings.resolved_theme,
            save_star=self._save_star,
            save_thinking_default=self._save_thinking_default,
        )
        dialog.on_first_refresh = lambda: self._start_models_dialog_refresh(dialog)
        self.push_screen(dialog, callback=lambda choice: self._handle_models_result(dialog, choice))

    def _start_models_dialog_refresh(self, dialog: ModelsScreen) -> None:
        if dialog in self.screen_stack:
            dialog.refresh_worker = self.run_worker(
                self._refresh_open_models_dialog(dialog), exclusive=False
            )

    async def _refresh_open_models_dialog(self, dialog: ModelsScreen) -> None:
        """Read the models' settings, then refresh the catalogs and read them all again."""
        await self._describe_into(dialog)
        if dialog not in self.screen_stack or not self.session_state.can("refresh_model_catalogs"):
            return
        try:
            await self.client.refresh_model_catalogs()
        except Exception as error:  # noqa: BLE001 - the cached list stays usable
            if dialog in self.screen_stack:
                self._notify(f"Could not refresh model catalogs: {error}", severity="warning")
            return
        if dialog not in self.screen_stack or not dialog.is_mounted:
            return
        dialog.update_choices(
            self._available_model_choices(), self.session_state.scoped_model_choices
        )
        # A refreshed catalog can change any model's limits and levels, not only new ones'.
        await self._describe_into(dialog)

    async def _describe_into(self, dialog: ModelsScreen) -> None:
        """Give the dialog what the session says of its models, or say it cannot."""
        if not dialog.choices:
            return
        try:
            infos = await self.client.describe_models(dialog.choices)
        except Exception as error:  # noqa: BLE001 - the list works without the pane's facts
            if dialog in self.screen_stack and dialog.is_mounted:
                self._notify(f"Could not read the models' settings: {error}", severity="warning")
                dialog.settings_unread(can_star=self.session_state.can("toggle_scoped_model"))
            return
        if dialog in self.screen_stack and dialog.is_mounted:
            dialog.update_infos(infos)

    def _handle_models_result(self, dialog: ModelsScreen, choice: ModelChoice | None) -> None:
        dialog.cancel_refresh()
        if choice is not None:
            self.run_worker(self._switch_model(choice), exclusive=False)

    def _show_models_refusals(self, refused: Sequence[str]) -> None:
        """Name refused saves: a notice if a dialog is open, else an alert offering Models."""
        if isinstance(self.screen, ModalScreen):
            self._notify(
                "Some changes were not applied:\n" + "\n".join(refused), severity="warning"
            )
            return
        self.push_screen(
            ChoiceDialog(
                "Some changes were not applied",
                "\n".join(refused),
                (
                    DialogButton("Open Models", "open"),
                    DialogButton("Close", CANCEL, "default"),
                ),
            ),
            callback=self._handle_models_refusal,
        )

    def _handle_models_refusal(self, answer: str | None) -> None:
        if answer != "open":
            return
        if any(isinstance(screen, ModelsScreen) for screen in self.screen_stack):
            # Another Models dialog opened meanwhile; a second would stack on it.
            return
        self._open_models_dialog()

    async def _save_star(self, choice: ModelChoice, star: bool) -> str | None:
        """Star or unstar a model, against the session's stars as read now.

        Return why it was refused, or None. A refusal with the Models dialog
        closed meanwhile is named in an alert.
        """
        what = f"{'Star' if star else 'Unstar'} {_model_name(choice)}"
        if (choice in self.session_state.scoped_model_choices) == star:
            return None
        if not self.session_state.can("toggle_scoped_model"):
            return self._models_refusal(f"{what}: this session cannot star models")
        try:
            await self.client.toggle_scoped_model(choice)
        except Exception as exc:  # noqa: BLE001 - the dialog undoes the change
            return self._models_refusal(f"{what}: {exc}")
        # The starred models are what Ctrl+P cycles, and the chrome can show them.
        self._refresh_chrome()
        return None

    async def _save_thinking_default(self, choice: ModelChoice, level: str | None) -> str | None:
        """Save a model's default thinking level; return why it was refused, or None."""
        what = f"Default thinking {level or 'not set'} for {_model_name(choice)}"
        if not self.session_state.can("set_thinking_default"):
            return self._models_refusal(f"{what}: this session cannot save thinking defaults")
        try:
            await self.client.set_thinking_default(choice, level)
        except Exception as exc:  # noqa: BLE001 - the dialog undoes the change
            return self._models_refusal(f"{what}: {exc}")
        # The default can change the thinking level the chrome shows.
        self._refresh_chrome()
        return None

    def _models_refusal(self, refusal: str) -> str:
        """Hand a refusal back to the Models dialog, or, once it is closed, alert."""
        if not any(isinstance(screen, ModelsScreen) for screen in self.screen_stack):
            self._show_models_refusals([refusal])
        return refusal

    async def _switch_model(self, choice: ModelChoice) -> None:
        if await self._select_model(choice):
            self._refresh_chrome()

    async def _select_model(self, choice: ModelChoice) -> bool:
        """Switch to `choice`; return whether it switched. The caller refreshes the chrome."""
        try:
            await self.client.select_model(choice)
        except Exception as exc:  # noqa: BLE001 - surface model switch failures in the TUI
            self._notify(f"Could not switch model: {exc}", severity="error")
            return False
        return True

    def _open_settings(self, *, start_row: str | None = None, note: str | None = None) -> None:
        """Open the list of every setting, at `start_row` if given, with `note` above it."""
        self.push_screen(
            SettingsScreen(
                state=self.session_state,
                client=self.client,
                theme_name=lambda: self.tui_settings.theme,
                open_screen=self._open_setting_screen,
                changed=self._refresh_chrome,
                start_row=start_row,
                note=note or None,
            )
        )

    def _open_setting_screen(self, key: str) -> None:
        """Open the screen a settings row needs, on top of the list."""
        openers: dict[str, Callable[[], object]] = {
            "model": self._open_models_dialog,
            "theme": self._open_theme_picker,
            "extensions": self._open_extensions_screen,
            "local": self._open_local_backend_picker,
            "login": self._open_login_picker,
            "custom-provider": self._open_custom_provider_login,
            "providers": self._open_providers_screen,
        }
        opener = openers.get(key)
        if opener is not None:
            opener()

    def _open_theme_picker(self) -> None:
        self.push_screen(
            ThemePickerScreen(
                current_theme=self.tui_settings.theme,
                theme=self.tui_settings.resolved_theme,
                theme_names=available_tui_theme_names(),
            ),
            callback=self._handle_theme_picker_result,
        )

    def _handle_theme_picker_result(self, theme: TuiThemeName | None) -> None:
        if theme is None:
            return
        self._set_tui_theme(theme)

    async def _set_thinking_level(self, level: str) -> None:
        if not self.session_state.can("set_thinking_level"):
            self._notify("Thinking controls are not available.", severity="warning")
            return
        try:
            await self.client.set_thinking_level(level)
        except Exception as exc:  # noqa: BLE001 - surface session state failures in the TUI
            self._notify(f"Could not change thinking mode: {exc}", severity="error")
            return
        self._refresh_chrome()

    async def _cycle_thinking_level(self) -> None:
        if not self.session_state.can("cycle_thinking_level"):
            self._notify("Thinking controls are not available.", severity="warning")
            return
        try:
            await self.client.cycle_thinking_level()
        except Exception as exc:  # noqa: BLE001 - surface session state failures in the TUI
            self._notify(f"Could not change thinking mode: {exc}", severity="error")
            return
        self._refresh_chrome()

    async def _cycle_scoped_model(self, *, reverse: bool = False) -> None:
        if not self.session_state.can("cycle_scoped_model"):
            self._notify("Starred model controls are not available.", severity="warning")
            return
        available = set(self._available_model_choices())
        if not any(choice in available for choice in self.session_state.scoped_model_choices):
            self._notify(
                "No starred models. Star models in the Models dialog (/model).",
                severity="warning",
            )
            return
        try:
            await self.client.cycle_scoped_model(reverse=reverse)
        except Exception as exc:  # noqa: BLE001 - surface session state failures in the TUI
            self._notify(f"Could not switch starred model: {exc}", severity="error")
            return
        self._refresh_chrome()

    def _notify(
        self,
        message: str,
        *,
        severity: Literal["information", "warning", "error"] = "information",
    ) -> None:
        key = (message, severity)
        if key in self._active_notification_keys:
            return
        self._active_notification_keys.add(key)
        self.set_timer(
            self.NOTIFICATION_TIMEOUT,
            lambda: self._active_notification_keys.discard(key),
            name=f"notification-dedupe-{hash(key)}",
        )
        self.notify(message, severity=severity, markup=False)

    def _unnotify(self, notification: Notification, refresh: bool = True) -> None:
        """Forget a notification, then repaint the screen once its toast is gone.

        An expiring toast prunes itself from the DOM asynchronously. When a
        widget's region is looked up before the next layout pass, Textual
        rebuilds its compositor map lazily without the toast, and that pass
        then never marks the toast's old cells dirty. The text stays on the
        terminal until something else repaints those rows.

        `_unnotify` and `Toast._notification` are private to Textual;
        `test_expired_toast_repaints_the_screen_once_it_is_removed` fails if
        an upgrade renames them.
        """
        super()._unnotify(notification, refresh=refresh)
        self._repaint_after_toast_removed(notification)

    def _repaint_after_toast_removed(self, notification: Notification) -> None:
        screen = self.screen
        if any(
            getattr(toast, "_notification", None) is notification for toast in screen.query("Toast")
        ):
            self.set_timer(
                TOAST_REMOVAL_POLL_SECONDS,
                lambda: self._repaint_after_toast_removed(notification),
            )
            return
        screen.refresh()

    def _refresh(self) -> None:
        theme = self.tui_settings.resolved_theme
        self._refresh_chrome(theme=theme)
        transcript = self.query_one("#transcript", TranscriptView)
        transcript.update_from_state(self.state, theme=theme)

    def _git_branch(self) -> str:
        """Return the branch last seen in the session's workspace."""
        workspace = self.client.workspace
        if workspace is None:
            # A session with no workspace, as a test double may be.
            return NO_GIT_BRANCH
        watch = self._git_branch_watch
        if watch is None or watch.workspace is not workspace:
            if watch is not None:
                watch.close()
            watch = WorkspaceGitBranch(workspace, on_change=self._on_git_branch_changed)
            self._git_branch_watch = watch
        return watch.current()

    def _on_git_branch_changed(self) -> None:
        with suppress(NoMatches):
            self._refresh_chrome()

    def _refresh_chrome(self, *, theme: TuiTheme | None = None) -> None:
        """Refresh non-transcript chrome without remounting transcript blocks."""
        theme = theme or self.tui_settings.resolved_theme
        for screen in self.screen_stack:
            if isinstance(screen, SettingsScreen):
                screen.refresh_values()
        self._sync_session_title()
        self._sync_text_selection_state()
        self._sync_queue_state()
        sidebar = self.query_one("#sidebar", SessionSidebar)
        sidebar.update_from_session(self.session_state, theme=theme)
        if self._extension_sidebar_theme != theme:
            self._rebuild_extension_sidebar_sections(theme=theme)
        compact_info = self.query_one("#compact-session-info", CompactSessionInfo)
        compact_info.update_from_session(
            self.session_state, theme=theme, git_branch=self._git_branch()
        )
        queued_messages = self.query_one("#queued-messages", Static)
        held_prompts = self._waiting_prompt_texts()
        queue_render_key = (
            self.state.queued_steering,
            self.state.queued_follow_up,
            held_prompts,
            theme.name,
            theme.muted_text,
        )
        if queue_render_key != self._last_queue_render_key:
            self._last_queue_render_key = queue_render_key
            queued_messages.display = self.state.queued_message_count > 0 or bool(held_prompts)
            queued_messages.update(
                _render_queued_messages(self.state, theme=theme, held=held_prompts)
            )
        self._sync_activity_indicator()
        self._refresh_footer_bindings()

    def _sync_queue_state(self) -> None:
        queue = self.session_state.queue
        if queue is not None:
            self.adapter.apply(queue)

    def _refresh_chrome_if_mounted(self) -> None:
        """Refresh chrome when the app is mounted, ignoring teardown races."""
        if not self.screen_stack:
            return
        with suppress(NoMatches):
            self._refresh_chrome()

    def _sync_activity_indicator(self) -> None:
        self._sync_terminal_title()
        if self._is_working():
            if self._activity_timer is None:
                self._activity_timer = self.set_interval(
                    ACTIVITY_TICK_SECONDS,
                    self._tick_activity,
                    name="activity-indicator",
                )
            else:
                self._activity_timer.resume()
            self._apply_activity_indicator()
            return
        self._activity_frame = 0
        if self._activity_timer is not None:
            self._activity_timer.pause()
        self._apply_activity_indicator()

    def _tick_activity(self) -> None:
        if not self._is_working():
            return
        self._activity_frame += 1
        self._apply_activity_indicator()
        self._sync_terminal_title()
        now = asyncio.get_running_loop().time()
        if now - self._last_tool_timer_refresh_at >= 1.0:
            self._last_tool_timer_refresh_at = now
            self.call_later(self._refresh_pending_tool_timer)

    async def _refresh_pending_tool_timer(self) -> None:
        """Refresh elapsed time on the tool row that is currently executing."""
        if not self.state.running:
            return
        item = next(
            (
                candidate
                for candidate in reversed(self.state.items)
                if candidate.role == "tool" and candidate.tool_result_text is None
            ),
            None,
        )
        if item is None:
            return
        try:
            transcript = self.query_one("#transcript", TranscriptView)
        except NoMatches:
            return
        expanded = self.state.show_tool_results or item.always_show_tool_result
        await transcript.update_item(
            item,
            theme=self.tui_settings.resolved_theme,
            show_tool_results=expanded,
            invocation=self.state.resolve_tool_invocation(item, expanded=expanded),
            result_markup=self.state.resolve_tool_result(item, expanded=expanded),
        )

    def _apply_activity_indicator(self) -> None:
        theme = self.tui_settings.resolved_theme
        try:
            prompt = self.query_one("#prompt", PromptInput)
            prompt_prefix = self.query_one("#prompt-prefix", Static)
            notice = self.query_one("#thinking-notice", Static)
            transcript = self.query_one("#transcript", TranscriptView)
        except NoMatches:
            return
        mode_mark = self._prompt_prefix_label(prompt.text)
        shell_mode = mode_mark is not None
        thinking_notice = self.state.hidden_thinking_in_progress
        lifted = self._transcript_ends_above_thinking_notice(transcript)
        render_key = (
            theme.name,
            theme.accent,
            theme.muted_text,
            theme.screen_background,
            theme.prompt_border,
            self._activity_frame,
            self._is_working(),
            mode_mark,
            thinking_notice,
            lifted,
        )
        if render_key == self._last_activity_indicator_key:
            return
        self._last_activity_indicator_key = render_key
        if thinking_notice != self._last_thinking_notice:
            self._last_thinking_notice = thinking_notice
            # Placed on the first delta, the placeholder must also go when a
            # run ends mid-thinking, with no new row to lay the transcript out.
            transcript.sync_thinking_placeholder()
        border_color = _activity_prompt_border_color(
            theme,
            frame=self._activity_frame,
            running=self._is_working(),
            shell_mode=shell_mode,
        )
        prompt_row = self.query_one("#prompt-row")
        prompt_row.styles.border_top = ("solid", border_color)
        prompt_row.styles.border_bottom = ("solid", border_color)
        notice.update(HIDDEN_THINKING_NOTICE if thinking_notice else "", layout=False)
        # A hidden notice draws nothing, so the row it is lifted over shows.
        notice.visible = thinking_notice
        # With the transcript's newest row directly above, the notice sits one
        # row up, over the blank placeholder: the row the reply's first line
        # takes, with the usual blank row above it. Otherwise it stays in its
        # own row rather than cover history or whatever sits in between.
        notice.styles.offset = (0, -1 if lifted else 0)
        prompt_prefix.update(
            _render_activity_indicator(
                theme,
                frame=self._activity_frame,
                running=self._is_working(),
                shell_mode=shell_mode,
                mode_glyph=mode_mark or "",
            ),
            layout=False,
        )

    def _transcript_ends_above_thinking_notice(self, transcript: TranscriptView) -> bool:
        """Return whether the transcript's newest row is the row above the notice.

        It is when the transcript is shown and following the newest output, and
        nothing between it and the notice takes a row: an extension view or
        widget, or the queued-message list.
        """
        if not transcript.display or not transcript.following_output:
            return False
        try:
            main_slot = self.query_one("#main-slot", Container)
            above_prompt = self.query_one("#above-prompt-slot", Container)
            queued = self.query_one("#queued-messages", Static)
        except NoMatches:
            return False
        if main_slot.display or queued.display:
            return False
        return not any(child.display for child in above_prompt.children)

    def _refresh_completions(self) -> None:
        suggestions = self.query_one("#autocomplete", Static)
        state = self._completion_state
        suggestions.display = bool(state.items or state.hint)
        if not (state.items or state.hint):
            suggestions.update(
                render_completion_suggestions(
                    CompletionState(),
                    theme=self.tui_settings.resolved_theme,
                )
            )
            self._completion_anchor = None
            self._refresh_footer_bindings()
            return
        self._place_completions(suggestions)
        self._refresh_footer_bindings()

    def _on_screen_layout(self, _screen: Screen[object]) -> None:
        """Keep the floating completion list on the prompt after a relayout.

        The prompt moves when the terminal resizes or the prompt grows. Placing
        the list changes its own content, which lays the screen out again, so
        re-place only when the prompt or pane actually moved.
        """
        if not (self._completion_state.items or self._completion_state.hint):
            return
        if self._completion_anchor_now() != self._completion_anchor:
            self._place_completions(self.query_one("#autocomplete", Static))

    def _completion_anchor_now(self) -> tuple[Region, Region]:
        return (self.query_one("#prompt-row").region, self.query_one("#main-pane").region)

    def _place_completions(self, suggestions: Static) -> None:
        """Render the visible completions and float them just above the prompt."""
        if not (self._completion_state.items or self._completion_state.hint):
            return
        prompt_row = self.query_one("#prompt-row")
        pane = self.query_one("#main-pane")
        self._completion_anchor = self._completion_anchor_now()
        width = max(prompt_row.region.width, 1)
        # Border and horizontal padding take two columns on each side.
        content_width = max(width - 4, 1)
        visible = (
            _visible_completion_state(
                self._completion_state,
                max_lines=self._completion_line_budget(),
                width=content_width,
            )
            if self._completion_state.items
            else self._completion_state
        )
        rendered = render_completion_suggestions(visible, theme=self.tui_settings.resolved_theme)
        # Size the box from the real rendering: the windowing estimate measures
        # each row on its own and can be off by a line where descriptions wrap.
        # Never taller than the rows above the prompt, so it cannot cover the
        # prompt itself; the box scrolls if the estimate fell short.
        rows_above = max(prompt_row.region.y - pane.region.y, 1)
        height = _rendered_line_count(rendered, width=content_width)
        height = min(height + COMPLETION_WIDGET_CHROME_LINES, rows_above)
        suggestions.update(rendered)
        suggestions.styles.width = width
        suggestions.styles.height = height
        suggestions.styles.offset = (
            prompt_row.region.x - pane.region.x,
            prompt_row.region.y - pane.region.y - height,
        )

    def _completion_line_budget(self) -> int:
        """Return how many completion lines fit above the prompt.

        The list covers the transcript, leaving its top few rows in view. The
        budget depends only on where the prompt sits, never on the list's own
        height, so moving the selection cannot resize the list.
        """
        prompt_row = self.query_one("#prompt-row")
        pane = self.query_one("#main-pane")
        if prompt_row.region.height <= 0:
            return COMPLETION_MAX_VISIBLE_LINES
        rows_above = prompt_row.region.y - pane.region.y
        available = rows_above - COMPLETION_MIN_TRANSCRIPT_LINES - COMPLETION_WIDGET_CHROME_LINES
        return max(1, min(COMPLETION_MAX_VISIBLE_LINES, available))

    def _update_responsive_layout(self, width: int, height: int) -> None:
        if self._sidebar_visibility_override is not None:
            show_sidebar = self._sidebar_visibility_override
        elif self.tui_settings.sidebar_position == "off" or not self.tui_settings.sidebar_visible:
            show_sidebar = False
        else:
            show_sidebar = width >= SIDEBAR_MIN_WIDTH and height >= SIDEBAR_MIN_HEIGHT
        self.set_class(not show_sidebar, "-hide-sidebar")

    def _apply_sidebar_position(self) -> None:
        """Apply the configured (or off-setting fallback) sidebar position."""
        pos = self.tui_settings.sidebar_position
        # A configured ``off`` has no prior visible position, so an explicit
        # session-only show uses the normal right-hand placement.
        show_right = pos == "right" or (pos == "off" and self._sidebar_visibility_override is True)
        self.set_class(show_right, "-sidebar-right")

    def _toggle_sidebar_visibility(self) -> None:
        """Toggle sidebar visibility without changing durable TUI settings."""
        currently_visible = not self.has_class("-hide-sidebar")
        self._sidebar_visibility_override = not currently_visible
        self._apply_sidebar_position()
        self._update_responsive_layout(self.size.width, self.size.height)
        state = "shown" if self._sidebar_visibility_override else "hidden"
        self._notify(f"Sidebar {state} for this session.")

    def _build_completion_state(self, text: str, *, cursor: int | None = None) -> CompletionState:
        registry = _session_command_registry(self.session_state)
        return build_completion_state(
            text,
            cursor=cursor,
            command_registry=registry,
            skills=self.session_state.skills,
            prompt_templates=self.session_state.prompt_templates,
            choices=self._completion_choices(),
            files=self._completion_files(),
        )

    def _prefix_completion_request(self, text: str, cursor: int) -> tuple[str, int] | None:
        """The prefix to ask, and where its text starts, if it completes `text`."""
        if not self.session_state.can("complete_prompt_prefix"):
            return None
        span = _prompt_prefix_span(text, self._prompt_prefix_marks())
        if span is None or cursor < span[1]:
            return None
        typed = text[span[0] :]
        prefix = next(
            (
                prefix
                for prefix in self.session_state.prompt_prefixes
                if typed.startswith(prefix.prefix)
            ),
            None,
        )
        if prefix is None or not prefix.completes:
            return None
        return prefix.prefix, span[1]

    def _ask_prefix_completion(self, *, apply_one: bool) -> None:
        """Ask the prompt's prefix to complete it, in the background.

        A request replaces the one before it, whose answer would be stale.
        With `apply_one`, as on Tab, a single match is put in the prompt.
        """
        prompt = self.query_one("#prompt", PromptInput)
        text, cursor = prompt.text, prompt.cursor_position
        request = self._prefix_completion_request(text, cursor)
        if request is None:
            return
        prefix, body = request
        self.run_worker(
            self._fetch_prefix_completion(prefix, body, text, cursor, apply_one=apply_one),
            group="prefix-completion",
            exclusive=True,
            exit_on_error=False,
        )

    async def _fetch_prefix_completion(
        self, prefix: str, body: int, text: str, cursor: int, *, apply_one: bool
    ) -> None:
        try:
            answer = await self.client.complete_prompt_prefix(prefix, text[body:], cursor - body)
        except Exception:
            # A link that drops completes nothing. A completer that fails is
            # recorded by the session, and answers nothing.
            answer = None
        prompt = self.query_one("#prompt", PromptInput)
        if (prompt.text, prompt.cursor_position) != (text, cursor):
            return  # Typed over: a later request asks about the new text.
        if answer is None or not answer.matches:
            self._close_prefix_completion(cancel=False)
            return
        completion = _PrefixCompletion(text, cursor, body + answer.start, body + answer.end, answer)
        items = _prefix_completion_items(completion, text, cursor)
        if apply_one and len(items) == 1:
            self._prefix_completion = None
            prompt.text = items[0].apply(text)
            prompt.cursor_position = items[0].cursor_after_apply()
            return
        self._prefix_completion = completion
        self._show_prefix_completion(items)

    def _follow_prefix_completion(self, text: str, cursor: int) -> None:
        """Filter an open prefix completion to what is typed, and ask again."""
        completion = self._prefix_completion
        if completion is None:
            return
        if self._prefix_completion_request(text, cursor) is None:
            self._prefix_completion = None
            return
        items = _prefix_completion_items(completion, text, cursor)
        if items:
            self._show_prefix_completion(items, refresh=False)
        self._ask_prefix_completion(apply_one=False)

    def _show_prefix_completion(
        self, items: tuple[CompletionItem, ...], *, refresh: bool = True
    ) -> None:
        selected = self._completion_state.selected
        state = CompletionState(items)
        if selected is not None and selected in items:
            # Keep the highlight on the match the person had reached.
            state = replace(state, selected_index=items.index(selected), chosen=True)
        self._completion_state = state
        if refresh:
            self._refresh_completions()

    def _close_prefix_completion(self, *, cancel: bool = True) -> bool:
        """Close the list of a prompt prefix's completions, if it is open."""
        if self._prefix_completion is None:
            return False
        self._prefix_completion = None
        if cancel:
            self.workers.cancel_group(self, "prefix-completion")
        selected = self._completion_state.selected
        if selected is not None and selected.kind is CompletionKind.PROMPT_PREFIX:
            self._completion_state = CompletionState()
            self._refresh_completions()
        return True

    def _completion_choices(self) -> dict[str, ChoiceSource]:
        """The named lists command arguments complete from, built on demand."""
        state = self.session_state

        def named(values: Sequence[str], description: str) -> tuple[CompletionOption, ...]:
            return tuple(CompletionOption(value, description) for value in values)

        return {
            "models": lambda: named(sorted(state.available_models), "Switch model"),
            "providers": lambda: named(
                sorted({*state.available_providers, *LOGIN_PROVIDER_ALIASES}), "Provider"
            ),
            "themes": lambda: named(available_tui_theme_names(), "Set TUI theme"),
            "sessions": lambda: _session_options(state),
            "extensions": lambda: tuple(
                CompletionOption(choice.name, "on" if choice.enabled else "off")
                for choice in state.available_extensions
            ),
        }

    def _completion_files(self) -> CompletionFiles:
        """Return the files completion offers: those of the session's workspace."""
        workspace = self.client.workspace
        if workspace is None:
            # A session with no workspace, as a test double may be.
            return HostFiles(self.session_state.cwd)
        index = self._file_index
        if index is None or index.workspace is not workspace:
            if index is not None:
                index.close()
            index = WorkspaceFileIndex(workspace, on_change=self._on_completion_files_changed)
            self._file_index = index
        return index

    def _refresh_footer_bindings(self) -> None:
        prompt = self.query_one("#prompt", PromptInput)
        prompt.set_footer_mode(
            _prompt_footer_mode(self._completion_state, working=self._is_working())
        )

    def _prompt_prefix_marks(self) -> tuple[str, ...]:
        """The characters that start a prompt sent elsewhere than the model."""
        return tuple(prefix.prefix for prefix in self.session_state.prompt_prefixes)

    def _prompt_prefix_label(self, text: str) -> str | None:
        """The prefix the prompt starts with as typed, such as `!!`, or None."""
        span = _prompt_prefix_span(text, self._prompt_prefix_marks())
        return None if span is None else text[span[0] : span[1]]

    def _prompt_prefix_mark(self, text: str) -> str | None:
        """The prefix the prompt starts with, or None."""
        span = _prompt_prefix_span(text, self._prompt_prefix_marks())
        if span is None:
            return None
        return text[span[0]]

    def _sync_prompt_shell_mode(self, text: str) -> None:
        prompt = self.query_one("#prompt", PromptInput)
        prompt.shell_mode_style = self.tui_settings.resolved_theme.role_styles["tool"].border
        marks = self._prompt_prefix_marks()
        if prompt.prompt_prefixes != marks:
            prompt.prompt_prefixes = marks
            # Private: the rows drawn for the old prefixes are cached.
            prompt._line_cache.clear()
        shell_mode = self._prompt_prefix_mark(text) is not None
        prompt.set_class(shell_mode, "-shell-mode")
        self.query_one("#prompt-row").set_class(shell_mode, "-shell-mode")
        prompt.refresh()
        self._apply_activity_indicator()


def _activity_prompt_border_color(
    theme: TuiTheme,
    *,
    frame: int,
    running: bool,
    shell_mode: bool,
) -> str:
    """Return the prompt border color for the current activity animation frame."""
    del frame, running
    if shell_mode:
        return theme.role_styles["tool"].border
    return theme.prompt_border


def _render_activity_indicator(
    theme: TuiTheme,
    *,
    frame: int,
    running: bool,
    shell_mode: bool = False,
    mode_glyph: str = "!",
) -> Text:
    """Render the prompt prefix: the mode's prefix, else a spinner while running.

    In the mode of a prefix, `mode_glyph` is the prefix as typed, such as
    ``!`` or ``%%``; the prompt does not draw it, so it is shown even while
    the agent runs.

    While running, the ``τ`` glyph is replaced by a braille-dot spinner whose
    gap orbits the cell and whose accent color gently breathes toward the
    background every ``ACTIVITY_COLOR_FADE_STEPS`` frames.
    """
    if shell_mode:
        return Text(mode_glyph, style=f"bold {theme.role_styles['tool'].border}")
    if not running:
        return Text(BRANDING.mark, style=f"bold {theme.accent}")

    glyph = ACTIVITY_SPINNER_FRAMES[frame % len(ACTIVITY_SPINNER_FRAMES)]
    half_cycle = ACTIVITY_COLOR_FADE_STEPS / 2
    phase = frame % ACTIVITY_COLOR_FADE_STEPS
    distance_from_peak = phase if phase <= half_cycle else ACTIVITY_COLOR_FADE_STEPS - phase
    fade = ACTIVITY_SPINNER_MAX_FADE * (distance_from_peak / half_cycle)
    color = _blend_hex_colors(theme.accent, theme.screen_background, fraction=fade)
    return Text(glyph, style=f"bold {color}")


def _prefix_completion_items(
    completion: _PrefixCompletion, text: str, cursor: int
) -> tuple[CompletionItem, ...]:
    """The matches of `completion` that still fit the prompt as it is now.

    Text typed into the completed word since the answer narrows the matches
    to those it begins; an edit elsewhere leaves none.
    """
    head = completion.text[: completion.start]
    tail = completion.text[completion.end :]
    end = len(text) - len(tail)
    if not (text.startswith(head) and text.endswith(tail) and completion.start <= cursor <= end):
        return ()
    unchanged = (text, cursor) == (completion.text, completion.cursor)
    typed = text[completion.start : cursor]
    return tuple(
        CompletionItem(
            display=match.text,
            replacement=match.text,
            start=completion.start,
            end=end,
            kind=CompletionKind.PROMPT_PREFIX,
            description=match.kind or None,
        )
        for match in completion.answer.matches
        if unchanged or match.text.startswith(typed)
    )


def _prompt_prefix_span(text: str, prefixes: Sequence[str]) -> tuple[int, int] | None:
    """Return the input span of a leading prompt prefix, typed once or twice."""
    leading_whitespace = len(text) - len(text.lstrip())
    stripped = text[leading_whitespace:]
    for mark in prefixes:
        if stripped.startswith(mark * 2):
            return (leading_whitespace, leading_whitespace + 2 * len(mark))
        if stripped.startswith(mark):
            return (leading_whitespace, leading_whitespace + len(mark))
    return None


def _should_optimistically_render_prompt(text: str) -> bool:
    """Return whether submitted text can be safely shown before session expansion."""
    stripped = text.strip()
    return bool(stripped) and not stripped.startswith("/")


def _is_user_message_end_event(event: CodingSessionEvent) -> bool:
    """Return whether an agent event closes a user-context message."""
    return isinstance(event, MessageEndEvent) and isinstance(
        event.message, (UserMessage, CustomMessage)
    )


def _terminal_command_prefix_span(text: str) -> tuple[int, int] | None:
    """Return the input span for a leading ! or !! terminal-command prefix."""
    return _prompt_prefix_span(text, ("!",))


def _blend_hex_colors(start: str, end: str, *, fraction: float) -> str:
    """Blend two ``#rrggbb`` colors by ``fraction``."""
    start_rgb = _hex_to_rgb(start)
    end_rgb = _hex_to_rgb(end)
    blended = tuple(
        round(start_channel + (end_channel - start_channel) * fraction)
        for start_channel, end_channel in zip(start_rgb, end_rgb, strict=True)
    )
    return f"#{blended[0]:02x}{blended[1]:02x}{blended[2]:02x}"


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.removeprefix("#")
    if len(value) != 6:
        raise ValueError(f"Expected #rrggbb color, got {color!r}")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def _visible_completion_state(
    state: CompletionState,
    *,
    max_lines: int,
    width: int | None = None,
) -> CompletionState:
    """Return a completion-state window with the selected item visible."""
    if not state.items or max_lines <= 0:
        return CompletionState()

    selected_line_limit = max(max_lines - 1, 1)
    start = 0
    while start < state.selected_index:
        candidate = CompletionState(
            items=state.items[start:],
            selected_index=state.selected_index - start,
        )
        if _completion_selected_render_line(candidate, width=width) < selected_line_limit:
            break
        start += 1

    end = len(state.items)
    while end > state.selected_index + 1:
        candidate = CompletionState(
            items=state.items[start:end],
            selected_index=state.selected_index - start,
        )
        if _completion_render_line_count(candidate, width=width) <= max_lines:
            break
        end -= 1

    while start < state.selected_index:
        candidate = CompletionState(
            items=state.items[start:end],
            selected_index=state.selected_index - start,
        )
        if _completion_render_line_count(candidate, width=width) <= max_lines:
            break
        start += 1

    return CompletionState(
        items=state.items[start:end],
        selected_index=state.selected_index - start,
    )


def _completion_selected_render_line(state: CompletionState, *, width: int | None = None) -> int:
    """Return the rendered line number for the selected completion item."""
    line = 0
    has_rendered_text = False
    previous_category: str | None = None
    for index, item in enumerate(state.items):
        if item.category != previous_category:
            if has_rendered_text:
                line += 1
            if item.category:
                line += 1
                has_rendered_text = True
            previous_category = item.category
        elif has_rendered_text:
            line += 1
        if index == state.selected_index:
            return line
        line += _completion_item_extra_wrapped_lines(item, width=width)
        has_rendered_text = True
    return line


def _completion_render_line_count(state: CompletionState, *, width: int | None = None) -> int:
    """Return how many lines the completion state renders into."""
    if not state.items:
        return 0
    line_count = 0
    previous_category: str | None = None
    for index, item in enumerate(state.items):
        if item.category != previous_category:
            if index:
                line_count += 1
            if item.category:
                line_count += 1
            previous_category = item.category
        line_count += 1 + _completion_item_extra_wrapped_lines(item, width=width)
    return line_count


def _rendered_line_count(renderable: RenderableType, *, width: int) -> int:
    """Return how many lines ``renderable`` takes at ``width`` columns."""
    console = Console(
        file=StringIO(),
        width=width,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
    )
    return len(console.render_lines(renderable, console.options, pad=False))


def _completion_item_extra_wrapped_lines(
    item: CompletionItem,
    *,
    width: int | None,
) -> int:
    """Return extra rendered lines used when a completion description wraps."""
    if width is None or width <= 0 or not item.description:
        return 0
    output = StringIO()
    console = Console(
        file=output,
        width=width,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
    )
    # Measure the row alone: its category header is counted by the caller.
    console.print(
        render_completion_suggestions(
            CompletionState(items=(replace(item, category=None),), selected_index=0),
            theme=TAU_DARK_THEME,
        ),
        end="",
    )
    line_count = len(output.getvalue().splitlines())
    return max(line_count - 1, 0)


def _plain_slot_widget(lines: Sequence[str]) -> SlotWidgetFactory:
    """Return a slot factory that shows `lines` as they are written.

    What a loop hands `set_status` and `set_widget` is text, not Rich markup:
    `git [main]` keeps its brackets.
    """
    content = "\n".join(lines)
    return lambda _theme: Static(Text(content))


def _session_command_registry(session: SessionState) -> CommandRegistry:
    registry = session.command_registry
    if isinstance(registry, CommandRegistry):
        return registry
    return create_default_command_registry()


def _session_options(session: SessionState) -> tuple[CompletionOption, ...]:
    records = session.sessions
    return tuple(_session_option(record) for record in records)


def _session_option(record: SessionCompletionRecord) -> CompletionOption:
    description_parts = [record.title if record.title else "Untitled session"]
    if record.model:
        description_parts.append(record.model)
    description_parts.append(_short_path(record.cwd))
    return CompletionOption(value=record.id, description=" - ".join(description_parts))


async def _run_in_daemon_thread[T](function: Callable[[], T]) -> T:
    """Run blocking work in a daemon thread so quitting never waits for it.

    `asyncio.to_thread` would make interpreter shutdown join the worker,
    holding an early quit until a slow network request times out.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[T] = loop.create_future()

    def resolve(result: T | None, error: BaseException | None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(cast(T, result))

    def run() -> None:
        result: T | None = None
        error: BaseException | None = None
        try:
            result = function()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the awaiting task
            error = exc
        with suppress(RuntimeError):  # the event loop closed while this ran
            loop.call_soon_threadsafe(resolve, result, error)

    threading.Thread(target=run, name="tau-background-check", daemon=True).start()
    return await future


def _short_path(path: Path) -> str:
    home = Path.home()
    try:
        relative = path.relative_to(home)
        return "~" if relative == Path(".") else f"~/{relative}"
    except ValueError:
        return str(path)


def _session_picker_label(record: SessionCompletionRecord) -> str:
    # The project column provides directory context. Keep the model last so it
    # truncates before the relative age and title.
    parts = [_session_updated_at_label(record.updated_at)]
    title = _named_session_title(record.title)
    if title is not None:
        parts.append(title)
    if record.model:
        parts.append(record.model)
    return "  ".join(parts)


def _filter_session_records(
    records: Sequence[SessionCompletionRecord],
    query: str,
) -> tuple[SessionCompletionRecord, ...]:
    normalized = query.strip().casefold()
    if not normalized:
        return tuple(records)
    return tuple(
        record
        for record in records
        if normalized in (record.title or "").casefold() or normalized in record.model.casefold()
    )


def _tree_picker_label(
    choice: SessionTreeChoice,
    *,
    theme: TuiTheme,
    highlighted: bool = False,
    show_label_timestamp: bool = False,
) -> Text:
    marker = "* " if choice.active else "  "
    label = choice.label
    indent_width = len(label) - len(label.lstrip(" "))
    indent = label[:indent_width]
    body = label[indent_width:]
    author, separator, rest = body.partition(":")
    text = Text(f"{marker}{indent}")
    if choice.bookmark_label is not None:
        bookmark_color = theme.highlight_text if highlighted else theme.success
        text.append(f"[{choice.bookmark_label}] ", style=bookmark_color)
        if show_label_timestamp and choice.label_timestamp is not None:
            timestamp = datetime.fromtimestamp(choice.label_timestamp).strftime("%Y-%m-%d %H:%M")
            timestamp_color = theme.highlight_text if highlighted else theme.muted_text
            text.append(f"{timestamp} ", style=timestamp_color)
    if separator:
        author_color = theme.highlight_text if highlighted else theme.accent
        text.append(author, style=author_color)
        text.append(f"{separator}{rest}")
    else:
        text.append(body)
    return text


def _active_tree_choice_index(choices: Sequence[SessionTreeChoice]) -> int:
    return _tree_choice_index(choices, None)


def _tree_choice_index(choices: Sequence[SessionTreeChoice], entry_id: str | None) -> int:
    if entry_id is not None:
        for index, choice in enumerate(choices):
            if choice.entry_id == entry_id:
                return index
    for index, choice in enumerate(choices):
        if choice.active:
            return index
    return 0


def _session_updated_at_label(timestamp: float) -> str:
    """Return a compact relative age label for a session (e.g. ``2h ago``)."""
    delta = (datetime.now() - datetime.fromtimestamp(timestamp)).total_seconds()
    minutes = int(delta // 60)
    if minutes < 1:
        return "now"
    if minutes < 60:
        return f"{minutes}m ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours}h ago"
    days = hours // 24
    if days == 1:
        return "yesterday"
    if days < 7:
        return f"{days}d ago"
    return datetime.fromtimestamp(timestamp).strftime("%b %d")


def _named_session_title(title: str | None) -> str | None:
    if title is None:
        return None
    stripped = title.strip()
    if not stripped or stripped.lower() == "untitled session":
        return None
    return stripped


def _login_provider_label(provider: ProviderCatalogEntry) -> str:
    if provider.display_name == provider.name:  # a custom provider known by name alone
        return provider.name
    return f"{provider.display_name} — {provider.name}"


def _login_choices(providers: Sequence[ProviderCatalogEntry]) -> tuple[LoginChoice, ...]:
    """The login provider list: a row for each way into each provider, then Other.

    A provider with both an API key and an account sign-in, as Anthropic has,
    gets a row for each, so every row leads to one step.
    """
    oauth_ids = oauth_provider_ids()
    choices: list[LoginChoice] = []
    for provider in providers:
        if "api_key" in provider.auth_methods:
            choices.append(
                LoginChoice(
                    f"{provider.display_name} — API key",
                    provider.name,
                    provider.display_name,
                    method="api-key",
                )
            )
        if provider.name in oauth_ids:
            choices.append(
                LoginChoice(
                    f"{provider.display_name} — sign in with your account",
                    provider.name,
                    provider.display_name,
                    method="subscription",
                )
            )
    return (*choices, OTHER_PROVIDER_CHOICE)


def _stored_credential_providers(
    providers: Sequence[ProviderCatalogEntry],
    stored_names: Sequence[str],
) -> tuple[ProviderCatalogEntry, ...]:
    stored = frozenset(stored_names)
    return tuple(
        provider
        for provider in providers
        if provider.credential_name is not None and provider.credential_name in stored
    )


def _stored_custom_providers(
    providers: Sequence[ProviderCatalogEntry],
    stored_names: Sequence[str],
) -> tuple[ProviderCatalogEntry, ...]:
    """Entries for the stored credentials no built-in provider keeps.

    A custom provider keeps its key under its own name. Its definition is in
    the session's home, which an attached TUI cannot read, so the entry is
    made from the name alone, for the picker and for `forget_login`.
    """
    builtin_names = frozenset(
        provider.credential_name for provider in providers if provider.credential_name
    )
    return tuple(_custom_provider_entry(name) for name in stored_names if name not in builtin_names)


def _custom_provider_entry(name: str) -> ProviderCatalogEntry:
    return ProviderCatalogEntry(
        name=name,
        display_name=name,
        kind="openai-compatible",
        base_url="",
        api_key_env="",
        credential_name=name,
        models=(),
        default_model="",
        docs_url="",
    )


def _theme_picker_label(theme_name: TuiThemeName, *, current_theme: TuiThemeName) -> str:
    marker = "✓" if theme_name == current_theme else " "
    return f"{marker} {theme_name}"


def _model_name(choice: ModelChoice) -> str:
    return f"{choice.provider_name}:{choice.model}"


def _filter_login_providers(
    choices: Sequence[LoginChoice],
    query: str,
) -> tuple[LoginChoice, ...]:
    """The rows whose provider's name or display name holds `query`, and the pinned rows."""
    normalized = query.strip().casefold()
    if not normalized:
        return tuple(choices)
    return tuple(
        choice
        for choice in choices
        if choice.pinned
        or normalized in choice.provider_name.casefold()
        or normalized in choice.display_name.casefold()
    )


def _count_models(count: int) -> str:
    return "1 model" if count == 1 else f"{count} models"


def _filter_model_choices(choices: Sequence[ModelChoice], query: str) -> tuple[ModelChoice, ...]:
    normalized = query.strip().lower()
    if not normalized:
        return tuple(choices)
    return tuple(
        choice
        for choice in choices
        if normalized in choice.provider_name.lower() or normalized in choice.model.lower()
    )


def _command_message_uses_transcript(command_text: str) -> bool:
    """Return whether slash-command output should appear inline in the transcript."""
    command_name = command_text.split(maxsplit=1)[0].casefold()
    return command_name in {"/reload", "/system", "/extensions"}


def _command_message_uses_notification(command_text: str, message: str) -> bool:
    """Return whether slash-command output should appear as a notification."""
    command_name = command_text.split(maxsplit=1)[0].casefold()
    return command_name == "/name" and message.startswith("Session renamed: ")


def _command_output_title(command_text: str) -> str:
    command_name = command_text.split(maxsplit=1)[0].removeprefix("/")
    return f"/{command_name or 'help'}"


def _is_thinking_cycle_key(key: str, configured_key: str) -> bool:
    if key == configured_key:
        return True
    return configured_key == "shift+tab" and key == "backtab"


def _quoted_prompt(text: str, *, limit: int = 40) -> str:
    """Return the start of a prompt's first line in quotes, for a notice."""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    if len(first_line) > limit:
        first_line = first_line[: limit - 1] + "…"
    return f'"{first_line}"'


def _render_queued_messages(state: TuiState, *, theme: TuiTheme, held: Sequence[str] = ()) -> Group:
    """Render queued prompts stacked above the prompt input.

    ``held`` lists prompts the app is holding until the session can take them;
    they were submitted after everything the session has queued.
    """
    rows: list[Text] = []
    for message in state.queued_steering:
        row = Text("↪ steering · queued: ", style=theme.muted_text)
        row.append(_queued_message_preview(message), style=theme.prompt_text)
        rows.append(row)
    for message in state.queued_follow_up:
        row = Text("↳ follow-up · queued: ", style=theme.muted_text)
        row.append(_queued_message_preview(message), style=theme.prompt_text)
        rows.append(row)
    for message in held:
        row = Text("… waiting · queued: ", style=theme.muted_text)
        row.append(_queued_message_preview(message), style=theme.prompt_text)
        rows.append(row)
    return Group(*rows)


def _queued_message_preview(message: str) -> str:
    """Return the single-line preview shown above the prompt."""
    lines = message.splitlines()
    return lines[0] if lines else ""


def _is_command_argument_text(text: str) -> bool:
    """Whether `text` is a slash command with something after its name."""
    return text.startswith("/") and " " in text.split("\n", 1)[0]


def _prompt_footer_mode(
    completion_state: CompletionState,
    *,
    working: bool,
) -> Literal["normal", "completion", "file_completion", "running"]:
    if completion_state.selected is not None:
        # Enter submits rather than accepts: show Tab alone.
        if not completion_state.enter_accepts:
            return "file_completion"
        return "completion"
    if working:
        return "running"
    return "normal"


def _key_hint(key: str) -> str:
    return "+".join(part.capitalize() for part in key.split("+"))


def _app_bindings(keybindings: TuiKeybindings) -> list[Binding]:
    return [
        Binding(keybindings.cancel, "cancel", "Cancel"),
        Binding(keybindings.command_palette, "open_command_palette", "Commands"),
        Binding(keybindings.session_picker, "open_session_picker", "Sessions"),
        Binding(keybindings.thinking_cycle, "cycle_thinking", "Thinking"),
        Binding(keybindings.model_cycle, "cycle_model", "Model"),
        Binding(
            keybindings.model_cycle_reverse,
            "cycle_model_reverse",
            "Previous model",
            show=False,
        ),
        Binding(
            keybindings.accept_completion,
            "accept_completion",
            "Complete",
            priority=True,
        ),
        Binding(
            keybindings.completion_next,
            "completion_next",
            "Next completion",
            priority=True,
        ),
        Binding(
            keybindings.completion_previous,
            "completion_previous",
            "Previous completion",
            priority=True,
        ),
        Binding(keybindings.toggle_tool_results, "toggle_tool_results", "Tool results"),
        Binding(keybindings.toggle_thinking, "toggle_thinking", "Thinking tokens"),
        Binding(keybindings.toggle_sidebar, "toggle_sidebar", "Sidebar"),
        # Priority, so ctrl+z suspends whichever widget has focus; the prompt's
        # TextArea would otherwise take it as undo (moved to keybindings.undo).
        Binding(keybindings.suspend, "suspend_process", "Suspend", show=False, priority=True),
        Binding(keybindings.copy_message, "clear_prompt", "Clear input"),
        Binding(keybindings.quit, "quit", "Quit"),
    ]


def _prompt_bindings(
    keybindings: TuiKeybindings,
    *,
    mode: Literal["normal", "completion", "file_completion", "running"],
) -> list[Binding]:
    if mode in {"completion", "file_completion"}:
        bindings = [
            Binding(
                keybindings.accept_completion,
                "accept_completion",
                "Complete",
                key_display=(
                    _key_hint(keybindings.accept_completion)
                    if mode == "file_completion"
                    else f"{_key_hint(keybindings.accept_completion)}/Enter"
                ),
                priority=True,
            ),
            Binding(
                keybindings.completion_next,
                "completion_next",
                "Choose",
                key_display=(
                    f"{_key_hint(keybindings.completion_previous)}/"
                    f"{_key_hint(keybindings.completion_next)}"
                ),
                priority=True,
            ),
            Binding(keybindings.cancel, "cancel", "Close", priority=True),
        ]
        if mode == "file_completion":
            bindings.insert(1, Binding("enter", "submit_prompt", "Submit raw", priority=True))
        return bindings + _hidden_prompt_bindings(keybindings, visible_bindings=bindings)
    if mode == "running":
        bindings = [
            Binding("enter", "submit_prompt", "Steer", priority=True),
            Binding(keybindings.cancel, "cancel", "Cancel", priority=True),
            Binding(
                keybindings.toggle_thinking,
                "toggle_thinking",
                "Thinking",
                priority=True,
            ),
            Binding(
                keybindings.toggle_tool_results,
                "toggle_tool_results",
                "Tools",
                priority=True,
            ),
        ]
        return bindings + _hidden_prompt_bindings(keybindings, visible_bindings=bindings)
    bindings = [
        Binding("enter", "submit_prompt", "Submit", priority=True),
        Binding(
            keybindings.insert_newline,
            "insert_newline",
            "Newline",
            priority=True,
        ),
        Binding(keybindings.command_palette, "open_command_palette", "Commands", priority=True),
        Binding(keybindings.session_picker, "open_session_picker", "Sessions", priority=True),
        Binding(keybindings.thinking_cycle, "cycle_thinking", "Thinking", priority=True),
        Binding(keybindings.model_cycle, "cycle_model", "Model", priority=True),
        Binding(
            keybindings.model_cycle_reverse,
            "cycle_model_reverse",
            "Previous model",
            show=False,
            priority=True,
        ),
        Binding(
            keybindings.copy_message,
            "clear_prompt",
            "Clear",
            priority=True,
        ),
        Binding(keybindings.quit, "quit", "Quit", priority=True),
    ]
    return bindings + _hidden_prompt_bindings(keybindings, visible_bindings=bindings)


def _hidden_prompt_bindings(
    keybindings: TuiKeybindings,
    *,
    visible_bindings: Sequence[Binding],
) -> list[Binding]:
    visible_keys = {key for binding in visible_bindings for key in binding.key.split(",")}
    candidates = (
        (keybindings.command_palette, "open_command_palette"),
        (keybindings.session_picker, "open_session_picker"),
        (keybindings.insert_newline, "insert_newline"),
        (keybindings.thinking_cycle, "cycle_thinking"),
        (keybindings.model_cycle, "cycle_model"),
        (keybindings.model_cycle_reverse, "cycle_model_reverse"),
        (keybindings.toggle_tool_results, "toggle_tool_results"),
        (keybindings.toggle_thinking, "toggle_thinking"),
        (keybindings.toggle_sidebar, "toggle_sidebar"),
        (keybindings.undo, "undo"),
        (keybindings.copy_message, "clear_prompt"),
        (keybindings.accept_completion, "accept_completion"),
        (keybindings.completion_next, "completion_next"),
        (keybindings.completion_previous, "completion_previous"),
        (keybindings.quit, "quit"),
    )
    return [
        Binding(key, action, show=False, priority=True)
        for keys, action in candidates
        for key in keys.split(",")
        if key not in visible_keys
    ]


def _text_end_location(text: str) -> tuple[int, int]:
    """Return the TextArea cursor location at the end of text."""
    line, _, column_text = text.rpartition("\n")
    return (line.count("\n") + 1 if line else 0, len(column_text))


class _PromptRunSuperseded(Exception):
    """Raised to the client to stop a run whose events nothing shows any more."""


class _PromptRunSink:
    """Where the client puts the events of one prompt run."""

    def __init__(self, deliver: Callable[[CodingSessionEvent], Awaitable[None]]) -> None:
        self._deliver = deliver

    async def put(self, item: CodingSessionEvent) -> None:
        await self._deliver(item)

    async def end(self, error: str | None = None) -> None:
        """Nothing to do: `SessionClient.prompt` returning is the end of the run."""


def _format_prompt_error(exc: BaseException, log_path: Path | None) -> str:
    detail = str(exc) or type(exc).__name__
    message = f"Error: {detail}"
    if log_path is not None:
        return f"{message}\nLog: {log_path}"
    return message


# Windows has no SIGTSTP, so ctrl+z there only shows a notice.
_WINDOWS = sys.platform == "win32"
_TERMINAL_ERROR_RETRY_HINT = "Run ended before completion. Send a message to retry."


def _attach_retry_hint_to_error(state: TuiState, message: AssistantMessage) -> None:
    """Clarify that a terminal provider error ended the run and can be retried.

    Context-overflow errors are auto-compacted and retried by the session, so
    they are skipped to avoid asking the user to retry while Tau already is.
    """
    if is_context_overflow_error(message):
        return
    if state.error is not None and _TERMINAL_ERROR_RETRY_HINT not in state.error:
        state.error = f"{state.error}\n{_TERMINAL_ERROR_RETRY_HINT}"
    for item in reversed(state.items):
        if item.role == "error":
            if _TERMINAL_ERROR_RETRY_HINT not in item.text:
                item.text = f"{item.text}\n{_TERMINAL_ERROR_RETRY_HINT}"
            return


def _attach_diagnostic_log_path_to_error(state: TuiState, log_path: Path | None) -> None:
    if log_path is None or state.error is None:
        return
    message = f"Error: {state.error}\nLog: {log_path}"
    state.error = message
    for item in reversed(state.items):
        if item.role == "error":
            item.text = message
            return
    state.add_item("error", message)
