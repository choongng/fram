"""Extension-facing API types and hook payloads."""

from __future__ import annotations

import copy
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, cast
from uuid import uuid4

from tau_agent.messages import AgentMessage, ToolResultMessage
from tau_agent.tools import AgentTool, AgentToolResult, ToolCallRenderer, ToolResultRenderer
from tau_agent.types import JSONValue
from tau_coding.model_profiles import ModelSpeed, measured_speed
from tau_coding.session_types import PrefixedPrompt, PromptCompletion
from tau_coding.skills import Skill, format_skill_invocation, with_workspace_path

if TYPE_CHECKING:
    from textual import events
    from textual.widget import Widget

    from tau_coding.child_sessions import ChildHandle, ChildSpec
    from tau_coding.extensions.providers import CreatedModelProvider, DynamicProvider
    from tau_coding.extensions.runtime import ExtensionRuntime
    from tau_coding.local_backends import LocalBackend
    from tau_coding.paths import TauPaths
    from tau_coding.project_trust import ProjectTrustResolution
    from tau_coding.provider_config import ProviderSettings
    from tau_coding.resources import TauResourcePaths
    from tau_coding.session import ModelChoice
    from tau_coding.tui.config import TuiTheme
    from tau_exec.executor import Executor, ToolExecute, ToolPrepare, ToolSpec
    from tau_exec.workspace import Workspace

AGENT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "agent_start",
        "agent_end",
        "agent_settled",
        "turn_start",
        "turn_end",
        "queue_update",
        "message_start",
        "message_update",
        "message_end",
        "tool_execution_start",
        "tool_execution_update",
        "tool_execution_end",
        "provider_retry",
        "compaction_start",
        "compaction_end",
        "entry_appended",
        "session_info_changed",
        "thinking_level_changed",
        "auto_retry_start",
        "auto_retry_end",
        "prompt_cache_miss",
        "workspace_restarted",
    }
)
AGENT_EVENT_WILDCARD = "agent_event"

LIFECYCLE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "session_start",
        "session_shutdown",
        "input",
        "tool_call",
        "tool_result",
        "project_trust",
    }
)

SessionLifecycleReason = Literal["startup", "reload", "new", "resume", "branch", "quit", "child"]
DeliverAs = Literal["steer", "follow_up"]
NotifyLevel = Literal["info", "warning", "error"]


class ConfirmOptions(TypedDict, total=False):
    """The keywords of a ``confirm`` beyond its title, message and timeout."""

    confirm_label: str
    destructive: bool


def confirm_options(confirm_label: str | None, destructive: bool) -> ConfirmOptions:
    """The keywords of a ``confirm`` that its caller set, to pass on as given.

    ``confirm_label`` and ``destructive`` came after ``confirm`` itself, so a
    bridge or frontend written before them does not take them. Passing on
    only what was set keeps every ``confirm`` that leaves them out working
    with such a bridge.
    """
    options: ConfirmOptions = {}
    if confirm_label:
        options["confirm_label"] = confirm_label
    if destructive:
        options["destructive"] = True
    return options


@dataclass(frozen=True, slots=True)
class CustomMessageView:
    """Read-only view of a custom message handed to a message renderer.

    Ports Pi's ``CustomMessage``: ``custom_type`` selects the renderer,
    ``content`` is the LLM-context text, and ``details`` carries arbitrary
    structured data the renderer formats.
    """

    custom_type: str
    content: str
    details: Mapping[str, JSONValue] | None = None


@dataclass(frozen=True, slots=True)
class MessageRenderOptions:
    """Options passed to a message renderer (ports Pi's ``MessageRenderOptions``)."""

    expanded: bool = False


# A message renderer returns a Rich-markup (or plain) string, NOT a Textual
# widget, so extensions never import the TUI toolkit (deviation from Pi's
# ``Component`` return; see the phase-21 custom-renderer Ruling).
MessageRenderer = Callable[[CustomMessageView, MessageRenderOptions], str]

# Host-side resolver installed into render paths: given a custom message's
# fields and whether it is expanded, return rendered markup or ``None`` to fall
# back to the raw content. Errors are swallowed by the resolver, never raised
# into the frontend.
CustomMessageMarkup = Callable[[str, str, "Mapping[str, JSONValue] | None", bool], "str | None"]

# Host-side resolver installed into render paths: given a tool call's name and
# arguments, return the friendly invocation line from the tool's `render_call`
# or ``None`` to fall back to generic formatting. Errors are swallowed by the
# resolver, never raised into the frontend.
ToolCallMarkup = Callable[[str, "Mapping[str, JSONValue]"], "str | None"]

# Host-side resolver installed into render paths: given the tool name, its
# result, and whether the row is expanded, return the display markup from the tool's
# `render_result` or ``None`` to fall back to the generic result block. Errors
# are swallowed by the resolver, never raised into the frontend.
ToolResultMarkup = Callable[[str, AgentToolResult, bool], "str | None"]

# --- component seam ---------------------------------------------------------
# Widget-hosting capability that lets an extension mount its own Textual widgets
# into host-owned slots and a main-area view, and intercept keys pre-dispatch
# (before the host's priority bindings and the focused widget). The "component"
# type is Textual's own ``Widget`` (referenced only under TYPE_CHECKING so
# print-mode stays import-clean): Textual is deliberately part of the public
# extension contract. Extensions build against the Textual version tau pins; a
# Textual major bump is a coordinated break for core and extensions together.
# History and measured trade-offs: dev-notes/design/component-seam-experiment.md.
# It replaced the older transcript-source seam, which Step 3 removed from core.

Placement = Literal["above_prompt", "below_prompt"]

# Factories run on the UI thread and receive the live theme (theme handoff,
# mirrors Pi's ``(tui, theme) => Component``).
SlotWidgetFactory = Callable[["TuiTheme"], "Widget"]
# A slot widget may be given as a factory or, for the simple case, as a plain
# list of display lines the HOST turns into a widget — this lets an extension
# mount text without importing Textual at all (ports Pi's ``string[]`` form of
# ``setWidget``). Strings are rendered as Rich markup, with a literal-text
# fallback if the markup is malformed.
SlotWidgetContent = Sequence[str] | SlotWidgetFactory
# Sidebar bodies use the same data-first shape: simple sections provide Rich
# display lines without importing Textual; advanced sections provide a widget
# factory receiving the live theme.
SidebarWidgetFactory = Callable[["TuiTheme"], "Widget"]
SidebarContent = Sequence[str] | SidebarWidgetFactory
# The main-view factory also receives the handle so the widget can close itself.
MainViewFactory = Callable[["MainViewHandle", "TuiTheme"], "Widget"]

# Pre-dispatch key hook (ports Pi's ``onTerminalInput``). Returns True to
# consume the key. Fires for every main-screen key regardless of focus; the host
# passes the Textual ``Key`` event and the current prompt text so the handler
# can self-gate (Pi gates on ``getEditorText() === ""``).
KeyInterceptor = Callable[["events.Key", str], bool]


_DEFAULT_THEME: TuiTheme | None = None


def _default_theme() -> TuiTheme:
    """Return a shared default theme without importing the TUI at module load.

    The import is deferred (and cached) so merely importing the extensions API
    stays free of the Textual/TUI dependency graph; only an extension that
    actually reads ``theme`` in print mode pays for it, and it never raises.
    """
    global _DEFAULT_THEME
    if _DEFAULT_THEME is None:
        from tau_coding.tui.config import TAU_DARK_THEME

        _DEFAULT_THEME = TAU_DARK_THEME
    return _DEFAULT_THEME


class MainViewHandle(Protocol):
    """Handle to an open main-area view (ports Pi's ``OverlayHandle``, trimmed).

    Carries Pi's ``done(result)`` semantics: the factory (or a key interceptor)
    calls ``close(result)`` to tear the view down *and* hand a value back to
    whoever opened it, and the opener awaits :meth:`wait` for that value. This
    is the result-resolution half of Pi's ``ctx.ui.custom<T>``, kept on the
    synchronous open/handle model rather than an ``async`` open.

    ``close()`` unmounts the view and restores the main transcript. It is safe
    to call more than once; the first close wins and later closes are no-ops.
    """

    def close(self, result: object | None = None) -> None:
        """Close the view, resolving :meth:`wait` with ``result`` (Pi's ``done``).

        The first close wins: its ``result`` is what :meth:`wait` returns, and
        any later ``close(...)`` is a no-op. Safe to call more than once.
        """
        ...

    async def wait(self) -> object | None:
        """Await the view's teardown and return the result passed to ``close``.

        Resolves with the value handed to :meth:`close` (``None`` when closed
        with no result). Also resolves with ``None`` — never hangs — when the
        view is force-cleared on a session rebind, quarantined after a widget
        crash, or superseded by a later ``open_main_view``. Returns immediately
        if the view was already closed before ``wait`` is awaited.
        """
        ...

    @property
    def is_open(self) -> bool: ...


class ComponentBridge(Protocol):
    """Host widget-hosting capability, exposed via ``context.ui.components``.

    Part of what a :class:`UiBridge` provides when a TUI is attached;
    :class:`NullUiBridge`/:class:`StderrUiBridge` implement it as no-ops so an
    extension stays fully functional (just widget-less) in print mode. Check
    :attr:`supports_components` before building widgets.
    """

    @property
    def supports_components(self) -> bool:
        """Return whether the frontend can host extension widgets."""
        ...

    @property
    def theme(self) -> TuiTheme:
        """Return the live TUI theme handed to widget factories."""
        ...

    def get_prompt_text(self) -> str:
        """Return the current prompt-editor text (Pi's getEditorText).

        Key interceptors receive the prompt text as their second argument;
        this is for reads outside the key path.
        """
        ...

    def request_render(self) -> None:
        """Ask the host to re-render mounted extension widgets (Pi's requestRender)."""
        ...

    def set_slot_widget(
        self,
        key: str,
        content: SlotWidgetContent | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Mount an extension widget into a prompt-adjacent slot under ``key``.

        ``content`` is either a ``factory(theme) -> Widget`` callable or a plain
        list of display lines (``Sequence[str]``) the host renders as Rich
        markup — the string form lets simple extensions avoid importing Textual.
        Passing ``content=None`` unmounts and forgets that key. Re-setting a key
        replaces its content. Multiple keys per placement mount in call order.
        Placement defaults to ``"above_prompt"`` (Pi's ``aboveEditor``).
        """
        ...

    def open_main_view(self, factory: MainViewFactory) -> MainViewHandle:
        """Mount ``factory(handle, theme)`` as a full main-area view.

        The widget replaces the main transcript in place (a display-toggled
        sibling, not a modal screen), so prompt-adjacent widgets such as slot
        widgets stay visible. ``handle.close(result)`` restores the transcript
        and resolves ``await handle.wait()`` with ``result`` (Pi's ``done``),
        so the opener can show a view and get an answer back.
        """
        ...

    def register_key_interceptor(self, handler: KeyInterceptor) -> Callable[[], None]:
        """Register a pre-dispatch key hook; return an unsubscribe callable.

        Ports Pi's ``onTerminalInput``. The handler sees a key before the
        host's app-level priority bindings and before the focused widget, so it
        can own navigation keys the host otherwise reserves. It fires for EVERY
        main-screen key regardless of focus (never while a modal screen is on
        top), so the handler MUST self-gate and return ``True`` only for keys it
        consumes.

        The host's hard interrupt/exit keys (``ctrl+c`` and ``ctrl+d``) are
        reserved: the interceptor is never consulted for them and cannot
        consume them, so a bug in the handler can never swallow the session's
        escape hatches. All other keys — escape, enter, arrows, tab — remain
        interceptable.
        """
        ...


class ExtensionSidebar:
    """Extension-owned facade for host-framed TUI sidebar sections.

    Sections are isolated by extension name and stable key. Re-setting a key
    updates it without changing its position; removing and re-adding it appends
    it after the remaining extension sections. The host owns headings,
    separators, width, scrolling, sidebar placement, and lifecycle cleanup.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        extension_name: str,
        generation: ExtensionGeneration,
    ) -> None:
        self._runtime = runtime
        self._extension_name = extension_name
        self._generation = generation

    @property
    def supported(self) -> bool:
        """Return whether the active frontend can display sidebar sections."""
        self._generation.assert_active()
        return bool(getattr(self._runtime.ui, "supports_sidebar", False))

    def set_section(self, key: str, *, title: str, content: SidebarContent) -> None:
        """Add or replace a host-framed sidebar section under stable ``key``."""
        self._generation.assert_active()
        normalized_key = key.strip()
        normalized_title = title.strip()
        if not normalized_key:
            raise ExtensionError("sidebar section key must not be empty")
        if not normalized_title:
            raise ExtensionError("sidebar section title must not be empty")
        if not self.supported:
            return
        setter = getattr(self._runtime.ui, "set_sidebar_section", None)
        if setter is not None:
            setter(
                self._extension_name,
                normalized_key,
                title=normalized_title,
                content=content,
            )

    def remove_section(self, key: str) -> None:
        """Remove this extension's sidebar section under ``key``, if present."""
        self._generation.assert_active()
        normalized_key = key.strip()
        if not normalized_key:
            raise ExtensionError("sidebar section key must not be empty")
        if not self.supported:
            return
        remover = getattr(self._runtime.ui, "remove_sidebar_section", None)
        if remover is not None:
            remover(self._extension_name, normalized_key)


class ExtensionError(RuntimeError):
    """Raised when an extension misuses the API (e.g. actions before binding)."""


class WrongEntryPointError(ExtensionError, AttributeError):
    """Raised when an API object is asked for what another entry point offers.

    It is an `AttributeError` as well, so `getattr(api, name, None)` and
    `hasattr` answer as they would for any missing attribute.
    """


_STALE_MESSAGE = (
    "extension instance is stale after reload: state captured before /reload"
    " (a saved `tau` API object, context, or ui handle) must not be reused;"
    " the reloaded extension received fresh API objects at its entry points"
)


class ExtensionGeneration:
    """Liveness token for one extension load generation.

    Ports Pi's ``assertActive``/``invalidate`` staleness guard: every
    :class:`LoopAPI` method and every :class:`ExtensionContext`/
    :class:`ExtensionUi` read checks this token before touching the runtime,
    so state captured before a `/reload` fails loudly instead of silently
    acting against the new registration set. Only reload invalidates; session
    rebinding (resume/new/branch) keeps the generation alive by design (see
    the phase-21 lifecycle Ruling).
    """

    __slots__ = ("_id", "_stale_message")

    def __init__(self) -> None:
        self._id = uuid4().hex
        self._stale_message: str | None = None

    @property
    def id(self) -> str:
        """Return this generation's stable process-local identity."""
        return self._id

    @property
    def active(self) -> bool:
        """Return whether this generation is still the live one."""
        return self._stale_message is None

    def invalidate(self, message: str | None = None) -> None:
        """Mark this generation stale; the first message wins (Pi parity)."""
        if self._stale_message is None:
            self._stale_message = message or _STALE_MESSAGE

    def assert_active(self) -> None:
        """Raise :class:`ExtensionError` when this generation is stale."""
        if self._stale_message is not None:
            raise ExtensionError(self._stale_message)


@dataclass(frozen=True, slots=True)
class TurnStartEvent:
    """Pi-shaped extension event fired at the start of a turn.

    The portable agent event intentionally has no session metadata. The coding
    session adapter adds the zero-based turn index and millisecond timestamp
    before dispatching the event to extensions.
    """

    turn_index: int
    timestamp: int
    type: Literal["turn_start"] = field(default="turn_start", init=False)


@dataclass(frozen=True, slots=True)
class TurnEndEvent:
    """Pi-shaped extension event fired after one assistant/tool turn.

    `run_continues` and `run_ends` are Tau's additions, as they stood before
    any extension handler ran. `run_continues` is true when the run sends
    another request after this turn: the loop goes on (tools to answer) or a
    message is queued, the session's own follow-up to a reply cut off at the
    output limit among them. `run_ends` is true when the run sends no more
    requests whatever is queued: at an error, a cancel, the turn cap, the final
    report or a `finish_turn` end. When both are false the model stopped with
    nothing queued, and a message queued now is sent in this run. A handler
    that asks again when the model stops returns early when either is true.
    """

    turn_index: int
    message: AgentMessage
    tool_results: list[ToolResultMessage]
    run_continues: bool = False
    run_ends: bool = False
    type: Literal["turn_end"] = field(default="turn_end", init=False)


@dataclass(frozen=True, slots=True)
class SessionStartEvent:
    """Payload for the `session_start` lifecycle event."""

    reason: SessionLifecycleReason


@dataclass(frozen=True, slots=True)
class SessionShutdownEvent:
    """Payload for the `session_shutdown` lifecycle event."""

    reason: SessionLifecycleReason


@dataclass(frozen=True, slots=True)
class InputEvent:
    """Payload for the `input` hook: raw user prompt text, before expansion.

    Mirrors Pi's `InputEvent`. `source` says where the input came from:
    ``"interactive"`` for TUI/print-mode user input, ``"extension"`` for a turn
    an extension started via ``send_user_message``/``send_custom_message``.
    `streaming_behavior` says how the input will be queued when the agent is
    mid-run (``"steer"``/``"follow_up"``), and is ``None`` on the idle prompt
    path.

    Pi's `images` field is omitted (Tau has no image input yet) and Pi's
    ``"rpc"`` source is omitted (Tau has no RPC mode). Both defaults keep
    existing handlers that read only ``.text`` working unchanged.
    """

    text: str
    source: Literal["interactive", "extension"] = "interactive"
    streaming_behavior: Literal["steer", "follow_up"] | None = None


@dataclass(frozen=True, slots=True)
class InputHookResult:
    """Result of an `input` hook handler.

    `action="continue"` leaves the text unchanged, `"transform"` replaces it
    with `text` (transforms chain across handlers), and `"handled"` consumes
    the input entirely, optionally showing `message` to the user.
    """

    action: Literal["continue", "transform", "handled"] = "continue"
    text: str | None = None
    message: str | None = None


@dataclass(frozen=True, slots=True)
class ToolCallHookEvent:
    """Payload for the `tool_call` hook, before a tool executes.

    Carries no tool-call id: the hook runs inside the tool executor seam,
    which the agent loop invokes without the id. Use the observation events
    (`tool_execution_start`/`tool_execution_end`) for id correlation.
    """

    tool_name: str
    arguments: Mapping[str, JSONValue]


@dataclass(frozen=True, slots=True)
class ToolCallHookResult:
    """Result of a `tool_call` hook handler.

    Set `block=True` (with an optional `reason`) to prevent execution, or
    return replacement `arguments` to rewrite the call. Blocking wins over
    argument rewrites and short-circuits remaining handlers.
    """

    block: bool = False
    reason: str | None = None
    arguments: Mapping[str, JSONValue] | None = None


@dataclass(frozen=True, slots=True)
class ToolResultHookEvent:
    """Payload for the `tool_result` hook, after a tool executes."""

    tool_name: str
    arguments: Mapping[str, JSONValue]
    result: AgentToolResult


@dataclass(frozen=True, slots=True)
class ToolResultHookResult:
    """Result of a `tool_result` hook handler; set fields to override."""

    content: str | None = None
    details: dict[str, JSONValue] | None = None


ExtensionHandler = Callable[[object, "ExtensionContext"], object | Awaitable[object]]
# The slash-command path (CommandRegistry -> CodingSession.handle_command) is
# synchronous. A handler that has to wait for its answer returns an awaitable,
# and the frontend that shows the result awaits it.
ExtensionCommandHandler = Callable[
    ["str", "ExtensionCommandContext"], "str | None | Awaitable[str | None]"
]

# Runs a prompt typed with an extension's prefix, as `PrefixedPrompt` gives
# it, and answers with a notice for the person, or None.
PromptPrefixHandler = Callable[
    [PrefixedPrompt, "ExtensionContext"], "str | None | Awaitable[str | None]"
]

# Completes the text typed after an extension's prefix at a cursor offset into
# it, or answers None when it has nothing to offer.
PromptPrefixCompleter = Callable[
    [str, int, "ExtensionContext"],
    "PromptCompletion | None | Awaitable[PromptCompletion | None]",
]


@dataclass(frozen=True, slots=True)
class ExtensionRuntimeDiagnostic:
    """A runtime failure raised by an extension handler."""

    extension: str
    event: str
    message: str


class UiBridge(Protocol):
    """Host-provided UI capabilities available to extensions.

    Dialog methods (`select`/`confirm`/`input`/`editor`) are async and mirror
    Pi's `ctx.ui`. Without an interactive frontend they return the Pi no-op
    defaults (`None`/`False`/`None`/`None`). `timeout` (seconds) auto-dismisses a
    dialog with the no-op default; `None` waits indefinitely.
    """

    @property
    def has_ui(self) -> bool:
        """Return whether an interactive UI is attached."""
        ...

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        """Show a notification to the user (no-op without a UI)."""
        ...

    async def select(
        self,
        title: str,
        options: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Show a picker; return the chosen option, or None on cancel."""
        ...

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        """Show a confirmation; return True only if confirmed.

        ``confirm_label`` names the confirming button (``OK`` when unset);
        ``destructive`` says confirming removes or overwrites something, so
        the safe answer is the default. Callers pass each only when set, so a
        bridge may leave them out of its signature.
        """
        ...

    async def input(
        self,
        title: str,
        placeholder: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Show a text prompt; return the entered text, or None on cancel."""
        ...

    async def editor(
        self,
        title: str,
        prefill: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Show a multi-line editor; return its text, or None on cancel."""
        ...

    def set_status(self, key: str, text: str | None) -> None:
        """Show `text` as the status entry `key`; None removes the entry."""
        ...

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Show `lines` beside the prompt as the widget `key`; None removes it."""
        ...

    def set_title(self, title: str) -> None:
        """Set the title of the frontend's window or terminal tab."""
        ...

    def set_editor_text(self, text: str) -> None:
        """Replace the text of the prompt editor."""
        ...

    # -- component seam -- see ComponentBridge for docs -----------------------

    @property
    def supports_components(self) -> bool:
        """Return whether the frontend can host extension widgets."""
        ...

    @property
    def theme(self) -> TuiTheme:
        """Return the live TUI theme handed to widget factories."""
        ...

    def get_prompt_text(self) -> str:
        """Return the current prompt-editor text."""
        ...

    def request_render(self) -> None:
        """Ask the host to re-render mounted extension widgets."""
        ...

    def set_slot_widget(
        self,
        key: str,
        content: SlotWidgetContent | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Mount or remove an extension slot widget (factory or string lines)."""
        ...

    def open_main_view(self, factory: MainViewFactory) -> MainViewHandle:
        """Open a full main-area extension view."""
        ...

    def register_key_interceptor(self, handler: KeyInterceptor) -> Callable[[], None]:
        """Register a pre-dispatch key hook; return an unsubscribe callable.

        See the base bridge protocol: the handler is consulted before the
        host's priority bindings and the focused widget, fires for every
        main-screen key regardless of focus, and must self-gate. The hard
        interrupt/exit keys (``ctrl+c`` and ``ctrl+d``) are reserved and never
        reach the interceptor.
        """
        ...

    @property
    def supports_sidebar(self) -> bool:
        """Return whether this frontend can host extension sidebar sections."""
        ...

    def set_sidebar_section(
        self,
        extension_name: str,
        key: str,
        *,
        title: str,
        content: SidebarContent,
    ) -> None:
        """Add or replace one extension-owned, host-framed sidebar section."""
        ...

    def remove_sidebar_section(self, extension_name: str, key: str) -> None:
        """Remove one extension-owned sidebar section, if present."""
        ...

    def clear_components(self) -> None:
        """Tear down all extension-owned UI (host-driven, not for extensions).

        The runtime drives this on `/reload` (the stale generation's widgets
        and interceptors must not outlive its registrations) and on session
        rebinds (resume/new), before ``session_start`` fires so handlers can
        re-mount. Slot widgets and any main view are unmounted (a pending
        ``wait()`` resolves with ``None``) and key interceptors are dropped.
        """
        ...


class _DeadMainViewHandle:
    """A no-op main-view handle returned when no UI can host a view."""

    def close(self, result: object | None = None) -> None:
        """Do nothing: there is no view to close (``result`` is ignored)."""

    async def wait(self) -> object | None:
        """Return None immediately: a dead handle never opens a view."""
        return None

    @property
    def is_open(self) -> bool:
        """Return False: a dead handle is never open."""
        return False


class NullUiBridge:
    """UI bridge used when no interactive frontend is attached."""

    @property
    def has_ui(self) -> bool:
        """Return False: print mode has no interactive UI."""
        return False

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        """Ignore notifications without a UI."""

    async def select(
        self,
        title: str,
        options: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Return None: no UI to pick from (Pi no-op default)."""
        return None

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        """Return False: no UI to confirm with (Pi no-op default)."""
        return False

    async def input(
        self,
        title: str,
        placeholder: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Return None: no UI to enter text into (Pi no-op default)."""
        return None

    async def editor(
        self,
        title: str,
        prefill: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Return None: no UI to edit text in (Pi no-op default)."""
        return None

    def set_status(self, key: str, text: str | None) -> None:
        """Do nothing: there is no status line without a UI."""

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Do nothing: there is nowhere to show a widget without a UI."""

    def set_title(self, title: str) -> None:
        """Do nothing: there is no window to title without a UI."""

    def set_editor_text(self, text: str) -> None:
        """Do nothing: there is no prompt editor without a UI."""

    # -- component seam -------------------------------------------------------

    @property
    def supports_components(self) -> bool:
        """Return False: print mode cannot host widgets."""
        return False

    @property
    def theme(self) -> TuiTheme:
        """Return a usable default theme (never raise; print-mode may read it)."""
        return _default_theme()

    def get_prompt_text(self) -> str:
        """Return an empty prompt: there is no editor in print mode."""
        return ""

    def request_render(self) -> None:
        """Do nothing: there is no frontend to re-render."""

    def set_slot_widget(
        self,
        key: str,
        content: SlotWidgetContent | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Do nothing: there is no slot to mount into."""

    def open_main_view(self, factory: MainViewFactory) -> MainViewHandle:
        """Return a dead handle: there is no main area to host a view."""
        return _DeadMainViewHandle()

    def register_key_interceptor(self, handler: KeyInterceptor) -> Callable[[], None]:
        """Return a no-op unsubscribe: no key stream to intercept."""
        return lambda: None

    @property
    def supports_sidebar(self) -> bool:
        """Return False: print mode has no interactive sidebar."""
        return False

    def set_sidebar_section(
        self,
        extension_name: str,
        key: str,
        *,
        title: str,
        content: SidebarContent,
    ) -> None:
        """Do nothing: there is no sidebar in print mode."""

    def remove_sidebar_section(self, extension_name: str, key: str) -> None:
        """Do nothing: there is no sidebar in print mode."""

    def clear_components(self) -> None:
        """Do nothing: no components were ever mounted."""


class StderrUiBridge(NullUiBridge):
    """UI bridge that writes extension notifications to stderr (print mode).

    Inherits the Pi no-op dialog defaults from `NullUiBridge`; only
    `notify` is observable in print mode.
    """

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        """Print the notification to stderr."""
        print(f"[extension:{level}] {message}", file=sys.stderr)


@dataclass(frozen=True, slots=True)
class ExtensionCommandContext:
    """Context passed to extension slash-command handlers."""

    name: str
    args: str
    api: LoopAPI


_FRONTEND_ONLY_UI = frozenset({"sidebar", "components"})


class LoopUi:
    """What the loop may ask of the person: `context.ui` in `setup_loop` code.

    Mirrors the half of Pi's `ctx.ui` that is made of plain data: the async
    dialogs `select`/`confirm`/`input`/`editor`, a synchronous `notify`, and
    `set_status`/`set_widget`/`set_title`/`set_editor_text`, which change what
    the frontend shows. Each is a question with a plain answer or a plain
    value to show, so it can be put to a frontend that runs somewhere else.
    Widget objects, the sidebar and key interceptors cannot, and belong to
    `setup_frontend` (see :class:`ExtensionUi`). Every call delegates to the host UI bridge, which
    returns the Pi no-op defaults when no interactive frontend is attached.
    Every member (trivial reads included, matching Pi) asserts the owning
    load generation is still active and raises :class:`ExtensionError` when
    the facade was captured before a `/reload`.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        generation: ExtensionGeneration | None = None,
        *,
        extension_name: str = "",
    ) -> None:
        self._runtime = runtime
        self._generation = generation if generation is not None else ExtensionGeneration()
        self._extension_name = extension_name

    def __getattr__(self, name: str) -> object:
        if name in _FRONTEND_ONLY_UI:
            raise WrongEntryPointError(
                f"`ui.{name}` belongs to the frontend: define `setup_frontend(api)` "
                f"and use `api.ui.{name}` there"
            )
        raise AttributeError(name)

    @property
    def has_ui(self) -> bool:
        """Return whether an interactive UI is attached."""
        self._generation.assert_active()
        return self._runtime.ui.has_ui

    async def select(
        self,
        title: str,
        options: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Prompt the user to pick an option; None on cancel/no UI."""
        self._generation.assert_active()
        return await self._runtime.ui.select(title, options, timeout=timeout)

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        """Ask the user to confirm; True only if confirmed.

        ``confirm_label`` names the confirming button, which reads ``OK``
        without it. ``destructive=True`` marks confirming as removing or
        overwriting something: the dialog starts on Cancel. Frontends that
        cannot show either still ask the question.
        """
        self._generation.assert_active()
        return await self._runtime.ui.confirm(
            title,
            message,
            timeout=timeout,
            **confirm_options(confirm_label, destructive),
        )

    async def input(
        self,
        title: str,
        placeholder: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Prompt the user for text; None on cancel/no UI."""
        self._generation.assert_active()
        return await self._runtime.ui.input(title, placeholder, timeout=timeout)

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        """Show a notification in the UI, if one is attached."""
        self._generation.assert_active()
        self._runtime.ui.notify(message, level)

    async def editor(
        self,
        title: str,
        prefill: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Let the user edit several lines of text; None on cancel/no UI."""
        self._generation.assert_active()
        return await self._runtime.ui.editor(title, prefill, timeout=timeout)

    def set_status(self, key: str, text: str | None) -> None:
        """Show `text` as the status entry `key` (Pi's `setStatus`).

        Each key names one entry, so a later call with the same key replaces
        what the earlier one showed. `None` removes the entry.
        """
        self._generation.assert_active()
        self._runtime.ui.set_status(key, text)

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Show lines of text beside the prompt (Pi's `setWidget`, string form).

        `None` removes the widget `key`. The loop can show text only: a widget
        built by a factory is an object of the frontend's toolkit, and is
        mounted from `setup_frontend` with `api.ui.components.set_slot_widget`.
        """
        self._generation.assert_active()
        shown = None if lines is None else [str(line) for line in lines]
        self._runtime.ui.set_widget(key, shown, placement=placement)

    def set_title(self, title: str) -> None:
        """Set the title of the frontend's window or terminal tab."""
        self._generation.assert_active()
        self._runtime.ui.set_title(title)

    def set_editor_text(self, text: str) -> None:
        """Replace the text of the prompt editor."""
        self._generation.assert_active()
        self._runtime.ui.set_editor_text(text)


class ExtensionUi(LoopUi):
    """The frontend's UI facade: `api.ui` in `setup_frontend` code.

    Adds what only a frontend can host to the dialogs of :class:`LoopUi`: the
    sidebar, and through `components` slot widgets, main views and key
    interceptors.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        generation: ExtensionGeneration | None = None,
        *,
        extension_name: str = "",
    ) -> None:
        super().__init__(runtime, generation, extension_name=extension_name)
        self._sidebar = ExtensionSidebar(runtime, extension_name, self._generation)

    @property
    def sidebar(self) -> ExtensionSidebar:
        """Return this extension's host-framed sidebar capability."""
        self._generation.assert_active()
        return self._sidebar

    @property
    def components(self) -> ComponentBridge:
        """Return the host widget-hosting capability.

        Straight pass-through to the installed UI bridge, which implements the
        :class:`ComponentBridge` members (the TUI hosts real widgets; the
        print-mode bridges are no-ops with ``supports_components == False``).
        Gate widget work on ``api.ui.components.supports_components``.
        A stale facade raises here, before the bridge is ever reachable.
        """
        self._generation.assert_active()
        return cast("ComponentBridge", self._runtime.ui)


class ExtensionContext:
    """Read-only session context exposed to extensions.

    Every property (trivial reads included, matching Pi's context getters)
    asserts the owning load generation is still active, so a context captured
    before a `/reload` raises :class:`ExtensionError` instead of reading the
    reloaded world.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        generation: ExtensionGeneration | None = None,
        *,
        extension_name: str = "",
    ) -> None:
        self._runtime = runtime
        self._generation = generation if generation is not None else ExtensionGeneration()
        self._ui = LoopUi(runtime, self._generation, extension_name=extension_name)

    @property
    def cwd(self) -> Path:
        """Return the session working directory."""
        self._generation.assert_active()
        return self._runtime.session_view.cwd

    @property
    def workspace_label(self) -> str:
        """Return the name the session's workspace is known by: its root.

        Use it where a name for the project is all that is needed, such as a
        record's header or a folder of the extension's own. It is a directory
        of this machine only when the workspace is one.
        """
        self._generation.assert_active()
        return self._runtime.session_view.workspace_label

    @property
    def workspace(self) -> Workspace:
        """Return the session's workspace: its files and the commands run in it.

        Read a project file or run a command through this handle rather than
        with `pathlib` or `subprocess` on `cwd`, so the extension keeps working
        when the workspace is not a directory of this machine.
        """
        self._generation.assert_active()
        return self._runtime.session_view.workspace

    @property
    def executor(self) -> Executor | None:
        """Return the executor that publishes the session's workspace tools.

        An extension that starts a child session passes this, with a workspace
        handle, in the child's `CodingSessionConfig`, so that the child offers
        the same tools as this session, bound to that handle. ``None`` for a
        session whose tools were passed in.
        """
        self._generation.assert_active()
        # Read as the runtime reads the workspace: a stand-in for a session
        # may have neither.
        executor: Executor | None = getattr(self._runtime.session_view, "executor", None)
        return executor

    async def run_tool(self, name: str, arguments: Mapping[str, JSONValue]) -> AgentToolResult:
        """Run a tool an extension registered, for the person rather than the model.

        As ``!`` runs ``bash``: the call is made outside any turn, with the
        workspace, environment and model the session's own calls of the tool
        get, and nothing is added to the conversation. Show the result, or
        send it with `LoopAPI.send_custom_message`. The call takes the steps a
        model's call of the tool takes: its arguments are prepared and
        checked, and the `tool_call` and `tool_result` hooks see it.

        Raises `ToolReportedError` for a result the tool reports as an error,
        which the exception carries, for a call a `tool_call` hook blocks, and
        for arguments that do not fit the tool's parameters; `KeyError` for a
        name no extension registered a tool by. Cancelling the task that
        awaits this sets the call's cancel signal. A tool that has not ended
        `CANCEL_GRACE_SECONDS` later has its task cancelled, and one still
        running as long again after that is abandoned.
        """
        self._generation.assert_active()
        return await self._runtime.run_extension_tool(name, arguments)

    def entries(self, namespace: str) -> tuple[dict[str, JSONValue], ...]:
        """Return what `append_entry` wrote under `namespace`, oldest first.

        The entries on the session's active branch, those written before a
        resume or a `/reload` among them, so an extension that keeps its state
        in the session reads it back here. An entry on a branch the session
        has left is not returned, and comes back when the session returns to
        that branch. Compaction keeps them: it summarizes messages, and an
        entry from before it is still read here.

        Each dictionary is a deep copy, as `transcript` gives copies of the
        messages, so changing one changes nothing in the session.
        """
        self._generation.assert_active()
        # Read as the executor is: a stand-in for a session may keep no entries.
        read = getattr(self._runtime.session_view, "read_custom_entries", None)
        return () if read is None else tuple(copy.deepcopy(data) for data in read(namespace))

    async def create_model_provider(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> CreatedModelProvider:
        """Return a model provider of the extension's own, made as a model switch makes one.

        For a request outside the conversation, such as a side question or a
        child session: it uses the session's providers, extension-registered
        ones included, and credentials, and leaves the session's context and
        prompt cache as they were. `provider` defaults to the session's;
        `model` to the session's model on the session's provider, else the
        provider's default; `thinking_level` to the session's, moved to one the
        model offers. The result names the model the defaults resolved to,
        which is the one to pass to `stream_response`. Close it with `aclose`
        when done.

        Raises ProviderConfigError for an unknown provider or model,
        ValueError for an unknown thinking level, and ExtensionError for a
        session that cannot make one.
        """
        self._generation.assert_active()
        # Read as the executor is: a stand-in for a session may have none.
        create = getattr(self._runtime.session_view, "create_model_provider", None)
        if create is None:
            raise ExtensionError("This session cannot create model providers")
        created: CreatedModelProvider = await create(
            provider=provider, model=model, thinking_level=thinking_level
        )
        return created

    def resolve_model(
        self, *, provider: str | None = None, model: str | None = None
    ) -> ModelChoice:
        """Return the provider and model `create_model_provider` would use, checked.

        It takes the same defaults and makes no provider, and it does not wait,
        so a tool can refuse a choice before it reports anything. The session's
        own provider and model always pass.

        Raises ProviderConfigError for an unknown provider or model, and for a
        provider other than the session's that has no credentials, that is, one
        not in `available_providers`. Raises ExtensionError for a session that
        cannot make providers.
        """
        self._generation.assert_active()
        # Read as `create_model_provider` is: a stand-in for a session may have none.
        resolve = getattr(self._runtime.session_view, "resolve_model_choice", None)
        if resolve is None:
            raise ExtensionError("This session cannot create model providers")
        choice: ModelChoice = resolve(provider=provider, model=model)
        return choice

    @property
    def provider_settings(self) -> ProviderSettings | None:
        """Return the provider settings the session runs with.

        They are its home's, with any model catalog a provider reported while
        the session ran, so they hold every model `resolve_model` accepts. For
        a child session the extension builds with `CodingSession.load`:
        pass them as `CodingSessionConfig.provider_settings`, so the child sizes
        its context and remakes its provider as this session would. None for a
        session made without them.
        """
        self._generation.assert_active()
        settings: ProviderSettings | None = getattr(
            self._runtime.session_view, "provider_settings", None
        )
        return settings

    @property
    def resource_paths(self) -> TauResourcePaths | None:
        """Return where the session finds its home: credentials, settings, resources.

        For a child session the extension builds with `CodingSession.load`:
        pass them as `CodingSessionConfig.resource_paths`, so the child reads
        its credentials, extensions and user skills from this session's home
        and not from `TAU_HOME`. The child gives them its own cwd and decides
        its own project trust. None for a session that does not say.
        """
        self._generation.assert_active()
        paths: TauResourcePaths | None = getattr(self._runtime.session_view, "resource_paths", None)
        return paths

    @property
    def skills(self) -> tuple[Skill, ...]:
        """Return the skills the session finds, as its `/skill:<name>` would.

        They are read from its skill folders under its project trust, and are
        there for a session made with skills off too, which lists none to the
        model. Each is named, to the model, by the path the session's executor
        reads it under. Pass one to `format_skill_invocation` for the text
        `/skill:<name>` would send.
        """
        self._generation.assert_active()
        # Read as the executor is: a stand-in for a session may load none.
        view = self._runtime.session_view
        skills: Sequence[Skill] | None = getattr(view, "discovered_skills", None)
        if skills is None:
            skills = getattr(view, "skills", ())
        return tuple(skills)

    def model_speed(
        self, model: str, *, provider: str | None = None, context_tokens: int = 0
    ) -> ModelSpeed:
        """Return how fast `model` was measured to run, across sessions.

        Tau measures every response into a profile kept under its home (`tau
        profile show`). This reads it: the decode rate at `context_tokens`
        prompt tokens, else the nearest measured, and the uncached prefill
        rate, each None until it rests on enough tokens to trust. `provider`
        None or empty takes the model on any provider. It reads a file; call it off the
        event loop when that matters.
        """
        self._generation.assert_active()
        return measured_speed(
            model,
            provider=provider or None,
            context_tokens=context_tokens,
            paths=self._runtime.paths,
        )

    def skill_invocation(self, name: str, path: Path, content: str, args: str | None = None) -> str:
        """Return the turn `/skill:<name>` sends for a skill file at `path` on the host.

        `content` is the skill's text, front matter off, and `args` follows it as
        the user's instructions. Send it with `send_user_message`, and the TUI
        shows it as a skill. The model is told the path the session's executor
        reads `path` under, which can differ when it does not see the host's files.
        """
        self._generation.assert_active()
        skill = Skill(name=name, path=path, content=content)
        path_map = getattr(self._runtime.session_view, "path_map", None)
        if path_map is not None:
            skill = with_workspace_path(skill, path_map)
        return format_skill_invocation(skill, args)

    @property
    def paths(self) -> TauPaths:
        """Return the resolved Tau filesystem paths for this session."""
        self._generation.assert_active()
        return self._runtime.paths

    @property
    def model(self) -> str:
        """Return the active model name."""
        self._generation.assert_active()
        return self._runtime.session_view.model

    @property
    def provider_name(self) -> str:
        """Return the active provider name."""
        self._generation.assert_active()
        return self._runtime.session_view.provider_name

    @property
    def available_providers(self) -> tuple[str, ...]:
        """Return provider IDs that the active session can call.

        The configured providers that have credentials, the extension-registered
        ones that offer a model, and the session's own provider when there is
        no other.
        """
        self._generation.assert_active()
        return tuple(self._runtime.session_view.available_providers)

    @property
    def available_model_choices(self) -> tuple[ModelChoice, ...]:
        """Return provider/model IDs from the active session's runtime view."""
        self._generation.assert_active()
        return cast("tuple[ModelChoice, ...]", self._runtime.session_view.available_model_choices)

    @property
    def inference_provider(self) -> str | None:
        """Return the active Hugging Face inference-provider pin, if any."""
        self._generation.assert_active()
        return self._runtime.session_view.inference_provider

    @property
    def inference_provider_mode(self) -> str:
        """Return whether Hugging Face routing is automatic or explicitly fixed."""
        self._generation.assert_active()
        return self._runtime.session_view.inference_provider_mode

    @property
    def session_id(self) -> str | None:
        """Return the current session id, if the session is indexed."""
        self._generation.assert_active()
        return self._runtime.session_view.session_id

    @property
    def parent_session_id(self) -> str | None:
        """Return the id of the session that started this one as a child.

        None in a session that is not a child, or whose parent has no id.
        Readable in `setup_loop`, before the session is bound.
        """
        self._generation.assert_active()
        launch = self._runtime.launch
        return None if launch is None else launch.parent_session_id

    @property
    def session_name(self) -> str | None:
        """Return the session's human-friendly name, if it has one."""
        self._generation.assert_active()
        return self._runtime.session_view.session_name

    @property
    def thinking_level(self) -> str:
        """Return the active thinking mode for future turns."""
        self._generation.assert_active()
        return self._runtime.session_view.thinking_level

    @property
    def available_thinking_levels(self) -> tuple[str, ...]:
        """Return the thinking modes the active model supports; empty when it has none."""
        self._generation.assert_active()
        return tuple(self._runtime.session_view.available_thinking_levels)

    @property
    def system_prompt(self) -> str:
        """Return the active system prompt."""
        self._generation.assert_active()
        return self._runtime.session_view.system_prompt

    @property
    def project_trust_resolution(self) -> ProjectTrustResolution | None:
        """Return the completed project-input trust decision for the session cwd.

        The resolution is a frozen snapshot with the ``trusted`` decision plus
        ``source``/``saved_path`` diagnostics. It is ``None`` only for sessions
        that never resolved trust (for example a bare ``CodingSession`` built
        outside ``CodingSession.load``). During a ``session_start("reload")``
        hook it still reflects the outgoing generation's decision, like every
        other session property read at that point.
        """
        self._generation.assert_active()
        return self._runtime.session_view.project_trust_resolution

    @property
    def project_trusted(self) -> bool:
        """Return whether the session cwd's project inputs were approved.

        A host that constructs child ``CodingSession``s (e.g. subagents) should
        forward this as ``CodingSessionConfig(trust_override="approve")`` when
        ``True`` and ``"decline"`` when ``False``, so children inherit the
        user's decision instead of re-resolving headlessly as untrusted.
        """
        self._generation.assert_active()
        resolution = self._runtime.session_view.project_trust_resolution
        return resolution is not None and resolution.trusted

    @property
    def is_running(self) -> bool:
        """Return whether an agent run is currently active."""
        self._generation.assert_active()
        return self._runtime.session_view.is_running

    @property
    def switched_off_tools(self) -> frozenset[str]:
        """The tool names switched off with `LoopAPI.set_tools_enabled`."""
        self._generation.assert_active()
        return self._runtime.session_view.switched_off_tool_names

    @property
    def transcript(self) -> tuple[AgentMessage, ...]:
        """Return the active-path parent conversation as read-only copies.

        Mirrors the read access Pi extensions get via
        ``ctx.sessionManager.getBranch()``: the user/assistant/tool messages on
        the current branch, with compaction and branch summaries already folded
        in as ``UserMessage`` entries (Tau has no separate summary message
        type). Each message is deep-copied so an extension mutating a returned
        object cannot corrupt the live session transcript.
        """
        self._generation.assert_active()
        messages = self._runtime.session_view.messages
        return tuple(message.model_copy(deep=True) for message in messages)

    @property
    def has_ui(self) -> bool:
        """Return whether an interactive UI is attached."""
        self._generation.assert_active()
        return self._runtime.ui.has_ui

    @property
    def ui(self) -> LoopUi:
        """Return the dialog facade (the dialog half of Pi's `ctx.ui`).

        Use `await context.ui.select/confirm/input(...)` to drive dialogs.
        A command handler holds up the prompt until it has answered (see the
        docs), so a `/command` that needs a dialog should spawn a loop task
        that awaits `context.ui`.
        """
        self._generation.assert_active()
        return self._ui


BusHandler = Callable[[object], object]


class ExtensionEvents:
    """Event bus shared by all loaded extensions (Pi's ``pi.events``).

    Channels are plain strings; by convention they are prefixed with the
    emitting extension's name (``myext:worker_start``). ``emit`` is synchronous
    and fire-and-forget: each handler on the channel runs in subscription order,
    one that returns an awaitable is scheduled on the running loop, and one that
    raises is recorded as a diagnostic without stopping the rest. A subscription
    belongs to the extension that made it and ends with it on reload.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        source_id: str,
        generation: ExtensionGeneration,
    ) -> None:
        self._runtime = runtime
        self._source_id = source_id
        self._generation = generation

    def emit(self, channel: str, data: object = None) -> None:
        """Hand ``data`` to every handler subscribed to ``channel``."""
        self._generation.assert_active()
        self._runtime.bus_emit(channel, data)

    def on(self, channel: str, handler: BusHandler) -> Callable[[], None]:
        """Subscribe ``handler(data)`` to ``channel``; returns a call that unsubscribes."""
        self._generation.assert_active()
        return self._runtime.bus_on(self._source_id, channel, handler)


def _wrong_entry_point(api: str, name: str, home: Mapping[str, str]) -> Exception:
    """Return the error for `name` asked of an API object that does not offer it."""
    entry_point = home.get(name)
    if entry_point is None:
        return AttributeError(f"{api} has no attribute {name!r}")
    return WrongEntryPointError(
        f"`{name}` is not available in {api}: define `{entry_point}(api)` and call it there"
    )


# Where each registration lives, so that asking the wrong API object for one
# says which entry point has it.
_FRONTEND_NAMES = dict.fromkeys(
    ("register_message_renderer", "register_tool_renderer", "ui"), "setup_frontend"
)
_LOOP_NAMES = dict.fromkeys(
    (
        "context",
        "launch_data",
        "on",
        "register_command",
        "register_prompt_prefix",
        "register_provider",
        "update_provider",
        "register_local_backend",
        "add_prompt_guideline",
        "add_prompt_section",
        "set_prompt_section",
        "add_compaction_instructions",
        "register_skill_dir",
        "send_user_message",
        "send_custom_message",
        "append_entry",
        "set_label",
        "set_inference_provider",
        "start_child",
        "resume_child",
    ),
    "setup_loop",
)


class LoopAPI:
    """The object handed to an extension's `setup_loop(api)` entry point.

    It holds everything that decides what the model is sent and what the
    session records: lifecycle hooks, prompt sections, providers, commands,
    tools that run in the loop's own process, and the shared event bus. It has
    no widgets and no renderers; those belong to `setup_frontend`.

    Every method and property asserts the load generation first (Pi's
    ``assertActive`` parity): after `/reload` replaces the registration set,
    an API object captured by the previous instance raises
    :class:`ExtensionError` on any use instead of silently acting against
    the new world.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        extension_name: str,
        generation: ExtensionGeneration | None = None,
        *,
        source_id: str | None = None,
    ) -> None:
        self._runtime = runtime
        self._extension_name = extension_name
        self._source_id = source_id or f"extension-name:{extension_name}"
        self._generation = generation if generation is not None else ExtensionGeneration()
        self._context = ExtensionContext(
            runtime,
            self._generation,
            extension_name=extension_name,
        )
        self._events = ExtensionEvents(runtime, self._source_id, self._generation)

    def __getattr__(self, name: str) -> object:
        raise _wrong_entry_point("setup_loop", name, _FRONTEND_NAMES)

    @property
    def name(self) -> str:
        """Return this extension's name."""
        self._generation.assert_active()
        return self._extension_name

    @property
    def context(self) -> ExtensionContext:
        """Return read-only session context."""
        self._generation.assert_active()
        return self._context

    @property
    def events(self) -> ExtensionEvents:
        """Return the event bus shared by every loaded extension."""
        self._generation.assert_active()
        return self._events

    @property
    def launch_data(self) -> dict[str, JSONValue] | None:
        """Return the `ChildSpec.data` this session was started with as a child.

        None in a session that is not a child, or whose spec gave no data.
        It is one free-form JSON object for all the child's extensions, read
        here in `setup_loop` or later; each read is a fresh copy. The parent's
        id is `context.parent_session_id`.
        """
        self._generation.assert_active()
        launch = self._runtime.launch
        return None if launch is None else launch.launch_data()

    def set_inference_provider(self, route: str | None) -> str:
        """Select or reset the active Hugging Face session route."""
        self._generation.assert_active()
        return self._runtime.session_view.set_inference_provider(route)

    def register_tool(self, tool: AgentTool) -> None:
        """Register a tool that runs in the loop's process (first per name wins).

        This is the place for a tool that needs the session: one that reads the
        transcript, queues a message, or starts a child agent. A tool that acts
        on the workspace belongs to `setup_executor`. How the tool's row is
        drawn is the frontend's business: register `render_call` and
        `render_result` with `setup_frontend`'s `register_tool_renderer`.
        """
        self._generation.assert_active()
        self._runtime.register_tool(self._source_id, self._extension_name, tool)

    def set_tools_enabled(self, names: Iterable[str], enabled: bool) -> tuple[str, ...]:
        """Switch the named tools off, or back on; return the names that changed.

        A tool switched off leaves the model's tool list and the system prompt
        until it is switched on again, across a reload and across starting or
        resuming another session. Names the session has no tool by, or that
        are already as asked, are ignored. Raises `RuntimeError` during a run.
        """
        self._generation.assert_active()
        return self._runtime.session_view.set_tools_enabled(names, enabled)

    def register_provider(self, provider: DynamicProvider) -> None:
        """Register or atomically replace this source's dynamic provider layer."""
        self._generation.assert_active()
        self._runtime.register_provider(self._source_id, provider)

    def update_provider(self, provider: DynamicProvider) -> bool:
        """Update this source's provider snapshot while preserving its layer token."""
        self._generation.assert_active()
        return self._runtime.update_provider(self._source_id, provider)

    def register_local_backend(self, backend: LocalBackend) -> None:
        """Register a backend paired with this source's provider layer."""
        self._generation.assert_active()
        self._runtime.register_local_backend(self._source_id, backend)

    def register_command(
        self,
        name: str,
        handler: ExtensionCommandHandler,
        *,
        description: str = "",
        usage: str | None = None,
        aliases: tuple[str, ...] = (),
    ) -> None:
        """Register a slash command backed by this extension."""
        self._generation.assert_active()
        self._runtime.register_command(
            self._source_id,
            self._extension_name,
            name,
            handler,
            description=description,
            usage=usage,
            aliases=aliases,
        )

    def register_prompt_prefix(
        self,
        prefix: str,
        handler: PromptPrefixHandler,
        *,
        description: str,
        runs_during_run: bool = False,
        complete: PromptPrefixCompleter | None = None,
    ) -> None:
        """Send prompts that start with `prefix` to `handler`, as `!` goes to the shell.

        `prefix` is one of `$ % & : ; = ? ^`, characters that start no Markdown
        and few prompts; `!` is the session's own. Typed twice, the prefix
        makes the prompt private, and the handler is told so. The handler adds
        what it wants to the conversation, with `send_custom_message(...,
        trigger_turn=False)`, and returns a notice for the person, or None.

        A frontend highlights such a prompt as it is typed and sends it to the
        handler instead of the model. With `runs_during_run` false, the
        default, the prompt is refused while the agent runs.

        `complete`, if given, completes the prompt's text as it is typed: it is
        called with the text after the prefix and the cursor's offset in it,
        and answers with a `PromptCompletion`, or None. A frontend asks it in
        the background and drops answers for text that has since changed.
        """
        self._generation.assert_active()
        self._runtime.register_prompt_prefix(
            self._source_id,
            self._extension_name,
            prefix,
            handler,
            description=description,
            runs_during_run=runs_during_run,
            complete=complete,
        )

    def add_prompt_guideline(self, guideline: str) -> None:
        """Add a standalone guideline line to the system prompt.

        Tool-attached guidance belongs on the tool (`prompt_snippet`,
        `prompt_guidelines`); this is for behavioral guidance not tied to
        any tool. Duplicate lines are de-duplicated at prompt build time.
        """
        self._generation.assert_active()
        self._runtime.register_prompt_guideline(self._source_id, self._extension_name, guideline)

    def add_prompt_section(self, title: str | None, body: str) -> None:
        """Append a free-form, optionally titled section to the system prompt.

        Use this for structured, always-on extension context such as procedures,
        paragraphs, and code blocks. Use :meth:`add_prompt_guideline` for one
        behavioral bullet instead.
        """
        self._generation.assert_active()
        self._runtime.register_prompt_section(
            self._source_id,
            self._extension_name,
            title,
            body,
        )

    def add_compaction_instructions(self, instructions: str) -> None:
        """Add focus for the summarizer that writes compaction summaries.

        The text joins any instructions a manual `/compact` gives. Use it for
        state the summary must carry or must not invent, such as which records
        are authoritative. Branch summaries do not use it.
        """
        self._generation.assert_active()
        self._runtime.register_compaction_instruction(
            self._source_id, self._extension_name, instructions
        )

    def set_prompt_section(self, title: str, body: str | None) -> None:
        """Replace this extension's prompt section titled `title`; no body removes it.

        Unlike :meth:`add_prompt_section` this may be called after load, from a
        tool or an event handler: the session rebuilds its system prompt, and a
        run going on sends the new one with its next request. Use it for
        context whose truth changes mid-session, such as a project set up by a
        tool the model just called.
        """
        self._generation.assert_active()
        self._runtime.set_prompt_section(self._source_id, self._extension_name, title, body)

    def set_tool_env(self, name: str, value: str | None) -> None:
        """Set an environment variable for the commands the session's tools run.

        From the next tool call on, `bash` runs its commands, the model's and
        the user's `!` commands alike, with `name` set to `value`, and an
        extension tool that runs in the executor finds it in its call's
        `ToolCallContext.env`. None removes the addition; it cannot unset a
        variable the executor inherited. It reaches the executor whether that
        runs in this process or in its own, and survives that process
        restarting. This process's own environment is not changed. The
        variable belongs to the extension that set it last, and is dropped on
        its failed setup, on reload, and on runtime retirement. A child that
        `start_child` starts inherits what is set when it loads, under what
        its `ChildSpec.tool_env` adds; a session another extension builds
        with `CodingSession.load` does not.
        """
        self._generation.assert_active()
        self._runtime.set_tool_env(self._source_id, name, value)

    def register_skill_dir(self, path: str | Path) -> None:
        """Contribute a directory of skills, loaded from disk without copying.

        ``path`` must be a skills directory: a directory whose subdirectories
        each contain a ``SKILL.md`` file (the Agent Skills layout), such as a
        plugin's ``skills/`` tree. Contributed skills load at the lowest
        precedence, so a user or project skill overrides a same-named skill from
        a plugin. Missing or non-directory paths are ignored with a
        diagnostic. The contribution is owned by this extension and dropped on
        failed setup, reload, and runtime retirement.
        """
        self._generation.assert_active()
        self._runtime.register_skill_dir(self._source_id, self._extension_name, path)

    def on(
        self,
        event: str,
        handler: ExtensionHandler | None = None,
    ) -> Callable[[ExtensionHandler], ExtensionHandler] | ExtensionHandler:
        """Subscribe to an event, directly or as a decorator."""
        self._generation.assert_active()
        if handler is not None:
            self._runtime.subscribe(self._source_id, event, handler)
            return handler

        def decorator(decorated: ExtensionHandler) -> ExtensionHandler:
            self._generation.assert_active()
            self._runtime.subscribe(self._source_id, event, decorated)
            return decorated

        return decorator

    def send_user_message(
        self,
        content: str,
        *,
        deliver_as: DeliverAs = "follow_up",
    ) -> None:
        """Queue a user message for the active or next agent run."""
        self._generation.assert_active()
        self._runtime.send_user_message(content, deliver_as=deliver_as)

    def send_custom_message(
        self,
        content: str,
        *,
        custom_type: str,
        details: dict[str, JSONValue] | None = None,
        deliver_as: DeliverAs = "follow_up",
        trigger_turn: bool = True,
        exclude_from_context: bool = False,
    ) -> None:
        """Send a custom message that renders via a registered renderer.

        Ports Pi's ``sendMessage``: ``content`` enters LLM context, while
        ``custom_type``/``details`` let a registered renderer format the
        transcript block. During a run the message is queued for it, as
        ``deliver_as`` says. On an idle session, with ``trigger_turn`` (the
        default) the message starts a turn, mirroring ``send_user_message``;
        with ``trigger_turn=False`` it is added to the conversation at once,
        without one, and the model reads it with the next prompt. Sent from
        an ``input`` handler, it is shown at once too (see
        `CodingSession.append_custom_message`).

        With ``exclude_from_context`` the message is shown and kept in the
        session, but never sent to the model, and starts no turn.
        """
        self._generation.assert_active()
        self._runtime.send_custom_message(
            content,
            custom_type=custom_type,
            details=details,
            deliver_as=deliver_as,
            trigger_turn=trigger_turn,
            exclude_from_context=exclude_from_context,
        )

    async def append_entry(self, namespace: str, data: dict[str, JSONValue]) -> None:
        """Persist extension-owned data to the session as a custom entry."""
        self._generation.assert_active()
        await self._runtime.append_custom_entry(namespace, data)

    async def set_label(self, entry_id: str, label: str | None) -> None:
        """Set or clear a bookmark on an existing session entry."""
        self._generation.assert_active()
        await self._runtime.set_label(entry_id, label)

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        """Show a notification in the UI, if one is attached."""
        self._generation.assert_active()
        self._runtime.ui.notify(message, level)

    async def start_child(self, spec: ChildSpec) -> ChildHandle:
        """Start a child session, and return a hold on its run.

        The child is a session of its own, loaded in this process with the
        extensions this one loads. Unless `spec` gives it a `cwd` or a `fork`,
        it acts on this session's workspace through its executor. Its session
        is a JSONL file under the project's session directory, in
        ``children/<id>.jsonl``, and this session records it as a
        ``tau:child`` custom entry, which is how `resume_child` finds it.

        Children do not outlive this session: closing it, `/reload`, and
        moving to another session (`/new`, `/resume`) cancel and close the
        children still loading or running, before `session_shutdown`, and
        refuse new ones meanwhile with RuntimeError. A child whose run raises
        ends with an ``"error"`` result; this session goes on. Raises what
        loading the child raised, e.g. ProviderConfigError for an unknown
        provider or model.
        """
        self._generation.assert_active()
        return await self._runtime.start_child(spec)

    async def resume_child(self, child_id: str, prompt: str) -> ChildHandle:
        """Continue child `child_id` from its session file, on `prompt`.

        The child's history is read back from its file, so this works on a
        dropped handle, after `/reload`, and after the process restarted, as
        long as this session recorded the child on its current branch. It runs
        with the model, tools, turn budget, launch data and `tool_env` it was
        started with; what it inherits from this session is read again. Raises
        ValueError for a child this session did not record, or one that ran in
        a worktree (which was removed when it ended), FileNotFoundError when
        its session file is gone, and RuntimeError while the child is still
        loading or running, or this session is closing.
        """
        self._generation.assert_active()
        return await self._runtime.resume_child(child_id, prompt)


class ExecutorAPI:
    """The object handed to an extension's `setup_executor(api)` entry point.

    An executor owns a workspace and the tools that act on it. All this API
    offers is `register_tool`: nothing about the session, the model or the
    screen is reachable from here, because the executor may run on another
    machine from all three.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        extension_name: str,
        generation: ExtensionGeneration,
        *,
        source_id: str,
    ) -> None:
        self._runtime = runtime
        self._extension_name = extension_name
        self._source_id = source_id
        self._generation = generation

    def __getattr__(self, name: str) -> object:
        raise _wrong_entry_point("setup_executor", name, _LOOP_NAMES | _FRONTEND_NAMES)

    @property
    def name(self) -> str:
        """Return this extension's name."""
        self._generation.assert_active()
        return self._extension_name

    def register_tool(
        self,
        spec: ToolSpec,
        execute: ToolExecute,
        *,
        prepare_arguments: ToolPrepare | None = None,
    ) -> None:
        """Publish a tool that acts on the workspace (first per name wins).

        `spec` is what the model is told about the tool. `execute(arguments,
        ctx)` runs one call and returns a `ToolOutcome`; `ctx.workspace` is the
        calling session's workspace, and every file read or command run should
        go through it. `prepare_arguments`, when given, rewrites a model's raw
        arguments into the shape the schema describes before they are checked.
        `spec.has_prepare` is set to match, so an author need not set it.
        """
        self._generation.assert_active()
        self._runtime.register_executor_tool(
            self._source_id,
            self._extension_name,
            spec,
            execute,
            prepare_arguments=prepare_arguments,
        )


class FrontendEvents:
    """The shared event bus as a frontend sees it: it listens and does not emit."""

    def __init__(
        self,
        runtime: ExtensionRuntime,
        source_id: str,
        generation: ExtensionGeneration,
    ) -> None:
        self._runtime = runtime
        self._source_id = source_id
        self._generation = generation

    def on(self, channel: str, handler: BusHandler) -> Callable[[], None]:
        """Subscribe ``handler(data)`` to ``channel``; returns a call that unsubscribes."""
        self._generation.assert_active()
        return self._runtime.bus_on(self._source_id, channel, handler)

    def __getattr__(self, name: str) -> object:
        # Reached only for a name this object lacks: `emit` is the loop's.
        raise _wrong_entry_point("setup_frontend", f"events.{name}", {"events.emit": "setup_loop"})


class FrontendAPI:
    """The object handed to an extension's `setup_frontend(api)` entry point.

    It holds everything that draws: renderers for custom messages and for a
    tool's row, and through `ui` the sidebar, slot widgets, main views and key
    interceptors. It cannot change the session. A frontend learns what the
    session is doing by listening on the event bus, where the extension's
    `setup_loop` half publishes what the frontend should show.
    """

    def __init__(
        self,
        runtime: ExtensionRuntime,
        extension_name: str,
        generation: ExtensionGeneration,
        *,
        source_id: str,
    ) -> None:
        self._runtime = runtime
        self._extension_name = extension_name
        self._source_id = source_id
        self._generation = generation
        self._ui = ExtensionUi(runtime, generation, extension_name=extension_name)
        self._events = FrontendEvents(runtime, source_id, generation)

    def __getattr__(self, name: str) -> object:
        raise _wrong_entry_point("setup_frontend", name, _LOOP_NAMES)

    @property
    def name(self) -> str:
        """Return this extension's name."""
        self._generation.assert_active()
        return self._extension_name

    @property
    def ui(self) -> ExtensionUi:
        """Return the UI facade: dialogs, the sidebar, and `components`."""
        self._generation.assert_active()
        return self._ui

    @property
    def events(self) -> FrontendEvents:
        """Return the event bus, to listen on."""
        self._generation.assert_active()
        return self._events

    def register_message_renderer(
        self,
        custom_type: str,
        renderer: MessageRenderer,
    ) -> None:
        """Register a renderer for custom messages with this ``custom_type``.

        Ports Pi's ``registerMessageRenderer``: the first registration per
        ``custom_type`` wins. The renderer receives a :class:`CustomMessageView`
        and :class:`MessageRenderOptions` and returns a Rich-markup string; it
        must not return a Textual widget (that keeps extensions TUI-free).
        """
        self._generation.assert_active()
        self._runtime.register_message_renderer(
            self._source_id, self._extension_name, custom_type, renderer
        )

    def register_tool_renderer(
        self,
        tool_name: str,
        *,
        render_call: ToolCallRenderer | None = None,
        render_result: ToolResultRenderer | None = None,
    ) -> None:
        """Register how the row of the tool named ``tool_name`` is drawn.

        ``render_call(arguments)`` returns the line shown for a call, and
        ``render_result(result, expanded=...)`` the markup shown for its
        result. Either may return ``None`` to fall back to the generic
        formatting. The renderer is found by the tool's name, so the tool may
        be registered by this extension's `setup_loop` or `setup_executor`, now
        or later. An extension draws the rows of its own tools only: a
        renderer for a tool another extension owns is ignored, with a
        diagnostic the first time the row is drawn.
        """
        self._generation.assert_active()
        self._runtime.register_tool_renderer(
            self._source_id,
            self._extension_name,
            tool_name,
            render_call=render_call,
            render_result=render_result,
        )


@dataclass(slots=True)
class RegisteredExtension:
    """Book-keeping for one loaded extension inside the runtime."""

    name: str
    source_id: str
    path: Path | None
    api: LoopAPI
    source: Literal["built-in", "user", "explicit", "project", "package"] = "explicit"
    hidden: bool = False
    handlers: dict[str, list[ExtensionHandler]] = field(default_factory=dict)
