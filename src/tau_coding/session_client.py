"""What a frontend holds in place of a coding session.

A frontend that runs beside its session can call the session directly. One that
runs somewhere else cannot, and has only what a connection carries: calls it
makes, their answers, and events sent back. `SessionClient` is that surface,
written as a plain Python interface so the same frontend code runs against a
session in its own process (`LocalSessionClient`) and, later, against one
reached over a wire.

Three rules follow from the wire, and the interface keeps them now so that
adding the wire changes no caller:

* every call is `async`, because an answer may have to travel;
* what a call takes and returns is data, or a `Sink` the answer is streamed
  to; and
* nothing is read from the session synchronously. A frontend that needs the
  model's name while it renders reads it from a `SessionState` it keeps
  itself, which the client feeds with `SessionStateChanged` events.

Two members are not data and are marked as such: `workspace`, which is a
capability of its own with its own remote form, and `frontend_host`, which
exists only while frontend extension code runs in the session's process.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from tau_agent.messages import AgentMessage, AssistantMessage
from tau_agent.session.entries import SessionEntry
from tau_agent.tools import AgentTool, AgentToolResult
from tau_agent.types import JSONValue
from tau_coding.commands import CommandRegistry, CommandResult
from tau_coding.events import QueueUpdateEvent
from tau_coding.extensions.api import NotifyLevel, Placement, UiBridge
from tau_coding.prompt_templates import PromptTemplate
from tau_coding.reasoning_guard import ReasoningGuardSetting
from tau_coding.session_manager import CodingSessionRecord
from tau_coding.session_stats import SessionStats
from tau_coding.session_types import (
    TERMINAL_COMMAND_PREFIX,
    ExtensionChoice,
    ManualCompactionResult,
    ModelChoice,
    PromptCompletion,
    PromptPrefix,
    PromptPrefixResult,
    QueuePromptResult,
    SessionSetting,
    SessionTreeBranchResult,
    SessionTreeChoice,
    TerminalCommandResult,
)
from tau_coding.skills import Skill
from tau_coding.system_prompt import ProjectContextFile
from tau_exec import Sink, Workspace

if TYPE_CHECKING:
    from tau_coding.credentials import OAuthCredential
    from tau_coding.project_trust import ProjectTrustResolution
    from tau_coding.provider_admin import ProviderEdit, ProviderInfo, ProviderProbe, ServedModel
    from tau_coding.provider_login import CustomProviderLogin, LogoutResult
    from tau_coding.reload import CodingReloadSummary
    from tau_coding.resources import ResourceDiagnostic, ThemeFile

StreamingBehavior = Literal["steer", "follow_up"]
PromptSource = Literal["interactive", "extension"]

#: Calls a session may lack. A client lists the ones its session answers in
#: `SessionSnapshot.capabilities`, and a frontend asks before offering a
#: control that needs one, as it asks a workspace for its features.
OPTIONAL_CALLS: frozenset[str] = frozenset(
    {
        "abandon_settle_hooks",
        "branch_to_entry",
        "cancel",
        "cycle_scoped_model",
        "cycle_thinking_level",
        "new_session",
        "pop_latest_follow_up_message",
        "pop_latest_steering_message",
        "queue_follow_up_message",
        "refresh_model_catalogs",
        "run_terminal_command",
        "sessions",
        "archive_project",
        "archive_session",
        "unarchive_project",
        "unarchive_session",
        "set_label",
        "set_thinking_default",
        "set_thinking_level",
        "toggle_scoped_model",
        "tree_choices",
    }
)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """What the session's configuration says of one model.

    The answer of `SessionClient.describe_models`. A frontend that lists
    models with their limits and prices has it from here: the provider
    settings it would otherwise read are on the session's machine.

    `thinking_default`, `can_star` and `can_set_thinking_default` are what
    the user saved and may save. Only `describe_models` fills them; in
    `SessionSnapshot.model_info` they keep their defaults.
    """

    provider_name: str
    model: str
    name: str
    api: str
    base_url: str
    reasoning: bool
    input: tuple[str, ...]
    context_window: int
    max_tokens: int
    cost: Mapping[str, float]
    #: The thinking levels the model offers, empty when it has none.
    thinking_levels: tuple[str, ...] = ()
    #: The saved level a switch to the model starts at, over the current one;
    #: None when none is saved.
    thinking_default: str | None = None
    #: Whether `toggle_scoped_model` may add or remove the model.
    can_star: bool = False
    #: Whether `set_thinking_default` may save a default for the model.
    can_set_thinking_default: bool = False


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """Everything a frontend reads from a session, as of one moment.

    The transcript is not here. It is long, changes with every event of a
    run, and a frontend builds it from those events; it is sent whole only
    when it is replaced (`TranscriptReplaced`).
    """

    cwd: Path
    session_id: str | None = None
    session_title: str | None = None
    provider_name: str = ""
    model: str = ""
    thinking_level: str | None = None
    #: `None` when the session does not say which levels its model has.
    available_thinking_levels: tuple[str, ...] | None = None
    #: The level clearing the thinking level returns to, `None` without levels.
    default_thinking_level: str | None = None
    available_models: tuple[str, ...] = ()
    available_providers: tuple[str, ...] = ()
    available_model_choices: tuple[ModelChoice, ...] = ()
    scoped_model_choices: tuple[ModelChoice, ...] = ()
    has_stale_active_model: bool = False
    has_pending_selection: bool = False
    is_running: bool = False
    #: `None` when the session does not say; a frontend then goes by
    #: `is_running`.
    can_queue_messages: bool | None = None
    #: The queued messages, or `None` for a session that keeps no queue.
    queue: QueueUpdateEvent | None = None
    tools: tuple[AgentTool, ...] = ()
    extension_tool_sources: Mapping[str, str] | None = None
    extension_names: tuple[str, ...] = ()
    #: The user and package extensions `/extensions` can switch off or on.
    available_extensions: tuple[ExtensionChoice, ...] = ()
    #: The prefixes that send a prompt elsewhere than the model, `!` first.
    prompt_prefixes: tuple[PromptPrefix, ...] = (TERMINAL_COMMAND_PREFIX,)
    skills: tuple[Skill, ...] = ()
    prompt_templates: tuple[PromptTemplate, ...] = ()
    context_files: tuple[ProjectContextFile, ...] = ()
    system_prompt_files: tuple[Path, ...] = ()
    cli_append_system_prompt_paths: tuple[Path, ...] = ()
    context_token_estimate: int = 0
    has_provider_context_usage: bool = False
    auto_compact_token_threshold: int | None = None
    auto_compaction_enabled: bool = True
    #: Whether an idle session keeps its 1-hour prompt cache warm.
    cache_keepalive_enabled: bool = False
    #: Whether an idle session compacts before its prompt cache lapses.
    timed_compaction_enabled: bool = False
    #: The settings changed since the session started; the rest have the value
    #: the session started with.
    changed_settings: tuple[SessionSetting, ...] = ()
    context_window_tokens: int = 0
    #: The model's window where something declares it, `None` when it is a guess.
    declared_context_window_tokens: int | None = None
    reasoning_guard_enabled: bool = False
    #: The per-turn thinking budget in force, `None` when there is none.
    reasoning_budget_chars: int | None = None
    queued_message_count: int = 0
    #: The file the session is kept in, on the machine the loop runs on.
    session_file: Path | None = None
    active_leaf_id: str | None = None
    #: What the configuration says of the selected model.
    model_info: ModelInfo | None = None
    session_stats: SessionStats = SessionStats()
    command_registry: CommandRegistry | None = None
    resource_diagnostics: tuple[ResourceDiagnostic, ...] = ()
    project_trust_resolution: ProjectTrustResolution | None = None
    last_diagnostic_log_path: Path | None = None
    capabilities: frozenset[str] = frozenset()
    #: False for a session that writes no `providers.json`, as a child
    #: session does not; it refuses a login, so a frontend asks first.
    saves_provider_settings: bool = True


SNAPSHOT_FIELDS: tuple[str, ...] = tuple(field.name for field in fields(SessionSnapshot))


@dataclass(frozen=True, slots=True)
class SessionStateChanged:
    """The session's state is now `snapshot`."""

    snapshot: SessionSnapshot


@dataclass(frozen=True, slots=True)
class TranscriptReplaced:
    """The conversation is now `messages`: after a resume, a branch, a compaction."""

    messages: tuple[AgentMessage, ...]


SessionEvent = SessionStateChanged | TranscriptReplaced


@dataclass(frozen=True, slots=True)
class SessionAttachment:
    """What `SessionClient.attach` answers with: the state to start from."""

    snapshot: SessionSnapshot
    messages: tuple[AgentMessage, ...]


#: Which sessions `SessionClient.list_sessions` answers with: those of the
#: session's own directory, every indexed one with those first, or the archive.
SessionScope = Literal["local", "all", "archived"]


TurnRequestedCallback = Callable[[str, str | None, dict[str, JSONValue] | None], None]


class Frontend(Protocol):
    """What a session asks of the frontend that shows it.

    These are the calls of an extension's `context.ui`, and Pi's extension UI
    methods: questions the person answers, and things to show them. Every
    argument and every answer is data, so the session can put each call to a
    frontend in another process. A frontend gives one of these to
    `SessionClient.attach_frontend`.

    `timeout` is in seconds. The session stops waiting when it passes; the
    frontend should then close what it was showing.
    """

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        """Show a notification."""
        ...

    async def select(
        self, title: str, options: Sequence[str], *, timeout: float | None = None
    ) -> str | None:
        """Have the person pick one option; None when they cancel."""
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
        """Have the person confirm; True only when they do.

        ``confirm_label`` names the confirming button and ``destructive``
        starts the dialog on Cancel. Each is passed only when set, so a
        frontend may leave them out of its signature.
        """
        ...

    async def input(
        self, title: str, placeholder: str = "", *, timeout: float | None = None
    ) -> str | None:
        """Have the person enter a line of text; None when they cancel."""
        ...

    async def editor(
        self, title: str, prefill: str = "", *, timeout: float | None = None
    ) -> str | None:
        """Have the person edit several lines of text; None when they cancel."""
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
        """Set the title of the window or terminal tab."""
        ...

    def set_editor_text(self, text: str) -> None:
        """Replace the text of the prompt editor."""
        ...


class FrontendHost(Protocol):
    """The session's extension runtime, as a frontend in its process sees it.

    Extension widgets, renderers and key handlers are objects of the
    frontend's toolkit and cannot be sent anywhere. While frontend extension
    code is loaded by the session's own runtime, a frontend in that process
    binds to it through this. A client whose session is elsewhere has no
    host; see `SessionClient.frontend_host`.
    """

    @property
    def local_backend_registry(self) -> Any:
        """The local model backends the runtime's extensions registered."""
        ...

    def set_ui_bridge(self, ui: UiBridge) -> None: ...

    def set_turn_requested_callback(self, callback: TurnRequestedCallback | None) -> None: ...

    def render_custom_message(
        self,
        custom_type: str,
        content: str,
        details: Mapping[str, JSONValue] | None,
        expanded: bool,
    ) -> str | None: ...

    def render_tool_call(self, name: str, arguments: Mapping[str, JSONValue]) -> str | None: ...

    def render_tool_result(
        self, tool_name: str, result: AgentToolResult, expanded: bool
    ) -> str | None: ...

    def record_ui_failure(self, extension: str, context: str, exc: BaseException) -> None: ...


@runtime_checkable
class SessionClient(Protocol):
    """A coding session, as a frontend holds it."""

    # -- state ---------------------------------------------------------------

    async def attach(self, events: Sink[SessionEvent]) -> SessionAttachment:
        """Start sending this session's state to `events`; answer with it as it is."""
        ...

    async def detach(self, events: Sink[SessionEvent]) -> None:
        """Stop sending to `events`, and end it."""
        ...

    @property
    def workspace(self) -> Workspace | None:
        """The files the session works on, or `None` when it has no workspace."""
        ...

    @property
    def frontend_host(self) -> FrontendHost | None:
        """The extension runtime to bind to, or `None` when it is out of reach."""
        ...

    async def attach_frontend(self, frontend: Frontend | None) -> None:
        """Have the session put its questions and what it shows to `frontend`.

        A session has one frontend at a time: attaching replaces the one
        before, and `None` leaves the session with none, as a headless run is.
        A frontend that binds to `frontend_host` gives that its UI bridge and
        does not call this as well.
        """
        ...

    # -- running -------------------------------------------------------------

    async def emit_pending_session_start(self) -> None: ...

    async def prompt(
        self,
        content: str,
        events: Sink[Any],
        *,
        streaming_behavior: StreamingBehavior | None = None,
        source: PromptSource = "interactive",
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        prepared: bool = False,
    ) -> None:
        """Run a turn, putting each of its events to `events`.

        Returns when the run is over and `events` has been ended. The state
        the run left, and the conversation, are sent to attached sinks before
        `events` is ended. A `put` that raises stops the delivery: the run is
        closed and the error is raised from here. Cancelling the task that
        awaits this cancels the run.
        """
        ...

    async def queue_prompt(
        self,
        content: str,
        *,
        streaming_behavior: StreamingBehavior,
        source: PromptSource = "interactive",
        prepared: bool = False,
    ) -> QueuePromptResult: ...

    async def queue_follow_up_message(
        self,
        content: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> None: ...

    async def pop_latest_follow_up_message(self) -> str | None: ...

    async def pop_latest_steering_message(self) -> str | None: ...

    def cancel(self) -> None:
        """Ask the running turn to stop. Returns at once, with no answer.

        Not awaited, unlike every other call: an interrupt has to take effect
        in the order the user made it, ahead of what the frontend does next,
        and a frontend has nothing to learn from its answer.
        """
        ...

    def abandon_settle_hooks(self) -> None:
        """Give up the settle hooks of an interrupted run. As `cancel`."""
        ...

    async def will_auto_retry(self, message: AssistantMessage) -> bool: ...

    async def run_terminal_command(
        self, command: str, *, add_to_context: bool
    ) -> TerminalCommandResult: ...

    async def run_prompt_prefix(
        self, prefix: str, text: str, *, private: bool
    ) -> PromptPrefixResult:
        """Run a prompt typed with an extension's prefix (not `!`).

        The answer holds the messages the prefix added to the conversation,
        to be shown as the session shows them when it is read back.
        """
        ...

    async def complete_prompt_prefix(
        self, prefix: str, text: str, cursor: int
    ) -> PromptCompletion | None:
        """Complete the text typed after a prefix whose `completes` is set,
        at a cursor offset into it; None when there is nothing to offer."""
        ...

    # -- commands and resources ----------------------------------------------

    async def handle_command(self, text: str) -> CommandResult:
        """Run a slash command. The result's message is already worked out."""
        ...

    async def reload(self) -> CodingReloadSummary: ...

    async def read_resource_file(self, path: str) -> bytes:
        """Return the file of one of the session's skills, templates or context files.

        `path` is the resource's own, as the snapshot gives it. The session
        reads the file where the resource is marked as being: in its workspace,
        or on the machine the loop runs on. Neither need be the frontend's
        machine, so a frontend never opens such a path itself. A path that is
        no resource of the session is refused with `PermissionError`.
        """
        ...

    async def save_resource_file(self, path: str, data: bytes, *, expected: bytes) -> None:
        """Write a resource's file back, if it still holds what was read.

        The save of `Workspace.replace_file`, wherever the file is: all at
        once, keeping the file's mode and its link, and refused with
        `FileChangedError` when the file no longer holds `expected`. The
        session is not reloaded; a caller that wants the new text in use
        calls `reload`.
        """
        ...

    async def read_theme_files(self) -> tuple[ThemeFile, ...]:
        """Return the custom theme files the session's trust allows, best first.

        The user's are read on the machine the loop runs on, and the project's
        through the workspace, and only when the project is trusted. The
        frontend parses them: a theme is its own business, but the files are
        not on its machine.
        """
        ...

    async def probe_model_window(self, model: str | None = None) -> str:
        """Ask the provider's server for `model`'s window, loading the model if
        it must, save it to the catalog, and answer with what happened."""
        ...

    async def compact(self, instructions: str | None = None) -> str: ...

    async def compact_detailed(self, instructions: str | None = None) -> ManualCompactionResult:
        """Compact as `compact` does, and answer with what was kept and counted."""
        ...

    async def set_auto_compaction_enabled(self, enabled: bool) -> None: ...

    async def set_auto_compact_token_threshold(self, threshold: int) -> None: ...

    async def set_reasoning_guard(self, setting: ReasoningGuardSetting) -> None: ...

    async def set_cache_keepalive(self, enabled: bool) -> None: ...

    async def set_timed_compaction(self, enabled: bool) -> None: ...

    async def clear_setting(self, setting: SessionSetting) -> None:
        """Return `setting` to the value the session started with."""
        ...

    async def export(
        self, destination: Path | None = None, *, format: str | None = None
    ) -> Path: ...

    async def set_session_name(self, name: str) -> str: ...

    # -- model ---------------------------------------------------------------

    async def select_model(self, choice: ModelChoice, *, commit: bool = False) -> None:
        """Select a model.

        A session that can hold a selection back until the next turn does so,
        which is what a picker wants. With `commit` the selection is in force
        and recorded when this returns, as a protocol command expects.
        """
        ...

    async def describe_models(self, choices: Sequence[ModelChoice]) -> tuple[ModelInfo, ...]:
        """Say what the session's configuration holds of each of `choices`."""
        ...

    async def set_provider(self, provider_name: str, *, persist_default: bool = True) -> None: ...

    async def reload_provider_settings(self) -> None: ...

    # -- logins --------------------------------------------------------------
    #
    # A login is kept in the session's home, which need not be the frontend's:
    # one attached with `tau attach` holds a session another process serves.
    # Each save reloads the session's provider settings; choosing the provider
    # is left to `set_provider`. A session that saves no provider settings, as
    # a child session does not, refuses each save with `ValueError`.

    async def stored_credential_names(self) -> tuple[str, ...]:
        """Return the names of the credentials the session's home keeps."""
        ...

    async def save_api_key_login(self, provider_name: str, api_key: str) -> None:
        """Keep an API key for a built-in provider in the session's home."""
        ...

    async def save_oauth_login(self, provider_name: str, credential: OAuthCredential) -> None:
        """Keep an OAuth credential for a built-in provider in the session's home.

        The browser flow that got it is the frontend's, where the browser is.
        """
        ...

    async def save_custom_provider(self, login: CustomProviderLogin) -> None:
        """Define an OpenAI-compatible provider, with its key, in the session's home."""
        ...

    async def forget_login(self, provider_name: str) -> LogoutResult:
        """Delete a provider's stored credential, and say what came of it.

        The provider is a built-in one or a custom one the session's home
        defines; a custom provider's definition is kept.
        """
        ...

    async def refresh_model_catalogs(self) -> None: ...

    # -- providers -----------------------------------------------------------
    #
    # The providers of the session's home, as for logins. A save reloads the
    # session's provider settings.

    async def list_providers(self) -> tuple[ProviderInfo, ...]:
        """Return the providers the session's home knows."""
        ...

    async def save_provider_edit(self, edit: ProviderEdit) -> None:
        """Save what the providers screen edits of one provider."""
        ...

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        """Ask a custom provider's server what it serves; nothing is written."""
        ...

    async def add_provider_models(self, provider_name: str, served: Sequence[ServedModel]) -> None:
        """List `served` in a custom provider's catalog entry, with their windows."""
        ...

    async def toggle_scoped_model(self, choice: ModelChoice) -> tuple[ModelChoice, ...]: ...

    async def set_thinking_default(self, choice: ModelChoice, level: str | None) -> None:
        """Save the thinking level a switch to `choice` starts at; None clears it.

        The model is not made active. A level the model does not offer is
        refused, as is a model whose `ModelInfo.can_set_thinking_default` is
        false.
        """
        ...

    async def cycle_scoped_model(self, *, reverse: bool = False) -> None: ...

    async def set_thinking_level(self, level: str, *, commit: bool = False) -> None:
        """Set the thinking level. `commit` is as for `select_model`."""
        ...

    async def cycle_thinking_level(self, *, commit: bool = False) -> None:
        """Go to the next thinking level. `commit` is as for `select_model`."""
        ...

    # -- sessions ------------------------------------------------------------

    async def new_session(self) -> str: ...

    async def resume(self, session_id: str) -> str: ...

    async def find_session(self, reference: str) -> str:
        """Return the id of the session `reference` names, by id or by its file.

        Raises `ValueError` when there is no such session.
        """
        ...

    async def tree_choices(self) -> tuple[SessionTreeChoice, ...]: ...

    async def session_entries(self) -> tuple[SessionEntry, ...]:
        """Return every entry of the session's file, in the order written."""
        ...

    async def set_label(self, target_id: str, label: str | None) -> float:
        """Label an entry, or clear its label. Answers with when that was recorded."""
        ...

    async def branch_to_entry(
        self,
        entry_id: str,
        *,
        summarize: bool = False,
        custom_instructions: str | None = None,
        replace_instructions: bool = False,
    ) -> SessionTreeBranchResult: ...

    async def list_sessions(
        self, scope: SessionScope = "all"
    ) -> tuple[CodingSessionRecord, ...]: ...

    async def archive_session(self, session_id: str) -> bool: ...

    async def unarchive_session(self, session_id: str) -> bool: ...

    async def archive_project(self, cwd: Path) -> bool: ...

    async def unarchive_project(self, cwd: Path) -> bool: ...

    async def aclose(self) -> None: ...


#: What an in-process client lets a `SessionState` do in place of waiting for
#: an event: read one field of the session as it is now.
SessionLook = Callable[[str], object]

__all__ = [
    "OPTIONAL_CALLS",
    "SNAPSHOT_FIELDS",
    "Frontend",
    "FrontendHost",
    "ModelInfo",
    "PromptSource",
    "SessionAttachment",
    "SessionClient",
    "SessionEvent",
    "SessionLook",
    "SessionScope",
    "SessionSnapshot",
    "SessionStateChanged",
    "StreamingBehavior",
    "TranscriptReplaced",
    "TurnRequestedCallback",
]
