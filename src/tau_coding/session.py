"""Persistent coding-session wrapper built on AgentHarness."""

from __future__ import annotations

import asyncio
import logging
import string
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from os import environ
from pathlib import Path
from typing import Literal, cast

from tau_agent.cache_hints import long_lived_conversation
from tau_agent.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    MessageEndEvent,
    MessageStartEvent,
    ToolExecutionEndEvent,
    TurnEndEvent,
)
from tau_agent.harness import AgentHarness, AgentHarnessConfig, QueuedMessages
from tau_agent.loop import provider_context
from tau_agent.messages import (
    AgentMessage,
    AssistantMessage,
    CustomMessage,
    TextContent,
    ToolCall,
    Usage,
    UserMessage,
    message_text,
    sum_usage,
)
from tau_agent.provider import ModelProvider
from tau_agent.provider_events import (
    AssistantDoneEvent,
    AssistantErrorEvent,
    AssistantRetryEvent,
    AssistantStartEvent,
    TextDeltaEvent,
)
from tau_agent.session import (
    BranchSummaryEntry,
    CompactionEntry,
    CustomEntry,
    CustomMessageEntry,
    JsonlSessionStorage,
    LabelEntry,
    MessageEntry,
    ModelChangeEntry,
    SessionInfoEntry,
    SessionState,
    SessionStorage,
    ThinkingLevelChangeEntry,
)
from tau_agent.session.entries import MessageDelivery, MessageSource, SessionEntry
from tau_agent.session.jsonl import entry_to_json_line
from tau_agent.session.tree import SessionTreeError, path_to_entry
from tau_agent.tool_history import ToolHistoryRepair, repair_tool_history
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
    ToolOutputWindow,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_ai.loop_cuts import cutting_looping_tool_arguments
from tau_ai.model_catalog import ModelCatalogProvider, RuntimeModel, RuntimeModelCatalog
from tau_ai.model_limits import ModelLimitsProvider, RuntimeModelLimits
from tau_ai.model_profile import ModelProfile, ProfileKey
from tau_ai.model_profile import prompt_tokens as request_prompt_tokens
from tau_coding.branch_summary import summarize_branch_messages_with_model
from tau_coding.branding import BRANDING
from tau_coding.catalog_edit import save_served_window
from tau_coding.catalog_loader import builtin_catalog
from tau_coding.child_sessions import ChildHandle, ChildLaunch, ChildSessions, ChildSpec
from tau_coding.codex_model_store import (
    cached_codex_model_catalog,
    save_codex_model_catalog,
)
from tau_coding.commands import CommandRegistry, CommandResult, create_default_command_registry
from tau_coding.context import read_project_context
from tau_coding.context_window import (
    CHARS_PER_TOKEN,
    COMPACTION_SUMMARY_PREFIX,
    DEFAULT_AUTO_COMPACT_TOKEN_CAP,
    DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
    DEFAULT_CONTEXT_WINDOW_TOKENS,
    SUMMARIZATION_SYSTEM_PROMPT,
    ContextUsageEstimate,
    auto_compaction_threshold_for_context_window,
    build_compaction_summary_prompt,
    build_continuation_summary_request,
    estimate_context_tokens,
    estimate_context_usage,
    estimate_message_tokens,
    summarize_messages_for_compaction,
    unanswered_assistant_question,
    with_open_question,
)
from tau_coding.credentials import FileCredentialStore, credentials_path
from tau_coding.diagnostics import (
    AgentCallDiagnosticContext,
    AgentCallDiagnosticLogger,
    new_agent_call_run_id,
)
from tau_coding.events import (
    AgentSettledEvent,
    AutoRetryEndEvent,
    AutoRetryStartEvent,
    CodingSessionEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    QueueUpdateEvent,
    SessionAgentEndEvent,
    SessionInfoChangedEvent,
    ThinkingLevelChangedEvent,
    WorkspaceRestartedEvent,
)
from tau_coding.extension_settings import (
    ExtensionSwitches,
    read_extension_switches,
    write_extension_switches,
)
from tau_coding.extensions import SWITCHABLE_EXTENSION_SOURCES, discover_extensions
from tau_coding.extensions.api import SessionLifecycleReason
from tau_coding.extensions.loader import project_extension_dir
from tau_coding.extensions.provider_registry import DynamicProviderRegistry
from tau_coding.extensions.providers import CreatedModelProvider, DynamicProvider, ProviderModel
from tau_coding.extensions.runtime import ExtensionRuntime
from tau_coding.guards import (
    EMPTY_REPLY_NUDGE,
    TEXT_TOOL_CALL_NUDGE,
    OutputLimitNudges,
    ToolCallGuards,
    is_empty_reply,
)
from tau_coding.history_index import (
    INDEX_MAX_CHARS,
    IndexNode,
    add_chapter,
    apply_captions,
    build_chapter,
    caption_request,
    parse_captions,
    render_index,
    uncaptioned,
)
from tau_coding.idle_cache import (
    CACHE_KEEPALIVE_ENV,
    DEFAULT_TIMED_COMPACT_FRACTION,
    KEEPALIVE_NAMESPACE,
    TIMED_COMPACT_ENV,
    IdleCacheAnchor,
    IdleCachePolicy,
    IdleCacheTimer,
    keepalive_count_for_rates,
    startup_switch,
)
from tau_coding.model_profiles import ModelProfileStore, context_chars_per_token
from tau_coding.models_dev_store import ModelsDevRefreshResult, refresh_models_dev_catalog
from tau_coding.oauth import account_id_from_access_token
from tau_coding.path_map import IdentityPathMap, PathMap
from tau_coding.paths import TauPaths
from tau_coding.project_trust import (
    CanonicalProjectPath,
    ProjectTrustCoordinator,
    ProjectTrustResolution,
    ProjectTrustStore,
    ProtectedResourceSummary,
    TrustDefault,
    TrustOverride,
    TrustPrompt,
    canonicalize_project_path,
    format_trust_diagnostic,
)
from tau_coding.prompt_cache import PromptCacheMissDetector
from tau_coding.prompt_templates import (
    PromptTemplate,
    expand_prompt_template_command,
    read_prompt_templates,
)
from tau_coding.provider_catalog import IdleCacheSettings
from tau_coding.provider_config import (
    OpenAICodexProviderConfig,
    OpenAICompatibleProviderConfig,
    ProviderConfig,
    ProviderConfigError,
    ProviderModelMetadata,
    ProviderSettings,
    load_provider_settings,
    provider_default_thinking_level,
    provider_has_usable_credentials,
    provider_model_endpoint,
    provider_model_supports_images,
    provider_thinking_config_warning,
    provider_thinking_is_unbounded,
    provider_thinking_levels,
    provider_thinking_unavailable_reason,
    resolve_provider_selection,
    resolve_startup_thinking_level,
    resolve_upstream_thinking_level,
    save_default_dynamic_model,
    save_default_provider_model,
    save_dynamic_thinking_level,
    save_provider_thinking_level,
    toggle_saved_scoped_model,
    toggle_saved_stable_scoped_model,
    validate_huggingface_inference_provider,
    validate_provider_model,
)
from tau_coding.provider_runtime import (
    ClosableModelProvider,
    attach_response_headers_observer,
    create_dynamic_model_provider,
    create_model_provider,
    outbound_huggingface_inference_provider,
    update_dynamic_model_runtime,
)
from tau_coding.reasoning_guard import (
    LEVEL_REASONING_CHARS,
    ReasoningGuardSetting,
    RequestGuard,
    ServedModelLimits,
    request_reasoning_chars,
    startup_reasoning_guard,
    thinking_chars_per_token,
)
from tau_coding.reload import CodingReloadSummary, ReloadCategorySummary
from tau_coding.request_gate import RequestQueued, observe_queued_requests
from tau_coding.resource_files import HostReader, ResourceDir, unique_dirs
from tau_coding.resources import (
    ResourceDiagnostic,
    ResourceError,
    TauResourcePaths,
    ThemeFile,
    project_resources,
    read_system_prompt_resources,
    read_theme_files,
    resource_paths_with_cwd,
    resource_paths_with_project_trust,
)
from tau_coding.sandbox import SandboxError, start_sandbox
from tau_coding.sandbox.podman import WORKSPACE as SANDBOX_WORKSPACE
from tau_coding.served_models import (
    SERVED_MODELS_TIMEOUT_SECONDS,
    load_served_model,
    served_context_window,
)
from tau_coding.session_export import (
    default_session_export_artifact_path,
    export_session_artifact,
    normalize_export_format,
)
from tau_coding.session_manager import (
    CodingSessionRecord,
    InferenceProviderMode,
    SessionManager,
    normalize_session_name,
)
from tau_coding.session_recall import (
    REFS_MAX_CHARS,
    LateRecallSource,
    NumberedEntry,
    RecalledBranch,
    RecallSource,
    create_history_tool,
    numbered_branch,
    split_compaction_index,
    with_compaction_index,
    without_copied_index,
)
from tau_coding.session_stats import SessionStats, calculate_session_stats
from tau_coding.session_types import (
    SESSION_SETTINGS,
    TERMINAL_COMMAND_PREFIX,
    ExtensionChoice,
    PrefixedPrompt,
    PromptCompletion,
    PromptPrefix,
    PromptPrefixResult,
    SessionSetting,
    stated_context_window,
)
from tau_coding.session_types import (
    TREE_RUNNING_MESSAGE as TREE_RUNNING_MESSAGE,
)
from tau_coding.session_types import (
    ManualCompactionResult as ManualCompactionResult,
)
from tau_coding.session_types import (
    ModelChoice as ModelChoice,
)
from tau_coding.session_types import (
    ModelSelectionResult as ModelSelectionResult,
)
from tau_coding.session_types import (
    ModelSettingsInfo as ModelSettingsInfo,
)
from tau_coding.session_types import (
    QueuePromptResult as QueuePromptResult,
)
from tau_coding.session_types import (
    SessionTreeBranchResult as SessionTreeBranchResult,
)
from tau_coding.session_types import (
    SessionTreeChoice as SessionTreeChoice,
)
from tau_coding.session_types import (
    TerminalCommandRequest as TerminalCommandRequest,
)
from tau_coding.session_types import (
    TerminalCommandResult as TerminalCommandResult,
)
from tau_coding.session_types import (
    is_context_overflow_error as is_context_overflow_error,
)
from tau_coding.session_types import (
    parse_terminal_command as parse_terminal_command,
)
from tau_coding.shell_config import load_shell_settings
from tau_coding.skills import Skill, expand_skill_command, read_skills
from tau_coding.system_prompt import (
    BuildSystemPromptOptions,
    ProjectContextFile,
    PromptSection,
    SystemPromptInspection,
    SystemPromptSource,
    build_system_prompt,
    build_system_prompt_inspection,
)
from tau_coding.thinking import (
    DEFAULT_THINKING_LEVEL,
    THINKING_LEVELS,
    UPSTREAM_THINKING_LEVEL,
    ThinkingLevel,
    next_thinking_level,
    normalize_thinking_level,
)
from tau_coding.tool_buffers import (
    BufferLimits,
    buffer_tool_result,
    default_buffer_dir,
    output_file_name,
    read_first_line,
    read_source_path,
    session_executor_state_dir,
    session_outputs_dir,
)
from tau_coding.tool_proxy import DEFAULT_MODEL_HINTS, executor_tool_proxies
from tau_coding.tools import (
    ImageSupportState,
    bash_default_timeout_seconds,
    create_bash_tool,
    model_hints_for,
)
from tau_coding.workspace_placement import (
    WorkspaceDescriptor,
    WorkspacePlacement,
    executor_token_key,
)
from tau_exec import Executor, LocalExecutor, LocalWorkspace, ModelHints, Workspace, WsPath
from tau_exec.bash_tool import restate_default_timeout
from tau_exec.builtin_tools import register_builtin_tools
from tau_exec.daemon import WorkspaceOptions
from tau_exec.launcher import (
    LaunchError,
    LocalProcessWorkspace,
    WorkspaceRestart,
    launch_local_process,
)
from tau_wire import CallTimes

_logger = logging.getLogger(__name__)

#: The custom entry that keeps how long the executor process took to answer
#: the session's calls, by method (`CodingSession._record_executor_calls`).
EXECUTOR_CALLS_NAMESPACE = "executor_calls"
PLACEMENT_NAMESPACE = "tau.workspace-placement"
"""The custom entry a sandboxed session's file starts with, naming its placement."""

StreamingBehavior = Literal["steer", "follow_up"]
#: The question that names a session, asked at the end of its own
#: conversation once the first run has settled (`_generate_session_name`).
SESSION_NAME_REQUEST = (
    "Name this session. Reply with only a short title for what I asked for, at "
    "most four words, with no quotes. Do not call any tools."
)
#: Output tokens kept free for the naming reply, reasoning included.
SESSION_NAME_OUTPUT_TOKENS = 1_024
#: Characters a compaction summary is held to. The cut reserves this much for
#: the summary before it is written, so a long summary cannot push the
#: compacted context past the headroom the cut left.
COMPACTION_SUMMARY_MAX_CHARS = 8_000
#: Output room a continuation compaction leaves for its summary: about the
#: summary budget in tokens, plus thinking.
CONTINUATION_SUMMARY_OUTPUT_TOKENS = 8_000
COMPACTION_SUMMARY_TRUNCATED = "\n\n[Summary truncated to fit the compaction budget.]"
COMPACTION_SUMMARY_CUT_OFF = "\n\n[Summary cut off at the output limit.]"


async def _await_cleanup_completion[CleanupResult](
    task: asyncio.Task[CleanupResult],
) -> bool:
    """Wait through caller cancellation without forwarding it into cleanup.

    Returns whether cancellation was observed. Repeated requests remain
    contained until the independently owned cleanup task reaches a terminal
    state.
    """
    cancelled = False
    while True:
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
            if not task.done():
                continue
        except BaseException:  # cleanup outcome is inspected by its owner
            pass
        return cancelled


async def _finish_adopted_runtime_close(runtime: ExtensionRuntime) -> None:
    """Finish outgoing cleanup after publication without failing adoption."""
    task = asyncio.create_task(
        runtime.aclose(),
        name="tau-adopted-extension-runtime-close",
    )
    await _await_cleanup_completion(task)
    # Publication is already committed. Cleanup cancellation/failure must not
    # masquerade as rollback while the task's outcome still gets retrieved.
    with suppress(BaseException):
        task.result()


async def _finish_adopted_workspace_close(
    workspace: Workspace, storage: SessionStorage, calls: CustomEntry | None
) -> None:
    """Close the workspace a replaced session made, without failing adoption.

    `calls`, the replaced session's `executor_calls` entry when it has one,
    is appended to that session's `storage` first.
    """

    async def close() -> None:
        if calls is not None:
            try:
                await storage.append(calls)
            except Exception:
                _logger.warning("could not record the executor's call times", exc_info=True)
        await workspace.aclose()

    task = asyncio.create_task(close(), name="tau-adopted-workspace-close")
    await _await_cleanup_completion(task)
    with suppress(BaseException):
        task.result()


def _project_code_is_the_trusted_project(cwd: Path, trusted: CanonicalProjectPath) -> bool:
    """Return whether the project extensions under `cwd` are the trusted project's.

    Project extension code is imported from the session's directory on this
    machine, while trust is decided about the root of the workspace. The two
    are one directory for the workspace a session makes for itself. For a
    workspace rooted elsewhere, the code under `cwd` is not what was trusted.
    """
    return trusted == CanonicalProjectPath(cwd)


async def _resolved_placement(config: CodingSessionConfig, paths: TauPaths) -> WorkspacePlacement:
    """The placement `config` names, or, when it names none, the sandbox if the
    user's settings ask for it and this process otherwise."""
    if config.workspace_placement is not None:
        return config.workspace_placement
    settings = await asyncio.to_thread(load_shell_settings, paths)
    return "sandbox" if settings.workspace_placement == "sandbox" else "in_process"


async def _host_tools_allowed(config: CodingSessionConfig, paths: TauPaths) -> bool:
    """Whether a session offers the extension tools that run in this process.

    A sandboxed session does not, unless the user's ``sandbox.hostTools``
    setting says so: what such a tool does, it does on the host, with the
    host's network, whatever the sandbox keeps from the model's commands.
    """
    if config.workspace_placement != "sandbox":
        return True
    settings = await asyncio.to_thread(load_shell_settings, paths)
    return settings.sandbox.host_tools


def _placed_prompt(
    config: CodingSessionConfig, options: BuildSystemPromptOptions
) -> BuildSystemPromptOptions:
    """`options` for the system prompt of a session placed as `config` says.

    A sandboxed session's prompt names no path of the host's, whose names say
    whose machine it is: what the model is told it may repeat to the
    workload. Its directory is the sandbox's, the user's own skills, which
    are not in the sandbox, are not offered to the model (`/skill:<name>`
    still gives one whole), and the user's own instruction files are named
    by their file names alone.
    """
    if config.workspace_placement != "sandbox":
        return options
    return replace(
        options,
        cwd=Path(SANDBOX_WORKSPACE),
        skills=tuple(skill for skill in options.skills if skill.origin == "workspace"),
        context_files=tuple(
            file
            if file.origin == "workspace"
            else replace(file, path=f"user:{Path(file.path).name}")
            for file in options.context_files
        ),
    )


def _refuse_unsandboxed_resume(
    config: CodingSessionConfig, entries: Sequence[SessionEntry]
) -> None:
    """Refuse to resume, outside a sandbox, a session that ran in one.

    Its transcript was written by a model whose commands were contained: what
    it was in the middle of is not to be carried on on the host unasked. The
    session file says so itself (`PLACEMENT_NAMESPACE`), so a file loaded by
    its path is refused too; one written before it did is known by the index.
    """
    if config.workspace_placement == "sandbox" or config.workspace is not None:
        return
    if config.executor is not None:
        return
    sandboxed = any(
        isinstance(entry, CustomEntry)
        and entry.namespace == PLACEMENT_NAMESPACE
        and entry.data.get("placement") == "sandbox"
        for entry in entries
    )
    if not sandboxed and config.session_manager is not None and config.session_id is not None:
        record = config.session_manager.get_session(config.session_id)
        workspace = None if record is None else record.workspace
        sandboxed = workspace is not None and workspace.placement == "sandbox"
    if sandboxed:
        name = "this session" if config.session_id is None else f"the session {config.session_id}"
        raise SandboxError(
            f"{name} ran in the sandbox: resume it with --workspace sandbox, or start a new session"
        )


async def _session_workspace(
    config: CodingSessionConfig, *, paths: TauPaths
) -> tuple[Workspace, bool, tuple[ResourceDiagnostic, ...]]:
    """Return the workspace a session acts on, whether the session owns it, and notes.

    A handle the caller passed, or one its executor hands out, is the caller's
    to close. With neither, the session makes the local workspace over its
    working directory and closes it when it ends: in this process, or in a
    `tau-exec` process of its own when `workspace_placement` says so. That
    workspace keeps its own files beside the session file, or in a temporary
    directory when the session has no file. Its jobs go in the one registry
    every session of this Tau home shares.

    A daemon that will not start leaves the session with the workspace in this
    process, and a warning that says why. A sandbox that cannot be used stops
    the session instead (`SandboxError`): nothing the model asks for runs
    outside the sandbox it was asked to run in.
    """
    if config.workspace is not None:
        return config.workspace, False, ()
    if config.executor is not None:
        return await config.executor.workspace(), False, ()
    # Beside the session file, so the outputs it keeps, which the transcript's
    # markers name, last as long as the transcript does.
    session_path = _storage_path(config.storage)
    state_dir = None if session_path is None else session_executor_state_dir(session_path)
    notes: tuple[ResourceDiagnostic, ...] = ()
    if config.workspace_placement == "sandbox":
        home_key, key_note = await asyncio.to_thread(
            executor_token_key, paths.executor_token_key_path
        )
        if key_note is not None:
            notes = (ResourceDiagnostic(kind="workspace", message=key_note),)
        settings = await asyncio.to_thread(load_shell_settings, paths)
        sandboxed = await start_sandbox(
            config.cwd,
            home=paths.home,
            home_key=home_key,
            settings=settings.sandbox,
            shell_command_prefix=config.shell_command_prefix,
            bash_default_timeout=bash_default_timeout_seconds(),
        )
        return sandboxed, True, notes
    if config.workspace_placement == "local_process":
        token_key, key_note = await asyncio.to_thread(
            executor_token_key, paths.executor_token_key_path
        )
        if key_note is not None:
            notes = (ResourceDiagnostic(kind="workspace", message=key_note),)
        options = WorkspaceOptions(
            root=WsPath(str(config.cwd)),
            state_dir=None if state_dir is None else WsPath(str(state_dir)),
            jobs_dir=WsPath(str(paths.jobs_dir)),
            shell_command_prefix=config.shell_command_prefix,
            bash_default_timeout=bash_default_timeout_seconds(),
            token_key=token_key,
        )
        try:
            placed = await launch_local_process(options, log_file=paths.executor_log_path)
        except LaunchError as error:
            notes = (
                *notes,
                ResourceDiagnostic(
                    kind="workspace",
                    message=(
                        "the workspace runs in this process, not in one of its own, "
                        f"because {error}"
                    ),
                ),
            )
        else:
            return placed, True, notes
    return LocalWorkspace(config.cwd, state_dir=state_dir, jobs_dir=paths.jobs_dir), True, notes


async def _finish_aborted_session_close(session: CodingSession) -> None:
    """Discharge an unpublished session's resources without masking its abort."""
    task = asyncio.create_task(
        session.aclose(),
        name="tau-aborted-coding-session-close",
    )
    await _await_cleanup_completion(task)
    # The pre-publication failure remains primary, but every owned provider was
    # attempted by CodingSession's durable, idempotent close task.
    with suppress(BaseException):
        task.result()


@dataclass(frozen=True, slots=True)
class SessionResources:
    """Tau-owned resources loaded around a coding session."""

    skills: tuple[Skill, ...]
    prompt_templates: tuple[PromptTemplate, ...]
    context_files: tuple[ProjectContextFile, ...]
    custom_system_prompt: str | None
    custom_system_prompt_path: Path | None
    append_system_prompt: str | None
    append_system_prompts: tuple[str, ...]
    append_system_prompt_paths: tuple[Path, ...]
    diagnostics: tuple[ResourceDiagnostic, ...]
    # The skills the folders hold, read even when the session has skills off
    # and so `skills` is empty.
    discovered_skills: tuple[Skill, ...] = ()


_NO_RESOURCES = SessionResources(
    skills=(),
    prompt_templates=(),
    context_files=(),
    custom_system_prompt=None,
    custom_system_prompt_path=None,
    append_system_prompt=None,
    append_system_prompts=(),
    append_system_prompt_paths=(),
    diagnostics=(),
)
"""What a session that discovers nothing has, besides the context files it is given."""


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    """Prepared active-context entries for a compaction run."""

    first_kept_entry_id: str
    replaced_entry_count: int
    messages_to_summarize: tuple[AgentMessage, ...]


@dataclass(frozen=True, slots=True)
class _GeneratedSummary:
    """Summary text paired with the provider usage spent producing it."""

    text: str
    usage: Usage | None
    provider: str | None = None
    model: str | None = None
    response_provider: str | None = None
    index: list[dict[str, JSONValue]] | None = None


@dataclass(frozen=True, slots=True)
class _PendingMessageWrite:
    """Stable entry retained while a message persistence attempt is retried."""

    message: AgentMessage
    entry: MessageEntry | CustomMessageEntry


@dataclass(frozen=True, slots=True)
class _AutoNaming:
    """A naming request in flight, with what its fallback name needs."""

    task: asyncio.Task[None]
    first_message: str
    session_id: str | None
    manager: SessionManager | None
    context: AgentCallDiagnosticContext


@dataclass(frozen=True, slots=True)
class CodingSessionConfig:
    """Configuration for a persistent coding session."""

    provider: ModelProvider | None
    model: str
    storage: SessionStorage
    cwd: Path
    executor: Executor | None = None
    """Where this session's workspace tools run.

    ``None`` (the default) runs them in this process, in a `LocalWorkspace`
    rooted at `cwd`: `read`, `write`, `edit` and `bash`. A host that keeps the
    workspace elsewhere passes the executor it connected to. The session then
    offers the model the tools that executor publishes, takes its workspace
    from it, and never closes it. `shell_command_prefix` is not applied to
    such an executor's `bash`; whoever built the executor gave it its own.
    """
    workspace: Workspace | None = None
    """The workspace handle this session's tool calls act on.

    ``None`` (the default) asks `executor` for its workspace, or makes the
    local one. A handle passed here stays the caller's to close. It is how a
    host gives a session a workspace of its own (a fork, a worktree) on an
    executor it shares with other sessions.
    """
    resources_workspace: Workspace | None = None
    """The workspace this session's project resources are read from.

    ``None`` (the default) reads them from the session's own workspace. A
    child session that works in a fork of its parent's workspace passes the
    parent's handle here to see the parent's skills, context files and prompt
    templates as they are now, not as they were committed. Project trust is
    still decided on the session's own workspace. The handle stays the
    caller's to close.
    """
    path_map: PathMap = field(default_factory=IdentityPathMap)
    """Where the executor reads the files that exist only on this machine.

    The user's skills, and the transcripts of sub-agents, are under the Tau
    home, while the model opens files in the workspace. The default suits a
    workspace that sees this machine's files under their own names.
    """
    system: str | None = None
    custom_system_prompt: str | None = None
    append_system_prompt: str | None = None
    context_files: tuple[ProjectContextFile, ...] = ()
    tools: list[AgentTool] | None = None
    resource_paths: TauResourcePaths | None = None
    session_id: str | None = None
    session_manager: SessionManager | None = None
    command_registry: CommandRegistry | None = None
    provider_name: str = "openai"
    inference_provider: str | None = None
    inference_provider_mode: InferenceProviderMode | None = None
    requested_provider: str | None = None
    requested_model: str | None = None
    session_provider_name: str | None = None
    provider_settings: ProviderSettings | None = None
    runtime_model_catalogs: Mapping[str, RuntimeModelCatalog] = field(default_factory=dict)
    runtime_provider_config: ProviderConfig | None = None
    dynamic_provider: DynamicProvider | None = None
    owns_initial_provider: bool = False
    auto_compact_token_threshold: int | None = None
    auto_compact_enabled: bool = True
    #: Whether an idle session keeps its 1-hour prompt cache warm. None takes
    #: the model's `idle_cache` setting. See `tau_coding.idle_cache`.
    cache_keepalive: bool | None = None
    timed_compaction: bool | None = None
    #: None reads the setting from the environment.
    reasoning_guard: ReasoningGuardSetting | None = None
    #: Seconds a model's `bash` call gets when it names no timeout. None leaves
    #: it to the executor (`TAU_BASH_TIMEOUT_SECONDS`, else 600).
    bash_timeout: float | None = None
    #: Set for a session started by `LoopAPI.start_child`: what its extensions
    #: are told of the launch. See `tau_coding.child_sessions`.
    child_launch: ChildLaunch | None = None
    #: Whether model, thinking and scoped-model choices are saved to the home's
    #: provider settings. A child session sets it False: it runs with settings
    #: it is given, which may be its parent's merged with model catalogs only
    #: the running parent knows, and with no settings file those would be what
    #: is written. Its choices then last for its own run.
    persist_provider_settings: bool = True
    long_lived: bool = False
    """An interactive session that waits on its user and on background work.

    Its requests ask for the provider's longer prompt-cache lifetime (Anthropic's
    1-hour TTL) on every request; workers such as sub-agents and print-mode runs
    keep the short default. See :mod:`tau_agent.cache_hints`.
    """
    thinking_level: ThinkingLevel = DEFAULT_THINKING_LEVEL
    max_turns: int | None = None
    """Turn budget per run (``--max-turns``); the run ends with a report turn."""
    thinking_level_override: ThinkingLevel | None = None
    """One-shot startup override (e.g. ``--thinking``) for the session's level.

    Takes precedence over remembered per-model defaults and replayed session
    state, is validated strictly against the active model's available levels
    when the provider configuration is known, and is never persisted as a new
    remembered default.
    """
    index_on_first_persist: bool = False
    """Add the session to the resume index when its first message is saved.

    A session's header (its model, thinking level and so on) can be written
    before any message; it is not resumable until there is a message to
    resume.
    """
    shell_command_prefix: str | None = None
    workspace_placement: WorkspacePlacement | None = None
    """Where the workspace this session makes for itself runs.

    ``None`` (the default) runs it in this process, unless the user's
    settings ask for the sandbox (``"workspacePlacement": "sandbox"``): a
    caller that names no placement never runs outside a sandbox the user
    asked for. ``"in_process"`` runs it, and the executor over it, in this
    process. ``"local_process"`` starts a `tau-exec` daemon on this machine
    for them, so that a tool's work never stalls the loop; a daemon that will
    not start falls back to this process, with a warning. ``"sandbox"`` runs
    that daemon in a rootless container under gVisor (`tau_coding.sandbox`),
    and has no fallback: a sandbox that cannot be used stops the session. It
    has no effect on a session given its `executor` or `workspace`.
    """
    tool_result_inline_tokens: int | None = None
    skills_enabled: bool = True
    """Whether skill discovery is enabled for this session.

    When ``True`` (the default), skills are discovered from the resource paths
    and their index is injected into the system prompt as ``<available_skills>``,
    and ``/skill:`` commands expand against them. When ``False``, skill discovery
    is suppressed for the whole session: no skills load, the ``<available_skills>``
    index is omitted, and ``/skill:`` commands find nothing to expand. This mirrors
    Pi's loader-level ``noSkills`` flag, which suppresses only skill discovery and
    leaves prompt templates and project context files (AGENTS.md) unaffected. It is
    the seam hosts use to construct skill-less sessions (e.g. a subagent type that
    gets no skills).
    """
    allowed_tool_names: frozenset[str] | None = None
    """Optional allow-list applied to the session's final tool set.

    ``tools`` only replaces the built-in tool set; extension-registered tools are
    composed on top of it afterwards. This filter is applied *after* that
    composition (on initial load and again on every reload), so it caps the
    complete tool list by name regardless of where a tool came from. An
    extension tool that overrides a built-in of the same name is subject to the
    list like any other. ``None`` (the default) disables filtering; names that
    match no tool are ignored. It is the seam hosts use to construct sessions
    with a restricted tool set (e.g. a subagent type limited to ``read``/``bash``).
    """
    extension_paths: tuple[Path, ...] = ()
    extensions_enabled: bool = True
    discover_resources: bool = True
    """Whether the session looks for resources of its own.

    ``False`` makes a session that reads nothing it was not given: no built-in
    extension and none from a resource directory (those named in
    `extension_paths` still load), no context files, skills, prompt templates
    or system prompt files, and no project trust decision, since there is
    nothing of the project's to trust.
    It is the seam a launch config's sessions use: everything such a session
    has is written in the config (`dev-notes/design/launch-config.md`).
    """
    project_extensions_enabled: bool = False
    extension_runtime: ExtensionRuntime | None = None
    project_trust_coordinator: ProjectTrustCoordinator | None = None
    trust_override: TrustOverride | None = None
    trust_default: TrustDefault = "ask"
    trust_interactive: bool = False
    trust_prompt: TrustPrompt | None = None
    # Shared preparation keeps transcript/trust/index writes staged until
    # PreparedCodingSession.adopt() reaches its durable commit point.
    defer_authoritative_writes: bool = False
    cli_append_system_prompt_paths: tuple[Path, ...] = ()


class CodingSession:
    """Tau's coding-agent environment wrapper.

    `AgentHarness` owns the in-memory agent brain. `CodingSession` owns the
    coding-session environment around it: durable session entries, default coding
    tools, and a small command seam for later phases.
    """

    def __init__(
        self,
        config: CodingSessionConfig,
        *,
        state: SessionState,
        harness: AgentHarness,
        last_parent_id: str | None,
        skills: tuple[Skill, ...] = (),
        discovered_skills: tuple[Skill, ...] | None = None,
        prompt_templates: tuple[PromptTemplate, ...] = (),
        context_files: tuple[ProjectContextFile, ...] = (),
        custom_system_prompt: str | None = None,
        custom_system_prompt_path: Path | None = None,
        append_system_prompt: str | None = None,
        append_system_prompts: tuple[str, ...] = (),
        append_system_prompt_paths: tuple[Path, ...] = (),
        resource_diagnostics: tuple[ResourceDiagnostic, ...] = (),
        command_registry: CommandRegistry | None = None,
        pending_initial_entries: tuple[SessionEntry, ...] = (),
        extension_runtime: ExtensionRuntime | None = None,
        image_support: ImageSupportState | None = None,
        project_trust_resolution: ProjectTrustResolution | None = None,
        project_trust_path: CanonicalProjectPath | None = None,
        workspace: Workspace | None = None,
        owns_workspace: bool = False,
        workspace_diagnostics: tuple[ResourceDiagnostic, ...] = (),
        executor: Executor | None = None,
        workspace_label: str | None = None,
        workspace_descriptor: WorkspaceDescriptor | None = None,
    ) -> None:
        self._config = config
        # Whose tools this session offers. None when its tools were passed in.
        self._executor = executor
        # The handle every tool call of this session acts on. `load` resolves
        # it from the config; a session built directly gets the local one.
        self._workspace: Workspace = LocalWorkspace(config.cwd) if workspace is None else workspace
        self._owns_workspace = owns_workspace or workspace is None
        self._workspace_label = str(config.cwd) if workspace_label is None else workspace_label
        self._workspace_descriptor = workspace_descriptor
        # What became of the placement asked for; it lasts as the workspace does.
        self._workspace_diagnostics = workspace_diagnostics
        self._state = state
        self._harness = harness
        # (session id, title) once the index has a title for the session; every
        # index read refreshes it, and a session switch changes the id.
        self._session_title_cache: tuple[str, str] | None = None
        self._extension_runtime = extension_runtime or ExtensionRuntime()
        self._provider_registry = self._extension_runtime.provider_registry
        self._image_support = image_support or ImageSupportState()
        self._session_start_pending = False
        self._last_parent_id = last_parent_id
        self._pending_initial_entries = pending_initial_entries
        self._prepared_entries: list[SessionEntry] = list(pending_initial_entries)
        self._skills = skills
        self._discovered_skills = skills if discovered_skills is None else discovered_skills
        self._prompt_templates = prompt_templates
        self._context_files = context_files
        self._custom_system_prompt = custom_system_prompt
        self._custom_system_prompt_path = custom_system_prompt_path
        self._append_system_prompt = append_system_prompt
        self._append_system_prompts = append_system_prompts
        self._append_system_prompt_paths = append_system_prompt_paths
        self._resource_diagnostics = resource_diagnostics
        self._command_registry = command_registry or create_default_command_registry()
        self._provider_name = config.provider_name
        self._inference_provider = config.inference_provider
        self._inference_provider_mode: InferenceProviderMode = config.inference_provider_mode or (
            "fixed" if config.inference_provider is not None else "automatic"
        )
        if self._provider_name == "huggingface":
            attach_response_headers_observer(
                self._harness.config.provider,
                self._observe_response_headers,
            )
        self._provider_settings = config.provider_settings
        self._durable_provider_settings = config.provider_settings
        self._runtime_model_catalogs = dict(config.runtime_model_catalogs)
        self._model_catalog_discovery_errors: dict[str, str] = {}
        self._runtime_provider_config = config.runtime_provider_config
        self._resource_paths = resource_paths_with_cwd(config.resource_paths, config.cwd)
        self._auto_compact_token_threshold = config.auto_compact_token_threshold
        self._auto_compact_enabled = config.auto_compact_enabled
        # The settings as the session started, which `clear_setting` returns
        # to, and those changed since.
        self._launch_config = config
        self._changed_settings: set[SessionSetting] = set()
        self._idle_cache = IdleCacheTimer(self)
        self._idle_compaction_listeners: list[Callable[[], Awaitable[None]]] = []
        self._reasoning_guard = (
            config.reasoning_guard
            if config.reasoning_guard is not None
            else startup_reasoning_guard()
        )
        self._preview_model: ModelChoice | None = None
        self._preview_thinking: ThinkingLevel | None = None
        self._preview_thinking_explicit = False
        self._preview_thinking_choice: ModelChoice | None = None
        self._thinking_level = _state_thinking_level(
            state,
            default=_default_thinking_level_for_active_model(self),
        )
        self._context_usage_cache: ContextUsageEstimate | None = None
        self._model_profile_cache: ModelProfile | None = None
        self._session_stats_cache: tuple[SessionState, CodingSessionConfig, SessionStats] | None = (
            None
        )
        self._owned_providers: list[ClosableModelProvider] = []
        self._close_task: asyncio.Task[None] | None = None
        self._diagnostic_logger = AgentCallDiagnosticLogger.from_paths(
            self._resource_paths.home_paths
        )
        # The session's home, as its extension runtime reads it: a root alone
        # names it as well as full paths do. Settings and catalogs use it too.
        self._credential_store = FileCredentialStore(
            credentials_path(self._resource_paths.home_paths)
        )
        self._last_diagnostic_log_path: Path | None = None
        self._runtime_model_limits: RuntimeModelLimits | None = None
        self._runtime_model_limits_key: tuple[str, str] | None = None
        self._model_limits_discovery_error: str | None = None
        # Windows an overflow error stated, by provider and model: below what
        # anything declared, so they win for the rest of the session.
        self._stated_context_windows: dict[tuple[str, str], int] = {}
        # Windows a custom provider's server reported after a first answer,
        # for models the catalog had none for; and which models were asked.
        self._served_context_windows: dict[tuple[str, str], int] = {}
        self._served_windows_asked: set[tuple[str, str]] = set()
        self._window_probe_running = False
        self._project_trust_resolution = project_trust_resolution
        # The project the resolution is about: the root of the workspace.
        self._project_trust_path = project_trust_path or CanonicalProjectPath(config.cwd)
        self._project_trust_commit_pending = False
        self._harness_unsubscribe: Callable[[], None] | None = None
        # What `remove_tools` took, kept from what a reload composes.
        self._removed_tool_names: frozenset[str] = frozenset()
        # What `set_tools_enabled` switched off, by name, with the tool to put
        # back (None when the last composition had no tool by that name) and the
        # names that came after it, so it goes back where it was.
        self._switched_off_tools: dict[str, tuple[AgentTool | None, tuple[str, ...]]] = {}
        self._extension_choices: tuple[ExtensionChoice, ...] | None = None
        self._persisted_message_ids: set[int] = set()
        self._ended_message_ids: set[int] = set()
        self._settle_task: asyncio.Task[AgentSettledEvent] | None = None
        self._auto_naming: _AutoNaming | None = None
        self._settle_hooks_abandoned = False
        self._pending_message_writes: dict[int, _PendingMessageWrite] = {}
        # Messages `append_custom_message` added: to save, in order, and to
        # show with the events of the next prompt.
        self._unsaved_appends: list[AgentMessage] = []
        self._unshown_appends: list[AgentMessage] = []
        self._append_save_lock = asyncio.Lock()
        self._append_saver: asyncio.Task[None] | None = None
        self._prompt_cache_misses = PromptCacheMissDetector()
        self._recall_source = LateRecallSource()
        self._tool_call_source = LateSession()
        self._tool_call_source.bind(self)
        # The run's waiting follow-up about the last reply (empty, or a tool
        # call written as text), withdrawn if the run ends before sending it.
        self._reply_nudge: UserMessage | None = None
        self._empty_retried = False
        self._output_limit_nudges = OutputLimitNudges(
            queued=lambda: self._harness.queued_messages.follow_up
        )
        self._tool_guards = ToolCallGuards(
            tools=lambda: self._harness.config.tools, stop_run=lambda: self._harness.cancel()
        )
        self._message_origins: dict[
            int, tuple[AgentMessage, MessageDelivery | None, MessageSource]
        ] = {}
        self._attach_harness_listener()
        self._stop_observing_queued_requests = observe_queued_requests(self._report_queued_request)
        self._restart_emits: set[asyncio.Task[None]] = set()
        self._stop_observing_restarts = self._observe_restarts(self._workspace)
        self._children = ChildSessions(self)
        # The queue as last announced, so a run reading from it announces the change.
        self._announced_queue: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())

    @classmethod
    async def load(cls, config: CodingSessionConfig) -> CodingSession:
        """Load a coding session from append-only storage."""
        # A workspace made for the session belongs to nothing until the session
        # is built and has taken it, so a failure before then closes it here.
        unheld: list[Workspace] = []
        try:
            return await cls._load(config, unheld)
        except BaseException:
            for workspace in unheld:
                await workspace.aclose()
            raise

    @classmethod
    async def _load(cls, config: CodingSessionConfig, unheld: list[Workspace]) -> CodingSession:
        """Load a session, listing in `unheld` a workspace made and not yet held."""
        entries = await config.storage.read_all()
        pending_initial_entries: tuple[SessionEntry, ...] = ()
        if not entries:
            info = SessionInfoEntry(cwd=str(config.cwd))
            initial_model = _initial_model_for_config(config)
            model = ModelChangeEntry(
                parent_id=info.id,
                model=initial_model,
                provider=config.requested_provider or config.provider_name,
            )
            thinking = ThinkingLevelChangeEntry(
                parent_id=model.id,
                thinking_level=_initial_thinking_level_for_config(config, model=initial_model),
            )
            entries = [info, model, thinking]
            pending_initial_entries = (info, model, thinking)
        else:
            entries = _detach_missing_parents(entries)

        state = SessionState.from_entries(entries)
        unfiltered_resource_paths = resource_paths_with_cwd(config.resource_paths, config.cwd)

        # A runtime is cwd-bound because it may contain project registrations.
        # Always stage a fresh eligible-only runtime for a destination snapshot;
        # never reuse source-project code across replacement trust boundaries.
        previous_runtime = config.extension_runtime
        runtime_paths = unfiltered_resource_paths.home_paths
        config = replace(
            config, workspace_placement=await _resolved_placement(config, runtime_paths)
        )
        _refuse_unsandboxed_resume(config, entries)
        if pending_initial_entries and config.workspace_placement == "sandbox":
            # Written with the session's first entries, so that the file
            # itself says where the session ran, wherever it is loaded from.
            placed = CustomEntry(
                parent_id=pending_initial_entries[-1].id,
                namespace=PLACEMENT_NAMESPACE,
                data={"placement": "sandbox"},
            )
            pending_initial_entries = (*pending_initial_entries, placed)
            entries = [*entries, placed]
            state = SessionState.from_entries(entries)
        credential_store = FileCredentialStore(credentials_path(runtime_paths))
        injected_credentials = (
            previous_runtime.provider_credentials if previous_runtime is not None else None
        )
        extension_runtime = ExtensionRuntime(
            launch=config.child_launch,
            paths=runtime_paths,
            # A session that discovers nothing loads no built-in either: only
            # the extensions it was named.
            built_in_extensions=None if config.discover_resources else (),
            credentials=injected_credentials or credential_store,
            environment=(
                previous_runtime.provider_environment if previous_runtime is not None else None
            ),
            built_in_credentials=(
                previous_runtime.built_in_credentials if previous_runtime is not None else None
            ),
            built_in_http_client=(
                previous_runtime.built_in_http_client if previous_runtime is not None else None
            ),
            durable_providers=(
                config.provider_settings.providers if config.provider_settings else ()
            ),
            # The workspace's process is not known yet, or is one handed over
            # (a child shares its parent's): see below.
            defer_executor_setup=(
                config.workspace is None
                and config.workspace_placement in ("local_process", "sandbox")
            )
            or isinstance(config.workspace, LocalProcessWorkspace),
        )
        extension_runtime.load(
            unfiltered_resource_paths,
            extra_paths=config.extension_paths,
            include_resource_dirs=config.extensions_enabled and config.discover_resources,
            include_project_dir=False,
        )

        coordinator = (
            config.project_trust_coordinator
            or ProjectTrustCoordinator(ProjectTrustStore(unfiltered_resource_paths.home_paths))
            if config.discover_resources
            else None
        )
        # The directory is still a host path here, and the workspace made for
        # it is rooted at its canonical spelling.
        canonical_project = canonicalize_project_path(config.cwd, base=Path.cwd())
        canonical_cwd = canonical_project.value
        config = replace(config, cwd=canonical_cwd)
        # The workspace holds the project, so it exists before anything of the
        # project's is looked at: first to decide trust, then to read it.
        workspace, owns_workspace, workspace_diagnostics = await _session_workspace(
            config, paths=runtime_paths
        )
        if owns_workspace:
            unheld.append(workspace)
        workspace_info = await workspace.info()
        # Only a workspace the session made is one it can make again.
        workspace_descriptor = (
            WorkspaceDescriptor(
                placement=(
                    config.workspace_placement or "in_process"
                    if isinstance(workspace, LocalProcessWorkspace)
                    else "in_process"
                ),
                root=workspace_info.root,
            )
            if owns_workspace
            else None
        )
        if coordinator is not None:
            summary, trust_resolution = await coordinator.resolve_workspace(
                workspace,
                override=config.trust_override,
                default=config.trust_default,
                interactive=config.trust_interactive,
                prompt=config.trust_prompt,
                extension_deciders=(extension_runtime.decide_project_trust,),
                cache_result=False,
                persist=not config.defer_authoritative_writes,
            )
        else:
            # Nothing of the project's is read, so there is nothing to trust.
            summary = ProtectedResourceSummary(cwd=canonical_project, categories=(), counts={})
            trust_resolution = ProjectTrustResolution(
                trusted=False, source="empty", had_candidates=False
            )
        resource_paths = resource_paths_with_project_trust(
            resource_paths_with_cwd(config.resource_paths, canonical_cwd),
            trusted=trust_resolution.trusted,
        )
        config = replace(
            config,
            resource_paths=resource_paths,
            project_trust_coordinator=coordinator,
            extension_runtime=extension_runtime,
        )
        # Before skills are scanned: an extension can contribute a skill directory.
        if config.workspace_placement == "sandbox":
            # A project's `setup_executor`s could run in the sandbox, but they
            # are found with the rest of its extensions, which no trust in the
            # project makes the host's to run.
            directory = (
                project_extension_dir(resource_paths)
                if trust_resolution.trusted and config.project_extensions_enabled
                else None
            )
            if directory is not None and directory.is_dir():
                workspace_diagnostics = (
                    *workspace_diagnostics,
                    ResourceDiagnostic(
                        kind="workspace",
                        path=directory,
                        message="a sandboxed session does not load the project's extensions",
                        severity="warning",
                    ),
                )
        elif (
            trust_resolution.trusted
            and config.project_extensions_enabled
            and _project_code_is_the_trusted_project(canonical_cwd, summary.cwd)
        ):
            extension_runtime.load(
                resource_paths,
                include_resource_dirs=True,
                include_project_dir=True,
                include_user_dir=False,
            )
        # `setup_executor` runs where the workspace is.
        await extension_runtime.attach_executor_host(
            workspace if isinstance(workspace, LocalProcessWorkspace) else None,
            source_only=config.workspace_placement == "sandbox",
        )

        resources = (
            await _load_session_resources(
                resource_paths,
                config.resources_workspace or workspace,
                config.context_files,
                skills_enabled=config.skills_enabled,
                system_prompt_enabled=config.system is None,
                custom_system_prompt_explicit=config.custom_system_prompt is not None,
                extra_skill_dirs=extension_runtime.skill_dirs,
                path_map=config.path_map,
            )
            if config.discover_resources
            else replace(_NO_RESOURCES, context_files=config.context_files)
        )
        if summary.categories:
            resources = replace(
                resources,
                diagnostics=(
                    *resources.diagnostics,
                    ResourceDiagnostic(
                        kind="project-trust",
                        message=format_trust_diagnostic(summary, trust_resolution),
                        severity="info" if trust_resolution.trusted else "warning",
                    ),
                ),
            )

        runtime_model_catalogs = dict(config.runtime_model_catalogs)
        if config.provider_settings is not None and "openai-codex" not in runtime_model_catalogs:
            codex_config = _provider_config_or_none(config.provider_settings, "openai-codex")
            if isinstance(codex_config, OpenAICodexProviderConfig):
                account_id = _codex_account_id(codex_config, credential_store)
                cached_catalog = cached_codex_model_catalog(
                    runtime_paths,
                    account_id=account_id,
                )
                if cached_catalog is not None:
                    runtime_model_catalogs["openai-codex"] = cached_catalog
        config = replace(config, runtime_model_catalogs=runtime_model_catalogs)
        selection_settings = _provider_settings_with_runtime_catalogs(
            config.provider_settings,
            runtime_model_catalogs,
        )
        selected_provider_name = (
            config.requested_provider or state.provider or config.session_provider_name
        )
        selected_model = config.requested_model or state.model
        rediscover_codex = False
        if selected_provider_name == "openai-codex" and config.provider_settings is not None:
            selected_config = _provider_config_or_none(
                config.provider_settings,
                selected_provider_name,
            )
            rediscover_codex = (
                isinstance(selected_config, OpenAICodexProviderConfig)
                and selected_model not in selected_config.models
            )
        preparation_settings = config.provider_settings
        startup_catalog: RuntimeModelCatalog | None = None
        effective_selected_config = (
            _provider_config_or_none(selection_settings, selected_provider_name)
            if selection_settings is not None
            else None
        )
        if (
            isinstance(effective_selected_config, OpenAICodexProviderConfig)
            and selected_model in effective_selected_config.models
        ):
            preparation_settings = selection_settings
        if config.provider is None or rediscover_codex:
            prepared = await _prepare_provider_selection(
                replace(config, provider_settings=preparation_settings),
                state=state,
                provider_registry=extension_runtime.provider_registry,
                credential_store=credential_store,
            )
            if config.provider is not None and config.owns_initial_provider:
                try:
                    await config.provider.aclose()  # type: ignore[attr-defined]
                except BaseException:
                    await prepared.provider.aclose()
                    raise
            startup_catalog = prepared.runtime_model_catalog
            if startup_catalog is not None:
                runtime_model_catalogs[prepared.provider_name] = startup_catalog
            config = replace(
                config,
                provider=prepared.provider,
                runtime_model_catalogs=runtime_model_catalogs,
                model=prepared.model,
                provider_name=prepared.provider_name,
                inference_provider=prepared.inference_provider,
                inference_provider_mode=prepared.inference_provider_mode,
                runtime_provider_config=prepared.runtime_provider_config,
                dynamic_provider=prepared.dynamic_provider,
                owns_initial_provider=True,
            )
            if pending_initial_entries:
                initial_level = _initial_dynamic_thinking_level(config)
                pending_initial_entries = tuple(
                    entry.model_copy(
                        update={"model": config.model, "provider": config.provider_name}
                    )
                    if isinstance(entry, ModelChangeEntry)
                    else entry.model_copy(update={"thinking_level": initial_level})
                    if initial_level is not None and isinstance(entry, ThinkingLevelChangeEntry)
                    else entry
                    for entry in pending_initial_entries
                )
                # Initial fallback metadata was created before live discovery.
                # Replay the corrected entries so runtime and durable selection agree.
                state = SessionState.from_entries(list(pending_initial_entries))
        assert config.provider is not None
        active_model = _runtime_model_for_state(config, state)
        image_support = ImageSupportState(
            supported=_configured_model_supports_images(config, active_model)
        )
        recall_source = LateRecallSource()
        tool_call_source = LateSession()
        # A session given its tools has no executor of its own to publish any.
        executor = None if config.tools is not None else await _session_executor(config, workspace)
        base_tools = (
            config.tools
            if executor is None
            else await _default_tools(
                executor=executor,
                workspace=workspace,
                source=tool_call_source,
                recall_source=recall_source,
                bash_timeout=config.bash_timeout,
            )
        )
        assert base_tools is not None
        host_tools = await _host_tools_allowed(config, runtime_paths)
        tools = _filter_tools(
            extension_runtime.compose_tools(base_tools, host_tools=host_tools),
            config.allowed_tool_names,
        )
        if not host_tools and extension_runtime.host_tool_names:
            withheld = ", ".join(f"`{name}`" for name in extension_runtime.host_tool_names)
            workspace_diagnostics = (
                *workspace_diagnostics,
                ResourceDiagnostic(
                    kind="workspace",
                    message=(
                        f"extension tools {withheld} run outside the sandbox, so this"
                        " session does not offer them (see sandbox.hostTools)"
                    ),
                    severity="warning",
                ),
            )
        system = (
            config.system
            if config.system is not None
            else build_system_prompt(
                _placed_prompt(
                    config,
                    BuildSystemPromptOptions(
                        cwd=config.cwd,
                        tools=tools,
                        skills=resources.skills,
                        custom_prompt=(
                            config.custom_system_prompt
                            if config.custom_system_prompt is not None
                            else resources.custom_system_prompt
                        ),
                        append_sections=_append_prompt_sections(
                            resources.append_system_prompts,
                            resources.append_system_prompt_paths,
                            config.append_system_prompt,
                        ),
                        context_files=resources.context_files,
                        extra_guidelines=extension_runtime.prompt_guidelines,
                        extra_sections=extension_runtime.sourced_prompt_sections,
                        custom_prompt_source=_custom_prompt_source(
                            explicit=config.custom_system_prompt is not None,
                            path=resources.custom_system_prompt_path,
                        ),
                    ),
                )
            )
        )
        harness = AgentHarness(
            AgentHarnessConfig(
                provider=config.provider,
                model=active_model,
                system=system,
                tools=tools,
                max_turns=config.max_turns,
                report_at_max_turns=True,
                session_id=config.session_id,
                long_lived=config.long_lived,
            ),
            messages=state.messages,
        )
        if previous_runtime is not None:
            extension_runtime.set_ui_bridge(previous_runtime.ui)
        session = cls(
            config,
            state=state,
            harness=harness,
            last_parent_id=_last_parent_id_from_state(state),
            skills=resources.skills,
            discovered_skills=resources.discovered_skills,
            prompt_templates=resources.prompt_templates,
            context_files=resources.context_files,
            custom_system_prompt=resources.custom_system_prompt,
            custom_system_prompt_path=resources.custom_system_prompt_path,
            append_system_prompt=resources.append_system_prompt,
            append_system_prompts=resources.append_system_prompts,
            append_system_prompt_paths=resources.append_system_prompt_paths,
            resource_diagnostics=resources.diagnostics,
            command_registry=config.command_registry or extension_runtime.build_command_registry(),
            pending_initial_entries=pending_initial_entries,
            extension_runtime=extension_runtime,
            image_support=image_support,
            project_trust_resolution=trust_resolution,
            project_trust_path=summary.cwd,
            workspace=workspace,
            owns_workspace=owns_workspace,
            workspace_diagnostics=workspace_diagnostics,
            executor=executor,
            workspace_label=workspace_info.root,
            workspace_descriptor=workspace_descriptor,
        )
        harness.config.after_tool_call = session._after_tool_call
        harness.config.before_tool_call = session._refuse_unproductive_call
        session._recall_source = recall_source
        recall_source.bind(session.recall_branch)
        session._tool_call_source = tool_call_source
        tool_call_source.bind(session)
        if config.owns_initial_provider:
            # Ownership starts before any repair/discovery work so every
            # failure path has exactly one closer for the candidate.
            session._owned_providers.append(config.provider)  # type: ignore[arg-type]
        if startup_catalog is not None and config.provider_name == "openai-codex":
            session._persist_codex_model_catalog(
                config.provider,
                startup_catalog,
                (
                    config.runtime_provider_config
                    if isinstance(config.runtime_provider_config, OpenAICodexProviderConfig)
                    else None
                ),
            )
        await session._persist_active_tool_history_repairs()
        # From here a failure closes the session, and the session its workspace.
        unheld.clear()
        try:
            session._apply_runtime_model_catalogs()
            session._apply_thinking_level_override()
            session._sync_thinking_level_to_active_model()
            if config.dynamic_provider is not None or (
                not config.owns_initial_provider and config.provider is not None
            ):
                session._refresh_runtime_provider()
            await session._refresh_runtime_model_limits()
            extension_runtime.bind(session)
            # Attach to session._harness, not the local `harness`:
            # Tool-history repair above updates the active harness before extension
            # listeners attach.
            extension_runtime.attach_harness_listener(session._harness.subscribe)
            # session_start is deferred: hosts emit it via emit_pending_session_start()
            # after installing their UI bridge.
            session._session_start_pending = True
            session._project_trust_commit_pending = not trust_resolution.cancelled
        except BaseException:
            # Once constructed, this session explicitly owns every candidate
            # provider until load returns it to the caller.
            await _finish_aborted_session_close(session)
            raise
        return session

    @property
    def cwd(self) -> Path:
        """Return the session working directory."""
        return self._config.cwd

    @property
    def workspace_label(self) -> str:
        """Return the name this session's workspace is known by: its root.

        It names the session's project where a name is all that is needed,
        such as a transcript's header or a folder under the Tau home. Unlike
        `cwd` it is not a directory of this machine, unless the workspace is.
        """
        return self._workspace_label

    @property
    def workspace_descriptor(self) -> WorkspaceDescriptor | None:
        """Return where this session's workspace runs, or None for one it was given."""
        return self._workspace_descriptor

    @property
    def workspace(self) -> Workspace:
        """Return the workspace handle this session's tool calls act on."""
        return self._workspace

    @property
    def executor(self) -> Executor | None:
        """Return the executor whose tools this session offers the model.

        A child session given this executor and a workspace handle offers the
        same tools, bound to that handle. ``None`` for a session whose tools
        were passed in.
        """
        return self._executor

    async def create_model_provider(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> CreatedModelProvider:
        """Return a model provider of the caller's own, made as a model switch makes one.

        It uses the session's providers and credentials, but not its
        conversation, so a request made with it leaves the session's context
        and prompt cache as they were. `provider` defaults to the session's.
        `model` defaults to the session's model on the session's provider, and
        to the provider's default model on another. `thinking_level` defaults
        to the session's, and a level the model does not offer is moved to one
        it does; a provider an extension registers takes no level. The result
        names the provider and model the defaults resolved to; the caller
        closes it (`aclose`) when done.

        Raises ProviderConfigError for an unknown provider or model, and
        ValueError for an unknown thinking level.
        """
        level = self._thinking_level if thinking_level is None else thinking_level
        level = normalize_thinking_level(level)
        choice = self._model_choice_with_defaults(provider, model)
        provider_name, model = choice.provider_name, choice.model
        try:
            built = await self._build_model_provider(
                choice,
                thinking_level=level,
                observe_headers=False,
                as_session_has_it=(provider_name, model)
                == (self._provider_name, self._harness.config.model),
            )
        except RuntimeError as exc:  # a provider that could not be made, e.g. no credentials
            raise ProviderConfigError(str(exc)) from exc
        return CreatedModelProvider(
            provider=built.provider, provider_name=provider_name, model=model
        )

    def resolve_model_choice(
        self, *, provider: str | None = None, model: str | None = None
    ) -> ModelChoice:
        """Return the provider and model `create_model_provider` would use, checked.

        The defaults are the same. It makes no provider and does not wait, so a
        caller can refuse a choice before it reports anything. The session's own
        provider and model always pass, since the session is using them.

        Raises ProviderConfigError for an unknown provider or model, and for a
        provider other than the session's that has no credentials, that is, one
        not in `available_providers`.
        """
        choice = self._model_choice_with_defaults(provider, model)
        if choice.provider_name == self._provider_name:
            if choice.model != self._harness.config.model:
                self._check_model_offered(choice)
            return choice
        self._check_model_offered(choice)
        if choice.provider_name not in self.available_providers:
            raise ProviderConfigError(f"Provider {choice.provider_name} has no credentials")
        return choice

    def _model_choice_with_defaults(self, provider: str | None, model: str | None) -> ModelChoice:
        """The choice `provider` and `model` name, None taking the session's defaults."""
        provider_name = provider or self._provider_name
        if model is None:
            model = (
                self._harness.config.model
                if provider_name == self._provider_name
                else self._default_model(provider_name)
            )
        return ModelChoice(provider_name=provider_name, model=model)

    def _check_model_offered(self, choice: ModelChoice) -> None:
        """Raise ProviderConfigError unless `choice`'s provider offers its model."""
        effective = self._provider_registry.effective(choice.provider_name)
        if effective is not None and isinstance(effective.definition, DynamicProvider):
            if not any(item.id == choice.model for item in effective.definition.models):
                raise ProviderConfigError(
                    f"Model is not available for provider {choice.provider_name}: {choice.model}"
                )
            return
        if self._provider_settings is None:
            raise ProviderConfigError(f"Provider is not available: {choice.provider_name}")
        validate_provider_model(
            self._provider_settings.get_provider(choice.provider_name), choice.model
        )

    @property
    def provider_settings(self) -> ProviderSettings | None:
        """Return the provider settings this session runs with.

        They are its home's, with any model catalog a provider reported while
        the session ran: the view `resolve_model_choice` checks a choice
        against. Pass them as `CodingSessionConfig.provider_settings` to a child
        session built for this one, so that the child sizes its context and
        remakes its provider as this session would. None for a session made
        without them.
        """
        return self._provider_settings

    @property
    def saves_provider_settings(self) -> bool:
        """Whether this session writes its home's `providers.json`.

        False for a child session, or any made with
        `CodingSessionConfig.persist_provider_settings` off: its choices stay
        in memory, and a login through it is refused.
        """
        return self._saves_provider_settings()

    @property
    def resource_paths(self) -> TauResourcePaths:
        """Return where this session finds its home and its project's resources.

        Its credentials, settings, extensions and user skills are under them.
        Pass them as `CodingSessionConfig.resource_paths` to a child session
        built for this one, so that the child reads the same home rather than
        `TAU_HOME`; the child sets its own cwd and project trust on them.
        """
        return self._resource_paths

    def _default_model(self, provider_name: str) -> str:
        effective = self._provider_registry.effective(provider_name)
        if effective is not None and isinstance(effective.definition, DynamicProvider):
            dynamic = effective.definition
            only = dynamic.models[0].id if len(dynamic.models) == 1 else None
            default = dynamic.default_model or only
        elif self._provider_settings is not None:
            default = self._provider_settings.get_provider(provider_name).default_model
        else:
            raise ProviderConfigError(f"Provider is not available: {provider_name}")
        if not default:
            raise ProviderConfigError(f"Provider {provider_name} has no default model; name one")
        return default

    @property
    def tool_env(self) -> dict[str, str]:
        """Return what extensions add to the environment of this session's tool calls."""
        return self._extension_runtime.tool_env

    @property
    def path_map(self) -> PathMap:
        """Return the map from a host-only file to the executor's path for it.

        Consult it before naming such a file to the model: a user skill, or a
        sub-agent's transcript or report.
        """
        return self._config.path_map

    def model_hints(self) -> ModelHints:
        """Return what a tool call is told about the active model.

        Read at each call, so a call made after the model changed is told
        about the new one. A model whose image support is unknown is taken to
        accept images, as `read` has always taken it. No provider reports a
        size limit for one image, so none is passed and the executor's own
        limit applies. Output over the size this session shows inline is cut
        when it reaches the model, which is what makes a copy worth keeping.

        The session's limit counts characters and the hint counts bytes. The
        number is passed as it is: text is never fewer bytes than characters,
        so every output the session cuts has a copy, and some text short of the
        limit in characters but past it in bytes gets one it did not need.
        """
        return model_hints_for(
            image_support=self._image_support,
            keep_copy_over_bytes=self._buffer_limits().inline_chars,
        )

    @property
    def model(self) -> str:
        """Return the active model for this session."""
        if self._preview_model is not None:
            return self._preview_model.model
        return self._harness.config.model

    @property
    def provider_name(self) -> str:
        """Return the active provider name."""
        if self._preview_model is not None:
            return self._preview_model.provider_name
        return self._provider_name

    @property
    def provider(self) -> ModelProvider:
        """Return the currently active runtime provider."""
        return self._harness.config.provider

    @property
    def inference_provider(self) -> str | None:
        """Return the fixed HF route or automatic mode's last observed provider."""
        return self._inference_provider

    @property
    def inference_provider_mode(self) -> InferenceProviderMode:
        """Return whether Hugging Face routing is automatic or explicitly fixed."""
        return self._inference_provider_mode

    @property
    def _active_dynamic_provider(self) -> DynamicProvider | None:
        effective = self._provider_registry.effective(self.provider_name)
        if effective is None or not isinstance(effective.definition, DynamicProvider):
            return None
        return effective.definition

    @property
    def _active_dynamic_model(self) -> ProviderModel | None:
        dynamic = self._active_dynamic_provider
        if dynamic is None:
            return None
        return next((model for model in dynamic.models if model.id == self.model), None)

    @property
    def available_providers(self) -> tuple[str, ...]:
        """Return provider names Tau can call with available credentials."""
        names: list[str] = []
        if self._provider_settings is not None:
            names.extend(provider.name for provider in self._usable_provider_configs())
        for effective in self._provider_registry.effective_providers():
            if (
                isinstance(effective.definition, DynamicProvider)
                and (effective.definition.models or effective.definition.id == self._provider_name)
                and effective.definition.id not in names
            ):
                names.append(effective.definition.id)
        return tuple(names) or (self._provider_name,)

    def provider_config(self, provider_name: str) -> ProviderConfig | None:
        """Return configured metadata for a provider available to this session."""
        if self._provider_settings is None:
            return self._runtime_provider_config if provider_name == self.provider_name else None
        try:
            return self._provider_settings.get_provider(provider_name)
        except ProviderConfigError:
            return None

    @property
    def available_models(self) -> tuple[str, ...]:
        """Return model names for the active provider when it is usable."""
        dynamic = self._active_dynamic_provider
        if dynamic is not None:
            return tuple(model.id for model in dynamic.models)
        if self._provider_settings is None:
            return (self.model,)
        try:
            provider = self._provider_settings.get_provider(self.provider_name)
        except ProviderConfigError:
            return (self.model,)
        if not self._provider_is_usable(provider):
            return ()
        return provider.models

    @property
    def available_model_choices(self) -> tuple[ModelChoice, ...]:
        """Return provider/model choices from the effective runtime view."""
        choices: list[ModelChoice] = []
        dynamic_ids: set[str] = set()
        for effective in self._provider_registry.effective_providers():
            if isinstance(effective.definition, DynamicProvider):
                dynamic = effective.definition
                dynamic_ids.add(dynamic.id)
                choices.extend(ModelChoice(dynamic.id, model.id) for model in dynamic.models)
        if self._provider_settings is not None:
            choices.extend(
                ModelChoice(provider.name, model)
                for provider in self._usable_provider_configs()
                if provider.name not in dynamic_ids
                for model in provider.models
            )
        if not choices and self._provider_settings is None:
            return (ModelChoice(provider_name=self._provider_name, model=self.model),)
        return tuple(choices)

    @property
    def scoped_model_choices(self) -> tuple[ModelChoice, ...]:
        """Return scoped references, including inert trusted built-in references."""
        if self._provider_settings is None:
            return ()
        available = set(self.available_model_choices)
        choices: list[ModelChoice] = []
        for item in self._provider_settings.scoped_models:
            choice = ModelChoice(provider_name=item.provider, model=item.model)
            if choice in available or self._stable_dynamic_scoped_provider(item.provider):
                choices.append(choice)
        return tuple(choices)

    @property
    def has_stale_active_model(self) -> bool:
        """Whether the committed runtime model disappeared from the picker snapshot."""
        return ModelChoice(self._provider_name, self._harness.config.model) not in (
            self.available_model_choices
        )

    @property
    def unavailable_scoped_model_choices(self) -> tuple[ModelChoice, ...]:
        """Return persisted references that have no current provider snapshot row."""
        available = set(self.available_model_choices)
        return tuple(choice for choice in self.scoped_model_choices if choice not in available)

    def _stable_dynamic_scoped_provider(self, provider_name: str) -> bool:
        return any(
            layer.token.source_id.startswith("built-in:")
            and layer.provider.stable_scoped_references
            for layer in self._provider_registry.layers(provider_name)
        )

    def _effective_stable_dynamic_scoped_provider(self, provider_name: str) -> bool:
        effective = self._provider_registry.effective(provider_name)
        return bool(
            effective is not None
            and effective.source_id.startswith("built-in:")
            and isinstance(effective.definition, DynamicProvider)
            and effective.definition.stable_scoped_references
        )

    @property
    def tools(self) -> tuple[AgentTool, ...]:
        """Return the tools available to the agent."""
        return tuple(self._harness.config.tools)

    def remove_tools(self, names: Iterable[str]) -> tuple[str, ...]:
        """Take the named tools from this session, and return the names it had.

        The removal that goes with registering a tool, for whoever built the
        session: a child session that keeps all its tools but some, which
        `CodingSessionConfig.allowed_tool_names` cannot say. A name the session
        has no tool by is ignored, and is not kept: a tool registered by that
        name later stays. The system prompt lists the tools, so it is rebuilt
        (`refresh_system_prompt`).

        Raises `RuntimeError` while a run is going on, since the run keeps the
        tools it started with. The removed tools stay removed across a reload
        and a resume of the same session. They belong to this object, not to
        the session file: resuming or starting a different session gives its
        tools back, and so does a fresh `CodingSession.load` of the same file,
        so whoever loads it again removes them again.
        """
        if self.is_running:
            raise RuntimeError("Tools cannot be removed while the session is running")
        wanted = frozenset(names)
        removed = tuple(tool.name for tool in self._harness.config.tools if tool.name in wanted)
        # A tool switched off is still the session's, and removing it means it
        # is not put back when it is switched on.
        held = tuple(
            name
            for name, (tool, _) in self._switched_off_tools.items()
            if name in wanted and tool is not None
        )
        for name in held:
            del self._switched_off_tools[name]
        removed += held
        if removed:
            self._removed_tool_names |= frozenset(removed)
            self._harness.config.tools = _without_tools(
                self._harness.config.tools, self._removed_tool_names
            )
            self.refresh_system_prompt()
        return removed

    @property
    def switched_off_tool_names(self) -> frozenset[str]:
        """The names `set_tools_enabled` has switched off."""
        return frozenset(self._switched_off_tools)

    def set_tools_enabled(self, names: Iterable[str], enabled: bool) -> tuple[str, ...]:
        """Switch the named tools off, or back on, and return the names that changed.

        For a person choosing what the model may use, as `/subagents off`
        does. Unlike `remove_tools` it can be undone: a tool switched off is
        kept, and comes back when it is switched on. A name stays off across a
        reload and across starting or resuming another session, and a tool
        composed by that name then is held back too. A name the session has no
        tool by, or one already as asked, is ignored, and switching on a name
        whose tool is no longer composed puts nothing back and reports nothing.
        The system prompt lists the tools, so it is rebuilt.

        Raises `RuntimeError` while a run is going on, since the run keeps the
        tools it started with.
        """
        if self.is_running:
            raise RuntimeError("Tools cannot be switched while the session is running")
        wanted = frozenset(names)
        tools = list(self._harness.config.tools)
        if enabled:
            # A name whose tool the last composition did not make is no longer
            # held back, but nothing was put back, so it is not reported.
            put_back: list[str] = []
            for name in [name for name in self._switched_off_tools if name in wanted]:
                tool, following = self._switched_off_tools.pop(name)
                if tool is not None:
                    tools = _with_tool_before(tools, tool, following)
                    put_back.append(name)
            changed = tuple(put_back)
        else:
            changed = tuple(tool.name for tool in tools if tool.name in wanted)
            self._switched_off_tools.update(_held_back(tools, wanted))
            tools = [tool for tool in tools if tool.name not in wanted]
        if changed:
            self._harness.config.tools = tools
            self.refresh_system_prompt()
        return changed

    def _hold_back_switched_off(self, tools: Sequence[AgentTool]) -> list[AgentTool]:
        """Take the switched-off tools out of a fresh composition, kept to put back."""
        names = frozenset(self._switched_off_tools)
        for name in names:
            self._switched_off_tools[name] = (None, ())
        self._switched_off_tools.update(_held_back(tools, names))
        return [tool for tool in tools if tool.name not in names]

    @property
    def extension_tool_sources(self) -> dict[str, str]:
        """Map active extension-provided tools to their owning extension."""
        return self._extension_runtime.extension_tool_sources

    @property
    def messages(self) -> tuple[AgentMessage, ...]:
        """Return the restored/current transcript."""
        return self._harness.messages

    @property
    def state(self) -> SessionState:
        """Return the last replayed durable session state."""
        return self._state

    async def session_entries(self) -> tuple[SessionEntry, ...]:
        """Return append-only entries for frontend session inspection."""
        return tuple(await self._read_session_entries())

    async def tree_choices(self) -> tuple[SessionTreeChoice, ...]:
        """Return branchable session entries for a tree picker."""
        entries = await self._read_session_entries()
        ordered_entries, branch_indents = _tree_layout(entries)
        labels_by_id, label_timestamps_by_id = _resolved_labels(entries)
        active_choice_id = _active_branchable_entry_id(entries, self._state.active_leaf_id)
        return tuple(
            SessionTreeChoice(
                entry_id=entry.id,
                label=_tree_choice_label(entry, branch_indent=branch_indents.get(entry.id, 0)),
                active=entry.id == active_choice_id,
                is_tool_call=_is_tool_call_tree_entry(entry),
                bookmark_label=labels_by_id.get(entry.id),
                label_timestamp=label_timestamps_by_id.get(entry.id),
            )
            for entry in ordered_entries
            if _is_branchable_tree_entry(entry)
        )

    async def set_label(self, target_id: str, label: str | None) -> LabelEntry:
        """Set or clear the bookmark on an existing session entry."""
        if self._harness.is_running:
            raise RuntimeError(TREE_RUNNING_MESSAGE)
        await self._idle_cache.wait_for_commit()
        await self._flush_pending_message_writes(context=self._diagnostic_context())
        entries = await self._read_session_entries()
        if target_id not in {entry.id for entry in entries}:
            raise ValueError(f"Unknown session entry: {target_id}")
        normalized = label.strip() if label is not None else ""
        entry = LabelEntry(
            parent_id=self._last_parent_id,
            target_id=target_id,
            label=normalized or None,
        )
        await self._append_session_entry(entry)
        self._last_parent_id = entry.id
        await self._refresh_persisted_state(leaf_id=entry.id)
        return entry

    async def branch_to_entry(
        self,
        entry_id: str,
        *,
        summarize: bool = False,
        custom_instructions: str | None = None,
        replace_instructions: bool = False,
    ) -> SessionTreeBranchResult:
        """Move the active leaf to a previous entry, preserving existing history."""
        if self._harness.is_running:
            raise RuntimeError(TREE_RUNNING_MESSAGE)
        await self._idle_cache.disarm()
        await self._flush_pending_message_writes(context=self._diagnostic_context())
        entries = await self._read_session_entries()
        by_id = {entry.id: entry for entry in entries}
        if entry_id not in by_id:
            raise ValueError(f"Unknown session entry: {entry_id}")
        selected_entry = by_id[entry_id]
        if not _is_branchable_tree_entry(selected_entry):
            raise ValueError(f"Session entry cannot be branched from: {entry_id}")

        # Messages added on the branch being left are not shown on the new one.
        self._unshown_appends.clear()
        target_id: str | None = entry_id
        input_prefill: str | None = None
        summary_entry: BranchSummaryEntry | None = None
        if summarize:
            abandoned_messages = _messages_after_entry_on_active_path(
                entries,
                entry_id,
                self._last_parent_id,
            )
            if abandoned_messages:
                generated = await self._summarize_branch_messages(
                    abandoned_messages,
                    custom_instructions=custom_instructions,
                    replace_instructions=replace_instructions,
                )
                summary_entry = BranchSummaryEntry(
                    parent_id=entry_id,
                    branch_root_id=entry_id,
                    summary=generated.text,
                    usage=generated.usage,
                    provider=generated.provider,
                    model=generated.model,
                    response_provider=generated.response_provider,
                )
                await self._append_session_entry(summary_entry)
                target_id = summary_entry.id
        elif selected_entry.type == "message" and isinstance(selected_entry.message, UserMessage):
            target_id = selected_entry.parent_id
            input_prefill = selected_entry.message.text

        self._preview_model = None
        self._preview_thinking = None
        self._preview_thinking_explicit = False
        self._preview_thinking_choice = None
        self._last_parent_id = target_id

        # Plain navigation is in-memory only. A summary above is the sole write,
        # and becomes the file-order tip when present.
        await self._refresh_persisted_state(leaf_id=target_id)
        history_repair = await self._persist_active_tool_history_repairs()
        if history_repair is None:
            self._harness.replace_messages(self._state.messages)
        self._invalidate_context_usage_cache()
        self._thinking_level = _state_thinking_level(
            self._state,
            default=_default_thinking_level_for_active_model(self),
        )
        self._sync_thinking_level_to_active_model()
        self._refresh_runtime_provider()
        suffix = " with branch summary" if summary_entry is not None else ""
        if history_repair is not None:
            suffix += " and repaired malformed tool history"
        if input_prefill is not None:
            return SessionTreeBranchResult(
                message=f"Branched session before {entry_id}{suffix}.",
                input_prefill=input_prefill,
            )
        return SessionTreeBranchResult(message=f"Branched session at {target_id}{suffix}.")

    @property
    def thinking_level(self) -> ThinkingLevel:
        """Return the active thinking mode for future turns."""
        choice = ModelChoice(self.provider_name, self.model)
        if self._preview_thinking is not None and self._preview_thinking_choice == choice:
            return self._preview_thinking
        return self._thinking_level

    @property
    def default_thinking_level(self) -> ThinkingLevel | None:
        """The level the active model starts at; None when it has no levels.

        Its saved default, else the level the session started with, else the
        provider's default for it: what clearing the thinking level returns to.
        """
        levels = self.available_thinking_levels
        if not levels:
            return None
        fallback = self._launch_config.thinking_level
        dynamic_model = self._active_dynamic_model
        if dynamic_model is not None:
            return _starting_dynamic_thinking_level(
                dynamic_model,
                launched=fallback,
                remembered=self._remembered_dynamic_level(self.provider_name, self.model),
            )
        provider = self._selected_provider_config()
        level = (
            fallback
            if provider is None
            else _preferred_thinking_level_for_model(provider, model=self.model, fallback=fallback)
        )
        if level in levels:
            return level
        return next((choice for choice in levels if choice != UPSTREAM_THINKING_LEVEL), levels[0])

    @property
    def available_thinking_levels(self) -> tuple[ThinkingLevel, ...]:
        """Return thinking modes supported by the active provider/model."""
        dynamic = self._active_dynamic_provider
        if dynamic is not None:
            model = self._active_dynamic_model
            if model is None:
                return ()
            return model.thinking_levels or ()
        if self._provider_settings is None:
            return THINKING_LEVELS
        provider = self._selected_provider_config()
        if provider is None:
            return ()
        return provider_thinking_levels(provider, model=self.model)

    @property
    def thinking_unavailable_reason(self) -> str | None:
        """Return why thinking controls are unavailable for the active model."""
        if self.available_thinking_levels:
            return None
        dynamic = self._active_dynamic_provider
        if dynamic is not None:
            model = self._active_dynamic_model
            if model is None:
                return f"{self.provider_name}:{self.model} metadata is not available"
            if model.thinking_levels is None:
                return (
                    f"{self.provider_name}:{self.model} does not declare configurable "
                    "thinking levels"
                )
            return f"{self.provider_name}:{self.model} declares no configurable thinking levels"
        provider = self._selected_provider_config()
        if provider is None:
            return "Active provider settings are not available"
        return provider_thinking_unavailable_reason(provider, model=self.model)

    @property
    def thinking_config_warning(self) -> str | None:
        """Explain a thinking setup that drops the active model's selected level."""
        if self._active_dynamic_provider is not None:
            return None
        provider = self._selected_provider_config()
        if provider is None:
            return None
        return provider_thinking_config_warning(provider, model=self.model)

    @property
    def storage(self) -> SessionStorage:
        """Return the backing session storage."""
        return self._config.storage

    async def export(
        self,
        destination: Path | None = None,
        *,
        format: str | None = None,
    ) -> Path:
        """Export the current session to a user-facing artifact."""
        entries = await self._read_session_entries()
        session_path = _storage_path(self._config.storage)
        export_format = normalize_export_format(
            format or (destination.suffix.removeprefix(".") if destination else "html")
        )
        output_path = _resolve_export_destination(
            destination,
            cwd=self.cwd,
            session_path=session_path,
            format=export_format,
        )
        return export_session_artifact(
            entries,
            output_path,
            title=_session_export_title(self),
            source=str(session_path) if session_path is not None else self.session_id,
            format=export_format,
            system_prompt=self.system_prompt,
        )

    @property
    def skills(self) -> tuple[Skill, ...]:
        """Return loaded skills."""
        return self._skills

    @property
    def discovered_skills(self) -> tuple[Skill, ...]:
        """Return the skills the session's skill folders hold, under its trust.

        The same as `skills`, except for a session made with skills off: it
        neither lists them to the model nor expands `/skill:<name>`, but an
        extension can still put one in a prompt of its own.
        """
        return self._discovered_skills

    @property
    def prompt_templates(self) -> tuple[PromptTemplate, ...]:
        """Return loaded prompt templates."""
        return self._prompt_templates

    @property
    def context_files(self) -> tuple[ProjectContextFile, ...]:
        """Return active project context files."""
        return self._context_files

    @property
    def system_prompt_files(self) -> tuple[Path, ...]:
        """Return active discovered system-prompt resource files."""
        custom_paths = (
            (self._custom_system_prompt_path,)
            if self._custom_system_prompt_path is not None
            else ()
        )
        return (*custom_paths, *self._append_system_prompt_paths)

    @property
    def cli_append_system_prompt_paths(self) -> tuple[Path, ...]:
        """Return file arguments supplied through ``--append-system-prompt``."""
        return self._config.cli_append_system_prompt_paths

    @property
    def context_token_estimate(self) -> int:
        """Return the best available token count for the active provider context."""
        return self.context_usage.total_tokens

    @property
    def has_provider_context_usage(self) -> bool:
        """Return whether valid provider usage anchors the active context count."""
        return self.context_usage.uses_provider_usage

    @property
    def context_usage(self) -> ContextUsageEstimate:
        """Return structured context accounting for the active provider context."""
        if self._context_usage_cache is None:
            self._context_usage_cache = estimate_context_usage(
                system=self._harness.config.system,
                messages=tuple(
                    message
                    for message in self._harness.messages
                    if not getattr(message, "exclude_from_context", False)
                ),
                tools=tuple(self._harness.config.tools),
                chars_per_token=self._context_chars_per_token(),
            )
        return self._context_usage_cache

    @property
    def system_prompt(self) -> str:
        """Return the effective system prompt sent to the model."""
        return self._harness.config.system

    def refresh_system_prompt(self) -> None:
        """Rebuild the system prompt from the live resources and extension sections.

        An extension that changes its prompt section after load calls this
        through its runtime; a run going on sends the new prompt with its next
        request. An explicit `system` override is left alone.
        """
        if self._config.system is not None:
            return
        system = build_system_prompt(self._system_prompt_options())
        if system != self._harness.config.system:
            self._harness.config.system = system
            self._invalidate_context_usage_cache()

    def _system_prompt_options(self) -> BuildSystemPromptOptions:
        return _placed_prompt(
            self._config,
            BuildSystemPromptOptions(
                cwd=self.cwd,
                tools=self.tools,
                skills=self.skills,
                custom_prompt=(
                    self._config.custom_system_prompt
                    if self._config.custom_system_prompt is not None
                    else self._custom_system_prompt
                ),
                append_sections=_append_prompt_sections(
                    self._append_system_prompts,
                    self._append_system_prompt_paths,
                    self._config.append_system_prompt,
                ),
                context_files=self.context_files,
                extra_guidelines=self._extension_runtime.prompt_guidelines,
                extra_sections=self._extension_runtime.sourced_prompt_sections,
                custom_prompt_source=_custom_prompt_source(
                    explicit=self._config.custom_system_prompt is not None,
                    path=self._custom_system_prompt_path,
                ),
            ),
        )

    @property
    def system_prompt_inspection(self) -> SystemPromptInspection:
        """Return the effective prompt with source attribution for local inspection."""
        if self._config.system is not None:
            return SystemPromptInspection(
                text=self.system_prompt,
                sources=(
                    SystemPromptSource(
                        kind="system",
                        label="System prompt override",
                        source="CodingSessionConfig.system",
                        content=self.system_prompt,
                    ),
                ),
            )
        inspection = build_system_prompt_inspection(self._system_prompt_options())
        if inspection.text == self.system_prompt:
            return inspection
        return SystemPromptInspection(
            text=self.system_prompt,
            sources=(
                SystemPromptSource(
                    kind="runtime",
                    label="Effective system prompt",
                    source=f"active {BRANDING.product_name} session (runtime-composed)",
                    content=self.system_prompt,
                ),
            ),
        )

    @property
    def auto_compact_token_threshold(self) -> int | None:
        """Return the effective automatic compaction threshold, if any.

        A user-set threshold outlives model switches, so it is capped at the
        selected model's own limit (its live limit, or its declared window less
        the reserve) while that model is active, and comes back when a model
        with room for it is selected again. A model no catalog declares has no
        limit to cap at, so a user-set value is used as given. Without one, the
        model's limit applies, at most `DEFAULT_AUTO_COMPACT_TOKEN_CAP`.
        """
        if not self._auto_compact_enabled:
            return None
        limit = self._model_auto_compact_limit()
        if self._auto_compact_token_threshold is not None:
            if limit is None:
                return self._auto_compact_token_threshold
            return min(self._auto_compact_token_threshold, limit)
        if limit is None:
            limit = auto_compaction_threshold_for_context_window(DEFAULT_CONTEXT_WINDOW_TOKENS)
        return None if limit is None else min(limit, DEFAULT_AUTO_COMPACT_TOKEN_CAP)

    def _model_auto_compact_limit(self) -> int | None:
        """The selected model's own compaction limit, or None when nothing declares it."""
        learned = self._learned_context_window()
        if learned is not None:
            return auto_compaction_threshold_for_context_window(learned[0])
        if self._runtime_model_limits_key == (self.provider_name, self.model):
            limits = self._runtime_model_limits
            if limits is not None:
                return limits.effective_auto_compact_token_limit
        declared = self._declared_context_window()
        if declared is None:
            return None
        return auto_compaction_threshold_for_context_window(declared[0])

    @property
    def reasoning_guard(self) -> ReasoningGuardSetting:
        """Whether the reasoning guard runs, and any budget set for this session."""
        return self._reasoning_guard

    @property
    def reasoning_budget_chars(self) -> int | None:
        """The per-turn thinking budget in force, None when there is none."""
        setting = self._reasoning_guard
        if not setting.enabled:
            return None
        return request_reasoning_chars(
            [], self._level_reasoning_chars(), self._served_model_limits(), chars=setting.chars
        )

    def set_reasoning_guard(self, setting: ReasoningGuardSetting) -> None:
        """Set the reasoning guard for this session, from its next request on."""
        self._reasoning_guard = setting
        self._config = replace(self._config, reasoning_guard=setting)
        self._changed_settings.add("reasoning-guard")

    def set_auto_compaction_enabled(self, enabled: bool) -> None:
        """Enable or disable automatic compaction for future turns."""
        self._auto_compact_enabled = enabled
        self._config = replace(self._config, auto_compact_enabled=enabled)
        self._changed_settings.add("auto-compact")
        self._rearm_idle_cache()  # timed compaction follows auto-compaction

    def set_auto_compact_token_threshold(self, threshold: int) -> None:
        """Set the automatic compaction threshold for future turns and enable it.

        The next compaction decision reads the new value; nothing is restarted.
        """
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold <= 0:
            raise ValueError("Auto-compact threshold must be a positive token count")
        self._auto_compact_token_threshold = threshold
        self._auto_compact_enabled = True
        self._config = replace(
            self._config, auto_compact_token_threshold=threshold, auto_compact_enabled=True
        )
        self._changed_settings.add("auto-compact")
        self._rearm_idle_cache()  # the size timed compaction waits for

    @property
    def changed_settings(self) -> tuple[SessionSetting, ...]:
        """The settings changed since the session started, which `clear_setting` undoes."""
        return tuple(key for key in SESSION_SETTINGS if key in self._changed_settings)

    def clear_setting(self, setting: SessionSetting) -> None:
        """Return `setting` to the value the session started with.

        That is a launch flag's or environment variable's value, else the
        model's or Tau's default, read again from now on.
        """
        launch = self._launch_config
        if setting == "auto-compact":
            self._auto_compact_token_threshold = launch.auto_compact_token_threshold
            self._auto_compact_enabled = launch.auto_compact_enabled
            self._config = replace(
                self._config,
                auto_compact_token_threshold=launch.auto_compact_token_threshold,
                auto_compact_enabled=launch.auto_compact_enabled,
            )
        elif setting == "timed-compaction":
            self._config = replace(self._config, timed_compaction=launch.timed_compaction)
        elif setting == "keepalive":
            self._config = replace(self._config, cache_keepalive=launch.cache_keepalive)
        elif setting == "reasoning-guard":
            self._config = replace(self._config, reasoning_guard=launch.reasoning_guard)
            self._reasoning_guard = (
                launch.reasoning_guard
                if launch.reasoning_guard is not None
                else startup_reasoning_guard()
            )
        else:
            raise ValueError(f"Unknown setting: {setting}")
        self._changed_settings.discard(setting)
        self._rearm_idle_cache()

    @property
    def auto_compaction_enabled(self) -> bool:
        """Return whether automatic compaction is enabled."""
        return self._auto_compact_enabled

    @property
    def context_window_tokens(self) -> int:
        """Return the selected model's discovered or configured context window.

        The selected model is the pending TUI selection when there is one, so
        the window is looked up under that selection's provider, not the
        committed runtime's. A model nothing declares gets the default window.
        """
        declared = self._declared_context_window()
        return DEFAULT_CONTEXT_WINDOW_TOKENS if declared is None else declared[0]

    @property
    def declared_context_window_tokens(self) -> int | None:
        """Return the selected model's window when something declares it, else None."""
        declared = self._declared_context_window()
        return None if declared is None else declared[0]

    def _learned_context_window(self) -> tuple[int, str] | None:
        """A window this session learned from the provider's server, if any."""
        key = (self.provider_name, self.model)
        stated = self._stated_context_windows.get(key)
        if stated is not None:
            return stated, "stated by the provider's overflow error"
        served = self._served_context_windows.get(key)
        if served is not None:
            return served, "reported by the provider's server"
        return None

    def _declared_context_window(self) -> tuple[int, str] | None:
        """The selected model's window and where it was declared, if anywhere."""
        learned = self._learned_context_window()
        if learned is not None:
            return learned
        if self._runtime_model_limits_key == (self.provider_name, self.model):
            limits = self._runtime_model_limits
            if limits is not None:
                return limits.context_window, "provider live catalog"
        dynamic_model = self._active_dynamic_model
        if dynamic_model is not None and dynamic_model.context_window is not None:
            return dynamic_model.context_window, "extension provider"
        provider = self._selected_provider_config()
        if provider is None:
            return None
        window = provider.context_windows.get(self.model)
        if window is None:
            metadata = provider.model_metadata.get(self.model)
            window = metadata.context_window if metadata is not None else None
        return None if window is None else (window, "configured catalog")

    async def _after_tool_call(
        self, call: ToolCall, result: AgentToolResult, is_error: bool
    ) -> tuple[AgentToolResult, bool]:
        """Save a tool call's output and keep an oversized one out of the transcript."""
        output_window = self._output_window(call.name)
        shown = self._buffer_result(
            result,
            output_window=output_window,
            first_line=read_first_line(call.arguments),
            # Only the built-in read's own cut note can send the model back to
            # the file; a `read` cut any other way is saved like other output.
            source_path=(
                read_source_path(result.details)
                if call.name == "read" and output_window == "head"
                else None
            ),
            output_name=output_file_name(call.name, call.id),
        )
        cut_note = self._tool_guards.take_cut_note(call)
        if not self._tool_guards.take_cleared(call):
            return shown, is_error
        self._tool_guards.record(call, result, shown, is_error)
        if cut_note is not None:
            shown = shown.model_copy(
                update={"content": [*shown.content, TextContent(text=cut_note)]}
            )
        return shown, is_error

    async def _refuse_unproductive_call(self, call: ToolCall) -> tuple[bool, str | None]:
        """Refuse a tool call the guards reject; see `ToolCallGuards`."""
        names = self._tool_guards.programs_to_look_up(call)
        if names:
            # The command would run in the workspace, so its programs are the
            # ones that count, not this machine's.
            try:
                found = await self._workspace.which(names)
            except Exception:
                # The guard goes by what it last learned. A lookup that fails
                # must not stop the call from being checked, or made.
                _logger.warning("could not ask the workspace for %s", names, exc_info=True)
            else:
                self._tool_guards.learn_programs(
                    {name: found.get(name) is not None for name in names}
                )
        return self._tool_guards.check(call)

    def _buffer_result(
        self,
        result: AgentToolResult,
        *,
        output_window: ToolOutputWindow = "ends",
        first_line: int = 1,
        source_path: str | None = None,
        output_name: str | None = None,
    ) -> AgentToolResult:
        """Save a tool call's output beside the session file; window it if oversized.

        With `output_name` the output is saved whatever its size (see
        `buffer_tool_result`). A session with no file of its own saves only
        oversized outputs, to the per-user temp buffer directory. `output_window`
        is the part of an oversized result to keep (`AgentTool.output_window`).
        """
        buffer_dir = self.outputs_dir
        return buffer_tool_result(
            result,
            output_window=output_window,
            buffer_dir=buffer_dir if buffer_dir is not None else default_buffer_dir(),
            limits=self._buffer_limits(),
            first_line=first_line,
            source_path=source_path,
            output_name=output_name if buffer_dir is not None else None,
            # A read's result names the file it read, which is the source
            # path above and not a copy of this output.
            kept_at=None if source_path is not None else result.kept_at,
        )

    def _output_window(self, tool_name: str) -> ToolOutputWindow:
        """The part of an oversized result the named tool asked to keep.

        A call to a tool the session does not have (the loop answers it with
        an error) gets the default.
        """
        for tool in self._harness.config.tools:
            if tool.name == tool_name:
                return tool.output_window
        return "ends"

    def _buffer_limits(self) -> BufferLimits:
        """How much of a tool result is shown inline, for the current model."""
        return BufferLimits.for_context_window(
            self.context_window_tokens, self._config.tool_result_inline_tokens
        )

    @property
    def outputs_dir(self) -> Path | None:
        """Where this session's tool outputs are saved, or None without a session file."""
        session_path = _storage_path(self._config.storage)
        return session_outputs_dir(session_path) if session_path is not None else None

    @property
    def context_window_source(self) -> str:
        """Return where the active context-window limit came from."""
        declared = self._declared_context_window()
        if declared is None:
            return (
                f"default ({DEFAULT_CONTEXT_WINDOW_TOKENS} tokens; no catalog declares this model)"
            )
        return declared[1]

    @property
    def model_limits_discovery_error(self) -> str | None:
        """Return the last non-fatal live model-limit discovery error."""
        return self._model_limits_discovery_error

    @property
    def command_registry(self) -> CommandRegistry:
        """Return the slash-command registry used by this session."""
        return self._command_registry

    @property
    def project_trust_resolution(self) -> ProjectTrustResolution | None:
        """Return this cwd's completed project-input trust resolution."""
        return self._project_trust_resolution

    @property
    def theme_dirs(self) -> tuple[Path, ...]:
        """Return theme directories permitted by this session's trust snapshot."""
        return self._resource_paths.themes_dirs

    async def read_theme_files(self) -> tuple[ThemeFile, ...]:
        """Read the theme files this session's trust snapshot permits.

        The user's are on the host. The project's are in the workspace, and
        are read through it.
        """
        paths = self._resource_paths
        directories = [ResourceDir(HostReader(), paths.root / "themes")]
        if paths.project_resources_enabled:
            project = await project_resources(self.workspace, dirname=paths.project_dirname)
            directories.append(ResourceDir(project.reader, project.themes_dir))
        return await read_theme_files(unique_dirs(directories))

    @property
    def resource_diagnostics(self) -> tuple[ResourceDiagnostic, ...]:
        """Return non-fatal resource and extension diagnostics."""
        trust_diagnostics: tuple[ResourceDiagnostic, ...] = ()
        if self._project_trust_resolution is not None:
            trust_diagnostics = tuple(
                ResourceDiagnostic(kind="project-trust", message=message, severity="error")
                for message in self._project_trust_resolution.diagnostics
            )
        return (
            self._workspace_diagnostics
            + self._resource_diagnostics
            + trust_diagnostics
            + self._extension_runtime.diagnostics
        )

    @property
    def extension_runtime(self) -> ExtensionRuntime:
        """Return the extension runtime bound to this session."""
        return self._extension_runtime

    @property
    def extension_names(self) -> tuple[str, ...]:
        """Return loaded extension names in load order."""
        return self._extension_runtime.extension_names

    @property
    def extension_choices(self) -> tuple[ExtensionChoice, ...]:
        """Return the user and package extensions that can be switched off or on.

        Found as the next load or reload finds them, explicit ``-e`` paths
        included, so a package an explicit path shadows is not offered. A user
        extension comes before a same-named explicit path and is offered;
        switching it off lets the explicit path load. Empty when this launch
        loads no discovered extensions (``--no-extensions``).
        """
        if self._extension_choices is None:
            self._extension_choices = self._find_extension_choices()
        return self._extension_choices

    def _find_extension_choices(self) -> tuple[ExtensionChoice, ...]:
        if not self._config.extensions_enabled:
            return ()
        paths = resource_paths_with_cwd(self._config.resource_paths, self.cwd)
        discovered, _ = discover_extensions(paths, extra_paths=self._config.extension_paths)
        switches = read_extension_switches(paths.root)
        return tuple(
            ExtensionChoice(
                name=entry.name,
                source=entry.source,
                location=(
                    str(entry.path)
                    if entry.path is not None
                    else entry.entry_point.value
                    if entry.entry_point is not None
                    else ""
                ),
                enabled=entry.name not in switches.disabled
                and (entry.on_by_default or entry.name in switches.enabled),
                on_by_default=entry.on_by_default,
            )
            for entry in discovered
            if entry.source in SWITCHABLE_EXTENSION_SOURCES
        )

    def set_extensions_enabled(self, changes: Mapping[str, bool]) -> tuple[str, ...]:
        """Switch extensions off (False) or on (True) from the next load on.

        Saves the choice in the Tau home, for every session; the caller
        reloads to apply it. Returns the names whose state changed. Raises
        RuntimeError during a run and ValueError for a name `extension_choices`
        does not offer, except that a name the settings list can be switched
        back, so one no longer installed can still be taken off its list.

        Only a choice that differs from the extension's default is kept: one
        off by default is named in ``enabled`` when switched on, any other in
        ``disabled`` when switched off.
        """
        self._require_idle("switch extensions")
        home = resource_paths_with_cwd(self._config.resource_paths, self.cwd).root
        before = read_extension_switches(home)
        defaults = {choice.name: choice.on_by_default for choice in self.extension_choices}
        unknown = sorted(
            name
            for name, enabled in changes.items()
            if name not in defaults
            and not (enabled and name in before.disabled)
            and not (not enabled and name in before.enabled)
        )
        if unknown:
            raise ValueError(f"No extension to switch named {', '.join(unknown)}.")
        disabled = set(before.disabled)
        switched_on = set(before.enabled)
        for name, enabled in changes.items():
            if enabled:
                disabled.discard(name)
                if not defaults.get(name, True):
                    switched_on.add(name)
            else:
                switched_on.discard(name)
                if defaults.get(name, False):
                    disabled.add(name)
        after = ExtensionSwitches(disabled=frozenset(disabled), enabled=frozenset(switched_on))
        # Found afresh either way: another process may have switched them.
        self._extension_choices = None
        if after == before:
            return ()
        write_extension_switches(home, after)
        return tuple(sorted((before.disabled ^ after.disabled) | (before.enabled ^ after.enabled)))

    @property
    def session_stats(self) -> SessionStats:
        """Return cumulative activity and billed usage for the active branch."""
        cached = self._session_stats_cache
        if cached is not None and cached[0] is self._state and cached[1] is self._config:
            return cached[2]
        stats = calculate_session_stats(self._state.entries, pricing=self._pricing_for_response)
        self._session_stats_cache = (self._state, self._config, stats)
        return stats

    def _idle_cache_settings(self) -> IdleCacheSettings | None:
        """The active model's `idle_cache` setting from the catalog, if any."""
        provider = _provider_config_for_name(self._config, self.provider_name)
        if provider is None or not hasattr(provider, "model_metadata"):
            return None
        metadata = provider.model_metadata.get(self.model)
        return None if metadata is None else metadata.idle_cache

    @property
    def cache_keepalive_enabled(self) -> bool:
        """Whether the session keeps its prompt cache warm while it waits.

        Set for the session (`set_cache_keepalive`), else on the command line,
        else per model in the catalog; off without any of them.
        """
        if self._config.cache_keepalive is not None:
            return self._config.cache_keepalive
        started = startup_switch(CACHE_KEEPALIVE_ENV)
        if started is not None:
            return started
        settings = self._idle_cache_settings()
        return settings is not None and settings.keepalive is True

    def set_cache_keepalive(self, enabled: bool) -> None:
        """Turn keepalive on or off for this session, from this idle on."""
        self._config = replace(self._config, cache_keepalive=enabled)
        self._changed_settings.add("keepalive")
        self._rearm_idle_cache()

    def set_timed_compaction(self, enabled: bool) -> None:
        """Turn timed compaction on or off for this session, from this idle on."""
        self._config = replace(self._config, timed_compaction=enabled)
        self._changed_settings.add("timed-compaction")
        self._rearm_idle_cache()

    def _rearm_idle_cache(self) -> None:
        # A waiting timer reads the new settings when its action is due; this
        # starts one only where the old settings left none. During a run,
        # the run arms it when it settles.
        if not self._harness.is_running:
            self._idle_cache.resume()

    @property
    def timed_compaction_enabled(self) -> bool:
        """Whether the session compacts before its prompt cache lapses while it waits.

        A form of auto-compaction: with that off, timed compaction does nothing
        whatever this says.
        """
        if self._config.timed_compaction is not None:
            return self._config.timed_compaction
        started = startup_switch(TIMED_COMPACT_ENV)
        if started is not None:
            return started
        settings = self._idle_cache_settings()
        return settings is not None and settings.timed_compact is True

    def _last_cached_reply(self) -> tuple[int, AssistantMessage] | None:
        """The last reply and its index, when its cache entry lasts an hour.

        Only then is there an entry a keepalive can read: a 1-hour request is
        not served from a 5-minute entry, and other providers record no cache
        lifetime at all. The lifetime is what the server reported writing, at
        the last request that wrote: a request's TTL only asks for one, which
        the server may not give, and a read restates nothing, the entry keeping
        the lifetime it was written with. A reply with no report goes by what
        its request asked for.
        """
        if _cache_refresher(self._harness.config.provider) is None:
            return None
        messages = self._harness.messages
        last: tuple[int, AssistantMessage] | None = None
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if not isinstance(message, AssistantMessage):
                continue
            usage = message.usage
            if last is None:
                if (
                    usage.cache_ttl != "1h"
                    or usage.cache_read + usage.cache_write == 0
                    or message.model != self.model
                ):
                    return None
                last = (index, message)
            elif message.model != self.model or usage.cache_ttl != "1h":
                break
            if usage.cache_write > 0:
                if usage.cache_write_1h is None:
                    break
                return last if usage.cache_write_1h * 2 > usage.cache_write else None
        return last

    def idle_cache_policy(self) -> IdleCachePolicy:
        """What the session will do over an idle, as its settings resolve now.

        The keepalive count is the catalog's, else `floor(cacheWrite1h /
        cacheRead)` of the cost tier that fits the last request; with neither,
        keepalive is unavailable.
        """
        settings = self._idle_cache_settings()
        fraction: float | None = None
        if self.timed_compaction_enabled and self.auto_compact_token_threshold is not None:
            fraction = (
                settings.timed_compact_fraction
                if settings is not None and settings.timed_compact_fraction is not None
                else DEFAULT_TIMED_COMPACT_FRACTION
            )
        if not self.cache_keepalive_enabled:
            return IdleCachePolicy(timed_compact_fraction=fraction)
        count = settings.keepalive_count if settings is not None else None
        if count is None:
            last = self._last_cached_reply()
            if last is not None:
                message = last[1]
                count = keepalive_count_for_rates(
                    self._pricing_for_response(
                        message.provider, message.model, request_prompt_tokens(message.usage)
                    )
                )
        return IdleCachePolicy(keepalive_count=count or 0, timed_compact_fraction=fraction)

    def idle_cache_anchor(self) -> IdleCacheAnchor | None:
        """The last request that touched the cache, if an idle action can act on it."""
        last = self._last_cached_reply()
        if last is None:
            return None
        message = last[1]
        duration = message.timing.total_duration_ms if message.timing is not None else 0
        return IdleCacheAnchor(key=message, touched_ms=message.timestamp - duration)

    def idle_compaction_due(self) -> bool:
        """Whether the context is big enough for timed compaction to compact it.

        At least the policy's fraction of the auto-compact threshold, and with
        something before the recent entries a compaction keeps.
        """
        fraction = self.idle_cache_policy().timed_compact_fraction
        threshold = self.auto_compact_token_threshold
        if fraction is None or threshold is None or len(self._state.context_entry_ids) < 2:
            return False
        return self.context_token_estimate >= fraction * threshold

    def add_idle_compaction_listener(
        self, listener: Callable[[], Awaitable[None]]
    ) -> Callable[[], None]:
        """Call `listener` after a timed compaction; returns a function to remove it.

        A timed compaction happens while no run is going on, so it reaches no
        run's events: a host that shows the transcript, or must follow a
        compaction with something, hears of it here.
        """
        self._idle_compaction_listeners.append(listener)

        def remove() -> None:
            with suppress(ValueError):
                self._idle_compaction_listeners.remove(listener)

        return remove

    async def compact_idle(self) -> bool:
        """Compact while the prompt cache is warm, before the session lets it lapse.

        The same compaction a prompt would start once the context is over the
        threshold, done sooner, while its summary request still reads the
        cache. True if it compacted.
        """
        if self._harness.is_running or not self.idle_compaction_due():
            return False
        plan = self._recent_preserving_compaction_plan()
        if plan is None:
            return False
        start = CompactionStartEvent(reason="threshold")
        await self._extension_runtime.emit_event(start)
        try:
            try:
                await self._compact_with_plan(plan, on_commit=self._idle_cache.committing)
            finally:
                self._idle_cache.committed()
        except asyncio.CancelledError:
            await self._extension_runtime.emit_event(
                CompactionEndEvent(
                    reason="threshold",
                    aborted=True,
                    will_retry=False,
                    error_message="Timed compaction was cancelled",
                )
            )
            raise
        except Exception as exc:  # noqa: BLE001 - nothing awaits the timer
            _logger.exception("timed compaction failed")
            await self._extension_runtime.emit_event(
                CompactionEndEvent(
                    reason="threshold", aborted=True, will_retry=False, error_message=str(exc)
                )
            )
            return False
        await self._extension_runtime.emit_event(
            CompactionEndEvent(reason="threshold", will_retry=False, error_message=None)
        )
        for listener in tuple(self._idle_compaction_listeners):
            try:
                await listener()
            except Exception:  # noqa: BLE001 - one listener must not stop the rest
                _logger.exception("idle compaction listener failed")
        return True

    async def refresh_idle_cache(self, anchor: IdleCacheAnchor) -> Usage | None:
        """Resend the request that produced the anchor's reply, to read its cache.

        The request is the one the agent loop sent, so its prefix matches the
        cached entry; the provider stops reading at the usage. The usage is
        recorded in the session so the statistics count its cost.
        """
        last = self._last_cached_reply()
        refresh = _cache_refresher(self._harness.config.provider)
        if last is None or last[1] is not anchor.key or refresh is None:
            return None
        index, message = last
        usage = await refresh(
            model=self._harness.config.model,
            system=self._harness.config.system,
            messages=provider_context(list(self._harness.messages[:index])),
            tools=list(self._harness.config.tools),
            cache_ttl="1h",  # _last_cached_reply only returns replies written at 1h
        )
        if usage is None:
            return None
        current = self._last_cached_reply()
        if current is None or current[1] is not message:
            return usage  # the conversation moved on while it was sent
        await self.append_custom_entry(
            KEEPALIVE_NAMESPACE,
            {
                "provider": message.provider,
                "model": message.model,
                "usage": usage.model_dump(mode="json"),
            },
        )
        return usage

    def describe_idle_cache(self) -> str | None:
        """What the session will do with its prompt cache while it waits.

        None during a run, and where there is no cache to keep and neither
        switch is on.
        """
        if self._harness.is_running:
            return None
        plan = self._idle_cache.describe()
        if plan is None:
            if self.cache_keepalive_enabled or self.timed_compaction_enabled:
                return (
                    "Prompt cache: no 1-hour cache entry to keep, so nothing happens "
                    "while the session waits."
                )
            return None
        if self.cache_keepalive_enabled and self.idle_cache_policy().keepalive_count == 0:
            plan += (
                " No keepalives: the model has no keepalive_count or cacheWrite1h price"
                " in the catalog."
            )
        return plan

    def _pricing_for_response(
        self,
        provider_name: str,
        model: str,
        input_tokens: int,
    ) -> dict[str, float] | None:
        provider = _provider_config_for_name(self._config, provider_name)
        if (
            provider is None
            or provider.name != provider_name
            or not hasattr(provider, "model_metadata")
        ):
            return None
        metadata = provider.model_metadata.get(model)
        if metadata is None:
            return None
        for tier in metadata.cost_tiers:
            if tier.max_input_tokens is None or input_tokens <= tier.max_input_tokens:
                return dict(tier.cost)
        return dict(metadata.cost) if metadata.cost else None

    async def emit_pending_session_start(self, reason: SessionLifecycleReason = "startup") -> None:
        """Emit the `session_start` deferred by `load`, once per session.

        Hosts call this after installing their UI bridge so `session_start`
        handlers can use notifications and dialogs (Pi's ordering: the UI
        starts before extensions initialize). Idempotent; a no-op for
        sessions that adopted an already-started extension runtime. A child
        session's host passes ``"child"``.
        """
        if not self._session_start_pending:
            return
        await self._extension_runtime.emit_session_start(reason)
        self._commit_project_trust_resolution()
        self._session_start_pending = False

    def _commit_project_trust_resolution(self) -> None:
        """Publish staged trust only after the session becomes live."""
        if not self._project_trust_commit_pending:
            return
        coordinator = self._config.project_trust_coordinator
        resolution = self._project_trust_resolution
        if coordinator is not None and resolution is not None:
            coordinator.commit(self._project_trust_path, resolution)
        self._project_trust_commit_pending = False

    def queue_steering_message(
        self,
        content: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        exclude_from_context: bool = False,
    ) -> None:
        """Queue a steering user message (extension runtime seam)."""
        message: AgentMessage = (
            CustomMessage(
                custom_type=custom_type,
                content=content,
                details=details,
                exclude_from_context=exclude_from_context or None,
            )
            if custom_type is not None
            else UserMessage(content=content)
        )
        self._record_message_origin(message, delivery="steer", source="extension")
        self._harness.steer_message(message)

    def queue_follow_up_message(
        self,
        content: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        exclude_from_context: bool = False,
    ) -> None:
        """Queue a follow-up user message (extension runtime seam)."""
        message: AgentMessage = (
            CustomMessage(
                custom_type=custom_type,
                content=content,
                details=details,
                exclude_from_context=exclude_from_context or None,
            )
            if custom_type is not None
            else UserMessage(content=content)
        )
        self._record_message_origin(message, delivery="follow_up", source="extension")
        self._harness.follow_up_message(message)

    def append_custom_message(
        self,
        content: str,
        *,
        custom_type: str,
        details: dict[str, JSONValue] | None = None,
        exclude_from_context: bool = False,
    ) -> None:
        """Add an extension's message to the conversation now, starting no run.

        Pi's `sendMessage` with `triggerTurn: false` on an idle session. The
        message is in the conversation at once, and is saved in the background,
        in the order such messages were added; the next action that writes the
        session waits for that. It is shown with the events of the next
        prompt: at once when the `input` hook of that prompt added it, as for
        a command that the hook runs and answers itself.

        Raises `RuntimeError` while a run is going on: the run's own messages
        are being added then, and an extension queues for it instead.
        """
        if self._harness.is_running:
            raise RuntimeError("A message is added now only when no run is going on.")
        message = CustomMessage(
            custom_type=custom_type,
            content=content,
            details=details,
            exclude_from_context=exclude_from_context or None,
        )
        self._message_origins[id(message)] = (message, None, "extension")
        self._harness.append_message(message)
        self._invalidate_context_usage_cache()
        self._unsaved_appends.append(message)
        self._unshown_appends.append(message)
        if self._append_saver is None or self._append_saver.done():
            self._append_saver = asyncio.ensure_future(self._save_appends_in_background())

    async def _save_appends(self) -> None:
        """Save the messages `append_custom_message` added, oldest first.

        One at a time under a lock, so a background save and a flush before
        another write never save the same message twice. A message that fails
        stays first in line, and the next call tries it again.
        """
        async with self._append_save_lock:
            while self._unsaved_appends:
                await self._persist_message(self._unsaved_appends[0])
                self._unsaved_appends.pop(0)

    async def _save_appends_in_background(self) -> None:
        try:
            await self._save_appends()
        except Exception as exc:  # noqa: BLE001 - nothing awaits this task
            # Tried again before the next write of the session.
            self._log_persistence_failure(context=self._diagnostic_context(), exc=exc)

    def _take_unshown_appends(self) -> tuple[AgentMessage, ...]:
        messages = tuple(self._unshown_appends)
        self._unshown_appends.clear()
        return messages

    async def append_custom_entry(self, namespace: str, data: dict[str, JSONValue]) -> None:
        """Persist an extension-owned custom entry on the active branch path.

        The entry advances the append-only tree parent chain so it stays on the
        replayed root-to-leaf path (off-path custom entries would be invisible
        to `SessionState` after resume).
        """
        await self._idle_cache.wait_for_commit()
        entry = CustomEntry(parent_id=self._last_parent_id, namespace=namespace, data=data)
        await self._append_session_entry(entry)
        self._last_parent_id = entry.id
        await self._refresh_persisted_state(leaf_id=entry.id)

    def read_custom_entries(self, namespace: str) -> tuple[dict[str, JSONValue], ...]:
        """Return the data of the custom entries under `namespace`, oldest first.

        Those on the active branch path, as `SessionState` replays them: what
        `append_custom_entry` wrote in this session, and before it was resumed.
        """
        return tuple(
            entry.data for entry in self._state.custom_entries if entry.namespace == namespace
        )

    @property
    def session_id(self) -> str | None:
        """Return this session's manager id, if indexed."""
        return self._config.session_id

    @property
    def session_title(self) -> str | None:
        """Return this session's indexed human-friendly title, if named."""
        session_id = self._config.session_id
        if session_id is None or self._config.session_manager is None:
            return None
        cached = self._session_title_cache
        if cached is not None and cached[0] == session_id:
            return cached[1]
        record = self._config.session_manager.get_session(session_id, cwd=self.cwd)
        return self._remember_session_title(session_id, record)

    def _remember_session_title(
        self, session_id: str, record: CodingSessionRecord | None
    ) -> str | None:
        """Keep the title just read from the index and return it.

        An unnamed or missing session is not kept, so the next read sees a name
        written since, by this process or another one.
        """
        title = record.title if record is not None else None
        self._session_title_cache = (session_id, title) if title else None
        return title

    @property
    def session_name(self) -> str | None:
        """Return this session's indexed human-friendly name, if named."""
        return self.session_title

    @property
    def session_manager(self) -> SessionManager | None:
        """Return the session manager, if available."""
        return self._config.session_manager

    @property
    def is_running(self) -> bool:
        """Return whether this session currently has an active agent run."""
        return self._harness.is_running

    @property
    def can_queue_messages(self) -> bool:
        """Return whether the active run will deliver a message queued now.

        False with no active run, and also at the end of one: from its
        `agent_end` event on, and once it has been cancelled. A message queued
        then would wait for a later run instead.
        """
        return self._harness.delivers_queued_messages

    def _require_idle(self, operation: str) -> None:
        """Reject replacement-like operations until an active turn is drained."""
        if self._harness.is_running:
            raise RuntimeError(
                f"Cannot {operation} while {BRANDING.product_name} is working. "
                "Press Escape to interrupt and wait for it to finish."
            )

    @property
    def queued_message_count(self) -> int:
        """Return the number of queued steering and follow-up messages."""
        return self._harness.pending_message_count

    @property
    def queued_messages(self) -> QueuedMessages:
        """Return queued steering and follow-up messages."""
        return self._harness.queued_messages

    @property
    def queued_steering_messages(self) -> tuple[str, ...]:
        """Return queued steering message text for UI display."""
        return tuple(message_text(message) for message in self._harness.queued_messages.steering)

    @property
    def queued_follow_up_messages(self) -> tuple[str, ...]:
        """Return queued follow-up message text for UI display."""
        return tuple(message_text(message) for message in self._harness.queued_messages.follow_up)

    @property
    def last_diagnostic_log_path(self) -> Path | None:
        """Return the last diagnostic log path written by this session."""
        return self._last_diagnostic_log_path

    def set_project_trust_prompt(self, prompt: TrustPrompt) -> None:
        """Install the active frontend's trust prompt for reload/replacement."""
        self._config = replace(
            self._config,
            trust_interactive=True,
            trust_prompt=prompt,
        )

    def cancel(self) -> None:
        """Cancel the currently running agent turn, if any."""
        self._harness.cancel()

    async def start_child(self, spec: ChildSpec) -> ChildHandle:
        """Start a child session on `spec` (extension runtime seam)."""
        return await self._children.start(spec)

    async def resume_child(self, child_id: str, prompt: str) -> ChildHandle:
        """Continue child `child_id` from its session file (extension runtime seam)."""
        return await self._children.resume(child_id, prompt)

    def queue_update_event(self) -> QueueUpdateEvent:
        """Return the current queue state as a coding-session event."""
        event = QueueUpdateEvent(
            steering=self.queued_steering_messages,
            follow_up=self.queued_follow_up_messages,
        )
        self._announced_queue = (event.steering, event.follow_up)
        return event

    async def _queue_read_update(self, event: AgentEvent) -> QueueUpdateEvent | None:
        """A queue update when the run just took a queued message off the queue.

        Steers and follow-ups are announced when queued. The run takes them off just
        before their message starts; without this, a client would keep showing them as
        waiting until the run ends.
        """
        if not isinstance(event, MessageStartEvent) or isinstance(event.message, AssistantMessage):
            return None
        queued = (self.queued_steering_messages, self.queued_follow_up_messages)
        if queued == self._announced_queue:
            return None
        update = self.queue_update_event()
        await self._extension_runtime.emit_event(update)
        return update

    def clear_queued_messages(self) -> QueuedMessages:
        """Clear queued steering and follow-up messages."""
        cleared = self._harness.clear_queues()
        for message in (*cleared.steering, *cleared.follow_up):
            self._message_origins.pop(id(message), None)
        return cleared

    def pop_latest_follow_up_message(self) -> str | None:
        """Remove and return the most recently queued follow-up message."""
        message = self._harness.pop_latest_follow_up()
        if message is None:
            return None
        self._message_origins.pop(id(message), None)
        return message_text(message)

    def pop_latest_steering_message(self) -> str | None:
        """Remove and return the most recently queued steering message."""
        message = self._harness.pop_latest_steering()
        if message is None:
            return None
        self._message_origins.pop(id(message), None)
        return message_text(message)

    def _keep_follow_ups(self, event: AgentEvent) -> None:
        """Track the run's follow-up nudges: queue one after an unfinished turn,
        count those sent, and withdraw one the run ends without sending."""
        if isinstance(event, AgentStartEvent):
            self._tool_guards.reset()
            self._output_limit_nudges.reset()
            self._empty_retried = False
        elif isinstance(event, MessageEndEvent):
            self._output_limit_nudges.sent(event.message)
        elif isinstance(event, TurnEndEvent):
            self._follow_up_unfinished_turn(event)
        elif isinstance(event, AgentEndEvent):
            self._drop_undelivered_nudge()

    def _follow_up_unfinished_turn(self, event: TurnEndEvent) -> None:
        """Ask again when a reply was cut off, came back empty, or wrote its tool
        call as text."""
        message = event.message
        if not isinstance(message, AssistantMessage) or self._harness.cancel_requested:
            return
        if event.continuation == "end":
            # The run sends nothing more, so a nudge would wait for the next run.
            return
        if message.stop_reason != "length" or message.tool_calls:
            # Another queued message went first, and this reply settled the turn
            # a waiting nudge was about.
            self._drop_undelivered_nudge()
        nudge = self._output_limit_nudges.after_turn(message)
        if nudge is not None:
            self._record_message_origin(nudge, delivery="follow_up", source="extension")
            self._harness.follow_up_message(nudge)
        if is_empty_reply(message) and not self._empty_retried:
            # Once a run: a second empty reply ends it, as before.
            self._empty_retried = True
            nudge = UserMessage(content=EMPTY_REPLY_NUDGE)
            self._record_message_origin(nudge, delivery="follow_up", source="extension")
            self._harness.follow_up_message(nudge)
            self._reply_nudge = nudge
        elif self._tool_guards.wants_text_call_follow_up(message):
            nudge = UserMessage(content=TEXT_TOOL_CALL_NUDGE)
            self._record_message_origin(nudge, delivery="follow_up", source="extension")
            self._harness.follow_up_message(nudge)
            self._reply_nudge = nudge

    def _drop_undelivered_nudge(self) -> None:
        """Withdraw a follow-up the run ended without sending.

        A run can end on the turn that queued it, at its turn budget's report
        or on a cancel. Left queued, it would reach the next run and describe
        a reply that is no longer the last one.
        """
        if self._reply_nudge is not None:
            self._withdraw_follow_up(self._reply_nudge)
            self._reply_nudge = None
        if (nudge := self._output_limit_nudges.undelivered()) is not None:
            self._withdraw_follow_up(nudge)

    def _withdraw_follow_up(self, message: AgentMessage) -> None:
        if any(queued is message for queued in self._harness.queued_messages.follow_up):
            self._harness.discard_follow_up(message)
            self._message_origins.pop(id(message), None)

    def _record_model_profile(self, message: AssistantMessage) -> None:
        """Fold one finished response into the served model's stored profile.

        The profile is an estimate kept on the side: a failure to read or
        write it never reaches the turn.
        """
        try:
            key, paths = self._served_profile_key()
            updated = ModelProfileStore.at(paths).record_response(key, message)
        except Exception:
            return
        if updated is not None:
            self._model_profile_cache = updated

    def _served_profile_key(self) -> tuple[ProfileKey, TauPaths]:
        model = self._harness.config.model
        provider = self._active_provider_config()
        endpoint = provider_model_endpoint(provider, model) if provider is not None else ""
        paths = self._resource_paths.home_paths
        return ProfileKey(provider=self._provider_name, endpoint=endpoint, model=model), paths

    def _guard_requests(self) -> None:
        """Send the requests of the harness run about to start through a guard.

        The harness loop takes its provider once, when the run starts, so the
        guard is in place for that and taken out at the run's start event.
        """
        provider = self._harness.config.provider
        if isinstance(provider, RequestGuard):
            provider = provider.inner
        self._harness.config.provider = RequestGuard(
            provider,
            setting=lambda: self._reasoning_guard,
            level_chars=self._level_reasoning_chars,
            limits=self._served_model_limits,
        )

    def _unguard_requests(self) -> None:
        provider = self._harness.config.provider
        if isinstance(provider, RequestGuard):
            self._harness.config.provider = provider.inner

    def _level_reasoning_chars(self) -> int | None:
        """The thinking budget in characters from the session's thinking level,
        for a model whose thinking format sends the server no level or budget;
        else None."""
        provider = self._active_provider_config() or self._runtime_provider_config
        if provider is None or not provider_thinking_is_unbounded(provider, self.model):
            return None
        level = resolve_upstream_thinking_level(
            provider, model=self.model, thinking_level=self._thinking_level
        )
        return LEVEL_REASONING_CHARS.get(level) if level is not None else None

    def _served_model_limits(self) -> ServedModelLimits:
        """The served model's ratios and output cap, its profile read afresh:
        the cap is the profile's measured `max_output_tokens`, else the
        catalog's `max_tokens` for the model, else none."""
        profile = self._served_model_profile(refresh=True)
        cap = profile.max_output_tokens if profile is not None else None
        if cap is None:
            provider = self._active_provider_config() or self._runtime_provider_config
            metadata = getattr(provider, "model_metadata", {}).get(self.model)
            cap = metadata.max_tokens if metadata is not None else None
        return ServedModelLimits(
            thinking_chars_per_token=thinking_chars_per_token(profile),
            context_chars_per_token=context_chars_per_token(profile),
            max_output_tokens=cap,
        )

    def _served_model_profile(self, *, refresh: bool = False) -> ModelProfile | None:
        """The served model's stored profile, None when it cannot be read. Kept
        until the model changes, `refresh` or a response folds into it."""
        try:
            key, paths = self._served_profile_key()
            cached = self._model_profile_cache
            if not refresh and cached is not None and cached.key == key:
                return cached
            self._model_profile_cache = ModelProfileStore.at(paths).get(key)
        except Exception:
            return None
        return self._model_profile_cache

    def _context_chars_per_token(self) -> float:
        """Characters a token for this session's context estimates."""
        return context_chars_per_token(self._served_model_profile())

    async def _signals_after(self, event: AgentEvent) -> AsyncIterator[CodingSessionEvent]:
        """Yield the session's own events that one agent event gives rise to."""
        if (queue_read := await self._queue_read_update(event)) is not None:
            yield queue_read
        if isinstance(event, AgentStartEvent):
            # The run's loop holds the guard from here; later reads of the
            # provider (compaction, naming) get the bare one.
            self._unguard_requests()
        if isinstance(event, MessageEndEvent) and isinstance(event.message, AssistantMessage):
            self._record_model_profile(event.message)
            cache_miss = self._prompt_cache_misses.observe(event.message)
            if cache_miss is not None:
                await self._extension_runtime.emit_event(cache_miss)
                yield cache_miss
        if isinstance(event, TurnEndEvent) and self.run_continues_after(event):
            async for signal in self._compact_between_turns():
                yield signal

    def run_continues_after(self, event: TurnEndEvent) -> bool:
        """Whether the loop sends another request in this run after `event`'s
        turn: it says it continues, or it continues if a message is queued and
        one is, the session's own follow-up to a cut-off reply among them."""
        if self._harness.cancel_requested or event.continuation == "end":
            return False
        if event.continuation == "continue":
            return True
        return self._harness.has_queued_messages()

    async def _compact_between_turns(self) -> AsyncIterator[CodingSessionEvent]:
        """Compact over the threshold while the loop waits between two turns.

        A run with tool calls can go on unattended for hours; checking only
        when a prompt starts would let one run grow until the provider refuses
        it. Every message of the finished turn is persisted before its turn-end
        event reaches here, and the loop reads its message list afresh for the
        next request, so a compaction made now is what that request sends.
        """
        if not self._over_auto_compact_threshold():
            return
        start = CompactionStartEvent(reason="threshold")
        await self._extension_runtime.emit_event(start)
        yield start
        compacted = await self._try_auto_compact(
            context=self._diagnostic_context(), phase="auto_compact_between_turns"
        )
        end = CompactionEndEvent(
            reason="threshold",
            aborted=not compacted,
            will_retry=False,
            error_message=None if compacted else "Threshold compaction did not run",
        )
        await self._extension_runtime.emit_event(end)
        yield end

    def _record_message_origin(
        self, message: AgentMessage, *, delivery: MessageDelivery, source: MessageSource
    ) -> None:
        """Remember how a user-side message entered the run until it is persisted.

        The harness queues bare messages, so origin rides beside them keyed by
        object identity. The entry keeps the message alive, which keeps its
        id() from being reused while the record exists.
        """
        self._message_origins[id(message)] = (message, delivery, source)

    def set_model(self, model: str) -> None:
        """Switch the active model for future turns and make it the default."""
        provider = self._active_provider_config()
        selected_thinking = self._thinking_level
        if provider is not None:
            validate_provider_model(provider, model)
            selected_thinking = self._thinking_level_for_model_selection(provider, model=model)
        self._harness.config.model = model
        self._inference_provider = _configured_inference_provider(provider, model)
        self._inference_provider_mode = _configured_inference_provider_mode(provider, model)
        self._thinking_level = selected_thinking
        self._refresh_runtime_provider()
        self._sync_image_support()
        self._persist_default_model_choice()
        if self._config.session_id is not None and self._config.session_manager is not None:
            self._config.session_manager.touch_session(
                self._config.session_id,
                model=model,
                provider_name=self.provider_name,
                inference_provider=self._inference_provider,
                inference_provider_mode=self._inference_provider_mode,
                preserve_inference_provider=False,
            )

    async def apply_startup_model_override(self, model: str) -> None:
        """Activate and persist an explicit startup model before the next turn."""
        provider = self._active_provider_config()
        selected_thinking = self._thinking_level
        if provider is not None:
            validate_provider_model(provider, model)
            selected_thinking = self._thinking_level_for_model_selection(provider, model=model)
        if self.model == model:
            return

        self._harness.config.model = model
        self._inference_provider = _configured_inference_provider(provider, model)
        self._inference_provider_mode = _configured_inference_provider_mode(provider, model)
        self._thinking_level = selected_thinking
        self._refresh_runtime_provider()
        self._sync_image_support()
        entry = ModelChangeEntry(
            parent_id=self._last_parent_id,
            model=model,
            provider=self.provider_name,
        )
        await self._append_session_entry(entry)
        self._last_parent_id = entry.id
        await self._refresh_persisted_state(leaf_id=entry.id)

    async def select_provider_model(
        self, choice: ModelChoice, *, persist_default: bool = True
    ) -> ModelSelectionResult:
        """Switch provider/model with candidate-first durable publication.

        No active state changes until the candidate runtime exists and the
        provider-aware model entry is committed.
        """
        if self._harness.is_running:
            raise RuntimeError(
                f"{BRANDING.product_name} is still working. Press "
                "Escape to interrupt before switching models."
            )
        if choice.provider_name == self.provider_name and choice.model == self.model:
            if persist_default and (
                self._config.dynamic_provider is None
                or self._effective_stable_dynamic_scoped_provider(choice.provider_name)
            ):
                # Runtime provenance survives removal of a dynamic registry layer.
                # An explicit preference can change even when the runtime does not.
                self._persist_default_model_choice()
            return ModelSelectionResult(choice, changed=False)
        # Only a real change stops the idle timer: the cache belongs to the
        # model being left.
        await self._idle_cache.disarm()

        built = await self._build_model_provider(choice, thinking_level=None, observe_headers=True)
        candidate = built.provider
        selected_dynamic = built.dynamic
        selected_config = built.config
        selected_inference = built.inference_provider
        selected_inference_mode = built.inference_provider_mode
        selected_thinking = built.thinking_level
        selected_image_support = built.image_support
        try:
            entry = ModelChangeEntry(
                parent_id=self._last_parent_id,
                model=choice.model,
                provider=choice.provider_name,
            )
            await self._append_session_entry(entry)
        except BaseException:
            await candidate.aclose()
            raise

        # From this point the transcript is authoritative. Only synchronous
        # assignments happen before control returns to the frontend.
        old_provider = self._harness.config.provider
        self._owned_providers.append(candidate)
        self._harness.config.provider = candidate
        self._harness.config.model = choice.model
        self._provider_name = choice.provider_name
        self._inference_provider = selected_inference
        self._inference_provider_mode = selected_inference_mode
        self._runtime_provider_config = selected_config
        self._config = replace(
            self._config,
            provider=candidate,
            model=choice.model,
            provider_name=choice.provider_name,
            inference_provider=selected_inference,
            inference_provider_mode=selected_inference_mode,
            runtime_provider_config=selected_config,
            dynamic_provider=selected_dynamic,
        )
        self._thinking_level = selected_thinking
        self._image_support.supported = selected_image_support
        self._last_parent_id = entry.id
        self._invalidate_runtime_model_limits()
        self._invalidate_context_usage_cache()
        try:
            await self._refresh_persisted_state(leaf_id=entry.id)
        except Exception as exc:  # committed history wins over repairable index failure
            self._resource_diagnostics = (
                *self._resource_diagnostics,
                ResourceDiagnostic(
                    kind="session-index",
                    message=f"Committed model switch requires index repair: {type(exc).__name__}",
                    severity="warning",
                ),
            )
        if old_provider is not candidate:
            with suppress(Exception):
                await self._close_replaced_provider(old_provider)
        if persist_default and (
            selected_config is not None
            or self._effective_stable_dynamic_scoped_provider(choice.provider_name)
        ):
            self._persist_default_model_choice()
        return ModelSelectionResult(choice, changed=True)

    async def _build_model_provider(
        self,
        choice: ModelChoice,
        *,
        thinking_level: ThinkingLevel | None,
        observe_headers: bool,
        as_session_has_it: bool = False,
    ) -> _BuiltProvider:
        """Make a provider for `choice`, from the registry or the settings.

        `as_session_has_it`, for the session's committed model only, makes it
        with the session's provider config (which may hold a live-only Codex
        model) and its pinned route, rather than the configured ones.

        `thinking_level` is moved to one the model offers; `None` means the level
        a newly selected model starts at, its remembered one if it has one, else
        the session's moved to one it offers. `observe_headers`
        feeds Hugging Face's response headers to the session's route tracking.
        """
        effective = self._provider_registry.effective(choice.provider_name)
        if effective is not None and isinstance(effective.definition, DynamicProvider):
            dynamic = effective.definition
            dynamic_model = next((item for item in dynamic.models if item.id == choice.model), None)
            if dynamic_model is None:
                raise ProviderConfigError(
                    f"Model is not available for provider {choice.provider_name}: {choice.model}"
                )
            thinking_level = _dynamic_thinking_level(
                dynamic_model,
                current=self._thinking_level if thinking_level is None else thinking_level,
                remembered=(
                    self._remembered_dynamic_level(choice.provider_name, choice.model)
                    if thinking_level is None
                    else None
                ),
            )
            provider = await create_dynamic_model_provider(
                dynamic,
                model=choice.model,
                credential_store=self._credential_store,
                thinking_level=thinking_level,
            )
            return _BuiltProvider(
                provider=provider,
                thinking_level=thinking_level,
                dynamic=dynamic,
                image_support=(
                    "image" in dynamic_model.input_modalities
                    if dynamic_model.input_modalities is not None
                    else None
                ),
            )
        if self._provider_settings is None:
            raise ProviderConfigError(f"Provider is not available: {choice.provider_name}")
        own = as_session_has_it
        config = (
            self._active_provider_config() if own else None
        ) or self._provider_settings.get_provider(choice.provider_name)
        validate_provider_model(config, choice.model)
        if own:
            inference_provider = self._inference_provider
            inference_provider_mode = self._inference_provider_mode
        else:
            inference_provider = _configured_inference_provider(config, choice.model)
            inference_provider_mode = _configured_inference_provider_mode(config, choice.model)
        if thinking_level is None:
            thinking_level = self._thinking_level_for_model_selection(config, model=choice.model)
        else:
            thinking_level = _coerced_thinking_level(
                config, model=choice.model, current=thinking_level
            )
        provider = _create_runtime_provider(
            config,
            credential_store=self._credential_store,
            model=choice.model,
            thinking_level=thinking_level,
            inference_provider=outbound_huggingface_inference_provider(
                inference_provider, inference_provider_mode
            ),
            response_headers_observer=(
                self._observe_response_headers
                if observe_headers and config.name == "huggingface"
                else None
            ),
        )
        return _BuiltProvider(
            provider=provider,
            thinking_level=thinking_level,
            config=config,
            inference_provider=inference_provider,
            inference_provider_mode=inference_provider_mode,
            image_support=provider_model_supports_images(config, choice.model),
        )

    def set_inference_provider(self, route: str | None) -> str:
        """Select or reset the active Hugging Face session route."""
        if self.provider_name != "huggingface":
            raise ProviderConfigError(
                "Inference-provider routing requires the huggingface provider"
            )
        normalized = validate_huggingface_inference_provider(route) if route is not None else None
        mode: InferenceProviderMode = "fixed" if normalized is not None else "automatic"
        provider, provider_config = self._build_runtime_provider(
            inference_provider=normalized,
        )
        self._owned_providers.append(provider)
        if self._config.session_manager is not None and self._config.session_id is not None:
            self._config.session_manager.touch_session(
                self._config.session_id,
                model=self.model,
                provider_name=self.provider_name,
                inference_provider=normalized,
                inference_provider_mode=mode,
                preserve_inference_provider=False,
            )
        self._inference_provider = normalized
        self._inference_provider_mode = mode
        self._config = replace(
            self._config,
            inference_provider=normalized,
            inference_provider_mode=mode,
        )
        self._activate_runtime_provider(provider, provider_config)
        return normalized or "automatic"

    def set_model_choice(self, choice: ModelChoice) -> None:
        """Switch provider/model as one operation."""
        if choice.provider_name == self.provider_name:
            self.set_model(choice.model)
            return
        self._set_provider_model(choice.provider_name, choice.model)

    def is_scoped_model(self, choice: ModelChoice) -> bool:
        """Return whether a provider/model pair is in the scoped model list."""
        return choice in self.scoped_model_choices

    def describe_model_settings(
        self, choices: Sequence[ModelChoice]
    ) -> tuple[ModelSettingsInfo, ...]:
        """What the user has saved of each of `choices`, and what they may save."""
        available = frozenset(self.available_model_choices)
        scoped = frozenset(self.scoped_model_choices)
        durable_settings = self._durable_settings_for_write()
        described: list[ModelSettingsInfo] = []
        for choice in choices:
            try:
                saved = (
                    durable_settings.get_provider(choice.provider_name)
                    if durable_settings is not None
                    else None
                )
            except ProviderConfigError:
                saved = None
            thinking_default = saved.thinking_defaults.get(choice.model) if saved else None
            if durable_settings is not None and saved is None:
                remembered = durable_settings.dynamic_thinking_defaults
                thinking_default = remembered.get(choice.provider_name, {}).get(choice.model)
            described.append(
                ModelSettingsInfo(
                    can_star=_succeeds(
                        self._scoped_toggle, choice, available=available, scoped=scoped
                    ),
                    can_set_thinking_default=_succeeds(self._thinking_default_writer, choice),
                    thinking_default=thinking_default,
                )
            )
        return tuple(described)

    def _durable_settings_for_write(self) -> ProviderSettings | None:
        return cast(
            "ProviderSettings | None",
            getattr(self, "_durable_provider_settings", self._provider_settings),
        )

    def _scoped_toggle(
        self,
        choice: ModelChoice,
        *,
        available: frozenset[ModelChoice] | None = None,
        scoped: frozenset[ModelChoice] | None = None,
    ) -> Callable[..., ProviderSettings]:
        """The writer that would toggle `choice`; raises when it cannot be starred.

        `available` and `scoped`, when given, stand for the session's
        available and scoped model choices, so a caller asking of many
        models works them out once.
        """
        if self._provider_settings is None:
            raise ProviderConfigError("Provider settings are not available for this session")
        if not self._saves_provider_settings():
            raise ProviderConfigError("This session does not save provider settings")
        if available is None:
            available = frozenset(self.available_model_choices)
        existing = choice in (scoped if scoped is not None else self.scoped_model_choices)
        durable_settings = self._durable_settings_for_write()
        effective = self._provider_registry.effective(choice.provider_name)
        if effective is not None and isinstance(effective.definition, DynamicProvider):
            if not (
                self._effective_stable_dynamic_scoped_provider(choice.provider_name)
                or (existing and self._stable_dynamic_scoped_provider(choice.provider_name))
            ):
                raise ProviderConfigError(
                    "Only effective trusted built-in dynamic providers support scoped references"
                )
            if choice not in available and not existing:
                raise ProviderConfigError(
                    f"Model is unavailable: {choice.provider_name}:{choice.model}"
                )
            return toggle_saved_stable_scoped_model
        if choice not in available:
            raise ProviderConfigError(
                f"Model is not available: {choice.provider_name}:{choice.model}"
            )
        durable_provider = (
            durable_settings.get_provider(choice.provider_name)
            if durable_settings is not None
            else None
        )
        return (
            toggle_saved_scoped_model
            if durable_provider is not None and choice.model in durable_provider.models
            else toggle_saved_stable_scoped_model
        )

    def _thinking_default_writer(self, choice: ModelChoice) -> Callable[..., ProviderSettings]:
        """What saves `choice`'s default thinking level for `set_thinking_default`.

        Raises when nothing does: the session saves no provider settings, an
        extension registered the provider, or the provider does not list the
        model or gives it no thinking levels.
        """
        if self._provider_settings is None:
            raise ProviderConfigError("Provider settings are not available for this session")
        if not self._saves_provider_settings():
            raise ProviderConfigError("This session does not save provider settings")
        effective = self._provider_registry.effective(choice.provider_name)
        if effective is not None and isinstance(effective.definition, DynamicProvider):
            if not self._effective_stable_dynamic_scoped_provider(choice.provider_name):
                raise ProviderConfigError(
                    f"Dynamic provider {choice.provider_name} has no saved thinking defaults"
                )
            models = {item.id: item for item in effective.definition.models}
            if choice.model not in models or not models[choice.model].thinking_levels:
                raise ProviderConfigError(
                    f"{choice.provider_name}:{choice.model} has no thinking levels"
                )
            return save_dynamic_thinking_level
        durable_settings = self._durable_settings_for_write()
        if durable_settings is None:
            raise ProviderConfigError("Provider settings are not available for this session")
        provider = durable_settings.get_provider(choice.provider_name)
        if choice.model not in provider.models:
            raise ProviderConfigError(
                f"Model is not saved in the provider settings: "
                f"{choice.provider_name}:{choice.model}"
            )
        if not provider_thinking_levels(provider, model=choice.model):
            raise ProviderConfigError(
                f"{choice.provider_name}:{choice.model} has no thinking levels"
            )
        return save_provider_thinking_level

    def set_thinking_default(self, choice: ModelChoice, level: ThinkingLevel | None) -> None:
        """Save `choice`'s default thinking level without making it active; None clears it.

        Refused where `_thinking_default_writer` finds nowhere to save it,
        and for a level the model does not offer.
        """
        save = self._thinking_default_writer(choice)
        if save is save_dynamic_thinking_level and level is not None:
            effective = self._provider_registry.effective(choice.provider_name)
            assert effective is not None and isinstance(effective.definition, DynamicProvider)
            levels = next(
                item.thinking_levels
                for item in effective.definition.models
                if item.id == choice.model
            )
            if level not in (levels or ()):
                raise ProviderConfigError(
                    f'Thinking mode "{level}" is not available for '
                    f"{choice.provider_name}:{choice.model}"
                )
        durable_settings = self._durable_settings_for_write()
        updated_settings = save(
            provider_name=choice.provider_name,
            model=choice.model,
            thinking_level=level,
            paths=self._resource_paths.home_paths,
            fallback_settings=durable_settings,
        )
        if hasattr(self, "_durable_provider_settings"):
            self._durable_provider_settings = updated_settings
            self._apply_runtime_model_catalogs()
        else:  # narrowly supports lightweight host/test session doubles
            self._provider_settings = updated_settings

    def toggle_scoped_model(self, choice: ModelChoice) -> tuple[ModelChoice, ...]:
        """Add or remove a model from the persisted scoped model list."""
        toggle = self._scoped_toggle(choice)
        durable_settings = getattr(self, "_durable_provider_settings", self._provider_settings)
        updated_settings = toggle(
            provider_name=choice.provider_name,
            model=choice.model,
            paths=self._resource_paths.home_paths,
            fallback_settings=durable_settings,
        )
        if hasattr(self, "_durable_provider_settings"):
            self._durable_provider_settings = updated_settings
            self._apply_runtime_model_catalogs()
        else:  # narrowly supports lightweight host/test session doubles
            self._provider_settings = updated_settings
        self._sync_thinking_level_to_active_model()
        return self.scoped_model_choices

    @property
    def has_pending_selection(self) -> bool:
        """Whether a TUI selection has not yet been committed to history."""
        return self._preview_model is not None or self._preview_thinking is not None

    def preview_model_choice(self, choice: ModelChoice) -> None:
        """Select a model for the next turn without constructing or persisting a provider."""
        if self._harness.is_running:
            raise RuntimeError(f"Cannot switch models while {BRANDING.product_name} is working")
        if choice not in self.available_model_choices:
            raise ProviderConfigError(
                f"Model is not available: {choice.provider_name}:{choice.model}"
            )
        previous_choice = ModelChoice(self.provider_name, self.model)
        keep_explicit = (
            self._preview_thinking_explicit
            and self._preview_thinking_choice == choice
            and choice == previous_choice
        )
        if not keep_explicit:
            # A thinking choice belongs to the model that was selected when the
            # user made it. Moving to another model restores that model's own
            # preference instead of carrying the pending choice across pairs.
            self._preview_thinking = None
            self._preview_thinking_explicit = False
            self._preview_thinking_choice = None
        self._preview_model = choice
        levels = self.available_thinking_levels
        if not levels:
            self._preview_thinking = "off"
            self._preview_thinking_explicit = False
            self._preview_thinking_choice = choice
        elif not keep_explicit and (dynamic_model := self._active_dynamic_model) is not None:
            selected = _dynamic_thinking_level(
                dynamic_model,
                current=self._thinking_level,
                remembered=self._remembered_dynamic_level(choice.provider_name, choice.model),
            )
            if selected != self._thinking_level:
                self._preview_thinking = selected
                self._preview_thinking_choice = choice
        elif not keep_explicit:
            provider = self._selected_provider_config()
            preferred = (
                provider.thinking_defaults.get(choice.model)
                if provider is not None and self._config.thinking_level_override is None
                else None
            )
            selected = (
                preferred
                if preferred in levels
                else (
                    _coerced_thinking_level(
                        provider,
                        model=choice.model,
                        current=self._thinking_level,
                    )
                    if provider is not None
                    else self._thinking_level
                )
            )
            if selected not in levels:
                # The first concrete level, as at startup: `default` is opted into.
                selected = next(
                    (level for level in levels if level != UPSTREAM_THINKING_LEVEL), levels[0]
                )
            if selected != self._thinking_level:
                self._preview_thinking = selected
                self._preview_thinking_choice = choice
        self._invalidate_runtime_model_limits()

    def preview_thinking_level(self, level: str) -> str:
        """Select a thinking level for the next turn without touching durable settings."""
        normalized = normalize_thinking_level(level)
        levels = self.available_thinking_levels
        if not levels:
            raise ValueError(_unavailable_thinking_message(self))
        if normalized not in levels:
            raise ValueError(
                f"Thinking mode {normalized} is not available. Available: {', '.join(levels)}"
            )
        self._preview_thinking = normalized
        self._preview_thinking_explicit = True
        self._preview_thinking_choice = ModelChoice(self.provider_name, self.model)
        return f"Thinking mode: {normalized}"

    def preview_cycle_thinking_level(self) -> str:
        return self.preview_thinking_level(
            next_thinking_level(self.thinking_level, available=self.available_thinking_levels)
        )

    def preview_cycle_scoped_model(self, *, reverse: bool = False) -> ModelChoice:
        """Cycle through available scoped choices without changing durable state."""
        available = set(self.available_model_choices)
        scoped = tuple(choice for choice in self.scoped_model_choices if choice in available)
        if not scoped:
            raise ProviderConfigError("No starred models.")
        current = ModelChoice(self.provider_name, self.model)
        try:
            index = scoped.index(current)
        except ValueError:
            index = 0 if reverse else -1
        choice = scoped[(index + (-1 if reverse else 1)) % len(scoped)]
        self.preview_model_choice(choice)
        return choice

    async def _commit_preview(self) -> None:
        """Commit the final pending selection before the next accepted user turn."""
        choice, thinking = self._preview_model, self._preview_thinking
        thinking_explicit = self._preview_thinking_explicit
        thinking_choice = self._preview_thinking_choice
        target_choice = choice or ModelChoice(self._provider_name, self._harness.config.model)
        if thinking_choice != target_choice:
            thinking = None
            thinking_explicit = False
        if choice is None and thinking is None:
            self._preview_thinking = None
            self._preview_thinking_explicit = False
            self._preview_thinking_choice = None
            return
        self._preview_model = None
        self._preview_thinking = None
        self._preview_thinking_explicit = False
        self._preview_thinking_choice = None
        try:
            if choice is not None:
                # A committed interactive selection is an explicit user choice,
                # so it also becomes the durable default provider model.
                await self.select_provider_model(choice, persist_default=True)
            if thinking is not None:
                if thinking == "off" and not self.available_thinking_levels:
                    # A non-reasoning model has no effort control to rebuild.
                    self._thinking_level = "off"
                if thinking != self._thinking_level and self.available_thinking_levels:
                    await self.set_thinking_level(thinking, persist_preference=False)
                elif thinking == self._thinking_level and thinking != self._state.thinking_level:
                    # A model switch can clamp thinking before set_thinking_level
                    # runs. Record that effective change on the same branch.
                    entry = ThinkingLevelChangeEntry(
                        parent_id=self._last_parent_id, thinking_level=thinking
                    )
                    await self._append_session_entry(entry)
                    self._last_parent_id = entry.id
                    await self._refresh_persisted_state(leaf_id=entry.id)
                    await self._extension_runtime.emit_event(
                        ThinkingLevelChangedEvent(level=thinking)
                    )
                if thinking_explicit:
                    self._persist_thinking_level_choice()
        except Exception:
            self._preview_model = choice
            self._preview_thinking = thinking
            self._preview_thinking_explicit = thinking_explicit
            self._preview_thinking_choice = thinking_choice
            raise

    def cycle_scoped_model(self, *, reverse: bool = False) -> ModelChoice:
        """Switch to the next currently available configured scoped model."""
        available = set(self.available_model_choices)
        scoped = tuple(choice for choice in self.scoped_model_choices if choice in available)
        if not scoped:
            raise ProviderConfigError("No starred models.")
        current = ModelChoice(provider_name=self.provider_name, model=self.model)
        try:
            current_index = scoped.index(current)
        except ValueError:
            current_index = -1 if not reverse else 0
        delta = -1 if reverse else 1
        choice = scoped[(current_index + delta) % len(scoped)]
        self.set_model_choice(choice)
        return choice

    def set_provider(self, provider_name: str, *, persist_default: bool = True) -> None:
        """Switch the active provider and reset to that provider's default model."""
        if self._provider_settings is None:
            raise ProviderConfigError("Provider settings are not available for this session")
        provider_config = self._provider_settings.get_provider(provider_name)
        self._set_provider_model(
            provider_name,
            provider_config.default_model,
            persist_default=persist_default,
        )

    def _set_provider_model(
        self,
        provider_name: str,
        model: str,
        *,
        persist_default: bool = True,
    ) -> None:
        """Switch active provider/model without constructing an intermediate provider."""
        if self._provider_settings is None:
            raise ProviderConfigError("Provider settings are not available for this session")

        provider_config = self._provider_settings.get_provider(provider_name)
        if model not in provider_config.models:
            raise ProviderConfigError(f"Model is not configured: {provider_name}:{model}")
        thinking_level = self._thinking_level_for_model_selection(
            provider_config,
            model=model,
        )
        try:
            provider = _create_runtime_provider(
                provider_config,
                credential_store=self._credential_store,
                model=model,
                thinking_level=thinking_level,
                inference_provider=_configured_inference_provider(provider_config, model),
                response_headers_observer=(
                    self._observe_response_headers
                    if provider_config.name == "huggingface"
                    else None
                ),
            )
        except RuntimeError as exc:
            raise ProviderConfigError(str(exc)) from exc
        self._owned_providers.append(provider)
        self._harness.config.provider = provider
        self._provider_name = provider_config.name
        self._inference_provider = _configured_inference_provider(provider_config, model)
        self._inference_provider_mode = _configured_inference_provider_mode(provider_config, model)
        self._runtime_provider_config = provider_config
        self._invalidate_runtime_model_limits()
        self._harness.config.model = model
        self._thinking_level = thinking_level
        self._sync_image_support()
        if persist_default:
            self._persist_default_model_choice()
        if self._config.session_id is not None and self._config.session_manager is not None:
            self._config.session_manager.touch_session(
                self._config.session_id,
                model=model,
                provider_name=self.provider_name,
                inference_provider=self._inference_provider,
                inference_provider_mode=self._inference_provider_mode,
                preserve_inference_provider=False,
            )

    async def set_thinking_level(self, level: str, *, persist_preference: bool = True) -> str:
        """Persist and activate a thinking mode for future turns."""
        normalized = normalize_thinking_level(level)
        available = self.available_thinking_levels
        if not available:
            raise ValueError(_unavailable_thinking_message(self))
        if normalized not in available:
            modes = ", ".join(available)
            raise ValueError(
                f"Thinking mode {normalized} is not available for "
                f"{self._provider_name}:{self.model}. Available modes: {modes}"
            )
        if normalized == self._thinking_level:
            return f"Thinking mode: {normalized}"
        # The next request is sent with other thinking settings: the cached
        # prefix no longer matches it, so keeping it warm buys nothing.
        await self._idle_cache.disarm()

        previous = self._thinking_level
        self._thinking_level = normalized
        try:
            self._refresh_runtime_provider()
        except ProviderConfigError:
            self._thinking_level = previous
            raise

        entry = ThinkingLevelChangeEntry(
            parent_id=self._last_parent_id,
            thinking_level=normalized,
        )
        await self._append_session_entry(entry)
        self._last_parent_id = entry.id

        if persist_preference:
            self._persist_thinking_level_choice()
        await self._refresh_persisted_state(leaf_id=entry.id)
        await self._extension_runtime.emit_event(ThinkingLevelChangedEvent(level=normalized))
        return f"Thinking mode: {normalized}"

    async def cycle_thinking_level(self) -> str:
        """Cycle to the next supported thinking mode and persist it."""
        return await self.set_thinking_level(
            next_thinking_level(
                self._thinking_level,
                available=self.available_thinking_levels,
            )
        )

    def _selected_provider_config(self) -> ProviderConfig | None:
        """Resolve displayed capabilities without changing the committed runtime."""
        if self._preview_model is None:
            return self._active_provider_config()
        if self._provider_settings is None:
            return None
        try:
            return self._provider_settings.get_provider(self.provider_name)
        except ProviderConfigError:
            return None

    def _active_provider_config(self) -> ProviderConfig | None:
        if self._provider_settings is None:
            return None
        try:
            provider = self._provider_settings.get_provider(self._provider_name)
        except ProviderConfigError:
            return None
        runtime = self._runtime_provider_config
        if (
            isinstance(provider, OpenAICodexProviderConfig)
            and self._harness.config.model not in provider.models
            and runtime is not None
            and runtime.name == provider.name
            and self._harness.config.model in runtime.models
        ):
            # Picker visibility must not invalidate an already selected runtime.
            return runtime
        return provider

    def _apply_thinking_level_override(self) -> None:
        """Apply the one-shot startup thinking override to the loaded session.

        Runs once during :meth:`load`, after session state is replayed and
        before the level is synced to the active model, so the override wins
        over both remembered defaults and the resumed transcript state. The
        override is validated strictly against either the active dynamic model
        or the durable provider configuration when its capabilities are known.
        """
        override = self._config.thinking_level_override
        if override is None:
            return
        dynamic = self._active_dynamic_provider
        if dynamic is not None:
            model = self._active_dynamic_model
            levels = model.thinking_levels if model is not None else None
            if override == UPSTREAM_THINKING_LEVEL and override not in (levels or ()):
                # An extension model that does not list `default` keeps the level
                # it starts at, the nearest thing to the provider deciding.
                return
            if not levels:
                raise ProviderConfigError(
                    f"Thinking modes are unavailable for {dynamic.id}:{self.model}"
                )
            if override not in levels:
                allowed = ", ".join(levels)
                raise ProviderConfigError(
                    f'Thinking mode "{override}" is not available for '
                    f"{dynamic.id}:{self.model}. Available modes: {allowed}"
                )
            self._thinking_level = override
            return
        provider = self._active_provider_config()
        if provider is None:
            self._thinking_level = override
            return
        resolved = resolve_startup_thinking_level(provider, self.model, cli_override=override)
        if resolved is not None:
            self._thinking_level = resolved

    def _thinking_level_for_model_selection(
        self,
        provider: ProviderConfig,
        *,
        model: str,
    ) -> ThinkingLevel:
        """Resolve thinking before constructing a newly selected model runtime."""
        levels = provider_thinking_levels(provider, model=model)
        override = self._config.thinking_level_override
        if override is not None:
            resolved = resolve_startup_thinking_level(provider, model, cli_override=override)
            if resolved is not None:
                return resolved
            # `default` on a model with no levels: move it as any switch does.
            return _coerced_thinking_level(provider, model=model, current=override)
        remembered = provider.thinking_defaults.get(model)
        if remembered in levels:
            return remembered
        return _coerced_thinking_level(
            provider,
            model=model,
            current=self._thinking_level,
        )

    def _remembered_dynamic_level(self, provider_name: str, model: str) -> ThinkingLevel | None:
        """The level saved for a dynamic provider's model; a startup override beats it."""
        if self._provider_settings is None or self._config.thinking_level_override is not None:
            return None
        levels = self._provider_settings.dynamic_thinking_defaults.get(provider_name, {})
        return levels.get(model)

    def _committed_dynamic_model(self) -> tuple[DynamicProvider, ProviderModel] | None:
        """The running model's dynamic definition, whatever the picker previews."""
        effective = self._provider_registry.effective(self._provider_name)
        if effective is None or not isinstance(effective.definition, DynamicProvider):
            return None
        dynamic = effective.definition
        model_id = self._harness.config.model
        model = next((item for item in dynamic.models if item.id == model_id), None)
        return None if model is None else (dynamic, model)

    def _sync_thinking_level_to_active_model(self) -> None:
        committed = self._committed_dynamic_model()
        if committed is not None:
            _dynamic, dynamic_model = committed
            if self._thinking_level not in (dynamic_model.thinking_levels or ()):
                self._thinking_level = _dynamic_thinking_level(
                    dynamic_model,
                    current=self._thinking_level,
                    remembered=self._remembered_dynamic_level(
                        self._provider_name, dynamic_model.id
                    ),
                )
            return
        provider = self._active_provider_config()
        if provider is None:
            return
        committed_model = self._harness.config.model
        self._thinking_level = _coerced_thinking_level(
            provider,
            model=committed_model,
            current=self._thinking_level,
            preferred=provider.thinking_defaults.get(committed_model),
        )

    def _sync_image_support(self) -> None:
        committed = self._committed_dynamic_model()
        if committed is not None:
            inputs = committed[1].input_modalities
            self._image_support.supported = None if inputs is None else "image" in inputs
            return
        provider = self._active_provider_config() or self._runtime_provider_config
        self._image_support.supported = (
            provider_model_supports_images(provider, self._harness.config.model)
            if provider is not None
            else None
        )

    def _saves_provider_settings(self) -> bool:
        """Whether choices are saved: `CodingSessionConfig.persist_provider_settings`."""
        config: CodingSessionConfig | None = getattr(self, "_config", None)  # doubles have none
        return config is None or config.persist_provider_settings

    def _persist_default_model_choice(self) -> None:
        if self._durable_provider_settings is None or not self._saves_provider_settings():
            return
        if self._effective_stable_dynamic_scoped_provider(self.provider_name):
            self._durable_provider_settings = save_default_dynamic_model(
                provider_name=self.provider_name,
                model=self.model,
                paths=self._resource_paths.home_paths,
                fallback_settings=self._durable_provider_settings,
            )
            self._apply_runtime_model_catalogs()
            return
        durable_provider = self._durable_provider_settings.get_provider(self.provider_name)
        if self.model not in durable_provider.models and not isinstance(
            durable_provider, OpenAICodexProviderConfig
        ):
            return
        self._durable_provider_settings = save_default_provider_model(
            provider_name=self.provider_name,
            model=self.model,
            paths=self._resource_paths.home_paths,
            fallback_settings=self._durable_provider_settings,
            runtime_provider=self._active_provider_config(),
        )
        self._apply_runtime_model_catalogs()
        self._sync_thinking_level_to_active_model()

    def _persist_thinking_level_choice(self) -> None:
        if self._provider_settings is None or not self._saves_provider_settings():
            return
        if self._effective_stable_dynamic_scoped_provider(self.provider_name):
            if self._thinking_level in self.available_thinking_levels:
                self._durable_provider_settings = save_dynamic_thinking_level(
                    provider_name=self.provider_name,
                    model=self.model,
                    thinking_level=self._thinking_level,
                    paths=self._resource_paths.home_paths,
                    fallback_settings=self._durable_provider_settings,
                )
                self._apply_runtime_model_catalogs()
            return
        provider = self._active_provider_config()
        if provider is None or self._thinking_level not in provider_thinking_levels(
            provider,
            model=self.model,
        ):
            return
        try:
            self._durable_provider_settings = save_provider_thinking_level(
                provider_name=self.provider_name,
                model=self.model,
                thinking_level=self._thinking_level,
                paths=self._resource_paths.home_paths,
                fallback_settings=self._durable_provider_settings,
            )
            self._apply_runtime_model_catalogs()
        except ProviderConfigError:
            return

    def _observe_response_headers(self, headers: Mapping[str, str]) -> None:
        if self.provider_name != "huggingface" or self._inference_provider_mode != "automatic":
            return
        route = next(
            (value for key, value in headers.items() if key.casefold() == "x-inference-provider"),
            None,
        )
        if route is None:
            return
        try:
            route = validate_huggingface_inference_provider(route)
        except ProviderConfigError:
            return
        if route == self._inference_provider:
            return
        if self._config.session_manager is not None and self._config.session_id is not None:
            self._config.session_manager.touch_session(
                self._config.session_id,
                model=self.model,
                provider_name=self.provider_name,
                inference_provider=route,
                inference_provider_mode="automatic",
                preserve_inference_provider=False,
            )
        # Automatic observations are diagnostic state only. The active runtime
        # remains unsuffixed so Hugging Face chooses a provider on every request.
        self._inference_provider = route
        self._config = replace(
            self._config,
            inference_provider=route,
            inference_provider_mode="automatic",
        )

    def will_auto_retry(self, message: AssistantMessage) -> bool:
        """Return whether session orchestration will retry this assistant error."""
        return is_context_overflow_error(message) or self._should_auto_failover_huggingface_route(
            message
        )

    def _should_auto_failover_huggingface_route(
        self,
        message: AssistantMessage,
    ) -> bool:
        return (
            self.provider_name == "huggingface"
            and self._inference_provider_mode == "automatic"
            and outbound_huggingface_inference_provider(
                self._inference_provider,
                self._inference_provider_mode,
            )
            is not None
            and is_retryable_huggingface_route_error(message)
        )

    def _reset_automatic_inference_provider_for_failover(self) -> str:
        failed_route = self._inference_provider
        if failed_route is None:
            raise ProviderConfigError("Hugging Face failover requires a pinned route")
        provider, provider_config = self._build_runtime_provider(inference_provider=None)
        self._owned_providers.append(provider)
        if self._config.session_manager is not None and self._config.session_id is not None:
            self._config.session_manager.touch_session(
                self._config.session_id,
                model=self.model,
                provider_name=self.provider_name,
                inference_provider=None,
                inference_provider_mode="automatic",
                preserve_inference_provider=False,
            )
        self._inference_provider = None
        self._config = replace(
            self._config,
            inference_provider=None,
            inference_provider_mode="automatic",
        )
        self._activate_runtime_provider(provider, provider_config)
        return failed_route

    async def _run_huggingface_route_failover(
        self,
        *,
        context: AgentCallDiagnosticContext,
    ) -> AsyncIterator[CodingSessionEvent]:
        """Retry the interrupted run once through unsuffixed Hugging Face routing."""
        failed_route = self._reset_automatic_inference_provider_for_failover()
        retry_start = AutoRetryStartEvent(
            attempt=1,
            max_attempts=1,
            delay_ms=0,
            error_message=f"Hugging Face route {failed_route} failed; rerouting automatically",
        )
        await self._extension_runtime.emit_event(retry_start)
        yield retry_start

        self._guard_requests()
        retry_events = self._harness.continue_()
        self._invalidate_context_usage_cache()
        final_error: str | None = None
        try:
            async for retry_event in retry_events:
                if isinstance(retry_event, ToolExecutionEndEvent):
                    self._invalidate_context_usage_cache()
                if (
                    isinstance(retry_event, MessageEndEvent)
                    and isinstance(retry_event.message, AssistantMessage)
                    and retry_event.message.stop_reason in {"error", "aborted"}
                ):
                    final_error = retry_event.message.error_message or "Provider request aborted"
                    if retry_event.message.stop_reason == "error":
                        self._last_diagnostic_log_path = (
                            self._diagnostic_logger.log_assistant_error(
                                context=context,
                                phase="agent_loop_route_failover",
                                message=retry_event.message,
                            )
                        )
                if isinstance(retry_event, AgentEndEvent):
                    yield SessionAgentEndEvent(
                        messages=retry_event.messages,
                        will_retry=False,
                    )
                else:
                    yield retry_event
                async for signal in self._signals_after(retry_event):
                    yield signal
        finally:
            self._unguard_requests()
            aclose = getattr(retry_events, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()

        failover_succeeded = final_error is None
        self._last_diagnostic_log_path = self._diagnostic_logger.log_huggingface_route_failover(
            context=context,
            failed_route=failed_route,
            replacement_route=self._inference_provider,
            success=failover_succeeded,
            error_message=final_error,
        )
        retry_end = AutoRetryEndEvent(
            success=failover_succeeded,
            attempt=1,
            final_error=final_error,
        )
        await self._extension_runtime.emit_event(retry_end)
        yield retry_end

    def _build_runtime_provider(
        self,
        *,
        inference_provider: str | None,
    ) -> tuple[ClosableModelProvider, ProviderConfig]:
        if self._runtime_provider_config is None:
            raise ProviderConfigError("Runtime provider configuration is unavailable")
        provider_config = self._active_provider_config() or self._runtime_provider_config
        committed_model = self._harness.config.model
        validate_provider_model(provider_config, committed_model)
        try:
            provider = _create_runtime_provider(
                provider_config,
                credential_store=self._credential_store,
                model=committed_model,
                thinking_level=self._thinking_level,
                inference_provider=inference_provider,
                response_headers_observer=(
                    self._observe_response_headers
                    if provider_config.name == "huggingface"
                    else None
                ),
            )
        except RuntimeError as exc:
            raise ProviderConfigError(str(exc)) from exc
        return provider, provider_config

    def _activate_runtime_provider(
        self,
        provider: ClosableModelProvider,
        provider_config: ProviderConfig,
    ) -> None:
        self._harness.config.provider = provider
        self._runtime_provider_config = provider_config
        self._invalidate_runtime_model_limits()

    def _refresh_runtime_provider(self) -> None:
        if self._runtime_provider_config is None:
            committed = self._committed_dynamic_model()
            if committed is not None:
                dynamic, dynamic_model = committed
                update_dynamic_model_runtime(
                    self._harness.config.provider,
                    dynamic,
                    model=dynamic_model.id,
                    thinking_level=self._thinking_level,
                )
            return
        provider, provider_config = self._build_runtime_provider(
            inference_provider=outbound_huggingface_inference_provider(
                self._inference_provider,
                self._inference_provider_mode,
            ),
        )
        self._owned_providers.append(provider)
        self._activate_runtime_provider(provider, provider_config)

    def _learn_stated_context_window(self, message: AssistantMessage) -> None:
        """Keep the window an overflow error states, when it is below the one in use.

        A server that does not report its window still states it when it
        refuses a request, as llama.cpp does. Without this, compaction would
        go on aiming at a window the server does not have.
        """
        stated = stated_context_window(message)
        if stated is not None and stated < self.context_window_tokens:
            self._stated_context_windows[(self.provider_name, self.model)] = stated
            self._invalidate_context_usage_cache()

    def _invalidate_runtime_model_limits(self) -> None:
        self._runtime_model_limits = None
        self._runtime_model_limits_key = None
        self._model_limits_discovery_error = None

    def _served_window_provider(self) -> OpenAICompatibleProviderConfig | None:
        """The active provider, when its server is asked for windows.

        Only a provider the built-in catalog does not define: a local or
        custom server, whose window is whatever it was started with.
        """
        provider = self._selected_provider_config()
        if not isinstance(provider, OpenAICompatibleProviderConfig):
            return None
        if environ.get("TAU_OFFLINE") is not None:
            return None
        if provider.name in {entry.name for entry in builtin_catalog()}:
            return None
        return provider

    async def _learn_served_window_after_answer(self) -> None:
        """Ask a custom provider's server for a window the catalog does not have.

        Asked once per model, after its first successful answer: by then the
        server has loaded the model, and a llama-swap host reports a window
        only for a model it has loaded. A window it reports is used for the
        rest of the session and saved to the user catalog, so the next session
        has it from the start. Nothing here may fail the turn.
        """
        key = (self.provider_name, self.model)
        if key in self._served_windows_asked:
            return
        self._served_windows_asked.add(key)
        if self._learning_dynamic_provider() is not None:
            await self._learn_dynamic_model()
            return
        provider = self._served_window_provider()
        if provider is None or self._declared_context_window() is not None:
            return
        try:
            window = await served_context_window(
                provider, self.model, credential_store=self._credential_store
            )
        except Exception as exc:  # any failure to ask is the server's, not the turn's
            self._model_limits_discovery_error = str(exc)
            return
        if window is None:
            return
        self._served_context_windows[key] = window
        self._invalidate_context_usage_cache()
        try:
            save_served_window(
                provider.name, self.model, window, paths=self._resource_paths.home_paths
            )
        except Exception as exc:  # the window is still used; only saving it failed
            self._model_limits_discovery_error = f"window {window} not saved: {exc}"

    def _learning_dynamic_provider(self) -> DynamicProvider | None:
        """The active dynamic provider, when a loaded model tells it more."""
        dynamic = self._active_dynamic_provider
        if dynamic is None or not dynamic.learns_from_use or environ.get("TAU_OFFLINE") is not None:
            return None
        return dynamic

    async def _learn_dynamic_model(self) -> None:
        """Ask again about a model whose server tells more once it is loaded.

        The provider remembers what it learns, so this is for the first use
        of a model. Nothing here may fail the turn.
        """
        committed = self._committed_dynamic_model()
        if committed is None:
            return
        _dynamic, known = committed
        if None not in (known.context_window, known.input_modalities, known.thinking_levels):
            return
        try:
            await self._provider_registry.refresh(
                self._provider_name, allow_network=True, timeout_seconds=5.0
            )
        except Exception as exc:  # any failure to ask is the server's, not the turn's
            self._model_limits_discovery_error = str(exc)
            return
        await self._adopt_learned_model(known)

    async def _adopt_learned_model(self, known: ProviderModel) -> None:
        """Use what a refresh found out about the running model since `known`."""
        committed = self._committed_dynamic_model()
        if committed is None or committed[1] == known:
            return
        learned = committed[1]
        level_learned = known.thinking_levels is None and bool(learned.thinking_levels)
        if level_learned:
            # Until now the server was sent no level, so it goes on deciding.
            self._thinking_level = _dynamic_thinking_level(
                learned,
                current=UPSTREAM_THINKING_LEVEL,
                remembered=self._remembered_dynamic_level(self._provider_name, learned.id),
            )
        self._refresh_runtime_provider()
        self._sync_image_support()
        self._invalidate_context_usage_cache()
        if level_learned and self._thinking_level != self._state.thinking_level:
            # Otherwise a resumed session goes back to the level it was
            # launched with, which the model may list and this one never sent.
            entry = ThinkingLevelChangeEntry(
                parent_id=self._last_parent_id, thinking_level=self._thinking_level
            )
            await self._append_session_entry(entry)
            self._last_parent_id = entry.id
            await self._refresh_persisted_state(leaf_id=entry.id)
            await self._extension_runtime.emit_event(
                ThinkingLevelChangedEvent(level=self._thinking_level)
            )

    async def probe_model_window(self, model: str | None = None) -> str:
        """Ask the provider's server for `model`'s window, loading it if it must.

        For `/model-probe`. Unlike the ask after a first answer, this asks even
        when the catalog has a window, and the answer replaces it: a server
        restarted with a new `--ctx-size` is noticed only this way. A
        llama-swap host reports a window only for a model it has loaded, so
        when the first ask gives none, a one-token request loads the model and
        the server is asked again. Returns what happened, for the user.
        """
        model = model or self.model
        label = f"{self.provider_name}:{model}"
        if environ.get("TAU_OFFLINE") is not None:
            return f"Not probing {label}: TAU_OFFLINE is set."
        provider = self._served_window_provider()
        dynamic = self._learning_dynamic_provider()
        if provider is None and dynamic is None:
            return (
                f"Not probing {label}: only a custom OpenAI-compatible provider's server "
                "is asked; this provider's windows come from the catalog."
            )
        if self.is_running:
            return (
                f"Not probing {label} during a run: loading a model may unload the one answering."
            )
        if self._window_probe_running:
            return f"Not probing {label}: a probe is already running."
        self._window_probe_running = True
        try:
            if dynamic is not None:
                return await self._probe_dynamic_model(dynamic, model, label)
            assert provider is not None
            return await self._probe_model_window(provider, model, label)
        finally:
            self._window_probe_running = False

    async def _probe_dynamic_model(self, dynamic: DynamicProvider, model: str, label: str) -> str:
        """Load `model` with a one-token request, then ask the provider again."""
        if not any(item.id == model for item in dynamic.models):
            return f"Not probing {label}: the provider does not list this model."
        committed = self._committed_dynamic_model()
        try:
            runtime = await create_dynamic_model_provider(
                dynamic, model=model, credential_store=self._credential_store
            )
            try:
                async for event in runtime.stream_response(
                    model=model, system="", messages=[UserMessage(content=".")], tools=[]
                ):
                    if isinstance(event, AssistantErrorEvent):
                        return f"Could not probe {label}: {event.error.error_message}"
                    if not isinstance(event, AssistantStartEvent | AssistantRetryEvent):
                        break  # it answers, so it is loaded
            finally:
                await runtime.aclose()
            refreshed = await self._provider_registry.refresh(
                dynamic.id, allow_network=True, timeout_seconds=5.0
            )
        except Exception as exc:  # reported to the user, who asked
            return f"Could not probe {label}: {exc}"
        found = next(
            (item for item in (refreshed.provider or dynamic).models if item.id == model), None
        )
        if refreshed.status != "published" or found is None:
            return f"Could not probe {label}: the server did not list it again."
        if committed is not None:
            await self._adopt_learned_model(committed[1])
        self._stated_context_windows.pop((dynamic.id, model), None)
        self._invalidate_context_usage_cache()
        window = f"{found.context_window:,} tokens" if found.context_window else "not reported"
        inputs = ", ".join(found.input_modalities or ()) or "not reported"
        levels = (
            "not reported"
            if found.thinking_levels is None
            else ", ".join(found.thinking_levels) or "none"
        )
        return f"{label}: window {window}; inputs {inputs}; thinking levels {levels}."

    async def _probe_model_window(
        self, provider: OpenAICompatibleProviderConfig, model: str, label: str
    ) -> str:
        loaded = False
        try:
            window = await served_context_window(
                provider,
                model,
                credential_store=self._credential_store,
                timeout_seconds=SERVED_MODELS_TIMEOUT_SECONDS,
            )
            if window is None:
                await load_served_model(provider, model, credential_store=self._credential_store)
                loaded = True
                window = await served_context_window(
                    provider,
                    model,
                    credential_store=self._credential_store,
                    timeout_seconds=SERVED_MODELS_TIMEOUT_SECONDS,
                )
        except Exception as exc:  # reported to the user, who asked
            return f"Could not probe {label}: {exc}"
        if window is None:
            after = " after loading it" if loaded else ""
            return f"{label}: the server reports no context window{after}."
        before = provider.context_windows.get(model)
        self._served_context_windows[(provider.name, model)] = window
        # The server's answer now is newer than any window an earlier overflow stated.
        self._stated_context_windows.pop((provider.name, model), None)
        self._served_windows_asked.add((provider.name, model))
        self._invalidate_context_usage_cache()
        reported = f"{label} serves a {window:,}-token window"
        if before is not None and before != window:
            reported += f" (the catalog had {before:,})"
        try:
            path = save_served_window(
                provider.name, model, window, paths=self._resource_paths.home_paths
            )
        except Exception as exc:  # the window is still used; only saving it failed
            return f"{reported}; used for this session, but not saved: {exc}"
        return f"{reported}; saved to {path}."

    async def _refresh_runtime_model_limits(self) -> None:
        provider_name, model_id = self.provider_name, self.model
        key = (provider_name, model_id)
        if self._runtime_model_limits_key == key:
            return
        self._runtime_model_limits = None
        self._runtime_model_limits_key = key
        self._model_limits_discovery_error = None
        provider = self._harness.config.provider
        if (
            provider_name == "openai-codex"
            and isinstance(provider, ModelCatalogProvider)
            and environ.get("TAU_OFFLINE") is not None
        ):
            return

        def keep_refresh_key() -> bool:
            # Identity distinguishes this refresh from a newer one for the same model.
            if self._runtime_model_limits_key is not key:
                return False
            if (
                key == (self.provider_name, self.model)
                and self._harness.config.provider is provider
            ):
                return True
            self._invalidate_runtime_model_limits()
            return False

        catalog_published = False
        limits: RuntimeModelLimits | None = None
        try:
            cached_catalog = self._runtime_model_catalogs.get(provider_name)
            if provider_name == "openai-codex" and cached_catalog is not None:
                model = cached_catalog.model(model_id)
                self._runtime_model_limits = model.limits if model is not None else None
                return
            if isinstance(provider, ModelCatalogProvider):
                catalog = await provider.discover_models()
                if not keep_refresh_key():
                    return
                # This refresh already reset the limits and owns their in-flight key.
                self._publish_runtime_model_catalog(provider_name, catalog, invalidate_limits=False)
                catalog_published = True
                if provider_name == "openai-codex":
                    self._persist_codex_model_catalog(provider, catalog)
                    model = catalog.model(model_id)
                    limits = model.limits if model is not None else None
            if isinstance(provider, ModelLimitsProvider):
                live_limits = await provider.discover_model_limits(model_id)
                if live_limits is not None:
                    limits = live_limits
            if keep_refresh_key():
                self._runtime_model_limits = limits
        except asyncio.CancelledError:
            if self._runtime_model_limits_key is key:
                self._invalidate_runtime_model_limits()
            raise
        except Exception as exc:  # noqa: BLE001 - static catalog remains the safe fallback
            if not keep_refresh_key():
                return
            error = f"{type(exc).__name__}: {exc}"
            self._model_limits_discovery_error = error
            if catalog_published:
                # A later turn can retry live limits after a transient provider error.
                self._runtime_model_limits_key = None
            if isinstance(provider, ModelCatalogProvider):
                self._model_catalog_discovery_errors[provider_name] = error

    async def reload(self) -> CodingReloadSummary:
        """Stage and atomically publish a complete replacement snapshot."""
        self._require_idle("reload")
        await self._stop_background_requests()
        self._extension_choices = None
        before_skills = _skill_signatures(self._skills)
        before_prompt_templates = _prompt_template_signatures(self._prompt_templates)
        before_context_files = _context_file_signatures(self._context_files)
        before_diagnostics = _diagnostic_signatures(self.resource_diagnostics)
        before_system_prompt_inputs = _system_prompt_resource_signatures(
            skills=self._skills,
            context_files=self._context_files,
            custom_system_prompt=self._custom_system_prompt,
            custom_system_prompt_path=self._custom_system_prompt_path,
            append_system_prompt=self._append_system_prompt,
            append_system_prompt_paths=self._append_system_prompt_paths,
        )
        before_extensions = _extension_signatures(self._extension_runtime)
        before_tool_names = tuple(tool.name for tool in self._harness.config.tools)
        before_guidelines = self._extension_runtime.prompt_guidelines
        before_sections = self._extension_runtime.sourced_prompt_sections
        before_system = self._harness.config.system

        # Nothing below mutates the live session. Eligible extensions are loaded
        # first so project code cannot import before the destination decision.
        unfiltered_paths = resource_paths_with_cwd(self._config.resource_paths, self.cwd)
        previous_ui = self._extension_runtime.ui
        staged_runtime = ExtensionRuntime(
            launch=self._config.child_launch,
            built_in_extensions=None if self._config.discover_resources else (),
            durable_providers=(
                self._provider_settings.providers if self._provider_settings else ()
            ),
            credentials=self._extension_runtime.provider_credentials or self._credential_store,
            environment=self._extension_runtime.provider_environment,
            built_in_credentials=self._extension_runtime.built_in_credentials,
            built_in_http_client=self._extension_runtime.built_in_http_client,
            paths=self._resource_paths.home_paths,
            defer_executor_setup=isinstance(self._workspace, LocalProcessWorkspace),
        )
        staged_runtime.load(
            unfiltered_paths,
            extra_paths=self._config.extension_paths,
            include_resource_dirs=(
                self._config.extensions_enabled and self._config.discover_resources
            ),
            include_project_dir=False,
        )

        staged_resolution = self._project_trust_resolution
        staged_paths = self._resource_paths
        coordinator = self._config.project_trust_coordinator
        trust_summary = None
        if coordinator is not None:
            trust_summary, staged_resolution = await coordinator.resolve_workspace(
                self._workspace,
                override=self._config.trust_override,
                default=self._config.trust_default,
                interactive=self._config.trust_interactive,
                prompt=self._config.trust_prompt,
                extension_deciders=(staged_runtime.decide_project_trust,),
                refresh=True,
                cache_result=False,
            )
            if staged_resolution.cancelled:
                raise ValueError("Project trust decision cancelled; keeping current resources")
            staged_paths = resource_paths_with_project_trust(
                resource_paths_with_cwd(self._config.resource_paths, self.cwd),
                trusted=staged_resolution.trusted,
            )

        # Before skills are scanned: an extension can contribute a skill directory.
        if (
            self._config.workspace_placement != "sandbox"
            and staged_resolution is not None
            and staged_resolution.trusted
            and self._config.project_extensions_enabled
            and _project_code_is_the_trusted_project(self.cwd, self._project_trust_path)
        ):
            staged_runtime.load(
                staged_paths,
                include_resource_dirs=True,
                include_project_dir=True,
                include_user_dir=False,
            )
        await staged_runtime.attach_executor_host(
            self._workspace if isinstance(self._workspace, LocalProcessWorkspace) else None,
            source_only=self._config.workspace_placement == "sandbox",
        )

        resources = (
            await _load_session_resources(
                staged_paths,
                self._config.resources_workspace or self._workspace,
                self._config.context_files,
                skills_enabled=self._config.skills_enabled,
                system_prompt_enabled=self._config.system is None,
                custom_system_prompt_explicit=self._config.custom_system_prompt is not None,
                extra_skill_dirs=staged_runtime.skill_dirs,
                path_map=self._config.path_map,
            )
            if self._config.discover_resources
            else replace(_NO_RESOURCES, context_files=self._config.context_files)
        )
        if trust_summary is not None and trust_summary.categories:
            assert staged_resolution is not None
            resources = replace(
                resources,
                diagnostics=(
                    *resources.diagnostics,
                    ResourceDiagnostic(
                        kind="project-trust",
                        message=format_trust_diagnostic(trust_summary, staged_resolution),
                        severity="info" if staged_resolution.trusted else "warning",
                    ),
                ),
            )
        if self._config.tools is not None:
            base_tools = self._config.tools
        else:
            if self._executor is None:
                self._executor = await _session_executor(self._config, self._workspace)
            base_tools = await _default_tools(
                executor=self._executor,
                workspace=self._workspace,
                source=self._tool_call_source,
                recall_source=self._recall_source,
                bash_timeout=self._config.bash_timeout,
            )
        host_tools = await _host_tools_allowed(self._config, self._resource_paths.home_paths)
        composed_tools = _without_tools(
            _filter_tools(
                staged_runtime.compose_tools(base_tools, host_tools=host_tools),
                self._config.allowed_tool_names,
            ),
            self._removed_tool_names,
        )
        staged_tools = _without_tools(composed_tools, frozenset(self._switched_off_tools))
        staged_commands = self._config.command_registry or staged_runtime.build_command_registry()
        after_system_prompt_inputs = _system_prompt_resource_signatures(
            skills=resources.skills,
            context_files=resources.context_files,
            custom_system_prompt=resources.custom_system_prompt,
            custom_system_prompt_path=resources.custom_system_prompt_path,
            append_system_prompt=resources.append_system_prompt,
            append_system_prompt_paths=resources.append_system_prompt_paths,
        )
        after_guidelines = staged_runtime.prompt_guidelines
        after_sections = staged_runtime.sourced_prompt_sections
        system_prompt_rebuilt = self._config.system is None and (
            before_system_prompt_inputs != after_system_prompt_inputs
            or before_tool_names != tuple(tool.name for tool in staged_tools)
            or before_guidelines != after_guidelines
            or before_sections != after_sections
        )
        staged_system = self._harness.config.system
        if system_prompt_rebuilt:
            staged_system = build_system_prompt(
                _placed_prompt(
                    self._config,
                    BuildSystemPromptOptions(
                        cwd=self._config.cwd,
                        tools=staged_tools,
                        skills=resources.skills,
                        custom_prompt=(
                            self._config.custom_system_prompt
                            if self._config.custom_system_prompt is not None
                            else resources.custom_system_prompt
                        ),
                        append_sections=_append_prompt_sections(
                            resources.append_system_prompts,
                            resources.append_system_prompt_paths,
                            self._config.append_system_prompt,
                        ),
                        context_files=resources.context_files,
                        extra_guidelines=after_guidelines,
                        extra_sections=after_sections,
                        custom_prompt_source=_custom_prompt_source(
                            explicit=self._config.custom_system_prompt is not None,
                            path=resources.custom_system_prompt_path,
                        ),
                    ),
                )
            )

        # Cancellable lifecycle work stays before the publication boundary. The
        # staged runtime may inspect the still-live session during session_start;
        # cancellation leaves that prior snapshot/runtime/cache untouched.
        old_runtime = self._extension_runtime
        await self._drain_restart_emits()
        try:
            await self._children.aclose(final=False)
            await old_runtime.emit_session_shutdown("reload")
        finally:
            # The session goes on, and the reloaded extensions may start more.
            self._children.reopen()
        old_runtime.clear_ui_components()
        staged_runtime.set_ui_bridge(previous_ui)
        staged_runtime.bind(self)
        await staged_runtime.emit_session_start("reload")

        # Publication is synchronous: cancellation can no longer report failure
        # after only part of the live snapshot or trust cache was adopted.
        if coordinator is not None and trust_summary is not None:
            assert staged_resolution is not None
            coordinator.commit(trust_summary.cwd, staged_resolution)
        old_runtime.retire()
        self._resource_paths = staged_paths
        self._config = replace(
            self._config,
            cwd=staged_paths.cwd or self._config.cwd,
            resource_paths=staged_paths,
            extension_runtime=staged_runtime,
        )
        self._project_trust_resolution = staged_resolution
        self._skills = resources.skills
        self._discovered_skills = resources.discovered_skills
        self._prompt_templates = resources.prompt_templates
        self._context_files = resources.context_files
        self._custom_system_prompt = resources.custom_system_prompt
        self._custom_system_prompt_path = resources.custom_system_prompt_path
        self._append_system_prompt = resources.append_system_prompt
        self._append_system_prompts = resources.append_system_prompts
        self._append_system_prompt_paths = resources.append_system_prompt_paths
        self._resource_diagnostics = resources.diagnostics
        self._command_registry = staged_commands
        self._extension_runtime = staged_runtime
        self._provider_registry = staged_runtime.provider_registry
        # A handler above may have removed or switched off tools in the live
        # session, which the staged tools predate, so that applies to them too.
        self._harness.config.tools = self._hold_back_switched_off(
            _without_tools(composed_tools, self._removed_tool_names)
        )
        self._harness.config.system = staged_system
        if system_prompt_rebuilt:
            self._invalidate_context_usage_cache()
        if (
            staged_runtime.sourced_prompt_sections != after_sections
            or staged_runtime.prompt_guidelines != after_guidelines
            or len(self._harness.config.tools) != len(staged_tools)
        ):
            # A `session_start` handler of the new runtime set a prompt
            # section. The prompt staged above was built before the handler
            # ran, and the rebuild its change asked for was of the outgoing
            # runtime's prompt, which the staged one has just replaced. So
            # the prompt is built again, now that the new runtime is live.
            # So it is if a handler removed tools, which the prompt lists.
            self.refresh_system_prompt()
            system_prompt_rebuilt = (
                self._config.system is None and self._harness.config.system != before_system
            )
        staged_runtime.attach_harness_listener(self._harness.subscribe)
        # Retirement invalidates publication synchronously; async close then
        # waits for cooperative provider callback cleanup or reports bounded
        # containment while the outgoing runtime still owns every task handle.
        # Caller cancellation at this committed seam is contained so reload
        # cannot report failure after the fresh snapshot became active.
        await _finish_adopted_runtime_close(old_runtime)

        return CodingReloadSummary(
            skills=_category_summary(before_skills, _skill_signatures(resources.skills)),
            prompt_templates=_category_summary(
                before_prompt_templates, _prompt_template_signatures(resources.prompt_templates)
            ),
            context_files=_category_summary(
                before_context_files, _context_file_signatures(resources.context_files)
            ),
            extensions=_category_summary(before_extensions, _extension_signatures(staged_runtime)),
            diagnostics=_category_summary(
                before_diagnostics, _diagnostic_signatures(self.resource_diagnostics)
            ),
            system_prompt_rebuilt=system_prompt_rebuilt,
        )

    async def refresh_model_catalogs(self, *, force: bool = False) -> ModelsDevRefreshResult:
        """Refresh public and authenticated catalogs and publish them to this session."""
        public_error: Exception | None = None
        result: ModelsDevRefreshResult | None = None
        try:
            result = await refresh_models_dev_catalog(
                paths=self._resource_paths.home_paths,
                force=force,
            )
            self.reload_provider_settings()
        except Exception as error:  # noqa: BLE001 - authenticated refresh still runs
            public_error = error
        await self._refresh_codex_model_catalog()
        if public_error is not None:
            raise public_error
        assert result is not None
        return result

    async def _refresh_codex_model_catalog(self) -> None:
        """Refresh the account-specific Codex inventory without making it durable."""
        if environ.get("TAU_OFFLINE") is not None or self._durable_provider_settings is None:
            return
        try:
            provider_config = self._durable_provider_settings.get_provider("openai-codex")
        except ProviderConfigError:
            return
        if not isinstance(provider_config, OpenAICodexProviderConfig):
            return
        if not self._provider_is_usable(provider_config):
            return

        # Use a fresh provider even when Codex is active. The active provider caches
        # its startup snapshot so reusing it would make `/model` unable to discover
        # versions or models released during a long-running Tau process.
        temporary_provider = create_model_provider(
            provider_config,
            credential_store=self._credential_store,
            model=None,
            thinking_level=None,
        )
        if not isinstance(temporary_provider, ModelCatalogProvider):
            await temporary_provider.aclose()
            return
        try:
            catalog = await temporary_provider.discover_models()
            self._publish_runtime_model_catalog(provider_config.name, catalog)
            self._persist_codex_model_catalog(temporary_provider, catalog, provider_config)
        except Exception as exc:  # noqa: BLE001 - static catalog remains the safe fallback
            self._model_catalog_discovery_errors[provider_config.name] = (
                f"{type(exc).__name__}: {exc}"
            )
        finally:
            await temporary_provider.aclose()

    def _persist_codex_model_catalog(
        self,
        provider: object,
        catalog: RuntimeModelCatalog,
        provider_config: OpenAICodexProviderConfig | None = None,
    ) -> None:
        config = provider_config or (
            self._runtime_provider_config
            if isinstance(self._runtime_provider_config, OpenAICodexProviderConfig)
            else None
        )
        if config is None:
            return
        account_id = getattr(provider, "account_id", None) or _codex_account_id(
            config,
            self._credential_store,
        )
        if not isinstance(account_id, str) or not account_id:
            return
        with suppress(OSError, TypeError, ValueError):
            save_codex_model_catalog(
                catalog,
                account_id=account_id,
                paths=self._resource_paths.home_paths,
            )

    def _publish_runtime_model_catalog(
        self,
        provider_name: str,
        catalog: RuntimeModelCatalog,
        *,
        invalidate_limits: bool = True,
    ) -> None:
        if not catalog.models:
            raise ValueError("provider returned an empty model catalog")
        self._runtime_model_catalogs[provider_name] = catalog
        self._model_catalog_discovery_errors.pop(provider_name, None)
        if invalidate_limits:
            self._invalidate_runtime_model_limits()
        self._apply_runtime_model_catalogs()

    def _apply_runtime_model_catalogs(self) -> None:
        settings = self._durable_provider_settings
        if settings is None:
            self._provider_settings = None
            return
        providers = tuple(
            _provider_with_runtime_model_catalog(
                provider,
                self._runtime_model_catalogs.get(provider.name),
            )
            for provider in settings.providers
        )
        self._provider_settings = replace(settings, providers=providers)

    def reload_provider_settings(self) -> None:
        """Reload provider settings for login and model-selection flows."""
        if self._provider_settings is None:
            return
        previous_settings = self._provider_settings
        previous_durable_settings = self._durable_provider_settings
        previous_thinking_level = self._thinking_level
        self._durable_provider_settings = load_provider_settings(self._resource_paths.home_paths)
        self._apply_runtime_model_catalogs()
        active_config = self._active_provider_config()
        if active_config is None or self._harness.config.model not in active_config.models:
            # The refreshed picker snapshot is authoritative for new selections,
            # but cannot invalidate an already constructed, working provider.
            return
        try:
            self._sync_thinking_level_to_active_model()
            self._refresh_runtime_provider()
            self._sync_image_support()
        except ProviderConfigError:
            self._provider_settings = previous_settings
            self._durable_provider_settings = previous_durable_settings
            self._thinking_level = previous_thinking_level
            raise

    def _refuse_resume_outside_host_workspace(self, record: CodingSessionRecord) -> None:
        """Refuse to resume a session of another directory on a handle the host passed.

        A session that makes its own workspace makes a new one for the resumed
        session's directory. One given a workspace, or an executor, by its host
        keeps that handle, so the resumed session's tools would run somewhere
        other than where its transcript says they did.

        The directories compared are the ones the two sessions were recorded
        in. The handle's own root says nothing here: a workspace on another
        machine has a root that is no path on this one.
        """
        if self._config.workspace is None and self._config.executor is None:
            return
        cwd = Path(self._config.cwd)
        if cwd == record.cwd or cwd.resolve() == record.cwd.resolve():
            return
        raise ValueError(
            f"Cannot resume session {record.id} here: it was recorded in {record.cwd}, "
            f"and this session's workspace was passed in for {cwd}. Resume it from a "
            f"session started in {record.cwd}."
        )

    async def resume(self, session_id: str) -> str:
        """Replace this session's active state with another indexed session."""
        self._require_idle("resume")
        await self._flush_pending_message_writes(context=self._diagnostic_context())
        manager = self._config.session_manager
        if manager is None:
            raise ValueError("Session manager is not available")
        record = manager.get_session(session_id)
        if record is None:
            raise ValueError(f"Unknown session: {session_id}")
        self._refuse_resume_outside_host_workspace(record)

        provider_name = self._provider_name
        runtime_provider_config = self._runtime_provider_config
        model = self.model
        restore_record_model = False
        dynamic_resume = False
        if record.provider_name:
            effective = self._provider_registry.effective(record.provider_name)
            if effective is not None and isinstance(effective.definition, DynamicProvider):
                # Dynamic definitions are generation-local. Re-resolve the
                # reference in the fresh destination runtime instead of
                # carrying this runtime's provider object across cwd/trust
                # boundaries.
                provider_name = record.provider_name
                model = record.model
                runtime_provider_config = None
                dynamic_resume = True
                restore_record_model = True
            else:
                provider_name = record.provider_name
                model = record.model
                restore_record_model = True
                if self._provider_settings is None:
                    # The destination runtime may provide a process-local
                    # definition even when the source session did not.
                    dynamic_resume = True
                    runtime_provider_config = None
                else:
                    try:
                        runtime_provider_config = self._provider_settings.get_provider(
                            record.provider_name
                        )
                    except ProviderConfigError:
                        # Do not reject a dynamic overlay merely because the
                        # current cwd has not loaded its destination extension.
                        dynamic_resume = True
                        runtime_provider_config = None
                    else:
                        if (
                            isinstance(runtime_provider_config, OpenAICodexProviderConfig)
                            and model not in runtime_provider_config.models
                        ):
                            # Re-discover a live-only destination model before validation.
                            dynamic_resume = True
                            runtime_provider_config = None
                        else:
                            validate_provider_model(runtime_provider_config, model)

        replacement = await type(self).load(
            CodingSessionConfig(
                provider=None if dynamic_resume else self._harness.config.provider,
                model=model,
                cwd=record.cwd,
                storage=jsonl_session_storage(record.path),
                executor=self._config.executor,
                workspace=self._config.workspace,
                resources_workspace=self._config.resources_workspace,
                system=self._config.system,
                custom_system_prompt=self._config.custom_system_prompt,
                append_system_prompt=self._config.append_system_prompt,
                cli_append_system_prompt_paths=self._config.cli_append_system_prompt_paths,
                context_files=self._config.context_files,
                resource_paths=self._config.resource_paths,
                session_id=record.id,
                session_manager=manager,
                command_registry=self._config.command_registry,
                max_turns=self._config.max_turns,
                long_lived=self._config.long_lived,
                bash_timeout=self._config.bash_timeout,
                provider_name=provider_name,
                inference_provider=None if dynamic_resume else record.inference_provider,
                inference_provider_mode=record.inference_provider_mode,
                requested_provider=provider_name if dynamic_resume else None,
                requested_model=model if dynamic_resume else None,
                session_provider_name=record.provider_name,
                provider_settings=self._durable_provider_settings,
                runtime_provider_config=runtime_provider_config,
                auto_compact_token_threshold=self._auto_compact_token_threshold,
                auto_compact_enabled=self._auto_compact_enabled,
                cache_keepalive=self._config.cache_keepalive,
                timed_compaction=self._config.timed_compaction,
                reasoning_guard=self._reasoning_guard,
                thinking_level=self._thinking_level,
                thinking_level_override=self._config.thinking_level_override,
                shell_command_prefix=self._config.shell_command_prefix,
                workspace_placement=self._config.workspace_placement,
                tool_result_inline_tokens=self._config.tool_result_inline_tokens,
                skills_enabled=self._config.skills_enabled,
                allowed_tool_names=self._config.allowed_tool_names,
                persist_provider_settings=self._config.persist_provider_settings,
                extension_paths=self._config.extension_paths,
                extensions_enabled=self._config.extensions_enabled,
                project_extensions_enabled=self._config.project_extensions_enabled,
                extension_runtime=self._extension_runtime,
                project_trust_coordinator=self._config.project_trust_coordinator,
                trust_override=self._config.trust_override,
                trust_default=self._config.trust_default,
                trust_interactive=self._config.trust_interactive,
                trust_prompt=self._config.trust_prompt,
                defer_authoritative_writes=dynamic_resume,
                owns_initial_provider=dynamic_resume,
            )
        )
        try:
            if not restore_record_model:
                # Only provider-less legacy records inherit the source model.
                # The staged loader has already resolved provider-aware records
                # against the destination's (possibly freshly discovered) catalog.
                replacement._harness.config.model = self._harness.config.model
                replacement._sync_thinking_level_to_active_model()
                replacement._refresh_runtime_provider()
                replacement._sync_image_support()
        except BaseException:
            # resume owns the loaded candidate until adoption takes ownership.
            await _finish_aborted_session_close(replacement)
            raise
        await self._adopt_replacement(replacement, reason="resume")
        return f"Resumed session: {record.id}"

    async def set_session_name(self, name: str) -> str:
        """Persist a session name and notify extensions after it changes."""
        normalized = normalize_session_name(name)
        persisted = self._persist_session_name(
            normalized,
            only_if_unnamed=False,
            index_if_missing=True,
        )
        if persisted is None:
            return normalized
        await self._extension_runtime.emit_event(SessionInfoChangedEvent(name=persisted))
        return persisted

    def _persist_session_name(
        self,
        name: str,
        *,
        only_if_unnamed: bool,
        index_if_missing: bool,
    ) -> str | None:
        """Persist and return a changed name; return None for a no-op."""
        normalized = normalize_session_name(name)
        manager = self._config.session_manager
        session_id = self._config.session_id
        if manager is None or session_id is None:
            raise ValueError("Session manager is not available")
        record = manager.get_session(session_id)
        if record is None and index_if_missing:
            self.ensure_session_indexed()
            record = manager.get_session(session_id)
        self._remember_session_title(session_id, record)
        if record is None:
            return None
        if only_if_unnamed and record.title:
            return None
        if record.title == normalized:
            return None
        updated = manager.touch_session(
            session_id,
            model=self.model,
            provider_name=self.provider_name,
            title=normalized,
        )
        if updated is None:
            if index_if_missing:
                raise ValueError(f"Unknown session: {session_id}")
            return None
        self._remember_session_title(session_id, updated)
        return updated.title or normalized

    async def new_session(self) -> str:
        """Replace this session's active state with a pending unindexed session."""
        self._require_idle("start a new session")
        await self._flush_pending_message_writes(context=self._diagnostic_context())
        manager = self._config.session_manager
        if manager is None:
            raise ValueError("Session manager is not available")

        # A model or thinking level picked but not yet committed by a prompt is
        # still the user's choice, and the new session starts on it. A picked
        # model would have become the default on the next prompt, so it becomes
        # the default now, where the next prompt would have saved it: a model of
        # a configured provider, when choices are saved. The new session takes
        # the pick itself, so a pick that is not saved (an extension-registered
        # provider, or saving switched off) still carries over.
        picked = self._preview_model
        # A pending level counts only for the model it was picked for.
        thinking = self.thinking_level
        provider_name = self._provider_name
        model = self._harness.config.model
        runtime_provider_config = self._runtime_provider_config
        thinking_level = thinking
        if picked is not None:
            provider_name, model = picked.provider_name, picked.model
            runtime_provider_config = None
            if self._provider_settings is not None:
                with suppress(ProviderConfigError):
                    runtime_provider_config = self._provider_settings.get_provider(provider_name)
            if runtime_provider_config is not None:
                thinking_level = _coerced_thinking_level(
                    runtime_provider_config, model=model, current=thinking
                )
                if self._durable_provider_settings is not None and any(
                    item.name == provider_name for item in self._durable_provider_settings.providers
                ):
                    self._persist_default_model_choice()
            elif self._effective_stable_dynamic_scoped_provider(provider_name):
                self._persist_default_model_choice()
        elif (
            self._provider_settings is not None
            and (saved := self._provider_settings.default_dynamic_model) is not None
        ):
            # A default whose server has been removed leaves this session's model.
            if self._effective_stable_dynamic_scoped_provider(saved.provider):
                provider_name, model = saved.provider, saved.model
        elif self._provider_settings is not None:
            selection = resolve_provider_selection(self._provider_settings)
            provider_name = selection.provider.name
            model = selection.model
            runtime_provider_config = selection.provider
            thinking_level = _coerced_thinking_level(
                selection.provider,
                model=model,
                current=thinking,
            )

        effective = self._provider_registry.effective(provider_name)
        dynamic_provider = (
            effective.definition
            if effective is not None and isinstance(effective.definition, DynamicProvider)
            else None
        )
        if dynamic_provider is not None:
            model = next(
                (item.id for item in dynamic_provider.models if item.id == model),
                dynamic_provider.default_model
                or (dynamic_provider.models[0].id if dynamic_provider.models else model),
            )
            runtime_provider_config = None
        inference_provider = (
            None
            if dynamic_provider is not None
            else _configured_inference_provider(runtime_provider_config, model)
        )
        inference_provider_mode: InferenceProviderMode = (
            "automatic"
            if dynamic_provider is not None
            else _configured_inference_provider_mode(runtime_provider_config, model)
        )
        record = (
            manager.prepare_session(
                cwd=self.cwd,
                model=model,
                provider_name=provider_name,
                inference_provider=inference_provider,
                inference_provider_mode=inference_provider_mode,
            )
            if inference_provider is not None
            else manager.prepare_session(
                cwd=self.cwd,
                model=model,
                provider_name=provider_name,
            )
        )
        replacement = await type(self).load(
            replace(
                self._config,
                # The old runtime may belong to a different provider. Stage a
                # fresh runtime for the new session's default provider/model.
                provider=(
                    self._harness.config.provider if self._provider_settings is None else None
                ),
                model=record.model or model,
                cwd=record.cwd,
                storage=jsonl_session_storage(record.path),
                session_id=record.id,
                provider_name=provider_name,
                inference_provider=inference_provider,
                inference_provider_mode=inference_provider_mode,
                requested_provider=provider_name if dynamic_provider is not None else None,
                requested_model=model if dynamic_provider is not None else None,
                session_provider_name=provider_name,
                provider_settings=self._durable_provider_settings,
                runtime_provider_config=runtime_provider_config,
                dynamic_provider=dynamic_provider,
                owns_initial_provider=False,
                defer_authoritative_writes=dynamic_provider is not None,
                thinking_level=thinking_level,
                index_on_first_persist=True,
                extension_runtime=self._extension_runtime,
                child_launch=None,
            )
        )
        await self._adopt_replacement(replacement, reason="new")
        return f"Started new session: {record.id}"

    async def _adopt_replacement(
        self,
        replacement: CodingSession,
        *,
        reason: Literal["new", "resume", "branch"],
    ) -> None:
        """Adopt a replacement session's state and re-bind the extension runtime.

        The extension runtime is long-lived and shared with the replacement; it
        must be re-bound to this outer session object because later state
        (transcript persistence, parent ids) mutates here, not on the discarded
        replacement instance.
        """
        await self._stop_background_requests()
        # Messages added to the old conversation are not shown in the new one.
        self._unshown_appends.clear()
        old_runtime = self._extension_runtime
        # What `remove_tools` took belongs to this session, not another one.
        # Two sessions with no id are not known to be one.
        same_session = self.session_id is not None and replacement.session_id == self.session_id
        try:
            if (
                replacement.project_trust_resolution is not None
                and replacement.project_trust_resolution.cancelled
            ):
                raise ValueError("Project trust decision cancelled; current session unchanged")

            # Destination transcript initialization/repair is the durable
            # commit point. It must succeed before the outgoing runtime enters
            # its shutdown path.
            await replacement._commit_prepared_entries()

            # The replacement remains the explicit owner of its providers
            # through every cancellable/erroring pre-publication seam.
            await self._drain_restart_emits()
            try:
                await self._children.aclose(final=False)
                await old_runtime.emit_session_shutdown(reason)
            finally:
                self._children.reopen()
            old_runtime.clear_ui_components()
            # A child a `session_start` handler starts is this session's, which
            # outlives the replacement, so the handlers start it here. Should
            # they fail, the children they started are closed with them.
            replacement_children = replacement._children
            replacement._children = self._children
            self._children.rebind(replacement)
            try:
                await replacement._extension_runtime.emit_session_start(reason)
            except BaseException:
                self._children.rebind(self)
                await self._children.aclose(final=False)
                self._children.reopen()
                raise
            finally:
                replacement._children = replacement_children
                self._children.rebind(self)
            replacement._commit_project_trust_resolution()
            replacement._session_start_pending = False
        except BaseException:
            await _finish_aborted_session_close(replacement)
            raise

        # Every cancellable boundary has completed. Adopt synchronously so a
        # reported cancellation cannot expose only part of the destination.
        # What the outgoing workspace's calls took goes in the outgoing
        # session, read before its state is replaced.
        outgoing_storage = self._config.storage
        outgoing_calls = None
        if self._owns_workspace and (data := self._executor_calls_data()) is not None:
            outgoing_calls = CustomEntry(
                parent_id=self._last_parent_id, namespace=EXECUTOR_CALLS_NAMESPACE, data=data
            )
        old_runtime.retire()
        self._config = replacement._config
        self._state = replacement._state
        self._harness = replacement._harness
        self._harness.config.after_tool_call = self._after_tool_call
        self._harness.config.before_tool_call = self._refuse_unproductive_call
        self._preview_model = None
        self._preview_thinking = None
        self._preview_thinking_explicit = False
        self._preview_thinking_choice = None
        self._prompt_cache_misses = replacement._prompt_cache_misses
        # Detach the replacement's listener, so writes advance this session's
        # parent pointers and only this session queues follow-ups.
        if replacement._harness_unsubscribe is not None:
            replacement._harness_unsubscribe()
            replacement._harness_unsubscribe = None
        # This session keeps its own observer, which follows the adopted config.
        replacement._stop_observing_queued_requests()
        self._attach_harness_listener()
        self._invalidate_context_usage_cache()
        self._last_parent_id = replacement._last_parent_id
        self._skills = replacement._skills
        self._discovered_skills = replacement._discovered_skills
        self._prompt_templates = replacement._prompt_templates
        self._context_files = replacement._context_files
        self._custom_system_prompt = replacement._custom_system_prompt
        self._custom_system_prompt_path = replacement._custom_system_prompt_path
        self._append_system_prompt = replacement._append_system_prompt
        self._append_system_prompts = replacement._append_system_prompts
        self._append_system_prompt_paths = replacement._append_system_prompt_paths
        self._resource_diagnostics = replacement._resource_diagnostics
        self._command_registry = replacement._command_registry
        self._provider_name = replacement._provider_name
        self._inference_provider = replacement._inference_provider
        self._inference_provider_mode = replacement._inference_provider_mode
        if self._provider_name == "huggingface":
            attach_response_headers_observer(
                self._harness.config.provider,
                self._observe_response_headers,
            )
        self._provider_settings = replacement._provider_settings
        self._durable_provider_settings = replacement._durable_provider_settings
        self._runtime_model_catalogs = replacement._runtime_model_catalogs
        self._model_catalog_discovery_errors = replacement._model_catalog_discovery_errors
        self._runtime_provider_config = replacement._runtime_provider_config
        self._resource_paths = replacement._resource_paths
        self._auto_compact_token_threshold = replacement._auto_compact_token_threshold
        self._auto_compact_enabled = replacement._auto_compact_enabled
        self._reasoning_guard = replacement._reasoning_guard
        self._thinking_level = replacement._thinking_level
        self._pending_initial_entries = replacement._pending_initial_entries
        self._pending_message_writes = replacement._pending_message_writes
        self._extension_runtime = replacement._extension_runtime
        self._provider_registry = replacement._provider_registry
        self._credential_store = replacement._credential_store
        self._diagnostic_logger = replacement._diagnostic_logger
        self._runtime_model_limits = replacement._runtime_model_limits
        self._runtime_model_limits_key = replacement._runtime_model_limits_key
        self._model_limits_discovery_error = replacement._model_limits_discovery_error
        self._prepared_entries = replacement._prepared_entries
        self._owned_providers.extend(replacement._owned_providers)
        replacement._owned_providers.clear()
        self._image_support = replacement._image_support
        # The destination's handle replaces this session's. One this session
        # made is closed below, which stops any command still running in it.
        outgoing_workspace = self._workspace if self._owns_workspace else None
        self._workspace = replacement._workspace
        self._owns_workspace = replacement._owns_workspace
        self._workspace_label = replacement._workspace_label
        self._workspace_descriptor = replacement._workspace_descriptor
        self._workspace_diagnostics = replacement._workspace_diagnostics
        replacement._owns_workspace = False
        self._stop_observing_restarts()
        replacement._stop_observing_restarts()
        self._stop_observing_restarts = self._observe_restarts(self._workspace)
        # The executor goes with the workspace it was made over. The old one
        # holds nothing to close: its workspace is the handle closed below.
        self._executor = replacement._executor
        self._message_origins = replacement._message_origins
        # The adopted tools read history through the replacement's source;
        # point it at this session, which outlives the replacement object.
        self._recall_source = replacement._recall_source
        self._recall_source.bind(self.recall_branch)
        self._tool_call_source = replacement._tool_call_source
        self._tool_call_source.bind(self)
        self._project_trust_resolution = replacement._project_trust_resolution
        self._project_trust_path = replacement._project_trust_path
        self._project_trust_commit_pending = False
        self._session_start_pending = False
        self._extension_runtime.bind(self)
        self._extension_runtime.attach_harness_listener(self._harness.subscribe)
        if not same_session:
            self._removed_tool_names = frozenset()
        if self._removed_tool_names or self._switched_off_tools:
            # The destination composed its tools afresh; what `remove_tools`
            # took stays taken, and what was switched off stays off.
            self._harness.config.tools = self._hold_back_switched_off(
                _without_tools(self._harness.config.tools, self._removed_tool_names)
            )
            self.refresh_system_prompt()
        # Adoption is already committed. Finish outgoing cleanup under a
        # shielded owner and contain cancellation rather than reporting that
        # the requested destination failed to replace the source session.
        await _finish_adopted_runtime_close(old_runtime)
        if outgoing_workspace is not None:
            await _finish_adopted_workspace_close(
                outgoing_workspace, outgoing_storage, outgoing_calls
            )

    async def compact_detailed(self, instructions: str | None = None) -> ManualCompactionResult:
        """Compact older context while preserving a real recent-entry boundary."""
        await self._stop_background_requests()
        await self._flush_pending_message_writes(context=self._diagnostic_context())
        plan = self._recent_preserving_compaction_plan()
        if plan is None:
            raise ValueError("Not enough context to compact while preserving recent entries")
        tokens_before = self.context_token_estimate
        generated = await self._generate_compaction_summary(
            plan,
            custom_instructions=instructions,
        )
        compaction = await self._append_compaction(
            generated.text,
            first_kept_entry_id=plan.first_kept_entry_id,
            tokens_before=tokens_before,
            usage=generated.usage,
            provider=generated.provider,
            model=generated.model,
            response_provider=generated.response_provider,
            index=generated.index,
        )
        return ManualCompactionResult(
            summary=compaction.summary,
            first_kept_entry_id=plan.first_kept_entry_id,
            tokens_before=tokens_before,
            estimated_tokens_after=self.context_token_estimate,
            replaced_entry_count=plan.replaced_entry_count,
        )

    async def compact_if_due(self) -> bool:
        """Compact now if the context is past the automatic threshold.

        What `prompt` does before it starts a run, for a host that must know
        whether it happened: a shared adapter instance follows a compaction
        with the list of its open handles. True if it compacted.
        """
        await self._idle_cache.disarm()
        return await self._maybe_auto_compact()

    async def compact(self, instructions: str | None = None) -> str:
        """Generate a manual compaction summary and rebuild active context."""
        result = await self.compact_detailed(instructions)
        return f"Compacted {result.replaced_entry_count} context entries."

    def _report_queued_request(self, notice: RequestQueued) -> None:
        """Tell the user this session's model request is waiting for a free slot."""
        if notice.session_id is None or notice.session_id != self._config.session_id:
            return
        ahead = "1 request" if notice.ahead == 1 else f"{notice.ahead} requests"
        self._extension_runtime.ui.notify(
            f"Waiting for {notice.provider_name}: {ahead} ahead "
            f"(max_concurrent_requests={notice.limit})"
        )

    def _observe_restarts(self, workspace: Workspace) -> Callable[[], None]:
        """Report the restarts of `workspace`'s daemon, if it has one; return a stop."""
        if isinstance(workspace, LocalProcessWorkspace):
            return workspace.add_restart_listener(self._report_workspace_restart)
        return lambda: None

    def _report_workspace_restart(self, restart: WorkspaceRestart) -> None:
        """Tell the user, and then the extensions, that the executor daemon was restarted.

        The workspace calls this with its restart lock held, in the task whose
        call found the daemon dead: a tool call, or a call bridged from an
        extension's thread. Extension handlers may call the workspace, so they
        run in a task of their own, which this schedules on the running loop
        and does not await. They start once that call first waits, and run
        alongside it from then on: a handler may not assume it has returned.
        """
        event = WorkspaceRestartedEvent(
            ended=restart.ended,
            pid=restart.pid,
            restarts=restart.restarts,
            reload_problems=restart.reload_problems,
        )
        self._extension_runtime.ui.notify(event.status_text, "warning")
        task = asyncio.get_running_loop().create_task(
            self._extension_runtime.emit_event(event), name="tau-workspace-restarted"
        )
        self._restart_emits.add(task)
        task.add_done_callback(self._restart_emit_done)

    def _restart_emit_done(self, task: asyncio.Task[None]) -> None:
        self._restart_emits.discard(task)
        if not task.cancelled():
            task.exception()

    async def _drain_restart_emits(self) -> None:
        """Wait until the restarts already reported have reached the extensions.

        Called before a runtime's `session_shutdown`, so a restart reported
        just before it reaches the extensions first. Like those handlers, it
        has no time limit. A cancelled caller leaves the handlers running.
        """
        while pending := {task for task in self._restart_emits if not task.done()}:
            await asyncio.wait(pending)

    async def aclose(self) -> None:
        """Close every owned extension/provider resource exactly once.

        Caller cancellation is remembered but cannot cancel the durable close
        task. The first call propagates it only after all ownership ledgers are
        discharged; later calls observe the same completed task idempotently.
        """
        close_task = self._close_task
        if close_task is None:
            close_task = asyncio.create_task(
                self._close_owned_resources(),
                name="tau-coding-session-close",
            )
            self._close_task = close_task

        cancelled = await _await_cleanup_completion(close_task)
        error: BaseException | None = None
        try:
            close_task.result()
        except BaseException as exc:  # all resources were attempted before this outcome
            error = exc
        if cancelled:
            raise asyncio.CancelledError
        if error is not None:
            raise error

    async def _close_owned_resources(self) -> None:
        """Run the sole close pass, continuing after individual failures."""
        self._stop_observing_queued_requests()
        self._stop_observing_restarts()
        try:
            # A message added just before closing is still being saved.
            await self._save_appends()
        except Exception as exc:  # noqa: BLE001 - closing goes on; the failure is logged
            self._log_persistence_failure(context=self._diagnostic_context(), exc=exc)
        error: BaseException | None = None
        try:
            await self._idle_cache.close()
        except BaseException as exc:
            error = exc
        try:
            await self._stop_auto_naming()
        except BaseException as exc:
            error = exc
        try:
            await self._drain_restart_emits()
        except BaseException as exc:
            error = exc
        try:
            await self._children.aclose()
        except BaseException as exc:
            if error is None:
                error = exc
        try:
            if self._extension_runtime.active:
                await self._extension_runtime.emit_session_shutdown("quit")
        except BaseException as exc:
            error = exc

        # Final close has no successor sharing the UI bridge. Remove any
        # source-owned widgets/interceptors before invalidating the API.
        try:
            self._extension_runtime.clear_ui_components()
        except BaseException as exc:
            if error is None:
                error = exc

        # A runtime may already be synchronously retired by replacement. Close
        # still owns the async drain/containment step and must never skip it.
        try:
            await self._extension_runtime.aclose()
        except BaseException as exc:
            if error is None:
                error = exc

        # A workspace this session made is its own to close, which stops any
        # command still running there. One it was handed is left alone.
        if self._owns_workspace:
            self._owns_workspace = False
            await self._record_executor_calls()
            try:
                await self._workspace.aclose()
            except BaseException as exc:
                if error is None:
                    error = exc

        # Remove each provider from the ownership ledger before its only close
        # attempt. One hostile provider cannot prevent later providers closing.
        providers = tuple(self._owned_providers)
        self._owned_providers.clear()
        for provider in providers:
            try:
                await provider.aclose()
            except BaseException as exc:
                if error is None:
                    error = exc

        if error is not None:
            raise error

    async def _record_executor_calls(self) -> None:
        """Keep, as one `executor_calls` custom entry, how long the calls to the
        executor process took to be answered, by method (`_executor_calls_data`).
        A failure is logged, not raised: it must not stop the close."""
        data = self._executor_calls_data()
        if data is None:
            return
        try:
            await self.append_custom_entry(EXECUTOR_CALLS_NAMESPACE, data)
        except Exception:
            _logger.warning("could not record the executor's call times", exc_info=True)

    def _executor_calls_data(self) -> dict[str, JSONValue] | None:
        """The `executor_calls` entry's data for this session's workspace.

        None for a workspace in this process, one that made no call, and a
        session that has written nothing yet: one left idle leaves no file, in
        either placement, and the daemon's handshake is no reason to make one.
        """
        times = getattr(self._workspace, "call_times", None)
        if not isinstance(times, CallTimes) or not times.methods:
            return None
        if self._pending_initial_entries:
            return None
        return {
            "methods": cast(JSONValue, times.summary()),
            "restarts": int(getattr(self._workspace, "restarts", 0) or 0),
        }

    def handle_command(self, text: str) -> CommandResult:
        """Handle coding-session slash commands.

        Prompt-template slash commands are expansion directives, so they remain
        unhandled here and flow through `prompt()` for on-the-fly replacement.
        """
        if expand_prompt_template_command(text, self._prompt_templates) is not None:
            return CommandResult(handled=False)
        return self._command_registry.execute(self, text)

    def ensure_session_indexed(self) -> None:
        """Persist pending session metadata and add this session to the resume index."""
        if self._config.session_id is None or self._config.session_manager is None:
            return
        if self._config.session_manager.get_session(self._config.session_id) is None:
            self._config.session_manager.create_session(
                cwd=self.cwd,
                model=self.model,
                provider_name=self.provider_name,
                inference_provider=self._inference_provider,
                inference_provider_mode=self._inference_provider_mode,
                session_id=self._config.session_id,
                workspace=self._workspace_descriptor,
            )
        self._config = replace(self._config, index_on_first_persist=False)
        self._ensure_session_file_initialized()

    def expand_prompt_text(self, text: str) -> str:
        """Expand prompt text using loaded markdown resources."""
        expanded_prompt = expand_prompt_template_command(text, self._prompt_templates)
        if expanded_prompt is not None:
            return expanded_prompt
        expanded_skill = expand_skill_command(
            text,
            self._skills,
            host_files_unreadable=self._config.workspace_placement == "sandbox",
        )
        return expanded_skill if expanded_skill is not None else text

    async def run_terminal_command(
        self,
        command: str,
        *,
        add_to_context: bool,
    ) -> TerminalCommandResult:
        """Run a shell command in the session cwd, optionally adding output to context."""
        normalized_command = command.strip()
        if not normalized_command:
            raise ValueError("Terminal command cannot be empty")

        bash_tool = create_bash_tool(
            workspace=self._workspace,
            shell_command_prefix=self._config.shell_command_prefix,
            # The user typed this and can interrupt it; only the model's calls
            # need a bound to get control back.
            default_timeout=None,
            hints=self.model_hints,
            env=lambda: self.tool_env,
            # The user wrote the command, so there is no model to remind.
            asks_for_description=False,
        )
        result = self._buffer_result(
            await bash_tool.execute("terminal-command", {"command": normalized_command}),
            output_window=bash_tool.output_window,
        )
        exit_code = None
        if isinstance(result.details, dict):
            raw_exit_code = result.details.get("exit_code")
            exit_code = raw_exit_code if isinstance(raw_exit_code, int) else None

        if add_to_context:
            await self._idle_cache.wait_for_commit()
            await self._flush_pending_message_writes(context=self._diagnostic_context())
            context_message = UserMessage(
                content=_terminal_command_context_message(
                    normalized_command,
                    result.text,
                )
            )
            self._harness.append_message(context_message)
            self._invalidate_context_usage_cache()
            await self._persist_message(context_message)

        return TerminalCommandResult(
            command=normalized_command,
            output=result.text,
            exit_code=exit_code,
            ok=exit_code == 0,
            added_to_context=add_to_context,
        )

    @property
    def prompt_prefixes(self) -> tuple[PromptPrefix, ...]:
        """The prefixes that send a prompt elsewhere than the model: `!` first,
        then those extensions registered."""
        return (TERMINAL_COMMAND_PREFIX, *self._extension_runtime.prompt_prefixes)

    async def run_prompt_prefix(
        self, prefix: str, text: str, *, private: bool
    ) -> PromptPrefixResult:
        """Run a prompt typed with an extension's prefix.

        The answer holds the messages the prefix's handler added to the
        conversation, for a frontend to show at once, and its notice. `!` has
        its own call, `run_terminal_command`. Raises `KeyError` for a prefix no
        extension registered.
        """
        registered = {entry.prefix: entry for entry in self._extension_runtime.prompt_prefixes}
        declared = registered[prefix]
        if self._harness.is_running and not declared.runs_during_run:
            return PromptPrefixResult(
                notice=f"A prompt starting with {prefix} runs when the agent is idle.", ok=False
            )
        notice = await self._extension_runtime.run_prompt_prefix(
            PrefixedPrompt(prefix=prefix, text=text, private=private)
        )
        messages = self._take_unshown_appends()
        return PromptPrefixResult(messages=messages, notice=notice, ok=notice is None)

    async def complete_prompt_prefix(
        self, prefix: str, text: str, cursor: int
    ) -> PromptCompletion | None:
        """Complete `text`, typed after an extension's prefix, at `cursor`.

        None when the prefix does not complete; `!` completes in the frontend,
        from the workspace's file index.
        """
        return await self._extension_runtime.complete_prompt_prefix(prefix, text, cursor)

    async def prompt(
        self,
        content: str,
        *,
        streaming_behavior: StreamingBehavior | None = None,
        source: Literal["interactive", "extension"] = "interactive",
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        prepared: bool = False,
    ) -> AsyncIterator[CodingSessionEvent]:
        """Append a user prompt, run the agent, and persist new messages.

        ``custom_type``/``details`` attach custom-message render metadata to the
        appended ``UserMessage`` (used when an extension delivers a custom
        message that starts an idle session's turn). ``source`` marks who
        initiated the turn for the `input` hook (``"extension"`` when an
        extension started it, ``"interactive"`` otherwise).

        ``prepared=True`` says ``content`` is the ``prepared_text`` of a
        refused ``queue_prompt``: the `input` hooks and prompt expansion have
        already run on it, so both are skipped. Everything else is the same.
        """
        context = self._diagnostic_context()
        expanded_content: str | None = content
        if not prepared:
            expanded_content = await self._prepare_prompt_input(
                content, source=source, streaming_behavior=streaming_behavior, context=context
            )
        # What an `input` hook added to the conversation, it is shown now.
        for message in self._take_unshown_appends():
            yield MessageStartEvent(message=message)
            yield MessageEndEvent(message=message)
        if expanded_content is None:
            await self._save_appends()
            return

        if self._harness.is_running:
            if streaming_behavior is not None:
                yield await self._queue_for_running_agent(
                    expanded_content, streaming_behavior=streaming_behavior, source=source
                )
                return
            raise RuntimeError(
                "CodingSession is already running; pass streaming_behavior to queue a message."
            )

        self._settle_hooks_abandoned = False
        await self._stop_background_requests()
        await self._flush_pending_message_writes(context=context)
        await self._commit_preview()
        await self._refresh_runtime_model_limits()
        await self._try_auto_compact(context=context, phase="auto_compact_before_prompt")
        # id() values can be reused once earlier message objects are freed.
        self._ended_message_ids.clear()
        self._persisted_message_ids.clear()
        events: AsyncIterator[AgentEvent] | None = None
        settled_event: AgentSettledEvent | None = None
        # A run that starts with no user message in the conversation is the one
        # that names the session, whatever else it delivers.
        first_run = not any(isinstance(message, UserMessage) for message in self._harness.messages)
        first_user_text: str | None = None
        run_completed = False
        overflow_message: AssistantMessage | None = None
        route_failure_message: AssistantMessage | None = None
        try:
            prompt_message: AgentMessage
            if custom_type is not None:
                prompt_message = CustomMessage(
                    custom_type=custom_type,
                    content=expanded_content,
                    display=True,
                    details=details,
                )
            else:
                prompt_message = UserMessage(content=expanded_content)
            self._record_message_origin(prompt_message, delivery="prompt", source=source)
            self._guard_requests()
            events = self._harness.prompt_message(prompt_message)
            self._invalidate_context_usage_cache()
            async for event in events:
                if (
                    isinstance(event, MessageEndEvent)
                    and first_user_text is None
                    and isinstance(event.message, UserMessage)
                ):
                    first_user_text = event.message.text
                if isinstance(event, ToolExecutionEndEvent):
                    self._invalidate_context_usage_cache()
                if (
                    isinstance(event, MessageEndEvent)
                    and isinstance(event.message, AssistantMessage)
                    and event.message.stop_reason == "error"
                ):
                    self._last_diagnostic_log_path = self._diagnostic_logger.log_assistant_error(
                        context=context,
                        phase="agent_loop",
                        message=event.message,
                    )
                    if is_context_overflow_error(event.message):
                        overflow_message = event.message
                        self._learn_stated_context_window(event.message)
                    elif self._should_auto_failover_huggingface_route(event.message):
                        route_failure_message = event.message
                if isinstance(event, AgentEndEvent):
                    yield SessionAgentEndEvent(
                        messages=event.messages,
                        will_retry=(
                            overflow_message is not None or route_failure_message is not None
                        ),
                    )
                else:
                    yield event
                async for signal in self._signals_after(event):
                    yield signal
                if (
                    isinstance(event, MessageEndEvent)
                    and isinstance(event.message, AssistantMessage)
                    and event.message.stop_reason not in ("error", "aborted")
                ):
                    # Last, so that a server slow to say does not hold the answer back.
                    await self._learn_served_window_after_answer()
            if overflow_message is not None:
                session_event_1 = CompactionStartEvent(reason="overflow")
                await self._extension_runtime.emit_event(session_event_1)
                yield session_event_1
                compacted = await self._try_overflow_compact(context=context)
                compaction_end = CompactionEndEvent(
                    reason="overflow",
                    result=None,
                    aborted=not compacted,
                    will_retry=compacted,
                    error_message=None if compacted else "Overflow compaction failed",
                )
                await self._extension_runtime.emit_event(compaction_end)
                yield compaction_end
                if compacted:
                    retry_start = AutoRetryStartEvent(
                        attempt=1,
                        max_attempts=1,
                        delay_ms=0,
                        error_message=overflow_message.error_message or "Context overflow",
                    )
                    await self._extension_runtime.emit_event(retry_start)
                    yield retry_start
                    self._guard_requests()
                    events = self._harness.continue_()
                    self._invalidate_context_usage_cache()
                    overflow_retry_error: str | None = None
                    async for retry_event in events:
                        if isinstance(retry_event, ToolExecutionEndEvent):
                            self._invalidate_context_usage_cache()
                        if (
                            isinstance(retry_event, MessageEndEvent)
                            and isinstance(retry_event.message, AssistantMessage)
                            and retry_event.message.stop_reason in {"error", "aborted"}
                        ):
                            overflow_retry_error = (
                                retry_event.message.error_message or "Provider request aborted"
                            )
                            if retry_event.message.stop_reason == "error":
                                self._last_diagnostic_log_path = (
                                    self._diagnostic_logger.log_assistant_error(
                                        context=context,
                                        phase="agent_loop_retry",
                                        message=retry_event.message,
                                    )
                                )
                        if isinstance(retry_event, AgentEndEvent):
                            yield SessionAgentEndEvent(
                                messages=retry_event.messages,
                                will_retry=False,
                            )
                        else:
                            yield retry_event
                        async for signal in self._signals_after(retry_event):
                            yield signal
                    session_event_4 = AutoRetryEndEvent(
                        success=overflow_retry_error is None,
                        attempt=1,
                        final_error=overflow_retry_error,
                    )
                    await self._extension_runtime.emit_event(session_event_4)
                    yield session_event_4
            elif route_failure_message is not None:
                async for failover_event in self._run_huggingface_route_failover(context=context):
                    yield failover_event
            run_completed = True
        except Exception as exc:
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase="agent_loop",
                exc=exc,
            )
            raise
        finally:
            self._unguard_requests()
            try:
                await self._reconcile_run_persistence(events, context=context)
            finally:
                if events is not None:
                    settled_event = await self._settle_run()
                    self._idle_cache.arm()
                if first_run and first_user_text is not None:
                    if run_completed:
                        self._start_auto_naming(first_user_text, context=context)
                    else:
                        # The first reply did not finish, but the question was
                        # kept: name the session from it.
                        await self._name_from_first_message(first_user_text, context=context)
        if settled_event is not None:
            yield settled_event

    async def queue_prompt(
        self,
        content: str,
        *,
        streaming_behavior: StreamingBehavior,
        source: Literal["interactive", "extension"] = "interactive",
        prepared: bool = False,
    ) -> QueuePromptResult:
        """Queue a message for the running agent; never start a turn.

        The result is ``queued``, ``handled`` (an `input` hook consumed the
        message) or ``refused`` (no run would deliver it, so the caller still
        owns the message): the agent is not running, or it is at the end of a
        run and reads its queues no more. The agent can stop while the hooks
        are awaited. A
        refusal then carries ``prepared_text``, the text after the hooks and
        prompt expansion. Pass that with ``prepared=True`` to this method or to
        ``prompt``; sending the original again would run the hooks twice on one
        message.

        ``prompt`` with a ``streaming_behavior`` queues too, but when the agent
        is not running it runs a whole turn instead. A frontend that calls it
        from an input handler cannot rule that out beforehand, because of the
        same wait on the hooks. It also queues with a running agent that reads
        its queues no more, where this method refuses.
        """
        if not self._harness.delivers_queued_messages:
            return QueuePromptResult("refused", prepared_text=content if prepared else None)
        prepared_text = content
        if not prepared:
            hooked_text = await self._prepare_prompt_input(
                content,
                source=source,
                streaming_behavior=streaming_behavior,
                context=self._diagnostic_context(),
            )
            if hooked_text is None:
                return QueuePromptResult("handled")
            if not self._harness.delivers_queued_messages:
                return QueuePromptResult("refused", prepared_text=hooked_text)
            prepared_text = hooked_text
        await self._queue_for_running_agent(
            prepared_text, streaming_behavior=streaming_behavior, source=source
        )
        return QueuePromptResult("queued")

    async def _prepare_prompt_input(
        self,
        content: str,
        *,
        source: Literal["interactive", "extension"],
        streaming_behavior: StreamingBehavior | None,
        context: AgentCallDiagnosticContext,
    ) -> str | None:
        """Run `input` hooks and expand the text; None when a hook handled it."""
        input_outcome = await self._extension_runtime.run_input_hooks(
            content, source=source, streaming_behavior=streaming_behavior
        )
        if input_outcome.handled:
            if input_outcome.message:
                self._extension_runtime.ui.notify(input_outcome.message)
            return None
        try:
            return self.expand_prompt_text(input_outcome.text)
        except ResourceError:
            raise
        except Exception as exc:
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase="expand_prompt",
                exc=exc,
            )
            raise

    async def _queue_for_running_agent(
        self,
        expanded_content: str,
        *,
        streaming_behavior: StreamingBehavior,
        source: Literal["interactive", "extension"],
    ) -> QueueUpdateEvent:
        """Queue an expanded message with the running agent and announce the queue."""
        message = UserMessage(content=expanded_content)
        self._record_message_origin(message, delivery=streaming_behavior, source=source)
        if streaming_behavior == "steer":
            self._harness.steer_message(message)
        else:
            self._harness.follow_up_message(message)
        event = self.queue_update_event()
        await self._extension_runtime.emit_event(event)
        return event

    async def continue_(self) -> AsyncIterator[CodingSessionEvent]:
        """Continue the agent from restored state and persist new messages."""
        context = self._diagnostic_context()
        self._settle_hooks_abandoned = False
        await self._flush_pending_message_writes(context=context)
        await self._refresh_runtime_model_limits()
        await self._stop_background_requests()
        await self._try_auto_compact(context=context, phase="auto_compact_before_continue")
        # id() values can be reused once earlier message objects are freed.
        self._ended_message_ids.clear()
        self._persisted_message_ids.clear()
        events: AsyncIterator[AgentEvent] | None = None
        settled_event: AgentSettledEvent | None = None
        route_failure_message: AssistantMessage | None = None
        try:
            self._guard_requests()
            events = self._harness.continue_()
            self._invalidate_context_usage_cache()
            async for event in events:
                if isinstance(event, ToolExecutionEndEvent):
                    self._invalidate_context_usage_cache()
                if (
                    isinstance(event, MessageEndEvent)
                    and isinstance(event.message, AssistantMessage)
                    and event.message.stop_reason == "error"
                ):
                    self._last_diagnostic_log_path = self._diagnostic_logger.log_assistant_error(
                        context=context,
                        phase="agent_loop",
                        message=event.message,
                    )
                    if self._should_auto_failover_huggingface_route(event.message):
                        route_failure_message = event.message
                if isinstance(event, AgentEndEvent):
                    yield SessionAgentEndEvent(
                        messages=event.messages,
                        will_retry=route_failure_message is not None,
                    )
                else:
                    yield event
                async for signal in self._signals_after(event):
                    yield signal
            if route_failure_message is not None:
                async for failover_event in self._run_huggingface_route_failover(context=context):
                    yield failover_event
        except Exception as exc:
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase="agent_loop",
                exc=exc,
            )
            raise
        finally:
            self._unguard_requests()
            try:
                await self._reconcile_run_persistence(events, context=context)
            finally:
                if events is not None:
                    settled_event = await self._settle_run()
                    self._idle_cache.arm()
        if settled_event is not None:
            yield settled_event

    async def _settle_run(self) -> AgentSettledEvent | None:
        """Run the `agent_settled` hooks of a started run, unless abandoned."""
        if self._settle_hooks_abandoned:
            return None
        # A task of their own, so that the hooks can be stopped without
        # cancelling the caller, which may be saving the run's messages.
        # Cancelling the caller still stops them, as it does any awaited task.
        task = asyncio.create_task(self._dispatch_agent_settled(), name="tau-agent-settled")
        self._settle_task = task
        try:
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                # The caller was cancelled, not the hooks. That must stay
                # distinct from abandoning them, or a caller cancelled after
                # an abandon would carry on as if it had not been.
                task.cancel()
                await asyncio.wait({task})
                if not task.cancelled():
                    task.exception()
                raise
        finally:
            self._settle_task = None
        if task.cancelled():
            if self._settle_hooks_abandoned:
                return None
            raise asyncio.CancelledError
        return task.result()

    def abandon_settle_hooks(self) -> None:
        """Stop waiting for the `agent_settled` hooks of the run that is ending.

        For a frontend whose user interrupts again while an interrupted run
        finishes. Hooks that are running are cancelled and ones that have not
        started are skipped, so a hook that never returns cannot keep the
        session. Stopping the agent and saving the run's messages go on to the
        end: cancelling the task that reads ``prompt`` would cut those short
        instead, wherever they happened to be.
        """
        self._settle_hooks_abandoned = True
        if self._settle_task is not None:
            self._settle_task.cancel()

    async def _dispatch_agent_settled(self) -> AgentSettledEvent:
        """Dispatch and return the final session event for one started run."""
        event = AgentSettledEvent()
        await self._extension_runtime.emit_event(event)
        return event

    def _diagnostic_context(self) -> AgentCallDiagnosticContext:
        return AgentCallDiagnosticContext(
            provider_name=self._provider_name,
            model=self.model,
            cwd=self.cwd,
            session_id=self.session_id,
            run_id=new_agent_call_run_id(),
        )

    async def _persist_active_tool_history_repairs(self) -> ToolHistoryRepair | None:
        """Stage or append one complete repair branch for malformed history."""
        plan = _tool_history_repair_plan(
            self._state.messages,
            context_entry_ids=self._state.context_entry_ids,
            entries=self._state.entries,
        )
        if plan is None:
            return None

        parent_id, suffix, repair = plan
        active_model = self._state.model
        active_thinking_level = self._state.thinking_level
        active_entries = self._state.entries
        parent_index = next(
            (index for index, entry in enumerate(active_entries) if entry.id == parent_id),
            -1,
        )
        custom_entries = [
            entry
            for entry in active_entries[parent_index + 1 :]
            if isinstance(entry, CustomEntry) and entry.namespace != "tau.session-history-repair"
        ]
        staged: list[SessionEntry] = [
            CustomEntry(
                parent_id=parent_id,
                namespace="tau.session-history-repair",
                data={"version": 1, **repair.diagnostic_data()},
            )
        ]
        parent_id = staged[-1].id
        for message in suffix:
            entry = _session_entry_for_message(parent_id=parent_id, message=message)
            staged.append(entry)
            parent_id = entry.id
        if active_model is not None:
            model_entry = ModelChangeEntry(
                parent_id=parent_id,
                model=active_model,
                provider=self.provider_name,
            )
            staged.append(model_entry)
            parent_id = model_entry.id
        thinking_entry = ThinkingLevelChangeEntry(
            parent_id=parent_id,
            thinking_level=active_thinking_level,
        )
        staged.append(thinking_entry)
        parent_id = thinking_entry.id
        for custom_entry in custom_entries:
            copied_entry = CustomEntry(
                parent_id=parent_id,
                namespace=custom_entry.namespace,
                data=custom_entry.data,
            )
            staged.append(copied_entry)
            parent_id = copied_entry.id
        if self._config.defer_authoritative_writes:
            self._prepared_entries.extend(staged)
            self._last_parent_id = parent_id
            replay_entries = [*self._state.entries, *staged]
            self._state = SessionState.from_entries(replay_entries, leaf_id=parent_id)
        else:
            await self._append_session_batch(staged)
            self._last_parent_id = parent_id
            await self._refresh_persisted_state(leaf_id=parent_id)
        self._harness.replace_messages(self._state.messages)
        self._invalidate_context_usage_cache()
        return repair

    def _attach_harness_listener(self) -> None:
        """(Re-)attach the session's own listener to the current harness.

        It subscribes to harness events rather than running in the event
        consumer, which the TUI tears down on interrupt. It attaches before the
        extension runtime does, so extensions see `turn_end` with the session's
        follow-up already queued.
        """
        if self._harness_unsubscribe is not None:
            self._harness_unsubscribe()
            self._harness_unsubscribe = None
        # Command-only tests construct sessions with stub harnesses.
        subscribe = getattr(self._harness, "subscribe", None)
        if subscribe is not None:
            self._harness_unsubscribe = subscribe(self._on_harness_event)

    async def _on_harness_event(self, event: AgentEvent) -> None:
        self._keep_follow_ups(event)
        if isinstance(event, MessageEndEvent):
            self._ended_message_ids.add(id(event.message))
            await self._persist_message(event.message)

    async def _persist_message(self, message: AgentMessage) -> None:
        """Persist one completed message at the active branch tip, idempotently.

        Message lifecycle events are the durable-message boundary. A stable entry
        id lets a retry recognize an append that reached disk before raising.
        Only retries pay for a full-file read.
        """
        message_id = id(message)
        pending = self._pending_message_writes.get(message_id)
        is_retry = pending is not None
        if pending is None:
            origin = self._message_origins.pop(message_id, None)
            entry = _session_entry_for_message(
                parent_id=self._last_parent_id,
                message=message,
                delivery=None if origin is None else origin[1],
                source=None if origin is None else origin[2],
            )
            pending = _PendingMessageWrite(message=message, entry=entry)
            self._pending_message_writes[message_id] = pending

        durable_ids = (
            {entry.id for entry in await self._read_session_entries()} if is_retry else frozenset()
        )
        if pending.entry.id not in durable_ids:
            await self._append_session_entry(pending.entry)
        self._last_parent_id = pending.entry.id
        self._index_on_first_message()

        await self._refresh_persisted_state(leaf_id=self._last_parent_id)
        self._persisted_message_ids.add(message_id)
        self._pending_message_writes.pop(message_id, None)
        self._invalidate_context_usage_cache()

    async def _reconcile_run_persistence(
        self,
        events: AsyncIterator[AgentEvent] | None,
        *,
        context: AgentCallDiagnosticContext,
    ) -> None:
        """Close a run and retry failed persists still present in the transcript.

        The loop appends completed messages before publishing ``message_end``.
        Match by identity so an interrupted write can be retried without
        persisting unrelated or already committed messages.
        """
        if events is not None:
            aclose = getattr(events, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()
        # A consumer that stopped reading before agent_end left the run's
        # follow-up to a cut-off reply queued; it would read as the user's.
        self._drop_undelivered_nudge()
        for message in self._harness.messages:
            message_id = id(message)
            if (
                message_id in self._ended_message_ids
                and message_id not in self._persisted_message_ids
            ):
                # Runs in a finally: a repeat failure must not mask cancellation.
                try:
                    await self._persist_message(message)
                except Exception as exc:  # noqa: BLE001 - preserve cancellation
                    self._log_persistence_failure(context=context, exc=exc)
        self._ended_message_ids.clear()
        self._persisted_message_ids.clear()

    async def _flush_pending_message_writes(self, *, context: AgentCallDiagnosticContext) -> None:
        """Finish earlier partial writes before another storage-dependent action."""
        await self._save_appends()
        harness_message_ids = {id(message) for message in self._harness.messages}
        for pending in tuple(self._pending_message_writes.values()):
            if id(pending.message) not in harness_message_ids:
                self._harness.append_message(pending.message)
                harness_message_ids.add(id(pending.message))
            try:
                await self._persist_message(pending.message)
            except Exception as exc:
                self._log_persistence_failure(context=context, exc=exc)
                raise

    def _log_persistence_failure(
        self, *, context: AgentCallDiagnosticContext, exc: BaseException
    ) -> None:
        with suppress(Exception):
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase="session_persistence_reconcile",
                exc=exc,
            )

    def _invalidate_context_usage_cache(self) -> None:
        """Mark context accounting dirty after transcript/system/tool changes."""
        self._context_usage_cache = None

    async def _refresh_persisted_state(self, *, leaf_id: str | None) -> None:
        entries = await self._read_session_entries()
        self._state = SessionState.from_entries(entries, leaf_id=leaf_id)
        if self._config.session_id is not None and self._config.session_manager is not None:
            self._config.session_manager.touch_session(
                self._config.session_id,
                model=self.model,
                provider_name=self.provider_name,
                inference_provider=self._inference_provider,
                inference_provider_mode=self._inference_provider_mode,
                preserve_inference_provider=False,
                cwd=self.cwd,
                workspace=self._workspace_descriptor,
            )

    async def recall_branch(self) -> RecalledBranch:
        """The current branch with stable `#N` references, for the history tool.

        Read from the session file rather than the in-memory context, so entries
        a compaction dropped are still there. An answer is held to the inline
        limit, so it is never windowed after it is made.
        """
        file_entries = await self._read_session_entries()
        return RecalledBranch(
            numbered_branch(file_entries, self._state.entries),
            self.outputs_dir,
            max_chars=min(REFS_MAX_CHARS, self._buffer_limits().inline_chars),
        )

    async def _read_session_entries(self) -> list[SessionEntry]:
        """Read stored entries, detaching roots imported from external history."""
        return _detach_missing_parents(await self._config.storage.read_all())

    async def _commit_prepared_entries(self) -> None:
        """Durably commit the staged startup/repair batch exactly once."""
        if not self._config.defer_authoritative_writes:
            return
        durable_ids = {entry.id for entry in await self._config.storage.read_all()}
        missing = tuple(entry for entry in self._prepared_entries if entry.id not in durable_ids)
        if missing:
            append_batch = getattr(self._config.storage, "append_batch", None)
            if append_batch is None:
                # Compatibility storage implementations predate the atomic
                # batch contract.  Production storage always takes this path.
                for entry in missing:
                    await self._config.storage.append(entry)
            else:
                await append_batch(missing)
        self._pending_initial_entries = ()
        self._prepared_entries.clear()
        self._config = replace(self._config, defer_authoritative_writes=False)

    async def _append_session_entry(self, entry: SessionEntry) -> None:
        """Append one durable entry after flushing deferred session metadata."""
        await self._ensure_session_initialized()
        await self._config.storage.append(entry)

    async def _append_session_batch(self, entries: Sequence[SessionEntry]) -> None:
        """Append entries as one storage transaction, with legacy fallback."""
        await self._ensure_session_initialized()
        append_batch = getattr(self._config.storage, "append_batch", None)
        if append_batch is None:
            for entry in entries:
                await self._config.storage.append(entry)
            return
        await append_batch(tuple(entries))

    async def _close_replaced_provider(self, provider: ModelProvider) -> None:
        """Close a Tau-owned provider once after a committed publication."""
        if provider not in self._owned_providers:
            return
        self._owned_providers.remove(provider)
        close = getattr(provider, "aclose", None)
        if close is not None:
            await close()

    async def _ensure_session_initialized(self) -> None:
        if self._config.defer_authoritative_writes and self._prepared_entries:
            await self._commit_prepared_entries()
            return
        if not self._pending_initial_entries:
            return
        await self._write_pending_initial_entries()

    async def _write_pending_initial_entries(self) -> None:
        durable_ids = {entry.id for entry in await self._config.storage.read_all()}
        missing = tuple(
            entry for entry in self._pending_initial_entries if entry.id not in durable_ids
        )
        if missing:
            append_batch = getattr(self._config.storage, "append_batch", None)
            if append_batch is not None:
                await append_batch(missing)
            else:
                for entry in missing:
                    await self._config.storage.append(entry)
        self._pending_initial_entries = ()

    def _ensure_session_file_initialized(self) -> None:
        if not self._pending_initial_entries:
            return
        for entry in self._pending_initial_entries:
            _append_session_entry_sync(self._config.storage, entry)
        self._pending_initial_entries = ()

    def _record_session_index_diagnostic(self, exc: BaseException) -> None:
        self._resource_diagnostics = (
            *self._resource_diagnostics,
            ResourceDiagnostic(
                kind="session-index",
                message=f"Session index needs repair: {type(exc).__name__}",
                severity="warning",
            ),
        )

    def _index_on_first_message(self) -> None:
        """Make a session that was waiting for a message resumable."""
        if not self._config.index_on_first_persist:
            return
        try:
            self._index_current_session()
        except Exception as exc:  # index is a rebuildable cache, not authority
            self._record_session_index_diagnostic(exc)
            return
        self._config = replace(self._config, index_on_first_persist=False)

    def _index_current_session(self) -> None:
        if self._config.session_id is None or self._config.session_manager is None:
            return
        existing = self._config.session_manager.get_session(self._config.session_id)
        if existing is not None:
            return
        self._config.session_manager.create_session(
            cwd=self.cwd,
            model=self.model,
            provider_name=self.provider_name,
            inference_provider=self._inference_provider,
            inference_provider_mode=self._inference_provider_mode,
            session_id=self._config.session_id,
            workspace=self._workspace_descriptor,
        )

    async def _try_auto_compact(
        self,
        *,
        context: AgentCallDiagnosticContext,
        phase: str,
    ) -> bool:
        try:
            return await self._maybe_auto_compact()
        except Exception as exc:  # noqa: BLE001 - automatic compaction must not lose a turn
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase=phase,
                exc=exc,
            )
            return False

    async def _try_overflow_compact(
        self,
        *,
        context: AgentCallDiagnosticContext,
    ) -> bool:
        try:
            plan = self._recent_preserving_compaction_plan()
            if plan is None:
                return False
            tokens_before = self.context_token_estimate
            # The context already overflowed: it cannot be re-sent with a request
            # added, so the summary request stops where the summarized range does.
            generated = await self._generate_compaction_summary(plan, send_kept_tail=False)
            await self._append_compaction(
                generated.text,
                first_kept_entry_id=plan.first_kept_entry_id,
                tokens_before=tokens_before,
                usage=generated.usage,
                provider=generated.provider,
                model=generated.model,
                response_provider=generated.response_provider,
                index=generated.index,
            )
            return True
        except Exception as exc:  # noqa: BLE001 - the original overflow remains visible
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase="overflow_compact",
                exc=exc,
            )
            return False

    def _start_auto_naming(
        self, first_message: str, *, context: AgentCallDiagnosticContext
    ) -> None:
        """Name the session in the background, after its first run has settled.

        The next prompt, continue, compaction, reload, session switch or close
        stops the request first (`_stop_auto_naming`), so naming never holds the
        provider while the user is waiting on it.
        """
        if self._auto_naming is not None or not self._should_auto_name_session():
            return
        self._auto_naming = _AutoNaming(
            task=asyncio.create_task(
                self._try_auto_name_session(first_message, context=context),
                name="tau-auto-name-session",
            ),
            first_message=first_message,
            session_id=self._config.session_id,
            manager=self._config.session_manager,
            context=context,
        )

    async def _stop_background_requests(self) -> None:
        """Stop what the session sends on its own while it waits.

        The idle prompt-cache timer and a naming request still going: a run, a
        compaction, a reload or a session switch is about to change what they
        were sent for.
        """
        await self._idle_cache.disarm()
        await self._stop_auto_naming()

    async def _stop_auto_naming(self) -> None:
        """Stop a naming request that is still going and use the fallback name."""
        naming = self._auto_naming
        self._auto_naming = None
        if naming is None or naming.task.done():
            return
        # Named here, not in the task: a task cancelled before its first step
        # never runs any of its code.
        persisted = self._persist_fallback_name(
            naming.first_message,
            session_id=naming.session_id,
            manager=naming.manager,
            context=naming.context,
        )
        naming.task.cancel()
        await asyncio.wait({naming.task})
        if persisted is not None:
            await self._extension_runtime.emit_event(SessionInfoChangedEvent(name=persisted))

    async def wait_for_session_name(self, *, timeout: float | None = None) -> None:
        """Wait for the naming request started after the first run, if any.

        Print mode waits for it before closing, so a one-shot session is named
        as an interactive one is. After `timeout` seconds the request is stopped
        and the fallback name is used.
        """
        naming = self._auto_naming
        if naming is None:
            return
        done, _pending = await asyncio.wait({naming.task}, timeout=timeout)
        if not done:
            await self._stop_auto_naming()

    async def _name_from_first_message(
        self, first_message: str, *, context: AgentCallDiagnosticContext
    ) -> None:
        persisted = self._persist_fallback_name(
            first_message,
            session_id=self._config.session_id,
            manager=self._config.session_manager,
            context=context,
        )
        if persisted is not None:
            await self._extension_runtime.emit_event(SessionInfoChangedEvent(name=persisted))

    def _persist_fallback_name(
        self,
        first_message: str,
        *,
        session_id: str | None,
        manager: SessionManager | None,
        context: AgentCallDiagnosticContext,
    ) -> str | None:
        """Name the session from its first message; never raises."""
        try:
            return self._persist_auto_name(
                _fallback_session_name(first_message), session_id=session_id, manager=manager
            )
        except Exception as exc:  # noqa: BLE001 - naming must not interrupt the session
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase="auto_name_session",
                exc=exc,
            )
            return None

    async def _try_auto_name_session(
        self,
        first_message: str,
        *,
        context: AgentCallDiagnosticContext,
    ) -> None:
        # Bind the naming result to the session that requested it: a late
        # result must not rename a session adopted since.
        bound_session_id = self._config.session_id
        bound_manager = self._config.session_manager
        title: str | None = None
        try:
            title = await self._generate_session_name()
        except Exception as exc:  # noqa: BLE001 - naming must not interrupt the session
            self._last_diagnostic_log_path = self._diagnostic_logger.log_exception(
                context=context,
                phase="auto_name_session",
                exc=exc,
            )
        persisted = self._persist_auto_name(
            title or _fallback_session_name(first_message),
            session_id=bound_session_id,
            manager=bound_manager,
        )
        if persisted is not None:
            await self._extension_runtime.emit_event(SessionInfoChangedEvent(name=persisted))

    def _persist_auto_name(
        self,
        title: str | None,
        *,
        session_id: str | None,
        manager: SessionManager | None,
    ) -> str | None:
        if title is None or session_id is None or manager is None:
            return None
        if self._config.session_id != session_id or self._config.session_manager is not manager:
            # The session was replaced while naming ran; drop the stale result
            # instead of retitling the adopted session.
            return None
        return self._persist_session_name(title, only_if_unnamed=True, index_if_missing=False)

    def _should_auto_name_session(self) -> bool:
        if self._config.session_id is None or self._config.session_manager is None:
            return False
        record = self._config.session_manager.get_session(self._config.session_id, cwd=self.cwd)
        return not self._remember_session_title(self._config.session_id, record)

    async def _generate_session_name(self) -> str | None:
        """Ask the conversation itself for its name, or None when it cannot.

        Like `_continuation_summary`, the request is the one the agent loop
        would send next (same system prompt, tools, messages and cache
        lifetime) plus one user message, so the conversation is read from the
        prompt cache. The question and its answer are never added to the
        conversation or saved. None when that does not fit the window or the
        reply calls a tool.
        """
        system = self._harness.config.system
        tools = list(self._harness.config.tools)
        messages = provider_context(
            [*self._harness.messages, UserMessage(content=SESSION_NAME_REQUEST)]
        )
        needed = estimate_context_tokens(
            system=system,
            messages=tuple(messages),
            tools=tuple(tools),
            chars_per_token=self._context_chars_per_token(),
        )
        if needed + SESSION_NAME_OUTPUT_TOKENS > self.context_window_tokens:
            return None
        final: AssistantMessage | None = None
        # This request carries the run's tools and goes past the run's guard,
        # so it is marked with the session's switch here.
        with (
            long_lived_conversation(self._config.long_lived),
            cutting_looping_tool_arguments(self._reasoning_guard.enabled),
        ):
            async for event in self._harness.config.provider.stream_response(
                model=self.model,
                system=system,
                messages=messages,
                tools=tools,
                session_id=self._config.session_id,
            ):
                if isinstance(event, AssistantDoneEvent):
                    final = event.message
                elif isinstance(event, AssistantErrorEvent):
                    raise RuntimeError(
                        f"Session naming failed: {event.error.error_message or event.reason}"
                    )
        if final is None or final.tool_calls:
            return None
        return _sanitize_session_name(final.text)

    def _provider_is_usable(self, provider: ProviderConfig) -> bool:
        return provider_has_usable_credentials(
            provider,
            credential_reader=self._credential_store,
        )

    def _usable_provider_configs(self) -> tuple[ProviderConfig, ...]:
        if self._provider_settings is None:
            return ()
        return tuple(
            provider
            for provider in self._provider_settings.providers
            if self._provider_is_usable(provider)
        )

    def _over_auto_compact_threshold(self) -> bool:
        threshold = self.auto_compact_token_threshold
        if threshold is None or threshold <= 0:
            return False
        if len(self._state.context_entry_ids) < 2:
            return False
        return self.context_token_estimate > threshold

    async def _maybe_auto_compact(self) -> bool:
        """Compact when the context is over the threshold; run only at a turn start.

        Threshold compaction runs when a prompt or continue is about to start a
        run, and between two turns of a run that is going on
        (`_compact_between_turns`), never after a run ends. After a run the
        user has control: a summary request then would occupy the provider
        while the session looks idle (on a single-slot local server it delays
        the next turn), and would be written before the user's reply to the
        last assistant message exists. Overflow compaction is separate and
        still runs mid-run.
        """
        if not self._over_auto_compact_threshold():
            return False
        plan = self._recent_preserving_compaction_plan()
        if plan is None:
            return False
        await self._compact_with_plan(plan)
        return True

    async def _compact_with_plan(
        self, plan: CompactionPlan, *, on_commit: Callable[[], None] | None = None
    ) -> None:
        """Summarize `plan`'s range and commit it; `on_commit` runs between the two."""
        tokens_before = self.context_token_estimate
        generated = await self._generate_compaction_summary(plan)
        if on_commit is not None:
            on_commit()
        await self._append_compaction(
            generated.text,
            first_kept_entry_id=plan.first_kept_entry_id,
            tokens_before=tokens_before,
            usage=generated.usage,
            provider=generated.provider,
            model=generated.model,
            response_provider=generated.response_provider,
            index=generated.index,
        )
        return None

    async def _generate_compaction_summary(
        self,
        plan: CompactionPlan,
        *,
        custom_instructions: str | None = None,
        send_kept_tail: bool = True,
    ) -> _GeneratedSummary:
        """Summarize a plan's range and extend the index tree with it.

        Asked first as a continuation of the live conversation, so the
        transcript is a prompt-cache read; a separate request is the fallback.
        Without `send_kept_tail` the continuation is only tried without the
        entries the compaction keeps (see `_continuation_summary`).
        Either request also captions the tree's new nodes while their entries
        are in context (see dev-notes/session-recall-and-continuation-compaction.md).
        """
        focus = [
            text
            for text in (custom_instructions, *self._extension_runtime.compaction_instructions)
            if text is not None and text.strip()
        ]
        instructions = "\n\n".join(focus) or None
        recalled = await self.recall_branch()
        branch, outputs_dir = recalled.entries, recalled.outputs_dir
        numbers = {item.entry.id: item.number for item in branch}
        forest = _index_forest(_latest_compaction(branch))
        chapter = build_chapter(
            _summarized_items(branch, self._state.context_entry_ids, plan.first_kept_entry_id),
            outputs_dir=outputs_dir,
        )
        if chapter is not None:
            forest = add_chapter(forest, chapter)
        wanted = uncaptioned(forest)
        # The model sees the index as it will read once captioned: facts stand
        # in for the captions it is about to write.
        index = render_index(forest)
        asks = caption_request(wanted)
        generated: _GeneratedSummary | None = None
        last_ref = _last_ref_before(branch, plan.first_kept_entry_id, numbers)
        if last_ref is not None:
            generated = await self._continuation_summary(
                plan.messages_to_summarize,
                last_ref=last_ref,
                index=index,
                caption_request=asks,
                previous_summary=_starts_with_summary(plan.messages_to_summarize),
                custom_instructions=instructions,
                send_kept_tail=send_kept_tail,
            )
        if generated is None:
            # The continuation is sent what the model saw; this request is
            # sent the messages, so those the model never sees are left out.
            pairs = [
                (message, entry_id)
                for message, entry_id in zip(
                    plan.messages_to_summarize, self._state.context_entry_ids, strict=False
                )
                if not getattr(message, "exclude_from_context", False)
            ]
            summarized_ids = [entry_id for _message, entry_id in pairs]
            refs = [numbers[entry_id] for entry_id in summarized_ids if entry_id in numbers]
            generated = await self._separate_request_summary(
                _without_index(tuple(message for message, _entry_id in pairs)),
                custom_instructions=instructions,
                caption_request=asks,
                refs=refs if len(refs) == len(summarized_ids) else None,
            )
        captions, _rest = parse_captions(generated.text)
        apply_captions(forest, captions)
        return replace(
            generated,
            text=with_compaction_index(
                render_index(forest), _hold_summary_to_budget(_summary_body(generated.text))
            ),
            index=[node.model_dump(mode="json", exclude_defaults=True) for node in forest],
        )

    async def _continuation_summary(
        self,
        summarized: tuple[AgentMessage, ...],
        *,
        last_ref: int,
        index: str,
        caption_request: str,
        previous_summary: bool,
        custom_instructions: str | None,
        send_kept_tail: bool = True,
    ) -> _GeneratedSummary | None:
        """Ask the live conversation for its summary, or None when it cannot.

        The request is the one the agent loop would send next (same system
        prompt, tools, messages and cache lifetime) plus one user message, so
        everything before that message is read from the prompt cache. Tools stay
        in the request: removing them would change the cached prefix.

        When that does not fit the window, the request stops where the
        `summarized` range does: the kept tail is not summarized, and the range
        usually ends where an earlier request ended, so its prefix was cached
        then. None when neither fits, the request fails, or it calls a tool.
        """
        request = UserMessage(
            content=build_continuation_summary_request(
                last_ref=last_ref,
                index=index,
                caption_request=caption_request,
                previous_summary=previous_summary,
                custom_instructions=custom_instructions,
            )
        )
        system = self._harness.config.system
        tools = list(self._harness.config.tools)
        messages: list[AgentMessage] | None = None
        transcripts = (self._harness.messages, summarized) if send_kept_tail else (summarized,)
        for transcript in transcripts:
            candidate = provider_context([*transcript, request])
            needed = estimate_context_tokens(
                system=system,
                messages=tuple(candidate),
                tools=tuple(tools),
                chars_per_token=self._context_chars_per_token(),
            )
            if needed + CONTINUATION_SUMMARY_OUTPUT_TOKENS <= self.context_window_tokens:
                messages = candidate
                break
        if messages is None:
            return None
        final: AssistantMessage | None = None
        try:
            # This request carries the run's tools and goes past the run's
            # guard, so it is marked with the session's switch here.
            with (
                long_lived_conversation(self._config.long_lived),
                cutting_looping_tool_arguments(self._reasoning_guard.enabled),
            ):
                async for event in self._harness.config.provider.stream_response(
                    model=self.model,
                    system=system,
                    messages=messages,
                    tools=tools,
                    session_id=self._config.session_id,
                ):
                    if isinstance(event, AssistantDoneEvent):
                        final = event.message
                    elif isinstance(event, AssistantErrorEvent):
                        return None
        except Exception:  # noqa: BLE001 - the separate request is the fallback
            return None
        if final is None or final.tool_calls:
            return None
        text = _summary_reply_text(final.text, stop_reason=final.stop_reason)
        if not _summary_body(text):
            return None
        return _GeneratedSummary(
            text=text,
            usage=final.usage,
            provider=self.provider_name,
            model=self.model,
            response_provider=final.response_provider,
        )

    async def _separate_request_summary(
        self,
        messages: tuple[AgentMessage, ...],
        *,
        custom_instructions: str | None,
        caption_request: str = "",
        refs: Sequence[int] | None = None,
    ) -> _GeneratedSummary:
        """Summarize `messages` in a request of their own, flattened into one message.

        `refs` are the messages' `#N` references, which the captions are asked
        by; without them the messages are numbered from 1.
        """
        prompt = build_compaction_summary_prompt(
            messages,
            custom_instructions=custom_instructions,
            refs=refs,
        )
        if caption_request:
            numbering = (
                "The <message> entries carry their #N references (ref=#N); caption each "
                "range below from the messages it covers and from earlier captions."
                if refs is not None
                else "The <message> entries are numbered from 1 within this request, "
                "not by the #N ranges below; caption each range from the messages it "
                "most likely covers and from earlier captions."
            )
            prompt += f"\n\n{numbering}\n\n{caption_request}"
        prompt += f"\n\nKeep the whole summary under {COMPACTION_SUMMARY_MAX_CHARS} characters."
        # The summary request has its own prompt, so on a single-slot server it
        # displaces the conversation's cached prefix.
        self._prompt_cache_misses.expect_miss()
        text_parts: list[str] = []
        final_text: str | None = None
        stop_reason: str | None = None
        response_usages: list[Usage] = []
        response_provider: str | None = None
        summary_messages: list[AgentMessage] = [UserMessage(content=prompt)]
        async for event in self._harness.config.provider.stream_response(
            model=self.model,
            system=SUMMARIZATION_SYSTEM_PROMPT,
            messages=summary_messages,
            tools=[],
        ):
            if isinstance(event, TextDeltaEvent):
                text_parts.append(event.delta)
            elif isinstance(event, AssistantDoneEvent):
                final_text = event.message.text
                stop_reason = event.message.stop_reason
                response_usages.append(event.message.usage)
                response_provider = event.message.response_provider
            elif isinstance(event, AssistantErrorEvent):
                raise RuntimeError(
                    f"Compaction summarization failed: {event.error.error_message or event.reason}"
                )

        text = _summary_reply_text(
            final_text if final_text is not None else "".join(text_parts),
            stop_reason=stop_reason,
        )
        if not _summary_body(text):
            raise RuntimeError("Compaction summarization returned an empty summary")
        return _GeneratedSummary(
            text=text,
            usage=sum_usage(response_usages) if response_usages else None,
            provider=self.provider_name,
            model=self.model,
            response_provider=response_provider,
        )

    async def _summarize_branch_messages(
        self,
        messages: tuple[AgentMessage, ...],
        *,
        custom_instructions: str | None = None,
        replace_instructions: bool = False,
    ) -> _GeneratedSummary:
        try:
            result = await summarize_branch_messages_with_model(
                provider=self._harness.config.provider,
                model=self.model,
                messages=messages,
                custom_instructions=custom_instructions,
                replace_instructions=replace_instructions,
            )
        except Exception:
            result = None
        if result is not None:
            summary, usage, response_provider = result
            return _GeneratedSummary(
                text=summary,
                usage=usage,
                provider=self.provider_name,
                model=self.model,
                response_provider=response_provider,
            )
        return _GeneratedSummary(
            text=summarize_messages_for_compaction(messages),
            usage=None,
        )

    def _recent_preserving_compaction_plan(self) -> CompactionPlan | None:
        rows = self._active_context_rows()
        if len(rows) < 2:
            return None

        first_kept_index = _first_recent_context_index(
            rows,
            keep_recent_tokens=_keep_recent_tokens(self.auto_compact_token_threshold),
            chars_per_token=self._context_chars_per_token(),
        )
        if first_kept_index <= 0:
            return None

        if first_kept_index >= len(rows):
            return None

        first_kept_index = self._cut_for_half_threshold(rows, first_kept_index)
        replaced = rows[:first_kept_index]
        return CompactionPlan(
            first_kept_entry_id=rows[first_kept_index][0],
            replaced_entry_count=len(replaced),
            messages_to_summarize=tuple(message for _entry_id, message in replaced),
        )

    def _cut_for_half_threshold(
        self,
        rows: tuple[tuple[str, AgentMessage], ...],
        first_kept_index: int,
    ) -> int:
        """Move the cut forward until the compacted context fits half the threshold.

        The kept tail alone is sized by `_keep_recent_tokens`, but the system
        prompt, tools and summary come on top of it, so a small window could be
        left close to the threshold and compact again a few turns later. The
        summary does not exist yet, so it is counted at the size it is held to,
        plus the open question carried after it for that cut. A cut only lands
        on a message that is not a tool result, and never past the last
        exchange: the last such message, with the user message it answers when
        it is a reply.
        """
        threshold = self.auto_compact_token_threshold
        if threshold is None or threshold <= 0:
            return first_kept_index
        target = threshold // 2
        reserved = "x" * (COMPACTION_SUMMARY_MAX_CHARS + INDEX_MAX_CHARS)
        system = self._harness.config.system
        tools = tuple(self._harness.config.tools)
        cuts = [
            candidate
            for candidate in range(first_kept_index, len(rows))
            if rows[candidate][1].role != "toolResult"
        ]
        if (
            len(cuts) >= 2
            and rows[cuts[-1]][1].role == "assistant"
            and rows[cuts[-1] - 1][1].role == "user"
        ):
            cuts.pop()
        for index in cuts:
            kept = tuple(message for _entry_id, message in rows[index:])
            question = self._open_question_before(rows[index][0])
            summary = UserMessage(
                content=COMPACTION_SUMMARY_PREFIX
                + (reserved if question is None else with_open_question(reserved, question))
            )
            total = estimate_context_tokens(
                system=system,
                messages=(summary, *kept),
                tools=tools,
                chars_per_token=self._context_chars_per_token(),
            )
            if total <= target:
                return index
        return cuts[-1] if cuts else first_kept_index

    def _active_context_rows(self) -> tuple[tuple[str, AgentMessage], ...]:
        return tuple(zip(self._state.context_entry_ids, self._state.messages, strict=True))

    async def _append_compaction(
        self,
        summary: str,
        *,
        first_kept_entry_id: str,
        tokens_before: int | None = None,
        usage: Usage | None = None,
        provider: str | None = None,
        model: str | None = None,
        response_provider: str | None = None,
        index: list[dict[str, JSONValue]] | None = None,
    ) -> CompactionEntry:
        if first_kept_entry_id not in self._state.context_entry_ids:
            raise ValueError("First kept entry is not in the active context")

        open_question = self._open_question_before(first_kept_entry_id)
        if open_question is not None:
            summary = with_open_question(summary, open_question)
        compaction = CompactionEntry(
            parent_id=self._last_parent_id,
            summary=summary,
            first_kept_entry_id=first_kept_entry_id,
            tokens_before=tokens_before,
            usage=usage,
            provider=provider,
            model=model,
            response_provider=response_provider,
            index=index,
        )
        await self._append_session_entry(compaction)
        self._last_parent_id = compaction.id

        await self._refresh_persisted_state(leaf_id=compaction.id)
        self._harness.replace_messages(self._state.messages)
        self._invalidate_context_usage_cache()
        return compaction

    def _open_question_before(self, first_kept_entry_id: str) -> str | None:
        """Return the unanswered assistant question a compaction would summarize away.

        Only messages typed by the person count as an answer; custom messages
        and user messages an extension sent are skipped. A question at or after
        the kept boundary stays in context verbatim and needs no carrying.
        """
        entries_by_id = {entry.id: entry for entry in self._state.entries}
        rows: list[tuple[int, AgentMessage]] = []
        for index, (entry_id, message) in enumerate(self._active_context_rows()):
            entry = entries_by_id.get(entry_id)
            if isinstance(message, CustomMessage):
                continue
            if isinstance(entry, MessageEntry) and entry.source == "extension":
                continue
            rows.append((index, message))
        found = unanswered_assistant_question(tuple(message for _index, message in rows))
        if found is None:
            return None
        context_index, question = rows[found]
        if context_index >= self._state.context_entry_ids.index(first_kept_entry_id):
            return None
        return message_text(question)


def _summarized_items(
    branch: Sequence[NumberedEntry],
    context_entry_ids: Sequence[str],
    first_kept_entry_id: str,
) -> list[NumberedEntry]:
    """The context entries a compaction replaces, with their references.

    Taken from the live context, not by scanning the branch: entries an earlier
    compaction kept sit before that compaction in the file, and are summarized
    now along with what came after it.
    """
    replaced: set[str] = set()
    for entry_id in context_entry_ids:
        if entry_id == first_kept_entry_id:
            break
        replaced.add(entry_id)
    return [item for item in branch if item.entry.id in replaced]


def _last_ref_before(
    branch: Sequence[NumberedEntry], first_kept_entry_id: str, numbers: Mapping[str, int]
) -> int | None:
    """The reference of the last entry a compaction replaces, or None if unknown."""
    kept = numbers.get(first_kept_entry_id)
    if kept is None:
        return None
    before = [item.number for item in branch if item.number < kept]
    return before[-1] if before else None


def _index_forest(compaction: CompactionEntry | None) -> list[IndexNode]:
    """The index tree a compaction stored, or none (older compactions have none)."""
    if compaction is None or not compaction.index:
        return []
    try:
        return [IndexNode.model_validate(node) for node in compaction.index]
    except ValueError:
        return []


def _latest_compaction(branch: Sequence[NumberedEntry]) -> CompactionEntry | None:
    """The compaction in effect on the branch: its last one."""
    found: CompactionEntry | None = None
    for item in branch:
        if isinstance(item.entry, CompactionEntry):
            found = item.entry
    return found


def _without_index(messages: tuple[AgentMessage, ...]) -> tuple[AgentMessage, ...]:
    """Drop the index from a leading previous summary; the stored tree carries it."""
    if not _starts_with_summary(messages):
        return messages
    text = message_text(messages[0]).removeprefix(COMPACTION_SUMMARY_PREFIX)
    _lines, rest = split_compaction_index(text)
    return (UserMessage(content=COMPACTION_SUMMARY_PREFIX + rest), *messages[1:])


def _starts_with_summary(messages: Sequence[AgentMessage]) -> bool:
    return bool(messages) and message_text(messages[0]).startswith(COMPACTION_SUMMARY_PREFIX)


def _summary_reply_text(text: str, *, stop_reason: str | None) -> str:
    """A summary reply's text, marked as cut when the reply hit the output limit.

    The captions come first, so a reply cut inside them has no summary
    (`parse_captions` drops an unclosed block) and is refused like an empty one.
    """
    text = text.strip()
    if stop_reason == "length" and _summary_body(text):
        text += COMPACTION_SUMMARY_CUT_OFF
    return text


def _summary_body(reply: str) -> str:
    """The summary in a reply: what is left without its captions block and
    without an index the model copied. Empty when the reply holds no summary."""
    return without_copied_index(parse_captions(reply)[1])


class LateSession:
    """The session a tool call is for, asked for by tools built before it exists.

    A session's tool list is built before the session object is, so the
    proxies of its executor's tools hold this and the session binds itself to
    it once constructed. Each call then carries the hints of the model active
    when it runs, and the environment the session's extensions set by then.
    """

    def __init__(self) -> None:
        self._session: CodingSession | None = None

    def bind(self, session: CodingSession) -> None:
        self._session = session

    def model_hints(self) -> ModelHints:
        return DEFAULT_MODEL_HINTS if self._session is None else self._session.model_hints()

    def tool_env(self) -> Mapping[str, str]:
        return {} if self._session is None else self._session.tool_env


async def _session_executor(config: CodingSessionConfig, workspace: Workspace) -> Executor:
    """Return the executor whose tools a session offers the model.

    A session that was given no executor makes one in this process, over its
    workspace, with `read`, `write`, `edit` and `bash` on it;
    `shell_command_prefix` is for that `bash`, and an executor the caller
    built was given its own. A workspace in a `tau-exec` process of its own
    comes with the executor made there, with the same tools.
    """
    if config.executor is not None:
        return config.executor
    if isinstance(workspace, LocalProcessWorkspace):
        return workspace.executor
    local = LocalExecutor(workspace)
    await register_builtin_tools(
        local,
        shell_command_prefix=config.shell_command_prefix,
        bash_default_timeout=bash_default_timeout_seconds(),
    )
    return local


async def _default_tools(
    *,
    executor: Executor,
    workspace: Workspace,
    source: LateSession,
    recall_source: RecallSource,
    bash_timeout: float | None = None,
) -> list[AgentTool]:
    """The workspace tools plus `history`, which reads this session's own file.

    The workspace tools are whatever `executor` publishes. Each call acts on
    this session's workspace, whichever one the executor was made over, and is
    told about the model active when it runs. `bash_timeout` is the timeout of
    a `bash` call that names none, in place of the executor's.
    """

    async def session_workspace() -> Workspace:
        return workspace

    proxies = await executor_tool_proxies(
        executor, workspace=session_workspace, hints=source.model_hints, env=source.tool_env
    )
    if bash_timeout is not None:
        proxies = [
            _with_default_timeout(tool, bash_timeout) if tool.name == "bash" else tool
            for tool in proxies
        ]
    return [*proxies, create_history_tool(recall_source)]


def _with_default_timeout(tool: AgentTool, timeout: float) -> AgentTool:
    """`tool`, with `timeout` added to a call that names none.

    The executor's tool is shared by every session over it, so its own default
    is left alone, and this session's copy is reworded to name `timeout`.
    """
    execute = tool.execute_fn

    def execute_with_timeout(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> Awaitable[AgentToolResult]:
        if arguments.get("timeout") is None:
            arguments = {**arguments, "timeout": timeout}
        return execute(tool_call_id, arguments, signal, on_update)

    description, parameters = restate_default_timeout(tool.description, tool.parameters, timeout)
    return replace(
        tool, execute_fn=execute_with_timeout, description=description, parameters=parameters
    )


def _keep_recent_tokens(threshold: int | None) -> int:
    """How much recent context a compaction keeps verbatim.

    A fixed amount does not fit a small window: with a 34k threshold, 20k kept
    plus the system prompt, tools and summary is already over it, so every turn
    would compact again and summarize only the last few messages. A quarter of the
    threshold leaves room for the run to go on before the next compaction; the
    floor still keeps the latest exchange.
    """
    if threshold is None or threshold <= 0:
        return DEFAULT_COMPACTION_KEEP_RECENT_TOKENS
    return min(DEFAULT_COMPACTION_KEEP_RECENT_TOKENS, max(2_000, threshold // 4))


def _hold_summary_to_budget(summary: str) -> str:
    """Cut a summary longer than the budget back at a line break, marked as cut."""
    if len(summary) <= COMPACTION_SUMMARY_MAX_CHARS:
        return summary
    room = COMPACTION_SUMMARY_MAX_CHARS - len(COMPACTION_SUMMARY_TRUNCATED)
    head = summary[:room]
    line_end = head.rfind("\n")
    if line_end > room // 2:
        head = head[:line_end]
    return head.rstrip() + COMPACTION_SUMMARY_TRUNCATED


def _first_recent_context_index(
    rows: tuple[tuple[str, AgentMessage], ...],
    *,
    keep_recent_tokens: int,
    chars_per_token: float = CHARS_PER_TOKEN,
) -> int:
    if keep_recent_tokens <= 0:
        return len(rows)

    accumulated_tokens = 0
    candidate_index: int | None = None
    for index in range(len(rows) - 1, -1, -1):
        _entry_id, message = rows[index]
        accumulated_tokens += estimate_message_tokens(message, chars_per_token)
        if accumulated_tokens >= keep_recent_tokens:
            candidate_index = index
            break

    if candidate_index is None:
        return 0

    candidate_message = rows[candidate_index][1]
    if candidate_message.role == "user":
        if candidate_index > 0:
            return candidate_index
        next_user_index = _next_user_message_index(rows, start=1)
        return next_user_index if next_user_index is not None else 0

    next_user_index = _next_user_message_index(rows, start=candidate_index + 1)
    if next_user_index is not None:
        return next_user_index

    for index in range(candidate_index, len(rows)):
        if rows[index][1].role != "toolResult":
            return index
    return len(rows)


def _next_user_message_index(
    rows: tuple[tuple[str, AgentMessage], ...],
    *,
    start: int,
) -> int | None:
    for index in range(start, len(rows)):
        if rows[index][1].role == "user":
            return index
    return None


def is_retryable_huggingface_route_error(message: AssistantMessage) -> bool:
    """Return whether a pre-output Hugging Face HTTP failure is safe to reroute."""
    if message.content:
        return False
    for diagnostic in message.diagnostics or []:
        if diagnostic.type != "provider_error" or diagnostic.details is None:
            continue
        status_code = diagnostic.details.get("status_code")
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            return status_code in {408, 409, 425, 429} or status_code >= 500
    return False


def _session_entry_for_message(
    *,
    parent_id: str | None,
    message: AgentMessage,
    delivery: MessageDelivery | None = None,
    source: MessageSource | None = None,
) -> MessageEntry | CustomMessageEntry:
    """Build the canonical persisted entry for one completed runtime message."""
    if isinstance(message, CustomMessage):
        return CustomMessageEntry(
            parent_id=parent_id,
            timestamp=message.timestamp / 1000,
            custom_type=message.custom_type,
            content=message.content,
            display=message.display,
            details=message.details,
            delivery=delivery,
            source=source,
            exclude_from_context=message.exclude_from_context,
        )
    return MessageEntry(parent_id=parent_id, message=message, delivery=delivery, source=source)


def _detach_missing_parents(entries: list[SessionEntry]) -> list[SessionEntry]:
    """Return entries with dangling parent pointers detached from external history."""
    entry_ids = {entry.id for entry in entries}
    return [
        entry.model_copy(update={"parent_id": None})
        if entry.parent_id is not None and entry.parent_id not in entry_ids
        else entry
        for entry in entries
    ]


def _last_parent_id_from_state(state: SessionState) -> str | None:
    if state.active_leaf_id is not None:
        return state.active_leaf_id
    if state.entries:
        return state.entries[-1].id
    return None


def _active_branchable_entry_id(
    entries: list[SessionEntry], active_leaf_id: str | None
) -> str | None:
    if active_leaf_id is None:
        return None
    try:
        path = path_to_entry(entries, active_leaf_id)
    except SessionTreeError:
        return active_leaf_id
    return next((entry.id for entry in reversed(path) if _is_branchable_tree_entry(entry)), None)


def _resolved_labels(entries: list[SessionEntry]) -> tuple[dict[str, str], dict[str, float]]:
    """Resolve the latest label change for every target in storage order."""
    labels: dict[str, str] = {}
    timestamps: dict[str, float] = {}
    for entry in entries:
        if not isinstance(entry, LabelEntry):
            continue
        label = entry.label.strip() if entry.label is not None else ""
        if label:
            labels[entry.target_id] = label
            timestamps[entry.target_id] = entry.timestamp
        else:
            labels.pop(entry.target_id, None)
            timestamps.pop(entry.target_id, None)
    return labels, timestamps


def _is_branchable_tree_entry(entry: SessionEntry) -> bool:
    if entry.type in {"compaction", "branch_summary"}:
        return True
    if entry.type != "message":
        return False
    return isinstance(entry.message, UserMessage | AssistantMessage)


def _tree_choice_label(entry: SessionEntry, *, branch_indent: int = 0) -> str:
    prefix = "  " * branch_indent
    return f"{prefix}{_tree_entry_title(entry)}"


def _tree_branch_indents(entries: list[SessionEntry]) -> dict[str, int]:
    return _tree_layout(entries)[1]


def _ordered_tree_entries(entries: list[SessionEntry]) -> tuple[SessionEntry, ...]:
    return _tree_layout(entries)[0]


def _tree_layout(
    entries: list[SessionEntry],
) -> tuple[tuple[SessionEntry, ...], dict[str, int]]:
    tree_entries = [entry for entry in entries if entry.type != "leaf"]
    children_by_parent: dict[str | None, list[SessionEntry]] = {}
    entries_by_id: dict[str, SessionEntry] = {}
    for entry in tree_entries:
        children_by_parent.setdefault(entry.parent_id, []).append(entry)
        entries_by_id[entry.id] = entry

    # Resolve each child's longest path to a leaf without recursion. Processing
    # leaves upward also keeps deep sessions safe. Malformed cycles retain a
    # finite fallback length and are handled by the traversal's `seen` set.
    branch_lengths = dict.fromkeys(entries_by_id, 1)
    remaining_children = {
        entry_id: len(children_by_parent.get(entry_id, ())) for entry_id in entries_by_id
    }
    pending = [entry_id for entry_id, count in remaining_children.items() if count == 0]
    while pending:
        entry_id = pending.pop()
        parent_id = entries_by_id[entry_id].parent_id
        if parent_id not in remaining_children:
            continue
        branch_lengths[parent_id] = max(branch_lengths[parent_id], branch_lengths[entry_id] + 1)
        remaining_children[parent_id] -= 1
        if remaining_children[parent_id] == 0:
            pending.append(parent_id)

    def ordered_children(parent_id: str | None) -> list[SessionEntry]:
        return sorted(
            children_by_parent.get(parent_id, ()),
            key=lambda child: branch_lengths.get(child.id, 1),
            reverse=True,
        )

    ordered: list[SessionEntry] = []
    indents: dict[str, int] = {}
    seen: set[str] = set()

    def child_stack_items(
        children: list[SessionEntry], parent_indent: int
    ) -> list[tuple[SessionEntry, int]]:
        if not children:
            return []
        main_child, *alternate_children = children
        display_children = [*alternate_children, main_child]
        return [
            (child, parent_indent if child is main_child else parent_indent + 1)
            for child in reversed(display_children)
        ]

    def append_subtrees(children: list[SessionEntry], parent_indent: int) -> None:
        # The longest child is the unindented main branch. Emit shorter siblings
        # immediately after their parent, indented one level, before continuing
        # down the main branch. Stable length sorting preserves storage order
        # when histories have equal lengths.
        stack = child_stack_items(children, parent_indent)
        while stack:
            entry, indent = stack.pop()
            if entry.id in seen:
                continue
            seen.add(entry.id)
            ordered.append(entry)
            indents[entry.id] = indent
            stack.extend(child_stack_items(ordered_children(entry.id), indent))

    append_subtrees(ordered_children(None), 0)
    for entry in tree_entries:
        if entry.id not in seen:
            append_subtrees([entry], 0)
    return tuple(ordered), indents


def _is_tool_call_tree_entry(entry: SessionEntry) -> bool:
    return (
        entry.type == "message"
        and isinstance(entry.message, AssistantMessage)
        and bool(entry.message.tool_calls)
    )


def _tree_entry_title(entry: SessionEntry) -> str:
    match entry.type:
        case "message":
            message = entry.message
            if (
                isinstance(message, AssistantMessage)
                and message.tool_calls
                and not message.text.strip()
            ):
                tool_names = ", ".join(call.name for call in message.tool_calls)
                return f"tool call: {tool_names}"
            return f"{message.role}: {_message_text_preview(message)}"
        case "custom_message":
            return f"custom: {_short_preview(message_text(_custom_message_from_entry(entry)))}"
        case "compaction":
            return f"compaction summary: {_short_preview(entry.summary)}"
        case "branch_summary":
            return f"branch summary: {_short_preview(entry.summary)}"
        case _:
            return entry.type


def _message_text_preview(message: AgentMessage) -> str:
    return _short_preview(message_text(message))


def _short_preview(text: str, *, limit: int = 72) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized or "(empty)"
    return f"{normalized[: limit - 1]}..."


def _messages_after_entry_on_active_path(
    entries: list[SessionEntry],
    entry_id: str,
    active_leaf_id: str | None,
) -> tuple[AgentMessage, ...]:
    if active_leaf_id is None:
        return ()
    try:
        active_path = path_to_entry(entries, active_leaf_id)
    except SessionTreeError:
        return ()
    try:
        target_index = next(
            index for index, entry in enumerate(active_path) if entry.id == entry_id
        )
    except StopIteration:
        return ()
    messages: list[AgentMessage] = []
    for entry in active_path[target_index + 1 :]:
        if entry.type == "message":
            messages.append(entry.message)
        elif entry.type == "custom_message" and not entry.exclude_from_context:
            messages.append(_custom_message_from_entry(entry))
    return tuple(messages)


def _custom_message_from_entry(entry: CustomMessageEntry) -> CustomMessage:
    return CustomMessage(
        custom_type=entry.custom_type,
        content=entry.content,
        display=entry.display,
        details=entry.details,
        timestamp=round(entry.timestamp * 1000),
        exclude_from_context=entry.exclude_from_context,
    )


def _storage_path(storage: SessionStorage) -> Path | None:
    path = getattr(storage, "path", None)
    return path if isinstance(path, Path) else None


def _resolve_export_destination(
    destination: Path | None,
    *,
    cwd: Path,
    session_path: Path | None,
    format: str,
) -> Path:
    if destination is None:
        if session_path is not None:
            return default_session_export_artifact_path(
                session_path,
                destination_dir=cwd,
                format=format,
            )
        return cwd / f"tau-session.{format}"

    resolved = destination if destination.is_absolute() else cwd / destination
    if resolved.suffix:
        return resolved
    name = session_path.stem if session_path is not None else "tau-session"
    return default_session_export_artifact_path(
        Path(name),
        destination_dir=resolved,
        format=format,
    )


def _session_export_title(session: CodingSession) -> str:
    manager = session.session_manager
    session_id = session.session_id
    if manager is not None and session_id is not None:
        record = manager.get_session(session_id)
        if record is not None and record.title:
            return record.title
    return (
        f"{BRANDING.product_name} session {session_id}"
        if session_id is not None
        else f"{BRANDING.product_name} Session Export"
    )


@dataclass(frozen=True, slots=True)
class _PreparedProvider:
    """A runtime candidate built after the destination environment is trusted."""

    provider: ClosableModelProvider
    provider_name: str
    model: str
    inference_provider: str | None
    inference_provider_mode: InferenceProviderMode
    runtime_provider_config: ProviderConfig | None
    dynamic_provider: DynamicProvider | None
    runtime_model_catalog: RuntimeModelCatalog | None = None


async def _prepare_provider_selection(
    config: CodingSessionConfig,
    *,
    state: SessionState,
    provider_registry: DynamicProviderRegistry,
    credential_store: FileCredentialStore | None = None,
) -> _PreparedProvider:
    """Resolve and construct the provider after extension/project staging."""
    requested_provider = config.requested_provider
    requested_model = config.requested_model
    provider_name = requested_provider or state.provider or config.session_provider_name
    explicit = requested_provider is not None or requested_model is not None

    if provider_name is not None:
        effective = provider_registry.effective(provider_name)
        if effective is not None and isinstance(effective.definition, DynamicProvider):
            dynamic = effective.definition
            model = requested_model
            if model is None and state.provider == provider_name:
                model = state.model
            if model is None:
                model = dynamic.default_model
            if model is None and len(dynamic.models) == 1:
                model = dynamic.models[0].id
            if (
                (model is None or not any(item.id == model for item in dynamic.models))
                and dynamic.refresh_models is not None
                and (explicit or state.provider == provider_name)
            ):
                refreshed = await provider_registry.refresh(
                    provider_name,
                    allow_network=True,
                    timeout_seconds=5.0,
                )
                if refreshed.provider is not None:
                    dynamic = refreshed.provider
                if model is None:
                    model = dynamic.default_model
                    if model is None and len(dynamic.models) == 1:
                        model = dynamic.models[0].id
            if model is None:
                raise ProviderConfigError(
                    f"Provider {provider_name} has no selectable models; refresh it explicitly."
                )
            selected = next((item for item in dynamic.models if item.id == model), None)
            if selected is None:
                raise ProviderConfigError(
                    f"Model is not available for provider {provider_name}: {model}"
                )
            try:
                # The session sends its level once its state has been replayed.
                runtime = await create_dynamic_model_provider(
                    dynamic,
                    model=model,
                    credential_store=provider_registry.credentials,
                    environment=provider_registry.environment,
                )
            except (ProviderConfigError, RuntimeError) as exc:
                raise ProviderConfigError(str(exc)) from exc
            return _PreparedProvider(
                provider=runtime,
                provider_name=provider_name,
                model=model,
                inference_provider=None,
                inference_provider_mode="automatic",
                runtime_provider_config=None,
                dynamic_provider=dynamic,
            )

    settings = config.provider_settings
    discovered_catalog: RuntimeModelCatalog | None = None
    if settings is None:
        raise ProviderConfigError(
            f"Provider is not available after trusted extension loading: "
            f"{provider_name or config.model}"
        )
    selected_model = requested_model or (state.model if state.provider == provider_name else None)
    selected_provider = settings.get_provider(provider_name or settings.default_provider)
    selected_model = selected_model or selected_provider.default_model
    if (
        isinstance(selected_provider, OpenAICodexProviderConfig)
        and selected_model is not None
        and selected_model not in selected_provider.models
        and environ.get("TAU_OFFLINE") is None
    ):
        # Live-only explicit, resumed, and saved-default models need discovery
        # before static validation. Never silently substitute a different model.
        discovery_provider = None
        try:
            discovery_provider = create_model_provider(
                selected_provider,
                credential_store=credential_store,
                model=None,
                thinking_level=None,
            )
            if isinstance(discovery_provider, ModelCatalogProvider):
                catalog = await discovery_provider.discover_models()
                if catalog.models:
                    discovered_catalog = catalog
                    live_provider = _provider_with_runtime_model_catalog(selected_provider, catalog)
                    settings = replace(
                        settings,
                        providers=tuple(
                            live_provider if item.name == selected_provider.name else item
                            for item in settings.providers
                        ),
                    )
        except Exception:  # noqa: BLE001 - retain ordinary static validation on failure
            pass
        finally:
            if discovery_provider is not None:
                await discovery_provider.aclose()
    selection = resolve_provider_selection(
        settings,
        provider_name=provider_name,
        model=selected_model,
    )
    inference_provider = _session_inference_provider(
        config,
        state,
        selection.provider.name,
        selection.model,
    )
    inference_provider_mode = _session_inference_provider_mode(
        config,
        state,
        selection.provider,
        selection.model,
        inference_provider,
    )
    thinking_level = resolve_startup_thinking_level(
        selection.provider,
        selection.model,
        preferred=config.thinking_level,
        cli_override=config.thinking_level_override,
    )
    if (
        config.thinking_level_override is None
        and state.thinking_level is not None
        and state.model == selection.model
        and state.provider in {None, selection.provider.name}
    ):
        thinking_level = _coerced_thinking_level(
            selection.provider,
            model=selection.model,
            current=normalize_thinking_level(state.thinking_level),
            preferred=selection.provider.thinking_defaults.get(selection.model),
        )
    try:
        runtime = _create_runtime_provider(
            selection.provider,
            credential_store=credential_store,
            model=selection.model,
            inference_provider=outbound_huggingface_inference_provider(
                inference_provider,
                inference_provider_mode,
            ),
            thinking_level=thinking_level,
        )
    except RuntimeError as exc:
        raise ProviderConfigError(str(exc)) from exc
    return _PreparedProvider(
        provider=runtime,
        provider_name=selection.provider.name,
        model=selection.model,
        inference_provider=inference_provider,
        inference_provider_mode=inference_provider_mode,
        runtime_provider_config=selection.provider,
        dynamic_provider=None,
        runtime_model_catalog=discovered_catalog,
    )


def _session_inference_provider(
    config: CodingSessionConfig,
    state: SessionState,
    provider_name: str,
    model: str,
) -> str | None:
    """Preserve HF routing only for the same logical provider/model."""
    if provider_name != "huggingface":
        return None
    if state.provider == provider_name and state.model == model:
        return config.inference_provider
    provider = (
        config.provider_settings.get_provider(provider_name) if config.provider_settings else None
    )
    if isinstance(provider, OpenAICompatibleProviderConfig):
        return provider.inference_providers.get(model)
    return None


def _session_inference_provider_mode(
    config: CodingSessionConfig,
    state: SessionState,
    provider: ProviderConfig,
    model: str,
    inference_provider: str | None,
) -> InferenceProviderMode:
    """Preserve automatic/fixed HF routing for the same resumed model."""
    if provider.name != "huggingface":
        return "automatic"
    if state.provider == provider.name and state.model == model:
        return config.inference_provider_mode or (
            "fixed" if inference_provider is not None else "automatic"
        )
    return _configured_inference_provider_mode(provider, model)


def _filter_tools(
    tools: Sequence[AgentTool], allowed_tool_names: frozenset[str] | None
) -> list[AgentTool]:
    """Apply ``CodingSessionConfig.allowed_tool_names`` to a composed tool list."""
    if allowed_tool_names is None:
        return list(tools)
    return [tool for tool in tools if tool.name in allowed_tool_names]


def _without_tools(tools: Sequence[AgentTool], names: frozenset[str]) -> list[AgentTool]:
    """Drop the tools `CodingSession.remove_tools` took from a tool list."""
    return [tool for tool in tools if tool.name not in names]


def _held_back(
    tools: Sequence[AgentTool], names: frozenset[str]
) -> dict[str, tuple[AgentTool | None, tuple[str, ...]]]:
    """Return the named tools, each with the names of the tools after it."""
    order = [tool.name for tool in tools]
    return {
        tool.name: (tool, tuple(order[index + 1 :]))
        for index, tool in enumerate(tools)
        if tool.name in names
    }


def _with_tool_before(
    tools: Sequence[AgentTool], tool: AgentTool, following: Sequence[str]
) -> list[AgentTool]:
    """Put ``tool`` back before the first tool that came after it, else last."""
    after = frozenset(following)
    index = next((i for i, current in enumerate(tools) if current.name in after), len(tools))
    return [*tools[:index], tool, *tools[index:]]


def _configured_model_supports_images(config: CodingSessionConfig, model: str) -> bool | None:
    if config.dynamic_provider is not None:
        selected = next((item for item in config.dynamic_provider.models if item.id == model), None)
        if selected is None or selected.input_modalities is None:
            return None
        return "image" in selected.input_modalities
    provider = config.runtime_provider_config
    if provider is None and config.provider_settings is not None:
        try:
            provider = config.provider_settings.get_provider(config.provider_name)
        except ProviderConfigError:
            return None
    return provider_model_supports_images(provider, model) if provider is not None else None


def _initial_model_for_config(config: CodingSessionConfig) -> str:
    if config.provider_settings is None or config.runtime_provider_config is None:
        return config.model
    provider = _provider_config_for_name(config, config.provider_name)
    if provider is None:
        return config.model
    try:
        validate_provider_model(provider, config.model)
    except ProviderConfigError:
        return provider.default_model
    return config.model


def _runtime_model_for_state(config: CodingSessionConfig, state: SessionState) -> str:
    state_model = state.model or config.model
    if config.dynamic_provider is not None:
        return config.model
    if config.provider_settings is None or config.runtime_provider_config is None:
        return state_model
    provider = _provider_config_for_name(config, config.provider_name)
    if provider is None:
        return state_model
    try:
        validate_provider_model(provider, state_model)
    except ProviderConfigError:
        return config.model if config.model in provider.models else provider.default_model
    return state_model


def _initial_thinking_level_for_config(
    config: CodingSessionConfig,
    *,
    model: str,
) -> ThinkingLevel:
    provider = _provider_config_for_name(config, config.provider_name)
    if config.thinking_level_override is not None:
        if provider is None or (
            isinstance(provider, OpenAICodexProviderConfig) and model not in provider.models
        ):
            # Live-only capabilities are validated after staged catalog discovery.
            return config.thinking_level_override
        resolved = resolve_startup_thinking_level(
            provider,
            model,
            cli_override=config.thinking_level_override,
        )
        if resolved is not None:
            return resolved
    if provider is None:
        return config.thinking_level
    return _preferred_thinking_level_for_model(
        provider,
        model=model,
        fallback=config.thinking_level,
    )


def _initial_dynamic_thinking_level(config: CodingSessionConfig) -> ThinkingLevel | None:
    """The level a new session on a dynamic model starts at.

    None when the level is already decided: by a startup override, or because
    the provider is a configured one.
    """
    dynamic = config.dynamic_provider
    if dynamic is None or config.thinking_level_override is not None:
        return None
    model = next((item for item in dynamic.models if item.id == config.model), None)
    if model is None:
        return None
    settings = config.provider_settings
    remembered = {} if settings is None else settings.dynamic_thinking_defaults.get(dynamic.id, {})
    return _starting_dynamic_thinking_level(
        model, launched=config.thinking_level, remembered=remembered.get(model.id)
    )


def _provider_config_for_name(
    config: CodingSessionConfig,
    provider_name: str,
) -> ProviderConfig | None:
    if (
        isinstance(config.runtime_provider_config, OpenAICodexProviderConfig)
        and config.runtime_provider_config.name == provider_name
    ):
        return config.runtime_provider_config
    if config.provider_settings is not None:
        try:
            return config.provider_settings.get_provider(provider_name)
        except ProviderConfigError:
            pass
    if config.runtime_provider_config is not None:
        return config.runtime_provider_config
    return None


def _state_thinking_level(
    state: SessionState,
    default: ThinkingLevel,
) -> ThinkingLevel:
    thinking_level = getattr(state, "thinking_level", None)
    if thinking_level is None:
        return default
    return normalize_thinking_level(thinking_level)


def _create_runtime_provider(
    provider: ProviderConfig,
    *,
    credential_store: FileCredentialStore | None,
    model: str,
    thinking_level: ThinkingLevel | None,
    inference_provider: str | None,
    response_headers_observer: Callable[[Mapping[str, str]], None] | None = None,
) -> ClosableModelProvider:
    if inference_provider is None and response_headers_observer is None:
        return create_model_provider(
            provider,
            credential_store=credential_store,
            model=model,
            thinking_level=thinking_level,
        )
    if inference_provider is None:
        return create_model_provider(
            provider,
            credential_store=credential_store,
            model=model,
            thinking_level=thinking_level,
            response_headers_observer=response_headers_observer,
        )
    return create_model_provider(
        provider,
        credential_store=credential_store,
        model=model,
        thinking_level=thinking_level,
        inference_provider=inference_provider,
        response_headers_observer=response_headers_observer,
    )


def _configured_inference_provider(
    provider: ProviderConfig | None,
    model: str,
) -> str | None:
    if not isinstance(provider, OpenAICompatibleProviderConfig) or provider.name != "huggingface":
        return None
    return provider.inference_providers.get(model)


def _configured_inference_provider_mode(
    provider: ProviderConfig | None,
    model: str,
) -> InferenceProviderMode:
    return "fixed" if _configured_inference_provider(provider, model) is not None else "automatic"


def _default_thinking_level_for_active_model(session: CodingSession) -> ThinkingLevel:
    provider = session._active_provider_config()
    if provider is None:
        return session._config.thinking_level
    return _preferred_thinking_level_for_model(
        provider,
        model=session.model,
        fallback=session._config.thinking_level,
    )


def _preferred_thinking_level_for_model(
    provider: ProviderConfig,
    *,
    model: str,
    fallback: ThinkingLevel,
) -> ThinkingLevel:
    levels = provider_thinking_levels(provider, model=model)
    preferred = provider.thinking_defaults.get(model)
    if preferred in levels:
        return preferred
    if fallback in levels or not levels:
        return fallback
    default = provider_default_thinking_level(provider, model=model)
    return default or levels[0]


@dataclass(frozen=True, slots=True)
class _BuiltProvider:
    """A provider `_build_model_provider` made, and what the session keeps of it."""

    provider: ClosableModelProvider
    thinking_level: ThinkingLevel
    dynamic: DynamicProvider | None = None
    config: ProviderConfig | None = None
    inference_provider: str | None = None
    inference_provider_mode: InferenceProviderMode = "automatic"
    image_support: bool | None = None


def _succeeds(attempt: Callable[..., object], *arguments: object, **options: object) -> bool:
    """Whether `attempt(*arguments, **options)` runs without a `ProviderConfigError`."""
    try:
        attempt(*arguments, **options)
    except ProviderConfigError:
        return False
    return True


def _dynamic_thinking_level(
    model: ProviderModel, *, current: ThinkingLevel, remembered: ThinkingLevel | None
) -> ThinkingLevel:
    """The level a dynamic provider's model starts at.

    Its remembered level, else the current one, moved when the model does not
    offer it: to `default`, where the server decides, or its first level.
    """
    levels = model.thinking_levels
    if levels is None:
        return current
    if not levels:
        return DEFAULT_THINKING_LEVEL
    for level in (remembered, current, UPSTREAM_THINKING_LEVEL):
        if level in levels:
            return level
    return levels[0]


def _starting_dynamic_thinking_level(
    model: ProviderModel, *, launched: ThinkingLevel, remembered: ThinkingLevel | None
) -> ThinkingLevel:
    """The level a session starts a dynamic provider's model at.

    `launched` is the level the session's host gave. When that is only the
    built-in one, a model that offers `default` starts there, which is also
    where a model goes whose levels are learned once it has been used.
    """
    if launched == DEFAULT_THINKING_LEVEL and UPSTREAM_THINKING_LEVEL in (
        model.thinking_levels or ()
    ):
        launched = UPSTREAM_THINKING_LEVEL
    return _dynamic_thinking_level(model, current=launched, remembered=remembered)


def _coerced_thinking_level(
    provider: ProviderConfig,
    *,
    model: str,
    current: ThinkingLevel,
    preferred: ThinkingLevel | None = None,
) -> ThinkingLevel:
    levels = provider_thinking_levels(provider, model=model)
    if not levels or current in levels:
        return current
    if preferred in levels:
        return preferred
    default = provider_default_thinking_level(provider, model=model)
    return default or levels[0]


def _unavailable_thinking_message(session: CodingSession) -> str:
    message = f"Thinking controls are unavailable for {session.provider_name}:{session.model}"
    reason = session.thinking_unavailable_reason
    if reason:
        return f"{message}: {reason}"
    return message


def _sanitize_session_name(text: str) -> str | None:
    cleaned = " ".join(text.split()).strip()
    cleaned = cleaned.strip("\"'`“”‘’")
    cleaned = cleaned.strip(string.punctuation + " ")
    words = [word.strip(string.punctuation + "\"'`“”‘’") for word in cleaned.split()]
    words = [word for word in words if word]
    if not words:
        return None
    return " ".join(words[:4])


def _fallback_session_name(first_message: str) -> str | None:
    return _sanitize_session_name(first_message)


def _terminal_command_context_message(command: str, output: str) -> str:
    return (
        "Terminal command executed by the user.\n\n"
        f"Command:\n```bash\n{command}\n```\n\n"
        f"Output:\n```text\n{output}\n```"
    )


def _category_summary(
    before: tuple[tuple[object, ...], ...],
    after: tuple[tuple[object, ...], ...],
) -> ReloadCategorySummary:
    return ReloadCategorySummary(
        before=len(before),
        after=len(after),
        changed=before != after,
    )


def _skill_signatures(skills: tuple[Skill, ...]) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (
            skill.name,
            str(skill.path),
            skill.description,
            skill.content,
            skill.disable_model_invocation,
        )
        for skill in skills
    )


def _prompt_template_signatures(
    prompt_templates: tuple[PromptTemplate, ...],
) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (template.name, str(template.path), template.description, template.content)
        for template in prompt_templates
    )


def _context_file_signatures(
    context_files: tuple[ProjectContextFile, ...],
) -> tuple[tuple[object, ...], ...]:
    return tuple((context_file.path, context_file.content) for context_file in context_files)


def _diagnostic_signatures(
    diagnostics: tuple[ResourceDiagnostic, ...],
) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (
            diagnostic.kind,
            diagnostic.message,
            str(diagnostic.path) if diagnostic.path is not None else None,
            diagnostic.name,
            diagnostic.severity,
        )
        for diagnostic in diagnostics
    )


def _extension_signatures(runtime: ExtensionRuntime) -> tuple[tuple[object, ...], ...]:
    return tuple((name,) for name in runtime.extension_names)


def _system_prompt_resource_signatures(
    *,
    skills: tuple[Skill, ...],
    context_files: tuple[ProjectContextFile, ...],
    custom_system_prompt: str | None,
    custom_system_prompt_path: Path | None,
    append_system_prompt: str | None,
    append_system_prompt_paths: tuple[Path, ...],
) -> tuple[object, ...]:
    prompt_skills = tuple(
        (skill.name, str(skill.path), skill.description, skill.disable_model_invocation)
        for skill in sorted(skills, key=lambda item: item.name)
    )
    return (
        prompt_skills,
        _context_file_signatures(context_files),
        custom_system_prompt,
        str(custom_system_prompt_path) if custom_system_prompt_path is not None else None,
        append_system_prompt,
        tuple(str(path) for path in append_system_prompt_paths),
    )


def _provider_config_or_none(
    settings: ProviderSettings | None,
    provider_name: str | None,
) -> ProviderConfig | None:
    if settings is None or provider_name is None:
        return None
    try:
        return settings.get_provider(provider_name)
    except ProviderConfigError:
        return None


def _codex_account_id(
    provider: OpenAICodexProviderConfig,
    credential_store: FileCredentialStore,
) -> str | None:
    if provider.credential_name:
        credential = credential_store.get_oauth(provider.credential_name)
        if credential is not None and credential.account_id:
            return credential.account_id
    return account_id_from_access_token(environ.get(provider.api_key_env, ""))


def _provider_settings_with_runtime_catalogs(
    settings: ProviderSettings | None,
    catalogs: Mapping[str, RuntimeModelCatalog],
) -> ProviderSettings | None:
    if settings is None or not catalogs:
        return settings
    providers = tuple(
        _provider_with_runtime_model_catalog(provider, catalogs.get(provider.name))
        for provider in settings.providers
    )
    return replace(settings, providers=providers)


def _provider_with_runtime_model_catalog(
    provider: ProviderConfig,
    catalog: RuntimeModelCatalog | None,
) -> ProviderConfig:
    """Overlay one account-specific catalog without changing durable settings."""
    if catalog is None or not isinstance(provider, OpenAICodexProviderConfig):
        return provider

    models = tuple(model.id for model in catalog.models)
    metadata = {
        model.id: _runtime_provider_model_metadata(provider, model) for model in catalog.models
    }
    context_windows = {
        model.id: (
            model.limits.context_window
            if model.limits is not None
            else provider.context_windows[model.id]
        )
        for model in catalog.models
        if model.limits is not None or model.id in provider.context_windows
    }
    return replace(
        provider,
        models=models,
        default_model=(provider.default_model if provider.default_model in models else models[0]),
        context_windows=context_windows,
        model_metadata=metadata,
        thinking_models=tuple(model.id for model in catalog.models if model.thinking_levels),
        thinking_defaults=_runtime_model_thinking_defaults(provider, catalog),
    )


def _runtime_model_thinking_defaults(
    provider: OpenAICodexProviderConfig,
    catalog: RuntimeModelCatalog,
) -> dict[str, ThinkingLevel]:
    defaults: dict[str, ThinkingLevel] = {}
    for model in catalog.models:
        default = provider.thinking_defaults.get(model.id) or model.default_thinking_level
        if default is not None:
            defaults[model.id] = default
    return defaults


def _runtime_provider_model_metadata(
    provider: OpenAICodexProviderConfig,
    model: RuntimeModel,
) -> ProviderModelMetadata:
    existing = provider.model_metadata.get(model.id, ProviderModelMetadata())
    supported = set(model.thinking_levels)
    thinking_level_map = {
        level: ("none" if level == "off" else level) if level in supported else None
        for level in THINKING_LEVELS
    }
    return replace(
        existing,
        name=model.name or existing.name,
        reasoning=True if model.thinking_levels else existing.reasoning,
        input=model.input_modalities,
        context_window=(
            model.limits.context_window if model.limits is not None else existing.context_window
        ),
        max_tokens=(
            model.limits.max_output_tokens
            if model.limits is not None and model.limits.max_output_tokens is not None
            else existing.max_tokens
        ),
        thinking_level_map=thinking_level_map,
    )


async def _load_session_resources(
    resource_paths: TauResourcePaths,
    workspace: Workspace,
    explicit_context_files: tuple[ProjectContextFile, ...],
    *,
    skills_enabled: bool = True,
    system_prompt_enabled: bool = True,
    custom_system_prompt_explicit: bool = False,
    extra_skill_dirs: Sequence[Path] = (),
    path_map: PathMap | None = None,
) -> SessionResources:
    """Read a session's resources: the user's from the host, the project's from `workspace`.

    The project is the one at the workspace's root. It is read only when
    `resource_paths` allows project resources, which is what project trust
    decides.
    """
    project = (
        await project_resources(workspace, dirname=resource_paths.project_dirname)
        if resource_paths.project_resources_enabled
        else None
    )
    # Read with skills off too, for `discovered_skills`. Such a session uses
    # none of them itself, so it reports none of their problems, and a folder
    # it cannot read leaves it with none rather than failing its load.
    if skills_enabled:
        discovered_skills, skill_diagnostics = await read_skills(
            resource_paths, project, extra_skill_dirs=extra_skill_dirs, path_map=path_map
        )
        loaded_skills = discovered_skills
    else:
        try:
            discovered_skills, _ = await read_skills(
                resource_paths, project, extra_skill_dirs=extra_skill_dirs, path_map=path_map
            )
        except OSError:
            discovered_skills = []
        loaded_skills, skill_diagnostics = [], []
    loaded_prompt_templates, prompt_diagnostics = await read_prompt_templates(
        resource_paths, project
    )
    discovered_context, context_diagnostics = await read_project_context(resource_paths, project)
    system_prompts = await read_system_prompt_resources(
        resource_paths,
        project,
        custom_prompt_explicit=custom_system_prompt_explicit,
        enabled=system_prompt_enabled,
    )
    return SessionResources(
        skills=tuple(loaded_skills),
        prompt_templates=tuple(loaded_prompt_templates),
        context_files=_merge_context_files(explicit_context_files, discovered_context),
        custom_system_prompt=system_prompts.custom_prompt,
        custom_system_prompt_path=system_prompts.custom_prompt_path,
        append_system_prompt=system_prompts.append_prompt,
        append_system_prompts=system_prompts.append_prompts,
        append_system_prompt_paths=system_prompts.append_prompt_paths,
        diagnostics=tuple(
            [
                *skill_diagnostics,
                *prompt_diagnostics,
                *context_diagnostics,
                *system_prompts.diagnostics,
            ]
        ),
        discovered_skills=tuple(discovered_skills),
    )


def _append_prompt_sections(
    prompts: tuple[str, ...],
    paths: tuple[Path, ...],
    explicit_prompt: str | None,
) -> tuple[PromptSection, ...]:
    """Pair append content with its file or CLI origin in composition order."""
    sections = [
        PromptSection(title=None, body=prompt, source=str(path))
        for prompt, path in zip(prompts, paths, strict=True)
    ]
    if explicit_prompt is not None:
        sections.append(
            PromptSection(
                title=None,
                body=explicit_prompt,
                source="CLI --append-system-prompt",
            )
        )
    return tuple(sections)


def _custom_prompt_source(*, explicit: bool, path: Path | None) -> str:
    if explicit:
        return "CLI --system-prompt"
    return str(path) if path is not None else "runtime configuration"


def _merge_context_files(
    explicit: tuple[ProjectContextFile, ...],
    discovered: tuple[ProjectContextFile, ...],
) -> tuple[ProjectContextFile, ...]:
    merged: list[ProjectContextFile] = []
    seen: set[str] = set()
    for context_file in (*explicit, *discovered):
        if context_file.path in seen:
            continue
        seen.add(context_file.path)
        merged.append(context_file)
    return tuple(merged)


def _tool_history_repair_plan(
    messages: tuple[AgentMessage, ...],
    *,
    context_entry_ids: tuple[str, ...],
    entries: tuple[SessionEntry, ...],
) -> tuple[str | None, tuple[AgentMessage, ...], ToolHistoryRepair] | None:
    repair = repair_tool_history(messages)
    if not repair.changed:
        return None

    common_prefix_length = 0
    for old_message, repaired_message in zip(messages, repair.messages, strict=False):
        if old_message != repaired_message:
            break
        common_prefix_length += 1

    if common_prefix_length > 0:
        parent_id: str | None = context_entry_ids[common_prefix_length - 1]
    elif context_entry_ids:
        entries_by_id = {entry.id: entry for entry in entries}
        first_entry = entries_by_id.get(context_entry_ids[0])
        parent_id = first_entry.parent_id if first_entry is not None else None
    else:
        parent_id = None

    return parent_id, repair.messages[common_prefix_length:], repair


def default_session_path(cwd: Path) -> Path:
    """Return Tau's default user-home session path for a project cwd."""
    return TauPaths().default_session_path(cwd)


def jsonl_session_storage(path: str | Path) -> JsonlSessionStorage:
    """Convenience factory for local JSONL coding-session storage."""
    return JsonlSessionStorage(path)


def _append_session_entry_sync(storage: SessionStorage, entry: SessionEntry) -> None:
    """Append an entry synchronously for slash commands that cannot await storage."""
    if isinstance(storage, JsonlSessionStorage):
        storage.path.parent.mkdir(parents=True, exist_ok=True)
        with storage.path.open("a", encoding="utf-8") as file:
            file.write(entry_to_json_line(entry))
        return
    raise RuntimeError("Session storage does not support synchronous initialization")


def _cache_refresher(provider: object) -> Callable[..., Awaitable[Usage | None]] | None:
    """The provider's `refresh_prompt_cache`, if it has one.

    Looked up as an attribute, not with `isinstance`: the wrappers a session
    puts around its provider forward attributes through `__getattr__`, which
    a runtime protocol check does not see.
    """
    refresh = getattr(provider, "refresh_prompt_cache", None)
    return refresh if callable(refresh) else None
