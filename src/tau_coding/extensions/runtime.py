"""Extension runtime: hook dispatch, tool wrapping, and session binding."""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from functools import partial
from inspect import isawaitable
from pathlib import Path
from time import time_ns
from typing import Literal, Protocol, cast
from uuid import uuid4

import httpx2

import tau_coding.built_in_extensions as built_in_extension_registry
from tau_agent.events import AgentEvent, AgentStartEvent
from tau_agent.events import TurnEndEvent as AgentTurnEndEvent
from tau_agent.events import TurnStartEvent as AgentTurnStartEvent
from tau_agent.messages import AgentMessage, TextContent
from tau_agent.tool_arguments import argument_problems, invalid_arguments_message
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCallRenderer,
    ToolCancellationToken,
    ToolReportedError,
    ToolResultRenderer,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_coding.built_in_extensions import BuiltInExtension, BuiltInExtensionContext
from tau_coding.child_sessions import ChildHandle, ChildLaunch, ChildSpec
from tau_coding.commands import (
    CommandContext,
    CommandRegistry,
    CommandResult,
    SlashCommand,
    create_default_command_registry,
)
from tau_coding.credentials import CredentialStore, FileCredentialStore, credentials_path
from tau_coding.extensions.api import (
    AGENT_EVENT_TYPES,
    AGENT_EVENT_WILDCARD,
    LIFECYCLE_EVENT_TYPES,
    BusHandler,
    CustomMessageView,
    ExecutorAPI,
    ExtensionCommandContext,
    ExtensionCommandHandler,
    ExtensionContext,
    ExtensionError,
    ExtensionGeneration,
    ExtensionHandler,
    FrontendAPI,
    InputEvent,
    InputHookResult,
    LoopAPI,
    MessageRenderer,
    MessageRenderOptions,
    NullUiBridge,
    PromptPrefixCompleter,
    PromptPrefixHandler,
    RegisteredExtension,
    SessionLifecycleReason,
    SessionShutdownEvent,
    SessionStartEvent,
    ToolCallHookEvent,
    ToolCallHookResult,
    ToolResultHookEvent,
    ToolResultHookResult,
    TurnEndEvent,
    TurnStartEvent,
    UiBridge,
)
from tau_coding.extensions.loader import (
    NO_ENTRY_POINT_MESSAGE,
    ExtensionSourceMetadata,
    LoadedExtension,
    load_extensions,
    project_extension_dir,
    unload_extension_modules,
)
from tau_coding.extensions.provider_registry import (
    DynamicProviderRegistry,
    ProviderRegistryCloseResult,
)
from tau_coding.extensions.providers import CreatedModelProvider, CredentialReader, DynamicProvider
from tau_coding.local_backends import LocalBackend, LocalBackendRegistry
from tau_coding.paths import TauPaths
from tau_coding.project_trust import (
    ExtensionTrustResult,
    ProjectTrustEvent,
    ProjectTrustResolution,
)
from tau_coding.provider_config import ProviderConfig, ProviderSettings
from tau_coding.resources import ResourceDiagnostic, TauResourcePaths
from tau_coding.session_types import (
    TERMINAL_COMMAND_PREFIX,
    PrefixedPrompt,
    PromptCompletion,
    PromptPrefix,
)
from tau_coding.skills import Skill
from tau_coding.system_prompt import PromptSection
from tau_coding.tool_proxy import CANCEL_GRACE_SECONDS, DEFAULT_MODEL_HINTS, executor_tool_proxy
from tau_exec import LocalExecutor, LocalWorkspace, ModelHints, ToolSpec, Workspace
from tau_exec.executor import Executor, ToolExecute, ToolPrepare
from tau_exec.extension_host import (
    SHIPPED_SOURCE_BYTES,
    ExtensionRequest,
    ProjectExtension,
    ProjectExtensions,
    ShippedFile,
)
from tau_exec.launcher import RemoteExtensions

# Host callback that delivers a message through the frontend's serialized run
# path when the session is idle. Carries the same presentation metadata as a
# queued message so custom messages render correctly whether they trigger a new
# turn or are injected into a running one.
TurnRequestedCallback = Callable[[str, "str | None", "dict[str, JSONValue] | None"], None]


class BoundModelChoice(Protocol):
    """Provider/model identifiers exposed by a bound session."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model(self) -> str: ...


class BoundSession(Protocol):
    """The slice of `CodingSession` the extension runtime binds to."""

    @property
    def cwd(self) -> Path: ...

    @property
    def workspace_label(self) -> str: ...

    @property
    def workspace(self) -> Workspace: ...

    @property
    def executor(self) -> Executor | None: ...

    def model_hints(self) -> ModelHints: ...

    @property
    def model(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    @property
    def available_providers(self) -> tuple[str, ...]: ...

    @property
    def available_model_choices(self) -> tuple[BoundModelChoice, ...]: ...

    @property
    def inference_provider(self) -> str | None: ...

    @property
    def inference_provider_mode(self) -> str: ...

    @property
    def session_id(self) -> str | None: ...

    @property
    def session_name(self) -> str | None: ...

    @property
    def thinking_level(self) -> str: ...

    @property
    def available_thinking_levels(self) -> tuple[str, ...]: ...

    @property
    def system_prompt(self) -> str: ...

    @property
    def project_trust_resolution(self) -> ProjectTrustResolution | None: ...

    @property
    def is_running(self) -> bool: ...

    @property
    def can_queue_messages(self) -> bool: ...

    @property
    def switched_off_tool_names(self) -> frozenset[str]: ...

    def set_tools_enabled(self, names: Iterable[str], enabled: bool) -> tuple[str, ...]: ...

    def run_continues_after(self, event: AgentTurnEndEvent) -> bool: ...

    @property
    def messages(self) -> tuple[AgentMessage, ...]: ...

    def queue_steering_message(
        self,
        content: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        exclude_from_context: bool = False,
    ) -> None: ...

    def queue_follow_up_message(
        self,
        content: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        exclude_from_context: bool = False,
    ) -> None: ...

    async def append_custom_entry(self, namespace: str, data: dict[str, JSONValue]) -> None: ...

    def read_custom_entries(self, namespace: str) -> tuple[dict[str, JSONValue], ...]: ...

    async def create_model_provider(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> CreatedModelProvider: ...

    def resolve_model_choice(
        self, *, provider: str | None = None, model: str | None = None
    ) -> BoundModelChoice: ...

    @property
    def provider_settings(self) -> ProviderSettings | None: ...

    @property
    def skills(self) -> Sequence[Skill]: ...

    async def set_label(self, target_id: str, label: str | None) -> object: ...

    def set_inference_provider(self, route: str | None) -> str: ...

    def refresh_system_prompt(self) -> None: ...

    async def start_child(self, spec: ChildSpec) -> ChildHandle: ...

    async def resume_child(self, child_id: str, prompt: str) -> ChildHandle: ...


@dataclass(frozen=True, slots=True)
class ExtensionCommand:
    """A slash command registered by an extension."""

    extension: str
    source_id: str
    name: str
    description: str
    usage: str
    aliases: tuple[str, ...]
    handler: ExtensionCommandHandler


@dataclass(frozen=True, slots=True)
class ExtensionPromptPrefix:
    """A prompt prefix registered by an extension."""

    extension: str
    source_id: str
    prefix: PromptPrefix
    handler: PromptPrefixHandler
    completer: PromptPrefixCompleter | None = None


@dataclass(frozen=True, slots=True)
class RegisteredExtensionTool:
    """An extension tool with its owning extension name.

    `tool` is what the loop calls. For a tool registered by `setup_executor`
    it is a proxy for the tool the executor runs, and `executor_execute` is the
    function the executor was given, which is what withdraws the tool again.

    `runs_in_executor` is true only for a proxy of a tool an executor process
    runs, where the workspace is. Every other tool, an in-process executor's
    included, runs in this process.
    """

    extension: str
    source_id: str
    tool: AgentTool
    executor_execute: ToolExecute | None = None
    runs_in_executor: bool = False


@dataclass(slots=True)
class _StopToken:
    """The cancel signal of a tool call `run_extension_tool` makes."""

    cancelled: bool = False

    def is_cancelled(self) -> bool:
        return self.cancelled


def _tool_error(text: str) -> AgentToolResult:
    """The result of a `run_extension_tool` call that did not get to run."""
    return AgentToolResult(content=[TextContent(text=text)])


@dataclass(frozen=True, slots=True)
class RegisteredToolRenderer:
    """How one tool's row is drawn, and the extension that said so."""

    extension: str
    source_id: str
    render_call: ToolCallRenderer | None
    render_result: ToolResultRenderer | None


@dataclass(frozen=True, slots=True)
class InputHookOutcome:
    """Combined outcome of running all `input` hooks over prompt text."""

    handled: bool
    text: str
    message: str | None = None


def _entry_points(extension: LoadedExtension) -> list[tuple[str, Callable[..., object]]]:
    """Return the entry points `extension` defines, in the order they are called."""
    declared = (
        ("setup_executor", extension.setup_executor),
        ("setup_loop", extension.setup_loop),
        ("setup_frontend", extension.setup_frontend),
    )
    return [(label, entry_point) for label, entry_point in declared if entry_point is not None]


class ExecutorExtensionHost(Protocol):
    """Where a runtime that defers `setup_executor` has it run: the executor process."""

    async def open_extensions(self) -> RemoteExtensions: ...


def _executor_request(
    extension: LoadedExtension,
    skipped: list[str],
    *,
    withheld: list[str] | None = None,
) -> ExtensionRequest | str:
    """How the executor process finds `extension`'s `setup_executor`, or why it cannot.

    One imported from a file has a module name only this process knows, so
    its source is sent: the file alone, or for a package every file under its
    directory. A file of a package that is not a regular file (a broken link,
    a pipe) or cannot be read is left out, and named in `skipped`. Only the
    source is sent, so a single-file extension that opens a file beside its
    own does not find it there unless its `EXECUTOR_FILES` name it. Any other
    extension is named by module, which the executor process, in this
    environment, imports as this one did.

    Given `withheld`, only a package's Python source and the files its
    `EXECUTOR_FILES` name are sent, and each of its other files is named there
    instead: an executor process in a sandbox shares what it is sent with the
    workload.
    """
    setup = extension.setup_executor
    if extension.path is not None:
        root = extension.package_dir
        if root is None:
            root = extension.path.parent
            declared, _ = _declared_files(root, extension.executor_files, skipped)
            files = [extension.path, *(file for file in declared if file != extension.path)]
        else:
            declared, matched = _declared_files(root, extension.executor_files, skipped)
            refused = matched - set(declared)
            files = sorted(file for file in _source_files(root) if file not in refused)
            if withheld is not None:
                withheld.extend(
                    file.relative_to(root).as_posix()
                    for file in files
                    if file.suffix != ".py" and file not in matched
                )
                files = [file for file in files if file.suffix == ".py"]
            files = sorted({*files, *declared})
        shipped: list[ShippedFile] = []
        size = 0
        for file in files:
            try:
                if not file.is_file():
                    raise OSError("not a regular file")
                if size + file.stat().st_size > SHIPPED_SOURCE_BYTES:
                    return f"its source and EXECUTOR_FILES are over {SHIPPED_SOURCE_BYTES} bytes"
                data = file.read_bytes()
            except OSError as error:
                if file == extension.path:
                    return f"its source could not be read: {error}"
                skipped.append(f"{file.relative_to(root).as_posix()} ({error})")
                continue
            size += len(data)
            if size > SHIPPED_SOURCE_BYTES:
                return f"its source and EXECUTOR_FILES are over {SHIPPED_SOURCE_BYTES} bytes"
            shipped.append(ShippedFile(file.relative_to(root).as_posix(), data))
        return ExtensionRequest(
            name=extension.name,
            source_id=extension.source_id,
            files=tuple(shipped),
            entry=extension.path.relative_to(root).as_posix(),
            package=extension.package_dir is not None,
        )
    module = getattr(setup, "__module__", None)
    qualname = getattr(setup, "__qualname__", None)
    if not module or not qualname or "<locals>" in qualname:
        return "it is not a module-level function, which the executor process can import"
    return ExtensionRequest(
        name=extension.name, source_id=extension.source_id, module=module, attribute=qualname
    )


def _declared_files(
    root: Path, patterns: Sequence[str], skipped: list[str]
) -> tuple[list[Path], set[Path]]:
    """The files under `root` to send for an extension's `EXECUTOR_FILES`
    `patterns`, and every file the patterns matched.

    A pattern is matched against each file's path under `root`, one part at
    a time: `**` is any number of directories, and any other part is a
    shell pattern (`fnmatch`) that matches a hidden name only if it starts
    with a dot itself. Links are not followed into directories, and
    `__pycache__` is never entered. A match that a link leads out of `root`,
    and a pattern that matches no file, are named in `skipped`.
    """
    inside = os.path.realpath(root)
    every = sorted(_files_under(root))
    found: dict[Path, None] = {}
    matched: set[Path] = set()
    for pattern in patterns:
        parts = tuple(part for part in pattern.split("/") if part not in ("", "."))
        hits = [path for path in every if _matches(parts, path.relative_to(root).parts)]
        if not hits:
            skipped.append(f"{pattern} (matches no file)")
        for path in hits:
            if path in matched:
                continue
            matched.add(path)
            real = os.path.realpath(path)
            if os.path.commonpath([inside, real]) != inside:
                skipped.append(f"{path.relative_to(root).as_posix()} (a link out of its directory)")
                continue
            found[path] = None
    return list(found), matched


def _files_under(root: Path) -> Iterator[Path]:
    """Every entry under `root` that is not a directory, by `os.walk`, which
    follows no link into a directory, leaving out `__pycache__`."""
    for directory, subdirectories, files in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        for name in files:
            yield Path(directory, name)


def _matches(pattern: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    """Whether the path `parts` matches the `pattern` parts (see `_declared_files`)."""
    if not pattern:
        return not parts
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(
            _matches(rest, parts[index:])
            for index in range(len(parts) + 1)
            if not any(part.startswith(".") for part in parts[:index])
        )
    if not parts:
        return False
    name = parts[0]
    if name.startswith(".") and not head.startswith("."):
        return False
    return fnmatchcase(name, head) and _matches(rest, parts[1:])


def _source_files(root: Path) -> Iterator[Path]:
    """The files of a package extension, leaving out caches and hidden directories."""
    for directory, subdirectories, files in os.walk(root):
        subdirectories[:] = [
            name for name in subdirectories if not name.startswith(".") and name != "__pycache__"
        ]
        for name in files:
            if not name.startswith(".") and not name.endswith(".pyc"):
                yield Path(directory, name)


def _project_refusal(
    name: str, path: Path | None, refused: Sequence[str], *, loads: bool
) -> ResourceDiagnostic:
    """Say which of a project extension's entry points are not called, and why."""
    names = " and ".join(f"`{label}`" for label in refused)
    return ResourceDiagnostic(
        kind="extension",
        name=name,
        path=path,
        message=(
            f"{names} not called: a project extension runs only"
            " where the workspace is, so it may define"
            " `setup_executor` and nothing else. Move the rest to"
            " a user extension."
        ),
        severity="warning" if loads else "error",
    )


def _call_with_context[API: LoopAPI](
    setup: Callable[[API, BuiltInExtensionContext], None],
    runtime: ExtensionRuntime,
    api: API,
) -> None:
    """Call a built-in's contextual setup with the runtime's trusted dependencies."""
    setup(api, runtime._built_in_context)


class ExtensionRuntime:
    """Owns loaded extensions and dispatches events between them and a session.

    Each runtime belongs to one prepared session snapshot. Reload and
    destination replacement stage a fresh runtime, then retire the prior
    generation only after preparation succeeds. This prevents project extension
    registrations from crossing cwd trust boundaries.
    """

    def __init__(
        self,
        *,
        ui: UiBridge | None = None,
        durable_providers: Sequence[ProviderConfig] = (),
        credentials: CredentialReader | None = None,
        environment: Mapping[str, str] | None = None,
        built_in_extensions: Sequence[BuiltInExtension] | None = None,
        paths: TauPaths | None = None,
        built_in_credentials: CredentialStore | None = None,
        built_in_http_client: httpx2.AsyncClient | None = None,
        defer_executor_setup: bool = False,
        launch: ChildLaunch | None = None,
    ) -> None:
        self._generation = ExtensionGeneration()
        # Set for a child session's runtime: see `tau_coding.child_sessions`.
        self._launch = launch
        # With the workspace in an executor process, `setup_executor` runs
        # there, once that process is known: see `attach_executor_host`.
        self._defer_executor_setup = defer_executor_setup
        self._pending_executor_setups: list[tuple[LoadedExtension, RegisteredExtension]] = []
        # A project's extensions are workspace code: with the workspace in an
        # executor process, that process finds and loads them, never the loop.
        self._pending_project: TauResourcePaths | None = None
        self._built_in_extensions = tuple(
            built_in_extension_registry.BUILT_IN_EXTENSIONS
            if built_in_extensions is None
            else built_in_extensions
        )
        self._built_ins_loaded = False
        self._durable_providers = tuple(durable_providers)
        self._provider_credentials = credentials
        self._provider_environment = environment
        built_in_paths = paths or TauPaths()
        resolved_built_in_credentials: CredentialStore = (
            built_in_credentials
            if built_in_credentials is not None
            else (
                cast(CredentialStore, credentials)
                if credentials is not None
                and all(
                    callable(getattr(credentials, name, None))
                    for name in ("set", "delete", "names")
                )
                else FileCredentialStore(credentials_path(built_in_paths))
            )
        )
        self._built_in_context = BuiltInExtensionContext(
            paths=built_in_paths,
            credential_store=resolved_built_in_credentials,
            environment=dict(environment) if environment is not None else dict(os.environ),
            http_client=built_in_http_client,
        )
        self._provider_registry = DynamicProviderRegistry(
            self._durable_providers,
            generation_id=self._generation.id,
            credentials=credentials,
            environment=environment,
        )
        self._local_backend_registry = LocalBackendRegistry(
            self._provider_registry,
            generation_id=self._generation.id,
        )
        self._retired_provider_registries: list[DynamicProviderRegistry] = []
        self._retired_local_backend_registries: list[LocalBackendRegistry] = []
        self._extensions: list[RegisteredExtension] = []
        self._tools: dict[str, RegisteredExtensionTool] = {}
        self._commands: dict[str, ExtensionCommand] = {}
        self._prompt_prefixes: dict[str, ExtensionPromptPrefix] = {}
        self._failed_completers: set[str] = set()
        self._prompt_guidelines: list[tuple[str, str, str]] = []
        self._prompt_sections: list[tuple[str, str, PromptSection]] = []
        self._compaction_instructions: list[tuple[str, str, str]] = []
        self._skill_dirs: list[tuple[str, str, Path]] = []
        # Variable name -> (owning source, value), for the session's tool calls.
        self._tool_env: dict[str, tuple[str, str]] = {}
        self._message_renderers: dict[str, tuple[str, str, MessageRenderer]] = {}
        # Keyed by tool name and registering extension: which of them draws
        # a row is decided when the row is drawn, by who owns the tool then.
        self._tool_renderers: dict[tuple[str, str], RegisteredToolRenderer] = {}
        self._renderer_failures_reported: set[str] = set()
        # Where `setup_executor` tools are published. One executor serves one
        # load generation; it is made when the first such tool registers. Its
        # own workspace serves only a call made with no session bound.
        self._workspace_root: Path | None = None
        self._executor: LocalExecutor | None = None
        self._workspaces: list[LocalWorkspace | RemoteExtensions] = []
        self._closing_workspaces: set[asyncio.Task[None]] = set()
        # The shared event bus (``tau.events``): (owner, channel, handler), in
        # subscription order, and the tasks its async handlers are running.
        self._bus_handlers: list[tuple[str, str, BusHandler]] = []
        self._bus_tasks: set[asyncio.Task[object]] = set()
        self._load_diagnostics: list[ResourceDiagnostic] = []
        self._runtime_diagnostics: list[ResourceDiagnostic] = []
        # Keep constructor-provided paths visible until ``load`` installs the
        # authoritative resource-path snapshot.
        self._paths: TauPaths = paths or TauPaths()
        self._session: BoundSession | None = None
        self._ui: UiBridge = ui or NullUiBridge()
        self._turn_requested: TurnRequestedCallback | None = None
        self._harness_unsubscribe: Callable[[], None] | None = None
        self._extension_turn_index = 0

    # -- loading -----------------------------------------------------------

    def load(
        self,
        paths: TauResourcePaths,
        *,
        extra_paths: Sequence[Path] = (),
        include_resource_dirs: bool = True,
        include_project_dir: bool = False,
        include_user_dir: bool = True,
    ) -> None:
        """Load built-ins, then discover extensions and run isolated setup."""
        self._paths = paths.paths or TauPaths(
            home=paths.root,
            agents_home=paths.agents_root or Path.home() / ".agents",
        )
        if paths.cwd is not None:
            self._workspace_root = paths.cwd
        self._load_built_ins()
        if self._defer_executor_setup and include_project_dir and include_resource_dirs:
            self._pending_project = paths
            include_project_dir = False
        result = load_extensions(
            paths,
            extra_paths=extra_paths,
            include_resource_dirs=include_resource_dirs,
            include_project_dir=include_project_dir,
            include_user_dir=include_user_dir,
        )
        self._load_diagnostics.extend(result.diagnostics)
        for extension in result.extensions:
            self._setup_extension(extension)

    def _load_built_ins(self) -> None:
        """Load each trusted declaration once, before filesystem sources."""
        if self._built_ins_loaded:
            return
        self._built_ins_loaded = True
        for declaration in self._built_in_extensions:
            setup_loop = declaration.setup_loop
            if declaration.setup_loop_with_context is not None:
                setup_loop = partial(_call_with_context, declaration.setup_loop_with_context, self)
            self._setup_extension(
                LoadedExtension(
                    name=declaration.name,
                    path=None,
                    source_id=declaration.source_id,
                    source="built-in",
                    hidden=declaration.hidden,
                    setup_loop=setup_loop,
                    setup_executor=declaration.setup_executor,
                    setup_frontend=declaration.setup_frontend,
                )
            )

    @property
    def active(self) -> bool:
        """Return whether this runtime generation still owns live registrations."""
        return self._generation.active

    def retire(self) -> None:
        """Invalidate this generation and release all source-owned work."""
        if not self._generation.active:
            return
        # Replacement callers clear host UI before a successor uses the shared
        # bridge; clearing here could erase that successor's freshly mounted UI.
        # Provider retirement synchronously detaches every layer and requests
        # cancellation of generation-owned provider and backend work.
        self._local_backend_registry.retire()
        self._provider_registry.retire()
        self._generation.invalidate()
        if self._harness_unsubscribe is not None:
            self._harness_unsubscribe()
            self._harness_unsubscribe = None
        self._extensions.clear()
        self._tools.clear()
        self._commands.clear()
        self._prompt_prefixes.clear()
        self._failed_completers.clear()
        self._prompt_guidelines.clear()
        self._prompt_sections.clear()
        self._compaction_instructions.clear()
        self._skill_dirs.clear()
        self._tool_env.clear()
        self._message_renderers.clear()
        self._tool_renderers.clear()
        self._executor = None
        self._pending_executor_setups.clear()
        self._pending_project = None
        self._renderer_failures_reported.clear()
        self._bus_handlers.clear()
        self._cancel_bus_tasks()
        self._turn_requested = None
        self._session = None

    async def aclose(self) -> ProviderRegistryCloseResult:
        """Retire this generation and report drain or bounded containment."""
        self.retire()
        provider_registries = (*self._retired_provider_registries, self._provider_registry)
        backend_registries = (
            *self._retired_local_backend_registries,
            self._local_backend_registry,
        )
        workspaces, self._workspaces = self._workspaces, []
        try:
            _, provider_results, _, _ = await asyncio.gather(
                asyncio.gather(*(registry.aclose() for registry in backend_registries)),
                asyncio.gather(*(registry.aclose() for registry in provider_registries)),
                asyncio.gather(
                    *(workspace.aclose() for workspace in workspaces), return_exceptions=True
                ),
                asyncio.gather(*self._closing_workspaces, return_exceptions=True),
            )
            self._retired_provider_registries = [
                registry
                for registry, result in zip(provider_registries, provider_results, strict=True)
                if not result.drained and registry is not self._provider_registry
            ]
            self._retired_local_backend_registries = []
            contained = sum(result.contained_discovery_tasks for result in provider_results)
            return ProviderRegistryCloseResult(
                drained=contained == 0,
                contained_discovery_tasks=contained,
            )
        finally:
            self._generation.invalidate()
            if self._harness_unsubscribe is not None:
                self._harness_unsubscribe()
                self._harness_unsubscribe = None

    def _close_workspaces_in_background(self) -> None:
        """Close the outgoing generation's workspaces, which stops their commands.

        Extensions loaded in the executor process are let go of the same way.

        A reload is not awaited, so the closing runs as tasks that `aclose`
        waits for. With no event loop running there is nothing a workspace
        could have started, and they are left for `aclose`.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        workspaces, self._workspaces = self._workspaces, []
        for workspace in workspaces:
            task = loop.create_task(workspace.aclose())
            self._closing_workspaces.add(task)
            task.add_done_callback(self._workspace_closed)

    def _workspace_closed(self, task: asyncio.Task[None]) -> None:
        self._closing_workspaces.discard(task)
        if not task.cancelled():
            task.exception()  # retrieved, so a failed close is not logged as lost

    def reset_for_reload(self) -> None:
        """Drop all registrations and imported modules ahead of a re-load.

        Also invalidates the current extension generation (Pi's ``invalidate``
        parity): any `tau` API object, context, or ui facade captured before
        the reload — including one held by a still-running background task —
        raises :class:`ExtensionError` on its next use instead of acting
        against the fresh registration set. Session rebinding does not come
        through here and never invalidates.
        """
        # Host-side extension UI (slot widgets, main views, key interceptors)
        # belongs to the outgoing generation. Tear it down while that generation
        # is still active so host cleanup triggered by component disposal can
        # safely use its API; only then make every captured API/context stale.
        self.clear_ui_components()
        self._local_backend_registry.retire()
        self._retired_local_backend_registries.append(self._local_backend_registry)
        self._provider_registry.retire()
        self._retired_provider_registries.append(self._provider_registry)
        self._generation.invalidate()
        self._generation = ExtensionGeneration()
        self._built_ins_loaded = False
        self._provider_registry = DynamicProviderRegistry(
            self._durable_providers,
            generation_id=self._generation.id,
            credentials=self._provider_credentials,
            environment=self._provider_environment,
        )
        self._local_backend_registry = LocalBackendRegistry(
            self._provider_registry,
            generation_id=self._generation.id,
        )
        if self._harness_unsubscribe is not None:
            self._harness_unsubscribe()
            self._harness_unsubscribe = None
        self._extensions.clear()
        self._tools.clear()
        self._commands.clear()
        self._prompt_prefixes.clear()
        self._failed_completers.clear()
        self._prompt_guidelines.clear()
        self._prompt_sections.clear()
        self._compaction_instructions.clear()
        self._skill_dirs.clear()
        self._tool_env.clear()
        self._message_renderers.clear()
        self._tool_renderers.clear()
        self._executor = None
        self._pending_executor_setups.clear()
        self._pending_project = None
        self._close_workspaces_in_background()
        self._renderer_failures_reported.clear()
        self._bus_handlers.clear()
        self._cancel_bus_tasks()
        self._load_diagnostics.clear()
        self._runtime_diagnostics.clear()
        unload_extension_modules()

    def _setup_extension(self, extension: LoadedExtension) -> None:
        source_id = extension.source_id
        if self._extension_by_source(source_id) is not None:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension.name,
                    path=extension.path,
                    message="duplicate extension source ignored (first-loaded wins)",
                )
            )
            return
        entry_points = _entry_points(extension)
        if extension.source == "project":
            # Code that lives in the workspace runs where the workspace is, and
            # nowhere else: the loop and the frontend never execute it.
            refused = [label for label, _ in entry_points if label != "setup_executor"]
            entry_points = [entry for entry in entry_points if entry[0] == "setup_executor"]
            if refused:
                self._load_diagnostics.append(
                    _project_refusal(
                        extension.name, extension.path, refused, loads=bool(entry_points)
                    )
                )
                if not entry_points:
                    return
        api = LoopAPI(self, extension.name, self._generation, source_id=source_id)
        registered = RegisteredExtension(
            name=extension.name,
            source_id=source_id,
            path=extension.path,
            api=api,
            source=extension.source,
            hidden=extension.hidden,
        )
        self._extensions.append(registered)
        # The executor's tools are published first, so that the loop's setup
        # sees them, and the frontend last, when everything it may draw exists.
        # Deferred, they are published after every extension's other setup.
        deferred = self._defer_executor_setup and extension.setup_executor is not None
        steps: list[tuple[str, Callable[[], object]]] = []
        for label, entry_point in entry_points:
            if deferred and label == "setup_executor":
                continue
            entry_api: LoopAPI | ExecutorAPI | FrontendAPI = api
            if label == "setup_executor":
                entry_api = ExecutorAPI(self, extension.name, self._generation, source_id=source_id)
            elif label == "setup_frontend":
                entry_api = FrontendAPI(self, extension.name, self._generation, source_id=source_id)
            steps.append((label, partial(entry_point, entry_api)))
        if not entry_points:
            self._extensions.remove(registered)
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension.name,
                    path=extension.path,
                    message="extension defines no entry point",
                    severity="error",
                )
            )
            return
        for label, step in steps:
            try:
                step()
            except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
                self._setup_failed(extension, registered, f"{label} failed: {exc!r}")
                return
        if deferred:
            self._pending_executor_setups.append((extension, registered))

    def _setup_failed(
        self, extension: LoadedExtension, registered: RegisteredExtension, why: str
    ) -> None:
        """Unload an extension one of whose entry points failed, and say why.

        An extension loads whole or not at all: what its other entry points
        registered goes with the one that failed.
        """
        if registered in self._extensions:
            self._extensions.remove(registered)
        self._remove_registrations(extension.source_id)
        self._load_diagnostics.append(
            ResourceDiagnostic(
                kind="extension",
                name=extension.name,
                path=extension.path,
                message=f"built-in {why}" if extension.source == "built-in" else why,
                severity="error",
            )
        )

    async def attach_executor_host(
        self, host: ExecutorExtensionHost | None, *, source_only: bool = False
    ) -> None:
        """Run the deferred `setup_executor`s, in `host`'s process or, without one, here.

        In the executor process each extension's code is loaded afresh (see
        `tau_exec.extension_host`); the loop is offered a proxy for each tool
        it publishes. An extension whose `setup_executor` fails there, or
        cannot be loaded there, is unloaded here too. With `source_only`, a
        package extension's files other than its Python source are not sent.
        """
        project, self._pending_project = self._pending_project, None
        if host is None and project is not None:
            # No executor process: the project's extensions load here, as they
            # do in-process.
            result = load_extensions(project, include_project_dir=True, include_user_dir=False)
            self._load_diagnostics.extend(result.diagnostics)
            for extension in result.extensions:
                self._setup_extension(extension)
        project_directory = None if project is None else project_extension_dir(project)
        pending, self._pending_executor_setups = self._pending_executor_setups, []
        pending = [entry for entry in pending if entry[1] in self._extensions]
        if host is None:
            for extension, registered in pending:
                assert extension.setup_executor is not None
                api = ExecutorAPI(
                    self, extension.name, self._generation, source_id=extension.source_id
                )
                try:
                    extension.setup_executor(api)
                except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
                    self._setup_failed(extension, registered, f"setup_executor failed: {exc!r}")
            return
        if not pending and project_directory is None:
            return
        # (extension name, source ID, the tools it published there)
        loaded: list[tuple[str, str, tuple[str, ...]]] = []
        try:
            remote = await host.open_extensions()
            self._workspaces.append(remote)
            for extension, registered in pending:
                skipped: list[str] = []
                withheld: list[str] | None = [] if source_only else None
                request = _executor_request(extension, skipped, withheld=withheld)
                if withheld:
                    self._load_diagnostics.append(
                        ResourceDiagnostic(
                            kind="extension",
                            name=extension.name,
                            path=extension.package_dir,
                            message=(
                                "not sent to the executor process, which is in a sandbox,"
                                f" being no Python source: {', '.join(withheld)}"
                            ),
                            severity="info",
                        )
                    )
                if skipped:
                    self._load_diagnostics.append(
                        ResourceDiagnostic(
                            kind="extension",
                            name=extension.name,
                            path=extension.package_dir or extension.path,
                            message=(f"not sent to the executor process: {', '.join(skipped)}"),
                        )
                    )
                if isinstance(request, str):
                    self._setup_failed(
                        extension,
                        registered,
                        f"setup_executor could not run in the executor process: {request}",
                    )
                    continue
                outcome = await remote.load(request)
                for note in outcome.notes:
                    self._load_diagnostics.append(
                        ResourceDiagnostic(
                            kind="extension",
                            name=extension.name,
                            message=note.message,
                            severity=note.severity,
                        )
                    )
                if outcome.unloadable is not None:
                    self._setup_failed(
                        extension,
                        registered,
                        "setup_executor could not run in the executor process:"
                        f" {outcome.unloadable}",
                    )
                elif outcome.failed is not None:
                    self._setup_failed(
                        extension, registered, f"setup_executor failed: {outcome.failed}"
                    )
                else:
                    loaded.append((extension.name, extension.source_id, outcome.tools))
            if project_directory is not None:
                loaded.extend(
                    self._project_loaded(await remote.load_project(str(project_directory)))
                )
            specs = {spec.name: spec for spec in await remote.executor.tool_specs()}
        except Exception as gone:  # noqa: BLE001 - extensions are an isolation boundary
            # The daemon gone (`ExecutorProcessGone`), or a failure it could
            # not report as one extension's: none of them is loaded there, and
            # the session goes on without them.
            for extension, registered in pending:
                if registered in self._extensions:
                    self._setup_failed(
                        extension,
                        registered,
                        f"setup_executor could not run in the executor process: {gone}",
                    )
            for _, source_id, _ in loaded:
                registered_project = self._extension_by_source(source_id)
                if registered_project is not None and registered_project.source == "project":
                    self._extensions.remove(registered_project)
            if project_directory is not None:
                self._load_diagnostics.append(
                    ResourceDiagnostic(
                        kind="extension",
                        path=project_directory,
                        message=(
                            "the project's extensions could not be loaded in the executor"
                            f" process: {gone}"
                        ),
                        severity="error",
                    )
                )
            return
        executor = remote.executor
        for extension_name, source_id, tools in loaded:
            for name in tools:
                if name not in specs:
                    # The executor process named a tool it does not describe.
                    self._load_diagnostics.append(
                        ResourceDiagnostic(
                            kind="extension",
                            name=extension_name,
                            message=(
                                f"tool `{name}` was reported loaded but the executor"
                                " process does not describe it; ignoring it"
                            ),
                            severity="error",
                        )
                    )
                    continue
                if self._tool_name_taken(extension_name, name):
                    continue
                self._tools[name] = RegisteredExtensionTool(
                    extension=extension_name,
                    source_id=source_id,
                    tool=executor_tool_proxy(
                        executor,
                        specs[name],
                        workspace=lambda: self._call_workspace(executor),
                        hints=self._call_hints,
                        env=lambda: self.tool_env,
                    ),
                    runs_in_executor=True,
                )

    def _project_loaded(self, project: ProjectExtensions) -> list[tuple[str, str, tuple[str, ...]]]:
        """Register the project extensions the executor process loaded, and say what it found.

        Each is told of as it would be had it loaded here: which entry points
        were not called, and why one did not load.
        """
        for problem in project.problems:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=problem.name,
                    path=Path(problem.path),
                    message=problem.message,
                    severity=problem.severity,
                )
            )
        loaded: list[tuple[str, str, tuple[str, ...]]] = []
        for found in project.extensions:
            path = Path(found.path)
            outcome = found.outcome

            def error(message: str, found: ProjectExtension = found, path: Path = path) -> None:
                self._load_diagnostics.append(
                    ResourceDiagnostic(
                        kind="extension",
                        name=found.name,
                        path=path,
                        message=message,
                        severity="error",
                    )
                )

            if self._extension_by_source(found.source_id) is not None:
                self._load_diagnostics.append(
                    ResourceDiagnostic(
                        kind="extension",
                        name=found.name,
                        path=path,
                        message="duplicate extension source ignored (first-loaded wins)",
                    )
                )
                continue
            if outcome.unloadable is not None:
                error(outcome.unloadable)
                continue
            if not found.entry_points:
                error(NO_ENTRY_POINT_MESSAGE)
                continue
            refused = [label for label in found.entry_points if label != "setup_executor"]
            loads = "setup_executor" in found.entry_points
            if refused:
                self._load_diagnostics.append(
                    _project_refusal(found.name, path, refused, loads=loads)
                )
            for note in outcome.notes:
                self._load_diagnostics.append(
                    ResourceDiagnostic(
                        kind="extension",
                        name=found.name,
                        message=note.message,
                        severity=note.severity,
                    )
                )
            if not loads:
                continue
            if outcome.failed is not None:
                error(f"setup_executor failed: {outcome.failed}")
                continue
            self._extensions.append(
                RegisteredExtension(
                    name=found.name,
                    source_id=found.source_id,
                    path=path,
                    api=LoopAPI(self, found.name, self._generation, source_id=found.source_id),
                    source="project",
                )
            )
            loaded.append((found.name, found.source_id, outcome.tools))
        return loaded

    def _remove_registrations(self, source_id: str) -> None:
        if self._executor is not None:
            for name, registration in self._tools.items():
                if (
                    registration.source_id == source_id
                    and registration.executor_execute is not None
                ):
                    self._executor.unregister_tool(name, registration.executor_execute)
        self._tool_renderers = {
            key: renderer
            for key, renderer in self._tool_renderers.items()
            if renderer.source_id != source_id
        }
        self._tools = {
            name: registration
            for name, registration in self._tools.items()
            if registration.source_id != source_id
        }
        self._commands = {
            name: command
            for name, command in self._commands.items()
            if command.source_id != source_id
        }
        self._prompt_prefixes = {
            mark: registered
            for mark, registered in self._prompt_prefixes.items()
            if registered.source_id != source_id
        }
        self._prompt_guidelines = [
            (owner, extension, guideline)
            for owner, extension, guideline in self._prompt_guidelines
            if owner != source_id
        ]
        self._prompt_sections = [
            (owner, extension, section)
            for owner, extension, section in self._prompt_sections
            if owner != source_id
        ]
        self._compaction_instructions = [
            (owner, extension, text)
            for owner, extension, text in self._compaction_instructions
            if owner != source_id
        ]
        self._skill_dirs = [
            (owner, extension, skill_dir)
            for owner, extension, skill_dir in self._skill_dirs
            if owner != source_id
        ]
        self._tool_env = {
            name: entry for name, entry in self._tool_env.items() if entry[0] != source_id
        }
        self._message_renderers = {
            custom_type: registration
            for custom_type, registration in self._message_renderers.items()
            if registration[0] != source_id
        }
        self._bus_handlers = [entry for entry in self._bus_handlers if entry[0] != source_id]
        self._provider_registry.unregister_source(source_id)
        self._local_backend_registry.unregister_source(source_id)

    # -- registration (called through LoopAPI) -------------------------

    def register_provider(self, source_id: str, provider: DynamicProvider) -> None:
        """Register or atomically replace one exact extension source layer."""
        self._provider_registry.register(source_id, provider)

    def update_provider(self, source_id: str, provider: DynamicProvider) -> bool:
        """Publish a provider snapshot without invalidating paired backends."""
        return self._provider_registry.update(source_id, provider)

    def register_local_backend(self, source_id: str, backend: LocalBackend) -> None:
        """Register a backend against its exact source-owned provider layer."""
        self._local_backend_registry.register(source_id, backend)

    def register_tool(self, source_id: str, extension_name: str, tool: AgentTool) -> None:
        """Register a loop-placed extension tool; first registration per name wins."""
        if self._tool_name_taken(extension_name, tool.name):
            return
        if tool.render_call is not None or tool.render_result is not None:
            # Drawing belongs to the frontend, which may not be this process.
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message=(
                        f"tool `{tool.name}` sets `render_call`/`render_result`, which"
                        " `setup_loop` ignores; register them in `setup_frontend` with"
                        " `api.register_tool_renderer`"
                    ),
                )
            )
            tool = replace(tool, render_call=None, render_result=None)
        self._tools[tool.name] = RegisteredExtensionTool(
            extension=extension_name,
            source_id=source_id,
            tool=tool,
        )

    def register_executor_tool(
        self,
        source_id: str,
        extension_name: str,
        spec: ToolSpec,
        execute: ToolExecute,
        *,
        prepare_arguments: ToolPrepare | None = None,
    ) -> None:
        """Publish a tool on the executor and offer the loop a proxy for it.

        First registration per name wins, across both kinds of tool.
        """
        if self._tool_name_taken(extension_name, spec.name):
            return
        spec = replace(spec, has_prepare=prepare_arguments is not None)
        executor = self.executor
        try:
            executor.register_tool(spec, execute, prepare_arguments=prepare_arguments)
        except ValueError as exc:
            # The executor is strict about a name it already has. Here that is
            # one extension's clash, which must not stop the others loading.
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message=f"tool `{spec.name}` not registered: {exc}",
                )
            )
            return
        self._tools[spec.name] = RegisteredExtensionTool(
            extension=extension_name,
            source_id=source_id,
            tool=executor_tool_proxy(
                executor,
                spec,
                workspace=lambda: self._call_workspace(executor),
                hints=self._call_hints,
                env=lambda: self.tool_env,
            ),
            executor_execute=execute,
        )

    async def _call_workspace(self, executor: Executor) -> Workspace:
        """Return the handle a call of an executor tool acts on.

        It is the bound session's, read at each call: the session that offers
        the tool is the one whose files it touches, and a session that takes
        over this runtime brings its own handle. Only a call made with no
        session bound, or through a stand-in that has no workspace, falls back
        to the executor's own.
        """
        workspace: Workspace | None = getattr(self._session, "workspace", None)
        if workspace is not None:
            return workspace
        return await executor.workspace()

    def _call_hints(self) -> ModelHints:
        """Return what a call is told about the bound session's active model."""
        hints: Callable[[], ModelHints] | None = getattr(self._session, "model_hints", None)
        return DEFAULT_MODEL_HINTS if hints is None else hints()

    def _tool_name_taken(self, extension_name: str, tool_name: str) -> bool:
        """Report a tool name that is already registered; return whether it is."""
        existing = self._tools.get(tool_name)
        if existing is None:
            return False
        self._load_diagnostics.append(
            ResourceDiagnostic(
                kind="extension",
                name=extension_name,
                message=(
                    f"tool `{tool_name}` already registered by extension"
                    f" `{existing.extension}`; ignoring duplicate"
                ),
            )
        )
        return True

    @property
    def executor(self) -> LocalExecutor:
        """Return the executor that runs this generation's `setup_executor` tools.

        It is in this process. A tool call acts on the bound session's
        workspace (see `_call_workspace`); the workspace made here, over the
        session's working directory, stands in while no session is bound.
        """
        if self._executor is None:
            workspace = LocalWorkspace(self._workspace_root or Path.cwd())
            self._workspaces.append(workspace)
            self._executor = LocalExecutor(workspace)
        return self._executor

    def register_tool_renderer(
        self,
        source_id: str,
        extension_name: str,
        tool_name: str,
        *,
        render_call: ToolCallRenderer | None = None,
        render_result: ToolResultRenderer | None = None,
    ) -> None:
        """Register how a tool's row is drawn.

        A tool's row is drawn by the extension that registered the tool, as it
        was when the renderers were fields of the tool. Ownership is decided
        when a row is drawn, not here, so a renderer may be registered before
        its tool, and for a tool a `session_start` handler registers later.
        An extension's own second renderer for a name is a duplicate.
        """
        normalized = tool_name.strip()
        if not normalized:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message="empty tool name for tool renderer ignored",
                )
            )
            return
        existing = self._tool_renderers.get((normalized, source_id))
        if existing is not None:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message=(
                        f"tool renderer for `{normalized}` already registered by"
                        f" extension `{existing.extension}`; ignoring duplicate"
                    ),
                )
            )
            return
        self._tool_renderers[normalized, source_id] = RegisteredToolRenderer(
            extension=extension_name,
            source_id=source_id,
            render_call=render_call,
            render_result=render_result,
        )

    def _tool_renderer(self, tool_name: str) -> RegisteredToolRenderer | None:
        """Return the renderers for a tool's row and the extension to blame for them.

        They are the ones registered by the extension that owns the tool. A
        renderer another extension registered for the name loses, and is
        diagnosed the first time the row is drawn.
        """
        owner = self._tools.get(tool_name)
        if owner is None:
            return None
        for (name, source_id), renderer in self._tool_renderers.items():
            if name != tool_name or source_id == owner.source_id:
                continue
            reported = f"renderer_owner:{name}:{source_id}"
            if reported in self._renderer_failures_reported:
                continue
            self._renderer_failures_reported.add(reported)
            self._runtime_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=renderer.extension,
                    message=(
                        f"tool renderer for `{name}` ignored: the tool belongs to"
                        f" extension `{owner.extension}`; an extension draws the rows"
                        " of its own tools"
                    ),
                )
            )
        return self._tool_renderers.get((tool_name, owner.source_id))

    def register_command(
        self,
        source_id: str,
        extension_name: str,
        name: str,
        handler: ExtensionCommandHandler,
        *,
        description: str = "",
        usage: str | None = None,
        aliases: tuple[str, ...] = (),
    ) -> None:
        """Register an extension slash command; first registration wins."""
        normalized = name.strip().removeprefix("/").lower()
        existing = self._commands.get(normalized)
        if existing is not None:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message=(
                        f"command `/{normalized}` already registered by extension"
                        f" `{existing.extension}`; ignoring duplicate"
                    ),
                )
            )
            return
        self._commands[normalized] = ExtensionCommand(
            extension=extension_name,
            source_id=source_id,
            name=normalized,
            description=description,
            usage=usage or f"/{normalized}",
            aliases=aliases,
            handler=handler,
        )

    def register_prompt_prefix(
        self,
        source_id: str,
        extension_name: str,
        prefix: str,
        handler: PromptPrefixHandler,
        *,
        description: str,
        runs_during_run: bool = False,
        complete: PromptPrefixCompleter | None = None,
    ) -> None:
        """Register an extension's prompt prefix; first registration wins."""
        problem = _prompt_prefix_problem(prefix)
        existing = self._prompt_prefixes.get(prefix)
        if problem is None and existing is not None:
            problem = f"already registered by extension `{existing.extension}`; ignoring duplicate"
        if problem is not None:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message=f"prompt prefix `{prefix}` {problem}",
                )
            )
            return
        self._prompt_prefixes[prefix] = ExtensionPromptPrefix(
            extension=extension_name,
            source_id=source_id,
            prefix=PromptPrefix(
                prefix,
                description,
                runs_during_run=runs_during_run,
                completes=complete is not None,
            ),
            handler=handler,
            completer=complete,
        )

    @property
    def prompt_prefixes(self) -> tuple[PromptPrefix, ...]:
        """The prompt prefixes extensions registered, in registration order."""
        return tuple(registered.prefix for registered in self._prompt_prefixes.values())

    async def run_prompt_prefix(self, prompt: PrefixedPrompt) -> str | None:
        """Run a prompt typed with an extension's prefix, and return its notice.

        Raises `KeyError` for a prefix no extension registered. A handler that
        fails is recorded, and its failure is the notice.
        """
        registered = self._prompt_prefixes[prompt.prefix]
        try:
            notice = await _resolve(
                registered.handler(prompt, self._fresh_context(registered.source_id))
            )
        except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
            self._record_runtime_failure(
                registered.extension, f"prompt prefix {prompt.prefix}", exc
            )
            return f"{prompt.prefix} failed: {exc}"
        return notice if isinstance(notice, str) else None

    async def complete_prompt_prefix(
        self, prefix: str, text: str, cursor: int
    ) -> PromptCompletion | None:
        """Complete the text typed after an extension's prefix, or None.

        None also for a prefix that does not complete or that no extension
        registered. A completer that fails is recorded once, not on every key.
        """
        registered = self._prompt_prefixes.get(prefix)
        if registered is None or registered.completer is None:
            return None
        try:
            answer = await _resolve(
                registered.completer(text, cursor, self._fresh_context(registered.source_id))
            )
        except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
            if prefix not in self._failed_completers:
                self._failed_completers.add(prefix)
                self._record_runtime_failure(
                    registered.extension, f"prompt prefix {prefix} completion", exc
                )
            return None
        return answer if isinstance(answer, PromptCompletion) else None

    def register_message_renderer(
        self,
        source_id: str,
        extension_name: str,
        custom_type: str,
        renderer: MessageRenderer,
    ) -> None:
        """Register a custom-message renderer; first registration per type wins."""
        normalized = custom_type.strip()
        if not normalized:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message="empty custom_type for message renderer ignored",
                )
            )
            return
        existing = self._message_renderers.get(normalized)
        if existing is not None:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message=(
                        f"message renderer for `{normalized}` already registered by"
                        f" extension `{existing[1]}`; ignoring duplicate"
                    ),
                )
            )
            return
        self._message_renderers[normalized] = (source_id, extension_name, renderer)

    def bus_on(self, source_id: str, channel: str, handler: BusHandler) -> Callable[[], None]:
        """Subscribe ``handler`` to ``channel`` on the shared bus; returns its unsubscribe."""
        entry = (source_id, channel, handler)
        self._bus_handlers.append(entry)

        def unsubscribe() -> None:
            for index, existing in enumerate(self._bus_handlers):
                if existing is entry:
                    del self._bus_handlers[index]
                    return

        return unsubscribe

    def bus_emit(self, channel: str, data: object) -> None:
        """Hand ``data`` to every handler on ``channel``, in subscription order.

        Fire-and-forget, as Pi's ``events.emit``: a handler that returns an
        awaitable is scheduled on the running loop, and one that raises, at once
        or later, is recorded as a runtime diagnostic without stopping the rest.
        """
        event = f"events:{channel}"
        for source_id, subscribed, handler in tuple(self._bus_handlers):
            if subscribed != channel:
                continue
            name = self._extension_display_name(source_id)
            try:
                result = handler(data)
            except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
                self._record_runtime_failure(name, event, exc)
                continue
            if not isawaitable(result):
                continue
            try:
                task = asyncio.ensure_future(result)
            except RuntimeError as exc:  # no running loop to schedule it on
                if asyncio.iscoroutine(result):
                    result.close()
                self._record_runtime_failure(name, event, exc)
                continue
            self._bus_tasks.add(task)
            task.add_done_callback(partial(self._bus_task_done, name, event))

    def _cancel_bus_tasks(self) -> None:
        """Stop async bus handlers, which must not outlive their extension."""
        for task in tuple(self._bus_tasks):
            with contextlib.suppress(RuntimeError):  # its event loop has already closed
                task.cancel()
        self._bus_tasks.clear()

    def _bus_task_done(self, name: str, event: str, task: asyncio.Task[object]) -> None:
        self._bus_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if isinstance(exc, Exception):
            self._record_runtime_failure(name, event, exc)

    def render_custom_message(
        self,
        custom_type: str,
        content: str,
        details: Mapping[str, JSONValue] | None,
        expanded: bool,
    ) -> str | None:
        """Render a custom message to markup, or ``None`` to fall back to raw text.

        Installed into every render path (TUI state, print transcript). A missing
        renderer or a renderer that raises or returns a non-string yields
        ``None`` so the frontend renders the raw ``content`` instead of crashing.
        Failures are diagnosed once per ``custom_type`` (render paths re-run on
        every redraw, which would otherwise grow diagnostics without bound).
        """
        registration = self._message_renderers.get(custom_type)
        if registration is None:
            return None
        _, extension_name, renderer = registration
        view = CustomMessageView(custom_type=custom_type, content=content, details=details)
        options = MessageRenderOptions(expanded=expanded)
        try:
            markup = renderer(view, options)
        except Exception as exc:  # noqa: BLE001 - a renderer must never crash the frontend
            if custom_type not in self._renderer_failures_reported:
                self._renderer_failures_reported.add(custom_type)
                self._record_runtime_failure(extension_name, f"message_renderer:{custom_type}", exc)
            return None
        if not isinstance(markup, str):
            if custom_type not in self._renderer_failures_reported:
                self._renderer_failures_reported.add(custom_type)
                self._record_bad_result(extension_name, f"message_renderer:{custom_type}", markup)
            return None
        return markup

    def render_tool_call(
        self,
        name: str,
        arguments: Mapping[str, JSONValue],
    ) -> str | None:
        """Render a tool call via its tool's `render_call`, or ``None``.

        Installed into frontends as the tool-call display resolver. A tool
        without a `render_call`, or a renderer that raises or returns a
        non-string, yields ``None`` so the frontend falls back to its
        generic invocation formatting. Failures are diagnosed once per tool
        name (render paths re-run on every redraw).
        """
        registered = self._tool_renderer(name)
        if registered is None or registered.render_call is None:
            return None
        try:
            line = registered.render_call(arguments)
        except Exception as exc:  # noqa: BLE001 - a renderer must never crash the frontend
            if name not in self._renderer_failures_reported:
                self._renderer_failures_reported.add(name)
                self._record_runtime_failure(registered.extension, f"render_call:{name}", exc)
            return None
        if line is not None and not isinstance(line, str):
            if name not in self._renderer_failures_reported:
                self._renderer_failures_reported.add(name)
                self._record_bad_result(registered.extension, f"render_call:{name}", line)
            return None
        return line

    def render_tool_result(
        self,
        tool_name: str,
        result: AgentToolResult,
        expanded: bool,
    ) -> str | None:
        """Render a named tool's result via `render_result`, or ``None``.

        Installed into frontends as the tool-result display resolver, the
        counterpart of `render_tool_call` for the other end of the row's
        lifecycle. A tool without a `render_result`, or a renderer that raises
        or returns a non-string, yields ``None`` so the frontend falls back to
        its generic result formatting. Failures are diagnosed once per tool
        name (render paths re-run on every redraw).
        """
        registered = self._tool_renderer(tool_name)
        if registered is None or registered.render_result is None:
            return None
        failure_key = f"render_result:{tool_name}"
        try:
            markup = registered.render_result(result, expanded=expanded)
        except Exception as exc:  # noqa: BLE001 - a renderer must never crash the frontend
            if failure_key not in self._renderer_failures_reported:
                self._renderer_failures_reported.add(failure_key)
                self._record_runtime_failure(
                    registered.extension, f"render_result:{tool_name}", exc
                )
            return None
        if markup is not None and not isinstance(markup, str):
            if failure_key not in self._renderer_failures_reported:
                self._renderer_failures_reported.add(failure_key)
                self._record_bad_result(registered.extension, f"render_result:{tool_name}", markup)
            return None
        return markup

    def register_prompt_guideline(
        self, source_id: str, extension_name: str, guideline: str
    ) -> None:
        """Register a standalone system-prompt guideline line."""
        normalized = guideline.strip()
        if not normalized:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message="empty prompt guideline ignored",
                )
            )
            return
        self._prompt_guidelines.append((source_id, extension_name, normalized))

    def register_prompt_section(
        self,
        source_id: str,
        extension_name: str,
        title: str | None,
        body: str,
    ) -> None:
        """Register a free-form system-prompt section."""
        normalized_body = body.strip()
        if not normalized_body:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message="empty prompt section ignored",
                )
            )
            return
        normalized_title = title.strip() if title is not None else None
        if normalized_title == "":
            normalized_title = None
        if normalized_title is not None and any(
            separator in normalized_title for separator in ("\r", "\n")
        ):
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    message="prompt section ignored because its title spans multiple lines",
                )
            )
            return
        self._prompt_sections.append(
            (
                source_id,
                extension_name,
                PromptSection(title=normalized_title, body=normalized_body),
            )
        )

    def register_compaction_instruction(
        self, source_id: str, extension_name: str, instruction: str
    ) -> None:
        """Register extra focus for the compaction summarizer."""
        normalized = instruction.strip()
        if normalized:
            self._compaction_instructions.append((source_id, extension_name, normalized))

    def set_prompt_section(
        self,
        source_id: str,
        extension_name: str,
        title: str,
        body: str | None,
    ) -> None:
        """Replace this extension's section titled `title`, or remove it with no body.

        Unlike registration, this may run after load: the bound session rebuilds
        its system prompt, and a run going on sends it with its next request.
        """
        normalized_title = title.strip()
        normalized_body = body.strip() if body is not None else ""
        index = next(
            (
                i
                for i, (owner, _extension, section) in enumerate(self._prompt_sections)
                if owner == source_id and section.title == normalized_title
            ),
            None,
        )
        if index is not None:
            del self._prompt_sections[index]
        if normalized_body:
            entry = (
                source_id,
                extension_name,
                PromptSection(title=normalized_title or None, body=normalized_body),
            )
            self._prompt_sections.insert(
                index if index is not None else len(self._prompt_sections), entry
            )
        elif index is None:
            return
        if self._session is not None:
            self._session.refresh_system_prompt()

    def set_tool_env(self, source_id: str, name: str, value: str | None) -> None:
        """Set, or with None unset, a variable of the session's tool calls.

        See ``LoopAPI.set_tool_env``. The variable is owned by the source that
        set it last, so failed setup and retirement drop it.
        """
        if not name or "=" in name or "\0" in name:
            raise ValueError(f"not an environment variable name: {name!r}")
        if value is None:
            self._tool_env.pop(name, None)
        elif "\0" in value:
            raise ValueError(f"environment variable {name} holds a NUL byte")
        else:
            self._tool_env[name] = (source_id, value)

    @property
    def tool_env(self) -> dict[str, str]:
        """Return what extensions add to the environment of the session's tool calls.

        In a child session, what its extensions set goes over the tool env it
        inherited from its parent, and its spec's `tool_env` over both.
        """
        own = {name: value for name, (_owner, value) in self._tool_env.items()}
        if self._launch is None:
            return own
        return {**self._launch.inherited_tool_env, **own, **self._launch.tool_env}

    @property
    def launch(self) -> ChildLaunch | None:
        """What a child session was told of its launch; None for any other session."""
        return self._launch

    def register_skill_dir(self, source_id: str, extension_name: str, path: str | Path) -> None:
        """Register a skills directory contributed by an extension.

        See ``LoopAPI.register_skill_dir`` for what ``path`` holds and how
        its skills rank. Contributions are deduplicated by resolved path and
        owned by the registering source so failed setup and retirement clean
        them up.
        """
        candidate = Path(path).expanduser()
        try:
            exists_as_dir = candidate.is_dir()
        except OSError:
            exists_as_dir = False
        if not exists_as_dir:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=extension_name,
                    path=candidate,
                    message=f"skill directory is missing or not a directory: {candidate}",
                    severity="warning",
                )
            )
            return
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        for _owner, _extension, existing in self._skill_dirs:
            try:
                existing_resolved = existing.resolve()
            except OSError:
                existing_resolved = existing
            if existing_resolved == resolved:
                return
        self._skill_dirs.append((source_id, extension_name, candidate))

    def subscribe(self, source_id: str, event: str, handler: ExtensionHandler) -> None:
        """Subscribe an extension handler to a named event."""
        known = (
            event in AGENT_EVENT_TYPES
            or event in LIFECYCLE_EVENT_TYPES
            or event == AGENT_EVENT_WILDCARD
        )
        if not known:
            self._load_diagnostics.append(
                ResourceDiagnostic(
                    kind="extension",
                    name=self._extension_display_name(source_id),
                    message=f"unknown event `{event}`; handler ignored",
                )
            )
            return
        extension = self._extension_by_source(source_id)
        if extension is None:
            raise ExtensionError(f"unknown extension source: {source_id}")
        extension.handlers.setdefault(event, []).append(handler)

    # -- binding -------------------------------------------------------------

    def bind(self, session: BoundSession) -> None:
        """Bind (or re-bind) the runtime to a coding session."""
        self._session = session

    def attach_harness_listener(
        self,
        subscribe: Callable[[Callable[[AgentEvent], Awaitable[None] | None]], Callable[[], None]],
    ) -> None:
        """Subscribe the event fan-out to a harness, replacing any prior one."""
        if self._harness_unsubscribe is not None:
            self._harness_unsubscribe()
        self._harness_unsubscribe = subscribe(self._on_agent_event)

    @property
    def provider_credentials(self) -> CredentialReader | None:
        """Return the read-only credential reader used by dynamic runtimes."""
        return self._provider_credentials

    @property
    def provider_environment(self) -> Mapping[str, str] | None:
        """Return the environment snapshot used by dynamic provider auth."""
        return self._provider_environment

    @property
    def built_in_credentials(self) -> CredentialStore:
        """Return the injected mutable store used by trusted built-ins."""
        return self._built_in_context.credential_store

    @property
    def built_in_http_client(self) -> httpx2.AsyncClient | None:
        """Return the externally owned HTTP client used by trusted built-ins."""
        return self._built_in_context.http_client

    def set_ui_bridge(self, ui: UiBridge) -> None:
        """Install the frontend UI bridge (TUI, print-mode fallback, or test)."""
        self._ui = ui

    def clear_ui_components(self) -> None:
        """Ask the host frontend to tear down all extension-owned UI.

        Invoked on `/reload` (via ``reset_for_reload``) and by session
        replacement flows (resume/new) before ``session_start`` fires, so
        widgets and key interceptors never outlive the world that mounted
        them while handlers keep the chance to re-mount.
        """
        self._ui.clear_components()

    def set_turn_requested_callback(self, callback: TurnRequestedCallback | None) -> None:
        """Install the host callback used to deliver messages while idle.

        The callback receives the message content plus optional custom-message
        metadata and is expected to submit it through the host's serialized run
        path (the TUI uses the same exclusive worker as user submissions, so
        extension turns cannot race user runs).
        """
        self._turn_requested = callback

    @property
    def ui(self) -> UiBridge:
        """Return the active UI bridge."""
        return self._ui

    @property
    def session_view(self) -> BoundSession:
        """Return the bound session, raising if the runtime is unbound."""
        if self._session is None:
            raise ExtensionError(
                "extension API used before the session was bound; "
                "register handlers in setup_loop() and act on events instead"
            )
        return self._session

    @property
    def provider_registry(self) -> DynamicProviderRegistry:
        """Return this staged runtime generation's process-local provider registry."""
        return self._provider_registry

    @property
    def local_backend_registry(self) -> LocalBackendRegistry:
        """Return this staged runtime generation's local-backend registry."""
        return self._local_backend_registry

    @property
    def paths(self) -> TauPaths:
        """Return the resolved Tau filesystem paths for this runtime."""
        return self._paths

    @property
    def extension_names(self) -> tuple[str, ...]:
        """Return visible extension names in load order."""
        return tuple(extension.name for extension in self._extensions if not extension.hidden)

    @property
    def extension_metadata(self) -> tuple[ExtensionSourceMetadata, ...]:
        """Return active visible and hidden source metadata in load order."""
        return tuple(
            ExtensionSourceMetadata(
                name=extension.name,
                source_id=extension.source_id,
                source=extension.source,
                hidden=extension.hidden,
                path=extension.path,
            )
            for extension in self._extensions
        )

    @property
    def diagnostics(self) -> tuple[ResourceDiagnostic, ...]:
        """Return load-time, handler, and provider-refresh diagnostics."""
        provider_diagnostics = tuple(
            ResourceDiagnostic(
                kind="provider",
                name=diagnostic.token.source_id,
                message=(
                    f"{diagnostic.message} for provider "
                    f"`{diagnostic.token.provider_id}` ({diagnostic.reason})"
                ),
            )
            for diagnostic in self._provider_registry.diagnostics
        )
        return (
            tuple(self._load_diagnostics) + tuple(self._runtime_diagnostics) + provider_diagnostics
        )

    @property
    def extension_tools(self) -> tuple[AgentTool, ...]:
        """Return extension-registered tools in registration order."""
        return tuple(registration.tool for registration in self._tools.values())

    @property
    def host_tool_names(self) -> tuple[str, ...]:
        """Return the names of the extension tools that run in this process."""
        return tuple(
            name for name, registration in self._tools.items() if not registration.runs_in_executor
        )

    @property
    def extension_tool_sources(self) -> dict[str, str]:
        """Map extension-registered tool names to their owning extension."""
        return {name: registration.extension for name, registration in self._tools.items()}

    @property
    def prompt_guidelines(self) -> tuple[str, ...]:
        """Return standalone guideline lines in registration order."""
        return tuple(guideline for _, _, guideline in self._prompt_guidelines)

    @property
    def prompt_sections(self) -> tuple[PromptSection, ...]:
        """Return free-form prompt sections in registration order."""
        return tuple(section for _, _, section in self._prompt_sections)

    @property
    def compaction_instructions(self) -> tuple[str, ...]:
        """Return extension focus for the compaction summarizer, in registration order."""
        return tuple(text for _, _, text in self._compaction_instructions)

    @property
    def sourced_prompt_sections(self) -> tuple[PromptSection, ...]:
        """Return prompt sections annotated with their owning extension."""
        return tuple(
            PromptSection(
                title=section.title,
                body=section.body,
                source=f"extension: {extension}",
            )
            for _owner, extension, section in self._prompt_sections
        )

    @property
    def skill_dirs(self) -> tuple[Path, ...]:
        """Return extension-contributed skill directories in registration order."""
        return tuple(skill_dir for _, _, skill_dir in self._skill_dirs)

    # -- actions (called through LoopAPI) --------------------------------

    async def run_extension_tool(
        self, name: str, arguments: Mapping[str, JSONValue]
    ) -> AgentToolResult:
        """Run the extension tool `name` outside a turn (`ExtensionContext.run_tool`).

        The call takes the steps a turn's call of the tool takes: its arguments
        are prepared and checked against its parameters, `tool_call` hooks may
        block or change it, and `tool_result` hooks see its result. A call that
        is blocked or given bad arguments raises `ToolReportedError`, as a
        failed result does.

        Cancelling sets the call's cancel signal. The tool then has
        `CANCEL_GRACE_SECONDS` to end before its task is cancelled, and as long
        again before it is abandoned, the bound a proxied tool's call has.
        """
        registration = self._tools.get(name)
        if registration is None:
            raise KeyError(f"No extension registered a tool named {name!r}")
        stop = _StopToken()
        call = asyncio.ensure_future(
            self._person_tool_call(registration.tool, dict(arguments), stop)
        )
        try:
            return await asyncio.shield(call)
        except asyncio.CancelledError:
            stop.cancelled = True
            for _ in range(2):
                done, _pending = await asyncio.wait({call}, timeout=CANCEL_GRACE_SECONDS)
                if done:
                    break
                call.cancel()
            if call.done() and not call.cancelled():
                # Its end is collected, so an error it raised is not reported
                # as never retrieved.
                call.exception()
            raise

    async def _person_tool_call(
        self, tool: AgentTool, arguments: Mapping[str, JSONValue], stop: _StopToken
    ) -> AgentToolResult:
        """One call of `run_extension_tool`, with the steps of a turn's call."""
        if tool.prepare_arguments is not None:
            try:
                prepared = tool.prepare_arguments(arguments)
                arguments = await prepared if isawaitable(prepared) else prepared
            except Exception as exc:  # noqa: BLE001 - reported as the loop reports it
                raise ToolReportedError(_tool_error(str(exc))) from None
        problems = argument_problems(tool.parameters, arguments)
        if problems:
            raise ToolReportedError(_tool_error(invalid_arguments_message(tool.name, problems)))
        result = await self._hooked_call(
            tool, f"person-{uuid4().hex[:12]}", arguments, stop, None, blocked_raises=True
        )
        if result.is_error:
            raise ToolReportedError(result)
        return result

    def send_user_message(self, content: str, *, deliver_as: str = "follow_up") -> None:
        """Deliver a user message into the active run, or start one when idle."""
        self._deliver_message(content, deliver_as=deliver_as, trigger_turn=True)

    def send_custom_message(
        self,
        content: str,
        *,
        custom_type: str,
        details: dict[str, JSONValue] | None = None,
        deliver_as: str = "follow_up",
        trigger_turn: bool = True,
        exclude_from_context: bool = False,
    ) -> None:
        """Deliver a custom message carrying render metadata through the pipeline."""
        self._deliver_message(
            content,
            deliver_as=deliver_as,
            # The model would not see the message that started the run.
            trigger_turn=trigger_turn and not exclude_from_context,
            custom_type=custom_type,
            details=details,
            exclude_from_context=exclude_from_context,
        )

    def _deliver_message(
        self,
        content: str,
        *,
        deliver_as: str,
        trigger_turn: bool,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
        exclude_from_context: bool = False,
    ) -> None:
        session = self.session_view
        # Passed only when set, so a session that cannot keep a message from
        # the model is called as it always was.
        excluded: dict[str, bool] = {"exclude_from_context": True} if exclude_from_context else {}
        # Not `is_running`: a run that is ending still runs, but would leave
        # the message in its queue with nothing to deliver it.
        if session.can_queue_messages:
            if deliver_as == "steer":
                session.queue_steering_message(
                    content, custom_type=custom_type, details=details, **excluded
                )
            else:
                session.queue_follow_up_message(
                    content, custom_type=custom_type, details=details, **excluded
                )
            return
        if trigger_turn and self._turn_requested is not None:
            self._turn_requested(content, custom_type, details)
            return
        append = getattr(session, "append_custom_message", None)
        if (
            not trigger_turn
            and custom_type is not None
            and callable(append)
            and not session.is_running
        ):
            # Pi's `triggerTurn: false` on an idle session: in the
            # conversation now, not held for a run that may be far off.
            append(content, custom_type=custom_type, details=details, **excluded)
            return
        # No host run-path registered (print mode, tests), or a run that is
        # ending: queue for whichever run happens next.
        session.queue_follow_up_message(
            content, custom_type=custom_type, details=details, **excluded
        )

    async def append_custom_entry(self, namespace: str, data: dict[str, JSONValue]) -> None:
        """Persist a `CustomEntry` through the bound session."""
        await self.session_view.append_custom_entry(namespace, data)

    async def set_label(self, target_id: str, label: str | None) -> None:
        """Set or clear a per-entry session bookmark through the bound session."""
        await self.session_view.set_label(target_id, label)

    async def start_child(self, spec: ChildSpec) -> ChildHandle:
        """Start a child session through the bound session."""
        return await self.session_view.start_child(spec)

    async def resume_child(self, child_id: str, prompt: str) -> ChildHandle:
        """Resume a child session through the bound session."""
        return await self.session_view.resume_child(child_id, prompt)

    # -- tools ----------------------------------------------------------------

    def compose_tools(
        self, builtin_tools: Sequence[AgentTool], *, host_tools: bool = True
    ) -> list[AgentTool]:
        """Merge built-in and extension tools, then wrap all with hook seams.

        Extension tools override built-ins with the same name in place;
        extension-only tools append in registration order. Without
        `host_tools`, the extension tools that run in this process are left
        out: only those an executor process published, which run where the
        workspace is, are offered.
        """
        merged: list[AgentTool] = []
        extension_tools = {
            name: registration
            for name, registration in self._tools.items()
            if host_tools or registration.runs_in_executor
        }
        for tool in builtin_tools:
            override = extension_tools.pop(tool.name, None)
            merged.append(override.tool if override is not None else tool)
        merged.extend(registration.tool for registration in extension_tools.values())
        return [self._wrap_tool(tool) for tool in merged]

    def _wrap_tool(self, tool: AgentTool) -> AgentTool:
        async def executor(
            tool_call_id: str,
            arguments: Mapping[str, JSONValue],
            signal: ToolCancellationToken | None = None,
            on_update: ToolUpdateCallback | None = None,
        ) -> AgentToolResult:
            return await self._hooked_call(tool, tool_call_id, arguments, signal, on_update)

        return replace(tool, execute_fn=executor)

    async def _hooked_call(
        self,
        tool: AgentTool,
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None,
        on_update: ToolUpdateCallback | None,
        *,
        blocked_raises: bool = False,
    ) -> AgentToolResult:
        """Run one call of `tool` between the `tool_call` and `tool_result` hooks.

        A blocked call answers with why, as a result for a turn's call, which
        the model reads, and as `ToolReportedError` when `blocked_raises`.
        """
        call_outcome = await self._run_tool_call_hooks(tool.name, arguments)
        if call_outcome.block:
            reason = call_outcome.reason or "blocked by an extension"
            blocked = AgentToolResult(content=[TextContent(text=f"Tool call blocked: {reason}")])
            if blocked_raises:
                raise ToolReportedError(blocked)
            return blocked
        effective_arguments = (
            call_outcome.arguments if call_outcome.arguments is not None else arguments
        )
        try:
            result = await tool.execute(
                tool_call_id,
                effective_arguments,
                signal=signal,
                on_update=on_update,
            )
        except ToolReportedError as reported:
            # A failure that comes as a whole result is shown to the result
            # hooks like any other result, and stays a failure.
            raise ToolReportedError(
                await self._run_tool_result_hooks(tool.name, effective_arguments, reported.result)
            ) from None
        return await self._run_tool_result_hooks(tool.name, effective_arguments, result)

    async def _run_tool_call_hooks(
        self,
        tool_name: str,
        arguments: Mapping[str, JSONValue],
    ) -> ToolCallHookResult:
        effective: Mapping[str, JSONValue] = arguments
        for owner, handler in self._handlers_for("tool_call"):
            event = ToolCallHookEvent(tool_name=tool_name, arguments=effective)
            try:
                result = await _resolve(handler(event, self._fresh_context(owner.source_id)))
            except Exception as exc:  # noqa: BLE001 - fail-safe: an error blocks the tool
                self._record_runtime_failure(owner.name, "tool_call", exc)
                return ToolCallHookResult(
                    block=True,
                    reason=f"extension `{owner.name}` tool_call hook failed: {exc}",
                )
            if result is None:
                continue
            if not isinstance(result, ToolCallHookResult):
                self._record_bad_result(owner.name, "tool_call", result)
                continue
            if result.block:
                return ToolCallHookResult(block=True, reason=result.reason)
            if result.arguments is not None:
                effective = result.arguments
        if effective is arguments:
            return ToolCallHookResult()
        return ToolCallHookResult(arguments=effective)

    async def _run_tool_result_hooks(
        self,
        tool_name: str,
        arguments: Mapping[str, JSONValue],
        result: AgentToolResult,
    ) -> AgentToolResult:
        current = result
        for owner, handler in self._handlers_for("tool_result"):
            event = ToolResultHookEvent(tool_name=tool_name, arguments=arguments, result=current)
            try:
                outcome = await _resolve(handler(event, self._fresh_context(owner.source_id)))
            except Exception as exc:  # noqa: BLE001 - result hooks are observational-ish
                self._record_runtime_failure(owner.name, "tool_result", exc)
                continue
            if outcome is None:
                continue
            if not isinstance(outcome, ToolResultHookResult):
                self._record_bad_result(owner.name, "tool_result", outcome)
                continue
            updates: dict[str, object] = {}
            if outcome.content is not None:
                updates["content"] = [TextContent(text=outcome.content)]
                # The copy the executor kept holds what the tool returned, not
                # this text. A marker naming it would lead the model to what
                # the hook took out.
                updates["kept_at"] = None
            if outcome.details is not None:
                updates["details"] = outcome.details
            if updates:
                current = current.model_copy(update=updates)
        return current

    # -- commands ---------------------------------------------------------------

    def build_command_registry(self) -> CommandRegistry:
        """Build a session command registry: defaults plus extension commands."""
        registry = create_default_command_registry()
        for command in self._commands.values():
            slash_command = SlashCommand(
                name=command.name,
                description=command.description or f"Extension command ({command.extension}).",
                usage=command.usage,
                handler=self._command_handler(command),
                aliases=command.aliases,
                search_terms=(command.extension, "extension"),
            )
            try:
                registry.register(slash_command)
            except ValueError as exc:
                self._load_diagnostics.append(
                    ResourceDiagnostic(
                        kind="extension",
                        name=command.extension,
                        message=f"could not register command `/{command.name}`: {exc}",
                    )
                )
        return registry

    def _command_handler(
        self, command: ExtensionCommand
    ) -> Callable[[CommandContext], CommandResult]:
        def handler(context: CommandContext) -> CommandResult:
            extension_context = ExtensionCommandContext(
                name=command.name,
                args=context.args,
                api=self._api_for(command.source_id),
            )
            try:
                message = command.handler(context.args, extension_context)
            except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
                self._record_runtime_failure(command.extension, f"command:/{command.name}", exc)
                return CommandResult(
                    handled=True,
                    message=f"Extension command /{command.name} failed: {exc}",
                )
            if isawaitable(message):
                return CommandResult(handled=True, pending_message=self._later(command, message))
            return CommandResult(handled=True, message=message)

        return handler

    async def _later(self, command: ExtensionCommand, message: Awaitable[str | None]) -> str | None:
        """Await a command's answer, turning a failure into the text shown."""
        try:
            return await message
        except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
            self._record_runtime_failure(command.extension, f"command:/{command.name}", exc)
            return f"Extension command /{command.name} failed: {exc}"

    # -- event dispatch -----------------------------------------------------------

    async def decide_project_trust(self, event: ProjectTrustEvent) -> ExtensionTrustResult | None:
        """Return the first decisive eligible extension trust result.

        This runtime must contain only built-in, user, and explicit extensions;
        callers load project extensions only after this method resolves.
        """
        for owner, handler in self._handlers_for("project_trust"):
            try:
                result = await _resolve(handler(event, self._fresh_context(owner.source_id)))
            except Exception as exc:  # noqa: BLE001 - trust handlers fail closed/defer
                self._record_runtime_failure(owner.name, "project_trust", exc)
                continue
            if result is None:
                continue
            if not isinstance(result, ExtensionTrustResult):
                self._record_bad_result(owner.name, "project_trust", result)
                continue
            if result.decision != "defer":
                return result
        return None

    async def emit_session_start(self, reason: SessionLifecycleReason) -> None:
        """Dispatch `session_start` to subscribed extensions."""
        await self._emit_lifecycle("session_start", SessionStartEvent(reason=reason))

    async def emit_session_shutdown(self, reason: SessionLifecycleReason) -> None:
        """Dispatch `session_shutdown` to subscribed extensions."""
        await self._emit_lifecycle("session_shutdown", SessionShutdownEvent(reason=reason))

    async def run_input_hooks(
        self,
        text: str,
        *,
        source: Literal["interactive", "extension"] = "interactive",
        streaming_behavior: Literal["steer", "follow_up"] | None = None,
    ) -> InputHookOutcome:
        """Run `input` hooks over prompt text; transforms chain, handled wins.

        `source`/`streaming_behavior` are surfaced to handlers on the
        `InputEvent` payload; they do not change chaining semantics.
        """
        current = text
        for owner, handler in self._handlers_for("input"):
            try:
                result = await _resolve(
                    handler(
                        InputEvent(
                            text=current,
                            source=source,
                            streaming_behavior=streaming_behavior,
                        ),
                        self._fresh_context(owner.source_id),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
                self._record_runtime_failure(owner.name, "input", exc)
                continue
            if result is None:
                continue
            if not isinstance(result, InputHookResult):
                self._record_bad_result(owner.name, "input", result)
                continue
            if result.action == "handled":
                return InputHookOutcome(handled=True, text=current, message=result.message)
            if result.action == "transform" and result.text is not None:
                current = result.text
        return InputHookOutcome(handled=False, text=current)

    async def emit_event(self, event: object) -> None:
        """Dispatch one canonical agent or coding-session event to extensions."""
        event_type = getattr(event, "type", None)
        if not isinstance(event_type, str):
            raise TypeError("Extension events must expose a string type")
        handlers = list(self._handlers_for(event_type))
        handlers.extend(self._handlers_for(AGENT_EVENT_WILDCARD))
        for owner, handler in handlers:
            try:
                await _resolve(handler(event, self._fresh_context(owner.source_id)))
            except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
                self._record_runtime_failure(owner.name, event_type, exc)

    async def _on_agent_event(self, event: AgentEvent) -> None:
        """Adapt core turn events to Pi's extension-facing session metadata."""
        extension_event: object = event
        if isinstance(event, AgentStartEvent):
            self._extension_turn_index = 0
        elif isinstance(event, AgentTurnStartEvent):
            extension_event = TurnStartEvent(
                turn_index=self._extension_turn_index,
                timestamp=time_ns() // 1_000_000,
            )
        elif isinstance(event, AgentTurnEndEvent):
            extension_event = TurnEndEvent(
                turn_index=self._extension_turn_index,
                message=event.message,
                tool_results=list(event.tool_results),
                run_continues=self._run_continues_after(event),
                run_ends=event.continuation == "end",
            )
        await self.emit_event(extension_event)
        if isinstance(event, AgentTurnEndEvent):
            self._extension_turn_index += 1

    def _run_continues_after(self, event: AgentTurnEndEvent) -> bool:
        """The bound session's answer; without one, the loop's own.

        The session's own listener runs before this runtime's, so its
        follow-up to a cut-off turn is already queued when it answers.
        """
        if self._session is not None:
            return self._session.run_continues_after(event)
        return event.continuation == "continue"

    async def _emit_lifecycle(self, event_name: str, payload: object) -> None:
        for owner, handler in self._handlers_for(event_name):
            try:
                await _resolve(handler(payload, self._fresh_context(owner.source_id)))
            except Exception as exc:  # noqa: BLE001 - extensions are an isolation boundary
                self._record_runtime_failure(owner.name, event_name, exc)

    # -- internals -------------------------------------------------------------

    def _handlers_for(self, event: str) -> Iterator[tuple[RegisteredExtension, ExtensionHandler]]:
        for extension in self._extensions:
            for handler in extension.handlers.get(event, ()):
                yield extension, handler

    def _extension_by_source(self, source_id: str) -> RegisteredExtension | None:
        for extension in self._extensions:
            if extension.source_id == source_id:
                return extension
        return None

    def _extension_display_name(self, source_id: str) -> str:
        extension = self._extension_by_source(source_id)
        return extension.name if extension is not None else source_id

    def _fresh_context(self, source_id: str) -> ExtensionContext:
        """Return a fresh context for one handler invocation."""
        api = self._api_for(source_id)
        return ExtensionContext(
            self,
            api._generation,
            extension_name=self._extension_display_name(source_id),
        )

    def _api_for(self, source_id: str) -> LoopAPI:
        extension = self._extension_by_source(source_id)
        if extension is None:
            raise ExtensionError(f"unknown extension source: {source_id}")
        return extension.api

    def record_ui_failure(self, extension: str, context: str, exc: BaseException) -> None:
        """Record a host-isolated extension UI failure in session diagnostics."""
        self._runtime_diagnostics.append(
            ResourceDiagnostic(
                kind="extension",
                name=extension,
                message=f"UI component `{context}` failed: {exc!r}",
                severity="error",
            )
        )

    def _record_runtime_failure(self, extension: str, event: str, exc: Exception) -> None:
        self._runtime_diagnostics.append(
            ResourceDiagnostic(
                kind="extension",
                name=extension,
                message=f"handler for `{event}` raised: {exc!r}",
                severity="error",
            )
        )

    def _record_bad_result(self, extension: str, event: str, result: object) -> None:
        self._runtime_diagnostics.append(
            ResourceDiagnostic(
                kind="extension",
                name=extension,
                message=(
                    f"handler for `{event}` returned unsupported"
                    f" result type {type(result).__name__}; ignored"
                ),
            )
        )


async def _resolve(value: object) -> object:
    if isawaitable(value):
        return await value
    return value


#: The characters an extension may take as a prompt prefix. Each is one a
#: prompt to the model seldom starts with, and none begins Markdown: not `#`,
#: `-`, `*`, `+`, `>`, a backtick, `~`, `|`, `[`, `<` or a digit. `/` is for
#: commands, `@` for file references, and `!` is the session's own.
PROMPT_PREFIX_CHARACTERS = "$%&:;=?^"


def _prompt_prefix_problem(prefix: str) -> str | None:
    """Why `prefix` cannot be a prompt prefix, or None when it can."""
    if len(prefix) != 1:
        return "is not one character"
    if prefix == TERMINAL_COMMAND_PREFIX.prefix:
        return "is the session's own, for shell commands"
    if prefix not in PROMPT_PREFIX_CHARACTERS:
        allowed = " ".join(PROMPT_PREFIX_CHARACTERS)
        return f"is not one of {allowed}"
    return None
