"""`SessionClient` on the wire: a session reached over a `tau_wire` connection.

`SESSION` declares the interface. `SessionServer` answers its calls for one
connection by making them on a `SessionClient` it was given, which in the
session's own process is a `LocalSessionClient`. `RemoteSessionClient` is the
other end: a `SessionClient` whose every method is a call over the
connection, so a frontend written against the interface runs unchanged
against a session in another process.

What travels
------------

Arguments that are text, numbers or flags travel as themselves. Everything
with structure travels as JSON text in a `bytes` value (`Json`): the
snapshot, messages, events, session entries, command results. These are
pydantic models and dataclasses of `tau_agent` and `tau_coding`, which
`tau_wire` cannot declare and should not know. JSON text is also not held to
the wire's bounds on nesting and item count, which a tool's parameter schema
or a long conversation would meet.

Three things the snapshot holds are not data, and have a data form here:

- a tool (`AgentTool`) travels as `ToolInfo`: what describes it, without the
  function that runs it;
- the command registry travels as `CommandInfo` for each command: its name,
  usage and aliases, without its handler;
- a path travels as text. It names a file on the session's machine, and a
  frontend reads such a file through `read_resource_file`.

`RemoteSessionClient` builds an `AgentTool` and a `CommandRegistry` back from
them, so that a frontend reads what it always read. Running such a tool or
such a command's handler raises: both are done by the session, through
`prompt` and `handle_command`.

Streams
-------

A frame holds at most `tau_wire.DEFAULT_MAX_FRAME` bytes, and a conversation
can be longer. So whatever may be large is sent to a sink in pieces
(`Chunk`), each at most `CHUNK_BYTES`, and put together again by the receiver:
the session's state and its transcript (`attach`), the events of a run
(`prompt`), and the session's entries (`session_entries`). A reply is one
frame: a resource file, a list of sessions and the other answers must fit one.

`attach` sends the state and the transcript as the first things on its sink.
`RemoteSessionClient.attach` returns when both have arrived.

A frontend that reads slowly does not hold the session up: the state meant
for it waits in a short queue, in which a newer state replaces an older one
not yet sent. One that lets `MAX_PENDING_STATES` gather is not reading and is
dropped.

Errors
------

An exception a session call raises travels with the name of its type and
what it says. The types `tau_exec.remote` lets keep their type, and the
builtin ones in `_REBUILT`, are raised again as that type on the calling side.
Any other arrives as `RemoteSessionError`, whose text is the original's.

Not carried
-----------

`workspace` and `frontend_host` are `None` on a `RemoteSessionClient`. The
workspace is a capability of its own with its own interface, and the session
does not hand it out here. The extension runtime is in the session's process:
what its extensions ask of a frontend reaches a remote one through
`attach_frontend`, which is carried.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import typing
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from pydantic import TypeAdapter

from tau_agent.messages import AgentMessage, AssistantMessage
from tau_agent.session.entries import SessionEntry
from tau_agent.tools import AgentTool, AgentToolResult
from tau_agent.types import JSONValue
from tau_coding.command_args import args_from_json, args_to_json
from tau_coding.commands import CommandContext, CommandRegistry, CommandResult, SlashCommand
from tau_coding.credentials import OAuthCredential
from tau_coding.events import CodingSessionEvent
from tau_coding.extensions.api import NotifyLevel, Placement, confirm_options
from tau_coding.project_trust import ProjectTrustResolution
from tau_coding.provider_admin import ProviderEdit, ProviderInfo, ProviderProbe, ServedModel
from tau_coding.provider_login import CustomProviderLogin, LogoutResult
from tau_coding.reasoning_guard import ReasoningGuardSetting
from tau_coding.reload import CodingReloadSummary
from tau_coding.resources import ResourceDiagnostic, ThemeFile
from tau_coding.session_client import (
    Frontend,
    FrontendHost,
    ModelInfo,
    PromptSource,
    SessionAttachment,
    SessionClient,
    SessionEvent,
    SessionScope,
    SessionSnapshot,
    SessionStateChanged,
    StreamingBehavior,
    TranscriptReplaced,
)
from tau_coding.session_manager import CodingSessionRecord
from tau_coding.session_types import (
    ManualCompactionResult,
    ModelChoice,
    PromptCompletion,
    PromptPrefixResult,
    QueuePromptResult,
    SessionSetting,
    SessionTreeBranchResult,
    SessionTreeChoice,
    TerminalCommandResult,
)
from tau_coding.shared_session import SharedSession
from tau_exec import Sink, Workspace
from tau_exec.remote import error_raised, error_reply
from tau_wire import (
    Acceptor,
    Connection,
    InterfaceSpec,
    Link,
    RemoteError,
    Served,
    WireError,
    connect,
    interface,
    source_version,
)

CHUNK_BYTES = 1024 * 1024
"""The most JSON text sent as one stream item."""

MAX_VALUE_BYTES = 1024 * 1024 * 1024
"""The most JSON text one value may be once its chunks are joined."""

MAX_PENDING_STATES = 64
"""How many states and transcripts may wait for one frontend before it is dropped."""

type Json = bytes
"""A value as JSON text, UTF-8. What it holds is said where it is used."""


# -- data forms ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolInfo:
    """A tool as a frontend reads it: everything but the code that runs it."""

    name: str
    label: str
    description: str
    parameters: Mapping[str, Any]
    prompt_snippet: str | None = None
    prompt_guidelines: tuple[str, ...] = ()
    execution_mode: str = "parallel"
    changes_workspace: bool = False
    output_window: str = "ends"


@dataclass(frozen=True, slots=True)
class CommandInfo:
    """A slash command as a frontend reads it: everything but its handler."""

    name: str
    description: str
    usage: str
    aliases: tuple[str, ...] = ()
    search_terms: tuple[str, ...] = ()
    #: The declared arguments, as `args_to_json` writes them; None for a
    #: command that parses its own.
    args: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of one value's JSON text. `last` ends the value.

    `kind` says what the value is: ``state`` (a snapshot), ``transcript``
    (the messages), ``event`` (one event of a run) or ``entries`` (the
    session's entries).
    """

    kind: str
    data: bytes
    last: bool


class RemoteSessionError(RuntimeError):
    """A session call failed on the far side with an error that has no type here."""

    def __init__(self, message: str, type_name: str = "") -> None:
        super().__init__(message)
        self.type_name = type_name


def _derived(name: str, source: type, replace: Mapping[str, tuple[str, object]]) -> type:
    """A dataclass with `source`'s fields, some of them renamed and retyped.

    `replace` maps a field of `source` to its name and type in the result, and
    to `("", None)` for a field the result leaves out. A field added to
    `source` later is carried without a change here.
    """
    hints = typing.get_type_hints(
        source,
        localns={
            "CodingReloadSummary": CodingReloadSummary,
            "ProjectTrustResolution": ProjectTrustResolution,
            "ResourceDiagnostic": ResourceDiagnostic,
            "ThemeFile": ThemeFile,
        },
    )
    members: list[tuple[str, object]] = []
    for field in dataclasses.fields(source):
        new_name, new_type = replace.get(field.name, (field.name, hints[field.name]))
        if new_name:
            members.append((new_name, new_type))
    return dataclasses.make_dataclass(name, members, frozen=True)


#: `SessionSnapshot` as data: `tools` are `ToolInfo`, and `commands` stands
#: where the command registry was.
SnapshotData = _derived(
    "SnapshotData",
    SessionSnapshot,
    {
        "tools": ("tools", tuple[ToolInfo, ...]),
        "command_registry": ("commands", tuple[CommandInfo, ...] | None),
    },
)

#: `CommandResult` as data. Its message is worked out before it is sent, so
#: the awaitable that stood for one still to come is left out.
CommandResultData = _derived("CommandResultData", CommandResult, {"pending_message": ("", None)})


@functools.cache
def _adapter(declared: Any) -> TypeAdapter[Any]:
    return TypeAdapter(declared)


def _dump(declared: Any, value: object) -> Json:
    return _adapter(declared).dump_json(value)


def _load(declared: Any, data: Json) -> Any:
    return _adapter(declared).validate_json(data)


_EVENT: Any = CodingSessionEvent
_MESSAGES: Any = tuple[AgentMessage, ...]
_ENTRIES: Any = tuple[SessionEntry, ...]
_CHOICES: Any = tuple[ModelChoice, ...]
_DETAILS: Any = dict[str, Any]


def snapshot_to_json(snapshot: SessionSnapshot) -> Json:
    """`snapshot` as the JSON text of a `SnapshotData`."""
    values: dict[str, object] = {}
    for field in dataclasses.fields(SessionSnapshot):
        value = getattr(snapshot, field.name)
        if field.name == "tools":
            values["tools"] = tuple(_tool_info(tool) for tool in value)
        elif field.name == "command_registry":
            values["commands"] = (
                None
                if value is None
                else tuple(
                    CommandInfo(
                        name=command.name,
                        description=command.description,
                        usage=command.usage,
                        aliases=tuple(command.aliases),
                        search_terms=tuple(command.search_terms),
                        args=None if command.args is None else args_to_json(command.args),
                    )
                    for command in value.list_commands()
                )
            )
        else:
            values[field.name] = value
    return _dump(SnapshotData, SnapshotData(**values))


def snapshot_from_json(data: Json) -> SessionSnapshot:
    """The snapshot a `SnapshotData` describes, as a frontend reads one."""
    read = _load(SnapshotData, data)
    values: dict[str, Any] = {}
    for field in dataclasses.fields(SessionSnapshot):
        if field.name == "tools":
            values["tools"] = tuple(_tool(info) for info in read.tools)
        elif field.name == "command_registry":
            values["command_registry"] = None if read.commands is None else _registry(read.commands)
        else:
            values[field.name] = getattr(read, field.name)
    return SessionSnapshot(**values)


def _tool_info(tool: AgentTool) -> ToolInfo:
    return ToolInfo(
        name=tool.name,
        label=tool.label,
        description=tool.description,
        parameters=dict(tool.parameters),
        prompt_snippet=tool.prompt_snippet,
        prompt_guidelines=tuple(tool.prompt_guidelines),
        execution_mode=tool.execution_mode,
        changes_workspace=tool.changes_workspace,
        output_window=tool.output_window,
    )


async def _runs_in_the_session(*args: object, **kwargs: object) -> AgentToolResult:
    del args, kwargs
    raise RuntimeError("This tool runs in the session's process, not in its frontend's")


def _handled_by_the_session(context: CommandContext) -> CommandResult:
    del context
    raise RuntimeError("This command is handled by the session; send it with handle_command")


def _tool(info: ToolInfo) -> AgentTool:
    return AgentTool(
        name=info.name,
        label=info.label,
        description=info.description,
        parameters=dict(info.parameters),
        execute_fn=_runs_in_the_session,
        prompt_snippet=info.prompt_snippet,
        prompt_guidelines=tuple(info.prompt_guidelines),
        execution_mode=cast(Any, info.execution_mode),
        changes_workspace=info.changes_workspace,
        output_window=cast(Any, info.output_window),
    )


def _registry(commands: Sequence[CommandInfo]) -> CommandRegistry:
    registry = CommandRegistry()
    for command in commands:
        registry.register(
            SlashCommand(
                name=command.name,
                description=command.description,
                usage=command.usage,
                args=None if command.args is None else args_from_json(command.args),
                handler=_handled_by_the_session,
                aliases=tuple(command.aliases),
                search_terms=tuple(command.search_terms),
            )
        )
    return registry


def _command_result_to_json(result: CommandResult) -> Json:
    values = {
        field.name: getattr(result, field.name) for field in dataclasses.fields(CommandResultData)
    }
    return _dump(CommandResultData, CommandResultData(**values))


def _command_result_from_json(data: Json) -> CommandResult:
    read = _load(CommandResultData, data)
    return CommandResult(
        **{field.name: getattr(read, field.name) for field in dataclasses.fields(CommandResultData)}
    )


# -- chunks -------------------------------------------------------------------


async def _send(sink: Sink[Chunk], kind: str, data: Json) -> None:
    """Put one value's JSON text to `sink`, in as many chunks as it takes."""
    if len(data) <= CHUNK_BYTES:
        await sink.put(Chunk(kind, data, True))
        return
    for start in range(0, len(data), CHUNK_BYTES):
        piece = data[start : start + CHUNK_BYTES]
        await sink.put(Chunk(kind, piece, start + CHUNK_BYTES >= len(data)))


class _Assembler:
    """Puts chunks back together. `take` answers with a value's text once it is whole."""

    def __init__(self) -> None:
        self._kind = ""
        self._pieces: list[bytes] = []
        self._size = 0

    def take(self, chunk: Chunk) -> tuple[str, Json] | None:
        if self._pieces and chunk.kind != self._kind:
            raise ValueError(f"a {chunk.kind} chunk arrived inside a {self._kind}")
        if self._size + len(chunk.data) > MAX_VALUE_BYTES:
            self._pieces.clear()
            self._size = 0
            raise ValueError(f"a {chunk.kind} of more than {MAX_VALUE_BYTES} bytes")
        if chunk.last and not self._pieces:
            return chunk.kind, chunk.data
        self._kind = chunk.kind
        self._pieces.append(chunk.data)
        self._size += len(chunk.data)
        if not chunk.last:
            return None
        whole = b"".join(self._pieces)
        self._pieces.clear()
        self._size = 0
        return chunk.kind, whole


# -- the interfaces -----------------------------------------------------------


class FrontendCalls(Protocol):
    """`Frontend` as the wire carries it: every call awaited, every argument named."""

    async def notify(self, message: str, level: str) -> None: ...

    async def select(
        self, title: str, options: Sequence[str], timeout: float | None
    ) -> str | None: ...

    async def confirm(
        self,
        title: str,
        message: str,
        timeout: float | None,
        confirm_label: str | None,
        destructive: bool,
    ) -> bool: ...

    async def input(self, title: str, placeholder: str, timeout: float | None) -> str | None: ...

    async def editor(self, title: str, prefill: str, timeout: float | None) -> str | None: ...

    async def set_status(self, key: str, text: str | None) -> None: ...

    async def set_widget(self, key: str, lines: Sequence[str] | None, placement: str) -> None: ...

    async def set_title(self, title: str) -> None: ...

    async def set_editor_text(self, text: str) -> None: ...


class SessionCalls(Protocol):
    """`SessionClient` as the wire carries it.

    The calls are `SessionClient`'s, one for one, with three differences of
    form. Structured values are JSON text (`Json`). `attach` answers with a
    number that names the subscription, which `detach` takes. And what
    `cancel` and `abandon_settle_hooks` ask is awaited here, as every call
    over a connection is; `RemoteSessionClient` sends them without waiting.
    """

    async def attach(self, events: Sink[Chunk]) -> int:
        """Send the state and the transcript to `events`, now and as they change."""
        ...

    async def detach(self, subscription: int) -> None: ...

    async def attach_frontend(self, frontend: FrontendCalls | None) -> None: ...

    async def emit_pending_session_start(self) -> None: ...

    async def prompt(
        self,
        content: str,
        events: Sink[Chunk],
        streaming_behavior: str | None,
        source: str,
        custom_type: str | None,
        details: Json | None,
        prepared: bool,
    ) -> None:
        """Run a turn. Each of its events is put to `events` as a `CodingSessionEvent`."""
        ...

    async def queue_prompt(
        self, content: str, streaming_behavior: str, source: str, prepared: bool
    ) -> Json:
        """Answers with a `QueuePromptResult`."""
        ...

    async def queue_follow_up_message(
        self, content: str, custom_type: str | None, details: Json | None
    ) -> None: ...

    async def pop_latest_follow_up_message(self) -> str | None: ...

    async def pop_latest_steering_message(self) -> str | None: ...

    async def cancel(self) -> None: ...

    async def abandon_settle_hooks(self) -> None: ...

    async def will_auto_retry(self, message: Json) -> bool:
        """`message` is an `AssistantMessage`."""
        ...

    async def run_terminal_command(self, command: str, add_to_context: bool) -> Json:
        """Answers with a `TerminalCommandResult`."""
        ...

    async def run_prompt_prefix(self, prefix: str, text: str, private: bool) -> Json:
        """Answers with a `PromptPrefixResult`."""
        ...

    async def complete_prompt_prefix(self, prefix: str, text: str, cursor: int) -> Json:
        """Answers with a `PromptCompletion`, or null."""
        ...

    async def handle_command(self, text: str) -> Json:
        """Answers with a `CommandResultData`."""
        ...

    async def reload(self) -> Json:
        """Answers with a `CodingReloadSummary`."""
        ...

    async def read_resource_file(self, path: str) -> bytes: ...

    async def save_resource_file(self, path: str, data: bytes, expected: bytes) -> None: ...

    async def read_theme_files(self) -> Json:
        """Answers with a list of `ThemeFile`."""
        ...

    async def probe_model_window(self, model: str | None) -> str: ...

    async def compact(self, instructions: str | None) -> str: ...

    async def compact_detailed(self, instructions: str | None) -> Json:
        """Answers with a `ManualCompactionResult`."""
        ...

    async def set_auto_compaction_enabled(self, enabled: bool) -> None: ...

    async def set_auto_compact_token_threshold(self, threshold: int) -> None: ...

    async def set_reasoning_guard(self, enabled: bool, chars: int | None) -> None: ...

    async def set_cache_keepalive(self, enabled: bool) -> None: ...

    async def set_timed_compaction(self, enabled: bool) -> None: ...

    async def clear_setting(self, setting: SessionSetting) -> None: ...

    async def export(self, destination: str | None, format: str | None) -> str:
        """Answers with the path written, on the session's machine."""
        ...

    async def set_session_name(self, name: str) -> str: ...

    async def select_model(self, choice: ModelChoice, commit: bool) -> None: ...

    async def describe_models(self, choices: Sequence[ModelChoice]) -> Json:
        """Answers with a list of `ModelInfo`."""
        ...

    async def set_provider(self, provider_name: str, persist_default: bool) -> None: ...

    async def reload_provider_settings(self) -> None: ...

    async def stored_credential_names(self) -> Sequence[str]: ...

    async def save_api_key_login(self, provider_name: str, api_key: str) -> None: ...

    async def save_oauth_login(self, provider_name: str, credential: Json) -> None:
        """`credential` is an `OAuthCredential`."""
        ...

    async def save_custom_provider(self, login: CustomProviderLogin) -> None: ...

    async def forget_login(self, provider_name: str) -> LogoutResult: ...

    async def refresh_model_catalogs(self) -> None: ...

    async def list_providers(self) -> Sequence[ProviderInfo]: ...

    async def save_provider_edit(self, edit: ProviderEdit) -> None: ...

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe: ...

    async def add_provider_models(
        self, provider_name: str, served: Sequence[ServedModel]
    ) -> None: ...

    async def toggle_scoped_model(self, choice: ModelChoice) -> Sequence[ModelChoice]: ...

    async def set_thinking_default(self, choice: ModelChoice, level: str | None) -> None: ...

    async def cycle_scoped_model(self, reverse: bool) -> None: ...

    async def set_thinking_level(self, level: str, commit: bool) -> None: ...

    async def cycle_thinking_level(self, commit: bool) -> None: ...

    async def new_session(self) -> str: ...

    async def resume(self, session_id: str) -> str: ...

    async def find_session(self, reference: str) -> str: ...

    async def tree_choices(self) -> Json:
        """Answers with a list of `SessionTreeChoice`."""
        ...

    async def session_entries(self, entries: Sink[Chunk]) -> None:
        """Put every entry of the session's file to `entries`, as one list."""
        ...

    async def set_label(self, target_id: str, label: str | None) -> float: ...

    async def branch_to_entry(
        self,
        entry_id: str,
        summarize: bool,
        custom_instructions: str | None,
        replace_instructions: bool,
    ) -> Json:
        """Answers with a `SessionTreeBranchResult`."""
        ...

    async def list_sessions(self, scope: str) -> Json:
        """Answers with a list of `CodingSessionRecord`."""
        ...

    async def archive_session(self, session_id: str) -> bool: ...

    async def unarchive_session(self, session_id: str) -> bool: ...

    async def archive_project(self, cwd: str) -> bool: ...

    async def unarchive_project(self, cwd: str) -> bool: ...


#: Builtin exception types a session call raises that are raised again as
#: themselves, beside those `tau_exec.remote` already carries.
_REBUILT: dict[str, type[Exception]] = {
    cls.__name__: cls
    for cls in (
        RuntimeError,
        TypeError,
        KeyError,
        LookupError,
        NotImplementedError,
        TimeoutError,
        AttributeError,
    )
}


def _to_error(error: Exception) -> RemoteError | None:
    reply = error_reply(error)
    if reply is not None:
        return reply
    text = str(error).encode("utf-8", "backslashreplace").decode("utf-8")
    return RemoteError("failed", text, {"type": type(error).__name__})


def _from_error(error: RemoteError) -> BaseException | None:
    raised = error_raised(error)
    if raised is not None:
        return raised
    data = error.data
    name = data.get("type") if isinstance(data, dict) else None
    if error.code != "failed" or not isinstance(name, str):
        return None
    rebuilt = _REBUILT.get(name)
    if rebuilt is not None:
        return rebuilt(error.message)
    return RemoteSessionError(error.message, name)


_FRONTEND_METHODS = (
    "notify",
    "select",
    "confirm",
    "input",
    "editor",
    "set_status",
    "set_widget",
    "set_title",
    "set_editor_text",
)

_SESSION_METHODS = (
    "attach",
    "detach",
    "attach_frontend",
    "emit_pending_session_start",
    "prompt",
    "queue_prompt",
    "queue_follow_up_message",
    "pop_latest_follow_up_message",
    "pop_latest_steering_message",
    "cancel",
    "abandon_settle_hooks",
    "will_auto_retry",
    "run_terminal_command",
    "run_prompt_prefix",
    "complete_prompt_prefix",
    "handle_command",
    "reload",
    "read_resource_file",
    "save_resource_file",
    "read_theme_files",
    "probe_model_window",
    "compact",
    "compact_detailed",
    "set_auto_compaction_enabled",
    "set_auto_compact_token_threshold",
    "set_reasoning_guard",
    "set_cache_keepalive",
    "set_timed_compaction",
    "clear_setting",
    "export",
    "set_session_name",
    "select_model",
    "describe_models",
    "set_provider",
    "reload_provider_settings",
    "stored_credential_names",
    "save_api_key_login",
    "save_oauth_login",
    "save_custom_provider",
    "forget_login",
    "refresh_model_catalogs",
    "list_providers",
    "save_provider_edit",
    "probe_provider_models",
    "add_provider_models",
    "toggle_scoped_model",
    "set_thinking_default",
    "cycle_scoped_model",
    "set_thinking_level",
    "cycle_thinking_level",
    "new_session",
    "resume",
    "find_session",
    "tree_choices",
    "session_entries",
    "set_label",
    "branch_to_entry",
    "list_sessions",
    "archive_session",
    "unarchive_session",
    "archive_project",
    "unarchive_project",
)

FRONTEND: InterfaceSpec[FrontendCalls] = interface(
    FrontendCalls,
    methods=_FRONTEND_METHODS,
    name="Frontend",
    to_error=_to_error,
    from_error=_from_error,
)
SESSION: InterfaceSpec[SessionCalls] = interface(
    SessionCalls,
    methods=_SESSION_METHODS,
    name="Session",
    to_error=_to_error,
    from_error=_from_error,
)


@functools.cache
def session_wire_version() -> str:
    """The version both ends must share: a hash of the sources that define the calls."""
    return source_version("tau_agent", "tau_ai", "tau_coding", "tau_exec", "tau_wire")


# -- the serving side ---------------------------------------------------------


class _StateRelay:
    """The sink a `SessionServer` attaches for one remote frontend.

    What the session puts here waits in a queue that a task of the relay's
    own sends, so a session is never made to wait for a frontend to read.
    """

    def __init__(self, remote: Sink[Chunk]) -> None:
        self._remote = remote
        self._queue: deque[SessionEvent] = deque()
        self._wake = asyncio.Event()
        self._ended: tuple[str | None] | None = None
        self._failed: str | None = None
        self._pump: asyncio.Task[None] | None = None

    def start(self, attachment: SessionAttachment) -> None:
        """Send `attachment` first, then whatever has been put since it was made."""
        self._queue.appendleft(TranscriptReplaced(attachment.messages))
        self._queue.appendleft(SessionStateChanged(attachment.snapshot))
        self._wake.set()
        self._pump = asyncio.create_task(self._run(), name="tau-session-state-relay")

    async def put(self, item: SessionEvent) -> None:
        if self._failed is not None:
            raise RuntimeError(self._failed)
        if self._queue and type(self._queue[-1]) is type(item):
            # A newer state, or a newer transcript, makes the one before it moot.
            self._queue[-1] = item
        else:
            self._queue.append(item)
        if len(self._queue) > MAX_PENDING_STATES:
            self._failed = "the frontend is not reading its session's state"
            self._queue.clear()
            self._wake.set()
            raise RuntimeError(self._failed)
        self._wake.set()

    async def end(self, error: str | None = None) -> None:
        if self._ended is None:
            self._ended = (error,)
            self._wake.set()

    async def finished(self) -> None:
        """Wait for what was queued to be sent and the stream to be ended."""
        if self._pump is not None:
            with contextlib.suppress(Exception):
                await self._pump

    async def _run(self) -> None:
        try:
            while True:
                while self._queue and self._failed is None:
                    item = self._queue.popleft()
                    if isinstance(item, SessionStateChanged):
                        await _send(self._remote, "state", snapshot_to_json(item.snapshot))
                    else:
                        await _send(self._remote, "transcript", _dump(_MESSAGES, item.messages))
                if self._failed is not None:
                    await self._remote.end(self._failed)
                    return
                if self._ended is not None:
                    await self._remote.end(self._ended[0])
                    return
                self._wake.clear()
                await self._wake.wait()
        except (WireError, RuntimeError, ValueError) as error:
            # The frontend is gone, or was sent something no frame holds.
            self._failed = f"{type(error).__name__}: {error}"
            self._queue.clear()
            with contextlib.suppress(Exception):
                await self._remote.end(self._failed)


class _EventsOut:
    """Puts the events of a run to a remote sink, as chunks.

    Once the frontend is gone the events are dropped and the run goes on: a
    run does not end because nobody is watching it.
    """

    def __init__(self, remote: Sink[Chunk]) -> None:
        self._remote = remote
        self.gone = False

    async def put(self, item: object) -> None:
        if self.gone:
            return
        try:
            await _send(self._remote, "event", _dump(_EVENT, item))
        except (WireError, RuntimeError):
            self.gone = True

    async def end(self, error: str | None = None) -> None:
        if self.gone:
            return
        with contextlib.suppress(WireError, RuntimeError):
            await self._remote.end(error)


class _RemoteFrontend:
    """A `Frontend` whose calls go to a frontend on the far side.

    What a frontend is told (`notify`, `set_status` and the like) returns at
    once and is sent in the order it was said. A question the far side does
    not answer, because the connection is lost or the call fails there,
    raises the wire's error: an answer is only what the far side answers, so
    a shared session asks the frontend attached before.
    """

    def __init__(self, calls: FrontendCalls) -> None:
        self.calls = calls
        self._sending: set[asyncio.Task[Any]] = set()

    def _tell(self, call: Any) -> None:
        task = asyncio.ensure_future(_quietly(call))
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    async def _ask(self, call: Any) -> Any:
        # Through a task, so that it is sent after what was told before it.
        return await asyncio.ensure_future(call)

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        self._tell(self.calls.notify(message, level))

    async def select(
        self, title: str, options: Sequence[str], *, timeout: float | None = None
    ) -> str | None:
        return cast("str | None", await self._ask(self.calls.select(title, list(options), timeout)))

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        return cast(
            bool,
            await self._ask(
                self.calls.confirm(title, message, timeout, confirm_label, destructive)
            ),
        )

    async def input(
        self, title: str, placeholder: str = "", *, timeout: float | None = None
    ) -> str | None:
        return cast("str | None", await self._ask(self.calls.input(title, placeholder, timeout)))

    async def editor(
        self, title: str, prefill: str = "", *, timeout: float | None = None
    ) -> str | None:
        return cast("str | None", await self._ask(self.calls.editor(title, prefill, timeout)))

    def set_status(self, key: str, text: str | None) -> None:
        self._tell(self.calls.set_status(key, text))

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        self._tell(self.calls.set_widget(key, None if lines is None else list(lines), placement))

    def set_title(self, title: str) -> None:
        self._tell(self.calls.set_title(title))

    def set_editor_text(self, text: str) -> None:
        self._tell(self.calls.set_editor_text(text))

    def release(self) -> None:
        release = getattr(self.calls, "release", None)
        if callable(release):
            with contextlib.suppress(Exception):
                release()


async def _quietly(call: Any) -> None:
    with contextlib.suppress(WireError, RuntimeError):
        await call


class SessionServer:
    """Serves a `SessionClient` to one connection.

    With `owns_client`, the client is this connection's own hold on the
    session (a view of a `SharedSession`), and is closed when the connection
    ends. Otherwise the client is left as it is: what this connection
    attached is detached, and the session carries on.

    With `runs`, a run started here is the session's and not its caller's:
    it is kept in that set until it ends, it outlives the call that started
    it and the connection, and its events are dropped once nobody is there
    to take them. Only `cancel` ends it early. Without `runs`, a run ends
    with the call that started it, cancelled or cut off.
    """

    def __init__(
        self,
        client: SessionClient,
        *,
        connection: Connection | None = None,
        owns_client: bool = False,
        runs: set[asyncio.Task[None]] | None = None,
    ) -> None:
        self._client = client
        self._connection = connection
        self._owns_client = owns_client
        self._runs = runs
        self._relays: dict[int, _StateRelay] = {}
        self._subscriptions = 0
        self._frontend: _RemoteFrontend | None = None
        self._closed = False

    async def attach(self, events: Sink[Chunk]) -> int:
        relay = _StateRelay(events)
        relay.start(await self._client.attach(relay))
        self._subscriptions += 1
        self._relays[self._subscriptions] = relay
        return self._subscriptions

    async def detach(self, subscription: int) -> None:
        relay = self._relays.pop(subscription, None)
        if relay is None:
            return
        await self._client.detach(relay)
        await relay.end()
        await relay.finished()

    async def attach_frontend(self, frontend: FrontendCalls | None) -> None:
        before = self._frontend
        self._frontend = None if frontend is None else _RemoteFrontend(frontend)
        if before is not None or self._frontend is not None:
            await self._client.attach_frontend(self._frontend)
        if before is not None:
            before.release()

    async def emit_pending_session_start(self) -> None:
        await self._client.emit_pending_session_start()

    async def prompt(
        self,
        content: str,
        events: Sink[Chunk],
        streaming_behavior: str | None,
        source: str,
        custom_type: str | None,
        details: Json | None,
        prepared: bool,
    ) -> None:
        out = _EventsOut(events)
        run: asyncio.Task[None] = asyncio.create_task(
            self._client.prompt(
                content,
                out,
                streaming_behavior=cast("StreamingBehavior | None", streaming_behavior),
                source=cast(PromptSource, source),
                custom_type=custom_type,
                details=None if details is None else _load(_DETAILS, details),
                prepared=prepared,
            ),
            name="tau-session-run",
        )
        if self._runs is not None:
            self._runs.add(run)
            run.add_done_callback(self._runs.discard)
        try:
            await asyncio.shield(run)
        except asyncio.CancelledError:
            if run.done():
                raise
            if self._runs is not None:
                # The runs are the session's: this one goes on, whether the
                # frontend left or only stopped waiting. A frontend that
                # leaves in the middle of a turn cancels its call on the way
                # out, with the connection still open, and that must not be
                # read as an abort. A run is ended by `cancel`.
                out.gone = True
                run.add_done_callback(_forget_outcome)
                raise
            run.cancel()
            with contextlib.suppress(BaseException):
                await run
            raise

    async def queue_prompt(
        self, content: str, streaming_behavior: str, source: str, prepared: bool
    ) -> Json:
        result = await self._client.queue_prompt(
            content,
            streaming_behavior=cast(StreamingBehavior, streaming_behavior),
            source=cast(PromptSource, source),
            prepared=prepared,
        )
        return _dump(QueuePromptResult, result)

    async def queue_follow_up_message(
        self, content: str, custom_type: str | None, details: Json | None
    ) -> None:
        await self._client.queue_follow_up_message(
            content,
            custom_type=custom_type,
            details=None if details is None else _load(_DETAILS, details),
        )

    async def pop_latest_follow_up_message(self) -> str | None:
        return await self._client.pop_latest_follow_up_message()

    async def pop_latest_steering_message(self) -> str | None:
        return await self._client.pop_latest_steering_message()

    async def cancel(self) -> None:
        self._client.cancel()

    async def abandon_settle_hooks(self) -> None:
        self._client.abandon_settle_hooks()

    async def will_auto_retry(self, message: Json) -> bool:
        return await self._client.will_auto_retry(_load(AssistantMessage, message))

    async def run_terminal_command(self, command: str, add_to_context: bool) -> Json:
        result = await self._client.run_terminal_command(command, add_to_context=add_to_context)
        return _dump(TerminalCommandResult, result)

    async def run_prompt_prefix(self, prefix: str, text: str, private: bool) -> Json:
        result = await self._client.run_prompt_prefix(prefix, text, private=private)
        return _dump(PromptPrefixResult, result)

    async def complete_prompt_prefix(self, prefix: str, text: str, cursor: int) -> Json:
        answer = await self._client.complete_prompt_prefix(prefix, text, cursor)
        return _dump(PromptCompletion | None, answer)

    async def handle_command(self, text: str) -> Json:
        return _command_result_to_json(await self._client.handle_command(text))

    async def reload(self) -> Json:
        return _dump(CodingReloadSummary, await self._client.reload())

    async def read_resource_file(self, path: str) -> bytes:
        return await self._client.read_resource_file(path)

    async def save_resource_file(self, path: str, data: bytes, expected: bytes) -> None:
        await self._client.save_resource_file(path, data, expected=expected)

    async def read_theme_files(self) -> Json:
        return _dump(tuple[ThemeFile, ...], await self._client.read_theme_files())

    async def probe_model_window(self, model: str | None) -> str:
        return await self._client.probe_model_window(model)

    async def compact(self, instructions: str | None) -> str:
        return await self._client.compact(instructions)

    async def compact_detailed(self, instructions: str | None) -> Json:
        return _dump(ManualCompactionResult, await self._client.compact_detailed(instructions))

    async def set_auto_compaction_enabled(self, enabled: bool) -> None:
        await self._client.set_auto_compaction_enabled(enabled)

    async def set_auto_compact_token_threshold(self, threshold: int) -> None:
        await self._client.set_auto_compact_token_threshold(threshold)

    async def set_reasoning_guard(self, enabled: bool, chars: int | None) -> None:
        await self._client.set_reasoning_guard(ReasoningGuardSetting(enabled=enabled, chars=chars))

    async def set_cache_keepalive(self, enabled: bool) -> None:
        await self._client.set_cache_keepalive(enabled)

    async def set_timed_compaction(self, enabled: bool) -> None:
        await self._client.set_timed_compaction(enabled)

    async def clear_setting(self, setting: SessionSetting) -> None:
        await self._client.clear_setting(setting)

    async def export(self, destination: str | None, format: str | None) -> str:
        written = await self._client.export(
            None if destination is None else Path(destination), format=format
        )
        return str(written)

    async def set_session_name(self, name: str) -> str:
        return await self._client.set_session_name(name)

    async def select_model(self, choice: ModelChoice, commit: bool) -> None:
        await self._client.select_model(choice, commit=commit)

    async def describe_models(self, choices: Sequence[ModelChoice]) -> Json:
        return _dump(tuple[ModelInfo, ...], await self._client.describe_models(tuple(choices)))

    async def set_provider(self, provider_name: str, persist_default: bool) -> None:
        await self._client.set_provider(provider_name, persist_default=persist_default)

    async def reload_provider_settings(self) -> None:
        await self._client.reload_provider_settings()

    async def stored_credential_names(self) -> Sequence[str]:
        return list(await self._client.stored_credential_names())

    async def save_api_key_login(self, provider_name: str, api_key: str) -> None:
        await self._client.save_api_key_login(provider_name, api_key)

    async def save_oauth_login(self, provider_name: str, credential: Json) -> None:
        await self._client.save_oauth_login(provider_name, _load(OAuthCredential, credential))

    async def save_custom_provider(self, login: CustomProviderLogin) -> None:
        await self._client.save_custom_provider(login)

    async def forget_login(self, provider_name: str) -> LogoutResult:
        return await self._client.forget_login(provider_name)

    async def refresh_model_catalogs(self) -> None:
        await self._client.refresh_model_catalogs()

    async def list_providers(self) -> Sequence[ProviderInfo]:
        return list(await self._client.list_providers())

    async def save_provider_edit(self, edit: ProviderEdit) -> None:
        await self._client.save_provider_edit(edit)

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        return await self._client.probe_provider_models(provider_name)

    async def add_provider_models(self, provider_name: str, served: Sequence[ServedModel]) -> None:
        await self._client.add_provider_models(provider_name, served)

    async def toggle_scoped_model(self, choice: ModelChoice) -> Sequence[ModelChoice]:
        return list(await self._client.toggle_scoped_model(choice))

    async def set_thinking_default(self, choice: ModelChoice, level: str | None) -> None:
        await self._client.set_thinking_default(choice, level)

    async def cycle_scoped_model(self, reverse: bool) -> None:
        await self._client.cycle_scoped_model(reverse=reverse)

    async def set_thinking_level(self, level: str, commit: bool) -> None:
        await self._client.set_thinking_level(level, commit=commit)

    async def cycle_thinking_level(self, commit: bool) -> None:
        await self._client.cycle_thinking_level(commit=commit)

    async def new_session(self) -> str:
        return await self._client.new_session()

    async def resume(self, session_id: str) -> str:
        return await self._client.resume(session_id)

    async def find_session(self, reference: str) -> str:
        return await self._client.find_session(reference)

    async def tree_choices(self) -> Json:
        return _dump(tuple[SessionTreeChoice, ...], await self._client.tree_choices())

    async def session_entries(self, entries: Sink[Chunk]) -> None:
        error: str | None = None
        try:
            await _send(entries, "entries", _dump(_ENTRIES, await self._client.session_entries()))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with contextlib.suppress(WireError, RuntimeError):
                await entries.end(error)

    async def set_label(self, target_id: str, label: str | None) -> float:
        return await self._client.set_label(target_id, label)

    async def branch_to_entry(
        self,
        entry_id: str,
        summarize: bool,
        custom_instructions: str | None,
        replace_instructions: bool,
    ) -> Json:
        result = await self._client.branch_to_entry(
            entry_id,
            summarize=summarize,
            custom_instructions=custom_instructions,
            replace_instructions=replace_instructions,
        )
        return _dump(SessionTreeBranchResult, result)

    async def list_sessions(self, scope: str) -> Json:
        records = await self._client.list_sessions(cast(SessionScope, scope))
        return _dump(tuple[CodingSessionRecord, ...], records)

    async def archive_session(self, session_id: str) -> bool:
        return await self._client.archive_session(session_id)

    async def unarchive_session(self, session_id: str) -> bool:
        return await self._client.unarchive_session(session_id)

    async def archive_project(self, cwd: str) -> bool:
        return await self._client.archive_project(Path(cwd))

    async def unarchive_project(self, cwd: str) -> bool:
        return await self._client.unarchive_project(Path(cwd))

    async def aclose(self) -> None:
        """Let go of what this connection attached. Called when the connection ends."""
        if self._closed:
            return
        self._closed = True
        relays, self._relays = self._relays, {}
        for relay in relays.values():
            with contextlib.suppress(Exception):
                await self._client.detach(relay)
            await relay.end()
        frontend, self._frontend = self._frontend, None
        if frontend is not None:
            with contextlib.suppress(Exception):
                await self._client.attach_frontend(None)
        if self._owns_client:
            await self._client.aclose()


def _forget_outcome(run: asyncio.Task[None]) -> None:
    """Take the result of a run nobody waits for, so its error is not reported as lost."""
    if not run.cancelled():
        run.exception()


def serve_session_wire(
    client: SessionClient | SharedSession,
    *,
    runs: set[asyncio.Task[None]] | None = None,
    **options: Any,
) -> Acceptor:
    """An acceptor that serves a session to every link given to its `accept`.

    Given a `SharedSession`, each connection gets a view of it, closed when
    that connection ends: the way to serve several frontends at once. Given a
    client, every connection calls that one client. `runs` is as for
    `SessionServer`. The options are `tau_wire.Acceptor`'s. Errors are sent
    with what they say: whoever holds a session is trusted with its error
    messages.
    """
    options.setdefault("version", session_wire_version())
    options.setdefault("redact_errors", False)

    def root(connection: Connection) -> Served[SessionCalls]:
        if isinstance(client, SharedSession):
            server = SessionServer(
                client.view(), connection=connection, owns_client=True, runs=runs
            )
        else:
            server = SessionServer(client, connection=connection, runs=runs)
        return Served(cast(SessionCalls, server), SESSION)

    return Acceptor(roots={SESSION.name: root}, **options)


# -- the calling side ---------------------------------------------------------


#: Makes the context in which what arrives is handed over.
type _Within = Callable[[], AbstractContextManager[object]]


class _StateIn:
    """The sink a `RemoteSessionClient` hosts for one attached frontend sink."""

    def __init__(self, sink: Sink[SessionEvent], within: _Within) -> None:
        self._sink = sink
        self._within = within
        self._assembler = _Assembler()
        self._snapshot: SessionSnapshot | None = None
        self.subscription = 0
        self.first: asyncio.Future[SessionAttachment] = asyncio.get_running_loop().create_future()

    async def put(self, item: Chunk) -> None:
        whole = self._assembler.take(item)
        if whole is None:
            return
        kind, data = whole
        if kind == "state":
            snapshot = snapshot_from_json(data)
            if self.first.done():
                with self._within():
                    await self._sink.put(SessionStateChanged(snapshot))
            else:
                self._snapshot = snapshot
        elif kind == "transcript":
            messages = cast("tuple[AgentMessage, ...]", _load(_MESSAGES, data))
            if self.first.done():
                with self._within():
                    await self._sink.put(TranscriptReplaced(messages))
            elif self._snapshot is not None:
                self.first.set_result(SessionAttachment(self._snapshot, messages))
                # Whoever awaits the attachment runs before the next event is
                # put: a frontend gets its starting state first.
                await asyncio.sleep(0)

    async def end(self, error: str | None = None) -> None:
        if not self.first.done():
            self.first.set_exception(
                ConnectionError(error or "the session ended the stream before its state arrived")
            )
            return
        with self._within():
            await self._sink.end(error)


class _EventsIn:
    """The sink a `RemoteSessionClient` hosts for the events of one run."""

    def __init__(self, sink: Sink[Any], within: _Within) -> None:
        self._sink = sink
        self._within = within
        self._assembler = _Assembler()
        self.ended = False

    async def put(self, item: Chunk) -> None:
        whole = self._assembler.take(item)
        if whole is not None:
            with self._within():
                await self._sink.put(_load(_EVENT, whole[1]))

    async def end(self, error: str | None = None) -> None:
        # Once: a lost connection ends the stream, and so does the failed call.
        if not self.ended:
            self.ended = True
            with self._within():
                await self._sink.end(error)


class _Collected:
    """A sink that keeps the one value put to it."""

    def __init__(self) -> None:
        self._assembler = _Assembler()
        self.data: Json | None = None

    async def put(self, item: Chunk) -> None:
        whole = self._assembler.take(item)
        if whole is not None:
            self.data = whole[1]

    async def end(self, error: str | None = None) -> None:
        del error


class _FrontendServer:
    """Answers `FrontendCalls` by calling a `Frontend`."""

    def __init__(self, frontend: Frontend, within: _Within) -> None:
        self._frontend = frontend
        self._within = within

    async def notify(self, message: str, level: str) -> None:
        with self._within():
            self._frontend.notify(message, cast(NotifyLevel, level))

    async def select(self, title: str, options: Sequence[str], timeout: float | None) -> str | None:
        with self._within():
            return await self._frontend.select(title, list(options), timeout=timeout)

    async def confirm(
        self,
        title: str,
        message: str,
        timeout: float | None,
        confirm_label: str | None,
        destructive: bool,
    ) -> bool:
        with self._within():
            return await self._frontend.confirm(
                title, message, timeout=timeout, **confirm_options(confirm_label, destructive)
            )

    async def input(self, title: str, placeholder: str, timeout: float | None) -> str | None:
        with self._within():
            return await self._frontend.input(title, placeholder, timeout=timeout)

    async def editor(self, title: str, prefill: str, timeout: float | None) -> str | None:
        with self._within():
            return await self._frontend.editor(title, prefill, timeout=timeout)

    async def set_status(self, key: str, text: str | None) -> None:
        with self._within():
            self._frontend.set_status(key, text)

    async def set_widget(self, key: str, lines: Sequence[str] | None, placement: str) -> None:
        with self._within():
            self._frontend.set_widget(
                key, None if lines is None else list(lines), placement=cast(Placement, placement)
            )

    async def set_title(self, title: str) -> None:
        with self._within():
            self._frontend.set_title(title)

    async def set_editor_text(self, text: str) -> None:
        with self._within():
            self._frontend.set_editor_text(text)


class RemoteSessionClient:
    """A `SessionClient` whose session is on the far side of a connection.

    `connection`, when given, is this client's own: `aclose` ends it. The
    session is not closed with it. It belongs to the process that serves it,
    and another frontend may attach to it afterwards.
    """

    def __init__(self, calls: SessionCalls, *, connection: Connection | None = None) -> None:
        self._calls = calls
        self._connection = connection
        self._states: list[tuple[Sink[SessionEvent], _StateIn]] = []
        self._sending: set[asyncio.Task[None]] = set()
        self._closed = False
        self._within: _Within = contextlib.nullcontext

    def deliver_within(self, context: _Within) -> None:
        """Hand over what arrives inside `context()`.

        Events and a frontend's calls arrive in the connection's tasks, which
        were started before the frontend was. A frontend whose code must run
        in a context of its own (a Textual app's, say) names it here.
        """
        self._within = context

    def _delivering(self) -> AbstractContextManager[object]:
        return self._within()

    @property
    def workspace(self) -> Workspace | None:
        return None

    @property
    def frontend_host(self) -> FrontendHost | None:
        return None

    @property
    def connection(self) -> Connection | None:
        """The connection this client owns, if it owns one."""
        return self._connection

    # -- state ---------------------------------------------------------------

    async def attach(self, events: Sink[SessionEvent]) -> SessionAttachment:
        state = _StateIn(events, self._delivering)
        state.subscription = await self._calls.attach(state)
        self._states.append((events, state))
        return await state.first

    async def detach(self, events: Sink[SessionEvent]) -> None:
        for index, (sink, state) in enumerate(self._states):
            if sink is events:
                del self._states[index]
                await self._calls.detach(state.subscription)
                return

    async def attach_frontend(self, frontend: Frontend | None) -> None:
        await self._calls.attach_frontend(
            None
            if frontend is None
            else cast(FrontendCalls, _FrontendServer(frontend, self._delivering))
        )

    # -- running -------------------------------------------------------------

    async def emit_pending_session_start(self) -> None:
        await self._calls.emit_pending_session_start()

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
        incoming = _EventsIn(events, self._delivering)
        try:
            await self._calls.prompt(
                content,
                incoming,
                streaming_behavior,
                source,
                custom_type,
                None if details is None else _dump(_DETAILS, details),
                prepared,
            )
        except BaseException as error:
            # The call ended without the stream's end: the connection was
            # lost, or the call refused. The caller's sink is ended here.
            with contextlib.suppress(Exception):
                await incoming.end(f"{type(error).__name__}: {error}")
            raise
        await incoming.end()

    async def queue_prompt(
        self,
        content: str,
        *,
        streaming_behavior: StreamingBehavior,
        source: PromptSource = "interactive",
        prepared: bool = False,
    ) -> QueuePromptResult:
        data = await self._calls.queue_prompt(content, streaming_behavior, source, prepared)
        return cast(QueuePromptResult, _load(QueuePromptResult, data))

    async def queue_follow_up_message(
        self,
        content: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> None:
        await self._calls.queue_follow_up_message(
            content, custom_type, None if details is None else _dump(_DETAILS, details)
        )

    async def pop_latest_follow_up_message(self) -> str | None:
        return await self._calls.pop_latest_follow_up_message()

    async def pop_latest_steering_message(self) -> str | None:
        return await self._calls.pop_latest_steering_message()

    def _send_unanswered(self, call: Any) -> None:
        task: asyncio.Task[None] = asyncio.ensure_future(_quietly(call))
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    def cancel(self) -> None:
        self._send_unanswered(self._calls.cancel())

    def abandon_settle_hooks(self) -> None:
        self._send_unanswered(self._calls.abandon_settle_hooks())

    async def will_auto_retry(self, message: AssistantMessage) -> bool:
        return await self._calls.will_auto_retry(_dump(AssistantMessage, message))

    async def run_terminal_command(
        self, command: str, *, add_to_context: bool
    ) -> TerminalCommandResult:
        data = await self._calls.run_terminal_command(command, add_to_context)
        return cast(TerminalCommandResult, _load(TerminalCommandResult, data))

    async def run_prompt_prefix(
        self, prefix: str, text: str, *, private: bool
    ) -> PromptPrefixResult:
        data = await self._calls.run_prompt_prefix(prefix, text, private)
        return cast(PromptPrefixResult, _load(PromptPrefixResult, data))

    async def complete_prompt_prefix(
        self, prefix: str, text: str, cursor: int
    ) -> PromptCompletion | None:
        data = await self._calls.complete_prompt_prefix(prefix, text, cursor)
        return cast("PromptCompletion | None", _load(PromptCompletion | None, data))

    # -- commands and resources ----------------------------------------------

    async def handle_command(self, text: str) -> CommandResult:
        return _command_result_from_json(await self._calls.handle_command(text))

    async def reload(self) -> CodingReloadSummary:
        return cast(CodingReloadSummary, _load(CodingReloadSummary, await self._calls.reload()))

    async def read_resource_file(self, path: str) -> bytes:
        return await self._calls.read_resource_file(path)

    async def save_resource_file(self, path: str, data: bytes, *, expected: bytes) -> None:
        await self._calls.save_resource_file(path, data, expected)

    async def read_theme_files(self) -> tuple[ThemeFile, ...]:
        data = await self._calls.read_theme_files()
        return cast("tuple[ThemeFile, ...]", _load(tuple[ThemeFile, ...], data))

    async def probe_model_window(self, model: str | None = None) -> str:
        return await self._calls.probe_model_window(model)

    async def compact(self, instructions: str | None = None) -> str:
        return await self._calls.compact(instructions)

    async def compact_detailed(self, instructions: str | None = None) -> ManualCompactionResult:
        data = await self._calls.compact_detailed(instructions)
        return cast(ManualCompactionResult, _load(ManualCompactionResult, data))

    async def set_auto_compaction_enabled(self, enabled: bool) -> None:
        await self._calls.set_auto_compaction_enabled(enabled)

    async def set_auto_compact_token_threshold(self, threshold: int) -> None:
        await self._calls.set_auto_compact_token_threshold(threshold)

    async def set_reasoning_guard(self, setting: ReasoningGuardSetting) -> None:
        await self._calls.set_reasoning_guard(setting.enabled, setting.chars)

    async def set_cache_keepalive(self, enabled: bool) -> None:
        await self._calls.set_cache_keepalive(enabled)

    async def set_timed_compaction(self, enabled: bool) -> None:
        await self._calls.set_timed_compaction(enabled)

    async def clear_setting(self, setting: SessionSetting) -> None:
        await self._calls.clear_setting(setting)

    async def export(self, destination: Path | None = None, *, format: str | None = None) -> Path:
        written = await self._calls.export(
            None if destination is None else str(destination), format
        )
        return Path(written)

    async def set_session_name(self, name: str) -> str:
        return await self._calls.set_session_name(name)

    # -- model ---------------------------------------------------------------

    async def select_model(self, choice: ModelChoice, *, commit: bool = False) -> None:
        await self._calls.select_model(choice, commit)

    async def describe_models(self, choices: Sequence[ModelChoice]) -> tuple[ModelInfo, ...]:
        data = await self._calls.describe_models(list(choices))
        return cast("tuple[ModelInfo, ...]", _load(tuple[ModelInfo, ...], data))

    async def set_provider(self, provider_name: str, *, persist_default: bool = True) -> None:
        await self._calls.set_provider(provider_name, persist_default)

    async def reload_provider_settings(self) -> None:
        await self._calls.reload_provider_settings()

    # -- logins --------------------------------------------------------------
    #
    # Kept where the session is, so in the server's home, not this process's.
    # A server of a build without these calls says so, and nothing is written
    # here instead.

    async def stored_credential_names(self) -> tuple[str, ...]:
        async with _login_calls():
            return tuple(await self._calls.stored_credential_names())

    async def save_api_key_login(self, provider_name: str, api_key: str) -> None:
        async with _login_calls():
            await self._calls.save_api_key_login(provider_name, api_key)

    async def save_oauth_login(self, provider_name: str, credential: OAuthCredential) -> None:
        async with _login_calls():
            await self._calls.save_oauth_login(provider_name, _dump(OAuthCredential, credential))

    async def save_custom_provider(self, login: CustomProviderLogin) -> None:
        async with _login_calls():
            await self._calls.save_custom_provider(login)

    async def forget_login(self, provider_name: str) -> LogoutResult:
        async with _login_calls():
            return await self._calls.forget_login(provider_name)

    async def refresh_model_catalogs(self) -> None:
        await self._calls.refresh_model_catalogs()

    # The providers of the server's home. A server of a build without these
    # calls says so, as for logins.

    async def list_providers(self) -> tuple[ProviderInfo, ...]:
        async with _provider_calls():
            return tuple(await self._calls.list_providers())

    async def save_provider_edit(self, edit: ProviderEdit) -> None:
        async with _provider_calls():
            await self._calls.save_provider_edit(edit)

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        async with _provider_calls():
            return await self._calls.probe_provider_models(provider_name)

    async def add_provider_models(self, provider_name: str, served: Sequence[ServedModel]) -> None:
        async with _provider_calls():
            await self._calls.add_provider_models(provider_name, list(served))

    async def toggle_scoped_model(self, choice: ModelChoice) -> tuple[ModelChoice, ...]:
        return tuple(await self._calls.toggle_scoped_model(choice))

    async def set_thinking_default(self, choice: ModelChoice, level: str | None) -> None:
        try:
            await self._calls.set_thinking_default(choice, level)
        except RemoteError as exc:
            if exc.code != "no_such_method":
                raise
            raise NotImplementedError("This server cannot save thinking defaults") from exc

    async def cycle_scoped_model(self, *, reverse: bool = False) -> None:
        await self._calls.cycle_scoped_model(reverse)

    async def set_thinking_level(self, level: str, *, commit: bool = False) -> None:
        await self._calls.set_thinking_level(level, commit)

    async def cycle_thinking_level(self, *, commit: bool = False) -> None:
        await self._calls.cycle_thinking_level(commit)

    # -- sessions ------------------------------------------------------------

    async def new_session(self) -> str:
        return await self._calls.new_session()

    async def resume(self, session_id: str) -> str:
        return await self._calls.resume(session_id)

    async def find_session(self, reference: str) -> str:
        return await self._calls.find_session(reference)

    async def tree_choices(self) -> tuple[SessionTreeChoice, ...]:
        data = await self._calls.tree_choices()
        return cast("tuple[SessionTreeChoice, ...]", _load(tuple[SessionTreeChoice, ...], data))

    async def session_entries(self) -> tuple[SessionEntry, ...]:
        collected = _Collected()
        await self._calls.session_entries(collected)
        if collected.data is None:
            raise ConnectionError("the session's entries did not arrive")
        return cast("tuple[SessionEntry, ...]", _load(_ENTRIES, collected.data))

    async def set_label(self, target_id: str, label: str | None) -> float:
        return await self._calls.set_label(target_id, label)

    async def branch_to_entry(
        self,
        entry_id: str,
        *,
        summarize: bool = False,
        custom_instructions: str | None = None,
        replace_instructions: bool = False,
    ) -> SessionTreeBranchResult:
        data = await self._calls.branch_to_entry(
            entry_id, summarize, custom_instructions, replace_instructions
        )
        return cast(SessionTreeBranchResult, _load(SessionTreeBranchResult, data))

    async def list_sessions(self, scope: SessionScope = "all") -> tuple[CodingSessionRecord, ...]:
        data = await self._calls.list_sessions(scope)
        return cast("tuple[CodingSessionRecord, ...]", _load(tuple[CodingSessionRecord, ...], data))

    async def archive_session(self, session_id: str) -> bool:
        return await self._calls.archive_session(session_id)

    async def unarchive_session(self, session_id: str) -> bool:
        return await self._calls.unarchive_session(session_id)

    async def archive_project(self, cwd: Path) -> bool:
        return await self._calls.archive_project(str(cwd))

    async def unarchive_project(self, cwd: Path) -> bool:
        return await self._calls.unarchive_project(str(cwd))

    async def aclose(self) -> None:
        """Let go of the session: it is left running for whoever serves it."""
        if self._closed:
            return
        self._closed = True
        self._states.clear()
        release = getattr(self._calls, "release", None)
        if callable(release):
            with contextlib.suppress(Exception):
                release()
        if self._connection is not None:
            await self._connection.aclose()


class LoginsNotSupportedError(NotImplementedError):
    """The served session's build has no calls to keep logins in its home."""


@contextlib.asynccontextmanager
async def _login_calls() -> typing.AsyncIterator[None]:
    try:
        yield
    except RemoteError as exc:
        if exc.code != "no_such_method":
            raise
        raise LoginsNotSupportedError(
            "Logins are not supported by this server; log in where the session runs"
        ) from exc


@contextlib.asynccontextmanager
async def _provider_calls() -> typing.AsyncIterator[None]:
    try:
        yield
    except RemoteError as exc:
        if exc.code != "no_such_method":
            raise
        raise NotImplementedError(
            "This server cannot manage providers; manage them where the session runs"
        ) from exc


async def connect_session(link: Link, **options: Any) -> RemoteSessionClient:
    """Connect to a served session over `link` and return its client.

    The client owns the connection and ends it in `aclose`. The options are
    `tau_wire.connect`'s; `auth` carries the server's token. A server of
    another build refuses with `RemoteError` whose code is
    ``version_mismatch``.
    """
    options.setdefault("version", session_wire_version())
    connection, calls = await connect(link, want=SESSION, **options)
    return RemoteSessionClient(calls, connection=connection)


__all__ = [
    "CHUNK_BYTES",
    "FRONTEND",
    "MAX_PENDING_STATES",
    "SESSION",
    "Chunk",
    "CommandInfo",
    "CommandResultData",
    "FrontendCalls",
    "Json",
    "LoginsNotSupportedError",
    "RemoteSessionClient",
    "RemoteSessionError",
    "SessionCalls",
    "SessionServer",
    "SnapshotData",
    "ToolInfo",
    "connect_session",
    "serve_session_wire",
    "session_wire_version",
]

if typing.TYPE_CHECKING:
    # The interface is structural; this is where a drift from it is reported.
    _CLIENT: SessionClient = RemoteSessionClient(cast(SessionCalls, None))
