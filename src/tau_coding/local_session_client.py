"""A `SessionClient` over a coding session in the same process.

Every call is forwarded to the session. What the wire will have to carry is
all here in miniature: state is read from the session into a `SessionSnapshot`
and sent to the sinks that attached, a run's events are put to a sink, and the
optional parts of a session are named in the snapshot's `capabilities`.

The session is taken as it comes. A member it lacks reads as that member's
default and a call it lacks is left out of `capabilities`, so a test double
with a handful of members is a session as far as a frontend can tell.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from inspect import isawaitable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from tau_agent.messages import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_agent.session.entries import SessionEntry
from tau_agent.types import JSONValue
from tau_coding import provider_admin, provider_login
from tau_coding.commands import CommandResult, resolve_command_message
from tau_coding.credentials import OAuthCredential
from tau_coding.extensions.api import NotifyLevel, NullUiBridge, Placement, confirm_options
from tau_coding.paths import TauPaths
from tau_coding.provider_admin import ProviderEdit, ProviderInfo, ProviderProbe, ServedModel
from tau_coding.provider_config import (
    AnthropicProviderConfig,
    OpenAICompatibleProviderConfig,
    ProviderConfigError,
    provider_thinking_levels,
)
from tau_coding.provider_login import CustomProviderLogin, LogoutResult
from tau_coding.reasoning_guard import ReasoningGuardSetting
from tau_coding.reload import CodingReloadSummary
from tau_coding.resource_files import HostReader, ResourceDir
from tau_coding.resources import TauResourcePaths, ThemeFile, read_theme_files
from tau_coding.session_client import (
    SNAPSHOT_FIELDS,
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
from tau_coding.session_state import SessionState
from tau_coding.session_types import (
    TERMINAL_COMMAND_PREFIX,
    ManualCompactionResult,
    ModelChoice,
    ModelSettingsInfo,
    PromptCompletion,
    PromptPrefixResult,
    QueuePromptResult,
    SessionSetting,
    SessionTreeBranchResult,
    SessionTreeChoice,
    TerminalCommandResult,
)
from tau_exec import Sink, Workspace
from tau_exec.edits import file_lock
from tau_exec.local import replace_host_file

_logger = logging.getLogger(__name__)

#: Calls named in `capabilities` when the session has a method of that name.
_SESSION_CALLS: tuple[str, ...] = (
    "abandon_settle_hooks",
    "branch_to_entry",
    "cancel",
    "complete_prompt_prefix",
    "new_session",
    "pop_latest_follow_up_message",
    "pop_latest_steering_message",
    "queue_follow_up_message",
    "refresh_model_catalogs",
    "run_prompt_prefix",
    "run_terminal_command",
    "set_label",
    "set_thinking_default",
    "toggle_scoped_model",
    "tree_choices",
)
#: Calls named when the session has any one of these methods.
_SESSION_CALL_FORMS: dict[str, tuple[str, ...]] = {
    "cycle_scoped_model": ("preview_cycle_scoped_model", "cycle_scoped_model"),
    "cycle_thinking_level": ("preview_cycle_thinking_level", "cycle_thinking_level"),
    "set_thinking_level": ("preview_thinking_level", "set_thinking_level"),
}
#: Calls named when the session's manager has a method of that name.
_MANAGER_CALLS: tuple[str, ...] = (
    "archive_project",
    "archive_session",
    "unarchive_project",
    "unarchive_session",
)


def _has(target: object, name: str) -> bool:
    return callable(getattr(target, name, None))


def _capabilities(session: Any) -> frozenset[str]:
    names = {name for name in _SESSION_CALLS if _has(session, name)}
    names.update(
        name
        for name, forms in _SESSION_CALL_FORMS.items()
        if any(_has(session, form) for form in forms)
    )
    manager = getattr(session, "session_manager", None)
    if manager is not None:
        names.add("sessions")
        names.update(name for name in _MANAGER_CALLS if _has(manager, name))
    return frozenset(names)


def _thinking_level(session: Any) -> str | None:
    level = getattr(session, "thinking_level", None)
    if level:
        return str(level)
    level = getattr(getattr(session, "state", None), "thinking_level", None)
    return str(level) if level else None


def _optional_tuple(session: Any, name: str) -> tuple[Any, ...] | None:
    value = getattr(session, name, None)
    return None if value is None else tuple(value)


def _model_choices(session: Any) -> tuple[ModelChoice, ...]:
    choices = getattr(session, "available_model_choices", None)
    if choices is not None:
        return tuple(choices)
    return tuple(
        ModelChoice(provider_name=session.provider_name, model=model)
        for model in session.available_models
    )


def _queue(session: Any) -> object:
    queue_update_event = getattr(session, "queue_update_event", None)
    return queue_update_event() if callable(queue_update_event) else None


def _optional_bool(session: Any, name: str) -> bool | None:
    value = getattr(session, name, None)
    return None if value is None else bool(value)


def _path_or_none(session: Any, name: str) -> Path | None:
    value = getattr(session, name, None)
    return value if isinstance(value, Path) else None


def _session_file(session: Any) -> Path | None:
    storage = getattr(session, "storage", None)
    return storage.path if isinstance(storage, JsonlSessionStorage) else None


def model_info(
    session: Any,
    choice: ModelChoice | None = None,
    settings: ModelSettingsInfo | None = None,
) -> ModelInfo:
    """Say what the session's configuration holds of a model, the selected one by default.

    Where the configuration is silent the answer is what a Pi client is told
    of a model nothing describes: text in, completions API, no prices.
    `settings`, the session's `describe_model_settings` answer for the
    model, fills what the user saved and may save; without it those fields
    keep their defaults.
    """
    selected = choice or ModelChoice(provider_name=session.provider_name, model=session.model)
    provider_config = getattr(session, "provider_config", None)
    provider = provider_config(selected.provider_name) if callable(provider_config) else None
    metadata = provider.model_metadata.get(selected.model) if provider is not None else None
    configured_api = (
        provider.api
        if isinstance(provider, OpenAICompatibleProviderConfig | AnthropicProviderConfig)
        else None
    )
    api = (
        metadata.api
        if metadata is not None and metadata.api is not None
        else configured_api
        if isinstance(configured_api, str)
        else "openai-responses"
        if selected.provider_name == "openai-codex"
        else "openai-completions"
    )
    reasoning = (
        metadata.reasoning
        if metadata is not None and metadata.reasoning is not None
        else bool(provider_thinking_levels(provider, model=selected.model))
        if provider is not None
        else bool(getattr(session, "available_thinking_levels", ()))
    )
    context_window = (
        metadata.context_window
        if metadata is not None and metadata.context_window is not None
        else provider.context_windows.get(selected.model)
        if provider is not None
        else None
    )
    cost = metadata.cost if metadata is not None else {}
    active = selected == ModelChoice(provider_name=session.provider_name, model=session.model)
    thinking_levels = (
        provider_thinking_levels(provider, model=selected.model)
        if provider is not None
        else tuple(getattr(session, "available_thinking_levels", ()))
        if active
        else ()
    )
    return ModelInfo(
        provider_name=selected.provider_name,
        model=selected.model,
        name=metadata.name if metadata is not None and metadata.name else selected.model,
        api=api,
        base_url=(
            metadata.base_url
            if metadata is not None and metadata.base_url is not None
            else provider.base_url
            if provider is not None
            else ""
        ),
        reasoning=reasoning,
        input=tuple(metadata.input) if metadata is not None and metadata.input else ("text",),
        context_window=cast(int, context_window or getattr(session, "context_window_tokens", 0)),
        max_tokens=(
            metadata.max_tokens
            if metadata is not None and metadata.max_tokens is not None
            else 16_384
        ),
        cost={
            "input": cost.get("input", 0.0),
            "output": cost.get("output", 0.0),
            "cacheRead": cost.get("cacheRead", 0.0),
            "cacheWrite": cost.get("cacheWrite", 0.0),
        },
        thinking_levels=tuple(thinking_levels),
        thinking_default=settings.thinking_default if settings is not None else None,
        can_star=settings is not None and settings.can_star,
        can_set_thinking_default=settings is not None and settings.can_set_thinking_default,
    )


#: How each field of a snapshot is read from a session. A field with no
#: default here is one every session has, and reading it from a session that
#: lacks it fails as reading the session itself would.
_READERS: dict[str, Callable[[Any], object]] = {
    "cwd": lambda s: s.cwd,
    "session_id": lambda s: getattr(s, "session_id", None),
    "session_title": lambda s: getattr(s, "session_title", None),
    "provider_name": lambda s: s.provider_name,
    "model": lambda s: s.model,
    "thinking_level": _thinking_level,
    "available_thinking_levels": lambda s: _optional_tuple(s, "available_thinking_levels"),
    "default_thinking_level": lambda s: getattr(s, "default_thinking_level", None),
    "available_models": lambda s: tuple(s.available_models),
    "available_providers": lambda s: tuple(s.available_providers),
    "available_model_choices": _model_choices,
    "scoped_model_choices": lambda s: tuple(getattr(s, "scoped_model_choices", ())),
    "has_stale_active_model": lambda s: bool(getattr(s, "has_stale_active_model", False)),
    "has_pending_selection": lambda s: bool(getattr(s, "has_pending_selection", False)),
    "is_running": lambda s: bool(getattr(s, "is_running", False)),
    "can_queue_messages": lambda s: _optional_bool(s, "can_queue_messages"),
    "queue": _queue,
    "tools": lambda s: tuple(s.tools),
    "extension_tool_sources": lambda s: getattr(s, "extension_tool_sources", None),
    "extension_names": lambda s: tuple(s.extension_names),
    "available_extensions": lambda s: tuple(getattr(s, "extension_choices", ())),
    "prompt_prefixes": lambda s: tuple(getattr(s, "prompt_prefixes", (TERMINAL_COMMAND_PREFIX,))),
    "skills": lambda s: tuple(s.skills),
    "prompt_templates": lambda s: tuple(s.prompt_templates),
    "context_files": lambda s: tuple(s.context_files),
    "system_prompt_files": lambda s: tuple(s.system_prompt_files),
    "cli_append_system_prompt_paths": lambda s: tuple(
        getattr(s, "cli_append_system_prompt_paths", ())
    ),
    "context_token_estimate": lambda s: s.context_token_estimate,
    "has_provider_context_usage": lambda s: s.has_provider_context_usage,
    "auto_compact_token_threshold": lambda s: s.auto_compact_token_threshold,
    "auto_compaction_enabled": lambda s: bool(getattr(s, "auto_compaction_enabled", True)),
    "cache_keepalive_enabled": lambda s: bool(getattr(s, "cache_keepalive_enabled", False)),
    "timed_compaction_enabled": lambda s: bool(getattr(s, "timed_compaction_enabled", False)),
    "changed_settings": lambda s: tuple(getattr(s, "changed_settings", ())),
    "context_window_tokens": lambda s: s.context_window_tokens,
    "declared_context_window_tokens": lambda s: getattr(s, "declared_context_window_tokens", None),
    "reasoning_guard_enabled": lambda s: bool(
        getattr(getattr(s, "reasoning_guard", None), "enabled", False)
    ),
    "reasoning_budget_chars": lambda s: getattr(s, "reasoning_budget_chars", None),
    "queued_message_count": lambda s: int(getattr(s, "queued_message_count", 0)),
    "session_file": _session_file,
    "active_leaf_id": lambda s: getattr(getattr(s, "state", None), "active_leaf_id", None),
    "model_info": model_info,
    "session_stats": lambda s: s.session_stats,
    "command_registry": lambda s: getattr(s, "command_registry", None),
    "resource_diagnostics": lambda s: tuple(getattr(s, "resource_diagnostics", ())),
    "project_trust_resolution": lambda s: getattr(s, "project_trust_resolution", None),
    "last_diagnostic_log_path": lambda s: _path_or_none(s, "last_diagnostic_log_path"),
    "capabilities": _capabilities,
    "saves_provider_settings": lambda s: bool(getattr(s, "saves_provider_settings", True)),
}
assert set(_READERS) == set(SNAPSHOT_FIELDS)


async def _settled(value: Any) -> Any:
    """Return `value`, awaited if the session's method was a coroutine."""
    return await value if isawaitable(value) else value


class _FrontendUi(NullUiBridge):
    """The extension runtime's UI bridge over a `Frontend`.

    It passes on the calls that are data. Widgets, the sidebar and key
    interceptors stay what they are without a UI: such a frontend may be in
    another process, where the runtime's extension code cannot mount anything.
    """

    def __init__(self, frontend: Frontend) -> None:
        self._frontend = frontend

    @property
    def has_ui(self) -> bool:
        return True

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        self._frontend.notify(message, level)

    async def select(
        self, title: str, options: Sequence[str], *, timeout: float | None = None
    ) -> str | None:
        return await self._frontend.select(title, options, timeout=timeout)

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        return await self._frontend.confirm(
            title, message, timeout=timeout, **confirm_options(confirm_label, destructive)
        )

    async def input(
        self, title: str, placeholder: str = "", *, timeout: float | None = None
    ) -> str | None:
        return await self._frontend.input(title, placeholder, timeout=timeout)

    async def editor(
        self, title: str, prefill: str = "", *, timeout: float | None = None
    ) -> str | None:
        return await self._frontend.editor(title, prefill, timeout=timeout)

    def set_status(self, key: str, text: str | None) -> None:
        self._frontend.set_status(key, text)

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        self._frontend.set_widget(key, lines, placement=placement)

    def set_title(self, title: str) -> None:
        self._frontend.set_title(title)

    def set_editor_text(self, text: str) -> None:
        self._frontend.set_editor_text(text)


@dataclass(eq=False)
class _Attached:
    """A sink that attached, and the last snapshot it was sent."""

    sink: Sink[SessionEvent]
    sent: SessionSnapshot


class LocalSessionClient:
    """Forward a frontend's calls to a session it shares a process with."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._attached: list[_Attached] = []
        self._name_publisher: asyncio.Task[None] | None = None
        self._stop_idle_listener: Callable[[], None] | None = None

    async def _after_idle_compaction(self) -> None:
        await self.publish(transcript=True)

    @property
    def session(self) -> Any:
        """The session itself, for the code that built it and for tests."""
        return self._session

    # -- state ---------------------------------------------------------------

    def look(self, name: str) -> object:
        """Read one field of the session as it is now."""
        if name == "messages":
            return tuple(self._session.messages)
        if name == "sessions":
            return list_sessions(self._session, "all")
        return _READERS[name](self._session)

    def snapshot(self) -> SessionSnapshot:
        """Read the whole state of the session as it is now."""
        values = {name: reader(self._session) for name, reader in _READERS.items()}
        return SessionSnapshot(**cast(dict[str, Any], values))

    def open_state(self) -> SessionState:
        """Return a state that reads the session directly.

        Only a client in the session's process can offer this. The state it
        returns is always current, where one fed by events is as current as
        the last event; a frontend reads both the same way.
        """
        return SessionState(look=self.look)

    async def attach(self, events: Sink[SessionEvent]) -> SessionAttachment:
        snapshot = self.snapshot()
        self._attached.append(_Attached(events, snapshot))
        # A timed compaction replaces the transcript while no run is going on.
        # Listened for from the first attach: a client made only to read
        # something is never closed.
        listen = getattr(self._session, "add_idle_compaction_listener", None)
        if self._stop_idle_listener is None and callable(listen):
            self._stop_idle_listener = listen(self._after_idle_compaction)
        return SessionAttachment(snapshot=snapshot, messages=tuple(self._session.messages))

    async def detach(self, events: Sink[SessionEvent]) -> None:
        attached = next((each for each in self._attached if each.sink is events), None)
        if attached is None:
            return
        self._attached.remove(attached)
        await events.end()

    async def _put(self, attached: _Attached, event: SessionEvent) -> None:
        try:
            await attached.sink.put(event)
        except Exception as error:  # noqa: BLE001 - one receiver must not stop the rest
            # A sink detached while its put was awaited was ended there.
            if attached in self._attached:
                self._attached.remove(attached)
                with suppress(Exception):
                    await attached.sink.end(f"{type(error).__name__}: {error}")

    async def publish(self, *, transcript: bool = False) -> None:
        """Send the session's state to the attached sinks if it has changed.

        With `transcript`, send the conversation as well: the caller knows it
        was replaced.
        """
        if not self._attached:
            return
        snapshot = self.snapshot()
        messages = tuple(self._session.messages) if transcript else None
        # Each sink has its own last snapshot: one that attached later does
        # not hide from the others a change they were not sent.
        for attached in tuple(self._attached):
            if attached not in self._attached:
                continue  # detached while an earlier sink was sent to
            if snapshot != attached.sent:
                attached.sent = snapshot
                await self._put(attached, SessionStateChanged(snapshot))
            if messages is not None and attached in self._attached:
                await self._put(attached, TranscriptReplaced(messages))

    @property
    def workspace(self) -> Workspace | None:
        return cast("Workspace | None", getattr(self._session, "workspace", None))

    @property
    def frontend_host(self) -> FrontendHost | None:
        return cast("FrontendHost | None", getattr(self._session, "extension_runtime", None))

    async def attach_frontend(self, frontend: Frontend | None) -> None:
        runtime = getattr(self._session, "extension_runtime", None)
        if runtime is not None:
            runtime.set_ui_bridge(NullUiBridge() if frontend is None else _FrontendUi(frontend))

    # -- running -------------------------------------------------------------

    async def emit_pending_session_start(self) -> None:
        await self._session.emit_pending_session_start()
        await self.publish()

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
        # Only what the caller set is passed on, so a session whose `prompt`
        # takes less is still called the way it always was.
        options: dict[str, Any] = {}
        if source != "interactive":
            options["source"] = source
        if custom_type is not None:
            options["custom_type"] = custom_type
        if details is not None:
            options["details"] = details
        if streaming_behavior is not None:
            options["streaming_behavior"] = streaming_behavior
        if prepared:
            options["prepared"] = True
        stream: Any = None
        error: str | None = None
        try:
            stream = self._session.prompt(content, **options)
            async for event in stream:
                await self.publish()
                await events.put(event)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                await _close_stream(stream)
            finally:
                # Before the run's sink is ended, so a frontend that acts on
                # the end sees the session idle. A run that was stopped may
                # have put turns back, or taken a compaction halfway: a
                # frontend that counted events to follow the conversation is
                # told what it holds now.
                try:
                    if self._attached:
                        with suppress(Exception):
                            await asyncio.shield(self.publish(transcript=True))
                finally:
                    with suppress(Exception):
                        await events.end(error)
                    self._publish_session_name_when_ready()

    def _publish_session_name_when_ready(self) -> None:
        """Send the state again once the name asked for after a run arrives.

        A new session is named after its first run, in the background, so the
        name lands when nothing else would publish it.
        """
        wait = getattr(self._session, "wait_for_session_name", None)
        if not callable(wait) or (
            self._name_publisher is not None and not self._name_publisher.done()
        ):
            return

        async def publish_when_named() -> None:
            try:
                await wait()
                await self.publish()
            except Exception:  # noqa: BLE001 - nothing awaits this task
                _logger.exception("Could not publish the session name")

        self._name_publisher = asyncio.create_task(
            publish_when_named(), name="tau-publish-session-name"
        )

    async def queue_prompt(
        self,
        content: str,
        *,
        streaming_behavior: StreamingBehavior,
        source: PromptSource = "interactive",
        prepared: bool = False,
    ) -> QueuePromptResult:
        options: dict[str, Any] = {"streaming_behavior": streaming_behavior}
        if source != "interactive":
            options["source"] = source
        if prepared:
            options["prepared"] = True
        result = await self._session.queue_prompt(content, **options)
        await self.publish()
        return cast(QueuePromptResult, result)

    async def queue_follow_up_message(
        self,
        content: str,
        *,
        custom_type: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> None:
        await _settled(
            self._session.queue_follow_up_message(content, custom_type=custom_type, details=details)
        )
        await self.publish()

    async def pop_latest_follow_up_message(self) -> str | None:
        return await self._pop("pop_latest_follow_up_message")

    async def pop_latest_steering_message(self) -> str | None:
        return await self._pop("pop_latest_steering_message")

    async def _pop(self, name: str) -> str | None:
        pop = getattr(self._session, name, None)
        if not callable(pop):
            return None
        message = await _settled(pop())
        await self.publish()
        return message if isinstance(message, str) else None

    def cancel(self) -> None:
        cancel = getattr(self._session, "cancel", None)
        if callable(cancel):
            cancel()

    def abandon_settle_hooks(self) -> None:
        abandon = getattr(self._session, "abandon_settle_hooks", None)
        if callable(abandon):
            abandon()

    async def will_auto_retry(self, message: AssistantMessage) -> bool:
        will_auto_retry = getattr(self._session, "will_auto_retry", None)
        return bool(callable(will_auto_retry) and will_auto_retry(message))

    async def run_terminal_command(
        self, command: str, *, add_to_context: bool
    ) -> TerminalCommandResult:
        result = await self._session.run_terminal_command(command, add_to_context=add_to_context)
        await self.publish()
        return cast(TerminalCommandResult, result)

    async def run_prompt_prefix(
        self, prefix: str, text: str, *, private: bool
    ) -> PromptPrefixResult:
        result = await self._session.run_prompt_prefix(prefix, text, private=private)
        await self.publish()
        return cast(PromptPrefixResult, result)

    async def complete_prompt_prefix(
        self, prefix: str, text: str, cursor: int
    ) -> PromptCompletion | None:
        # A read: nothing changed, so there is nothing to publish.
        answer = await self._session.complete_prompt_prefix(prefix, text, cursor)
        return cast("PromptCompletion | None", answer)

    # -- commands and resources ----------------------------------------------

    async def handle_command(self, text: str) -> CommandResult:
        result = await resolve_command_message(self._session.handle_command(text))
        await self.publish()
        return result

    async def reload(self) -> CodingReloadSummary:
        try:
            return cast(CodingReloadSummary, await _settled(self._session.reload()))
        finally:
            await self.publish()

    async def read_resource_file(self, path: str) -> bytes:
        workspace, located = self._locate_resource_file(path)
        if workspace is not None:
            return (await workspace.read_file(located)).data
        return await asyncio.to_thread(Path(located).read_bytes)

    async def save_resource_file(self, path: str, data: bytes, *, expected: bytes) -> None:
        workspace, located = self._locate_resource_file(path)
        if workspace is not None:
            await workspace.replace_file(located, data, expected=expected)
        else:
            # The lock the editing tools take: a save does not land between
            # another edit's read of the file and its write.
            async with file_lock(Path(located)):
                await asyncio.to_thread(replace_host_file, Path(located), data, expected)

    def _locate_resource_file(self, path: str) -> tuple[Workspace | None, str]:
        """Return the workspace that holds a resource's file, or `None` for the host's.

        Only a file the session loaded as a resource is found. The frontend
        names it by the resource's path, or by that path made absolute the way
        the sidebar shows it.
        """
        session = self._session
        cwd = Path(session.cwd)
        resources = (
            *getattr(session, "skills", ()),
            *getattr(session, "prompt_templates", ()),
            *getattr(session, "context_files", ()),
        )
        for resource in resources:
            named = Path(resource.path).expanduser()
            absolute = str(named if named.is_absolute() else cwd / named)
            if path not in (str(resource.path), absolute):
                continue
            if getattr(resource, "origin", "host") == "workspace":
                workspace = self.workspace
                if workspace is not None:
                    return workspace, str(resource.path)
            return None, absolute
        # Files given on the command line, which are always the host's.
        for given in getattr(session, "cli_append_system_prompt_paths", ()):
            named = Path(given).expanduser()
            absolute = str(named if named.is_absolute() else cwd / named)
            if path in (str(given), absolute):
                return None, absolute
        raise PermissionError(f"Not a resource of this session: {path}")

    async def read_theme_files(self) -> tuple[ThemeFile, ...]:
        session = self._session
        read = getattr(session, "read_theme_files", None)
        if callable(read):
            return cast("tuple[ThemeFile, ...]", await read())
        # A session that does not read them itself: the directories it names,
        # or the ones its directory and its trust decision give, on the host.
        directories = getattr(session, "theme_dirs", None)
        if directories is None:
            trust = getattr(session, "project_trust_resolution", None)
            cwd = getattr(session, "cwd", None)
            directories = TauResourcePaths(
                cwd=None if cwd is None else Path(cwd),
                project_resources_enabled=trust is None or trust.trusted,
            ).themes_dirs
        host = HostReader()
        return await read_theme_files([ResourceDir(host, directory) for directory in directories])

    async def probe_model_window(self, model: str | None = None) -> str:
        try:
            return cast(str, await self._session.probe_model_window(model))
        finally:
            await self.publish()

    async def compact(self, instructions: str | None = None) -> str:
        try:
            return cast(str, await self._session.compact(instructions))
        finally:
            await self.publish(transcript=True)

    async def compact_detailed(self, instructions: str | None = None) -> ManualCompactionResult:
        try:
            return cast(ManualCompactionResult, await self._session.compact_detailed(instructions))
        finally:
            await self.publish(transcript=True)

    async def set_auto_compaction_enabled(self, enabled: bool) -> None:
        self._session.set_auto_compaction_enabled(enabled)
        await self.publish()

    async def set_auto_compact_token_threshold(self, threshold: int) -> None:
        self._session.set_auto_compact_token_threshold(threshold)
        await self.publish()

    async def set_reasoning_guard(self, setting: ReasoningGuardSetting) -> None:
        self._session.set_reasoning_guard(setting)
        await self.publish()

    async def set_cache_keepalive(self, enabled: bool) -> None:
        self._session.set_cache_keepalive(enabled)
        await self.publish()

    async def set_timed_compaction(self, enabled: bool) -> None:
        self._session.set_timed_compaction(enabled)
        await self.publish()

    async def clear_setting(self, setting: SessionSetting) -> None:
        self._session.clear_setting(setting)
        await self.publish()

    async def export(
        self,
        destination: Path | None = None,
        *,
        format: str | None = None,
    ) -> Path:
        return cast(Path, await self._session.export(destination, format=format))

    async def set_session_name(self, name: str) -> str:
        result = await self._session.set_session_name(name)
        await self.publish()
        return cast(str, result)

    # -- model ---------------------------------------------------------------

    async def select_model(self, choice: ModelChoice, *, commit: bool = False) -> None:
        session = self._session
        forms: tuple[str, ...] = (
            "preview_model_choice",
            "select_provider_model",
            "set_model_choice",
        )
        if commit:
            forms = ("set_model_choice", "select_provider_model")
        select = next(
            (form for name in forms if (form := getattr(session, name, None)) is not None), None
        )
        try:
            if select is not None:
                await _settled(select(choice))
            else:
                if choice.provider_name != session.provider_name:
                    session.set_provider(choice.provider_name)
                session.set_model(choice.model)
        finally:
            await self.publish()

    async def describe_models(self, choices: Sequence[ModelChoice]) -> tuple[ModelInfo, ...]:
        describe = getattr(self._session, "describe_model_settings", None)
        if not callable(describe):
            return tuple(model_info(self._session, choice) for choice in choices)
        return tuple(
            model_info(self._session, choice, settings)
            for choice, settings in zip(choices, describe(choices), strict=True)
        )

    async def set_provider(self, provider_name: str, *, persist_default: bool = True) -> None:
        try:
            if persist_default:
                self._session.set_provider(provider_name)
                return
            try:
                self._session.set_provider(provider_name, persist_default=False)
            except TypeError:
                # A session that has no say in what is persisted.
                self._session.set_provider(provider_name)
        finally:
            await self.publish()

    async def reload_provider_settings(self) -> None:
        self._session.reload_provider_settings()
        await self.publish()

    def _home(self) -> TauPaths:
        """The home the session keeps its logins in: `TAU_HOME`'s if it names none."""
        resource_paths = getattr(self._session, "resource_paths", None)
        if isinstance(resource_paths, TauResourcePaths):
            return resource_paths.home_paths
        return TauPaths()

    async def stored_credential_names(self) -> tuple[str, ...]:
        return provider_login.stored_credential_names(self._home())

    def _refuse_login_unless_saving(self) -> None:
        """Refuse a login, having written nothing, in a session that saves no settings.

        A login is a credential and the provider's entry in `providers.json`,
        which such a session must leave as it is; keeping the credential alone
        would be half a login, kept where every session of the home sees it.
        """
        if not getattr(self._session, "saves_provider_settings", True):
            raise ProviderConfigError(
                "This session does not save provider settings; log in from a session that does"
            )

    async def save_api_key_login(self, provider_name: str, api_key: str) -> None:
        self._refuse_login_unless_saving()
        provider_login.save_api_key_login(provider_name, api_key, paths=self._home())
        await self.reload_provider_settings()

    async def save_oauth_login(self, provider_name: str, credential: OAuthCredential) -> None:
        self._refuse_login_unless_saving()
        provider_login.save_oauth_login(provider_name, credential, paths=self._home())
        await self.reload_provider_settings()

    async def save_custom_provider(self, login: CustomProviderLogin) -> None:
        self._refuse_login_unless_saving()
        provider_login.save_custom_provider(login, paths=self._home())
        await self.reload_provider_settings()

    async def forget_login(self, provider_name: str) -> LogoutResult:
        if not provider_login.forget_login(provider_name, paths=self._home()):
            return LogoutResult(removed=False)
        # The credential is gone whatever the reload does: say so, and what
        # failed, rather than report a logout that did not happen.
        reload_error: str | None = None
        try:
            self._session.reload_provider_settings()
        except Exception as exc:  # noqa: BLE001 - reported with the logout
            reload_error = str(exc) or type(exc).__name__
        await self.publish()
        return LogoutResult(removed=True, reload_error=reload_error)

    async def list_providers(self) -> tuple[ProviderInfo, ...]:
        return provider_admin.list_providers(self._home())

    async def save_provider_edit(self, edit: ProviderEdit) -> None:
        self._refuse_provider_write()
        provider_admin.save_provider_edit(edit, paths=self._home())
        await self.reload_provider_settings()

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        return await provider_admin.probe_provider_models(provider_name, paths=self._home())

    async def add_provider_models(self, provider_name: str, served: Sequence[ServedModel]) -> None:
        self._refuse_provider_write()
        provider_admin.add_provider_models(provider_name, served, paths=self._home())
        await self.reload_provider_settings()

    def _refuse_provider_write(self) -> None:
        """Refuse a provider edit, having written nothing, where a login is
        refused, and during a run, whose provider the reload would change."""
        self._refuse_login_unless_saving()
        if getattr(self._session, "is_running", False):
            raise ProviderConfigError("Providers can be changed only between runs.")

    async def refresh_model_catalogs(self) -> None:
        refresh = getattr(self._session, "refresh_model_catalogs", None)
        if not callable(refresh):
            return
        try:
            await refresh()
        finally:
            await self.publish()

    async def toggle_scoped_model(self, choice: ModelChoice) -> tuple[ModelChoice, ...]:
        try:
            return tuple(self._session.toggle_scoped_model(choice))
        finally:
            await self.publish()

    async def set_thinking_default(self, choice: ModelChoice, level: str | None) -> None:
        save = getattr(self._session, "set_thinking_default", None)
        if save is None:
            raise NotImplementedError("This session cannot save thinking defaults")
        try:
            save(choice, level)
        finally:
            await self.publish()

    async def cycle_scoped_model(self, *, reverse: bool = False) -> None:
        await self._call_form("cycle_scoped_model", reverse=reverse)

    async def set_thinking_level(self, level: str, *, commit: bool = False) -> None:
        await self._call_form("set_thinking_level", level, commit=commit)

    async def cycle_thinking_level(self, *, commit: bool = False) -> None:
        await self._call_form("cycle_thinking_level", commit=commit)

    async def _call_form(
        self, call: str, *arguments: Any, commit: bool = False, **options: Any
    ) -> None:
        """Make `call` through the first form of it that the session has.

        The forms are listed with the one that holds the change back first;
        with `commit` they are tried from the other end.
        """
        forms = _SESSION_CALL_FORMS[call]
        if commit:
            forms = forms[::-1]
        try:
            for form in forms:
                method = getattr(self._session, form, None)
                if method is not None:
                    await _settled(method(*arguments, **options))
                    return
            raise AttributeError(f"The session has none of: {', '.join(forms)}")
        finally:
            await self.publish()

    # -- sessions ------------------------------------------------------------

    async def new_session(self) -> str:
        try:
            return cast(str, await self._session.new_session())
        finally:
            await self.publish(transcript=True)

    async def resume(self, session_id: str) -> str:
        try:
            return cast(str, await self._session.resume(session_id))
        finally:
            await self.publish(transcript=True)

    async def find_session(self, reference: str) -> str:
        return await asyncio.to_thread(_find_session, self._session, reference)

    async def tree_choices(self) -> tuple[SessionTreeChoice, ...]:
        return tuple(await _settled(self._session.tree_choices()))

    async def session_entries(self) -> tuple[SessionEntry, ...]:
        return tuple(await self._session.session_entries())

    async def set_label(self, target_id: str, label: str | None) -> float:
        entry = await _settled(self._session.set_label(target_id, label))
        await self.publish()
        return float(entry.timestamp)

    async def branch_to_entry(
        self,
        entry_id: str,
        *,
        summarize: bool = False,
        custom_instructions: str | None = None,
        replace_instructions: bool = False,
    ) -> SessionTreeBranchResult:
        options: dict[str, Any] = {
            "summarize": summarize,
            "custom_instructions": custom_instructions,
        }
        if replace_instructions:
            options["replace_instructions"] = True
        try:
            result = await _settled(self._session.branch_to_entry(entry_id, **options))
            return cast(SessionTreeBranchResult, result)
        finally:
            await self.publish(transcript=True)

    async def list_sessions(
        self,
        scope: SessionScope = "all",
    ) -> tuple[CodingSessionRecord, ...]:
        return await asyncio.to_thread(list_sessions, self._session, scope)

    async def archive_session(self, session_id: str) -> bool:
        return await self._manager_call("archive_session", session_id)

    async def unarchive_session(self, session_id: str) -> bool:
        return await self._manager_call("unarchive_session", session_id)

    async def archive_project(self, cwd: Path) -> bool:
        return await self._manager_call("archive_project", cwd)

    async def unarchive_project(self, cwd: Path) -> bool:
        return await self._manager_call("unarchive_project", cwd)

    async def _manager_call(self, name: str, argument: object) -> bool:
        method = getattr(self._session.session_manager, name)
        return bool(await asyncio.to_thread(method, argument))

    async def aclose(self) -> None:
        if self._stop_idle_listener is not None:
            self._stop_idle_listener()
            self._stop_idle_listener = None
        if self._name_publisher is not None:
            self._name_publisher.cancel()
            await asyncio.wait({self._name_publisher})
        for attached in tuple(self._attached):
            await self.detach(attached.sink)
        aclose = getattr(self._session, "aclose", None)
        if callable(aclose):
            await aclose()


async def _close_stream(stream: Any) -> None:
    """Finish the session's side of a run whose events were not read to the end.

    A run that stops early, because a `put` raised or the task was cancelled,
    leaves the session's run suspended. The session would then finish it only
    when the stream is garbage collected: at some later time, in another task,
    possibly under the next run. Closing the stream here keeps that work
    inside the run that owns the session.
    """
    aclose = getattr(stream, "aclose", None)
    if aclose is None:
        return
    # The run is over either way; what the session could not save or tell its
    # hooks, it has logged itself.
    with suppress(Exception):
        await aclose()


def list_sessions(session: Any, scope: SessionScope) -> tuple[CodingSessionRecord, ...]:
    """Read the session index. Runs in a thread: the index is a file."""
    manager = getattr(session, "session_manager", None)
    if manager is None:
        return ()
    if scope == "archived":
        list_archived = getattr(manager, "list_archived_sessions", None)
        return tuple(list_archived()) if callable(list_archived) else ()
    local_cwd = Path(session.cwd).resolve()
    if scope == "local":
        try:
            records = manager.list_sessions(session.cwd)
        except TypeError:
            records = manager.list_sessions()
        return tuple(record for record in records if Path(record.cwd).resolve() == local_cwd)
    try:
        records = list(manager.list_sessions())
    except TypeError:
        # Older managers only accept an explicit cwd argument.
        records = list(manager.list_sessions(session.cwd))
    local = [record for record in records if Path(record.cwd).resolve() == local_cwd]
    other = [record for record in records if Path(record.cwd).resolve() != local_cwd]
    return tuple(local) + tuple(other)


def _find_session(session: Any, reference: str) -> str:
    manager = getattr(session, "session_manager", None)
    if manager is None:
        raise ValueError("Session manager is not available")
    direct = manager.get_session(reference)
    if direct is not None:
        return cast(str, direct.id)
    candidate = Path(reference).expanduser().resolve(strict=False)
    for record in manager.list_sessions():
        if record.path.resolve(strict=False) == candidate:
            return cast(str, record.id)
    raise ValueError(f"Unknown session: {reference}")


def local_session_client(session_or_client: Any) -> Any:
    """Return `session_or_client` as a client: itself, or a local one over it."""
    if _has(session_or_client, "attach") and _has(session_or_client, "handle_command"):
        return session_or_client
    return LocalSessionClient(session_or_client)


__all__ = ["LocalSessionClient", "local_session_client"]

if TYPE_CHECKING:
    # The interface is structural; this is where a drift from it is reported.
    _CLIENT: SessionClient = LocalSessionClient(None)
