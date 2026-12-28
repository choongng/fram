"""A frontend's own copy of its session's state.

A frontend reads the session all the time: the model's name on every redraw,
whether a turn is running on every keypress. It cannot ask a session in
another process each time, so it keeps what it was last told and reads that.
`SessionState` is that copy. `apply` takes the events a `SessionClient` sends,
and everything else is a plain attribute read that never waits.

A client in the session's own process can do better than events, and
`LocalSessionClient.open_state` does: it gives the state a `look` to read each
field from the session at the moment it is asked for. Nothing that reads the
state can tell the two apart, except that the looked-at one is never stale.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, cast

from tau_agent.messages import AgentMessage
from tau_agent.tools import AgentTool
from tau_coding.commands import CommandRegistry
from tau_coding.events import QueueUpdateEvent
from tau_coding.prompt_templates import PromptTemplate
from tau_coding.session_client import (
    ModelInfo,
    SessionAttachment,
    SessionEvent,
    SessionLook,
    SessionSnapshot,
    SessionStateChanged,
    TranscriptReplaced,
)
from tau_coding.session_manager import CodingSessionRecord
from tau_coding.session_stats import SessionStats
from tau_coding.session_types import ExtensionChoice, ModelChoice, PromptPrefix, SessionSetting
from tau_coding.skills import Skill
from tau_coding.system_prompt import ProjectContextFile

if TYPE_CHECKING:
    from tau_coding.project_trust import ProjectTrustResolution
    from tau_coding.resources import ResourceDiagnostic


class SessionState:
    """What a frontend knows of its session, read without waiting."""

    def __init__(
        self,
        attachment: SessionAttachment | None = None,
        *,
        look: SessionLook | None = None,
    ) -> None:
        if attachment is None and look is None:
            raise ValueError("A session state needs an attachment to start from or a look")
        self._look = look
        self._values: dict[str, object] = {}
        if attachment is not None:
            self._take(attachment.snapshot)
            self._values["messages"] = attachment.messages

    def apply(self, event: SessionEvent) -> None:
        """Take in an event the client sent."""
        if isinstance(event, SessionStateChanged):
            self._take(event.snapshot)
        elif isinstance(event, TranscriptReplaced):
            self._values["messages"] = event.messages

    def can(self, call: str) -> bool:
        """Return whether the session answers the optional call `call`."""
        return call in self.capabilities

    def _take(self, snapshot: SessionSnapshot) -> None:
        for field in fields(snapshot):
            self._values[field.name] = getattr(snapshot, field.name)

    def _read(self, name: str) -> object:
        if self._look is not None:
            self._values[name] = self._look(name)
        return self._values[name]

    @property
    def messages(self) -> tuple[AgentMessage, ...]:
        """The conversation as of the last time it was replaced or looked at."""
        return cast("tuple[AgentMessage, ...]", self._read("messages"))

    @property
    def sessions(self) -> tuple[CodingSessionRecord, ...]:
        """The sessions that can be resumed, the session's own directory first.

        Not part of a snapshot: the index is a file, and reading it for every
        event would cost more than everything else a snapshot holds. A state
        with a look reads it when asked; one without has the listing it was
        last given by `note_sessions`.
        """
        if self._look is not None:
            self._values["sessions"] = self._look("sessions")
        return cast("tuple[CodingSessionRecord, ...]", self._values.get("sessions", ()))

    def note_sessions(self, records: tuple[CodingSessionRecord, ...]) -> None:
        """Keep the answer to `SessionClient.list_sessions("all")`."""
        self._values["sessions"] = records

    @property
    def cwd(self) -> Path:
        return cast("Path", self._read("cwd"))

    @property
    def session_id(self) -> str | None:
        return cast("str | None", self._read("session_id"))

    @property
    def session_title(self) -> str | None:
        return cast("str | None", self._read("session_title"))

    @property
    def provider_name(self) -> str:
        return cast("str", self._read("provider_name"))

    @property
    def model(self) -> str:
        return cast("str", self._read("model"))

    @property
    def thinking_level(self) -> str | None:
        return cast("str | None", self._read("thinking_level"))

    @property
    def available_thinking_levels(self) -> tuple[str, ...] | None:
        return cast("tuple[str, ...] | None", self._read("available_thinking_levels"))

    @property
    def available_models(self) -> tuple[str, ...]:
        return cast("tuple[str, ...]", self._read("available_models"))

    @property
    def available_providers(self) -> tuple[str, ...]:
        return cast("tuple[str, ...]", self._read("available_providers"))

    @property
    def available_model_choices(self) -> tuple[ModelChoice, ...]:
        return cast("tuple[ModelChoice, ...]", self._read("available_model_choices"))

    @property
    def scoped_model_choices(self) -> tuple[ModelChoice, ...]:
        return cast("tuple[ModelChoice, ...]", self._read("scoped_model_choices"))

    @property
    def has_stale_active_model(self) -> bool:
        return cast("bool", self._read("has_stale_active_model"))

    @property
    def has_pending_selection(self) -> bool:
        return cast("bool", self._read("has_pending_selection"))

    @property
    def is_running(self) -> bool:
        return cast("bool", self._read("is_running"))

    @property
    def can_queue_messages(self) -> bool | None:
        return cast("bool | None", self._read("can_queue_messages"))

    @property
    def queue(self) -> QueueUpdateEvent | None:
        return cast("QueueUpdateEvent | None", self._read("queue"))

    @property
    def tools(self) -> tuple[AgentTool, ...]:
        return cast("tuple[AgentTool, ...]", self._read("tools"))

    @property
    def extension_tool_sources(self) -> Mapping[str, str] | None:
        return cast("Mapping[str, str] | None", self._read("extension_tool_sources"))

    @property
    def extension_names(self) -> tuple[str, ...]:
        return cast("tuple[str, ...]", self._read("extension_names"))

    @property
    def available_extensions(self) -> tuple[ExtensionChoice, ...]:
        return cast("tuple[ExtensionChoice, ...]", self._read("available_extensions"))

    @property
    def prompt_prefixes(self) -> tuple[PromptPrefix, ...]:
        return cast("tuple[PromptPrefix, ...]", self._read("prompt_prefixes"))

    @property
    def skills(self) -> tuple[Skill, ...]:
        return cast("tuple[Skill, ...]", self._read("skills"))

    @property
    def prompt_templates(self) -> tuple[PromptTemplate, ...]:
        return cast("tuple[PromptTemplate, ...]", self._read("prompt_templates"))

    @property
    def context_files(self) -> tuple[ProjectContextFile, ...]:
        return cast("tuple[ProjectContextFile, ...]", self._read("context_files"))

    @property
    def system_prompt_files(self) -> tuple[Path, ...]:
        return cast("tuple[Path, ...]", self._read("system_prompt_files"))

    @property
    def cli_append_system_prompt_paths(self) -> tuple[Path, ...]:
        return cast("tuple[Path, ...]", self._read("cli_append_system_prompt_paths"))

    @property
    def context_token_estimate(self) -> int:
        return cast("int", self._read("context_token_estimate"))

    @property
    def has_provider_context_usage(self) -> bool:
        return cast("bool", self._read("has_provider_context_usage"))

    @property
    def auto_compact_token_threshold(self) -> int | None:
        return cast("int | None", self._read("auto_compact_token_threshold"))

    @property
    def saves_provider_settings(self) -> bool:
        """Whether the session writes its `providers.json`, and so takes a login."""
        return cast("bool", self._read("saves_provider_settings"))

    @property
    def auto_compaction_enabled(self) -> bool:
        return cast("bool", self._read("auto_compaction_enabled"))

    @property
    def cache_keepalive_enabled(self) -> bool:
        return cast("bool", self._read("cache_keepalive_enabled"))

    @property
    def timed_compaction_enabled(self) -> bool:
        return cast("bool", self._read("timed_compaction_enabled"))

    @property
    def changed_settings(self) -> tuple[SessionSetting, ...]:
        """The settings changed since the session started."""
        return cast("tuple[SessionSetting, ...]", self._read("changed_settings"))

    @property
    def default_thinking_level(self) -> str | None:
        """The level clearing the thinking level returns to."""
        return cast("str | None", self._read("default_thinking_level"))

    @property
    def context_window_tokens(self) -> int:
        return cast("int", self._read("context_window_tokens"))

    @property
    def declared_context_window_tokens(self) -> int | None:
        return cast("int | None", self._read("declared_context_window_tokens"))

    @property
    def reasoning_guard_enabled(self) -> bool:
        return cast("bool", self._read("reasoning_guard_enabled"))

    @property
    def reasoning_budget_chars(self) -> int | None:
        return cast("int | None", self._read("reasoning_budget_chars"))

    @property
    def queued_message_count(self) -> int:
        return cast("int", self._read("queued_message_count"))

    @property
    def session_file(self) -> Path | None:
        return cast("Path | None", self._read("session_file"))

    @property
    def active_leaf_id(self) -> str | None:
        return cast("str | None", self._read("active_leaf_id"))

    @property
    def model_info(self) -> ModelInfo | None:
        return cast("ModelInfo | None", self._read("model_info"))

    @property
    def session_stats(self) -> SessionStats:
        return cast("SessionStats", self._read("session_stats"))

    @property
    def command_registry(self) -> CommandRegistry | None:
        return cast("CommandRegistry | None", self._read("command_registry"))

    @property
    def resource_diagnostics(self) -> tuple[ResourceDiagnostic, ...]:
        return cast("tuple[ResourceDiagnostic, ...]", self._read("resource_diagnostics"))

    @property
    def project_trust_resolution(self) -> ProjectTrustResolution | None:
        return cast("ProjectTrustResolution | None", self._read("project_trust_resolution"))

    @property
    def last_diagnostic_log_path(self) -> Path | None:
        return cast("Path | None", self._read("last_diagnostic_log_path"))

    @property
    def capabilities(self) -> frozenset[str]:
        return cast("frozenset[str]", self._read("capabilities"))


class SessionStateFeed:
    """The sink a frontend attaches to keep its session's state.

    For a client that is not in the session's process, whose state cannot be
    read where it lives: `start(await client.attach(feed))` gives the state,
    and each event put here afterwards goes into it. Events that arrive
    before the attachment they follow are kept until it is known.
    """

    def __init__(self) -> None:
        self._state: SessionState | None = None
        self._early: list[SessionEvent] = []

    def start(self, attachment: SessionAttachment) -> SessionState:
        self._state = SessionState(attachment)
        for event in self._early:
            self._state.apply(event)
        self._early.clear()
        return self._state

    async def put(self, item: SessionEvent) -> None:
        if self._state is None:
            self._early.append(item)
        else:
            self._state.apply(item)

    async def end(self, error: str | None = None) -> None:
        del error
