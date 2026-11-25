"""Pi-compatible JSONL RPC frontend for a Tau coding session."""

from __future__ import annotations

import json
import logging
import math
import sys
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Literal, Protocol, cast
from uuid import uuid4

import anyio
from anyio.streams.memory import MemoryObjectSendStream
from pydantic import BaseModel

from tau_agent.events import MessageEndEvent, MessageStartEvent, MessageUpdateEvent
from tau_agent.messages import AssistantMessage, UserMessage
from tau_agent.session import JsonlSessionStorage
from tau_agent.session.entries import SessionEntry
from tau_agent.types import JSONValue
from tau_coding.commands import CommandRegistry
from tau_coding.context_window import parse_auto_compaction_threshold
from tau_coding.events import CodingSessionEvent, CompactionEndEvent, QueueUpdateEvent
from tau_coding.provider_config import (
    AnthropicProviderConfig,
    OpenAICompatibleProviderConfig,
    ProviderConfig,
    provider_thinking_levels,
)
from tau_coding.reasoning_guard import ReasoningGuardSetting, parse_reasoning_guard
from tau_coding.rpc_ui import RpcUiBridge
from tau_coding.session import (
    CodingSession,
    ManualCompactionResult,
    ModelChoice,
    QueuePromptResult,
    TerminalCommandResult,
)
from tau_coding.session_manager import SessionManager
from tau_coding.session_stats import SessionStats

_MAX_RECORD_BYTES = 16 * 1024 * 1024
# How many commands one client may have waiting to be carried out.
_MAX_QUEUED_COMMANDS = 64
_LOG = logging.getLogger(__name__)
# How many of the latest events the core keeps for a client that re-attaches.
DEFAULT_EVENT_RING_SIZE = 4096
# And how much those may hold together, in characters of encoded JSON. A run
# of large events (file contents, tool output) leaves the ring sooner, so that
# what a server keeps for clients that are away has a size, and not only a
# count.
MAX_EVENT_RING_CHARS = 64 * 1024 * 1024
# How long a run told to stop has to end of itself when the core closes. It
# ends at the next event its provider sends; one stalled between two events
# would never get there, so after this long its task is cancelled outright.
RUN_STOP_GRACE_SECONDS = 2.0

# What becomes of an extension dialog while no controller is there to answer.
DetachedDialogs = Literal["wait", "cancel"]


class ClientDropped(Exception):
    """Raised by a transport's `read_line` when it has dropped the client.

    The input ended because the server cut the client off (it did not read
    what it was sent), and not because the client closed it.
    """


class RpcSession(Protocol):
    """Public CodingSession surface consumed by RPC mode."""

    @property
    def model(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    @property
    def thinking_level(self) -> str: ...

    @property
    def available_thinking_levels(self) -> tuple[str, ...]: ...

    @property
    def available_model_choices(self) -> tuple[ModelChoice, ...]: ...

    def provider_config(self, provider_name: str) -> ProviderConfig | None: ...

    @property
    def messages(self) -> tuple[object, ...]: ...

    @property
    def session_id(self) -> str | None: ...

    @property
    def session_title(self) -> str | None: ...

    @property
    def session_manager(self) -> SessionManager | None: ...

    @property
    def storage(self) -> object: ...

    @property
    def auto_compact_token_threshold(self) -> int | None: ...

    @property
    def auto_compaction_enabled(self) -> bool: ...

    @property
    def context_window_tokens(self) -> int: ...

    @property
    def declared_context_window_tokens(self) -> int | None: ...

    @property
    def context_token_estimate(self) -> int: ...

    @property
    def queued_message_count(self) -> int: ...

    @property
    def session_stats(self) -> SessionStats: ...

    @property
    def command_registry(self) -> CommandRegistry: ...

    @property
    def state(self) -> object: ...

    def prompt(
        self,
        content: str,
        *,
        streaming_behavior: Literal["steer", "follow_up"] | None = None,
        prepared: bool = False,
    ) -> AsyncIterator[CodingSessionEvent]: ...

    async def queue_prompt(
        self,
        content: str,
        *,
        streaming_behavior: Literal["steer", "follow_up"],
    ) -> QueuePromptResult: ...

    def queue_update_event(self) -> QueueUpdateEvent: ...

    def cancel(self) -> None: ...

    def set_model_choice(self, choice: ModelChoice) -> None: ...

    async def cycle_thinking_level(self) -> str: ...

    async def set_thinking_level(self, level: str) -> str: ...

    def set_auto_compaction_enabled(self, enabled: bool) -> None: ...

    def set_auto_compact_token_threshold(self, threshold: int) -> None: ...

    @property
    def reasoning_guard(self) -> ReasoningGuardSetting: ...

    @property
    def reasoning_budget_chars(self) -> int | None: ...

    def set_reasoning_guard(self, setting: ReasoningGuardSetting) -> None: ...

    async def compact_detailed(self, instructions: str | None = None) -> ManualCompactionResult: ...

    async def new_session(self) -> str: ...

    async def resume(self, session_id: str) -> str: ...

    async def session_entries(self) -> tuple[SessionEntry, ...]: ...

    async def tree_choices(self) -> tuple[object, ...]: ...

    async def branch_to_entry(self, entry_id: str) -> object: ...

    async def export(
        self, destination: Path | None = None, *, format: str | None = None
    ) -> Path: ...

    async def run_terminal_command(
        self, command: str, *, add_to_context: bool
    ) -> TerminalCommandResult: ...

    async def set_session_name(self, name: str) -> str: ...

    async def emit_pending_session_start(self) -> None: ...

    async def aclose(self) -> None: ...


# What a client that is not the controller may send: the commands that read,
# `attach`, which says where the client stands, and `control`, which is how it
# becomes the controller.
OBSERVER_COMMANDS = frozenset(
    {
        "attach",
        "control",
        "get_state",
        "get_messages",
        "get_available_models",
        "get_available_thinking_levels",
        "get_session_stats",
        "get_fork_messages",
        "get_entries",
        "get_tree",
        "get_last_assistant_text",
        "get_commands",
    }
)


class RpcClient:
    """One connection, as the core sees it: where the records for it go."""

    def __init__(
        self,
        core: RpcCore,
        write_line: Callable[[str], None],
        *,
        client_id: str,
        numbered: bool,
    ) -> None:
        self._core = core
        self._write_line = write_line
        self._numbered = numbered
        self.id = client_id

    def send_event(self, line: str, seq: int) -> None:
        """Send one encoded event, which the core numbered `seq`."""
        self._write_line(_with_seq(line, seq) if self._numbered else line)

    @property
    def numbered(self) -> bool:
        """Whether this client asked for a `seq` on its records."""
        return self._numbered

    def send_line(self, line: str, *, seq: int | None = None) -> None:
        """Send one encoded record that is not an event: a response.

        It takes no number of its own. It carries the number of the last event
        sent before it, so the client knows where in the stream it stands, or
        `seq` when the events that follow it start from somewhere else.
        """
        if self._numbered:
            line = _with_seq(line, self._core.seq if seq is None else seq)
        self._write_line(line)

    def respond(
        self,
        request_id: object,
        command: str,
        data: object | None = None,
        *,
        include_data: bool = False,
        seq: int | None = None,
    ) -> None:
        """Answer a command that succeeded."""
        response: dict[str, object] = {
            "type": "response",
            "command": command,
            "success": True,
        }
        if request_id is not None:
            response["id"] = request_id
        if data is not None or include_data:
            response["data"] = data
        self.send_line(_encode(response), seq=seq)

    def fail(self, request_id: object, command: str, error: str) -> None:
        """Answer a command that failed, or a line that was not a command."""
        response: dict[str, object] = {
            "type": "response",
            "command": command,
            "success": False,
            "error": error,
        }
        if request_id is not None:
            response["id"] = request_id
        self.send_line(_encode(response))


class RpcCore:
    """The part of RPC that belongs to the session, whatever carries the lines.

    It dispatches commands, owns the tasks that run prompts and the messages
    held for a run of their own, and sends every event to every connected
    client. It reads and writes no stream: an `RpcConnection` does that, one
    per client. `--mode rpc` is this core with one connection on stdio.

    Events are numbered from 1 in the order they are sent, without gaps. A
    client that asked for numbers sees `seq` on every record: on an event its
    own number, on a response the number of the last event before it.

    At most one client is the controller, and the rest are observers. Every
    client is sent every event. Only the controller may send a command that
    changes anything (`OBSERVER_COMMANDS` lists what the others may send). A
    client that connects while there is no controller becomes it. `control`
    takes the role, by force if a live client holds it, or gives it up. A
    controller whose input ends has left: the role is free from then on,
    though what it had already sent is still carried out. Each change is
    announced with a `control_changed` event.

    Only the controller answers extension dialogs. `detached_dialogs` says
    what happens to one while no controller is there to read an answer from.
    With `cancel` it resolves as a headless run resolves it, at once. With
    `wait` it stays open, for its own timeout if it has one, and whoever is
    the controller when the answer comes may give it. Every dialog that
    resolves is announced with an `extension_ui_resolved` event.

    The last `ring_size` events are kept, encoded, so that a client that was
    away can be sent what it missed (`events_after`). Together they hold at
    most `MAX_EVENT_RING_CHARS`; past that the oldest go first.

    `attach` puts a client where the stream stands. With the `seq` it last
    saw, and while the ring still holds what followed, it is sent those events
    again. Otherwise it is sent a snapshot: the whole state at one `seq`.
    Either way, what it makes of the events from there on is what a client that
    never left has. A `transcript_reset` event tells it when that stops being
    true, because the messages were replaced and not added to.
    """

    def __init__(
        self,
        session: RpcSession,
        *,
        ring_size: int = DEFAULT_EVENT_RING_SIZE,
        detached_dialogs: DetachedDialogs = "cancel",
    ) -> None:
        self._session = session
        self._dialogs_wait = detached_dialogs == "wait"
        # The client that was the controller when its input ended, until
        # another takes the role: what it had sent is still carried out.
        self._leaving: RpcClient | None = None
        self._clients: list[RpcClient] = []
        self._client_count = 0
        self._controller: RpcClient | None = None
        self._seq = 0
        # Names this core's numbering: a `seq` from another server's life must
        # not be taken for one of this one's.
        self._stream_id = uuid4().hex[:16]
        self._ring: deque[tuple[int, str]] = deque(maxlen=ring_size)
        self._ring_chars = 0
        self._tasks: anyio.abc.TaskGroup | None = None
        self._active_prompt_tasks = 0
        # Messages no run would deliver, each waiting for a run of its own:
        # the text, and whether the session has already prepared it.
        self._held_prompts: deque[tuple[str, bool]] = deque()
        # While a run is in progress: the transcript as the events sent so far
        # describe it. The session's own list runs ahead of the events by a
        # user message and behind them by an assistant message, so a snapshot
        # taken from it mid-run would not agree with the events that follow.
        self._transcript: list[object] | None = None
        # Prompts that have asked the session for a run and not yet heard
        # whether they got it. Two connections may each send one; at most one
        # runs, and the transcript is the same for both until then.
        self._prompts_starting = 0
        # The assistant message being streamed, as of the last event about it.
        self._partial: AssistantMessage | None = None
        self._closing = False
        self._ui = RpcUiBridge(
            self.publish,
            can_ask=lambda: (
                (self._dialogs_wait or self._controller_listening()) and not self._closing
            ),
            on_resolved=lambda request_id: self.publish(
                {"type": "extension_ui_resolved", "id": request_id}, numbered_only=True
            ),
        )
        # The fakes some tests pass for a session have no extensions.
        runtime = getattr(session, "extension_runtime", None)
        if runtime is not None:
            runtime.set_ui_bridge(self._ui)

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Run the session's prompt tasks for as long as the block lasts.

        Leaving the block drops held messages, resolves waiting dialogs as
        cancelled, cancels a run in progress, waits for it to wind down, and
        closes the session. It does so however the block is left. A run that
        has not wound down after `RUN_STOP_GRACE_SECONDS` is cancelled
        outright.
        """
        await self._session.emit_pending_session_start()
        try:
            async with anyio.create_task_group() as tasks:
                self._tasks = tasks
                try:
                    yield
                finally:
                    self._closing = True
                    self._held_prompts.clear()
                    self._ui.cancel_pending()
                    if self._active_prompt_tasks:
                        self._session.cancel()
                        tasks.cancel_scope.deadline = anyio.current_time() + RUN_STOP_GRACE_SECONDS
        finally:
            with anyio.CancelScope(shield=True):
                await self._session.aclose()

    @property
    def seq(self) -> int:
        """Return the number of the last event sent, 0 before the first."""
        return self._seq

    @property
    def streaming(self) -> bool:
        """Whether a run is in progress."""
        return self._active_prompt_tasks > 0

    def events_after(self, seq: int) -> list[tuple[int, str]] | None:
        """Return the events numbered above `seq`, each with its encoded line.

        None when they cannot all be given: some have left the ring, or `seq`
        is a number this core has not reached.
        """
        if seq < 0 or seq > self._seq:
            return None
        missed = self._seq - seq
        if missed > len(self._ring):
            return None
        return list(self._ring)[len(self._ring) - missed :]

    def _remember(self, line: str) -> None:
        """Put the event just numbered into the ring, dropping the oldest for room."""
        ring = self._ring
        if ring.maxlen == 0:
            return
        if len(ring) == ring.maxlen:
            self._ring_chars -= len(ring[0][1])
        ring.append((self._seq, line))
        self._ring_chars += len(line)
        while self._ring_chars > MAX_EVENT_RING_CHARS:
            self._ring_chars -= len(ring.popleft()[1])

    def connect(self, write_line: Callable[[str], None], *, numbered: bool = False) -> RpcClient:
        """Add a client: it receives every event from now on.

        With `numbered`, each record it is sent carries a `seq`. It becomes
        the controller if there is none.
        """
        self._client_count += 1
        client = RpcClient(self, write_line, client_id=f"c{self._client_count}", numbered=numbered)
        if self._controller is None:
            # Announced to the clients already here. This one learns its role
            # from `attach`.
            self._set_controller(client, "connect")
        self._clients.append(client)
        return client

    def input_closed(self, client: RpcClient, *, dropped: bool = False) -> None:
        """Note that nothing more will be read from this client.

        Commands it sent earlier may still be waiting to be dispatched, and it
        may still be reading, so it stays connected, and those commands are
        carried out. If it is the controller it stops being it, with the
        reason `input_ended`, or `disconnect` when the transport `dropped` it:
        it can answer no dialog, and the next client to connect is to find the
        role free.
        """
        if client is self._controller:
            self._set_controller(None, "disconnect" if dropped else "input_ended")
            self._leaving = client

    def disconnect(self, client: RpcClient) -> None:
        """Remove a client. Nothing the session is doing is cancelled.

        If it was the controller, there is none until a client connects.
        Removing one that is already gone does nothing.
        """
        if client not in self._clients:
            return
        self._clients.remove(client)
        if client is self._leaving:
            self._leaving = None
        if client is self._controller:
            self._set_controller(None, "disconnect")

    def answer_dialog(self, client: RpcClient, response: Mapping[str, object]) -> None:
        """Take the controller's answer to an extension dialog."""
        if client is not self._controller:
            client.fail(
                response.get("id"),
                "extension_ui_response",
                "Only the controller may answer a dialog",
            )
            return
        problem = self._ui.problem_with(response)
        if problem is not None:
            # The dialog is still open: a well-formed answer may follow.
            client.fail(response.get("id"), "extension_ui_response", problem)
            return
        self._ui.resolve(response)

    def _set_controller(
        self, client: RpcClient | None, reason: str, *, forced: bool = False
    ) -> None:
        """Make `client` the controller, or nobody, and tell the clients.

        `forced` marks the event: the role was taken from a client that was
        there and had not given it up.
        """
        previous = self._controller
        self._controller = client
        self._leaving = None
        event: dict[str, object] = {
            "type": "control_changed",
            "controller": None if client is None else client.id,
            "previous": None if previous is None else previous.id,
            "reason": reason,
        }
        if forced:
            event["forced"] = True
        self.publish(event, numbered_only=True)
        if client is None:
            self._nobody_answers()

    def _nobody_answers(self) -> None:
        """Resolve waiting dialogs as cancelled, unless they are to wait."""
        if not self._dialogs_wait:
            self._ui.cancel_pending()

    def control(self, client: RpcClient, command: Mapping[str, object]) -> None:
        """Carry out `control` and answer it: take the controller's role, or give it up.

        A connection calls this the moment it reads the command, as it does
        with a dialog answer. The client's earlier command may be the one
        waiting for a dialog that only a controller may answer, and a `control`
        queued behind it would never be reached.
        """
        request_id = command.get("id")
        try:
            self._control(client, command)
        except ValueError as exc:
            client.fail(request_id, "control", str(exc))
            return
        client.respond(request_id, "control", self._roles(client))

    def _control(self, client: RpcClient, command: Mapping[str, object]) -> None:
        action = command.get("action")
        force = command.get("force", False)
        if action not in {"take", "release"}:
            raise ValueError("control requires an action of 'take' or 'release'")
        if not isinstance(force, bool):
            raise ValueError("control requires a boolean 'force'")
        current = self._controller
        if action == "release":
            if client is not current:
                raise ValueError("This client is not the controller")
            self._set_controller(None, "release")
        elif client is not current:
            # A controller whose input has ended is no longer `current`,
            # though commands it sent may still be running.
            if current is not None and not force:
                raise ValueError(
                    f"Client {current.id} is the controller; send force to take over from it"
                )
            self._set_controller(client, "take", forced=current is not None)

    def _drives(self, client: RpcClient) -> bool:
        """Whether this client's commands are a controller's."""
        return client is self._controller or client is self._leaving

    def _controller_listening(self) -> bool:
        """Whether there is a controller: one whose input has ended is none."""
        return self._controller is not None

    def publish(self, value: object, *, numbered_only: bool = False) -> None:
        """Number one event and send it to every connected client.

        `numbered_only` is for the events Pi's protocol does not have. A
        client that did not ask for numbers is a Pi client, and is not sent
        them.
        """
        self._observe(value)
        line = _encode(value)
        self._seq += 1
        self._remember(line)
        failed: list[RpcClient] = []
        for client in tuple(self._clients):
            if client.numbered or not numbered_only:
                try:
                    client.send_event(line, self._seq)
                except Exception:
                    # One client that cannot be written to must not keep the
                    # event from the others.
                    _LOG.warning("Client %s could not be sent an event", client.id, exc_info=True)
                    failed.append(client)
        for client in failed:
            self.disconnect(client)
        if isinstance(value, CompactionEndEvent) and not value.aborted:
            self._transcript_reset("compaction")

    def _transcript_reset(self, reason: str) -> None:
        """Tell clients that the messages were replaced: they must attach anew."""
        self.publish({"type": "transcript_reset", "reason": reason}, numbered_only=True)

    def _observe(self, event: object) -> None:
        """Keep the transcript and the partial message in step with one event."""
        if isinstance(event, MessageEndEvent):
            self._partial = None
            if self._transcript is not None:
                self._transcript.append(event.message)
        elif isinstance(event, (MessageStartEvent, MessageUpdateEvent)):
            if isinstance(event.message, AssistantMessage):
                self._partial = event.message
        elif isinstance(event, CompactionEndEvent) and self._transcript is not None:
            # Compaction replaced the messages; later events add to the new ones.
            self._transcript = list(self._session.messages)

    def _state(self) -> dict[str, object]:
        return {
            "model": _model_wire(self._session),
            "thinkingLevel": self._session.thinking_level,
            "isStreaming": self._active_prompt_tasks > 0,
            "isCompacting": False,
            "steeringMode": "one-at-a-time",
            "followUpMode": "one-at-a-time",
            "sessionFile": _session_file(self._session),
            "sessionId": self._session.session_id or "",
            "sessionName": self._session.session_title,
            "autoCompactionEnabled": self._session.auto_compaction_enabled,
            "autoCompactionThreshold": self._session.auto_compact_token_threshold,
            "reasoningGuardEnabled": self._session.reasoning_guard.enabled,
            "reasoningBudgetChars": self._session.reasoning_budget_chars,
            "messageCount": len(self._session.messages),
            "pendingMessageCount": self._session.queued_message_count,
        }

    def _roles(self, client: RpcClient) -> dict[str, object]:
        """Return who `client` is and who drives."""
        return {
            "clientId": client.id,
            "role": "controller" if client is self._controller else "observer",
            "controller": None if self._controller is None else self._controller.id,
        }

    def _snapshot(self, client: RpcClient) -> dict[str, object]:
        """Return everything a client needs to stand where the stream stands.

        All of it is read without a pause, so it is the state at one `seq`.
        """
        messages = self._session.messages if self._transcript is None else self._transcript
        return {
            "mode": "snapshot",
            "seq": self._seq,
            "stream": self._stream_id,
            **self._roles(client),
            "state": self._state(),
            "messages": list(messages),
            "partialMessage": self._partial,
            "pendingDialogs": self._ui.pending_requests(),
        }

    async def handle(self, client: RpcClient, command: dict[str, object]) -> None:
        """Carry out one command and answer the client that sent it."""
        request_id = command.get("id")
        command_type = command.get("type")
        if not isinstance(command_type, str):
            client.fail(request_id, "parse", "Command requires a string 'type'")
            return
        if not self._drives(client) and command_type not in OBSERVER_COMMANDS:
            client.fail(
                request_id,
                command_type,
                f"Only the controller may send {command_type}; this client is an observer",
            )
            return
        try:
            if command_type in {"prompt", "steer", "follow_up"}:
                message = _required_string(command, "message")
                behavior: Literal["steer", "follow_up"] | None = None
                if command_type == "steer":
                    behavior = "steer"
                elif command_type == "follow_up":
                    behavior = "follow_up"
                explicit = command.get("streamingBehavior")
                if explicit is not None:
                    if explicit not in {"steer", "followUp"}:
                        raise ValueError("streamingBehavior must be 'steer' or 'followUp'")
                    behavior = "follow_up" if explicit == "followUp" else "steer"
                if self._active_prompt_tasks and behavior is None:
                    raise ValueError(
                        "Agent is already streaming; set streamingBehavior to steer or followUp"
                    )
                if self._active_prompt_tasks and behavior is not None:
                    queued = await self._queue_or_hold(message, behavior)
                    client.respond(request_id, command_type)
                    if queued:
                        self.publish(self._session.queue_update_event())
                    return
                if self._transcript is None:
                    self._transcript = list(self._session.messages)
                self._prompts_starting += 1
                try:
                    stream = self._session.prompt(message, streaming_behavior=behavior)
                    first_event = await anext(stream)
                except StopAsyncIteration:
                    self._prompt_not_started()
                    client.respond(request_id, command_type)
                    return
                except BaseException:
                    self._prompt_not_started()
                    raise
                self._prompts_starting -= 1
                self._active_prompt_tasks += 1
                client.respond(request_id, command_type)
                self._task_group().start_soon(self._run_prompt, stream, first_event)
                return
            if command_type == "abort":
                self._held_prompts.clear()
                self._ui.cancel_pending()
                self._session.cancel()
                client.respond(request_id, command_type)
                return
            if command_type == "get_state":
                client.respond(request_id, command_type, self._state())
                return
            if command_type == "attach":
                since = command.get("seq")
                missed = None
                if (
                    client.numbered
                    and isinstance(since, int)
                    and not isinstance(since, bool)
                    and command.get("stream", self._stream_id) == self._stream_id
                ):
                    missed = self.events_after(since)
                if since is None or missed is None:
                    client.respond(request_id, command_type, self._snapshot(client))
                    return
                # The response stands where the client left off, and the
                # events it missed follow it, so the client reads on in order.
                client.respond(
                    request_id,
                    command_type,
                    {
                        "mode": "replay",
                        "seq": since,
                        "stream": self._stream_id,
                        **self._roles(client),
                    },
                    seq=cast(int, since),
                )
                for seq, line in missed:
                    client.send_event(line, seq)
                return
            if command_type == "control":
                self.control(client, command)
                return
            if command_type == "get_messages":
                client.respond(request_id, command_type, {"messages": list(self._session.messages)})
                return
            if command_type == "get_available_models":
                client.respond(
                    request_id,
                    command_type,
                    {
                        "models": [
                            _model_wire(self._session, choice=choice)
                            for choice in self._session.available_model_choices
                        ]
                    },
                )
                return
            if command_type == "set_model":
                provider = command.get("provider", self._session.provider_name)
                if not isinstance(provider, str):
                    raise ValueError("provider must be a string")
                self._session.set_model_choice(
                    ModelChoice(
                        provider_name=provider,
                        model=_required_string(command, "modelId"),
                    )
                )
                client.respond(request_id, command_type, _model_wire(self._session))
                return
            if command_type == "cycle_model":
                choices = self._session.available_model_choices
                if len(choices) <= 1:
                    client.respond(request_id, command_type, None, include_data=True)
                    return
                current = ModelChoice(
                    provider_name=self._session.provider_name,
                    model=self._session.model,
                )
                try:
                    index = choices.index(current)
                except ValueError:
                    index = -1
                choice = choices[(index + 1) % len(choices)]
                self._session.set_model_choice(choice)
                client.respond(
                    request_id,
                    command_type,
                    {
                        "model": _model_wire(self._session),
                        "thinkingLevel": self._session.thinking_level,
                        "isScoped": False,
                    },
                )
                return
            if command_type == "cycle_thinking_level":
                levels = self._session.available_thinking_levels
                if len(levels) <= 1:
                    client.respond(request_id, command_type, None, include_data=True)
                    return
                level = await self._session.cycle_thinking_level()
                client.respond(request_id, command_type, {"level": level})
                return
            if command_type == "get_available_thinking_levels":
                client.respond(
                    request_id,
                    command_type,
                    {"levels": list(self._session.available_thinking_levels)},
                )
                return
            if command_type == "set_thinking_level":
                await self._session.set_thinking_level(_required_string(command, "level"))
                client.respond(request_id, command_type)
                return
            if command_type == "compact":
                instructions = _optional_string(command, "customInstructions")
                result = await self._session.compact_detailed(instructions)
                self._transcript_reset("compaction")
                client.respond(
                    request_id,
                    command_type,
                    {
                        "summary": result.summary,
                        "firstKeptEntryId": result.first_kept_entry_id,
                        "tokensBefore": result.tokens_before,
                        "estimatedTokensAfter": result.estimated_tokens_after,
                        "details": {},
                    },
                )
                return
            if command_type == "set_auto_compaction":
                self._session.set_auto_compaction_enabled(_required_bool(command, "enabled"))
                client.respond(request_id, command_type)
                return
            if command_type == "set_auto_compaction_threshold":
                threshold = parse_auto_compaction_threshold(
                    _threshold_text(command), self._session.declared_context_window_tokens
                )
                if threshold is None:
                    self._session.set_auto_compaction_enabled(False)
                else:
                    self._session.set_auto_compact_token_threshold(threshold)
                client.respond(
                    request_id,
                    command_type,
                    {
                        "autoCompactionEnabled": self._session.auto_compaction_enabled,
                        "autoCompactionThreshold": self._session.auto_compact_token_threshold,
                    },
                )
                return
            if command_type == "set_reasoning_guard":
                self._session.set_reasoning_guard(parse_reasoning_guard(_guard_text(command)))
                client.respond(
                    request_id,
                    command_type,
                    {
                        "reasoningGuardEnabled": self._session.reasoning_guard.enabled,
                        "reasoningBudgetChars": self._session.reasoning_budget_chars,
                    },
                )
                return
            if command_type == "bash":
                bash_result = await self._session.run_terminal_command(
                    _required_string(command, "command"),
                    add_to_context=not bool(command.get("excludeFromContext", False)),
                )
                client.respond(
                    request_id,
                    command_type,
                    {
                        "output": bash_result.output,
                        "exitCode": bash_result.exit_code,
                        "cancelled": False,
                        "truncated": False,
                    },
                )
                return
            if command_type == "abort_bash":
                raise ValueError("abort_bash is not supported by Tau yet")
            if command_type == "new_session":
                await self._session.new_session()
                self._transcript_reset("new_session")
                client.respond(request_id, command_type, {"cancelled": False})
                return
            if command_type == "switch_session":
                session_ref = command.get("sessionId", command.get("sessionPath"))
                if not isinstance(session_ref, str):
                    raise ValueError("switch_session requires sessionPath")
                session_id = _resolve_session_id(self._session, session_ref)
                await self._session.resume(session_id)
                self._transcript_reset("switch_session")
                client.respond(request_id, command_type, {"cancelled": False})
                return
            if command_type == "get_session_stats":
                client.respond(
                    request_id,
                    command_type,
                    _session_stats_wire(self._session),
                )
                return
            if command_type == "export_html":
                output_path = _optional_string(command, "outputPath")
                path = await self._session.export(
                    Path(output_path).expanduser() if output_path is not None else None,
                    format="html",
                )
                client.respond(request_id, command_type, {"path": str(path)})
                return
            if command_type == "get_fork_messages":
                entries = await self._session.session_entries()
                client.respond(
                    request_id,
                    command_type,
                    {
                        "messages": [
                            {"entryId": entry.id, "text": entry.message.text}
                            for entry in entries
                            if entry.type == "message" and isinstance(entry.message, UserMessage)
                        ]
                    },
                )
                return
            if command_type == "get_entries":
                cursor_entries = list(await self._session.session_entries())
                since = _optional_string(command, "since")
                if since is not None:
                    try:
                        index = next(
                            i for i, entry in enumerate(cursor_entries) if entry.id == since
                        )
                    except StopIteration as exc:
                        raise ValueError(f"Entry not found: {since}") from exc
                    cursor_entries = cursor_entries[index + 1 :]
                client.respond(
                    request_id,
                    command_type,
                    {
                        "entries": [
                            projected
                            for entry in cursor_entries
                            if (projected := _entry_wire(entry, self._session.provider_name))
                            is not None
                        ],
                        "leafId": _leaf_id(self._session.state),
                    },
                )
                return
            if command_type == "get_tree":
                entries = await self._session.session_entries()
                client.respond(
                    request_id,
                    command_type,
                    {
                        "tree": _tree_wire(entries, self._session.provider_name),
                        "leafId": _leaf_id(self._session.state),
                    },
                )
                return
            if command_type == "get_last_assistant_text":
                text = next(
                    (
                        message.text
                        for message in reversed(self._session.messages)
                        if isinstance(message, AssistantMessage)
                    ),
                    None,
                )
                client.respond(request_id, command_type, {"text": text})
                return
            if command_type == "set_session_name":
                await self._session.set_session_name(_required_string(command, "name"))
                client.respond(request_id, command_type)
                return
            if command_type == "fork":
                entry_id = _required_string(command, "entryId")
                entries = await self._session.session_entries()
                selected_text = next(
                    (
                        entry.message.text
                        for entry in entries
                        if entry.id == entry_id
                        and entry.type == "message"
                        and isinstance(entry.message, UserMessage)
                    ),
                    "",
                )
                await self._session.branch_to_entry(entry_id)
                self._transcript_reset("fork")
                client.respond(
                    request_id,
                    command_type,
                    {"text": selected_text, "cancelled": False},
                )
                return
            if command_type == "get_commands":
                commands = self._session.command_registry.list_commands()
                client.respond(
                    request_id,
                    command_type,
                    {
                        "commands": [
                            {
                                "name": item.name,
                                "description": item.description,
                                "source": "extension",
                                "sourceInfo": {
                                    "path": "tau://command/" + item.name,
                                    "source": "tau",
                                    "scope": "temporary",
                                    "origin": "top-level",
                                },
                            }
                            for item in commands
                        ]
                    },
                )
                return
            raise ValueError(f"Unknown command: {command_type}")
        except Exception as exc:
            client.fail(request_id, command_type, str(exc))

    def _prompt_not_started(self) -> None:
        """Forget the transcript of a prompt that got no run, unless another needs it.

        A prompt from another connection may have got the run meanwhile, or
        be waiting to hear: the transcript is theirs too.
        """
        self._prompts_starting -= 1
        if not self._prompts_starting and not self._active_prompt_tasks:
            self._transcript = None

    async def _run_prompt(
        self,
        stream: AsyncIterator[CodingSessionEvent],
        first_event: CodingSessionEvent,
    ) -> None:
        try:
            while True:
                try:
                    # A pause after each event, as when writing one waited for
                    # a lock: what was read meanwhile (an abort, the end of
                    # input) takes effect between two events, also when the
                    # provider never waits.
                    self.publish(first_event)
                    await anyio.lowlevel.checkpoint()
                    async for event in stream:
                        self.publish(event)
                        await anyio.lowlevel.checkpoint()
                except Exception as exc:
                    # Whatever a provider or a tool raised: the run is over,
                    # and the server and its clients are not.
                    self.publish({"type": "rpc_error", "error": _error_text(exc)})
                held = await self._start_held_prompt()
                if held is None:
                    break
                stream, first_event = held
        finally:
            self._active_prompt_tasks -= 1
            if not self._prompts_starting:
                # A prompt still waiting to start goes on from the messages
                # as they now stand, which is what this transcript holds.
                self._transcript = None
            self._partial = None

    async def _queue_or_hold(self, message: str, behavior: Literal["steer", "follow_up"]) -> bool:
        """Queue a message with the run in progress, or hold it for a run of its own.

        A run that is ending, was aborted, or is between two agent runs does
        not read its queues. A message queued then would wait, undelivered,
        for whatever prompt the client sends next. Return whether it was
        queued.
        """
        result = await self._session.queue_prompt(message, streaming_behavior=behavior)
        if result.status == "refused":
            if result.prepared_text is None:
                self._held_prompts.append((message, False))
            else:
                self._held_prompts.append((result.prepared_text, True))
        return result.status == "queued"

    async def _start_held_prompt(
        self,
    ) -> tuple[AsyncIterator[CodingSessionEvent], CodingSessionEvent] | None:
        """Start a run for the oldest held message that still needs one."""
        while self._held_prompts:
            text, prepared = self._held_prompts.popleft()
            stream = (
                self._session.prompt(text, prepared=True)
                if prepared
                else self._session.prompt(text)
            )
            try:
                return stream, await anext(stream)
            except StopAsyncIteration:
                # An `input` hook handled it.
                continue
            except Exception as exc:
                self.publish({"type": "rpc_error", "error": _error_text(exc)})
        return None

    def abort_requested(self, client: RpcClient) -> None:
        """Note, the moment it is read, that a client has sent `abort`.

        The command waits its turn like any other. The one ahead of it may be
        waiting for the answer to a dialog, though, and the abort would never
        be reached. So the waiting dialogs resolve as cancelled now. An
        observer may not abort, and its `abort` cancels nothing.
        """
        if self._drives(client):
            self._ui.cancel_pending()

    def begin_close(self) -> None:
        """Ask no more dialogs, and resolve the ones waiting as cancelled.

        For a server about to end its connections: a command waiting for a
        dialog would otherwise keep its connection open until the dialog's
        own end.
        """
        self._closing = True
        self._ui.cancel_pending()

    def end_run(self) -> None:
        """Drop the messages held for a run of their own, and cancel a run in progress."""
        self._held_prompts.clear()
        if self._active_prompt_tasks:
            self._session.cancel()

    def _task_group(self) -> anyio.abc.TaskGroup:
        if self._tasks is None:
            raise RuntimeError("RpcCore.handle needs the core to be running")
        return self._tasks


class RpcConnection:
    """One client's transport: lines in, parsed to commands; records out, as lines.

    `read_line` returns the next line without its LF, or None at the end of
    input; it raises `ClientDropped` when the transport has dropped the
    client. `write_line` takes one encoded record and must not block. With
    `numbered`, the records carry the core's `seq`.
    """

    def __init__(
        self,
        core: RpcCore,
        read_line: Callable[[], Awaitable[str | None]],
        write_line: Callable[[str], None],
        *,
        numbered: bool = False,
    ) -> None:
        self._core = core
        self._read_line = read_line
        self._write_line = write_line
        self._numbered = numbered

    async def run(self) -> None:
        """Serve the client until its input ends and its commands are done."""
        client = self._core.connect(self._write_line, numbered=self._numbered)
        try:
            await self.serve(client)
        finally:
            self._core.disconnect(client)

    async def serve(
        self, client: RpcClient, *, when_done: Callable[[], None] | None = None
    ) -> None:
        """Read and carry out the commands of a connected client, to their end.

        The client stays connected. `run` disconnects it there and then. A
        caller with more to send it, as `--mode rpc` has while a run winds
        down, disconnects it when that is done.

        `when_done` is called once, at the moment the input has ended and
        every command read from it has been carried out: no later than a
        server that reads and carries out one line at a time would notice the
        end of its input.
        """
        send, receive = anyio.create_memory_object_stream[dict[str, object] | str](
            _MAX_QUEUED_COMMANDS
        )
        busy = False
        told = False

        def done() -> None:
            nonlocal told
            if when_done is not None and not told:
                told = True
                when_done()

        async def read() -> None:
            await self._read_commands(client, send)
            if not busy and receive.statistics().current_buffer_used == 0:
                # Nothing is queued and nothing is being carried out.
                done()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(read)
            async with receive:
                async for item in receive:
                    busy = True
                    if isinstance(item, str):
                        client.fail(None, "parse", item)
                    else:
                        await self._core.handle(client, item)
                    busy = False
            done()

    async def _read_commands(
        self,
        client: RpcClient,
        commands: MemoryObjectSendStream[dict[str, object] | str],
    ) -> None:
        """Read input to its end, queueing each command, or the parse error it was.

        Commands are dispatched one at a time, in order, by `serve`. An answer
        to an extension dialog is not queued behind them: the command being
        dispatched may be the one that is waiting for it. For the same reason
        `control` is carried out when it is read, and the core is told of an
        `abort` then, though that command itself waits its turn.

        Only so many commands wait. Past that this stops reading until one is
        carried out, so that a client that writes faster than the session
        works is slowed down, and not remembered without limit. It then reads
        no dialog answer and no `abort` either: a client must not let its
        commands pile up behind one that is waiting for it.
        """
        dropped = False
        try:
            async with commands:
                while True:
                    try:
                        line = await self._read_line()
                    except ClientDropped:
                        dropped = True
                        break
                    if line is None:
                        break
                    if line.endswith("\r"):
                        line = line[:-1]
                    if not line:
                        continue
                    if len(line.encode("utf-8")) > _MAX_RECORD_BYTES:
                        await commands.send("RPC record exceeds 16 MiB")
                        continue
                    command = parse_command(line)
                    if isinstance(command, str):
                        await commands.send(command)
                        continue
                    if command.get("type") == "extension_ui_response":
                        self._core.answer_dialog(client, command)
                        continue
                    if command.get("type") == "control":
                        self._core.control(client, command)
                        continue
                    if command.get("type") == "abort":
                        self._core.abort_requested(client)
                    await commands.send(command)
        finally:
            # Also when the connection is being torn down under it.
            self._core.input_closed(client, dropped=dropped)


class RpcServer:
    """`--mode rpc`: one session, one client on stdio, closed when stdin ends.

    Its records carry no `seq`: a pipe cannot be re-attached to, and the
    records stay exactly Pi's.
    """

    def __init__(
        self,
        session: RpcSession,
        *,
        stdin: IO[str] | None = None,
        stdout: IO[str] | None = None,
    ) -> None:
        # Nothing is kept for replay: a pipe cannot be attached to again.
        self._core = RpcCore(session, ring_size=0)
        self._stdin = stdin or sys.stdin
        self._stdout = stdout or sys.stdout

    async def run(self) -> None:
        """Serve commands until stdin reaches EOF."""
        client = self._core.connect(self._write_line)
        try:
            async with self._core.running():
                await RpcConnection(self._core, self._read_line, self._write_line).serve(
                    client, when_done=self._core.end_run
                )
        finally:
            # Not before: leaving `running` cancels a run in progress, and the
            # events it ends with are the client's to read.
            self._core.disconnect(client)

    async def _read_line(self) -> str | None:
        line: str = await anyio.to_thread.run_sync(self._stdin.readline)
        if line == "":
            return None
        return line[:-1] if line.endswith("\n") else line

    def _write_line(self, line: str) -> None:
        # A whole line goes out before anything else runs.
        self._stdout.write(line + "\n")
        self._stdout.flush()


def parse_command(line: str) -> dict[str, object] | str:
    """Parse one line as a command, or say why it is not one.

    Whatever the line holds, this returns: Python's parser raises more than
    `JSONDecodeError`, on a number with thousands of digits and on brackets
    nested by the thousand. `NaN` and `Infinity`, which it would accept, are
    not JSON and are refused. So is an `id` that is an array or an object.
    """
    try:
        value = json.loads(line, parse_constant=_refuse_constant)
    except json.JSONDecodeError as exc:
        return f"Failed to parse command: {exc.msg}"
    except RecursionError:
        return "Failed to parse command: Nested too deeply"
    except ValueError as exc:
        return f"Failed to parse command: {exc}"
    if not isinstance(value, dict):
        return "Command must be a JSON object"
    if isinstance(value.get("id"), (dict, list)):
        # It is echoed in the response, and one nested by the thousand could
        # be parsed and then not written.
        return "Command 'id' must be a string, a number, a boolean or null"
    return cast(dict[str, object], value)


def _error_text(exc: Exception) -> str:
    """Say what went wrong, also for an exception that carries no message."""
    if isinstance(exc, (RuntimeError, ValueError)) and str(exc):
        return str(exc)
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _refuse_constant(name: str) -> object:
    raise ValueError(f"{name} is not JSON")


def encode_record(value: object) -> str:
    """Encode one record as a line of compact JSON, without its LF.

    The line is JSON a strict parser accepts, and text UTF-8 can carry,
    whatever the record holds: a float that is not a number becomes `null`,
    and half of a surrogate pair becomes `?`. A client can put either into a
    record, in the `id` its response echoes.
    """
    plain = _jsonable(value)
    try:
        line = json.dumps(plain, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except ValueError:
        line = json.dumps(
            _finite(plain), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    try:
        line.encode("utf-8")
    except UnicodeEncodeError:
        line = line.encode("utf-8", errors="replace").decode("utf-8")
    return line


_encode = encode_record


def _with_seq(line: str, seq: int) -> str:
    """Add `seq` to an encoded record, an object, in place of one it has."""
    if line == "{}":
        return f'{{"seq":{seq}}}'
    if '"seq":' not in line:
        return f'{line[:-1]},"seq":{seq}}}'
    # Somewhere in the record there is a `seq`. If it is the record's own, a
    # second one would make the line say two things.
    record = json.loads(line)
    record.pop("seq", None)
    return f'{_encode(record)[:-1]},"seq":{seq}}}' if record else f'{{"seq":{seq}}}'


def _required_string(command: Mapping[str, object], key: str) -> str:
    value = command.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _required_bool(command: Mapping[str, object], key: str) -> bool:
    value = command.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _guard_text(command: Mapping[str, object]) -> str:
    value = command.get("value")
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    raise ValueError("value must be on, off or a number of characters")


def _threshold_text(command: Mapping[str, object]) -> str:
    value = command.get("threshold")
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    raise ValueError("threshold must be a token count, a '<percent>%' string, or 'off'")


def _optional_string(command: Mapping[str, object], key: str) -> str | None:
    value = command.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _leaf_id(state: object) -> object:
    return getattr(state, "active_leaf_id", None)


def _model_wire(session: RpcSession, *, choice: ModelChoice | None = None) -> dict[str, JSONValue]:
    selected = choice or ModelChoice(provider_name=session.provider_name, model=session.model)
    provider = session.provider_config(selected.provider_name)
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
        else bool(session.available_thinking_levels)
    )
    context_window = (
        metadata.context_window
        if metadata is not None and metadata.context_window is not None
        else provider.context_windows.get(selected.model)
        if provider is not None
        else None
    )
    cost = metadata.cost if metadata is not None else {}
    return {
        "id": selected.model,
        "name": metadata.name if metadata is not None and metadata.name else selected.model,
        "api": api,
        "provider": selected.provider_name,
        "baseUrl": (
            metadata.base_url
            if metadata is not None and metadata.base_url is not None
            else provider.base_url
            if provider is not None
            else ""
        ),
        "reasoning": reasoning,
        "input": list(metadata.input) if metadata is not None and metadata.input else ["text"],
        "contextWindow": context_window or session.context_window_tokens,
        "maxTokens": (
            metadata.max_tokens
            if metadata is not None and metadata.max_tokens is not None
            else 16_384
        ),
        "cost": {
            "input": cost.get("input", 0.0),
            "output": cost.get("output", 0.0),
            "cacheRead": cost.get("cacheRead", 0.0),
            "cacheWrite": cost.get("cacheWrite", 0.0),
        },
    }


def _session_file(session: RpcSession) -> str | None:
    storage = session.storage
    return str(storage.path) if isinstance(storage, JsonlSessionStorage) else None


def _session_stats_wire(session: RpcSession) -> dict[str, JSONValue]:
    stats = session.session_stats
    user_messages = sum(isinstance(message, UserMessage) for message in session.messages)
    assistant_messages = sum(isinstance(message, AssistantMessage) for message in session.messages)
    uncached_input = max(
        0,
        stats.input_tokens - stats.cached_input_tokens - stats.cache_write_tokens,
    )
    return {
        "sessionFile": _session_file(session),
        "sessionId": session.session_id or "",
        "userMessages": user_messages,
        "assistantMessages": assistant_messages,
        "toolCalls": stats.tool_call_count,
        "toolResults": stats.tool_call_count,
        "totalMessages": len(session.messages),
        "tokens": {
            "input": uncached_input,
            "output": stats.output_tokens,
            "cacheRead": stats.cached_input_tokens,
            "cacheWrite": stats.cache_write_tokens,
            "total": (
                uncached_input
                + stats.output_tokens
                + stats.cached_input_tokens
                + stats.cache_write_tokens
            ),
        },
        "cost": stats.estimated_cost if stats.estimated_cost is not None else 0.0,
        "contextUsage": {
            "tokens": session.context_token_estimate,
            "contextWindow": session.context_window_tokens,
            "percent": round(
                session.context_token_estimate / session.context_window_tokens * 100,
                2,
            ),
        },
    }


def _entry_wire(entry: SessionEntry, provider_name: str) -> dict[str, JSONValue] | None:
    if entry.type == "leaf":
        return None
    timestamp = datetime.fromtimestamp(entry.timestamp, tz=UTC)
    base: dict[str, JSONValue] = {
        "type": entry.type,
        "id": entry.id,
        "parentId": entry.parent_id,
        "timestamp": timestamp.isoformat().replace("+00:00", "Z"),
    }
    if entry.type == "message":
        return {**base, "message": _jsonable(entry.message)}
    if entry.type == "custom_message":
        return {
            **base,
            "customType": entry.custom_type,
            "content": _jsonable(entry.content),
            "details": entry.details,
            "display": entry.display,
        }
    if entry.type == "model_change":
        return {
            **base,
            "provider": entry.provider or provider_name,
            "modelId": entry.model,
        }
    if entry.type == "thinking_level_change":
        return {**base, "thinkingLevel": entry.thinking_level or "off"}
    if entry.type == "compaction":
        if entry.first_kept_entry_id is None or entry.tokens_before is None:
            return {
                **base,
                "type": "custom",
                "customType": "tau.compaction",
                "data": {
                    "summary": entry.summary,
                    **({"usage": _jsonable(entry.usage)} if entry.usage is not None else {}),
                },
            }
        return {
            **base,
            "summary": entry.summary,
            "firstKeptEntryId": entry.first_kept_entry_id,
            "tokensBefore": entry.tokens_before,
            **({"usage": _jsonable(entry.usage)} if entry.usage is not None else {}),
            "details": {},
        }
    if entry.type == "branch_summary":
        return {
            **base,
            "fromId": entry.branch_root_id or entry.parent_id or entry.id,
            "summary": entry.summary,
            **({"usage": _jsonable(entry.usage)} if entry.usage is not None else {}),
            "details": {},
        }
    if entry.type == "custom":
        return {**base, "customType": entry.namespace, "data": entry.data}
    if entry.type == "label":
        return {**base, "targetId": entry.target_id, "label": entry.label}
    if entry.type == "session_info":
        return {**base, "name": entry.title}
    raise AssertionError(f"Unhandled Tau session entry: {entry.type}")


def _tree_wire(entries: tuple[SessionEntry, ...], provider_name: str) -> list[JSONValue]:
    visible = tuple(entry for entry in entries if entry.type != "leaf")
    children: dict[str | None, list[SessionEntry]] = {}
    ids = {entry.id for entry in visible}
    for entry in visible:
        parent = entry.parent_id if entry.parent_id in ids else None
        children.setdefault(parent, []).append(entry)

    def build(entry: SessionEntry) -> dict[str, JSONValue]:
        projected = _entry_wire(entry, provider_name)
        if projected is None:
            raise AssertionError("Leaf entries must be filtered before tree projection")
        return {
            "entry": projected,
            "children": [build(child) for child in children.get(entry.id, [])],
        }

    return [build(entry) for entry in children.get(None, [])]


def _resolve_session_id(session: RpcSession, reference: str) -> str:
    manager = session.session_manager
    if manager is None:
        raise ValueError("Session manager is not available")
    direct = manager.get_session(reference)
    if direct is not None:
        return direct.id
    candidate = Path(reference).expanduser().resolve(strict=False)
    for record in manager.list_sessions():
        if record.path.resolve(strict=False) == candidate:
            return record.id
    raise ValueError(f"Unknown session: {reference}")


def _jsonable(value: object) -> JSONValue:
    if isinstance(value, BaseModel):
        return cast(JSONValue, value.model_dump(mode="json", by_alias=True))
    if is_dataclass(value) and not isinstance(value, type):
        return cast(JSONValue, asdict(value))
    if isinstance(value, Mapping):
        return cast(
            JSONValue,
            {str(key): _jsonable(item) for key, item in value.items()},
        )
    if isinstance(value, (list, tuple)):
        return cast(JSONValue, [_jsonable(item) for item in value])
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return cast(JSONValue, value.model_dump(mode="json", by_alias=True))
    return str(value)


def _finite(value: JSONValue) -> JSONValue:
    """Return `value` with each float that is not a number replaced by None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


async def run_rpc_session(session: CodingSession) -> None:
    """Run RPC mode for an already configured CodingSession."""
    await RpcServer(session).run()
