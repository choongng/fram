"""The loop-side runner: routes adapter events and runs each scope's session.

The host polls each adapter, records every event in its scope, and asks the
scope's `Policy` what the event does. A wake runs the scope's own session, a
`CodingSession` from the host's `InstanceFactory` whose tools are the scope
host's and the host's own (decisions, memory, `hand_off`, and a person's
confined workspace), and nothing else: no extensions and no shell. So a session
can reach its own scope and no other, and no session reads an event from a
scope it was not given. The session keeps the scope's transcript, compacting
it as it grows.

One session per scope, one run at a time per scope, and a cap on runs at
once. An event that wakes a scope while it runs is steered into the run.

It logs at INFO what a person watching the run would want to see: each event,
each wake, each tool a session calls, a tool's error, and the session's last
reply.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import tau_agent
import tau_exec
from tau_agent.events import MessageEndEvent
from tau_agent.messages import (
    AssistantMessage,
    CustomMessage,
    TextContent,
    ToolCall,
    ToolResultMessage,
)
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
    ToolReportedError,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_coding.adapters.envelope import (
    ENVELOPE_TYPE,
    JOB_REPORT_KIND,
    envelope,
    event_ids,
    is_envelope,
)
from tau_coding.adapters.handoff import (
    HANDOFF_KIND,
    HandoffRefused,
    PendingHandoff,
    already_recorded,
    answer_code,
    check_task,
    clear_pending,
    load_pending,
    new_code,
    save_pending,
)
from tau_coding.adapters.instances import InstanceFactory, InstanceRequest
from tau_coding.adapters.logtext import brief
from tau_coding.adapters.memory import MemoryStore
from tau_coding.adapters.policy import (
    DEFAULT_DECISIONS,
    Decision,
    Disposition,
    Drop,
    Policy,
    Record,
    ScopeState,
    SessionPlan,
    Wake,
    WakeMode,
)
from tau_coding.adapters.principals import PrincipalTable, PrincipalTableError
from tau_coding.adapters.reach import ReachRefused, check_reach
from tau_coding.adapters.store import ScopeStore, scope_id
from tau_coding.adapters.workspace import ConfinedWorkspace, WorkspaceRefused, workspace_tools
from tau_coding.paths import TauPaths
from tau_coding.session import CodingSession
from tau_coding.tool_proxy import tool_result
from tau_exec import ModelHints, ToolSpec
from tau_exec.adapters import (
    Adapter,
    AdapterRegistry,
    Audience,
    Grant,
    InboundEvent,
    PrivateScopes,
    ScopeCallContext,
    ScopeHost,
    ScopeRef,
    ScopeRefused,
    text_outcome,
)

_logger = logging.getLogger(__name__)


def _fram_dirs() -> tuple[Path, ...]:
    """Where Fram and its Python run from, which no workspace may overlap.

    The installed packages' directory, and for a source checkout the project
    holding it (its tests, scripts and virtual environment run too); the
    interpreter's prefixes, where a `.pth` file runs at every start; and
    Fram's own home and the agents' resources directory, whose extensions and
    skills it loads.
    """
    dirs: set[Path] = {Path(sys.prefix), Path(sys.base_prefix)}
    paths = TauPaths()
    dirs.update({paths.home, paths.agents_home})
    for module in (tau_agent, tau_exec):
        if module.__file__ is None:
            raise WorkspaceRefused(f"cannot tell where {module.__name__} is installed")
        installed = Path(module.__file__).resolve().parent.parent
        dirs.add(installed)
        project = next(
            (parent for parent in installed.parents if (parent / "pyproject.toml").exists()),
            None,
        )
        if project is not None and installed.name == "src":
            dirs.add(project)
    return tuple(dirs)


def confined_workspace(path: Path, *, store_root: Path, principals_path: Path) -> ConfinedWorkspace:
    """`path` as a confined workspace, refused if it overlaps what Fram runs or keeps.

    Raises `WorkspaceRefused` for a path inside (or holding) the host's store,
    its principals file, or Fram's own directories.
    """
    return ConfinedWorkspace(path, forbidden=(store_root, principals_path, *_fram_dirs()))


class SharedFeed(Protocol):
    """A shared instance, as the host feeds it: every scope of its adapters
    goes into one session (`shared.py`)."""

    async def offer(self, event: InboundEvent) -> None:
        """Deliver `event`, which its policy wakes for."""
        ...

    def record(self, event: InboundEvent) -> None:
        """Keep `event` for its scope's next delivery."""
        ...

    async def resume(self) -> None:
        """Deliver what a stopped run left unfinished."""
        ...

    async def wait_idle(self) -> None: ...

    async def aclose(self) -> None: ...


class ScopeHostMismatch(RuntimeError):
    """An adapter returned a scope host for a different scope than was asked."""


@dataclass(slots=True)
class _Run:
    mode: WakeMode
    session: CodingSession | None = None
    rewake: WakeMode | None = None
    task: asyncio.Task[None] | None = None
    read_backlog: bool = False
    wake: int = 0
    audience: Audience | None = None
    delivered: dict[str, InboundEvent] = field(default_factory=dict)
    """The events this run has delivered, by envelope id, steered ones included."""

    def deliver(self, events: Sequence[InboundEvent], mode: WakeMode) -> CustomMessage:
        """The envelope of `events`, numbered on from those this run delivered."""
        first = len(self.delivered) + 1
        ids = event_ids(self.wake, first, len(events))
        self.delivered.update(zip(ids, events, strict=True))
        message = envelope(events, mode, wake=self.wake, first=first)
        return message

    def delivered_by(self, message: CustomMessage) -> list[InboundEvent]:
        """The events `message`, an envelope of this run, delivered."""
        details = message.details
        ids = details.get("ids") if isinstance(details, dict) else None
        if not isinstance(ids, list):
            return []
        return [
            self.delivered[key] for key in ids if isinstance(key, str) and key in self.delivered
        ]


@dataclass(frozen=True, slots=True)
class RunFailure:
    """A run that raised, failed or was refused, kept for whoever watches the host."""

    ref: ScopeRef
    error: BaseException


def scope_agent_tool(host: ScopeHost, spec: ToolSpec, hints: Callable[[], ModelHints]) -> AgentTool:
    """The `AgentTool` that calls `spec`'s tool on one scope host."""

    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> AgentToolResult:
        del on_update
        if signal is not None and signal.is_cancelled():
            raise ToolReportedError(tool_result(text_outcome("cancelled", is_error=True)))
        ctx = ScopeCallContext(tool_call_id=tool_call_id, hints=hints())
        outcome = await host.call_tool(spec.name, arguments, ctx)
        if outcome.is_error:
            raise ToolReportedError(tool_result(outcome))
        return tool_result(outcome)

    return AgentTool(
        name=spec.name,
        label=spec.label,
        description=spec.description,
        parameters=dict(spec.parameters),  # type: ignore[arg-type]
        execute_fn=execute,
        prompt_snippet=spec.prompt_snippet,
        prompt_guidelines=tuple(spec.prompt_guidelines),
        execution_mode=spec.execution_mode,
    )


_HANDOFF_REFUSED = "That request cannot be handed off."
"""The one refusal of `hand_off`, so a channel cannot learn who the table knows."""

_HANDOFF_DESCRIPTION = (
    "Hand a request off to its sender's own conversation with you, where they "
    "will be asked to confirm it, for work that needs their own access and must "
    "not be done here. `message` is the id of the event that asked; `task` is "
    "your one-line reading of the request, which they will see."
)


_DECISION_TEXT: dict[Decision, tuple[Disposition, str]] = {
    "engage": ("engaged", "Take this on: later events here will wake you."),
    "decline": ("declined", "Leave this alone: later events here will not wake you."),
    "close": ("closed", "Mark this finished: later events here will not wake you."),
}


class AdapterHost:
    """Routes the events of a registry's adapters, and runs scope sessions."""

    def __init__(
        self,
        registry: AdapterRegistry,
        policies: Mapping[str, Policy],
        store: ScopeStore,
        *,
        instances: InstanceFactory,
        max_concurrent: int = 4,
        principals_path: Path | None = None,
        workspaces: Mapping[str, Path] | None = None,
        shared: Mapping[str, SharedFeed] | None = None,
    ) -> None:
        missing = [adapter.name for adapter in registry if adapter.name not in policies]
        if missing:
            raise ValueError(f"no policy for adapter(s): {', '.join(missing)}")
        names = {adapter.name for adapter in registry}
        unknown = sorted(name for name in workspaces or {} if name not in names)
        if unknown:
            raise ValueError(f"a workspace for no adapter: {', '.join(unknown)}")
        unknown = sorted(name for name in shared or {} if name not in names)
        if unknown:
            raise ValueError(f"a shared instance for no adapter: {', '.join(unknown)}")
        both = sorted(set(shared or {}) & set(workspaces or {}))
        if both:
            # A shared instance's workspace is its type's, not an adapter's.
            raise ValueError(f"a workspace for a shared adapter: {', '.join(both)}")
        self._registry = registry
        self._policies = dict(policies)
        self.store = store
        self._instances = instances
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._principals_path = principals_path or store.root / "principals.toml"
        # The operator's grant of a directory to every scope of an adapter,
        # whoever its audience: for an adapter whose every writer is trusted.
        self._workspaces = dict(workspaces or {})
        for path in self._workspaces.values():
            # Refused now, not at each run: the operator is here to see why.
            self._confined(path)
        self._runs: dict[str, _Run] = {}
        self._shared = dict(shared or {})
        self.failures: list[RunFailure] = []

    # Events.

    async def poll_once(self) -> int:
        """Poll every adapter once and route what it reports. Returns the count."""
        count = 0
        loop = asyncio.get_running_loop()
        saves: list[asyncio.Future[None]] = []
        try:
            for adapter in self._registry:
                before = self.store.cursor(adapter.name)
                events, cursor = await adapter.poll(before)
                for event in events:
                    if event.scope.adapter != adapter.name:
                        _logger.warning("adapter %r reported an event for %r", adapter.name, event)
                        continue
                    await self.dispatch(event)
                    count += 1
                # Saved once the events are recorded, so a crash re-reads them,
                # and only when it moved. A save waits for the disk, which can
                # take seconds on a busy machine, so it is done in a thread.
                if cursor != before:
                    saves.append(
                        loop.run_in_executor(None, self.store.save_cursor, adapter.name, cursor)
                    )
        finally:
            # Waited for together at the end, so that a run shared by several
            # adapters starts with what all of them reported.
            if saves:
                await asyncio.shield(asyncio.gather(*saves))
        return count

    def principals(self) -> PrincipalTable:
        """The correlation table, read afresh, so that an edit takes effect."""
        return PrincipalTable.load(self._principals_path)

    def scope_state(self, ref: ScopeRef) -> ScopeState:
        """What the policy sees of `ref`.

        It names no sender's principal or roles: a scope is planned as itself,
        whoever spoke in it last, so a run is the same whoever's messages it
        carries, and one steered into it cannot change what it may do.
        """
        record = self.store.load(ref)
        return ScopeState(
            ref=ref,
            disposition=record.disposition,
            title=record.title,
            backlog=tuple(self.store.backlog(ref)),
        )

    async def dispatch(self, event: InboundEvent) -> None:
        """Route one event to its scope."""
        ref = event.scope
        if event.kind in (HANDOFF_KIND, JOB_REPORT_KIND):
            _logger.warning("adapter %r reported a %s itself; dropped", ref.adapter, event.kind)
            return
        policy = self._policies[ref.adapter]
        if event.title and self.store.load(ref).title != event.title:
            self.store.update(ref, title=event.title)
        # An event with no words, such as a card moved, is logged by its kind.
        _logger.info("%s: %s", self._label(ref), brief(event.text) or f"[{event.kind}]")
        instance = self._shared.get(ref.adapter)
        if instance is not None:
            # One session holds every scope: no triage, hand-offs or runs.
            route = policy.route(event, self.scope_state(ref))
            if isinstance(route, Record):
                instance.record(event)
            elif isinstance(route, Wake):
                await instance.offer(event)
            return
        if await self._confirm_handoff(event):
            return
        route = policy.route(event, self.scope_state(ref))
        if isinstance(route, Drop):
            return
        if isinstance(route, Record):
            self.store.append_backlog(event)
            return
        assert isinstance(route, Wake)
        self._wake(ref, (event,), route.mode)

    def report(self, ref: ScopeRef, text: str, *, job: str) -> None:
        """Wake `ref` engaged with a delegated job's report.

        It is kept in the scope's backlog like an adapter's event, so a crash
        before its envelope is saved delivers it at the next start.
        """
        if ref.adapter in self._shared:
            raise ValueError(
                f"{ref.adapter!r} feeds a shared instance, which takes its own reports"
            )
        event = InboundEvent(
            scope=ref,
            kind=JOB_REPORT_KIND,
            text=text,
            details={"job": job},
            title=self.store.load(ref).title,
        )
        self._wake(ref, (event,), "engaged")

    def _wake(self, ref: ScopeRef, events: Sequence[InboundEvent], mode: WakeMode) -> None:
        """Record `events` and deliver them together, in a new run or the live one."""
        for event in events:
            self.store.append_backlog(event)
        run = self._runs.get(scope_id(ref))
        if run is None:
            self._start(ref, mode)
        elif run.session is not None and run.session.can_queue_messages:
            # Kept in the backlog until their envelope is in the transcript,
            # so a crash before then delivers them on the next wake.
            message = run.deliver(events, mode)
            assert isinstance(message.details, dict) and isinstance(message.content, str)
            message.details["steered"] = True
            run.session.queue_steering_message(
                message.content, custom_type=ENVELOPE_TYPE, details=message.details
            )
        elif run.read_backlog:
            # One past steering gets another wake for these events.
            run.rewake = "engaged" if "engaged" in (run.rewake, mode) else run.rewake or mode
        elif mode == "engaged" and run.mode != "engaged":
            # A run that has not read the backlog yet will deliver them, and
            # must do so engaged.
            run.mode = mode
            self.store.update(ref, mode=mode)

    async def _confirm_handoff(self, event: InboundEvent) -> bool:
        """Deliver the scope's pending hand-off if `event` confirms it.

        True if the event was the user's answer to it: the confirmation, or a
        `yes <code>` with a stale code, which is answered and not routed, so
        the scope's robot never acts on a request the user did not confirm.
        """
        ref = event.scope
        pending = load_pending(self.store, ref)
        if pending is None or not pending.from_user(event):
            return False
        expired = pending.expired(time.time())
        if expired:
            clear_pending(self.store, ref, pending.code)
        if expired or not pending.confirmed_by(event):
            if answer_code(event) is None:
                return False
            await self._notify(ref, "That code is not the latest request's, or it has expired.")
            return True
        run = self._runs.get(scope_id(ref))
        if run is not None and run.audience is not None and not _alone(run.audience, pending.user):
            _logger.warning("dropped a hand-off to %r: its audience is not its user", ref)
            clear_pending(self.store, ref, pending.code)
            return True
        # The hand-off's event is recorded before the pending file goes. A
        # crash between the two leaves both, and the reply, read again, finds
        # the event in the backlog or, once a resumed run delivered it, in
        # the transcript.
        events: tuple[InboundEvent, ...] = (event,)
        if not await already_recorded(self.store, ref, pending.code):
            events = (pending.event(ref), event)
        self._wake(ref, events, "engaged")
        clear_pending(self.store, ref, pending.code)
        return True

    async def _notify(self, ref: ScopeRef, text: str) -> None:
        adapter = self._registry.get(ref.adapter)
        if not isinstance(adapter, PrivateScopes):
            return
        try:
            await adapter.send(ref, text)
        except Exception:
            _logger.exception("could not tell %r about its hand-off", ref)

    async def resume_unfinished(self) -> None:
        """Wake again each scope whose last run did not finish."""
        for instance in self._instances_shared():
            await instance.resume()
        for adapter in self._registry:
            if adapter.name in self._shared:
                continue
            for record in self.store.unfinished(adapter.name):
                if scope_id(record.ref) not in self._runs:
                    mode: WakeMode = record.mode or (
                        "triage" if record.disposition == "new" else "engaged"
                    )
                    self._start(record.ref, mode)

    def _instances_shared(self) -> list[SharedFeed]:
        """Each shared instance once, though several adapters feed it."""
        found: list[SharedFeed] = []
        for instance in self._shared.values():
            if all(instance is not other for other in found):
                found.append(instance)
        return found

    async def wait_idle(self) -> None:
        """Wait until no scope is running, including runs that others start."""
        while True:
            for instance in self._instances_shared():
                await instance.wait_idle()
            if not self._runs:
                return
            tasks = [run.task for run in self._runs.values() if run.task is not None]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def aclose(self) -> None:
        """Stop every run, and wait for each to close its session and scope.

        A stopped run stays unfinished, so the next start resumes it.
        """
        while self._runs:
            tasks = [run.task for run in self._runs.values() if run.task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for instance in self._instances_shared():
            await instance.aclose()

    async def serve(self, interval: float) -> None:
        """Resume unfinished runs, then poll every `interval` seconds, forever."""
        await self.resume_unfinished()
        while True:
            try:
                await self.poll_once()
            except Exception:
                _logger.exception("polling adapters failed")
            await asyncio.sleep(interval)

    # Runs.

    def _start(self, ref: ScopeRef, mode: WakeMode) -> None:
        key = scope_id(ref)
        run = _Run(mode=mode)
        self._runs[key] = run
        # Marked before the cursor is saved, so a run still waiting for the
        # semaphore when the process stops is resumed.
        self.store.update(ref, unfinished=True, mode=mode)
        run.task = asyncio.create_task(self._run_and_chain(ref, run))

    async def _run_and_chain(self, ref: ScopeRef, run: _Run) -> None:
        try:
            await self._run(ref, run)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            _logger.exception("run of %r failed", ref)
            self.failures.append(RunFailure(ref, error))
        finally:
            key = scope_id(ref)
            if self._runs.get(key) is run:
                del self._runs[key]
            if run.rewake is not None and not asyncio.current_task().cancelling():  # type: ignore[union-attr]
                self._start(ref, run.rewake)

    async def _run(self, ref: ScopeRef, run: _Run) -> None:
        async with self._semaphore:
            adapter = self._registry.get(ref.adapter)
            policy = self._policies[ref.adapter]
            state = self.scope_state(ref)
            run.read_backlog = True
            plan = policy.plan(state, run.mode)
            record = self.store.load(ref)
            wake = record.wakes + 1
            run.wake = wake
            self.store.update(ref, unfinished=True, wakes=wake)
            try:
                scope_host = await adapter.open_scope(ref, plan.grant)
            except ScopeRefused:
                _logger.warning("adapter %r refused scope %r", ref.adapter, ref.key)
                self.store.update(ref, unfinished=False)
                return
            try:
                if scope_host.ref != ref:
                    raise ScopeHostMismatch(f"asked for {ref}, given {scope_host.ref}")
                try:
                    # Read once, so one decision is made from one table.
                    table = self.principals()
                    check_reach(plan.grant, scope_host, table)
                    workspace = (
                        self._workspace(ref, scope_host.audience, table) if plan.workspace else None
                    )
                except (ReachRefused, WorkspaceRefused, PrincipalTableError) as error:
                    # The policy asked for more than this audience may see;
                    # running it again would not change that.
                    _logger.warning("refused a run of %r: %s", ref, error)
                    self.failures.append(RunFailure(ref, error))
                    self.store.update(ref, unfinished=False)
                    return
                run.audience = scope_host.audience
                backlog = self._checked_handoffs(ref, state.backlog, scope_host.audience)
                failed = await self._run_session(
                    ref, run, plan, backlog, scope_host, wake, workspace
                )
            finally:
                await scope_host.close()
            if failed is not None:
                # The model or provider failed: leave the run unfinished, so
                # it is run again when the host starts.
                _logger.warning("run of %r failed: %s", ref, failed)
                self.failures.append(RunFailure(ref, RuntimeError(failed)))
                return
            if run.mode == "triage" and self.store.load(ref).disposition == "new":
                self.store.update(ref, disposition="declined")
            self.store.update(ref, unfinished=False)

    def _workspace(
        self, ref: ScopeRef, audience: Audience, table: PrincipalTable
    ) -> ConfinedWorkspace:
        """The adapter's workspace, or else the one person `audience` is, if the table gives one."""
        granted = self._workspaces.get(ref.adapter)
        if granted is not None:
            return self._confined(granted)
        found = table.audience(ref.adapter, audience.members)
        if found is None or len(found) != 1:
            raise WorkspaceRefused(f"audience {audience.key!r} is not one known person")
        (principal_id,) = found
        principal = table.get(principal_id)
        if principal is None or principal.workspace is None:
            raise WorkspaceRefused(f"{principal_id!r} has no workspace")
        return self._confined(principal.workspace)

    def _confined(self, path: Path) -> ConfinedWorkspace:
        return confined_workspace(
            path, store_root=self.store.root, principals_path=self._principals_path
        )

    def _checked_handoffs(
        self, ref: ScopeRef, backlog: Sequence[InboundEvent], audience: Audience
    ) -> Sequence[InboundEvent]:
        """`backlog` without any hand-off for someone other than the audience alone."""
        wrong = [
            event
            for event in backlog
            if event.kind == HANDOFF_KIND
            and (event.sender is None or not _alone(audience, event.sender.user))
        ]
        if not wrong:
            return backlog
        _logger.warning("dropped %d hand-off(s) to %r: not its audience", len(wrong), ref)
        self.failures.append(RunFailure(ref, HandoffRefused("a hand-off for another audience")))
        self.store.remove_backlog(ref, wrong)
        return [event for event in backlog if event not in wrong]

    def _label(self, ref: ScopeRef) -> str:
        """`ref` for a log line: its adapter and title, or the start of its key."""
        return brief(f"{ref.adapter}/{self.store.load(ref).title or ref.key[:12]}", 60)

    def _log_message(self, label: str, message: object) -> None:
        if isinstance(message, AssistantMessage):
            calls = [block for block in message.content if isinstance(block, ToolCall)]
            for call in calls:
                _logger.info(
                    "%s: calls %s %s", label, brief(call.name, 60), brief(str(call.arguments))
                )
            text = "".join(b.text for b in message.content if isinstance(b, TextContent))
            if message.stop_reason == "error":
                _logger.warning(
                    "%s: the model failed: %s", label, brief(message.error_message or "")
                )
            elif not calls and text.strip():
                _logger.info("%s: says %s", label, brief(text))
        elif isinstance(message, ToolResultMessage) and message.is_error:
            text = "".join(b.text for b in message.content if isinstance(b, TextContent))
            name = brief(message.tool_name, 60)
            _logger.warning("%s: %s failed: %s", label, name, brief(text))

    async def _run_session(
        self,
        ref: ScopeRef,
        run: _Run,
        plan: SessionPlan,
        backlog: Sequence[InboundEvent],
        scope_host: ScopeHost,
        wake: int,
        workspace: ConfinedWorkspace | None,
    ) -> str | None:
        """Run one wake; return why, if it ended on a model or provider error."""
        tools = [
            scope_agent_tool(scope_host, spec, lambda: self._instances.hints(ref))
            for spec in scope_host.tool_specs()
        ]
        decisions = DEFAULT_DECISIONS[run.mode] if plan.decisions is None else plan.decisions
        tools.extend(self._decision_tool(ref, decision) for decision in decisions)
        if plan.memory:
            tools.extend(MemoryStore(self.store.root, ref.adapter, scope_host.audience).tools())
        if plan.hand_off:
            tools.append(self._hand_off_tool(ref, run, plan.hand_off))
        if workspace is not None:
            tools.extend(workspace_tools(workspace))
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names):
            raise ValueError(f"scope {ref} offers a tool name twice: {names}")

        session = await self._instances.open(
            InstanceRequest(
                ref=ref,
                session_id=scope_id(ref),
                plan=plan,
                tools=tuple(tools),
                storage=self.store.transcript(ref),
            )
        )
        first = run.deliver(backlog, run.mode)
        failed: str | None = None
        run.session = session
        label = self._label(ref)
        _logger.info("%s: woke a session (%s)", label, run.mode)
        try:
            assert isinstance(first.content, str) and isinstance(first.details, dict)
            async for event in session.prompt(
                first.content, custom_type=ENVELOPE_TYPE, details=first.details, prepared=True
            ):
                if not isinstance(event, MessageEndEvent):
                    continue
                message = event.message
                self._log_message(label, message)
                if isinstance(message, AssistantMessage):
                    failed = (
                        (message.error_message or "the model failed")
                        if message.stop_reason == "error"
                        else None
                    )
                elif isinstance(message, CustomMessage) and is_envelope(message):
                    # The session saves a message before it passes the
                    # message on, so these events are in the transcript.
                    self.store.remove_backlog(ref, run.delivered_by(message))
        finally:
            run.session = None
            try:
                # Steered events the run never read are still in the backlog;
                # another wake delivers them.
                if session.clear_queued_messages().steering:
                    run.rewake = run.rewake or run.mode
            finally:
                await session.aclose()
        _logger.info("%s: the session's turn is over", label)
        return failed

    def _hand_off_tool(self, ref: ScopeRef, run: _Run, kinds: frozenset[str]) -> AgentTool:
        handed: set[str] = set()

        async def execute(
            tool_call_id: str,
            arguments: Mapping[str, JSONValue],
            signal: ToolCancellationToken | None = None,
            on_update: ToolUpdateCallback | None = None,
        ) -> AgentToolResult:
            del tool_call_id, signal, on_update
            try:
                task = check_task(arguments.get("task"))
            except ValueError as error:
                raise ToolReportedError(
                    tool_result(text_outcome(str(error), is_error=True))
                ) from None
            message = arguments.get("message")
            try:
                if not isinstance(message, str) or message in handed:
                    raise HandoffRefused(f"{message!r} is not an id, or was handed off")
                await self._hand_off(ref, run, kinds, message, task)
            except HandoffRefused as error:
                _logger.warning("refused a hand-off from %r: %s", ref, error)
                raise ToolReportedError(
                    tool_result(text_outcome(_HANDOFF_REFUSED, is_error=True))
                ) from None
            except Exception:
                # An adapter's or the table's own error would say why.
                _logger.exception("a hand-off from %r failed", ref)
                raise ToolReportedError(
                    tool_result(text_outcome(_HANDOFF_REFUSED, is_error=True))
                ) from None
            handed.add(message)
            return AgentToolResult(
                content=[
                    TextContent(
                        text="They have been asked to confirm it in their own conversation."
                    )
                ]
            )

        return AgentTool(
            name="hand_off",
            label="hand off",
            description=_HANDOFF_DESCRIPTION,
            parameters={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "The id of the event."},
                    "task": {"type": "string", "description": "One line, your reading of it."},
                },
                "required": ["message", "task"],
            },
            execute_fn=execute,
        )

    async def _hand_off(
        self, ref: ScopeRef, run: _Run, kinds: frozenset[str], message: str, task: str
    ) -> None:
        """Save a hand-off of `message` on its sender's own scope, and ask them there."""
        event = run.delivered.get(message)
        if event is None:
            raise HandoffRefused(f"{message!r} was not delivered by this run")
        if event.kind not in kinds:
            raise HandoffRefused(f"{event.kind!r} events may not be handed off")
        if event.sender is None:
            raise HandoffRefused("the event has no sender")
        user = event.sender.user
        known = self.principals().audience(ref.adapter, frozenset({user}))
        if known is None or len(known) != 1:
            raise HandoffRefused("the table does not know the sender as one person")
        adapter = self._registry.get(ref.adapter)
        if not isinstance(adapter, PrivateScopes):
            raise HandoffRefused(f"adapter {ref.adapter!r} has no private scopes")
        private = await adapter.private_scope(user)
        if private is None or private.adapter != ref.adapter or private == ref:
            raise HandoffRefused(f"no private scope for the sender, given {private!r}")
        await self._check_private(adapter, private, user)
        pending = PendingHandoff(
            code=new_code(),
            user=user,
            display=event.sender.display,
            source=ref,
            source_title=self.store.load(ref).title,
            text=event.text,
            task=task,
            created=time.time(),
        )
        save_pending(self.store, private, pending)
        try:
            await adapter.send(private, pending.question())
        except Exception as error:
            clear_pending(self.store, private, pending.code)
            raise HandoffRefused(f"sending the question failed: {error!r}") from error

    async def _check_private(self, adapter: Adapter, private: ScopeRef, user: str) -> None:
        """Refuse `private` unless the adapter opens it for `user` alone."""
        try:
            scope_host = await adapter.open_scope(private, Grant())
        except ScopeRefused as error:
            raise HandoffRefused("the adapter refused the private scope") from error
        try:
            if scope_host.ref != private or not _alone(scope_host.audience, user):
                raise HandoffRefused("the private scope is not the sender's alone")
        finally:
            await scope_host.close()

    def _decision_tool(self, ref: ScopeRef, decision: Decision) -> AgentTool:
        disposition, description = _DECISION_TEXT[decision]
        parameters: dict[str, JSONValue] = {"type": "object", "properties": {}}
        if decision == "decline":
            parameters = {
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "Why, briefly."}},
            }

        async def execute(
            tool_call_id: str,
            arguments: Mapping[str, JSONValue],
            signal: ToolCancellationToken | None = None,
            on_update: ToolUpdateCallback | None = None,
        ) -> AgentToolResult:
            del tool_call_id, signal, on_update
            self.store.update(ref, disposition=disposition)
            reason = arguments.get("reason")
            details: dict[str, JSONValue] = {"disposition": disposition}
            if isinstance(reason, str) and reason:
                details["reason"] = reason
            return AgentToolResult(
                content=[TextContent(text=f"This scope is now {disposition}.")], details=details
            )

        return AgentTool(
            name=decision,
            label=decision,
            description=description,
            parameters=parameters,
            execute_fn=execute,
        )


def _alone(audience: Audience, user: str) -> bool:
    """Whether `audience` is the adapter's user `user`, and no one else."""
    return audience.members == frozenset({user})


__all__ = [
    "AdapterHost",
    "RunFailure",
    "ScopeHostMismatch",
    "SharedFeed",
    "confined_workspace",
    "scope_agent_tool",
]
