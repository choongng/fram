"""Child sessions an extension starts, observes, controls and resumes.

A child is a `CodingSession` of its own, loaded in this process the way
`tau-subagents` loads one (`CodingSession.load` with the parent's executor,
`allowed_tool_names`, `max_turns`), but behind an interface that hands across
only plain data, so that a child could later run in another process without
its callers changing:

- what a child is given is a `ChildSpec`;
- the parent observes it only through its events and its `ChildResult`;
- the parent controls it only by `cancel`, `steer`, and resuming it by id;
- its session is a JSONL file, which `resume_child` continues.

What a child's extensions can know of their launch is a `ChildLaunch`: the
spec's `data`, the parent's session id, and the tool env the child was given.
While a child loads, `current_child_load` names it, in the task that loads it
and nowhere else.

Children do not outlive their parent: closing, reloading or replacing the
parent session cancels and closes the children still running, and those still
loading, first, and refuses new ones until it is done.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from tau_agent.events import AgentStartEvent, MessageEndEvent
from tau_agent.messages import AssistantMessage, Usage, sum_usage
from tau_agent.types import JSONValue
from tau_coding.events import CodingSessionEvent
from tau_coding.project_trust import workspace_project_path
from tau_coding.reasoning_guard import parse_reasoning_guard
from tau_coding.thinking import normalize_thinking_level
from tau_exec import ForkedWorkspace, Workspace

if TYPE_CHECKING:
    from tau_coding.extensions.providers import CreatedModelProvider
    from tau_coding.session import CodingSession

_logger = logging.getLogger(__name__)

#: The custom-entry namespace under which a parent session records each child.
CHILD_ENTRY_NAMESPACE = "tau:child"

#: How many of a child's events are kept for a reader that has not taken them.
#: Past this the oldest is dropped (and counted in `ChildHandle.dropped_events`),
#: so a slow reader, or none, never holds the child up or grows without bound.
CHILD_EVENT_BUFFER = 1000

#: How long closing the parent waits for a cancelled child to stop by itself
#: before its task is cancelled. Longer than a tool call takes to answer its
#: cancel (`tool_proxy.CANCEL_GRACE_SECONDS`).
CHILD_CLOSE_GRACE_SECONDS = 10.0

#: How long closing the parent then waits for a child whose run it cancelled,
#: or a child still loading it cancelled, before it goes on without it.
CHILD_HARD_CANCEL_SECONDS = 10.0

_CANCELLED = "the child was cancelled before it stopped by itself"


@dataclass(frozen=True, slots=True)
class ChildSpec:
    """What a child session is given. Plain data, so it could cross a process.

    `provider`, `model` and `thinking` default to the parent's. `cwd` gives the
    child a workspace of its own over that directory; without it the child
    acts on the parent's workspace, through the parent's executor. `fork`
    ``"worktree"`` gives it a git worktree of the parent's workspace instead,
    whose changes are saved on a branch when the child ends. `cwd` and `fork`
    exclude each other.

    `data` is a JSON object the child's extensions read as `tau.launch_data`.
    It is free-form, one object for all of them; by convention an extension
    keeps its own part under its name. `tool_env` is added to the tool env
    the child inherits from the parent, and wins over it and over what the
    child's own extensions set. `bash_timeout` is the seconds a model's
    `bash` call gets when it names none, and `reasoning_guard` is the guard's
    setting as ``--reasoning-guard`` spells it (``"on"``, ``"off"``, or a
    budget in characters); both default to the parent's. With
    `session_start`, the child's extensions get `session_start` with reason
    ``"child"`` before its run begins, each time it is started or resumed.

    `data` and `tool_env` are recorded in the parent's session file, for
    `resume_child`; do not put secrets in them.
    """

    prompt: str
    append_system_prompt: str | None = None
    provider: str | None = None
    model: str | None = None
    thinking: str | None = None
    max_turns: int | None = None
    allowed_tool_names: frozenset[str] | None = None
    cwd: str | None = None
    fork: Literal["worktree"] | None = None
    data: Mapping[str, JSONValue] | None = None
    tool_env: Mapping[str, str] = field(default_factory=dict)
    bash_timeout: float | None = None
    reasoning_guard: str | None = None
    session_start: bool = False

    def __post_init__(self) -> None:
        if self.fork not in (None, "worktree"):
            raise ValueError(f"unknown fork kind: {self.fork!r}")
        if self.fork is not None and self.cwd is not None:
            raise ValueError("a child is given either a cwd or a fork, not both")
        if self.max_turns is not None and self.max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        if self.data is not None:
            if not isinstance(self.data, Mapping):
                raise ValueError("data must be a JSON object")
            try:
                json.dumps(self.data, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"data must be JSON-serialisable: {exc}") from exc
        for name, value in self.tool_env.items():
            if not isinstance(name, str) or not name or not isinstance(value, str):
                raise ValueError("tool_env maps variable names to string values")
        if self.bash_timeout is not None and not (
            math.isfinite(self.bash_timeout) and self.bash_timeout > 0
        ):
            raise ValueError("bash_timeout must be a positive number of seconds")
        if self.reasoning_guard is not None:
            parse_reasoning_guard(self.reasoning_guard)


@dataclass(frozen=True, slots=True)
class ChildLaunch:
    """What a session started as a child is told of its launch. Plain data.

    `inherited_tool_env` is the parent's tool env when the child was loaded,
    and `tool_env` the spec's additions, which win over it and over what the
    child's own extensions set.
    """

    parent_session_id: str | None
    data: Mapping[str, JSONValue] | None = None
    inherited_tool_env: Mapping[str, str] = field(default_factory=dict)
    tool_env: Mapping[str, str] = field(default_factory=dict)
    session_start: bool = False

    def launch_data(self) -> dict[str, JSONValue] | None:
        """A copy of `data`, so that a reader cannot change what another reads."""
        if self.data is None:
            return None
        copied: dict[str, JSONValue] = json.loads(json.dumps(self.data))
        return copied


@dataclass(frozen=True, slots=True)
class ChildLoad:
    """Which child session the running task is loading. Plain data.

    `parent_session_id` is the id of the session that starts or resumes the
    child, and `child_id` the child's, which is its session id too.
    """

    parent_session_id: str | None
    child_id: str


#: Each task loading a child, while it runs, to the child it loads.
_LOADS: dict[asyncio.Task[Any], ChildLoad] = {}


def current_child_load() -> ChildLoad | None:
    """Name the child session the running task loads, or None outside one.

    `start_child` and `resume_child` load each child in a task of its own,
    which ends when the load does; a child's extensions run their
    `setup_loop` in it. So what is bound there, such as a context variable
    set from `setup_loop`, reaches what the load starts and nothing after it.
    This is None in any other task, a task the load task starts included, and
    while a session an extension builds itself with `CodingSession.load` loads.
    """
    try:
        task = asyncio.current_task()
    except RuntimeError:
        return None
    return None if task is None else _LOADS.get(task)


@dataclass(frozen=True, slots=True)
class ChildResult:
    """How a child's run ended. Plain data.

    `stop_reason` is the last assistant message's (``"stop"``, ``"length"``,
    ``"error"``, ``"aborted"``), ``"error"`` when the run raised, and
    ``"aborted"`` when it was cancelled before it began. `error` says what
    went wrong, if anything did. `usage` is the sum over the run's assistant
    messages. `fork_ref` names the branch a worktree child's changes were
    saved on, if it changed anything. `dropped_events` is how many of the
    run's events were dropped unread (see `ChildHandle.events`).
    """

    child_id: str
    final_text: str
    stop_reason: str
    usage: Usage
    session_path: str
    error: str | None = None
    fork_ref: str | None = None
    dropped_events: int = 0


class _EventBuffer:
    """A bounded queue of one child's events, for one reader.

    `put` never waits: past `limit` it drops the oldest event and counts it.
    """

    def __init__(self, limit: int) -> None:
        self._items: deque[CodingSessionEvent] = deque()
        self._limit = limit
        self._ready = asyncio.Event()
        self._ended = False
        self.dropped = 0

    def put(self, event: CodingSessionEvent) -> None:
        if len(self._items) >= self._limit:
            self._items.popleft()
            self.dropped += 1
        self._items.append(event)
        self._ready.set()

    def end(self) -> None:
        self._ended = True
        self._ready.set()

    async def stream(self) -> AsyncIterator[CodingSessionEvent]:
        while True:
            while self._items:
                yield self._items.popleft()
            if self._ended:
                return
            self._ready.clear()
            await self._ready.wait()


class ChildHandle:
    """A hold on one run of a child session.

    The run goes on whether or not the handle is kept: a dropped handle loses
    only the view of it, and `resume_child` with its `id` continues the
    conversation later from its session file.
    """

    def __init__(
        self,
        child_id: str,
        session: CodingSession,
        session_path: Path,
        fork: ForkedWorkspace | None,
        *,
        session_start: bool = False,
    ) -> None:
        self._id = child_id
        self._session_start = session_start
        self._session = session
        self._session_path = session_path
        self._fork = fork
        self._buffer = _EventBuffer(CHILD_EVENT_BUFFER)
        self._cancel_requested = False
        self._finished = False
        self._task: asyncio.Task[ChildResult] | None = None
        self._run_task: asyncio.Task[_RunOutcome] | None = None

    @property
    def id(self) -> str:
        """The child's session id, which is also what `resume_child` takes."""
        return self._id

    @property
    def events(self) -> AsyncIterator[CodingSessionEvent]:
        """The child's events, in order, ending when its run ends.

        They are what `CodingSession.prompt` yields: the agent's events, with
        `agent_end` as the session's, and the session's own signals. They are
        kept from the start of the run until read, so a reader that starts
        late misses nothing, unless more than `CHILD_EVENT_BUFFER` wait unread:
        then the oldest are dropped, and counted in `dropped_events`. The child
        never waits for a reader. There is one stream: an event one iteration
        took is not seen by another.
        """
        return self._buffer.stream()

    @property
    def dropped_events(self) -> int:
        """How many events were dropped because nobody read them in time."""
        return self._buffer.dropped

    @property
    def done(self) -> bool:
        """Whether the run has ended and its result is ready."""
        return self._finished

    def steer(self, text: str) -> bool:
        """Queue `text` as a steering message for the child's next turn.

        Returns False, and queues nothing, once the run has ended.
        """
        if self._finished:
            return False
        self._session.queue_steering_message(text)
        return True

    def cancel(self) -> None:
        """Ask the run to stop. Cooperative, and returns at once.

        The child stops at its next turn or tool boundary, and `wait` then
        reports ``"aborted"``. A tool running in the executor has its cancel
        signal set, so `bash` kills its command, and a tool that does not
        answer it is abandoned (see `tau_coding.tool_proxy`). `write` and
        `edit` are left to finish.
        """
        self._cancel_requested = True
        self._session.cancel()

    async def wait(self) -> ChildResult:
        """Wait for the run to end and return how it did.

        Cancelling the caller does not cancel the child.
        """
        assert self._task is not None
        return await asyncio.shield(self._task)

    async def _close_unstarted(self) -> None:
        try:
            await self._session.aclose()
        finally:
            if self._fork is not None:
                await self._fork.discard()

    def _start(self, prompt: str, on_done: ChildSessions) -> None:
        self._task = asyncio.get_running_loop().create_task(
            self._run(prompt, on_done), name=f"tau-child-{self._id}"
        )

    async def _stop(self, grace: float, hard_grace: float) -> None:
        """Cancel the run; past `grace` seconds, cancel its task, and wait `hard_grace`.

        Only the run is cancelled hard, never the child's close, which goes on
        so that the session is closed and a fork concluded or discarded, and
        `wait` gets a result.
        """
        task = self._task
        if task is None or task.done():
            return
        self.cancel()
        await asyncio.wait({task}, timeout=grace)
        if task.done():
            return
        run = self._run_task
        if run is not None:
            run.cancel()
        await asyncio.wait({task}, timeout=hard_grace)
        if not task.done():
            _logger.warning("child session %s did not close; going on without it", self._id)

    async def _run(self, prompt: str, on_done: ChildSessions) -> ChildResult:
        run = asyncio.get_running_loop().create_task(
            self._prompt(prompt), name=f"tau-child-{self._id}-run"
        )
        self._run_task = run
        try:
            await asyncio.wait({run})
        finally:
            if not run.done():
                # This task itself was cancelled: stop the run before closing.
                run.cancel()
                await asyncio.wait({run}, timeout=CHILD_HARD_CANCEL_SECONDS)
            try:
                fork_ref, close_error = await self._close()
            finally:
                self._finished = True
                self._buffer.end()
                on_done._ended(self)
        last, usages, error = (None, [], _CANCELLED) if run.cancelled() else run.result()
        error = error or close_error
        if error is not None:
            stop_reason = "aborted" if self._cancel_requested else "error"
        else:
            # No assistant message: cancelled before the run began.
            stop_reason = last.stop_reason if last is not None else "aborted"
        return ChildResult(
            child_id=self._id,
            final_text=last.text if last is not None else "",
            stop_reason=stop_reason,
            usage=sum_usage(usages),
            session_path=str(self._session_path),
            error=error if error is not None else (last.error_message if last else None),
            fork_ref=fork_ref,
            dropped_events=self._buffer.dropped,
        )

    async def _prompt(self, prompt: str) -> _RunOutcome:
        last: AssistantMessage | None = None
        usages: list[Usage] = []
        try:
            if self._session_start and not self._cancel_requested:
                await self._session.emit_pending_session_start(reason="child")
            if not self._cancel_requested:
                async for event in self._session.prompt(prompt, source="extension"):
                    if isinstance(event, AgentStartEvent) and self._cancel_requested:
                        # A cancel asked for before the run had begun.
                        self._session.cancel()
                    if isinstance(event, MessageEndEvent) and isinstance(
                        event.message, AssistantMessage
                    ):
                        last = event.message
                        usages.append(event.message.usage)
                    self._buffer.put(event)
        except asyncio.CancelledError:
            return last, usages, _CANCELLED
        except Exception as exc:
            _logger.warning("child session %s failed", self._id, exc_info=True)
            return last, usages, f"{type(exc).__name__}: {exc}"
        return last, usages, None

    async def _close(self) -> tuple[str | None, str | None]:
        """Close the session, then conclude the fork, or discard it if that fails.

        Returns the fork's ref, if it saved one, and what went wrong, if
        anything did. The fork is ended even when closing the session raised.
        """
        error: str | None = None
        try:
            await self._session.aclose()
        except Exception as exc:
            _logger.warning("closing child session %s failed", self._id, exc_info=True)
            error = f"{type(exc).__name__}: {exc}"
        finally:
            fork_ref, fork_error = await self._end_fork()
        return fork_ref, error or fork_error

    async def _end_fork(self) -> tuple[str | None, str | None]:
        fork = self._fork
        if fork is None:
            return None, None
        try:
            saved = await fork.conclude(description=f"child session {self._id}")
        except Exception as exc:
            _logger.warning("saving child session %s's fork failed", self._id, exc_info=True)
            try:
                await fork.discard()
            except Exception:
                _logger.warning(
                    "discarding child session %s's fork failed", self._id, exc_info=True
                )
            return None, f"{type(exc).__name__}: {exc}"
        return saved.ref, None


type _RunOutcome = tuple[AssistantMessage | None, list[Usage], str | None]


class ChildSessions:
    """The children of one parent session: started, resumed, and closed with it."""

    def __init__(self, parent: CodingSession) -> None:
        self._parent = parent
        self._live: dict[str, ChildHandle] = {}
        self._loading: dict[str, asyncio.Task[ChildHandle]] = {}
        self._closed = False
        self._final = False

    async def start(self, spec: ChildSpec) -> ChildHandle:
        """Load a new child session and start its run on `spec.prompt`."""
        self._check_open()
        child_id = uuid4().hex
        return await self._open(child_id, lambda: self._start(child_id, spec))

    async def resume(self, child_id: str, prompt: str) -> ChildHandle:
        """Load child `child_id` from its session file and run it on `prompt`."""
        self._check_open()
        if child_id in self._live or child_id in self._loading:
            raise RuntimeError(f"child session {child_id} is still running")
        records = [
            data
            for data in self._parent.read_custom_entries(CHILD_ENTRY_NAMESPACE)
            if data.get("id") == child_id
        ]
        if not records:
            raise ValueError(f"no child session {child_id} in this session")
        record = records[-1]
        if record.get("fork") is not None:
            raise ValueError(
                f"child session {child_id} ran in a worktree, which was removed when it"
                " ended; it cannot be resumed"
            )
        path = Path(str(record["path"]))
        if not path.is_file():
            raise FileNotFoundError(f"child session {child_id} has no session file at {path}")
        return await self._open(child_id, lambda: self._resume(record, prompt))

    def rebind(self, parent: CodingSession) -> None:
        """Start and resume children for `parent` from now on.

        For a session that adopts another: the replacement it adopts runs its
        `session_start` handlers with this registry, so that a child they start
        is this session's to close.
        """
        self._parent = parent

    def reopen(self) -> None:
        """Take children again, after `aclose(final=False)`, for a parent that goes on.

        Does nothing once a final close has begun, even one that began while
        this parent was reloading.
        """
        if not self._final:
            self._closed = False

    async def aclose(self, *, final: bool = True) -> None:
        """Refuse new children, and cancel and close every one loading or running.

        Each running child is given `CHILD_CLOSE_GRACE_SECONDS` to stop by
        itself before its run is cancelled; a child still loading is cancelled
        at once. Neither is waited for past `CHILD_HARD_CANCEL_SECONDS` more.
        A close that is not `final`, for a reload, may be undone by `reopen`.
        """
        self._closed = True
        self._final = self._final or final
        loading = tuple(self._loading.values())
        for task in loading:
            task.cancel()
        if loading:
            await asyncio.wait(loading, timeout=CHILD_HARD_CANCEL_SECONDS)
        live = tuple(self._live.values())
        for handle in live:
            handle.cancel()
        await asyncio.gather(
            *(handle._stop(CHILD_CLOSE_GRACE_SECONDS, CHILD_HARD_CANCEL_SECONDS) for handle in live)
        )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the parent session is closing, and starts no more children")

    async def _open(
        self, child_id: str, load: Callable[[], Coroutine[Any, Any, ChildHandle]]
    ) -> ChildHandle:
        """Run `load` as a task close can cancel, with `child_id` reserved meanwhile."""
        task = asyncio.get_running_loop().create_task(load(), name=f"tau-child-{child_id}-load")
        self._loading[child_id] = task
        _LOADS[task] = ChildLoad(self._parent.session_id, child_id)
        try:
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                task.cancel()
                await asyncio.wait({task})
                raise
        finally:
            del self._loading[child_id]
            del _LOADS[task]
        if task.cancelled():
            raise RuntimeError(
                f"the parent session closed while child session {child_id} was loading"
            )
        return task.result()

    async def _start(self, child_id: str, spec: ChildSpec) -> ChildHandle:
        parent = self._parent
        created = await parent.create_model_provider(
            provider=spec.provider, model=spec.model, thinking_level=spec.thinking
        )
        record: dict[str, JSONValue] = {
            "id": child_id,
            "path": str(self._session_path(child_id)),
            "provider": created.provider_name,
            "model": created.model,
            # None follows the parent's level, moved to one the model offers.
            "thinking": None if spec.thinking is None else normalize_thinking_level(spec.thinking),
            "append_system_prompt": spec.append_system_prompt,
            "max_turns": spec.max_turns,
            "allowed_tool_names": (
                None if spec.allowed_tool_names is None else [*sorted(spec.allowed_tool_names)]
            ),
            "cwd": spec.cwd,
            "fork": spec.fork,
            "data": None if spec.data is None else json.loads(json.dumps(spec.data)),
            "tool_env": dict(spec.tool_env),
            "bash_timeout": spec.bash_timeout,
            "reasoning_guard": spec.reasoning_guard,
            "session_start": spec.session_start,
        }
        try:
            handle = await self._load(record, created)
        except BaseException:
            await created.aclose()
            raise
        try:
            await parent.append_custom_entry(CHILD_ENTRY_NAMESPACE, record)
        except BaseException:
            await handle._close_unstarted()
            raise
        self._launch(handle, spec.prompt)
        return handle

    async def _resume(self, record: dict[str, JSONValue], prompt: str) -> ChildHandle:
        created = await self._parent.create_model_provider(
            provider=_text(record, "provider"),
            model=_text(record, "model"),
            thinking_level=_text(record, "thinking"),
        )
        try:
            handle = await self._load(record, created)
        except BaseException:
            await created.aclose()
            raise
        self._launch(handle, prompt)
        return handle

    def _ended(self, handle: ChildHandle) -> None:
        if self._live.get(handle.id) is handle:
            del self._live[handle.id]

    def _launch(self, handle: ChildHandle, prompt: str) -> None:
        self._live[handle.id] = handle
        handle._start(prompt, self)

    def _session_path(self, child_id: str) -> Path:
        parent = self._parent
        directory = parent.extension_runtime.paths.project_session_dir(parent.cwd)
        return directory / "children" / f"{child_id}.jsonl"

    async def _load(
        self, record: dict[str, JSONValue], created: CreatedModelProvider
    ) -> ChildHandle:
        """Load the child `record` describes, from its file if it has one."""
        from tau_coding.session import CodingSession, CodingSessionConfig, jsonl_session_storage

        parent = self._parent
        child_id = str(record["id"])
        path = Path(str(record["path"]))
        workspace: Workspace | None = parent.workspace
        executor = parent.executor
        cwd = parent.cwd
        fork: ForkedWorkspace | None = None
        own_cwd = _text(record, "cwd")
        if own_cwd is not None:
            workspace, executor, cwd = None, None, Path(own_cwd)
        elif record.get("fork") == "worktree":
            fork = await parent.workspace.fork(kind="worktree", label=child_id)
            workspace = fork
            # Labelled with the fork's directory when it has one on this machine.
            root = workspace_project_path(await fork.info())
            if not root.workspace:
                cwd = root.value
        trust = parent.project_trust_resolution
        names = record.get("allowed_tool_names")
        max_turns = record.get("max_turns")
        bash_timeout = record.get("bash_timeout")
        guard = _text(record, "reasoning_guard")
        named = _text(record, "thinking")
        thinking = None if named is None else normalize_thinking_level(named)
        data = record.get("data")
        tool_env = record.get("tool_env")
        launch = ChildLaunch(
            parent_session_id=parent.session_id,
            data=data if isinstance(data, dict) else None,
            # A snapshot: what the parent sets later does not reach the child.
            inherited_tool_env=dict(parent.tool_env),
            tool_env=(
                {str(name): str(value) for name, value in tool_env.items()}
                if isinstance(tool_env, dict)
                else {}
            ),
            session_start=record.get("session_start") is True,
        )
        # What the child shares of its parent's configuration. `_config` is
        # read here, once per load, so that it is the parent's current one.
        shared = parent._config
        try:
            session = await CodingSession.load(
                CodingSessionConfig(
                    provider=created.provider,
                    owns_initial_provider=True,
                    model=created.model,
                    provider_name=created.provider_name,
                    thinking_level_override=thinking,
                    thinking_level=normalize_thinking_level(thinking or parent.thinking_level),
                    storage=jsonl_session_storage(path),
                    session_id=child_id,
                    cwd=cwd,
                    executor=executor,
                    workspace=workspace,
                    append_system_prompt=_text(record, "append_system_prompt"),
                    max_turns=max_turns if isinstance(max_turns, int) else None,
                    allowed_tool_names=(
                        frozenset(str(name) for name in names) if isinstance(names, list) else None
                    ),
                    # The parent's decision holds for its own workspace and a
                    # fork of it; another directory is decided for itself.
                    trust_override=(
                        None
                        if own_cwd is not None
                        else ("approve" if trust is not None and trust.trusted else "decline")
                    ),
                    resource_paths=shared.resource_paths,
                    path_map=shared.path_map,
                    # The parent's settings as they are now, which a reload may
                    # have changed since it loaded, and the catalogs providers
                    # reported, which the child merges into them as it did.
                    provider_settings=parent._durable_provider_settings,
                    runtime_model_catalogs=dict(parent._runtime_model_catalogs),
                    auto_compact_token_threshold=shared.auto_compact_token_threshold,
                    auto_compact_enabled=shared.auto_compact_enabled,
                    extension_paths=shared.extension_paths,
                    extensions_enabled=shared.extensions_enabled,
                    project_extensions_enabled=shared.project_extensions_enabled,
                    workspace_placement=shared.workspace_placement,
                    child_launch=launch,
                    persist_provider_settings=False,
                    bash_timeout=(
                        float(bash_timeout)
                        if isinstance(bash_timeout, int | float)
                        else shared.bash_timeout
                    ),
                    reasoning_guard=(
                        parent.reasoning_guard if guard is None else parse_reasoning_guard(guard)
                    ),
                    # A child waits on its parent, which may never come back to
                    # it: its idle is not one to pay for, whatever the
                    # environment or the catalog says.
                    cache_keepalive=False,
                    timed_compaction=False,
                )
            )
        except BaseException:
            if fork is not None:
                await fork.discard()
            raise
        return ChildHandle(child_id, session, path, fork, session_start=launch.session_start)


def _text(record: dict[str, JSONValue], key: str) -> str | None:
    value = record.get(key)
    return value if isinstance(value, str) else None
