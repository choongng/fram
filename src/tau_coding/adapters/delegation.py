"""Delegation: one session starting a run of another session type, in the background.

A launch config names the types a session may delegate to (`delegates`), and
each such type is `per-call`: a new `CodingSession` for each job, built from
the type alone (`dev-notes/design/launch-config.md`, section 3.4). The caller
gets a job id at once and goes on; when the job ends, its report is handed to
the caller's reporter, which puts it in the caller's inbox like an adapter's
event. `max_running` limits a type's jobs at once, `max_queued` how many wait
for a place, and `timeout` how long one runs.

The job table is `jobs.json`, and each job's transcript is
`delegates/<job>/messages.jsonl`. Jobs do not outlive the run: a job still
queued or running when a run stops is reported as cut short when the next one
starts.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Literal

from tau_agent.events import MessageEndEvent
from tau_agent.messages import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
    ToolReportedError,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_coding.adapters.instances import CodingInstances
from tau_coding.session import CodingSession
from tau_coding.tool_proxy import tool_result
from tau_exec.adapters import text_outcome

_logger = logging.getLogger(__name__)

TASK_TYPE = "delegated_task"
STEER_TYPE = "delegate_steer"

JobStatus = Literal["queued", "running", "finished", "failed", "stopped", "timed out", "cut short"]
_DONE: frozenset[str] = frozenset({"finished", "failed", "stopped", "timed out", "cut short"})


@dataclass(frozen=True, slots=True)
class Caller:
    """Who asked for a job: a shared type, one scope's session, or another job."""

    kind: Literal["shared", "scope", "job"]
    name: str
    """The shared type, the scope's adapter, or the job's id."""
    key: str = ""
    """The scope's key, for a scope caller."""

    def to_json(self) -> dict[str, JSONValue]:
        return {"kind": self.kind, "name": self.name, "key": self.key}

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> Caller:
        kind = data.get("kind")
        if kind not in ("shared", "scope", "job"):
            raise ValueError(f"not a caller: {data!r}")
        return cls(kind, str(data.get("name", "")), str(data.get("key", "")))


@dataclass(frozen=True, slots=True)
class DelegateType:
    """A per-call session type, as delegation runs it."""

    name: str
    factory: CodingInstances
    system: str | None = None
    tools: Sequence[AgentTool] = ()
    """The type's own tools: its confined workspace's, as the config lists them."""
    max_turns: int | None = 20
    max_running: int = 1
    max_queued: int = 8
    timeout: float | None = None
    delegates: tuple[str, ...] = ()
    """The types this one may delegate to in turn; its delegations wait."""


@dataclass(slots=True)
class Job:
    id: str
    type: str
    caller: Caller
    task: str
    status: JobStatus = "queued"
    report: str = ""
    reported: bool = False
    """The caller has the report (or asked for the stop that ended it)."""

    def to_json(self) -> dict[str, JSONValue]:
        return {
            "type": self.type,
            "caller": self.caller.to_json(),
            "task": self.task,
            "status": self.status,
            "report": self.report,
            "reported": self.reported,
        }

    @property
    def done(self) -> bool:
        return self.status in _DONE

    def summary(self) -> str:
        """What the caller is told when the job ends: `[job j4] coder finished: ...`."""
        head = f"[job {self.id}] {self.type} {self.status}"
        return f"{head}: {self.report}" if self.report else f"{head}."


Reporter = Callable[[Job], Awaitable[None]]
"""Puts a job's report in its caller's inbox; it has the report once this returns."""


class DelegationRefused(Exception):
    """A delegation, steer or stop that may not be done; the text says why."""


@dataclass(slots=True)
class _Live:
    task: asyncio.Task[None] | None = None
    session: CodingSession | None = None
    waiter: asyncio.Future[Job] | None = None
    held: list[str] = field(default_factory=list)
    """Steers sent before the session could take them."""
    stopping: bool = False


@dataclass(slots=True)
class _Table:
    path: Path
    next: int = 1
    jobs: dict[str, Job] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> _Table:
        table = cls(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return table
        table.next = int(data.get("next", 1))
        for job_id, raw in (data.get("jobs") or {}).items():
            table.jobs[job_id] = Job(
                id=job_id,
                type=str(raw["type"]),
                caller=Caller.from_json(raw["caller"]),
                task=str(raw.get("task", "")),
                status=raw.get("status", "cut short"),
                report=str(raw.get("report", "")),
                reported=bool(raw.get("reported", False)),
            )
        return table

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"next": self.next, "jobs": {job.id: job.to_json() for job in self.jobs.values()}}
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)


class DelegationManager:
    """The run's jobs: started, queued, steered, stopped and reported."""

    def __init__(self, root: Path, types: Mapping[str, DelegateType]) -> None:
        self.root = root
        self._types = dict(types)
        self._table = _Table.load(root / "jobs.json")
        self._live: dict[str, _Live] = {}
        self._queues: dict[str, deque[str]] = {name: deque() for name in self._types}
        self._running: dict[str, set[str]] = {name: set() for name in self._types}
        self._reporter: Reporter | None = None
        self._reporting: set[asyncio.Task[None]] = set()
        self._closed = False
        self.failures: list[tuple[str, BaseException]] = []

    def bind(self, reporter: Reporter) -> None:
        """How reports reach callers; set once the callers exist."""
        self._reporter = reporter

    def job(self, job_id: str) -> Job | None:
        return self._table.jobs.get(job_id)

    def jobs(self) -> list[Job]:
        """Every job of this run so far, in the order they were started."""
        return list(self._table.jobs.values())

    # Starting and ending jobs.

    async def resume(self) -> None:
        """Report the jobs the last run cut short, and the reports it did not hand over.

        Each is tried once: a report this run cannot hand over either is logged
        and dropped, and the table keeps only this run's jobs.
        """
        for job in self._table.jobs.values():
            if not job.done:
                job.status = "cut short"
                job.report = "the run stopped before it finished; ask again if it is still needed"
        for job in list(self._table.jobs.values()):
            if not job.reported:
                await self._report(job)
                if not job.reported:
                    _logger.warning("dropped the report of job %s: %s", job.id, job.summary())
        self._table.jobs.clear()
        self._table.save()

    def start(self, caller: Caller, to: str, task: str) -> Job:
        """A new job of type `to` for `caller`, running or queued."""
        kind = self._types.get(to)
        if kind is None:
            raise DelegationRefused(f"there is no type {to!r} to delegate to.")
        if self._closed:
            raise DelegationRefused("the run is stopping.")
        queue = self._queues[to]
        if len(self._running[to]) >= kind.max_running and len(queue) >= kind.max_queued:
            raise DelegationRefused(
                f"{to} is busy, with {len(queue)} job(s) waiting; try again when one ends."
            )
        job = Job(id=self._new_id(), type=to, caller=caller, task=task)
        self._table.jobs[job.id] = job
        self._table.save()
        self._live[job.id] = _Live()
        queue.append(job.id)
        self._pump(to)
        return job

    def _new_id(self) -> str:
        """A job id no job has had: none in the table, and no transcript of that name."""
        while True:
            job_id = f"j{self._table.next}"
            self._table.next += 1
            if job_id not in self._table.jobs and not (self.root / "delegates" / job_id).exists():
                return job_id

    def _pump(self, name: str) -> None:
        """Start `name`'s queued jobs while it has places."""
        kind = self._types[name]
        queue = self._queues[name]
        while queue and len(self._running[name]) < kind.max_running and not self._closed:
            job_id = queue.popleft()
            job = self._table.jobs[job_id]
            job.status = "running"
            self._table.save()
            self._running[name].add(job_id)
            task = asyncio.create_task(self._run(job, kind))
            task.add_done_callback(functools.partial(self._ended, job))
            self._live[job_id].task = task

    def _fail(self, job: Job, error: BaseException) -> None:
        _logger.error("job %s failed", job.id, exc_info=error)
        self.failures.append((job.id, error))
        job.status = "failed"
        job.report = str(error) or type(error).__name__

    async def _run(self, job: Job, kind: DelegateType) -> None:
        live = self._live[job.id]
        try:
            async with asyncio.timeout(kind.timeout) as deadline:
                await self._prompt(job, kind, live)
        except TimeoutError as error:
            if not deadline.expired():
                self._fail(job, error)
                return
            job.status = "timed out"
            job.report = f"stopped after {kind.timeout:g} seconds" + (
                f"; its last words: {job.report}" if job.report else ""
            )
        except asyncio.CancelledError:
            if self._closed:
                # Left running in the table: the next run reports it cut short.
                raise
            job.status = "stopped"
            job.reported = True
        except Exception as error:
            self._fail(job, error)

    def _ended(self, job: Job, task: asyncio.Task[None]) -> None:
        """A job's task is done, however it ended: even cancelled before it began."""
        self._running[job.type].discard(job.id)
        if not task.cancelled() and (error := task.exception()) is not None:
            self._fail(job, error)
        elif not job.done and not self._closed:
            # Stopped before its first step ran.
            job.status = "stopped"
            job.reported = True
        if not self._closed:
            # A job it was waiting on has no one left to wait for it.
            for child in list(self._table.jobs.values()):
                if child.caller == Caller("job", job.id) and not child.done:
                    self.stop(child.caller, child.id)
        try:
            self._table.save()
        except Exception:
            _logger.exception("could not save the job table")
        if self._closed:
            return
        self._pump(job.type)
        reporting = asyncio.create_task(self._report(job))
        self._reporting.add(reporting)
        reporting.add_done_callback(self._reporting.discard)

    async def _prompt(self, job: Job, kind: DelegateType, live: _Live) -> None:
        storage = JsonlSessionStorage(self.root / "delegates" / job.id / "messages.jsonl")
        tools = list(kind.tools)
        if kind.delegates:
            tools.extend(self.tools(Caller("job", job.id), kind.delegates, wait_only=True))
        session = await kind.factory.open_session(
            session_id=job.id,
            system=kind.system or "",
            tools=tools,
            storage=storage,
            max_turns=kind.max_turns,
        )
        try:
            content = "\n".join(
                (
                    f'<delegated_task job="{job.id}">',
                    escape(job.task, quote=False),
                    "</delegated_task>",
                )
            )
            async for event in session.prompt(
                content, custom_type=TASK_TYPE, details={"job": job.id}, prepared=True
            ):
                live.session = session
                while live.held and session.can_queue_messages:
                    self._send(session, job, live.held.pop(0))
                if isinstance(event, MessageEndEvent) and isinstance(
                    event.message, AssistantMessage
                ):
                    message = event.message
                    if message.stop_reason == "error":
                        raise RuntimeError(message.error_message or "the model failed")
                    if message.text.strip():
                        job.report = message.text.strip()
            job.status = "finished"
        finally:
            live.session = None
            await session.aclose()

    async def _report(self, job: Job) -> None:
        if self._closed:
            return
        live = self._live.pop(job.id, None)
        waiter = live.waiter if live is not None else None
        if waiter is not None and not waiter.done():
            waiter.set_result(job)
            job.reported = True
        elif job.reported:
            return
        elif self._reporter is not None:
            try:
                await self._reporter(job)
            except Exception:
                _logger.exception("could not report job %s to %r", job.id, job.caller)
                return
            job.reported = True
        else:
            return
        self._table.save()

    async def wait(self, job_id: str) -> Job:
        """Wait for a job of this run to end, and take its report."""
        job = self._table.jobs[job_id]
        if job.done:
            job.reported = True
            self._table.save()
            return job
        live = self._live[job_id]
        if live.waiter is None:
            live.waiter = asyncio.get_running_loop().create_future()
        waiter = live.waiter
        try:
            return await asyncio.shield(waiter)
        except asyncio.CancelledError:
            self._unwait(job_id, waiter)
            raise

    def _unwait(self, job_id: str, waiter: asyncio.Future[Job]) -> None:
        """No one waits for the job now: its report goes to the caller's inbox."""
        live = self._live.get(job_id)
        if live is not None and live.waiter is waiter and not waiter.done():
            live.waiter = None
            waiter.cancel()

    async def _wait_or_cancel(
        self, job_id: str, signal: ToolCancellationToken | None
    ) -> Job | None:
        """The job, once it ends; None if the call was cancelled first."""
        if signal is None:
            return await self.wait(job_id)
        waiting = asyncio.ensure_future(self.wait(job_id))
        try:
            while not signal.is_cancelled():
                done, _ = await asyncio.wait({waiting}, timeout=0.25)
                if done:
                    return waiting.result()
        except BaseException:
            waiting.cancel()
            raise
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return None

    # What the caller may do to its jobs.

    def _own(self, caller: Caller, job_id: object) -> Job:
        job = self._table.jobs.get(job_id) if isinstance(job_id, str) else None
        if job is None or job.caller != caller:
            raise DelegationRefused(f"{job_id!r} is not a job you were given.")
        return job

    def status(self, caller: Caller, job_id: object) -> str:
        job = self._own(caller, job_id)
        if job.status == "queued":
            ahead = list(self._queues[job.type]).index(job.id)
            return f"[job {job.id}] {job.type} is queued, {ahead} ahead of it."
        if job.status == "running":
            return f"[job {job.id}] {job.type} is running."
        return job.summary()

    def steer(self, caller: Caller, job_id: object, text: str) -> str:
        job = self._own(caller, job_id)
        live = self._live.get(job.id)
        if job.status != "running" or live is None:
            raise DelegationRefused(f"{job.id} is {job.status}, not running.")
        session = live.session
        if session is None or not session.can_queue_messages:
            # Starting, or between turns: it reads it at its next chance.
            live.held.append(text)
        else:
            self._send(session, job, text)
        return f"Sent to {job.id}."

    @staticmethod
    def _send(session: CodingSession, job: Job, text: str) -> None:
        session.queue_steering_message(
            f'<delegate_steer job="{job.id}">\n{escape(text, quote=False)}\n</delegate_steer>',
            custom_type=STEER_TYPE,
            details={"job": job.id},
        )

    def stop(self, caller: Caller, job_id: object) -> str:
        job = self._own(caller, job_id)
        if job.done:
            return job.summary()
        live = self._live.get(job.id)
        if job.status == "queued":
            self._queues[job.type].remove(job.id)
            job.status = "stopped"
            job.reported = True
            self._live.pop(job.id, None)
            if live is not None and live.waiter is not None and not live.waiter.done():
                live.waiter.set_result(job)
            self._table.save()
        elif live is not None and live.task is not None:
            live.task.cancel()
        return f"Stopped {job.id}."

    def tools(
        self, caller: Caller, allowed: Iterable[str], *, wait_only: bool = False
    ) -> list[AgentTool]:
        """The job tools for `caller`, which may delegate to the types `allowed`.

        With `wait_only` a delegation always waits for its report, as for a
        job delegating in turn, which has no inbox for a report to enter.
        """
        types = tuple(allowed)

        def refuse(text: str) -> ToolReportedError:
            return ToolReportedError(tool_result(text_outcome(text, is_error=True)))

        def ok(text: str) -> AgentToolResult:
            return tool_result(text_outcome(text))

        async def delegate(
            tool_call_id: str,
            arguments: Mapping[str, JSONValue],
            signal: ToolCancellationToken | None = None,
            on_update: ToolUpdateCallback | None = None,
        ) -> AgentToolResult:
            del tool_call_id, on_update
            to, task = arguments.get("to"), arguments.get("task")
            if not isinstance(to, str) or to not in types:
                raise refuse(f"{to!r} is not a type you may delegate to: {', '.join(types)}.")
            if not isinstance(task, str) or not task.strip():
                raise refuse("say what the task is.")
            try:
                job = self.start(caller, to, task)
            except DelegationRefused as error:
                raise refuse(str(error)) from None
            if wait_only or arguments.get("wait") is True:
                ended = await self._wait_or_cancel(job.id, signal)
                if ended is not None:
                    return ok(ended.summary())
                raise refuse(f"stopped waiting for {job.id}; its report will come when it ends.")
            if job.status == "queued":
                return ok(f"Queued job {job.id} ({to}); its report will come when it ends.")
            return ok(f"Started job {job.id} ({to}); its report will come when it ends.")

        def job_tool(
            name: str,
            description: str,
            act: Callable[[Mapping[str, JSONValue]], str],
            extra: Mapping[str, JSONValue] | None = None,
        ) -> AgentTool:
            async def execute(
                tool_call_id: str,
                arguments: Mapping[str, JSONValue],
                signal: ToolCancellationToken | None = None,
                on_update: ToolUpdateCallback | None = None,
            ) -> AgentToolResult:
                del tool_call_id, signal, on_update
                try:
                    return ok(act(arguments))
                except DelegationRefused as error:
                    raise refuse(str(error)) from None

            properties: dict[str, JSONValue] = {
                "job": {"type": "string", "description": "A job id delegate gave you, such as j4."},
                **(extra or {}),
            }
            return AgentTool(
                name=name,
                label=name,
                description=description,
                parameters={
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                },
                execute_fn=execute,
            )

        delegate_properties: dict[str, JSONValue] = {
            "to": {"type": "string", "enum": list(types), "description": "The type to start."},
            "task": {
                "type": "string",
                "description": "What to do, said in full: it knows nothing else.",
            },
        }
        if not wait_only:
            delegate_properties["wait"] = {
                "type": "boolean",
                "description": "Wait for the report instead of going on (default false).",
            }
        tools = [
            AgentTool(
                name="delegate",
                label="delegate",
                description=(
                    "Start a job of another session type with a task. It knows only the task. "
                    + (
                        "It returns the job's report."
                        if wait_only
                        else "It returns a job id at once; the report comes as a message "
                        "when the job ends."
                    )
                ),
                parameters={
                    "type": "object",
                    "properties": delegate_properties,
                    "required": ["to", "task"],
                },
                execute_fn=delegate,
            )
        ]
        if not wait_only:
            tools.extend(
                (
                    job_tool(
                        "delegation_status",
                        "How a job you started is doing, or its report.",
                        lambda arguments: self.status(caller, arguments.get("job")),
                    ),
                    job_tool(
                        "steer_delegate",
                        "Send a running job a message, which it reads between its turns.",
                        lambda arguments: self.steer(
                            caller, arguments.get("job"), str(arguments.get("text", ""))
                        ),
                        extra={"text": {"type": "string", "description": "The message."}},
                    ),
                    job_tool(
                        "stop_delegate",
                        "Stop a job you started, running or queued.",
                        lambda arguments: self.stop(caller, arguments.get("job")),
                    ),
                )
            )
        return tools

    async def wait_idle(self) -> None:
        while True:
            tasks = [live.task for live in self._live.values() if live.task is not None]
            tasks = [task for task in [*tasks, *self._reporting] if not task.done()]
            if not tasks:
                return
            await asyncio.gather(*tasks, return_exceptions=True)

    async def aclose(self) -> None:
        """Stop every job; those running or queued are cut short for the next run."""
        self._closed = True
        tasks = [live.task for live in self._live.values() if live.task is not None]
        tasks.extend(self._reporting)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for live in self._live.values():
            if live.waiter is not None and not live.waiter.done():
                live.waiter.cancel()


__all__ = [
    "STEER_TYPE",
    "TASK_TYPE",
    "Caller",
    "DelegateType",
    "DelegationManager",
    "DelegationRefused",
    "Job",
    "JobStatus",
    "Reporter",
]
