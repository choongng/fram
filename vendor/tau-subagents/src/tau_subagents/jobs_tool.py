"""The model-facing `jobs` tool and the `/jobs` command.

One tool with an `action` enum, so the model has one thing to remember and
five verbs: `spawn`, `list`, `log`, `wait`, `kill`. `/jobs` is the same
information rendered for a human through the plain-text command path, so it
works in print mode where there are no components to mount.

Both are thin. The session's workspace owns what a job is and the process
behind it, and this module only decides what a caller is told about them. It
never sees a pid, a path or a file: it starts a job with `start_job`, asks
what the jobs are with `list_jobs`, and reads, follows and signals one through
the `Job` it was handed. The text is built by the small pure `format_*`
functions below, and the tool and the command call the same ones, so the two
cannot drift into two vocabularies for one registry.
`extension.format_job_notice` is the third voice — a notice says something
happened, a row says what a job is now — and it stays there.

Every job the tool starts is persisted, so it outlives the session, and the
token `persist` returns is written into the session as a `subagents:job`
entry. A job is reached again by reclaiming it from the workspace: with the
token the session recorded for it, or, for a job some other session or a
shell started, with its id, which is the token of a workspace whose registry
is open to whoever holds the workspace. So `log`, `wait` and `kill` take any
id that `list` shows, in this session, after a `/reload` and after a resume,
and this module keeps no `Job` between calls.

The rows of the jobs this session started are marked, and which those are is
read off the jobs themselves: a job is started with the session's id as its
owner, and the workspace gives the owner back with every row. So the mark does
not depend on the session's entries, which follow the branch the session is
on: after `/tree` moves the session to before a spawn, the entry for that job
is on a branch the session has left, and the job is still this session's.

Nothing here imports `extension.py`. That would be a cycle, and it would mean
the tool could only run inside the extension; taking the workspace, the
session's id and its settings as arguments keeps this testable against a fake
workspace.

A tool handler never raises. Every mistake — an unknown id, an unknown action,
a missing `argv`, a cap of zero — comes back as a result whose text names what
to pass instead, because a raised handler loses its `details` and reaches the
model as a generic tool failure.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import (
    Awaitable,
    Callable,
    Container,
    Iterable,
    Mapping,
    Sequence,
)
from typing import Any

from tau_agent.tools import AgentTool, AgentToolResult
from tau_exec import (
    FileChunk,
    Job,
    JobInfo,
    JobNotFoundError,
    JobSpec,
    Workspace,
)

#: Rows `list` shows when the caller does not name a number.
DEFAULT_LIST_LIMIT = 50
#: Bytes of log the `log` action returns when the caller does not ask.
DEFAULT_LOG_TAIL_BYTES = 4096
#: Bytes of log `/jobs <id>` shows: what reads well without paging.
COMMAND_LOG_TAIL_BYTES = 2048
#: A `log` tail no caller may ask past, whatever it hopes for.
MAX_LOG_TAIL_BYTES = 65_536
#: `wait` seconds by default, and the ceiling. A model that asks for an hour
#: is asking to hold the turn hostage; it can call again.
DEFAULT_WAIT_SECONDS = 60.0
MAX_WAIT_SECONDS = 300.0
#: How wide a label is cut for a row. A build command is often longer than a
#: terminal, and one wrapped row reads as two jobs.
LABEL_COLUMN = 40

#: Marks an error result in `details`; the text is what the model reads.
RESULT_PREFIX = "jobs:"

#: How far back the list is read to tell a job that cannot be reached from
#: an id that names no job.
COMMAND_LOOKUP_LIMIT = 1000

#: What a row of a job this session started ends with.
OWN_MARK = "(this session)"

#: The namespace of the session entry that records a job this session started.
JOB_ENTRY = "subagents:job"


def job_entry(job_id: str, token: bytes) -> dict[str, Any]:
    """What is written into the session for a job it started."""
    return {"id": job_id, "token": token.hex()}


def recorded_tokens(entries: Iterable[Mapping[str, Any]]) -> dict[str, bytes]:
    """The reclaim tokens in a session's `subagents:job` entries, by job id.

    An entry that is not one of ours in shape is passed over: a session file
    is read for years, and by versions that wrote it differently.
    """
    tokens: dict[str, bytes] = {}
    for entry in entries:
        job_id, token = entry.get("id"), entry.get("token")
        if not isinstance(job_id, str) or not isinstance(token, str):
            continue
        with contextlib.suppress(ValueError):
            tokens[job_id] = bytes.fromhex(token)
    return tokens


#: The verb list, spelled once for the schema, the dispatch and its errors.
ACTIONS: tuple[str, ...] = ("spawn", "list", "log", "wait", "kill")


class JobActions:
    """The five verbs, against one workspace and one session's identity.

    The workspace, the session's id and the log cap arrive as callables rather
    than values, because a session's workspace and id are only what they are
    some time after `setup_loop` runs. A getter for the id or the cap that
    raises costs one field of a job, never the whole call.

    `recorded` reads the session's `subagents:job` entries and `record`
    appends one. With neither, the jobs this object started are known for as
    long as it lasts, which is what a test and a session with no storage get.

    `started` is the token of each job this session is known to have started,
    by id: those recorded on the session's active branch and those this object
    started. It is what a job is reclaimed with, and not the whole of what the
    session started, which `is_own` answers from a job's owner.
    """

    def __init__(
        self,
        workspace: Callable[[], Workspace],
        *,
        session_id: Callable[[], str | None],
        log_max_bytes: Callable[[], int] | None = None,
        recorded: Callable[[], Iterable[Mapping[str, Any]]] | None = None,
        record: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self._workspace = workspace
        self._session_id = session_id
        self._log_max_bytes = log_max_bytes
        self._recorded = recorded
        self._record = record
        self._tokens: dict[str, bytes] = {}

    @property
    def started(self) -> dict[str, bytes]:
        tokens: dict[str, bytes] = {}
        if self._recorded is not None:
            # A session that cannot be read just now has recorded nothing.
            with contextlib.suppress(Exception):
                tokens.update(recorded_tokens(self._recorded()))
        # What this object started wins: it is the newer word on a job.
        tokens.update(self._tokens)
        return tokens

    async def call(self, arguments: Mapping[str, Any]) -> AgentToolResult:
        """Dispatch one action; anything wrong comes back as error text."""
        action = str(arguments.get("action") or "")
        handlers: Mapping[
            str, Callable[[Mapping[str, Any]], Awaitable[AgentToolResult]]
        ] = {
            "spawn": self.spawn,
            "list": self.list,
            "log": self.log,
            "wait": self.wait,
            "kill": self.kill,
        }
        handler = handlers.get(action)
        if handler is None:
            return failure(
                f"Unknown action: {action!r}. Pass one of: {', '.join(ACTIONS)}."
            )
        try:
            return await handler(arguments)
        except Exception as exc:  # noqa: BLE001 - a handler never raises
            # The workspace could not be asked: it runs no jobs, it is closed,
            # or it is somewhere that cannot be reached just now.
            return failure(f"The workspace could not {action} a job: {exc}")

    async def spawn(self, arguments: Mapping[str, Any]) -> AgentToolResult:
        """Start a detached command and report its id.

        `start_job` returns as soon as the workspace has the job recorded, so
        this call costs milliseconds whatever the command then takes.

        `log_max_bytes` comes from the `jobsLogMaxBytes` setting unless the
        caller overrides it. A relative `cwd` is the workspace's to resolve,
        against its own root.
        """
        argv, argv_error = _string_list(arguments.get("argv"), "argv")
        if argv_error is not None or argv is None:
            return failure(argv_error or "Missing argv.")
        cap, cap_error = _positive_number(arguments.get("cap"), "cap")
        if cap_error is not None:
            return failure(cap_error)
        log_max_bytes, bytes_error = _non_negative_int(
            arguments.get("log_max_bytes"),
            "log_max_bytes",
            default=self._configured_log_cap(),
        )
        if bytes_error is not None:
            return failure(bytes_error)
        cwd = arguments.get("cwd")
        spec = JobSpec(
            label=_job_label(arguments.get("label"), argv),
            argv=tuple(argv),
            cwd=cwd.strip() if isinstance(cwd, str) and cwd.strip() else None,
            cap_seconds=cap,
            log_max_bytes=log_max_bytes,
            owner=self._session(),
        )
        try:
            job = await self._workspace().start_job(spec)
        except (OSError, ValueError, RuntimeError) as exc:
            return failure(f"Could not start job: {exc}")
        try:
            # A job of this tool is one that survives the session, and a
            # workspace ends the jobs it started unless they are persisted.
            token = await job.persist()
            info = await job.info()
        except Exception as exc:  # noqa: BLE001 - reported, with the job ended
            # A job that cannot be kept would die with the session, unseen.
            with contextlib.suppress(Exception):
                await job.kill(how="kill")
            return failure(f"Could not keep the job past this session: {exc}")
        self._tokens[info.id] = token
        if self._record is not None:
            # A session that cannot be written to still has the job: it is
            # marked for as long as this object lasts, and reached by its id.
            with contextlib.suppress(Exception):
                await self._record(job_entry(info.id, token))
        return success(
            f"Started job {info.id} ({info.label}).\n"
            f"Status: {info.status}. This session is told when it finishes;"
            " use wait to follow it or log to read its output."
        )

    async def list(self, arguments: Mapping[str, Any]) -> AgentToolResult:
        """Return one row per job, newest first."""
        limit, error = _positive_int(
            arguments.get("limit"), "limit", default=DEFAULT_LIST_LIMIT
        )
        if error is not None:
            return failure(error)
        jobs = await self._workspace().list_jobs(limit=limit)
        return success(format_job_list(jobs, own=self._own(jobs)))

    async def log(self, arguments: Mapping[str, Any]) -> AgentToolResult:
        """Return the last bytes of one job's log, and what was skipped."""
        job, error = await self._need_job(arguments.get("id"))
        if error is not None or job is None:
            return error or failure("Missing id.")
        tail, tail_error = _bounded_int(
            arguments.get("tail"),
            "tail",
            default=DEFAULT_LOG_TAIL_BYTES,
            maximum=MAX_LOG_TAIL_BYTES,
        )
        if tail_error is not None:
            return failure(tail_error)
        return success(
            format_job_log(await job.info(), await job.tail(max_bytes=tail))
        )

    async def wait(self, arguments: Mapping[str, Any]) -> AgentToolResult:
        """Follow a job to its end, or report where it is at the deadline."""
        _, id_error = _required_str(arguments.get("id"), "id")
        if id_error is not None:
            return failure(id_error)
        timeout, error = _bounded_number(
            arguments.get("timeout"),
            "timeout",
            default=DEFAULT_WAIT_SECONDS,
            maximum=MAX_WAIT_SECONDS,
        )
        if error is not None:
            return failure(error)
        job, job_error = await self._need_job(arguments.get("id"))
        if job_error is not None or job is None:
            return job_error or failure("Missing id.")
        finished = await job.wait(timeout=timeout)
        if finished is not None:
            return success(format_job_finished(finished))
        current = await job.info()
        return success(
            f"{format_job_row(current)}\n"
            f"Still {current.status} after {timeout:g}s."
        )

    async def kill(self, arguments: Mapping[str, Any]) -> AgentToolResult:
        """Signal a job and everything it started; report what it reads now."""
        job, error = await self._need_job(arguments.get("id"))
        if error is not None or job is None:
            return error or failure("Missing id.")
        how = str(arguments.get("how") or "term")
        if how not in ("term", "kill"):
            return failure(f"Unknown how: {how!r}. Pass 'term' or 'kill'.")
        signalled = await job.kill(how=how)  # type: ignore[arg-type]
        refreshed = await job.info()
        if not signalled:
            return success(
                f"{format_job_row(refreshed)}\n"
                "Nothing was signalled: the job is not running."
                f"\nStatus now: {refreshed.status}."
            )
        return success(
            f"Sent {how.upper()} to job {refreshed.id}'s process group."
            f"\nStatus now: {refreshed.status}."
            "\nWait for it to report how it ended."
        )

    async def command(self, argument: str = "") -> str:
        """What `/jobs [id]` prints: the table, or one job and its log's tail.

        Plain text and nothing else, because print mode has no components to
        render into. The tail is the human-sized one. A job the workspace
        lists and will not hand over has a row and the reason.
        """
        try:
            return await self._command(argument.strip())
        except Exception as exc:  # noqa: BLE001 - a command answers in text
            return f"The workspace could not be asked about its jobs: {exc}"

    async def _command(self, argument: str) -> str:
        workspace = self._workspace()
        if not argument:
            jobs = await workspace.list_jobs(limit=DEFAULT_LIST_LIMIT)
            return format_job_list(jobs, own=self._own(jobs))
        job = await self._reclaim(argument)
        if job is not None:
            info = await job.info()
            chunk = await job.tail(max_bytes=COMMAND_LOG_TAIL_BYTES)
            return "\n".join([format_job_row(info), "", format_job_log(info, chunk)])
        jobs = await workspace.list_jobs(limit=COMMAND_LOOKUP_LIMIT)
        for info in jobs:
            if info.id == argument:
                return "\n".join([format_job_row(info), "", out_of_reach(info)])
        return unknown_job_message(argument, self._own(jobs))

    async def _reclaim(self, job_id: str) -> Job | None:
        """A hold on the job `job_id` names, or `None` if there is none to have.

        By the token this session recorded when it started the job, and for
        any other job by its id, which is the token wherever the registry is
        open to everyone who holds the workspace.
        """
        token = self.started.get(job_id, job_id.encode())
        try:
            return await self._workspace().reclaim_job(token)
        except JobNotFoundError:
            return None

    async def _need_job(
        self, value: object
    ) -> tuple[Job | None, AgentToolResult | None]:
        """The job an id names, or the error naming what to pass instead."""
        job_id, error = _required_str(value, "id")
        if error is not None:
            return None, failure(error)
        job = await self._reclaim(job_id)
        if job is not None:
            return job, None
        jobs = await self._workspace().list_jobs(limit=COMMAND_LOOKUP_LIMIT)
        for info in jobs:
            if info.id == job_id:
                return None, failure(out_of_reach(info))
        return None, failure(unknown_job_message(job_id, self._own(jobs)))

    def is_own(self, info: JobInfo) -> bool:
        """Whether this session started the job `info` describes.

        By the owner the job was started with, which is this session's id. A
        session with no id marks the jobs this object started, which is all it
        can know.
        """
        session = self._session()
        if session is not None and info.owner == session:
            return True
        return info.id in self._tokens

    def _own(self, jobs: Iterable[JobInfo]) -> list[str]:
        """The ids, among `jobs`, of those this session started."""
        return [info.id for info in jobs if self.is_own(info)]

    def _configured_log_cap(self) -> int:
        """`jobsLogMaxBytes`, or no cap when there is no settings reader."""
        if self._log_max_bytes is None:
            return 0
        try:
            return self._log_max_bytes()
        except Exception:  # noqa: BLE001 - a setting we cannot read is no cap
            return 0

    def _session(self) -> str | None:
        try:
            return self._session_id()
        except Exception:  # noqa: BLE001 - an id is a label, not a dependency
            return None


def success(text: str) -> AgentToolResult:
    """A plain-text result with an empty `details`, as the loop wants."""
    return AgentToolResult(content=text, details={})


def failure(message: str) -> AgentToolResult:
    """An error result in the shape `_tool_result` uses, never an exception.

    `extension._tool_result` has no `is_error` parameter — the failure lives
    in the text and that is what the model reads — so the flag is carried in
    `details` for anything that wants to branch on it.
    """
    return AgentToolResult(
        content=f"{RESULT_PREFIX} {message}",
        details={"is_error": True},
    )


def unknown_job_message(job_id: str, started: Iterable[str]) -> str:
    """An unknown id, plus the ids of the jobs this session started.

    `started` is to be the ids of this session's jobs that the workspace still
    lists, so that no id is suggested here that would be unknown in its turn:
    a job whose record was swept is one this session started and cannot reach.
    """
    # An id sorts by when its job started, so this is the newest first.
    own = sorted(started, reverse=True)
    if own:
        reachable = f"Jobs this session started, newest first: {', '.join(own[:5])}."
    else:
        reachable = "This session has started no jobs."
    return (
        f"Unknown job id: {job_id!r}. {reachable}"
        " Pass action='list' for the table of every job."
    )


def out_of_reach(info: JobInfo) -> str:
    """Why a listed job cannot be reached from here, and what can be done."""
    return (
        f"Job {info.id} ({info.label}) is listed, but the workspace would not"
        " hand it to this session, so its log cannot be read here and it"
        " cannot be waited for or signalled. action='list' shows its status,"
        " and this session is told when it finishes."
    )


def format_job_row(
    job: JobInfo, *, now: float | None = None, own: bool = False
) -> str:
    """One line for one job: id, status, label, elapsed, rc, log size.

    The vocabulary is the workspace's — `running`, `overdue`, `done`, `lost`,
    `unreadable` — and a label is cut rather than wrapped, so a row is a row.
    An `rc` is shown only when the job left one, and a job that could not be
    read says why in the row instead of inventing a state. `own` marks the
    row of a job this session started.
    """
    label = job.label.strip() or "(unlabelled)"
    if len(label) > LABEL_COLUMN:
        label = f"{label[: LABEL_COLUMN - 1].rstrip()}…"
    row = f"{job.id}  {job.status}  {label}  {int(_elapsed(job, now))}s"
    if job.exit_code is not None:
        row += f"  rc={job.exit_code}"
    row += f"  log={job.log_size}B"
    if job.reason:
        row += f"  ({job.reason})"
    if own:
        row += f"  {OWN_MARK}"
    return row


def format_job_list(
    jobs: Sequence[JobInfo],
    *,
    now: float | None = None,
    own: Container[str] = (),
) -> str:
    """The table the `list` action and `/jobs` print: newest first.

    `own` is the ids of the jobs this session started. Their rows are marked.
    """
    if not jobs:
        return (
            "No jobs in this project's registry. Start one with the jobs"
            " tool (action='spawn') or from a shell: tau-job --help."
        )
    lines = [f"{len(jobs)} job(s), newest first:"]
    lines.extend(format_job_row(job, now=now, own=job.id in own) for job in jobs)
    lines.append("From a shell: tau-job --help.")
    return "\n".join(lines)


def format_job_log(job: JobInfo, chunk: FileChunk) -> str:
    """Render a log tail with the rule for the bytes above it.

    `chunk` is what `Job.tail` read: its `offset` is how many bytes of the log
    lie above it, so the line saying how much was skipped is arithmetic and
    not a guess. A job whose log is gone reads as one with an empty log.
    """
    heading = f"Log of job {job.id} ({job.label}):"
    if chunk.total_size == 0:
        return f"{heading}\n(the log is empty)"
    body = chunk.data.decode("utf-8", errors="replace").rstrip("\n")
    lines = [heading]
    if chunk.offset > 0:
        lines.append(f"…{chunk.offset} bytes above")
    lines.append(body or "(no output in this window)")
    return "\n".join(lines)


def format_job_finished(job: JobInfo) -> str:
    """A finished job as the `wait` action reports it."""
    return f"{format_job_row(job)}\nOutcome: {job.outcome or job.status}."


def build_jobs_tool(
    execute_fn: Callable[..., Awaitable[AgentToolResult]],
) -> AgentTool:
    """The `jobs` tool: one action enum, and the arguments each verb reads.

    The handler is passed in rather than captured here, because the actions
    it dispatches through are built in `extension.setup` and this module must
    not import that one.
    """
    return AgentTool(
        name="jobs",
        label="Jobs",
        description=(
            "Start and follow background jobs: commands that outlive this"
            " tool call, kept in a registry so they survive the session"
            " that started them. Pick one action."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(ACTIONS),
                    "description": (
                        "spawn: start a detached command and return its id"
                        " immediately. list: one row per job, newest first."
                        " log: the last bytes of a job's log. wait: block"
                        " until a job finishes or the timeout passes. kill:"
                        " signal a job's process group. log, wait and kill"
                        " take the id of any job that list shows. list shows"
                        " the jobs other sessions started too, and kill can"
                        " end those as well."
                    ),
                },
                "argv": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "spawn only, required: the command and its arguments"
                        ' as a list of strings (["make", "-j4"]). There is no'
                        " shell, so no pipes or redirects."
                    ),
                },
                "label": {
                    "type": "string",
                    "description": (
                        "spawn only: what the row calls the job. Default:"
                        " the command's basename and its first argument."
                    ),
                },
                "cwd": {
                    "type": "string",
                    "description": (
                        "spawn only: directory to run the command in."
                        " Default: this session's working directory."
                    ),
                },
                "cap": {
                    "type": "number",
                    "minimum": 0.001,
                    "description": (
                        "spawn only: seconds the job may run before it is"
                        " sent SIGTERM and then killed. Omit for no deadline."
                    ),
                },
                "log_max_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "description": (
                        "spawn only: bytes the log may reach before the job's"
                        " group is killed. Default: the jobsLogMaxBytes"
                        " setting, which is 0 (no cap) unless configured."
                    ),
                },
                "id": {
                    "type": "string",
                    "description": (
                        "log, wait and kill only: the id a spawn returned."
                    ),
                },
                "tail": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LOG_TAIL_BYTES,
                    "description": (
                        f"log only: how many bytes to return from the end of"
                        f" the log (default {DEFAULT_LOG_TAIL_BYTES}, maximum"
                        f" {MAX_LOG_TAIL_BYTES})."
                    ),
                },
                "timeout": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": MAX_WAIT_SECONDS,
                    "description": (
                        f"wait only: seconds to block (default"
                        f" {DEFAULT_WAIT_SECONDS:g}, maximum"
                        f" {MAX_WAIT_SECONDS:g}). A job still running when it"
                        " passes is reported as still running, not as an"
                        " error."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        f"list only: how many jobs to show (default"
                        f" {DEFAULT_LIST_LIMIT})."
                    ),
                },
                "how": {
                    "type": "string",
                    "enum": ["term", "kill"],
                    "description": (
                        "kill only: SIGTERM (default) or SIGKILL, sent to the"
                        " job's whole process group."
                    ),
                },
            },
            "required": ["action"],
        },
        execute_fn=execute_fn,
        prompt_snippet="Start and follow detached background jobs and their logs.",
    )


# ------------------------------------------------------------ argument reading
#
# Every reader below returns `(value, error)` rather than raising, so a
# handler can answer a bad argument in the same breath it names the good
# shape. The messages say what to pass and not merely what was wrong, on the
# theory that the reader is a model deciding what to send next.


def _required_str(value: object, name: str) -> tuple[str, str | None]:
    """The string a caller must have passed, and the error saying so."""
    if isinstance(value, str) and value.strip():
        return value.strip(), None
    return "", f"Missing {name}: pass the job id a spawn returned."


def _string_list(value: object, name: str) -> tuple[list[str] | None, str | None]:
    """A non-empty list of strings, or what to pass instead of it.

    A single shell string is named out rather than split, because splitting
    `"rm -rf $dir"` by hand would quietly decide what the caller's quotes
    meant — and there is no shell on the other end to do it honestly.
    """
    if isinstance(value, str) and value.strip():
        return None, (
            f"{name} must be a list of strings, not one shell string:"
            ' pass ["make", "-j4"]. There is no shell, so no pipes.'
        )
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None, (
            f"Missing {name}: pass the command as a list of strings,"
            ' e.g. ["make", "-j4"].'
        )
    items = list(value)
    if not items:
        return None, f"{name} must name a command: pass at least one entry."
    if not all(isinstance(item, str) and item for item in items):
        return None, f"{name} must be a list of non-empty strings."
    return items, None


def _positive_number(
    value: object | None, name: str
) -> tuple[float | None, str | None]:
    """An omitted or positive number; anything else names the mistake."""
    if value is None:
        return None, None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"{name} must be a number of seconds."
    if value <= 0:
        return None, f"{name} must be greater than zero; omit it for no cap."
    return float(value), None


def _bounded_number(
    value: object | None, name: str, *, default: float, maximum: float
) -> tuple[float, str | None]:
    """A number clamped to `maximum`: asking for more is not an error."""
    if value is None:
        return default, None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default, f"{name} must be a number of seconds."
    if value < 0:
        return default, f"{name} must not be negative."
    return min(float(value), maximum), None


def _positive_int(
    value: object | None, name: str, *, default: int
) -> tuple[int, str | None]:
    """A positive count, or the message naming what a count looks like."""
    if value is None:
        return default, None
    number, error = _coerce_int(value, name, unit="row")
    if error is not None:
        return default, error
    if number <= 0:
        return default, f"{name} must be at least 1."
    return number, None


def _bounded_int(
    value: object | None, name: str, *, default: int, maximum: int
) -> tuple[int, str | None]:
    """A byte count clamped to `maximum`; zero would ask for no output."""
    if value is None:
        return default, None
    number, error = _coerce_int(value, name, unit="byte")
    if error is not None:
        return default, error
    if number <= 0:
        return default, f"{name} must be at least 1 byte."
    return min(number, maximum), None


def _non_negative_int(
    value: object | None, name: str, *, default: int
) -> tuple[int, str | None]:
    """A byte count that may be zero, where zero means the configured none."""
    if value is None:
        return default, None
    number, error = _coerce_int(value, name, unit="byte")
    if error is not None:
        return default, error
    if number < 0:
        return default, f"{name} must not be negative; use 0 for no cap."
    return number, None


def _coerce_int(value: object, name: str, *, unit: str) -> tuple[int, str | None]:
    """An int from whatever the caller sent; a bool is never a count."""
    if isinstance(value, bool):
        return 0, f"{name} must be a whole number of {unit}s."
    try:
        return int(value), None  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return 0, f"{name} must be a whole number of {unit}s."


# ---------------------------------------------------------------- other bits


def _job_label(value: object, argv: Sequence[str]) -> str:
    """The caller's label, or the basename and first argument it stands for.

    The same sixty characters `job_run._default_label` gives a `tau-job` row,
    so a job reads the same however it was started.
    """
    if isinstance(value, str) and value.strip():
        return value.strip()
    first = f" {argv[1]}" if len(argv) > 1 else ""
    return f"{os.path.basename(argv[0])}{first}".strip()[:60]


def _elapsed(job: JobInfo, now: float | None) -> float:
    """Seconds a job ran, or has run so far."""
    if job.ended_at is not None:
        end = job.ended_at
    else:
        end = time.time() if now is None else now
    return max(0.0, end - job.started_at)
