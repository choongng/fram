"""A workspace on the far side of a connection.

`WorkspaceServer` answers the calls of the `Workspace` interface by running
them on a workspace it was given. `RemoteWorkspace` is the other end: a
`Workspace` whose every method is a call over a `tau_wire` connection. A
caller cannot tell it from the workspace behind it, which the conformance
suite checks.

This module is the only part of `tau_exec` that needs `tau_wire`, and
`tau_exec` does not import it unasked.

Not a sandbox
-------------

A `WorkspaceServer` does for its peer whatever the workspace behind it does
for anyone: it reads and writes any path that workspace will, and runs any
command. It does not confine paths to the workspace root, and it could not
do so soundly: a path checked and then opened can be made to lead elsewhere
in between, by a symbolic link. Whoever is given the capability is trusted
with everything the serving process can reach. What limits that is where the
server runs, which is meant to be inside the container or machine that is the
boundary, and who is handed the capability.

Errors
------

An exception a workspace is documented to raise travels as an error reply
that names its type, and is raised again as that type on the calling side:

- `FileNotFoundError` as ``not_found``, `PermissionError` as ``denied``;
- `ValueError` and `ToolInputError` as ``bad_arguments``;
- every other one listed in `TRAVELLING_ERRORS` as ``failed``.

The message travels whole. An `OSError` keeps its ``errno``, ``strerror``
and ``filename``, so that the caller's `except` clauses and its tests of
``errno`` work as they do on a local workspace. Anything else a call raised
arrives as `tau_wire.RemoteError` with the code ``failed``. How much it says
is up to the connection of the side that raised it (`redact_errors`): what
it said, with the name of its type beside it, from a side that serves an
executor, and the name alone from one that lends a workspace of its own.

Jobs and forks
--------------

A job is a capability of its own: `start_job` returns one, and the caller
reads, waits for and stops the job through it. Letting go of it leaves the job
running, as it does locally. `watch_jobs` is a stream of `JobInfo` to the
caller's sink, and the watch is stopped as a command is.

A job belongs to the `WorkspaceServer` it was started through, as a local job
belongs to its workspace: when the caller closes the workspace, or the
connection ends, a job started there and not persisted is sent ``term``, and
``kill`` after a grace. A lent workspace (``WorkspaceServer(lent=True)``)
leaves its jobs to the lender, whose own workspace started them and ends them
when it closes, however the loan ends: taken back, let go of, or with its
connection.

`Job.persist` returns a token that is the served workspace's own token with
an HMAC in front of it, keyed by a secret of the serving process. A local
token is the job's id, which `list_jobs` gives to anyone, so over the wire
`reclaim_job` takes only a token this process signed, and only for a job
whose record says it was persisted. Anything else is `JobNotFoundError`,
whether or not a job by that name exists. The key lives as long as the
process, so a token outlives a connection but not a restart of the executor.

A fork is a workspace served in its turn, with `conclude` and `discard`. It
belongs to the `WorkspaceServer` it was made through: closing that, or losing
its connection, discards a fork that was not concluded, as closing a local
workspace does. On the wire a fork is a ``Workspace`` like any other, so it
can be named wherever a workspace can, a tool call included.

A workspace that was lent and then taken back (`WorkspaceServer.revoke`)
takes its forks and its holds on jobs back with it.

Paths
-----

A file name is bytes to the system, and need not be UTF-8. Python carries
such a name in a `str` with surrogate escapes, which is not text the wire
will send. So every path, `WsPath` and the path parameters alike, travels as
bytes, UTF-8 with the escapes turned back into the bytes they stand for, and
arrives as the same `str`. Glob patterns, command lines, arguments and
environment values are text, and one that is not UTF-8 is refused before it
is sent.

Sizes
-----

A call and its reply are one frame each, so one call moves less than the
connection's frame bound. `RemoteWorkspace.read_file` and `read_files` stay
under it by asking for a large read in pieces. The pieces are separate
reads, so `read_file` looks at the file's size, modification time and
`FileStat.revision` before the first and after each: if any changed it
starts again, and after `READ_ATTEMPTS` tries it raises `OSError` rather than
return a file part old and part new. (`read_files` reports such a file as it
does any it could not read, with None.) The revision is what sees a file
replaced by one of the same size and time, as `cp -p` and rsync leave it. A
workspace that gives no revision is watched by size and time alone.
`write_file` with more data than a frame holds is refused before it is sent,
and so is `replace_file`, whose call carries the new contents and the expected
ones together.
`RemoteJob.tail` reads a large window of a log in pieces too. A log only
grows, so the pieces need no such check.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import hmac
import logging
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import cast

from tau_exec.errors import ToolInputError
from tau_exec.local_jobs import CLOSE_GRACE_SECONDS, LocalJob
from tau_exec.stream_end import stream_end
from tau_exec.workspace import (
    EditResult,
    ExecSpec,
    ExecStatus,
    FileChangedError,
    FileChunk,
    FileStat,
    ForkDiscardedError,
    ForkedWorkspace,
    ForkKind,
    ForkNotSavedError,
    ForkResult,
    ForkUnavailableError,
    Job,
    JobInfo,
    JobNotFoundError,
    JobSpec,
    JobsUnavailableError,
    KillHow,
    OutputStreamError,
    Placement,
    Process,
    Sink,
    TextEdit,
    Workspace,
    WorkspaceClosedError,
    WorkspaceInfo,
    WsPath,
    check_sweep_age,
)
from tau_wire import (
    Disconnected,
    InterfaceSpec,
    RemoteError,
    WireError,
    declare_sink_type,
    declare_wire_form,
    interface,
    source_version,
)

_log = logging.getLogger(__name__)

PIECE_BYTES = 4 * 1024 * 1024
"""The most one read asks for in a single call."""

READ_ATTEMPTS = 4
"""How many times a read in pieces is tried on a file that keeps changing."""

OUTPUT_ITEM_BYTES = 64 * 1024
"""The most command output sent as one stream item."""

TRAVELLING_ERRORS: tuple[type[Exception], ...] = (
    FileNotFoundError,
    FileExistsError,
    IsADirectoryError,
    NotADirectoryError,
    PermissionError,
    ConnectionError,
    FileChangedError,
    OSError,
    UnicodeDecodeError,
    ToolInputError,
    ValueError,
    WorkspaceClosedError,
    OutputStreamError,
    ForkUnavailableError,
    ForkNotSavedError,
    ForkDiscardedError,
    JobsUnavailableError,
    JobNotFoundError,
)
"""The exception types that keep their type across a connection."""

_travelling: dict[str, type[Exception]] = {cls.__name__: cls for cls in TRAVELLING_ERRORS}
_codes: list[tuple[type[Exception], str]] = [
    (FileNotFoundError, "not_found"),
    (JobNotFoundError, "not_found"),
    (PermissionError, "denied"),
    (UnicodeError, "failed"),
    (ValueError, "bad_arguments"),
]


def travels(cls: type[Exception], code: str = "failed") -> None:
    """Let another exception type keep its type across a connection."""
    _travelling[cls.__name__] = cls
    if code != "failed":
        _codes.insert(0, (cls, code))


def error_reply(error: Exception) -> RemoteError | None:
    """The error reply for an exception a served method raised."""
    for cls in type(error).__mro__:
        if _travelling.get(cls.__name__) is cls:
            break
    else:
        return None
    data: dict[str, object] = {"type": cls.__name__}
    if isinstance(error, UnicodeDecodeError):
        data.update(encoding=error.encoding, start=error.start, end=error.end, reason=error.reason)
    if isinstance(error, OSError) and type(error.errno) is int:
        data["errno"] = error.errno
        if isinstance(error.strerror, str):
            data["strerror"] = _text(error.strerror)
        if isinstance(error.filename, str):
            data["filename"] = _path_out(error.filename)
    if isinstance(error, ForkNotSavedError):
        data["kept_at"] = _path_out(error.kept_at)
    code = next((code for kind, code in _codes if isinstance(error, kind)), "failed")
    return RemoteError(code, _text(str(error)), data)


def _text(message: str) -> str:
    """`message` as text the wire will carry: a name that is not UTF-8 is spelled out."""
    return message.encode("utf-8", "backslashreplace").decode("utf-8")


def _path_out(path: str) -> bytes:
    return path.encode("utf-8", "surrogateescape")


def _path_in(data: bytes) -> str:
    return data.decode("utf-8", "surrogateescape")


def error_raised(error: RemoteError) -> BaseException | None:
    """The exception a caller should see for an error reply, if it names one."""
    data = error.data
    if not isinstance(data, dict):
        return None
    name = data.get("type")
    cls = _travelling.get(name) if isinstance(name, str) else None
    if cls is None:
        return None
    if cls is UnicodeDecodeError:
        encoding, reason = data.get("encoding"), data.get("reason")
        start, end = data.get("start"), data.get("end")
        if (
            isinstance(encoding, str)
            and isinstance(reason, str)
            and type(start) is int
            and type(end) is int
            and 0 <= start <= end
        ):
            return UnicodeDecodeError(encoding, b"", start, end, reason)
        return UnicodeDecodeError("utf-8", b"", 0, 1, error.message)
    if cls is ForkNotSavedError:
        kept_at = data.get("kept_at")
        if not isinstance(kept_at, bytes):
            return None
        return ForkNotSavedError(error.message, kept_at=WsPath(_path_in(kept_at)))
    errno, strerror, filename = data.get("errno"), data.get("strerror"), data.get("filename")
    if issubclass(cls, OSError) and type(errno) is int and isinstance(strerror, str):
        # Built as the system builds them, so `errno` and `filename` are there.
        with suppress(Exception):
            if isinstance(filename, bytes):
                return cls(errno, strerror, _path_in(filename))
            return cls(errno, strerror)
    return cls(error.message)


declare_sink_type(Sink)
# The same on every host, whatever its file system encoding is.
declare_wire_form(WsPath, bytes, encode=_path_out, decode=_path_in)

PROCESS: InterfaceSpec[Process] = interface(
    Process, methods=("wait", "kill"), to_error=error_reply, from_error=error_raised
)
JOB: InterfaceSpec[Job] = interface(
    Job,
    methods=("info", "tail", "wait", "kill", "persist"),
    to_error=error_reply,
    from_error=error_raised,
)
_WORKSPACE_METHODS = (
    "info",
    "stat",
    "read_file",
    "read_files",
    "write_file",
    "replace_file",
    "remove_file",
    "edit_file",
    "list_dir",
    "glob",
    "which",
    "exec",
    "fork",
    "start_job",
    "reclaim_job",
    "list_jobs",
    "sweep_jobs",
    "watch_jobs",
    "aclose",
)
_PATH_PARAMETERS = {"path": WsPath, "paths": Sequence[WsPath], "root": WsPath | None}
# Declared before `Workspace`, whose `fork` returns one. It goes by the same
# name on the wire: a fork is a workspace wherever one is asked for.
FORKED_WORKSPACE: InterfaceSpec[ForkedWorkspace] = interface(
    ForkedWorkspace,
    methods=(*_WORKSPACE_METHODS, "conclude", "discard"),
    name="Workspace",
    to_error=error_reply,
    from_error=error_raised,
    parameter_types=_PATH_PARAMETERS,
)
WORKSPACE: InterfaceSpec[Workspace] = interface(
    Workspace,
    methods=_WORKSPACE_METHODS,
    to_error=error_reply,
    from_error=error_raised,
    parameter_types=_PATH_PARAMETERS,
)


# Worked out when this module is imported, so that a build with no sources to
# hash fails when it starts and not at its first connection.
WIRE_VERSION = source_version("tau_wire", "tau_exec")


def wire_version() -> str:
    """The version both ends of a connection must share: a hash of their sources."""
    return WIRE_VERSION


# -- the serving side ---------------------------------------------------------


TOKEN_MAC_BYTES = 16
"""The bytes of HMAC-SHA256 a reclaim token over the wire starts with."""

_TOKEN_KEY = secrets.token_bytes(32)
"""What signs reclaim tokens, unless a server is given a key of its own."""

NOT_RECLAIMED = "the token names no persisted job on this executor"


def _signed(token: bytes, key: bytes) -> bytes:
    """The token a caller is given for a job the served workspace calls `token`."""
    mac = hmac.new(key, token, hashlib.sha256).digest()[:TOKEN_MAC_BYTES]
    return mac + token


def _unsigned(token: bytes, key: bytes) -> bytes:
    """The served workspace's own token inside one `_signed` gave out."""
    mac, inner = token[:TOKEN_MAC_BYTES], token[TOKEN_MAC_BYTES:]
    expected = hmac.new(key, inner, hashlib.sha256).digest()[:TOKEN_MAC_BYTES]
    if len(token) <= TOKEN_MAC_BYTES or not hmac.compare_digest(mac, expected):
        raise JobNotFoundError(NOT_RECLAIMED)
    return inner


class _PiecewiseSink:
    """Feeds a sink in items small enough to travel."""

    def __init__(self, output: Sink[bytes]) -> None:
        self._output = output

    async def put(self, item: bytes) -> None:
        if len(item) <= OUTPUT_ITEM_BYTES:
            await self._output.put(item)
            return
        for start in range(0, len(item), OUTPUT_ITEM_BYTES):
            await self._output.put(item[start : start + OUTPUT_ITEM_BYTES])

    async def end(self, error: str | None = None) -> None:
        await self._output.end(error)


class ProcessServer:
    """Answers for one command. Closing it stops the command."""

    def __init__(self, process: Process, on_done: Callable[[ProcessServer], object]) -> None:
        self.process = process
        self._on_done = on_done

    async def wait(self) -> ExecStatus:
        try:
            return await self.process.wait()
        finally:
            # Waited for, cancelled or failed: the command is over either way.
            self._on_done(self)

    async def kill(self, how: KillHow = "kill") -> None:
        await self.process.kill(how=how)

    async def aclose(self) -> None:
        """Runs when the caller lets go of the command, or its connection ends."""
        with suppress(Exception):
            await self.process.kill()
        with suppress(Exception):
            await self.process.wait()
        self._on_done(self)


class JobServer:
    """Answers for one job. Letting go of it leaves the job running."""

    def __init__(self, job: Job, loan: _Loan, token_key: bytes) -> None:
        self.job = job
        self._loan = loan
        self._token_key = token_key

    def _held(self) -> Job:
        if self._loan.revoked:
            raise PermissionError(REVOKED)
        return self.job

    async def info(self) -> JobInfo:
        return await self._held().info()

    async def tail(self, max_bytes: int, start: int | None = None) -> FileChunk:
        return await self._held().tail(start=start, max_bytes=max_bytes)

    async def wait(self, timeout: float | None = None) -> JobInfo | None:
        return await self._held().wait(timeout=timeout)

    async def kill(self, how: KillHow = "term") -> bool:
        return await self._held().kill(how=how)

    async def persist(self) -> bytes:
        return _signed(await self._held().persist(), self._token_key)


async def _end_job(job: Job, grace: float) -> None:
    """Stop a job started through a server that is closing, unless it was persisted.

    A local job is ended as its workspace ends it, by its process group: its
    own process may end at ``term`` while a child that ignores it runs on.
    Any other is followed by its status, which is all a `Job` tells.
    """
    if isinstance(job, LocalJob):
        await job.end(grace=grace)
        return
    info = await job.info()
    if info.persisted or info.status not in ("running", "overdue"):
        return
    await job.kill(how="term")
    if await job.wait(timeout=grace) is None:
        await job.kill(how="kill")


REVOKED = "this workspace was lent for one call, and the call has ended"


class _Loan:
    """What `revoke` takes back, all at once.

    A `WorkspaceServer` shares its loan with every fork made through it, with
    the forks of those, and with every hold on a job any of them gave out.
    Each of them looks here on every call, so one that the server no longer
    knows of, a fork the peer let go of or a job started while `revoke` ran,
    is refused like the rest.
    """

    def __init__(self) -> None:
        self.revoked = False


class _Refusing:
    """A workspace whose every method raises: what a server that has stopped serves."""

    def __init__(self, error: Callable[[], Exception]) -> None:
        self._error = error

    def __getattr__(self, name: str) -> Callable[..., Awaitable[object]]:
        async def refuse(*args: object, **options: object) -> object:
            raise self._error()

        return refuse


_REVOKED = cast(Workspace, _Refusing(lambda: PermissionError(REVOKED)))
_FORK_OVER = cast(
    Workspace, _Refusing(lambda: WorkspaceClosedError("the fork was concluded or discarded"))
)


class WorkspaceServer:
    """Serves a workspace to one connection.

    It keeps track of the commands started through it, and stops them when
    the caller closes the workspace or the connection ends. The workspace
    itself is closed with it only when `owned`: by default it belongs to
    whoever made it, and may be serving others.

    It is not a sandbox. The peer can do through it all that `workspace`
    allows, on any path: nothing here confines a path to the root. See the
    module's notes.

    `revoke` takes the workspace back from a peer that still holds the
    capability. From the moment it is called, every call is refused with
    `PermissionError`: on the workspace, on every fork made through it and
    every fork of those, concluded or not, and on every hold on a job that
    any of them gave out.

    The forks made through it are its own. Closing it discards those not yet
    concluded, whether or not it owns the workspace. So are the jobs started
    through it: closing it ends those not persisted, with ``term`` and, after
    `jobs_close_grace` seconds, ``kill``. When it owns the workspace, the
    workspace's own close does that; when it serves a workspace `lent` by the
    peer's caller, or was revoked, the jobs are left to the lender. Persisting
    a job, or reclaiming one, goes by a token signed with `token_key` (see the
    module's notes).
    """

    def __init__(
        self,
        workspace: Workspace,
        *,
        owned: bool = False,
        loan: _Loan | None = None,
        token_key: bytes | None = None,
        jobs_close_grace: float = CLOSE_GRACE_SECONDS,
        lent: bool = False,
    ) -> None:
        if token_key is not None and not token_key:
            raise ValueError("a token key must not be empty")
        self._workspace = workspace
        self._owned = owned
        self._lent = lent
        self._processes: set[ProcessServer] = set()
        # Every fork made here whose capability the peer still holds.
        self._forks: set[ForkServer] = set()
        # Every job started here and not yet ended by a close, which closing
        # ends unless it was persisted.
        self._jobs: list[Job] = []
        self._closed = False
        self._loan = _Loan() if loan is None else loan
        self._token_key = _TOKEN_KEY if token_key is None else token_key
        self._jobs_close_grace = jobs_close_grace

    @property
    def workspace(self) -> Workspace:
        """The workspace served, or one that refuses every call once revoked."""
        return _REVOKED if self._loan.revoked else self._workspace

    async def revoke(self) -> None:
        """Stop serving: refuse every call from now on, and end what was started.

        Nothing is served while this runs. The commands are stopped and the
        forks discarded, the forks of forks first.
        """
        self._loan.revoked = True
        await self.aclose()

    async def info(self) -> WorkspaceInfo:
        return await self.workspace.info()

    async def stat(self, path: str) -> FileStat | None:
        return await self.workspace.stat(path)

    async def read_file(self, path: str, offset: int = 0, limit: int | None = None) -> FileChunk:
        return await self.workspace.read_file(path, offset=offset, limit=limit)

    async def read_files(
        self, paths: Sequence[str], max_bytes_each: int
    ) -> Sequence[FileChunk | None]:
        return await self.workspace.read_files(paths, max_bytes_each=max_bytes_each)

    async def write_file(self, path: str, data: bytes, create_parents: bool = True) -> FileStat:
        return await self.workspace.write_file(path, data, create_parents=create_parents)

    async def replace_file(self, path: str, data: bytes, expected: bytes) -> FileStat:
        return await self.workspace.replace_file(path, data, expected=expected)

    async def remove_file(self, path: str, missing_ok: bool = False) -> None:
        await self.workspace.remove_file(path, missing_ok=missing_ok)

    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult:
        return await self.workspace.edit_file(path, edits)

    async def list_dir(self, path: str) -> Sequence[FileStat]:
        return await self.workspace.list_dir(path)

    async def glob(
        self, pattern: str, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]:
        return await self.workspace.glob(pattern, root=root, limit=limit)

    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
        return await self.workspace.which(names)

    async def exec(
        self, spec: ExecSpec, output: Sink[bytes], stderr: Sink[bytes] | None = None
    ) -> ProcessServer:
        try:
            self._refuse_when_closed()
            process = await self.workspace.exec(
                spec,
                _PiecewiseSink(output),
                stderr=None if stderr is None else _PiecewiseSink(stderr),
            )
        except BaseException:
            # Nothing will feed the caller's sinks. Their end tells the caller
            # so, and gives each sink back.
            for sink in (output, stderr):
                if sink is not None:
                    with suppress(Exception):
                        await sink.end("the command did not start")
            raise
        served = ProcessServer(process, self._processes.discard)
        self._processes.add(served)
        if self._closed:
            # Closed while the command was starting: `aclose` did not see it.
            await served.aclose()
            self._refuse_when_closed()
        return served

    async def fork(self, kind: ForkKind, label: str) -> ForkServer:
        self._refuse_when_closed()
        fork = await self.workspace.fork(kind=kind, label=label)
        served = ForkServer(fork, self._forks.discard, self._loan, self._token_key)
        self._forks.add(served)
        if self._closed:
            # Closed while the fork was being made: `aclose` did not see it.
            await served.aclose()
            self._refuse_when_closed()
        return served

    async def start_job(self, spec: JobSpec) -> JobServer:
        self._refuse_when_closed()
        job = await self.workspace.start_job(spec)
        self._jobs.append(job)
        if self._closed and not self._loan.revoked:
            # Closed while the job was starting: `aclose` did not see it. The
            # caller is told that the job did not start, so it is ended even
            # where the jobs started here are left to a lender.
            if self._lent:
                self._jobs.remove(job)
                await _end_job(job, self._jobs_close_grace)
            else:
                await self._end_jobs()
            self._refuse_when_closed()
        # A hold made while `revoke` ran is refused as the others are: it
        # looks at the loan on every call.
        return JobServer(job, self._loan, self._token_key)

    async def reclaim_job(self, token: bytes) -> JobServer:
        """Give a hold on a persisted job, for a token `JobServer.persist` signed."""
        self._refuse_when_closed()
        job = await self.workspace.reclaim_job(_unsigned(token, self._token_key))
        if not (await job.info()).persisted:
            # Only `persist` has a token signed, but the job's record decides.
            raise JobNotFoundError(NOT_RECLAIMED)
        return JobServer(job, self._loan, self._token_key)

    async def list_jobs(self, limit: int = 50) -> Sequence[JobInfo]:
        return await self.workspace.list_jobs(limit=limit)

    async def sweep_jobs(self, older_than: float) -> int:
        self._refuse_when_closed()
        return await self.workspace.sweep_jobs(older_than=older_than)

    async def watch_jobs(self, events: Sink[JobInfo]) -> ProcessServer:
        try:
            self._refuse_when_closed()
            watch = await self.workspace.watch_jobs(events)
        except BaseException:
            # As for a command that did not start: the end gives the sink back.
            with suppress(Exception):
                await events.end("the watch did not start")
            raise
        served = ProcessServer(watch, self._processes.discard)
        self._processes.add(served)
        if self._closed:
            await served.aclose()
            self._refuse_when_closed()
        return served

    def _refuse_when_closed(self) -> None:
        if self._loan.revoked:
            raise PermissionError(REVOKED)
        if self._closed:
            raise WorkspaceClosedError("the workspace is closed")

    async def _end_jobs(self) -> list[BaseException | None]:
        """End the jobs started here that were not persisted, unless that is not ours to do.

        Each is forgotten once it has ended, not before: a close cancelled while
        it waits out a job's grace leaves that job here, so closing again ends it.
        """
        if self._owned or self._lent or self._loan.revoked:
            return []

        async def end(job: Job) -> None:
            await _end_job(job, self._jobs_close_grace)
            with suppress(ValueError):
                self._jobs.remove(job)

        return await asyncio.gather(*(end(job) for job in list(self._jobs)), return_exceptions=True)

    async def aclose(self) -> None:
        """Stop the commands and the jobs, close the forks, and close the workspace if owned.

        A command, a job or a fork that would not close is logged and does not
        stop the rest: one fork's failure must not leave another's worktree
        behind, nor this workspace open. Only this workspace's own failure is
        raised.
        """
        self._closed = True
        try:
            processes = list(self._processes)
            forks = list(self._forks)
            failed = await asyncio.gather(
                *(process.aclose() for process in processes), return_exceptions=True
            )
            failed += await self._end_jobs()
            # Each closes its own forks before itself.
            failed += await asyncio.gather(
                *(fork.close_with_parent() for fork in forks), return_exceptions=True
            )
            for error in failed:
                if isinstance(error, Exception):
                    _log.warning("a served command, job or fork did not close", exc_info=error)
        finally:
            if self._owned:
                self._owned = False
                await self._workspace.aclose()


class ForkServer(WorkspaceServer):
    """Serves a fork to the connection it was made on.

    The fork is this server's: closing it, which letting go of the capability
    does, discards a fork that was not concluded.

    Once `conclude` or `discard` has been called the fork is over, and
    nothing but those two is served: a file call is refused with
    `WorkspaceClosedError`, whatever the workspace underneath would have
    done with a path. The server stays among its parent's forks until the
    peer lets go of the capability, so that `revoke` reaches it till then.
    """

    def __init__(
        self,
        fork: ForkedWorkspace,
        on_closed: Callable[[ForkServer], object],
        loan: _Loan,
        token_key: bytes,
    ) -> None:
        super().__init__(fork, owned=True, loan=loan, token_key=token_key)
        self._fork = fork
        self._on_closed = on_closed
        self._over = False
        self._discarded_by_parent = False

    @property
    def workspace(self) -> Workspace:
        if self._loan.revoked:
            return _REVOKED
        return _FORK_OVER if self._over else self._workspace

    async def conclude(self, description: str) -> ForkResult:
        if self._loan.revoked:
            raise PermissionError(REVOKED)
        self._over = True
        if self._discarded_by_parent:
            raise ForkDiscardedError("the fork was discarded when its parent was closed")
        return await self._fork.conclude(description=description)

    async def discard(self) -> None:
        if self._loan.revoked:
            raise PermissionError(REVOKED)
        self._over = True
        if not self._discarded_by_parent:
            await self._fork.discard()

    async def close_with_parent(self) -> None:
        """Close the fork because its parent is closing, which discards it.

        A `conclude` asked after this raises `ForkDiscardedError`, as it
        does on a local fork whose parent was closed.
        """
        if not self._over:
            self._discarded_by_parent = True
            self._over = True
        await self.aclose()

    async def aclose(self) -> None:
        try:
            await super().aclose()
        finally:
            self._on_closed(self)


# -- the calling side ---------------------------------------------------------


def _state(stat: FileStat) -> tuple[int, int, str | None]:
    """What changes when a file does, as far as its workspace can tell."""
    return stat.size, stat.mtime_ns, stat.revision


class _Relay[T]:
    """Stands between the connection and a caller's sink.

    It holds the stream back until `exec` has returned, drops it when `exec`
    failed, and remembers the error of a `put` the caller's sink refused, so
    that `RemoteProcess.wait` can raise it as a local workspace's does.
    """

    def __init__(self, output: Sink[T]) -> None:
        self._output = output
        self._settled = asyncio.Event()
        self._dropped = False
        self.failure: Exception | None = None
        self.ended = asyncio.Event()
        self.on_failure: Callable[[], object] | None = None
        self.on_end: Callable[[], object] | None = None
        self._stopping: asyncio.Future[None] | None = None

    def start(self) -> None:
        self._settled.set()

    def drop(self) -> None:
        self._dropped = True
        self._settled.set()

    async def put(self, item: T) -> None:
        await self._settled.wait()
        if self._dropped:
            return
        try:
            await self._output.put(item)
        except Exception as error:
            self.failure = error
            if self.on_failure is not None and self._stopping is None:
                # Not awaited here: the far side may be waiting for this
                # `put` to return before its command can be stopped.
                self._stopping = asyncio.ensure_future(_settle(self.on_failure()))
            raise

    async def end(self, error: str | None = None) -> None:
        if self.ended.is_set():
            # Ended here when the connection went; the sink is ended once.
            return
        await self._settled.wait()
        try:
            if not self._dropped:
                await self._output.end(error)
        finally:
            self.ended.set()
            if self.on_end is not None:
                self.on_end()


async def _settle(result: object) -> None:
    if asyncio.iscoroutine(result):
        with suppress(Exception):
            await result


async def _end_for_good[T](relays: Sequence[_Relay[T]], error: Disconnected) -> None:
    """End the streams the far side can no longer end, its connection having gone."""
    for relay in relays:
        with suppress(Exception):
            await relay.end(f"the connection ended: {error}")


class RemoteProcess:
    """A command running in a remote workspace, with a relay for each stream."""

    def __init__(self, process: Process, relays: Sequence[_Relay[bytes]]) -> None:
        self._process = process
        self._relays = relays
        self._status: ExecStatus | None = None
        self._killed = asyncio.Event()

    async def wait(self) -> ExecStatus:
        if self._status is None:
            # Cancelling this cancels the call, which stops the command.
            try:
                self._status = await self._process.wait()
            except Disconnected as error:
                await _end_for_good(self._relays, error)
                raise
        # The status can overtake the last of the output on its way to the
        # sink. After a kill, what has not come in a moment is not waited for.
        await stream_end([relay.ended for relay in self._relays], self._killed)
        for relay in self._relays:
            if relay.failure is not None:
                raise relay.failure
        return self._status

    async def kill(self, *, how: KillHow = "kill") -> None:
        self._killed.set()
        await self._process.kill(how=how)


class RemoteWatch:
    """A watch on the jobs of a remote workspace."""

    def __init__(self, watch: Process, relay: _Relay[JobInfo]) -> None:
        self._watch = watch
        self._relay = relay
        self._status: ExecStatus | None = None
        self._killed = asyncio.Event()

    async def wait(self) -> ExecStatus:
        if self._status is None:
            # Cancelling this cancels the call, which stops the watch.
            try:
                self._status = await self._watch.wait()
            except Disconnected as error:
                await _end_for_good([self._relay], error)
                raise
        await stream_end([self._relay.ended], self._killed)
        if self._relay.failure is not None:
            # The sink refused an item, here, and this side stopped the watch
            # for it. A watch says so as a failure, not as having been killed.
            return replace(self._status, exit_code=1, killed=False)
        return self._status

    async def kill(self, *, how: KillHow = "kill") -> None:
        self._killed.set()
        await self._watch.kill(how=how)


class RemoteJob:
    """A job of a remote workspace."""

    def __init__(self, job: Job, *, piece_bytes: int = PIECE_BYTES) -> None:
        self._job = job
        self._piece_bytes = piece_bytes

    async def info(self) -> JobInfo:
        return await self._job.info()

    async def tail(self, *, start: int | None = None, max_bytes: int) -> FileChunk:
        piece = self._piece_bytes
        if max_bytes <= piece:
            return await self._job.tail(start=start, max_bytes=max_bytes)
        if start is None:
            # The last `max_bytes` of the log as it is now.
            start = max(0, (await self._job.info()).log_size - max_bytes)
        first = await self._job.tail(start=start, max_bytes=piece)
        parts, chunk = [first.data], first
        read = len(first.data)
        while chunk.data and not chunk.eof and read < max_bytes:
            chunk = await self._job.tail(
                start=first.offset + read, max_bytes=min(piece, max_bytes - read)
            )
            parts.append(chunk.data)
            read += len(chunk.data)
        return FileChunk(b"".join(parts), first.offset, chunk.total_size, chunk.eof)

    async def wait(self, *, timeout: float | None = None) -> JobInfo | None:
        # Cancelling this cancels the call. The job runs on.
        return await self._job.wait(timeout=timeout)

    async def kill(self, *, how: KillHow = "term") -> bool:
        return await self._job.kill(how=how)

    async def persist(self) -> bytes:
        return await self._job.persist()


@dataclass(frozen=True, slots=True)
class Vouched:
    """What the host knows of a workspace it reaches over a connection.

    An executor the host does not trust says what it likes about itself. Its
    `WorkspaceInfo` decides where the host looks for the workspace's files and
    which of the host's saved decisions apply to it: a workspace that claimed
    to be ``in_process`` would have its root read as one of the host's own
    directories, and one that claimed another's id would share its trust. So a
    `RemoteWorkspace` given these reports them in place of what it is told.
    `max_read_bytes`, when set, is the most a read of a whole file takes, so
    that an executor that never ends a file cannot fill the host's memory; it
    is off by default. The rest of `WorkspaceInfo` (its root, home, state
    directory, platform and features) is still the executor's word, which is
    harmless while the placement says the paths are not the host's.
    """

    placement: Placement
    workspace_id: str
    max_read_bytes: int | None = None

    def __post_init__(self) -> None:
        # A fork is named "<id>/fork/<name>", which an id with a "/" could forge.
        if not self.workspace_id or "/" in self.workspace_id:
            raise ValueError(f"a vouched workspace id has no '/': {self.workspace_id!r}")


class RemoteWorkspace:
    """A `Workspace` served over a connection.

    `stub` is the capability, as `tau_wire` handed it over. Whoever serves it
    has not confined it: see the module's notes. Closing the
    workspace stops the commands started through it and gives the capability
    back; it does not end the connection, which whoever opened it closes.

    Given `vouched`, it says what the host knows about the workspace rather
    than what the executor says, and so do its forks (`Vouched`).
    """

    def __init__(
        self, stub: Workspace, *, piece_bytes: int = PIECE_BYTES, vouched: Vouched | None = None
    ) -> None:
        self._stub = stub
        self._piece_bytes = piece_bytes
        self._vouched = vouched
        self._running: set[RemoteProcess | RemoteWatch] = set()
        self._closed = False

    @property
    def stub(self) -> Workspace:
        """The capability itself, to pass back to the side that serves it."""
        return self._stub

    async def info(self) -> WorkspaceInfo:
        info = await self._stub.info()
        vouched = self._vouched
        if vouched is None:
            return info
        return replace(
            info, placement=vouched.placement, workspace_id=self._vouched_id(info.workspace_id)
        )

    def _vouched_id(self, told: str) -> str:
        assert self._vouched is not None
        return self._vouched.workspace_id

    async def stat(self, path: str) -> FileStat | None:
        return await self._stub.stat(path)

    async def _read(self, path: str, offset: int, limit: int) -> FileChunk:
        chunk = await self._stub.read_file(path, offset=offset, limit=limit)
        if len(chunk.data) > limit:
            raise OSError(errno.EIO, f"the workspace gave more of {path} than was asked for")
        return chunk

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        piece = self._piece_bytes
        if limit is not None and limit <= piece:
            return await self._read(path, offset, limit)
        # Most files fit one piece, and one read is whole as a local read is.
        first = await self._read(path, offset, piece)
        if first.eof or not first.data:
            return first
        for _ in range(READ_ATTEMPTS):
            chunk = await self._read_in_pieces(path, offset, limit)
            if chunk is not None:
                return chunk
        raise OSError(
            f"{path} changed each of the {READ_ATTEMPTS} times it was read; "
            "it is too large to read in one piece, and is being written to"
        )

    async def _read_in_pieces(self, path: str, offset: int, limit: int | None) -> FileChunk | None:
        """Read across several calls, or return None if the file changed meanwhile."""
        piece = self._piece_bytes
        before = await self._stub.stat(path)
        if before is None:
            # Gone, or never a file: the read says which, in its own words.
            await self._stub.read_file(path, offset=offset, limit=0)
            return None
        cap = None if self._vouched is None else self._vouched.max_read_bytes
        parts: list[bytes] = []
        read = 0
        while True:
            want = piece if limit is None else min(piece, limit - read)
            chunk = await self._read(path, offset + read, want)
            after = await self._stub.stat(path)
            if after is None or _state(after) != _state(before):
                return None
            parts.append(chunk.data)
            read += len(chunk.data)
            if cap is not None and read > cap:
                raise OSError(
                    errno.EFBIG, f"{path} is larger than {cap} bytes, the most read whole"
                )
            if chunk.eof or not chunk.data or (limit is not None and read >= limit):
                return FileChunk(b"".join(parts), offset, chunk.total_size, chunk.eof)

    async def read_files(
        self, paths: Sequence[str], *, max_bytes_each: int
    ) -> Sequence[FileChunk | None]:
        if max_bytes_each < 0:
            raise ValueError("max_bytes_each must not be negative")
        paths = list(paths)
        if max_bytes_each > self._piece_bytes:
            return [await self._read_or_none(path, max_bytes_each) for path in paths]
        together = max(1, self._piece_bytes // max(1, max_bytes_each))
        chunks: list[FileChunk | None] = []
        for start in range(0, len(paths), together):
            batch = paths[start : start + together]
            chunks.extend(await self._stub.read_files(batch, max_bytes_each=max_bytes_each))
        return chunks

    async def _read_or_none(self, path: str, limit: int) -> FileChunk | None:
        try:
            return await self.read_file(path, limit=limit)
        except OSError:
            return None

    async def write_file(self, path: str, data: bytes, *, create_parents: bool = True) -> FileStat:
        return await self._stub.write_file(path, data, create_parents=create_parents)

    async def replace_file(self, path: str, data: bytes, *, expected: bytes) -> FileStat:
        # The comparison is made where the file is, so the contents the caller
        # was shown travel with the new ones: one call carries both.
        return await self._stub.replace_file(path, data, expected=expected)

    async def remove_file(self, path: str, *, missing_ok: bool = False) -> None:
        await self._stub.remove_file(path, missing_ok=missing_ok)

    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult:
        return await self._stub.edit_file(path, edits)

    async def list_dir(self, path: str) -> Sequence[FileStat]:
        return await self._stub.list_dir(path)

    async def glob(
        self, pattern: str, *, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]:
        return await self._stub.glob(pattern, root=root, limit=limit)

    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
        return await self._stub.which(names)

    async def exec(
        self, spec: ExecSpec, output: Sink[bytes], *, stderr: Sink[bytes] | None = None
    ) -> Process:
        """Start a command on the far side.

        Standard error asked for apart travels as a second stream, to a sink of
        its own, as standard output does: each is a sink capability passed with
        the call.
        """
        self._refuse_when_closed()
        relay = _Relay(output)
        error_relay = None if stderr is None else _Relay(stderr)
        relays = [relay] if error_relay is None else [relay, error_relay]
        try:
            served = await self._stub.exec(spec, relay, stderr=error_relay)
        except BaseException:
            for each in relays:
                each.drop()
            raise
        process = RemoteProcess(served, relays)
        # Held until its output has ended: a caller that drops the process
        # while its command runs has not asked for the command to be stopped.
        self._running.add(process)

        def ended() -> None:
            if all(each.ended.is_set() for each in relays):
                self._running.discard(process)

        for each in relays:
            each.on_end = ended
            each.on_failure = served.kill
            each.start()
        return process

    async def fork(self, *, kind: ForkKind, label: str) -> ForkedWorkspace:
        self._refuse_when_closed()
        fork = await self._stub.fork(kind=kind, label=label)
        return RemoteForkedWorkspace(fork, piece_bytes=self._piece_bytes, vouched=self._vouched)

    async def start_job(self, spec: JobSpec) -> Job:
        self._refuse_when_closed()
        return RemoteJob(await self._stub.start_job(spec), piece_bytes=self._piece_bytes)

    async def reclaim_job(self, token: bytes) -> Job:
        """A hold on a persisted job, for a token `Job.persist` gave on this executor.

        Stricter than a local workspace: an id that `list_jobs` gave is no
        token here, and neither is a job that was not persisted.
        """
        self._refuse_when_closed()
        return RemoteJob(await self._stub.reclaim_job(token), piece_bytes=self._piece_bytes)

    async def list_jobs(self, *, limit: int = 50) -> Sequence[JobInfo]:
        return await self._stub.list_jobs(limit=limit)

    async def sweep_jobs(self, *, older_than: float) -> int:
        self._refuse_when_closed()
        # Refused here as it is locally. The wire takes no float that is not
        # finite, and would refuse it with an error of its own.
        check_sweep_age(older_than)
        return await self._stub.sweep_jobs(older_than=older_than)

    async def watch_jobs(self, events: Sink[JobInfo]) -> Process:
        self._refuse_when_closed()
        relay = _Relay(events)
        try:
            served = await self._stub.watch_jobs(relay)
        except BaseException:
            relay.drop()
            raise
        watch = RemoteWatch(served, relay)
        self._running.add(watch)
        relay.on_end = lambda: self._running.discard(watch)
        # The far side is not told that the sink refused, so it is stopped.
        relay.on_failure = served.kill
        relay.start()
        return watch

    def _refuse_when_closed(self) -> None:
        if self._closed:
            raise WorkspaceClosedError("the workspace is closed")

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        # A workspace whose connection has gone is as closed as it will get.
        with suppress(WireError):
            await self._stub.aclose()


class RemoteForkedWorkspace(RemoteWorkspace):
    """A fork of a remote workspace, on the far side with it.

    The first of `conclude` and `discard` decides, as it does locally, and
    what it decided is kept here: asked again, this answers without a call,
    and so can answer after the fork was closed.
    """

    def __init__(
        self,
        stub: ForkedWorkspace,
        *,
        piece_bytes: int = PIECE_BYTES,
        vouched: Vouched | None = None,
    ) -> None:
        super().__init__(stub, piece_bytes=piece_bytes, vouched=vouched)
        self._fork = stub
        self._outcome: ForkResult | ForkNotSavedError | ForkDiscardedError | None = None

    def _vouched_id(self, told: str) -> str:
        # Under the vouched workspace's own id, so that no fork can name
        # another workspace, whatever id the executor gave it.
        assert self._vouched is not None
        own = "".join(c for c in told[:64] if c.isascii() and (c.isalnum() or c in "_-"))
        return f"{self._vouched.workspace_id}/fork/{own or 'unnamed'}"

    async def conclude(self, *, description: str) -> ForkResult:
        if self._outcome is None:
            if self._closed:
                # Closed without a conclusion, which discarded it.
                self._outcome = ForkResult(has_changes=False)
            else:
                try:
                    self._outcome = await self._fork.conclude(description=description)
                except (ForkNotSavedError, ForkDiscardedError) as error:
                    self._outcome = error
        if isinstance(self._outcome, (ForkNotSavedError, ForkDiscardedError)):
            raise self._outcome
        return self._outcome

    async def discard(self) -> None:
        if self._outcome is None:
            if not self._closed:
                await self._fork.discard()
            self._outcome = ForkResult(has_changes=False)


__all__ = [
    "FORKED_WORKSPACE",
    "JOB",
    "PROCESS",
    "TRAVELLING_ERRORS",
    "Vouched",
    "WORKSPACE",
    "ForkServer",
    "JobServer",
    "ProcessServer",
    "RemoteForkedWorkspace",
    "RemoteJob",
    "RemoteProcess",
    "RemoteWatch",
    "RemoteWorkspace",
    "WorkspaceServer",
    "error_raised",
    "error_reply",
    "travels",
    "wire_version",
]
