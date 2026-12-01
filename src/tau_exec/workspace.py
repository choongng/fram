"""The `Workspace` interface: files and processes on an executor, as plain data.

A workspace is where a session's tools act: a directory tree and the commands
run in it. Everything that touches the project goes through this interface, so
that the same caller works whether the workspace is in this process, in another
process, or in a container.

Every method is async and takes and returns plain data. Paths are strings in the
executor's namespace: a relative path is resolved against the workspace root,
and a leading ``~`` against the executor's home directory. The interface
enforces no path policy; an absolute path anywhere the executor can reach is
accepted, as the built-in tools accept one today.

A path is not tidied beyond what joining it to the root does. ``.`` segments and
a trailing slash are dropped, but ``..`` segments are kept and left to the
executor to follow, so ``pkg/../a.py`` is found only where ``pkg`` is a
directory, and the paths that come back still hold the ``..``. ``~name`` is the
home directory of that user where the executor has users.

Errors a caller may rely on, raised alike by every implementation:

- `FileNotFoundError` when a path that must exist does not, or when a path
  starts with ``~`` and there is no such home directory (no home at all, or
  ``~name`` for an unknown user). The second carries `NO_HOME_DIRECTORY` as
  its message;
- `IsADirectoryError` when a file operation is given a directory;
- `OSError` with ``errno.EINVAL`` when `read_file` or `write_file` is given
  something that is neither a file nor a directory (a pipe, a socket, a
  device), which a read or a write could wait on for ever. It is refused
  before any is begun;
- `NotADirectoryError` when a directory operation is given a file, or when a
  path runs through a file (``plain.txt/a/b``);
- `ValueError` for arguments that cannot be honoured (a negative offset, a glob
  pattern that is absolute or has a ``.`` or ``..`` segment, an `ExecSpec`
  naming both a command and an argv);
- `tau_exec.errors.ToolInputError`, itself a `ValueError`, when `edit_file`
  cannot apply an edit. Its message is written for the model to read.

`stat` is the exception among the path errors: it answers ``None`` for a path
that is missing or runs through a file.

`fork` raises `ForkUnavailableError` when the workspace cannot make the copy
asked for.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NewType, Protocol

WsPath = NewType("WsPath", str)
"""A path in the executor's namespace. It is never opened on the loop's host."""

Placement = Literal["in_process", "local_process", "container", "vm"]
FileKind = Literal["file", "dir", "symlink", "other"]
KillHow = Literal["term", "kill"]
ForkKind = Literal["worktree", "sandbox"]
JobStatus = Literal["running", "overdue", "done", "lost", "unreadable"]
"""``overdue`` is running past its deadline. ``lost`` ended with no record of how.
``unreadable`` is a job whose record the executor cannot make sense of."""


@dataclass(frozen=True, slots=True)
class WorkspaceInfo:
    """What a workspace says about itself. Fetched once and cached by callers."""

    workspace_id: str
    """Stable for the life of this workspace."""
    root: WsPath
    """Absolute; what tools call "the current directory"."""
    home: WsPath | None
    """What ``~`` expands to on the executor."""
    state_dir: WsPath
    """A directory the executor owns, outside `root`, for its own files."""
    platform: str
    """``sys.platform`` as the executor sees it."""
    shell: str | None
    """The shell executable `ExecSpec.command` runs under, when one was resolved."""
    shell_is_bash: bool
    placement: Placement
    features: frozenset[str]
    """Optional abilities, such as ``"jobs"`` or ``"fork:worktree"``."""


@dataclass(frozen=True, slots=True)
class FileStat:
    """One entry of the tree.

    `Workspace.stat` follows symbolic links, so it reports ``"symlink"`` only
    for a link that leads nowhere: its target is missing, or it is part of a
    loop. `Workspace.list_dir` does not follow them, so a link is listed as a
    ``"symlink"`` whatever it points at.
    """

    path: WsPath
    """Absolute, with ``~`` expanded and any ``..`` kept as the caller wrote it."""
    kind: FileKind
    size: int
    mtime_ns: int
    revision: str | None = None
    """A mark that differs once the file was written to or replaced, or None.

    It is for comparing with another stat of the same path and for nothing
    else. It sees what the size and the modification time can both miss: a
    copy that keeps the time, a file renamed into place. A workspace that
    cannot tell gives None.
    """


@dataclass(frozen=True, slots=True)
class FileChunk:
    """Part of a file's bytes, with enough to tell whether more remain."""

    data: bytes
    offset: int
    total_size: int
    """Size of the whole file when it was read."""
    eof: bool


@dataclass(frozen=True, slots=True)
class TextEdit:
    """One exact replacement: `old_text` must occur once in the file."""

    old_text: str
    new_text: str


@dataclass(frozen=True, slots=True)
class EditResult:
    """What `Workspace.edit_file` changed."""

    path: WsPath
    diff: str
    """The display diff the edit tool returns."""
    patch: str
    """The same change as a unified patch."""
    first_changed_line: int | None


@dataclass(frozen=True, slots=True)
class ExecSpec:
    """A command to run. Exactly one of `command` and `argv` is set."""

    command: str | None = None
    """Run under the executor's shell."""
    argv: Sequence[str] | None = None
    """Run directly, with no shell."""
    cwd: WsPath | None = None
    """Defaults to the workspace root."""
    env: Mapping[str, str] | None = None
    """Additions to the executor's environment."""
    timeout: float | None = None
    """Seconds the command may run, enforced by the executor. Positive.

    The time a sink takes to accept output is not counted, but only while the
    output waiting for it fits the executor's buffer (see `Workspace.exec`).
    """
    stdin: bytes | None = None
    """``None`` gives the command an empty standard input."""
    unset: tuple[str, ...] = ()
    """Names taken out of the executor's environment before `env` is added.

    A name both here and in `env` is set, to its value in `env`.
    """
    contained: bool = False
    """Kill what the command left running when it exits.

    A command and everything it starts form one process group, which a timeout
    or a kill ends whole. With this set the group is killed at a normal exit
    too, so nothing the command started outlives the call: a process it left
    in the background holding its output open is killed with the rest, and the
    output gets the same short grace as after a kill. A process that left the
    group is not reached. Where there are no process groups (Windows) it does
    nothing.
    """
    scratch: bool = False
    """Give the command a fresh directory of its own as ``TMPDIR``.

    The directory is made under the executor's state directory before the
    command starts and removed when it ends, however it ends. It is set in the
    environment before `unset` and `env` are applied.
    """

    def __post_init__(self) -> None:
        if (self.command is None) == (self.argv is None):
            raise ValueError("ExecSpec needs exactly one of command and argv")
        if isinstance(self.unset, str):
            raise ValueError("ExecSpec.unset is a sequence of names, not one string")
        # Any sequence is taken; it is kept as a tuple, as it travels.
        object.__setattr__(self, "unset", tuple(self.unset))
        if self.argv is not None and not self.argv:
            raise ValueError("ExecSpec.argv must name a program")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("ExecSpec.timeout must be positive")


@dataclass(frozen=True, slots=True)
class ExecStatus:
    """How a command ended."""

    exit_code: int | None
    """The command's return code, which on POSIX is negative for a signal."""
    timed_out: bool
    killed: bool
    """The executor stopped it: a timeout, `Process.kill`, or a cancelled wait."""
    duration_seconds: float


class Sink[T](Protocol):
    """Where a stream is delivered. `put` returns when the receiver has room.

    Whoever feeds a sink ends it exactly once: with no error when the stream is
    complete, and with one when it was cut short, whether by a failure of the
    source or by a `put` that raised.
    """

    async def put(self, item: T) -> None: ...

    async def end(self, error: str | None = None) -> None: ...


class Process(Protocol):
    """A running command.

    Cancelling the task that awaits `wait` kills the command and everything it
    started. `kill` is for a caller that wants the exit status afterwards.
    """

    async def wait(self) -> ExecStatus: ...

    async def kill(self, *, how: KillHow = "kill") -> None: ...


@dataclass(frozen=True, slots=True)
class ForkResult:
    """What a fork left behind when it was concluded."""

    has_changes: bool
    ref: str | None = None
    """Where the changes were saved in the parent: for a worktree, a branch."""
    patch: bytes | None = None
    """The changes themselves, from a kind that can leave no ref in the parent."""


@dataclass(frozen=True, slots=True)
class JobSpec:
    """A command to start as a job: one that outlives the call that started it."""

    label: str
    """What a listing calls the job."""
    argv: Sequence[str]
    """Run directly, with no shell."""
    cwd: WsPath | None = None
    """Defaults to the workspace root. A relative one is anchored there."""
    env: Mapping[str, str] | None = None
    """Additions to the executor's environment."""
    cap_seconds: float | None = None
    """Seconds the job may run before the executor ends it. Positive."""
    log_max_bytes: int = 0
    """Bytes the log may reach before the executor kills the job. 0 is no limit."""
    owner: str | None = None
    """Who started it, such as a session ID. Recorded with the job and read back
    as `JobInfo.owner`. The executor does not act on it."""

    def __post_init__(self) -> None:
        if not self.argv:
            raise ValueError("JobSpec.argv must name a program")
        if self.cap_seconds is not None and self.cap_seconds <= 0:
            raise ValueError("JobSpec.cap_seconds must be positive")
        if self.log_max_bytes < 0:
            raise ValueError("JobSpec.log_max_bytes must not be negative")


@dataclass(frozen=True, slots=True)
class JobInfo:
    """What a job is at one moment. It names no process and no file."""

    id: str
    """Unique in the executor's registry. IDs sort in the order jobs started."""
    label: str
    argv: tuple[str, ...]
    cwd: WsPath
    status: JobStatus
    started_at: float
    """Seconds since the epoch, by the executor's clock, as are the next two."""
    deadline: float | None
    exit_code: int | None
    """The command's return code, which on POSIX is negative for a signal."""
    ended_at: float | None
    outcome: str | None
    """How a finished job ended: ``exited``, ``signalled``, ``timeout`` (its cap
    ran out) or ``log_overflow`` (its log outgrew `JobSpec.log_max_bytes`)."""
    log_size: int
    """Bytes in the log now."""
    reason: str | None = None
    """Why the job is ``unreadable``, in the executor's words. None otherwise."""
    owner: str | None = None
    """`JobSpec.owner` as the job was started with, or None when it named none."""
    persisted: bool = False
    """Whether `Job.persist` was called, by any holder, so that the job outlives
    the workspace that started it."""


class Job(Protocol):
    """A job the holder may read, wait for and stop.

    The job's standard output and standard error go to one log, which the
    executor keeps and `tail` reads. Nothing here depends on the job still
    running, or on its record still being kept: a job whose record is gone
    reads ``unreadable``.

    A job belongs to the workspace that started it and is ended when that
    workspace closes, unless `persist` was called first.
    """

    async def info(self) -> JobInfo: ...

    async def tail(self, *, start: int | None = None, max_bytes: int) -> FileChunk:
        """Read at most `max_bytes` of the log.

        From byte `start` onward, or the last `max_bytes` of it when `start` is
        left out. `FileChunk.offset` is where the data begins, so a caller that
        follows a log passes ``offset + len(data)`` as the next `start`. A
        `start` at or past the end reads nothing, and is not an error.
        """
        ...

    async def wait(self, *, timeout: float | None = None) -> JobInfo | None:
        """Wait until the job is over and return what it is then.

        None when `timeout` seconds pass first. Cancelling the wait leaves the
        job running.
        """
        ...

    async def kill(self, *, how: KillHow = "term") -> bool:
        """Signal the job and everything it started. False when nothing was there.

        The job is over some time after this returns; `wait` says when.
        """
        ...

    async def persist(self) -> bytes:
        """Let the job outlive the workspace that started it, and name it.

        From here on closing the workspace leaves the job running: it ends by
        itself, at its cap, or when somebody kills it. What is returned is a
        token for `Workspace.reclaim_job`, which gives a `Job` for this job to
        whoever presents it, in this session or a later one. The token is a
        secret between the caller and the executor, and its bytes mean nothing
        to anyone else. Calling this again returns a token for the same job.
        Raises `JobNotFoundError` when the job's record is gone or cannot be
        marked, and the job is then left to end with its workspace.
        """
        ...


class Workspace(Protocol):
    """Files and processes on one executor, rooted at one directory."""

    async def info(self) -> WorkspaceInfo: ...

    async def stat(self, path: str) -> FileStat | None:
        """Describe `path`, or return ``None`` when nothing is there."""
        ...

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        """Return up to `limit` bytes of a file from `offset`.

        Only a regular file is read. A pipe, a socket or a device is refused,
        as the module's notes say, and a link is followed to what it leads to.
        """
        ...

    async def read_files(
        self, paths: Sequence[str], *, max_bytes_each: int
    ) -> Sequence[FileChunk | None]:
        """Read the head of several files at once.

        The result has one entry per path, in order. A path that cannot be read
        gives ``None`` instead of failing the others: it is missing, is not a
        regular file, or the executor is refused it.
        """
        ...

    async def write_file(self, path: str, data: bytes, *, create_parents: bool = True) -> FileStat:
        """Replace a file's contents, creating it if needed."""
        ...

    async def replace_file(self, path: str, data: bytes, *, expected: bytes) -> FileStat:
        """Replace a file's contents if they are still `expected`, all at once.

        The save of an editor: it was shown `expected`, and writes `data` over
        it only if nothing else has. The new contents are written beside the
        file and moved into its place, so a reader sees the old file or the
        new one and never a part of either. The file keeps its mode. A link is
        followed, and stays a link: it is the file it leads to that is
        replaced.

        Raises `FileChangedError` when the file no longer holds `expected`,
        `FileNotFoundError` when it is gone, and `PermissionError` when it may
        not be written, which includes a file with no write bit set even where
        this process could write it anyway. Nothing is written in any of
        these cases.
        """
        ...

    async def remove_file(self, path: str, *, missing_ok: bool = False) -> None:
        """Remove a file, or a link: never a directory.

        A link at the end of the path is not followed. It is the link that
        goes, whatever it leads to, as ``rm`` removes one; links earlier in
        the path are followed as they are for any call.

        Raises `FileNotFoundError` when nothing is there, unless `missing_ok`,
        and `IsADirectoryError` for a directory, which is left as it was.
        """
        ...

    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult:
        """Replace exact pieces of text in a UTF-8 file, all or none.

        Every edit is matched against the file as it was, not against the result
        of the edits before it. The read and the write happen under one lock, so
        concurrent edits and writes of one path through this process do not lose
        each other's work.

        The file is read and written as text. A leading byte-order mark is kept.
        Line endings are not: ``\\r\\n`` and a lone ``\\r`` are read as ``\\n``,
        and the file is written back with the line ending of the executor's
        platform (``\\n`` everywhere but Windows), on every line and not only on
        the ones edited.

        Raises `ToolInputError` when the file is missing or is a directory, and
        when an edit's old text is empty, absent or ambiguous, when two edits
        overlap, or when nothing would change. A file that is not UTF-8 raises
        `UnicodeDecodeError`. Nothing is written in any of these cases.
        """
        ...

    async def list_dir(self, path: str) -> Sequence[FileStat]:
        """List a directory's entries, sorted by name."""
        ...

    async def glob(
        self, pattern: str, *, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]:
        """Return the paths under `root` that match a relative pattern.

        ``*`` and ``?`` match within one name, and a ``**`` segment matches any
        number of directories. A pattern that ends in ``/`` or in ``**`` matches
        directories only. A ``.`` or ``..`` segment is refused with
        `ValueError`: name the directory with `root` instead. The result is
        sorted, and holds at most `limit` paths.
        """
        ...

    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
        """Find programs on the executor's ``PATH``.

        A name that is an absolute path, or has a separator in it, is not
        searched for. It is taken as a path, relative to the workspace root,
        and found when a program is there.
        """
        ...

    async def exec(
        self, spec: ExecSpec, output: Sink[bytes], *, stderr: Sink[bytes] | None = None
    ) -> Process:
        """Start a command.

        Its standard output and standard error arrive on `output` as one merged
        stream of raw bytes, which is ended once when the command has finished.
        Given `stderr`, standard error arrives there instead, as a stream of its
        own, and `output` has standard output alone. Each sink is ended once,
        and what is said below of `output` holds of both. A chunk can end in the
        middle of a character, so a caller that wants text decodes the stream
        incrementally.

        The executor reads ahead of the sink by a bounded amount (about a
        megabyte in `LocalWorkspace`). Within that bound a slow sink delays
        `Process.wait` and nothing else. Beyond it the command is held back by
        its own unread output, so a slow sink can push it over `spec.timeout`.
        When a command is killed, by its timeout or by a caller, the sink gets a
        short grace to take what was read; output still undelivered after it,
        or still in a pipe that a surviving process holds open, is dropped, and
        the sink is ended without an error.
        """
        ...

    async def fork(self, *, kind: ForkKind, label: str) -> ForkedWorkspace:
        """Make a private copy of this workspace for one piece of work.

        ``"worktree"`` is a detached `git worktree` of the repository that
        holds the root, at the commit checked out there and rooted at the same
        subdirectory of it. Changes not yet committed in this workspace are not
        in the copy, and a root that is not in the commit, because nothing in
        it has been committed, is made there empty. `label` names the work:
        the branch its changes are saved on is ``tau-agent-<label>``. It must
        pass `check_fork_label`, and a label that does not is a `ValueError`,
        raised before anything is made.

        Raises `ForkUnavailableError` when the copy cannot be made: the kind is
        not one this workspace offers (`WorkspaceInfo.features` lists
        ``"fork:<kind>"`` for each it does), the root is not in a git
        repository, the repository has no commit yet, or git refused.

        The fork belongs to this workspace. Closing this workspace discards
        every fork of it that has not been concluded.
        """
        ...

    async def start_job(self, spec: JobSpec) -> Job:
        """Start a command that outlives this call, and return a hold on it.

        The job runs in a session of its own with an empty standard input, and
        the executor keeps its log. Unlike a command from `exec` it is not tied
        to a wait: nobody need hold the `Job` for it to run to its end.

        The job is this workspace's: closing the workspace ends it, with a
        ``term`` and then a ``kill``, unless `Job.persist` was called.

        Raises `JobsUnavailableError` when this workspace runs no jobs
        (`WorkspaceInfo.features` lists ``"jobs"`` when it does), and `OSError`
        when the job could not be started: its working directory is missing,
        or its program cannot be found.
        """
        ...

    async def reclaim_job(self, token: bytes) -> Job:
        """Return a hold on the job a token from `Job.persist` names.

        The job may have been started by another workspace on the same
        executor, in a session that is long over. It stays persistent: closing
        this workspace does not end it.

        An executor whose tokens are no secret may give a hold on a job that
        was not persisted as well. The hold changes nothing about that job: the
        workspace that started it still ends it on closing, unless some holder
        calls `Job.persist` first. `JobInfo.persisted` says which it is.

        Raises `JobNotFoundError` when the executor has no job for the token:
        the token is not one it gave out, or the job's record has been swept.
        Raises `JobsUnavailableError` where `start_job` does.
        """
        ...

    async def list_jobs(self, *, limit: int = 50) -> Sequence[JobInfo]:
        """Return the jobs in the executor's registry, newest first.

        Every job there, whoever started it, which is how a job started in an
        earlier session or from a shell is seen.
        """
        ...

    async def sweep_jobs(self, *, older_than: float) -> int:
        """Forget the jobs that ended more than `older_than` seconds ago.

        Returns how many were forgotten. Their records and logs are gone: they
        are no longer listed, and their tokens reclaim nothing. A job that is
        still running is kept however long ago it started, persisted or not.
        A record that says neither that its job is running nor how it ended (a
        job that is being started, or whose end is not yet written down) may
        be kept longer than `older_than`, so that a sweep never takes a job
        from under whoever is starting or finishing it.

        An executor's registry grows until it is asked this, so whoever starts
        jobs decides how long their records are worth keeping. Raises
        `ValueError` for an age that is negative or not finite, and
        `JobsUnavailableError` where `start_job` does.
        """
        ...

    async def watch_jobs(self, events: Sink[JobInfo]) -> Process:
        """Feed `events` a `JobInfo` each time a job in the registry changes.

        A job is reported when it is first seen and each time its status
        changes after that, most of all when it ends. The `JobInfo` is the job
        as it was just after the change. Jobs already there when this call
        returns are not reported until they change, so a caller that wants
        them asks `list_jobs` first; a job started after it returns is.

        A job that both starts and ends between two looks of the executor may
        be reported once, already over. An executor that keeps only so many
        jobs in view reports the newest.

        The watch runs until the returned process is killed or the workspace is
        closed, and the sink is ended then. Raises `JobsUnavailableError` where
        `start_job` does.
        """
        ...

    async def aclose(self) -> None:
        """Release the workspace, stopping any command still running.

        A job started here and not persisted is ended too. `exec` raises
        `RuntimeError` once this has been called.
        """
        ...


class ForkedWorkspace(Workspace, Protocol):
    """A workspace made by `Workspace.fork`, ended by one of two calls.

    Either call stops the commands from `exec` still running in the fork, and
    its job watches, and leaves it closed. A job from `start_job` is not
    stopped: it runs on, though the copy it was started in is gone. Each call
    may be repeated, and the first one made decides: `conclude` after it
    returns the same result again, and after `discard` it reports no changes.
    Closing a fork that was never concluded discards it. So does ending its
    parent, and `conclude` then raises `ForkDiscardedError`.
    """

    async def conclude(self, *, description: str) -> ForkResult:
        """Keep what was changed, and remove the copy.

        A worktree commits whatever is uncommitted, with `description` in the
        message, and leaves the commits on a ``tau-agent-<label>`` branch of the
        parent's repository, under a longer name when that one is taken. A fork
        in which nothing was changed is removed and leaves nothing behind.

        Raises `ForkNotSavedError` when the changes could not be saved. The
        copy is then kept, the error says where, and the fork is closed: later
        calls of `conclude` raise the same error, and `discard` leaves the
        copy alone.
        """
        ...

    async def discard(self) -> None:
        """Remove the copy and whatever was changed in it."""
        ...


class ListSink[T]:
    """A sink that keeps what it is given, for callers that want a stream whole.

    Given `max_bytes`, it keeps items of bytes up to that many in all, and the
    `put` that would pass it raises `OutputStreamError`, which ends the stream
    and sets `overflow`. Ending the stream does not stop the command: `run`
    waits on `overflow` too, and kills it.
    """

    def __init__(self, *, max_bytes: int | None = None) -> None:
        self.items: list[T] = []
        self.ended = False
        self.error: str | None = None
        self.max_bytes = max_bytes
        self.overflow = asyncio.Event()
        self._size = 0

    @property
    def overflowed(self) -> bool:
        return self.overflow.is_set()

    async def put(self, item: T) -> None:
        if self.max_bytes is not None and isinstance(item, (bytes, bytearray)):
            self._size += len(item)
            if self._size > self.max_bytes:
                self.overflow.set()
                raise OutputStreamError(_over_limit(self.max_bytes))
        self.items.append(item)

    async def end(self, error: str | None = None) -> None:
        self.ended = True
        self.error = error


#: What the error for a ``~`` path with no home directory behind it says. It is
#: the text a model has always been shown for one, so every workspace uses it.
NO_HOME_DIRECTORY = "Could not determine home directory."


class FileChangedError(OSError):
    """`Workspace.replace_file` found other contents than the caller expected."""


class OutputStreamError(RuntimeError):
    """A command's output stream was ended with an error, so it is incomplete."""


class ForkUnavailableError(RuntimeError):
    """A workspace could not make the fork it was asked for."""


class ForkDiscardedError(RuntimeError):
    """`conclude` was called on a fork that was discarded when its parent ended.

    Closing a workspace, or concluding or discarding a fork, discards the forks
    of it that were not concluded, and what was changed in them is gone. This
    says so where a result would say that nothing had been changed.
    """


class ForkNotSavedError(RuntimeError):
    """`conclude` could not save what a fork changed.

    The copy is left where it was, at `kept_at`, so the work is not lost. The
    fork is closed all the same, and it is no longer its parent's to discard:
    removing the copy is up to whoever reads this.
    """

    def __init__(self, message: str, *, kept_at: WsPath) -> None:
        super().__init__(message)
        self.kept_at = kept_at


_FORK_LABEL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


def check_fork_label(label: str) -> None:
    """Raise `ValueError` unless `label` can name a fork.

    A label becomes part of a directory name and of a branch name, so it is
    letters, digits, ``.``, ``_`` and ``-``, does not start with ``.`` or
    ``-``, has no ``..`` in it, and does not end in ``.lock`` or ``.``.
    """
    if _FORK_LABEL.fullmatch(label) is None or ".." in label or label.endswith((".lock", ".")):
        raise ValueError(
            f"{label!r} cannot label a fork: use letters, digits, '.', '_' and '-',"
            " starting with a letter, a digit or '_'"
        )


def check_sweep_age(older_than: float) -> None:
    """Raise `ValueError` unless `older_than` is an age `sweep_jobs` takes.

    A number of seconds, not negative. NaN is refused by name: it compares
    false with everything, so it would pass for an age and sweep every job.
    """
    if not math.isfinite(older_than) or older_than < 0:
        raise ValueError(f"older_than must be a number of seconds, not negative: {older_than!r}")


class JobsUnavailableError(RuntimeError):
    """This workspace runs no jobs."""


class JobNotFoundError(LookupError):
    """The executor has no job for a reclaim token."""


class WorkspaceClosedError(RuntimeError):
    """A command was started in a workspace that has been closed.

    Closing a workspace stops its commands. One started afterwards would have
    nothing left to stop it.
    """


RUN_OUTPUT_BYTES = 64 * 1024 * 1024
"""The most output `run` and `run_split` keep of one stream by default."""


def _over_limit(max_bytes: int) -> str:
    return f"the output passed its limit of {max_bytes} bytes"


async def run(
    workspace: Workspace, spec: ExecSpec, *, max_bytes: int = RUN_OUTPUT_BYTES
) -> tuple[bytes, ExecStatus]:
    """Run a command to its end and return its whole output with its status.

    Raises `OutputStreamError` when the stream ended with an error: output that
    may be cut short is not returned as though it were whole. Output past
    `max_bytes` is such an error: the command is stopped, and the output is
    not kept in memory past it.
    """
    sink: ListSink[bytes] = ListSink(max_bytes=max_bytes)
    process = await workspace.exec(spec, sink)
    status = await _wait_within(process, sink)
    _check_whole(sink)
    return b"".join(sink.items), status


async def run_split(
    workspace: Workspace, spec: ExecSpec, *, max_bytes: int = RUN_OUTPUT_BYTES
) -> tuple[bytes, bytes, ExecStatus]:
    """Run a command to its end and return its standard output, its standard
    error and its status, the two streams kept apart.

    Raises `OutputStreamError` as `run` does, when either stream ended with an
    error or passed `max_bytes`.
    """
    stdout: ListSink[bytes] = ListSink(max_bytes=max_bytes)
    stderr: ListSink[bytes] = ListSink(max_bytes=max_bytes)
    process = await workspace.exec(spec, stdout, stderr=stderr)
    status = await _wait_within(process, stdout, stderr)
    for sink in (stdout, stderr):
        _check_whole(sink)
    return b"".join(stdout.items), b"".join(stderr.items), status


_KILL_SECONDS = 30.0
"""How long a command whose output passed its cap is given to be killed."""


async def _wait_within(process: Process, *sinks: ListSink[bytes]) -> ExecStatus:
    """Wait for `process`, killing it if any of `sinks` overflows first.

    An overflow raises `OutputStreamError` once the command is killed, or
    after `_KILL_SECONDS` if a workspace that is not trusted never says so.
    """
    waiting = asyncio.ensure_future(process.wait())
    overflows = [asyncio.ensure_future(sink.overflow.wait()) for sink in sinks]
    try:
        await asyncio.wait([waiting, *overflows], return_when=asyncio.FIRST_COMPLETED)
        if waiting.done():
            return waiting.result()
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(_KILL_SECONDS):
                await process.kill()
                await waiting
        over = next(sink for sink in sinks if sink.overflowed)
        assert over.max_bytes is not None
        raise OutputStreamError(_over_limit(over.max_bytes))
    finally:
        for task in (waiting, *overflows):
            task.cancel()
        await asyncio.gather(waiting, *overflows, return_exceptions=True)


def _check_whole(sink: ListSink[bytes]) -> None:
    if sink.overflowed:
        assert sink.max_bytes is not None
        raise OutputStreamError(_over_limit(sink.max_bytes))
    if sink.error is not None:
        raise OutputStreamError(sink.error)


def split_glob_pattern(pattern: str) -> tuple[list[str], bool]:
    """Check a `Workspace.glob` pattern and split it into its segments.

    Returns the segments and whether the pattern matches directories only,
    which a trailing ``/`` asks for. Shared by the implementations so that they
    refuse the same patterns.
    """
    if not pattern:
        raise ValueError("glob pattern must not be empty")
    if pattern.startswith("/"):
        raise ValueError("glob pattern must be relative")
    segments = [segment for segment in pattern.split("/") if segment]
    if any(segment in (".", "..") for segment in segments):
        raise ValueError("glob pattern must not have a '.' or '..' segment")
    return segments, pattern.endswith("/")


__all__ = [
    "NO_HOME_DIRECTORY",
    "RUN_OUTPUT_BYTES",
    "EditResult",
    "ExecSpec",
    "ExecStatus",
    "FileChunk",
    "FileKind",
    "FileStat",
    "ForkDiscardedError",
    "ForkKind",
    "ForkNotSavedError",
    "ForkResult",
    "ForkUnavailableError",
    "ForkedWorkspace",
    "Job",
    "JobInfo",
    "JobNotFoundError",
    "JobSpec",
    "JobStatus",
    "JobsUnavailableError",
    "KillHow",
    "ListSink",
    "OutputStreamError",
    "WorkspaceClosedError",
    "Placement",
    "Process",
    "Sink",
    "TextEdit",
    "Workspace",
    "WorkspaceInfo",
    "WsPath",
    "check_fork_label",
    "check_sweep_age",
    "run",
    "run_split",
    "split_glob_pattern",
]
