"""`LocalWorkspace`: the workspace that is a directory on this machine.

This is what the built-in tools do today, behind the `Workspace` interface:
`pathlib` and `os` calls, made on a worker thread wherever they can block, so a
slow disk does not stall the event loop. Writes and edits of one path are
serialised within this process, as the `write` and `edit` tools serialise them.
Commands run as subprocesses (see `tau_exec.local_process`), a fork is a git
worktree (see `tau_exec.local_worktree`), and a job is a detached process with a
directory in a registry on disk (see `tau_exec.local_jobs`).

It enforces no path policy. A path outside the root is read and written like
any other, as it is by the tools.
"""

from __future__ import annotations

import asyncio
import errno
import os
import re
import shutil
import stat as stat_module
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from tau_exec.edits import edit_content, file_lock
from tau_exec.errors import ToolInputError
from tau_exec.job_watch import JobWatch
from tau_exec.local_job_store import JobStore, _pid_is_alive
from tau_exec.local_jobs import (
    CLOSE_GRACE_SECONDS,
    WATCH_SECONDS,
    LocalJob,
    job_changes,
    job_statuses,
    spawn_detached,
)
from tau_exec.local_process import LocalProcess, resolve_shell, start_process
from tau_exec.local_worktree import (
    Worktree,
    conclude_worktree,
    create_worktree,
    prune_worktrees,
    remove_worktree,
)
from tau_exec.workspace import (
    NO_HOME_DIRECTORY,
    EditResult,
    ExecSpec,
    FileChangedError,
    FileChunk,
    FileKind,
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
    Process,
    Sink,
    TextEdit,
    Workspace,
    WorkspaceClosedError,
    WorkspaceInfo,
    WsPath,
    check_fork_label,
    check_sweep_age,
    split_glob_pattern,
)


class LocalWorkspace:
    """A `Workspace` over a directory of the machine this process runs on."""

    def __init__(
        self,
        root: Path | str,
        *,
        state_dir: Path | str | None = None,
        jobs_dir: Path | str | None = None,
        jobs_watch_seconds: float = WATCH_SECONDS,
        jobs_close_grace: float = CLOSE_GRACE_SECONDS,
    ) -> None:
        """Root the workspace at `root`.

        `state_dir` is where the executor keeps files of its own. Left out, it
        is a directory under the system's temporary directory, named after this
        workspace and not created until something is written there. Either
        way it is created for this user alone to read. The temporary one is
        removed when the workspace is closed; one the caller named is the
        caller's to keep.

        `jobs_dir` is the registry of jobs: where `start_job` records them and
        what `list_jobs` reads. Workspaces given the same one see each other's
        jobs, whatever their roots. Left out, it is ``jobs`` under the state
        directory. `jobs_watch_seconds` is how often `watch_jobs` reads it.
        `jobs_close_grace` is how long a job that was not persisted has to end
        after ``term`` when this workspace closes, before it is sent ``kill``.
        """
        self._root = Path(root).expanduser().absolute()
        self._workspace_id = uuid.uuid4().hex
        self._state_dir_is_temporary = state_dir is None
        self._state_dir = (
            Path(tempfile.gettempdir()) / f"tau-exec-{self._workspace_id}"
            if state_dir is None
            else Path(state_dir).expanduser().absolute()
        )
        self._jobs = JobStore(
            self._state_dir / "jobs" if jobs_dir is None else Path(jobs_dir).expanduser().absolute()
        )
        self._jobs_watch_seconds = jobs_watch_seconds
        self._jobs_close_grace = jobs_close_grace
        self._job_watches: dict[JobWatch, asyncio.Event] = {}
        # The jobs started here and not persisted, which end when this closes.
        self._own_jobs: dict[str, LocalJob] = {}
        self._info: WorkspaceInfo | None = None
        self._processes: set[LocalProcess] = set()
        self._forks: set[_WorktreeFork] = set()
        self._forked_repos: set[Path] = set()
        self._closed = False
        self._scratch_swept = False

    async def info(self) -> WorkspaceInfo:
        if self._info is None:
            shell, shell_is_bash = await asyncio.to_thread(resolve_shell)
            self._info = WorkspaceInfo(
                workspace_id=self._workspace_id,
                root=WsPath(str(self._root)),
                home=_home(),
                state_dir=WsPath(str(self._state_dir)),
                platform=sys.platform,
                shell=shell,
                shell_is_bash=shell_is_bash,
                placement="in_process",
                features=frozenset({"fork:worktree", "jobs"} if _RUNS_JOBS else {"fork:worktree"}),
            )
        return self._info

    async def stat(self, path: str) -> FileStat | None:
        return await asyncio.to_thread(_stat, self._resolve(path))

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        if offset < 0:
            raise ValueError("offset must not be negative")
        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        return await asyncio.to_thread(_read, self._resolve(path), offset, limit)

    async def read_files(
        self, paths: Sequence[str], *, max_bytes_each: int
    ) -> Sequence[FileChunk | None]:
        if max_bytes_each < 0:
            raise ValueError("max_bytes_each must not be negative")
        return await asyncio.to_thread(self._read_each, list(paths), max_bytes_each)

    async def write_file(self, path: str, data: bytes, *, create_parents: bool = True) -> FileStat:
        resolved = self._resolve(path)
        async with file_lock(resolved):
            if create_parents and resolved.is_relative_to(self._state_dir):
                await asyncio.to_thread(_make_private_dir, self._state_dir)
            return await _to_thread_to_the_end(_write, resolved, data, create_parents)

    async def replace_file(self, path: str, data: bytes, *, expected: bytes) -> FileStat:
        resolved = self._resolve(path)
        async with file_lock(resolved):
            await _to_thread_to_the_end(replace_host_file, resolved, data, expected)
            return await asyncio.to_thread(_stat_of_written, resolved)

    async def remove_file(self, path: str, *, missing_ok: bool = False) -> None:
        resolved = self._resolve(path)
        lock: AbstractAsyncContextManager[None]
        try:
            # Held so that an edit cannot write back a file removed under it.
            lock = file_lock(resolved)
        except (OSError, RuntimeError):
            # A link that leads back to itself, which the lock cannot follow.
            # It is the link that is removed, and nothing writes through it.
            lock = nullcontext()
        async with lock:
            await _to_thread_to_the_end(_remove, resolved, missing_ok)

    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult:
        resolved = self._resolve(path)
        if "\0" in str(resolved):
            # A name no file can have. Said here because the lock looks the
            # path up, and would fail on it first.
            raise ToolInputError(f"Could not edit file: {resolved}. File not found.")
        try:
            lock = file_lock(resolved)
        except (OSError, RuntimeError) as error:
            # A link that leads back to itself: the lock follows links to find
            # the file, and there is none.
            raise ToolInputError(f"Could not edit file: {resolved}. File not found.") from error
        async with lock:
            return await _to_thread_to_the_end(_edit, resolved, list(edits))

    async def list_dir(self, path: str) -> Sequence[FileStat]:
        return await asyncio.to_thread(_list_dir, self._resolve(path))

    async def glob(
        self, pattern: str, *, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]:
        segments, directories_only = split_glob_pattern(pattern)
        if Path(pattern).is_absolute():
            raise ValueError("glob pattern must be relative")
        base = self._root if root is None else self._resolve(root)
        return await asyncio.to_thread(_glob, base, segments, directories_only, limit)

    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
        return await asyncio.to_thread(self._which, list(names))

    async def exec(
        self, spec: ExecSpec, output: Sink[bytes], *, stderr: Sink[bytes] | None = None
    ) -> Process:
        """Start a command in a subprocess.

        A working directory that does not exist, or an argv whose program
        cannot be found, raises here, before anything has run. So does a
        workspace that has been closed, with `WorkspaceClosedError`.

        A `scratch` directory is made under ``scratch`` in the state directory,
        named after this process. The first one a workspace makes clears the
        ones there whose process is gone: what a process that died left behind,
        which nothing else would remove.
        """
        self._refuse_when_closed()
        info = await self.info()
        cwd = self._root if spec.cwd is None else self._resolve(spec.cwd)
        scratch = self._scratch_path() if spec.scratch else None
        try:
            if scratch is not None:
                await _to_thread_to_the_end(self._make_scratch, scratch)
            process = await start_process(
                spec, cwd=cwd, shell=info.shell, split=stderr is not None, scratch=scratch
            )
        except BaseException:
            # Cancelled or failed after the directory was made, or while it was
            # being made: nothing else will remove it.
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
            raise
        running = LocalProcess(
            process,
            spec,
            output,
            stderr=stderr,
            scratch=scratch,
            on_done=self._processes.discard,
        )
        self._processes.add(running)
        if self._closed:
            # Closed while the command was starting: `aclose` did not see it.
            await running.stop()
            self._refuse_when_closed()
        return running

    async def fork(self, *, kind: ForkKind, label: str) -> ForkedWorkspace:
        """Make a git worktree of the repository that holds the root.

        The worktree is a directory under the system's temporary directory.
        """
        self._refuse_when_closed()
        if kind != "worktree":
            raise ForkUnavailableError(f"a local workspace has no {kind!r} fork")
        check_fork_label(label)
        creating = asyncio.ensure_future(asyncio.to_thread(create_worktree, self._root, label))
        try:
            worktree = await asyncio.shield(creating)
        except asyncio.CancelledError:
            # The thread goes on and may yet make the worktree, which nobody
            # would then hold. Wait for it and take the worktree down again.
            while not creating.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait({creating})
            if not creating.cancelled() and creating.exception() is None:
                made = creating.result()
                if made is not None:
                    await _to_thread_to_the_end(remove_worktree, made)
            raise
        if worktree is None:
            raise ForkUnavailableError(
                f"could not make a git worktree of {self._root}: it is not in a git"
                " repository, the repository has no commit yet, or git worktree add failed"
            )
        try:
            fork = _WorktreeFork(
                worktree,
                jobs_dir=self._jobs.root,
                jobs_watch_seconds=self._jobs_watch_seconds,
                on_end=self._forks.discard,
            )
        except BaseException:
            await _to_thread_to_the_end(remove_worktree, worktree)
            raise
        self._forks.add(fork)
        self._forked_repos.add(worktree.repo)
        if self._closed:
            # Closed while the worktree was being made: `aclose` did not see it.
            await fork.discard()
            self._refuse_when_closed()
        return fork

    async def start_job(self, spec: JobSpec) -> Job:
        """Start a detached command, recorded in the job registry.

        The command is the child of a supervisor process that outlives this
        one. The supervisor enforces the cap and the log limit, and records how
        the job ended.
        """
        self._refuse_when_closed()
        if not _RUNS_JOBS:
            raise JobsUnavailableError("a local workspace runs jobs on POSIX systems only")
        cwd = self._root if spec.cwd is None else self._resolve(spec.cwd)
        # It forks, and a fork made on the loop's own thread would carry the
        # loop into the supervisor. A worker thread has none.
        spawning = asyncio.ensure_future(
            asyncio.to_thread(
                spawn_detached,
                self._jobs,
                label=spec.label,
                argv=list(spec.argv),
                cwd=cwd,
                cap=spec.cap_seconds,
                env=spec.env,
                parent_session=spec.owner,
                log_max_bytes=spec.log_max_bytes,
            )
        )
        try:
            job = await asyncio.shield(spawning)
        except asyncio.CancelledError:
            # The thread goes on and may yet start the job, which nobody would
            # then hold. Wait for it, and end the job it started. The job is
            # this workspace's meanwhile, so that a close ends it should the
            # end be cancelled in its turn.
            while not spawning.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait({spawning})
            if not spawning.cancelled() and spawning.exception() is None:
                abandoned = self._own_job(spawning.result().id)
                await abandoned.end(grace=self._jobs_close_grace)
                self._own_jobs.pop(abandoned.id, None)
            raise
        started = self._own_job(job.id)
        if self._closed:
            # Closed while the job was starting: `aclose` did not see it.
            await self._end_own_jobs()
            self._refuse_when_closed()
        return started

    def _own_job(self, job_id: str) -> LocalJob:
        """Hold a job started here, for closing to end."""
        for wake in self._job_watches.values():
            # A watch of this workspace need not wait for its timer to see it.
            wake.set()
        job = LocalJob(self._jobs, job_id, on_persist=self._release_job)
        self._own_jobs[job_id] = job
        return job

    def _release_job(self, job_id: str) -> None:
        self._own_jobs.pop(job_id, None)

    async def _end_own_jobs(self) -> None:
        """End the jobs started here, and forget each one once it has ended.

        Not before: a close that is cancelled while it waits out a job's grace
        leaves that job on the list, so that closing again still kills it.
        """

        async def end(job: LocalJob) -> None:
            await job.end(grace=self._jobs_close_grace)
            self._own_jobs.pop(job.id, None)

        await asyncio.gather(*(end(job) for job in list(self._own_jobs.values())))

    async def reclaim_job(self, token: bytes) -> Job:
        """Return the job whose id `token` is.

        A local token is the job's id and nothing more. Anyone who holds this
        workspace can list the registry and run commands beside it, so a secret
        in the token would keep nobody out. For the same reason a job that was
        not persisted is given too: the hold lets its holder read and stop the
        job, and leaves it to end with the workspace that started it.
        """
        self._refuse_when_closed()
        if not _RUNS_JOBS:
            raise JobsUnavailableError("a local workspace runs jobs on POSIX systems only")
        try:
            job_id = token.decode()
        except UnicodeDecodeError:
            raise JobNotFoundError("the token names no job in this registry") from None
        # `get` answers None for anything that is not the shape of an id.
        if await asyncio.to_thread(self._jobs.get, job_id) is None:
            raise JobNotFoundError(f"no job {job_id!r} in this registry")
        return LocalJob(self._jobs, job_id)

    async def list_jobs(self, *, limit: int = 50) -> Sequence[JobInfo]:
        return await asyncio.to_thread(self._list_jobs, limit)

    def _list_jobs(self, limit: int) -> list[JobInfo]:
        return [self._jobs.info(job) for job in self._jobs.recent(limit=limit)]

    async def sweep_jobs(self, *, older_than: float) -> int:
        self._refuse_when_closed()
        check_sweep_age(older_than)
        if not _RUNS_JOBS:
            raise JobsUnavailableError("a local workspace runs jobs on POSIX systems only")
        return await asyncio.to_thread(self._jobs.sweep, older_than=older_than)

    async def watch_jobs(self, events: Sink[JobInfo]) -> Process:
        """Report changes in the registry, read every `jobs_watch_seconds`.

        The registry is a directory, and a job may be started in it by another
        process, so it is polled. The poll is here, with the directory.
        """
        self._refuse_when_closed()
        if not _RUNS_JOBS:
            raise JobsUnavailableError("a local workspace runs jobs on POSIX systems only")
        # Read before returning, so that a job started after this is news.
        seen = await asyncio.to_thread(job_statuses, self._jobs)
        self._refuse_when_closed()
        wake = asyncio.Event()
        watch = JobWatch(
            job_changes(self._jobs, seen, interval=self._jobs_watch_seconds, wake=wake),
            events,
            on_done=lambda ended: self._job_watches.pop(ended, None),
        )
        self._job_watches[watch] = wake
        return watch

    def _scratch_path(self) -> Path:
        """Where one command's ``TMPDIR`` goes, named after this process."""
        return self._state_dir / SCRATCH_DIR / f"exec-{os.getpid()}-{uuid.uuid4().hex}"

    def _make_scratch(self, path: Path) -> None:
        """Make `path`, this user's alone, after clearing what dead processes left."""
        _make_private_dir(self._state_dir)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        if not self._scratch_swept:
            self._scratch_swept = True
            sweep_stale_scratch(path.parent)
        path.mkdir(mode=0o700)

    def _refuse_when_closed(self) -> None:
        if self._closed:
            raise WorkspaceClosedError(f"the workspace at {self._root} is closed")

    async def aclose(self) -> None:
        """Stop the commands still running. No command starts here afterwards.

        A job started here is ended unless it was persisted. A state directory
        this workspace made for itself goes with it, and so does every fork
        that was not concluded.
        """
        self._closed = True
        await asyncio.gather(*(process.stop() for process in list(self._processes)))
        await self._end_own_jobs()
        await asyncio.gather(*(watch.kill() for watch in list(self._job_watches)))
        await asyncio.gather(*(fork._discard(by_parent=True) for fork in list(self._forks)))
        for repo in self._forked_repos:
            await asyncio.to_thread(prune_worktrees, repo)
        self._forked_repos.clear()
        if self._state_dir_is_temporary:
            await asyncio.to_thread(shutil.rmtree, self._state_dir, ignore_errors=True)

    def _resolve(self, path: str) -> Path:
        """Expand ``~`` and anchor a relative path at the root, as the tools do.

        ``~name`` is that user's home directory, looked up by the operating
        system. Nothing else is tidied: a ``..`` stays in the path for the
        kernel to follow.
        """
        try:
            expanded = Path(path).expanduser()
        except RuntimeError as error:
            # There is no home directory to expand to: this process has none,
            # or the path names a user the system does not know. The message
            # is the one the tools have always given a model for this.
            raise FileNotFoundError(NO_HOME_DIRECTORY) from error
        return expanded if expanded.is_absolute() else self._root / expanded

    def _read_each(self, paths: Sequence[str], max_bytes_each: int) -> list[FileChunk | None]:
        chunks: list[FileChunk | None] = []
        for path in paths:
            try:
                chunks.append(_read(self._resolve(path), 0, max_bytes_each))
            except OSError:
                # Missing, not a file, refused, or a link that leads nowhere.
                # One unreadable path does not cost the caller the others.
                chunks.append(None)
        return chunks

    def _which(self, names: Sequence[str]) -> dict[str, WsPath | None]:
        return {name: self._find_program(name) for name in names}

    def _find_program(self, name: str) -> WsPath | None:
        if not os.path.dirname(name):
            program = shutil.which(name)
            return None if program is None else WsPath(program)
        # A name with a separator is a path. `shutil.which` would try it
        # against this process's working directory; it belongs to the root.
        try:
            path = self._resolve(name)
        except OSError:
            return None
        runnable = path.is_file() and os.access(path, os.X_OK)
        return WsPath(str(path)) if runnable else None


class _WorktreeFork(LocalWorkspace):
    """A `ForkedWorkspace` over a git worktree of the parent's repository."""

    def __init__(
        self,
        worktree: Worktree,
        *,
        jobs_dir: Path,
        jobs_watch_seconds: float,
        on_end: Callable[[_WorktreeFork], object],
    ) -> None:
        # The parent's registry, so a job started in the fork is listed there.
        super().__init__(
            worktree.work_path, jobs_dir=jobs_dir, jobs_watch_seconds=jobs_watch_seconds
        )
        self._worktree = worktree
        self._on_end = on_end
        self._result: ForkResult | None = None
        self._not_saved: ForkNotSavedError | None = None
        self._discarded_by_parent = False
        self._ending = asyncio.Lock()

    async def conclude(self, *, description: str) -> ForkResult:
        async with self._ending:
            if self._not_saved is not None:
                raise self._not_saved
            if self._discarded_by_parent:
                raise ForkDiscardedError(
                    f"the fork at {self._worktree.path} was discarded when its parent ended,"
                    " and what was changed in it with it"
                )
            if self._result is None:
                await super().aclose()
                try:
                    self._result = await _to_thread_to_the_end(
                        conclude_worktree, self._worktree, description
                    )
                except ForkNotSavedError as error:
                    # The worktree is kept, so it is out of the parent's hands:
                    # closing the parent must not remove the work.
                    self._not_saved = error
                    raise
                finally:
                    self._on_end(self)
            return self._result

    async def discard(self) -> None:
        await self._discard(by_parent=False)

    async def _discard(self, *, by_parent: bool) -> None:
        async with self._ending:
            if self._result is None and self._not_saved is None:
                self._discarded_by_parent = by_parent
                await super().aclose()
                await _to_thread_to_the_end(remove_worktree, self._worktree)
                self._result = ForkResult(has_changes=False)
                self._on_end(self)

    async def aclose(self) -> None:
        await self.discard()


async def _to_thread_to_the_end[**P, T](
    work: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Run `work` on a worker thread and return only once it has ended.

    A thread cannot be stopped, so cancelling the wait for one leaves it
    running. A write abandoned that way would still land, after the caller had
    released the file's lock and let the next write in. So a cancellation is
    held until the thread is done, and raised then.
    """
    running = asyncio.ensure_future(asyncio.to_thread(work, *args, **kwargs))
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        while not running.done():
            # Cancelled again while waiting: the thread is no nearer its end.
            with suppress(asyncio.CancelledError):
                await asyncio.wait({running})
        if not running.cancelled():
            # Its failure, if it had one, is lost to the cancellation.
            running.exception()
        raise


# Jobs need process groups, sessions and `fork`.
_RUNS_JOBS = os.name == "posix"


def _home() -> WsPath | None:
    try:
        return WsPath(str(Path.home()))
    except RuntimeError:
        return None


def _kind(mode: int) -> FileKind:
    if stat_module.S_ISREG(mode):
        return "file"
    if stat_module.S_ISDIR(mode):
        return "dir"
    if stat_module.S_ISLNK(mode):
        return "symlink"
    return "other"


def _file_stat(path: Path, result: os.stat_result) -> FileStat:
    return FileStat(
        path=WsPath(str(path)),
        kind=_kind(result.st_mode),
        size=result.st_size,
        mtime_ns=result.st_mtime_ns,
        # Which file it is, and when it or its inode last changed: a write
        # cannot put the second back, as it can the modification time.
        revision=f"{result.st_dev:x}:{result.st_ino:x}:{result.st_ctime_ns:x}",
    )


def _stat(path: Path) -> FileStat | None:
    try:
        return _file_stat(path, path.stat())
    except OSError:
        pass
    except ValueError:
        # A name no file can have (it holds a NUL), so nothing is there.
        return None
    # Nothing at the end of the path: it is missing, or its links lead nowhere
    # (a missing target, or a loop). A link is still something, and this is the
    # one case reported as a symlink. Any other failure is raised from here.
    try:
        return _file_stat(path, path.lstat())
    except (FileNotFoundError, NotADirectoryError):
        return None


# Opening a pipe with no writer waits for one, unless the open does not block.
# The flag changes nothing for a regular file, and Windows has neither.
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_OPEN_TO_READ = (
    os.O_RDONLY
    | _NONBLOCK
    | getattr(os, "O_NOCTTY", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_BINARY", 0)
)


def _read(path: Path, offset: int, limit: int | None) -> FileChunk:
    # What is checked is what was opened, so nothing can be put in its place
    # between the check and the read.
    try:
        descriptor = os.open(path, _OPEN_TO_READ)
    except OSError as error:
        if error.errno != errno.ENXIO:
            raise
        # A socket, or a device with nothing behind it: never a regular file.
        raise OSError(errno.EINVAL, "Not a regular file", str(path)) from error
    try:
        mode = os.fstat(descriptor).st_mode
        if stat_module.S_ISDIR(mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
        if not stat_module.S_ISREG(mode):
            # A pipe, a socket or a device: a read of one can wait for ever.
            raise OSError(errno.EINVAL, "Not a regular file", str(path))
        if _NONBLOCK:
            os.set_blocking(descriptor, True)
    except BaseException:
        os.close(descriptor)
        raise
    with os.fdopen(descriptor, "rb") as file:
        total_size = os.fstat(file.fileno()).st_size
        file.seek(offset)
        data = file.read() if limit is None else file.read(limit)
    return FileChunk(
        data=data,
        offset=offset,
        total_size=total_size,
        eof=offset + len(data) >= total_size,
    )


SCRATCH_DIR = "scratch"
"""Under the state directory, where `ExecSpec.scratch` directories are made."""

_SCRATCH_NAME = re.compile(r"exec-(\d+)-[0-9a-f]+")


def sweep_stale_scratch(parent: Path) -> None:
    """Remove the scratch directories in `parent` whose process is gone.

    A directory is named after the process that made it, which removes it when
    its command ends. One whose process is no longer alive was left by a
    process that died first, and no command of a live process can be using it.
    A pid can be recycled, so one may be kept that could go; none is removed
    that a live process made. A state directory can be shared by several
    executors, so their age is no guide. Only on POSIX, where a pid can be
    asked about without signalling it.
    """
    if os.name != "posix":
        return
    try:
        entries = list(parent.iterdir())
    except OSError:
        return
    for entry in entries:
        found = _SCRATCH_NAME.fullmatch(entry.name)
        if found is None:
            continue
        pid = int(found.group(1))
        if pid != os.getpid() and not _pid_is_alive(pid):
            shutil.rmtree(entry, ignore_errors=True)


def _make_private_dir(directory: Path) -> None:
    """Make the state directory, readable by this user only.

    What is kept there can hold secrets a command printed, and the default
    place for it is in the temporary directory every user shares. One that
    already exists is left as its owner made it.
    """
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)


def _write(path: Path, data: bytes, create_parents: bool) -> FileStat:
    if create_parents:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except FileExistsError as error:
            # A file stands where a parent directory is needed.
            raise NotADirectoryError(str(path.parent)) from error
    if path.exists() and not path.is_file() and not path.is_dir():
        # A pipe nobody reads, or a device, can hold a write for ever, and a
        # write is not abandoned once begun. A directory fails by itself.
        raise OSError(errno.EINVAL, "Not a regular file", str(path))
    path.write_bytes(data)
    return _file_stat(path, path.stat())


def _stat_of_written(path: Path) -> FileStat:
    return _file_stat(path, path.stat())


def _write_staged(handle: BinaryIO, data: bytes) -> None:
    """Write the whole of a file's new contents to the copy beside it."""
    remaining = memoryview(data)
    while remaining:
        written = handle.write(remaining)
        if written is None or written <= 0:
            raise OSError("staged write did not make progress")
        remaining = remaining[written:]


def replace_host_file(path: Path, data: bytes, expected: bytes) -> None:
    """Replace a file of this machine if it was last seen holding `expected`.

    What `Workspace.replace_file` does, for a workspace on this machine and
    for a file of the host that no workspace holds. A reader sees the old
    contents or the new, never part of each. The check and the replacement
    are two steps, though: another process that writes between them is
    overwritten, so the check catches a change made before the call and not
    one made during it. The file keeps its mode, and a symbolic link to it
    stays a link; a hard link does not, because the new contents are a new
    file and the other names keep the old one.
    """
    target = path.resolve(strict=True)
    # Ask the OS to enforce ownership/ACL rules without truncating the target.
    authorization = os.open(target, os.O_WRONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        target_stat = os.fstat(authorization)
        # Privileged processes may open 0444 files, but an explicitly
        # read-only file is treated as not authorized for replacement.
        if target_stat.st_mode & 0o222 == 0:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
        target_mode = stat_module.S_IMODE(target_stat.st_mode)
    finally:
        os.close(authorization)

    descriptor = -1
    temporary: Path | None = None
    try:
        descriptor, raw_temporary = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        temporary = Path(raw_temporary)
        os.chmod(temporary, target_mode)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            _write_staged(handle, data)
            handle.flush()
            os.fsync(handle.fileno())
        # The link may have been pointed elsewhere since, and the file
        # rewritten: either way it is not the file the caller was shown.
        if path.resolve(strict=True) != target or target.read_bytes() != expected:
            raise FileChangedError(f"File changed on disk; reopen before saving: {path}")
        os.replace(temporary, target)
        temporary = None
    finally:
        if descriptor >= 0:
            with suppress(OSError):
                os.close(descriptor)
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()


def _remove(path: Path, missing_ok: bool) -> None:
    try:
        # Removes a link itself, and never a directory.
        os.unlink(path)
    except FileNotFoundError:
        if not missing_ok:
            raise
    except OSError as error:
        # Said alike everywhere: some systems answer a directory with EPERM.
        try:
            is_dir = stat_module.S_ISDIR(os.lstat(path).st_mode)
        except OSError:
            is_dir = False
        if is_dir:
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path)) from error
        raise


def _edit(path: Path, edits: Sequence[TextEdit]) -> EditResult:
    if not path.exists():
        raise ToolInputError(f"Could not edit file: {path}. File not found.")
    if path.is_dir():
        raise ToolInputError(f"Could not edit file: {path}. Path is a directory.")
    if not path.is_file():
        # A pipe or a device: opening one can wait for ever.
        raise ToolInputError(f"Could not edit file: {path}. Not a regular file.")
    # Read and written as text, as the `edit` tool does: Python's text mode
    # translates line endings on the way in, so a file with Windows line
    # endings is written back with the platform's own.
    raw_content = path.read_text(encoding="utf-8")
    final_content, result = edit_content(raw_content, edits, str(path))
    path.write_text(final_content, encoding="utf-8")
    return result


def _list_dir(path: Path) -> list[FileStat]:
    with os.scandir(path) as entries:
        found = [
            _file_stat(path / entry.name, entry.stat(follow_symlinks=False)) for entry in entries
        ]
    return sorted(found, key=lambda entry: entry.path)


def _glob(base: Path, segments: Sequence[str], directories_only: bool, limit: int) -> list[WsPath]:
    if limit <= 0 or not base.is_dir():
        return []
    # A pattern that ends in `**` names directories only, as one that ends in a
    # slash does. Python 3.13 widened `**` to files as well, and what `pathlib`
    # makes of a trailing slash has changed too, so both rules are applied here
    # to hold on every version.
    directories_only = directories_only or segments[-1] == "**"
    matches = sorted(
        match
        for match in base.glob("/".join(segments))
        if match != base and not (directories_only and not match.is_dir())
    )
    return [WsPath(str(match)) for match in matches[:limit]]


if TYPE_CHECKING:
    # The type checker holds this implementation to the interface.
    _conforms: type[Workspace] = LocalWorkspace
    _fork_conforms: type[ForkedWorkspace] = _WorktreeFork


__all__ = ["LocalWorkspace"]
