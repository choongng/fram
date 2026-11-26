"""An in-memory `Workspace` for deterministic tests.

`FakeWorkspace` keeps its tree in dictionaries and answers `exec` from a script,
so a test needs neither a temporary directory nor a shell. Its root is a path
that does not exist on the test host: code that slips past the interface and
opens a workspace path with `pathlib` fails loudly instead of quietly working.

It is held to the same conformance suite as the real implementations, so a test
written against it says something about them too. Two things it leaves out: it
has no symbolic links, and it knows no user but its own, so ``~`` expands and
``~name`` is always an unknown user.

It has no processes, so a job is scripted as a command is: `start_job` looks its
argv up among the scripted commands. A result that hangs is a job that runs
until it is killed, its cap runs out, or the test ends it with `FakeJob.finish`.

It has no git either. A workspace made with ``forkable=True`` stands for a
repository whose root is the workspace root and whose last commit is the tree as
it is when `fork` is called. A fork is a copy of that tree under a root of its
own, and concluding it compares the copy with what it started from.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import io
import posixpath
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from time import monotonic
from typing import TYPE_CHECKING

from tau_exec.edits import edit_content
from tau_exec.errors import ToolInputError
from tau_exec.job_watch import JobWatch
from tau_exec.workspace import (
    NO_HOME_DIRECTORY,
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
    KillHow,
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

FAKE_ROOT = "/fake-workspace/project"
FAKE_HOME = "/fake-workspace/home"
FAKE_STATE_DIR = "/fake-workspace/state"
FAKE_FORKS_DIR = "/fake-workspace/forks"


@dataclass(frozen=True, slots=True)
class FakeExecResult:
    """What a scripted command prints and how it ends."""

    output: bytes = b""
    exit_code: int = 0
    hangs: bool = False
    """Print `output`, then run until killed, timed out or cancelled."""
    stderr: bytes = b""
    """Printed on standard error: after `output` on the one stream, or on a
    sink of its own when the caller gave `exec` one."""


type FakeExecHandler = Callable[[ExecSpec], FakeExecResult]
"""A scripted command that looks at how it was run: its cwd, env and stdin."""


class UnscriptedCommandError(AssertionError):
    """A test ran a command its `FakeWorkspace` has no result for."""


class FakeWorkspace:
    """A `Workspace` whose files live in memory and whose commands are scripted."""

    def __init__(
        self,
        files: Mapping[str, bytes | str] | None = None,
        *,
        root: str = FAKE_ROOT,
        home: str | None = FAKE_HOME,
        state_dir: str = FAKE_STATE_DIR,
        programs: Mapping[str, str] | None = None,
        shell: str | None = "/bin/bash",
        shell_is_bash: bool = True,
        forkable: bool = False,
    ) -> None:
        """Make a tree holding `files`, with the root and the home directory.

        `programs` maps a program's name to its absolute path, for `which`. The
        paths need not be files in the tree. `forkable` makes the root stand
        for a git repository, so that `fork` works.
        """
        self._root = posixpath.normpath(root)
        self._home = None if home is None else posixpath.normpath(home)
        self._state_dir = posixpath.normpath(state_dir)
        self._programs = dict(programs or {})
        self._shell = shell
        self._shell_is_bash = shell_is_bash
        # Both are keyed by a path with no `.` or `..` left in it; `_locate`
        # turns the path a caller gave into that key.
        self._files: dict[str, bytes] = {}
        self._dirs: set[str] = {"/"}
        self._mtimes: dict[str, int] = {"/": 0}
        self._edit_locks: dict[str, asyncio.Lock] = {}
        self._clock = 0
        self._scripts: dict[str | tuple[str, ...], FakeExecResult | FakeExecHandler] = {}
        self._processes: set[_FakeProcess] = set()
        self.exec_calls: list[ExecSpec] = []
        """Every `ExecSpec` passed to `exec`, in order."""
        self.jobs: list[FakeJob] = []
        """Every job started here or in a fork of this workspace, in order."""
        self._job_feeds: list[asyncio.Queue[JobInfo]] = []
        self._job_watches: set[JobWatch] = set()
        self._own_jobs: list[FakeJob] = []
        self.closed = False
        self._forkable = forkable
        self._forks: set[FakeFork] = set()
        self.forks: list[FakeFork] = []
        """Every fork made of this workspace, in order."""
        self.fork_refs: dict[str, dict[str, bytes]] = {}
        """What concluded forks saved: a ref, and the tree under it by relative path."""
        self._make_dirs(self._root)
        if self._home is not None:
            self._make_dirs(self._home)
        for path, content in (files or {}).items():
            self.add_file(path, content)

    # -- test setup ---------------------------------------------------------

    def add_file(self, path: str, content: bytes | str = b"") -> None:
        """Put a file in the tree, creating its parent directories."""
        absolute = self._absolute(path)
        key = self._locate(absolute, create=True)
        if key in self._dirs:
            raise IsADirectoryError(absolute)
        self._store(key, content.encode() if isinstance(content, str) else content)

    def add_dir(self, path: str) -> None:
        """Put a directory in the tree, creating its parents."""
        self._make_dirs(self._absolute(path))

    def add_program(self, path: str, *, name: str | None = None) -> None:
        """Put a runnable file in the tree. With `name`, it is on the ``PATH`` too."""
        self.add_file(path, b"")
        absolute = self._absolute(path)
        self._programs[absolute if name is None else name] = absolute

    def script(
        self,
        command: str | Sequence[str],
        result: FakeExecResult | FakeExecHandler | None = None,
        *,
        output: bytes | str = b"",
        exit_code: int = 0,
        hangs: bool = False,
    ) -> None:
        """Say what a command does: a shell command by its text, an argv by its items.

        Give either a `FakeExecResult`, a function from the `ExecSpec` to one,
        or the result's fields as keywords. A function sees the spec as the
        caller wrote it, so it can answer from the working directory, the
        environment or the standard input the command was given.
        """
        key = command if isinstance(command, str) else tuple(command)
        if result is None:
            data = output.encode() if isinstance(output, str) else output
            result = FakeExecResult(output=data, exit_code=exit_code, hangs=hangs)
        self._scripts[key] = result

    def file_bytes(self, path: str) -> bytes:
        """Return a file's current contents, for assertions."""
        return self._file(self._absolute(path))

    # -- Workspace ----------------------------------------------------------

    async def info(self) -> WorkspaceInfo:
        return WorkspaceInfo(
            workspace_id="fake",
            root=WsPath(self._root),
            home=None if self._home is None else WsPath(self._home),
            state_dir=WsPath(self._state_dir),
            platform="linux",
            shell=self._shell,
            shell_is_bash=self._shell_is_bash,
            placement="in_process",
            features=frozenset({"fork:worktree", "jobs"} if self._forkable else {"jobs"}),
        )

    async def stat(self, path: str) -> FileStat | None:
        absolute = self._absolute(path)
        try:
            key = self._locate(absolute)
        except (FileNotFoundError, NotADirectoryError):
            return None
        if key in self._files or key in self._dirs:
            return self._stat(key, absolute)
        return None

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        if offset < 0:
            raise ValueError("offset must not be negative")
        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        data = self._file(self._absolute(path))
        end = len(data) if limit is None else min(len(data), offset + limit)
        chunk = data[offset:end]
        return FileChunk(
            data=chunk,
            offset=offset,
            total_size=len(data),
            eof=offset + len(chunk) >= len(data),
        )

    async def read_files(
        self, paths: Sequence[str], *, max_bytes_each: int
    ) -> Sequence[FileChunk | None]:
        if max_bytes_each < 0:
            raise ValueError("max_bytes_each must not be negative")
        chunks: list[FileChunk | None] = []
        for path in paths:
            try:
                chunks.append(await self.read_file(path, limit=max_bytes_each))
            except OSError:
                chunks.append(None)
        return chunks

    async def write_file(self, path: str, data: bytes, *, create_parents: bool = True) -> FileStat:
        absolute = self._absolute(path)
        key = self._locate(absolute, create=create_parents)
        # The lock an edit holds across its read and write: a write must not
        # land between them and then be lost to the edit's.
        async with self._edit_locks.setdefault(key, asyncio.Lock()):
            if key in self._dirs:
                raise IsADirectoryError(absolute)
            self._store(key, bytes(data))
            return self._stat(key, absolute)

    async def replace_file(self, path: str, data: bytes, *, expected: bytes) -> FileStat:
        absolute = self._absolute(path)
        key = self._locate(absolute)
        if key in self._dirs:
            raise IsADirectoryError(absolute)
        if key not in self._files:
            raise FileNotFoundError(absolute)
        if self._files[key] != expected:
            raise FileChangedError(f"File changed on disk; reopen before saving: {absolute}")
        self._store(key, bytes(data))
        return self._stat(key, absolute)

    async def remove_file(self, path: str, *, missing_ok: bool = False) -> None:
        absolute = self._absolute(path)
        try:
            key = self._locate(absolute)
        except FileNotFoundError:
            if missing_ok:
                return
            raise
        # As an edit does, so that one cannot write back a file removed under it.
        async with self._edit_locks.setdefault(key, asyncio.Lock()):
            if key in self._dirs:
                raise IsADirectoryError(absolute)
            if key not in self._files:
                if missing_ok:
                    return
                raise FileNotFoundError(absolute)
            del self._files[key]
            del self._mtimes[key]

    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult:
        absolute = self._absolute(path)
        try:
            key = self._locate(absolute)
        except (FileNotFoundError, NotADirectoryError):
            raise ToolInputError(f"Could not edit file: {absolute}. File not found.") from None
        async with self._edit_locks.setdefault(key, asyncio.Lock()):
            if key in self._dirs:
                raise ToolInputError(f"Could not edit file: {absolute}. Path is a directory.")
            if key not in self._files:
                raise ToolInputError(f"Could not edit file: {absolute}. File not found.")
            # Decoded as a text-mode read decodes it, line endings translated,
            # so the fake edits what `LocalWorkspace` would on a Unix machine.
            raw_content = io.TextIOWrapper(io.BytesIO(self._files[key]), encoding="utf-8").read()
            # A real workspace gives up the event loop between its read and its
            # write. Doing so here lets a test of concurrent edits fail if the
            # lock around them is ever dropped.
            await asyncio.sleep(0)
            final_content, result = edit_content(raw_content, edits, absolute)
            self._store(key, final_content.encode("utf-8"))
            return result

    async def list_dir(self, path: str) -> Sequence[FileStat]:
        absolute = self._absolute(path)
        key = self._locate(absolute)
        if key in self._files:
            raise NotADirectoryError(absolute)
        if key not in self._dirs:
            raise FileNotFoundError(absolute)
        children = sorted(
            entry
            for entry in (*self._files, *self._dirs)
            if entry != key and posixpath.dirname(entry) == key
        )
        return [
            self._stat(entry, str(PurePosixPath(absolute) / posixpath.basename(entry)))
            for entry in children
        ]

    async def glob(
        self, pattern: str, *, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]:
        segments, directories_only = split_glob_pattern(pattern)
        base = self._root if root is None else self._absolute(root)
        try:
            key = self._locate(base)
        except (FileNotFoundError, NotADirectoryError):
            return []
        if key not in self._dirs:
            return []
        prefix = "/" if key == "/" else key + "/"
        matches = []
        for entry in (*self._files, *self._dirs):
            if not entry.startswith(prefix) or entry == key:
                continue
            is_dir = entry in self._dirs
            if directories_only and not is_dir:
                continue
            names = entry[len(prefix) :].split("/")
            if _segments_match(segments, names, is_dir=is_dir):
                matches.append(tuple(names))
        matches.sort()
        return [
            WsPath(str(PurePosixPath(base).joinpath(*names))) for names in matches[: max(limit, 0)]
        ]

    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
        return {name: self._which(name) for name in names}

    async def exec(
        self, spec: ExecSpec, output: Sink[bytes], *, stderr: Sink[bytes] | None = None
    ) -> Process:
        if self.closed:
            raise WorkspaceClosedError("the fake workspace is closed")
        self.exec_calls.append(spec)
        cwd = self._root if spec.cwd is None else self._absolute(spec.cwd)
        cwd_key = self._locate(cwd)
        if cwd_key in self._files:
            raise NotADirectoryError(cwd)
        if cwd_key not in self._dirs:
            raise FileNotFoundError(cwd)
        key: str | tuple[str, ...] = (
            spec.command if spec.command is not None else tuple(spec.argv or ())
        )
        scripted = self._scripts.get(key)
        if scripted is None:
            raise UnscriptedCommandError(f"FakeWorkspace has no scripted result for {key!r}")
        result = scripted(spec) if callable(scripted) else scripted
        process = _FakeProcess(
            result, spec.timeout, output, stderr=stderr, on_done=self._processes.discard
        )
        self._processes.add(process)
        return process

    async def fork(self, *, kind: ForkKind, label: str) -> ForkedWorkspace:
        if self.closed:
            raise WorkspaceClosedError(f"the workspace at {self._root} is closed")
        if kind != "worktree" or not self._forkable:
            raise ForkUnavailableError(f"this fake workspace has no {kind!r} fork")
        check_fork_label(label)
        fork = FakeFork(self, label, f"{FAKE_FORKS_DIR}/{label}-{len(self.forks) + 1}")
        self._forks.add(fork)
        self.forks.append(fork)
        return fork

    async def start_job(self, spec: JobSpec) -> Job:
        if self.closed:
            raise WorkspaceClosedError(f"the workspace at {self._root} is closed")
        cwd = self._root if spec.cwd is None else self._absolute(spec.cwd)
        cwd_key = self._locate(cwd)
        if cwd_key in self._files:
            raise NotADirectoryError(cwd)
        if cwd_key not in self._dirs:
            raise FileNotFoundError(cwd)
        argv = tuple(spec.argv)
        scripted = self._scripts.get(argv)
        if scripted is None:
            raise UnscriptedCommandError(f"FakeWorkspace has no scripted result for {argv!r}")
        if callable(scripted):
            scripted = scripted(ExecSpec(argv=argv, cwd=spec.cwd, env=spec.env))
        job = FakeJob(
            f"fake-job-{len(self.jobs) + 1:04d}", spec, cwd, scripted, on_change=self._job_changed
        )
        self.jobs.append(job)
        self._own_jobs.append(job)
        return job

    async def reclaim_job(self, token: bytes) -> Job:
        if self.closed:
            raise WorkspaceClosedError(f"the workspace at {self._root} is closed")
        # Persisted or not, as a `LocalWorkspace` does: the token is the id,
        # which `list_jobs` gives to anyone who asks.
        for job in self.jobs:
            if job.id.encode() == token:
                return job
        raise JobNotFoundError(f"no job for the token {token!r}")

    def _job_changed(self, info: JobInfo) -> None:
        for feed in self._job_feeds:
            feed.put_nowait(info)

    async def watch_jobs(self, events: Sink[JobInfo]) -> Process:
        if self.closed:
            raise WorkspaceClosedError(f"the workspace at {self._root} is closed")
        feed: asyncio.Queue[JobInfo] = asyncio.Queue()
        self._job_feeds.append(feed)

        def ended(watch: JobWatch) -> None:
            self._job_watches.discard(watch)
            self._job_feeds.remove(feed)

        watch = JobWatch(_drain(feed), events, on_done=ended)
        self._job_watches.add(watch)
        return watch

    async def list_jobs(self, *, limit: int = 50) -> Sequence[JobInfo]:
        newest_first = sorted(self.jobs, key=lambda job: job.id, reverse=True)
        return [await job.info() for job in newest_first[: max(limit, 0)]]

    async def sweep_jobs(self, *, older_than: float) -> int:
        if self.closed:
            raise WorkspaceClosedError(f"the workspace at {self._root} is closed")
        check_sweep_age(older_than)
        cutoff = time.time() - older_than
        kept = []
        for job in self.jobs:
            ended_at = (await job.info()).ended_at
            if ended_at is None or ended_at >= cutoff:
                kept.append(job)
        swept = len(self.jobs) - len(kept)
        # In place: a fork lists and sweeps the same jobs through this list.
        self.jobs[:] = kept
        return swept

    async def aclose(self) -> None:
        self.closed = True
        for process in list(self._processes):
            await process.kill()
        for watch in list(self._job_watches):
            await watch.kill()
        for job in self._own_jobs:
            if not job.persisted:
                await job.kill()
        for fork in list(self._forks):
            await fork._discard(by_parent=True)

    # -- internals ----------------------------------------------------------

    def _absolute(self, path: str) -> str:
        """Expand ``~`` and anchor a relative path at the root.

        The path is joined as `pathlib` joins it for `LocalWorkspace`: ``.``
        segments and doubled or trailing slashes go, and ``..`` segments stay.
        """
        if path == "~" or path.startswith("~/"):
            if self._home is None:
                raise FileNotFoundError(NO_HOME_DIRECTORY)
            path = self._home + path[1:]
        elif path.startswith("~"):
            # `~name`: this workspace has no other users.
            raise FileNotFoundError(NO_HOME_DIRECTORY)
        return str(PurePosixPath(self._root) / path)

    def _locate(self, absolute: str, *, create: bool = False) -> str:
        """Follow a path name by name to the key its entry is stored under.

        Every name before the last must be a directory, as it must be for a
        real file system to follow the path: ``pkg/../a.py`` is found only when
        ``pkg`` is a directory. A file in the way raises `NotADirectoryError`,
        and a missing directory raises `FileNotFoundError` unless `create` asks
        for it to be made. The last name may be anything, or nothing.
        """
        current = "/"
        for name in PurePosixPath(absolute).parts[1:]:
            if current in self._files:
                raise NotADirectoryError(absolute)
            if current not in self._dirs:
                if not create:
                    raise FileNotFoundError(absolute)
                self._dirs.add(current)
                self._touch(current)
            current = posixpath.dirname(current) if name == ".." else posixpath.join(current, name)
        return current

    def _make_dirs(self, absolute: str) -> None:
        key = self._locate(absolute, create=True)
        if key in self._files:
            raise NotADirectoryError(absolute)
        if key not in self._dirs:
            self._dirs.add(key)
            self._touch(key)

    def _store(self, key: str, data: bytes) -> None:
        self._files[key] = data
        self._touch(key)

    def _touch(self, key: str) -> None:
        self._clock += 1
        self._mtimes[key] = self._clock

    def _file(self, absolute: str) -> bytes:
        key = self._locate(absolute)
        if key in self._dirs:
            raise IsADirectoryError(absolute)
        if key not in self._files:
            raise FileNotFoundError(absolute)
        return self._files[key]

    def _tree(self) -> dict[str, bytes]:
        """Return the files under the root, by their path relative to it."""
        prefix = self._root.rstrip("/") + "/"
        return {
            key[len(prefix) :]: data for key, data in self._files.items() if key.startswith(prefix)
        }

    def _stat(self, key: str, absolute: str) -> FileStat:
        """Describe the entry stored under `key`, by the path the caller used."""
        if key in self._dirs:
            return FileStat(WsPath(absolute), "dir", 0, self._mtimes[key])
        return FileStat(WsPath(absolute), "file", len(self._files[key]), self._mtimes[key])

    def _which(self, name: str) -> WsPath | None:
        if "/" not in name:
            program = self._programs.get(name)
            return None if program is None else WsPath(program)
        # A name with a separator is a path, not something to search for. No
        # file here carries an executable bit, so the paths named as programs
        # are the ones that count as runnable.
        try:
            absolute = self._absolute(name)
        except FileNotFoundError:
            return None
        return WsPath(absolute) if absolute in self._programs.values() else None


class FakeFork(FakeWorkspace):
    """A fork of a `FakeWorkspace`: a copy of its tree, under its own root.

    It runs the commands its parent has scripted, those scripted after the fork
    was made included. Tests may read `label`, `concluded` and `discarded`.

    A fake workspace has no commits, so the copy is of the parent's tree as it
    is. A git worktree starts from the last commit instead, without what the
    parent has changed since.

    Set `save_fails` and `conclude` raises `ForkNotSavedError` as a workspace
    does whose changes could not be saved: the fork is closed, the error is
    raised again on later calls, and `discard` then does nothing.
    """

    def __init__(self, parent: FakeWorkspace, label: str, root: str) -> None:
        self._base = parent._tree()
        super().__init__(
            self._base,
            root=root,
            home=parent._home,
            state_dir=f"{root}.state",
            programs=parent._programs,
            shell=parent._shell,
            shell_is_bash=parent._shell_is_bash,
            forkable=True,
        )
        self._scripts = parent._scripts
        self.jobs = parent.jobs
        # One registry, so a watch on either sees the jobs of both.
        self._job_feeds = parent._job_feeds
        self._parent = parent
        self.label = label
        self.concluded: ForkResult | None = None
        """What `conclude` returned, once it has been called."""
        self.discarded = False
        self.save_fails = False
        self._not_saved: ForkNotSavedError | None = None
        self._discarded_by_parent = False

    async def conclude(self, *, description: str) -> ForkResult:
        if self._not_saved is not None:
            raise self._not_saved
        if self.concluded is not None:
            return self.concluded
        if self._discarded_by_parent:
            raise ForkDiscardedError(f"the fake fork at {self._root} was discarded with its parent")
        if self.discarded:
            return ForkResult(has_changes=False)
        await super().aclose()
        if self.save_fails:
            self._parent._forks.discard(self)
            self._not_saved = ForkNotSavedError(
                f"the fake fork at {self._root} was told not to save",
                kept_at=WsPath(self._root),
            )
            raise self._not_saved
        tree = self._tree()
        if tree == self._base:
            self.concluded = ForkResult(has_changes=False)
        else:
            refs = self._parent.fork_refs
            ref = f"tau-agent-{self.label}"
            if ref in refs:
                # The name is taken, by an earlier fork with this label.
                ref = f"{ref}-{len(refs) + 1}"
            refs[ref] = tree
            self.concluded = ForkResult(has_changes=True, ref=ref)
        self._parent._forks.discard(self)
        return self.concluded

    async def discard(self) -> None:
        await self._discard(by_parent=False)

    async def _discard(self, *, by_parent: bool) -> None:
        if self.concluded is not None or self.discarded or self._not_saved is not None:
            return
        self._discarded_by_parent = by_parent
        await super().aclose()
        self.discarded = True
        self._parent._forks.discard(self)

    async def aclose(self) -> None:
        await self.discard()


class FakeJob:
    """A job of a `FakeWorkspace`: a scripted result, read through the `Job` calls.

    What the command printed is its log from the start. One whose result hangs
    is running until it is killed, its cap runs out, or a test calls `finish`.
    Tests may read `id`, `spec` and `persisted`.
    """

    def __init__(
        self,
        job_id: str,
        spec: JobSpec,
        cwd: str,
        result: FakeExecResult,
        *,
        on_change: Callable[[JobInfo], object] = lambda info: None,
    ) -> None:
        self.id = job_id
        self.spec = spec
        self.persisted = False
        """Whether `persist` was called, so that closing the workspace spares it."""
        self._on_change = on_change
        self._cwd = cwd
        self._log = result.output
        self._started_at = time.time()
        self._deadline = None if spec.cap_seconds is None else self._started_at + spec.cap_seconds
        self._over = asyncio.Event()
        self._exit_code: int | None = None
        self._ended_at: float | None = None
        self._outcome: str | None = None
        # A watcher is told of the start, and then of the end, as two changes.
        self._on_change(self._info())
        if 0 < spec.log_max_bytes < len(self._log):
            self._end(-9, "log_overflow")
        elif not result.hangs:
            self._end(result.exit_code, "exited")
        elif spec.cap_seconds is not None:
            # Nothing runs the job, so a timer ends it for those who only watch.
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().call_later(spec.cap_seconds + 0.01, self._settle)

    def finish(self, exit_code: int = 0, *, output: bytes | str = b"") -> None:
        """End a running job as if its command had printed `output` and exited."""
        self._settle()
        if self._over.is_set():
            return
        self._log += output.encode() if isinstance(output, str) else output
        self._end(exit_code, "exited")

    async def info(self) -> JobInfo:
        self._settle()
        return self._info()

    def _info(self) -> JobInfo:
        return JobInfo(
            id=self.id,
            label=self.spec.label,
            argv=tuple(self.spec.argv),
            cwd=WsPath(self._cwd),
            status="done" if self._over.is_set() else "running",
            started_at=self._started_at,
            deadline=self._deadline,
            exit_code=self._exit_code,
            ended_at=self._ended_at,
            outcome=self._outcome,
            log_size=len(self._log),
            owner=self.spec.owner,
            persisted=self.persisted,
        )

    async def tail(self, *, start: int | None = None, max_bytes: int) -> FileChunk:
        if max_bytes < 0:
            raise ValueError("max_bytes must not be negative")
        if start is not None and start < 0:
            raise ValueError("start must not be negative")
        size = len(self._log)
        offset = max(0, size - max_bytes) if start is None else min(start, size)
        data = self._log[offset : offset + max_bytes]
        return FileChunk(data=data, offset=offset, total_size=size, eof=offset + len(data) >= size)

    async def wait(self, *, timeout: float | None = None) -> JobInfo | None:
        self._settle()
        limits = [limit for limit in (timeout, self._until_deadline()) if limit is not None]
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._over.wait(), min(limits) if limits else None)
        self._settle()
        if not self._over.is_set() and timeout is None:
            # Woken at the deadline a moment early, by the clock `_settle` reads.
            return await self.wait()
        return await self.info() if self._over.is_set() else None

    async def kill(self, *, how: KillHow = "term") -> bool:
        self._settle()
        if self._over.is_set():
            return False
        self._end(-15 if how == "term" else -9, "signalled")
        return True

    async def persist(self) -> bytes:
        self.persisted = True
        return self.id.encode()

    def _until_deadline(self) -> float | None:
        return None if self._deadline is None else max(0.0, self._deadline - time.time())

    def _settle(self) -> None:
        """End the job if its cap has run out. Nothing runs it, so readers ask."""
        if not self._over.is_set() and self._deadline is not None and time.time() >= self._deadline:
            self._end(-15, "timeout")

    def _end(self, exit_code: int, outcome: str) -> None:
        self._exit_code = exit_code
        self._outcome = outcome
        self._ended_at = time.time()
        self._over.set()
        self._on_change(self._info())


async def _drain(feed: asyncio.Queue[JobInfo]) -> AsyncIterator[JobInfo]:
    while True:
        yield await feed.get()


class _FakeProcess:
    """A scripted command, delivered to its sink by a task of its own."""

    def __init__(
        self,
        result: FakeExecResult,
        timeout: float | None,
        output: Sink[bytes],
        *,
        stderr: Sink[bytes] | None = None,
        on_done: Callable[[_FakeProcess], object],
    ) -> None:
        self._result = result
        self._timeout = timeout
        self._output = output
        self._stderr = stderr
        self._on_done = on_done
        self._killed = asyncio.Event()
        self._started = monotonic()
        self._task = asyncio.create_task(self._play())
        # A failure is `wait`'s to raise. Looking at it here keeps asyncio from
        # logging it as never retrieved when nobody waits.
        self._task.add_done_callback(lambda task: task.cancelled() or task.exception())

    async def wait(self) -> ExecStatus:
        try:
            return await asyncio.shield(self._task)
        except asyncio.CancelledError:
            if not self._task.done():
                await self.kill()
            raise

    async def kill(self, *, how: KillHow = "kill") -> None:
        self._killed.set()
        with contextlib.suppress(Exception):
            await asyncio.shield(self._task)

    async def _play(self) -> ExecStatus:
        timed_out = False
        sinks = [self._output] if self._stderr is None else [self._output, self._stderr]
        try:
            if self._result.output:
                await self._output.put(self._result.output)
            if self._result.stderr:
                await sinks[-1].put(self._result.stderr)
            if self._result.hangs:
                try:
                    await asyncio.wait_for(self._killed.wait(), self._timeout)
                except TimeoutError:
                    timed_out = True
        except BaseException as failure:
            # Each stream is ended exactly once whatever went wrong, a `put`
            # that raised included.
            for sink in sinks:
                with contextlib.suppress(Exception):
                    await sink.end(error=str(failure) or type(failure).__name__)
            raise
        else:
            try:
                await self._output.end()
            finally:
                if self._stderr is not None:
                    await self._stderr.end()
        finally:
            self._on_done(self)
        stopped = timed_out or (self._result.hangs and self._killed.is_set())
        return ExecStatus(
            exit_code=-9 if stopped else self._result.exit_code,
            timed_out=timed_out,
            killed=stopped,
            duration_seconds=monotonic() - self._started,
        )


def _segments_match(pattern: Sequence[str], names: Sequence[str], *, is_dir: bool) -> bool:
    """Match path components against glob segments, as `pathlib` does.

    A ``**`` segment stands for any number of directories, so a pattern that
    ends in one matches directories only.
    """
    if not pattern:
        return not names
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        if not rest:
            return is_dir
        return any(_segments_match(rest, names[skip:], is_dir=is_dir) for skip in range(len(names)))
    if not names or not fnmatch.fnmatchcase(names[0], head):
        return False
    return _segments_match(rest, names[1:], is_dir=is_dir)


if TYPE_CHECKING:
    # The type checker holds the fake to the interface.
    _conforms: type[Workspace] = FakeWorkspace
    _fork_conforms: type[ForkedWorkspace] = FakeFork
    _job_conforms: type[Job] = FakeJob


__all__ = [
    "FAKE_HOME",
    "FAKE_FORKS_DIR",
    "FAKE_ROOT",
    "FAKE_STATE_DIR",
    "FakeExecHandler",
    "FakeExecResult",
    "FakeFork",
    "FakeJob",
    "FakeWorkspace",
    "UnscriptedCommandError",
]
