"""The on-disk job registry of a `LocalWorkspace`: where a job lives, and its state.

A job is a command started outside the process tree of whoever asked for it,
and the registry is the only thing that still knows about it once that process
has exited. So a job is its files and nothing else: one manifest written at
spawn, one log the OS appends to, and one marker written at exit. A `JobRecord`
is a snapshot of those three, which is why the store is synchronous and has no
asyncio: `tau_exec.local_jobs` starts the processes, and every reader takes the
same truth off the same directory.

    <root>/<cwd-slug>-<hash>/<id>/job.json     written once at spawn
                                 /out.log      stdout and stderr, appended
                                 /done.json    written once at exit

The directory-per-job shape is the whole design. A log written to a pipe
needs a live reader, so a registry built on pipes would need a process kept
alive to stay readable; the fd-level redirect instead costs one directory of
files and lets the spawner exit as soon as it has written the manifest. In
exchange, the registry can see a job it did not start — a launch script, a
build left behind by a crash — because all it needs is the manifest.

Two limits are worth naming. Liveness is `os.kill(pid, 0)`, which is POSIX:
it says only what the kernel will signal, and a process we do not own answers
`EPERM` because we may signal it and not because it is ours. And a pid is a
recycled number, so a dead job can look alive. Where `/proc` exists the
manifest records when the job's process started, in the kernel's clock ticks
since boot, and the process behind the pid is the job only if it started at
that tick. The number does not move when the wall clock is set.

A manifest without it, which is one written before it was recorded, is checked
twice instead: the command line of the process against the recorded argv, and
the time it started against the time the job did. A process that differs in
both is somebody else's, and the job is `lost`. One alone is not enough to say
so: a job that `exec`s another program, or is a script, has a command line of
its own from the start. Without `/proc`, only the pid is checked, and a row can
be wrong in that one way.

None of this crosses the `Workspace` interface. A caller holds a `Job` and
reads `JobInfo`, which names no pid and no path (see `tau_exec.workspace`).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import stat
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from tau_exec.workspace import JobInfo, JobStatus, WsPath

MANIFEST_VERSION = 1
MANIFEST_NAME = "job.json"
LOG_NAME = "out.log"
DONE_NAME = "done.json"

LAST_LINE_WIDTH = 120

#: The least age, in seconds, at which `JobStore.sweep` deletes a directory
#: that has no done marker, whatever age it was asked to sweep at.
SWEEP_UNFINISHED_SECONDS = 3600.0

# Injected by callers that need to fake an answer: a recycled pid cannot be
# conjured in a test, and the real `/proc` must never be a test's dependency.
Liveness = Callable[[int], bool]
CmdlineReader = Callable[[int], list[str] | None]
StartReader = Callable[[int], float | None]
TicksReader = Callable[[int], int | None]

# How long after a job's recorded start its process may have started and still
# be the job's. The two times are read off different clocks, a second apart at
# worst; a pid is not handed out again within ten.
START_SLACK_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class JobRecord:
    """One job, as its manifest and done marker said at the last read.

    Plain data, so a widget can hold a snapshot between polls. Paths are
    absolute; the log is read through `JobStore.tail`, never by a caller who
    opens it.
    """

    id: str
    label: str
    argv: tuple[str, ...]
    cwd: str
    pid: int
    pgid: int
    started_at: float
    deadline: float | None
    unit: str | None
    parent_session: str | None
    dir: Path
    log_path: Path
    rc: int | None = None
    ended_at: float | None = None
    outcome: str | None = None
    error: str | None = None
    #: When the process started, in clock ticks since boot; None if not known.
    pid_ticks: int | None = None
    #: Whether `JobStore.mark_persisted` was called: the job is meant to
    #: outlive the workspace that started it.
    persisted: bool = False

    def status(
        self,
        now: float | None = None,
        *,
        is_alive: Liveness | None = None,
        read_cmdline: CmdlineReader | None = None,
        read_started: StartReader | None = None,
        read_ticks: TicksReader | None = None,
    ) -> JobStatus:
        """Return the job's state: running, overdue, done, lost, unreadable.

        `done.json` is the only evidence of an exit, and the pid decides the
        rest. A running job past its deadline is `overdue` rather than a new
        state — it is still running, and the caller still kills it the same
        way. `is_alive` is the seam for liveness, and `read_ticks`,
        `read_cmdline` and `read_started` for the recycled-pid check; pass
        them in a test, leave them out in code, where the real readers are
        used.
        """
        if self.error is not None:
            return "unreadable"
        done = self.dir / DONE_NAME
        if done.is_file():
            return "done"
        alive = (is_alive or _pid_is_alive)(self.pid) and not _pid_is_anothers(
            self,
            read_cmdline or _READ_CMDLINE,
            read_started or read_process_start,
            read_ticks or read_process_ticks,
        )
        if not alive:
            return "lost"
        if self.deadline is not None and (now or _now()) > self.deadline:
            return "overdue"
        return "running"

    def elapsed(self, now: float | None = None) -> float:
        """Seconds from spawn to finish, or to now for a job still running."""
        end = self.ended_at if self.ended_at is not None else (now or _now())
        return max(0.0, end - self.started_at)


class JobStore:
    """Reads and writes the job directories under one root.

    The store makes every path, so a caller cannot point a job's log at
    somewhere it does not own. Every method is blocking and best-effort about
    other people's files: a manifest it cannot parse comes back as an
    `unreadable` job rather than raising, because a row that says so beats a
    listing that does not exist.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def create(
        self,
        *,
        label: str,
        argv: tuple[str, ...] | list[str],
        cwd: str | Path,
        pid: int,
        pgid: int,
        started_at: float,
        deadline: float | None = None,
        unit: str | None = None,
        parent_session: str | None = None,
        job_id: str | None = None,
        pid_ticks: int | None = None,
    ) -> JobRecord:
        """Register a job that has been spawned; write its manifest and log.

        `pid_ticks` is `read_process_ticks(pid)`, read by whoever spawned the
        process while it is certain that the pid is still the job's.

        The log is created here so a tail of a job that has written nothing is
        an empty file rather than a missing one. The directory is filled under
        a hidden name and renamed into the registry last, so a reader finds a
        job whole or not at all: never a directory whose manifest is not
        there yet.

        Pass `job_id` (from `prepare`) when the directory and its log already
        exist, which is how a spawner that opened the log before the child got
        a pid keeps the manifest beside it. Leave it out to mint a fresh id.
        """
        argv = tuple(argv)
        cwd = str(cwd)
        job_id = job_id or new_job_id(started_at)
        directory = self._job_dir_for(job_id, cwd)
        staging = _staging_dir(directory)
        # The root and the project directory are private too, so the whole
        # tree is 0700 rather than only the leaf a job's files live in.
        _mkdir_private(self.root)
        _mkdir_private(directory.parent)
        _mkdir_private(staging)
        try:
            _touch_private(staging / LOG_NAME)
            _write_json_atomic(
                staging / MANIFEST_NAME,
                {
                    "v": MANIFEST_VERSION,
                    "id": job_id,
                    "label": label,
                    "argv": list(argv),
                    "cwd": cwd,
                    "pid": pid,
                    "pgid": pgid,
                    "pid_ticks": pid_ticks,
                    "started_at": started_at,
                    "deadline": deadline,
                    "unit": unit,
                    "parent_session": parent_session,
                    "persisted": False,
                },
            )
            # A directory, not a file: the rename fails rather than replace a
            # job that is there already.
            os.rename(staging, directory)
        except OSError:
            # A job with no manifest is not a job, so it leaves no directory.
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return _job_from_manifest(
            job_id,
            directory,
            label=label,
            argv=argv,
            cwd=cwd,
            pid=pid,
            pgid=pgid,
            started_at=started_at,
            deadline=deadline,
            unit=unit,
            parent_session=parent_session,
            pid_ticks=pid_ticks,
        )

    def prepare(self, job_id: str, cwd: str | Path) -> Path:
        """Make a job's directory and its empty log; return the log path.

        A spawner cannot use `create` alone: the child's stdout is the log, so
        the file has to exist before the child, and the manifest wants a pid
        the child does not have yet. This is the half that comes first. The
        directories are private and the log is `0600`, exactly as `create`
        leaves them. The directory has a hidden name until `create` renames it
        into the registry, so a job is not listed before its manifest is
        written, and one whose spawn never finished is never listed. The log
        stays the same file across the rename, and the child goes on writing to
        it. `sweep` removes what such a spawn leaves.
        """
        staging = _staging_dir(self._job_dir_for(job_id, cwd))
        _mkdir_private(self.root)
        _mkdir_private(staging.parent)
        _mkdir_private(staging)
        _touch_private(staging / LOG_NAME)
        return staging / LOG_NAME

    def get(self, job_id: str) -> JobRecord | None:
        """Return the job for `job_id`, or None when there is no such job.

        An id is a directory name here, so one that is not of the shape
        `new_job_id` makes names no job: not `..`, not a path.
        """
        if _JOB_ID.fullmatch(job_id) is None:
            return None
        for directory in self._project_dirs():
            candidate = directory / job_id
            if not _is_real_dir(candidate):
                continue
            return _read_listed(candidate)
        return None

    def recent(self, *, limit: int = 50) -> list[JobRecord]:
        """Return jobs newest first, including any with an unreadable manifest.

        Ids sort chronologically by construction, to the second, so sorting
        them descending is the timeline. A directory that holds no manifest is
        still a row, because a half-written job is worth seeing more than a
        clean listing.
        """
        jobs = [
            job
            for directory in self._project_dirs()
            for job in (_read_listed(child) for child in _job_dirs(directory))
            if job is not None
        ]
        # The id carries the second a job started in, and is all an unreadable
        # row has. Within a second the manifest's own clock decides.
        jobs.sort(key=lambda job: (job.id[:_STAMP_LENGTH], job.started_at, job.id), reverse=True)
        return jobs[:limit] if limit > 0 else []

    def mark_persisted(self, job_id: str) -> bool:
        """Record in the manifest that a job outlives whoever started it.

        The one change a manifest takes after the spawn. It is written whole
        and swapped in, so a reader sees the manifest before or after and never
        half of it. Returns False when there is no manifest to mark, which is a
        job whose record is gone or cannot be read.
        """
        job = self.get(job_id)
        if job is None or job.error is not None:
            return False
        if job.persisted:
            return True
        manifest = job.dir / MANIFEST_NAME
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False
            data["persisted"] = True
            _write_json_atomic(manifest, data)
        except (OSError, ValueError):
            return False
        return True

    def finish(self, job: JobRecord, *, rc: int, outcome: str, ended_at: float) -> JobRecord:
        """Write `done.json` for a job that has exited; return its new snapshot.

        Atomic, because a half-written marker would report an exit we cannot
        read. Nothing here looks at the process: the caller is the supervisor
        that waited for it.
        """
        payload = {
            "v": MANIFEST_VERSION,
            "rc": rc,
            "outcome": outcome,
            "ended_at": ended_at,
        }
        _write_json_atomic(job.dir / DONE_NAME, payload)
        return _read_job(job.dir)

    def tail(
        self,
        job: JobRecord,
        *,
        start: int = 0,
        max_bytes: int = 65_536,
    ) -> tuple[bytes, int]:
        """Read the log from `start` to at most `max_bytes`; return bytes, size.

        The size is the file's current size so the caller can keep the returned
        cursor for the next poll and know whether it read everything. A `start`
        past the end is not an error — the log has not grown — and returns
        empty bytes with the real size. A missing log is `(b"", 0)`.
        """
        try:
            with job.log_path.open("rb") as handle:
                size = os.fstat(handle.fileno()).st_size
                if start >= size:
                    return b"", size
                handle.seek(start)
                return handle.read(max_bytes), size
        except FileNotFoundError:
            return b"", 0

    def last_line(self, job: JobRecord) -> str | None:
        """Return the last non-empty line of the log, truncated for a row.

        Reads only the window at the end of the file, so the row costs the
        same whether the job has written a line or a gigabyte. Undecodable
        bytes are replaced rather than dropped: a row shows something.
        """
        window = 4096
        try:
            size = job.log_path.stat().st_size
        except OSError:
            return None
        if size == 0:
            return None
        offset = max(0, size - window)
        try:
            with job.log_path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
        except OSError:
            return None
        for line in reversed(chunk.splitlines()):
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                return text[:LAST_LINE_WIDTH]
        return None

    def sweep(self, *, older_than: float) -> int:
        """Delete the directories of jobs that ended over `older_than` seconds ago.

        Returns how many went. A job that ended is as old as its marker. A
        directory with no marker is as old as the newest of itself, its
        manifest and its log, and is kept until that is `SWEEP_UNFINISHED_SECONDS`
        old however small `older_than` is: it may be a job that is being
        started, or one that has exited and whose marker is about to land. A
        job that is running or overdue is never touched.

        Only what this store made is deleted: a directory named as a job id, in
        a project directory, neither of them a symbolic link. Nothing here
        raises: a sweep runs unattended and a directory it cannot read is
        simply left for another day.
        """
        now = _now()
        removed = 0
        for directory in self._project_dirs():
            for child in _job_dirs(directory):
                if self._sweep_one(child, now, older_than):
                    removed += 1
            # What a spawn that never finished, or a removal that was cut
            # short, left under a hidden name. It is no job, so not counted,
            # and it is given the same floor as a job with no marker.
            floor = now - max(older_than, SWEEP_UNFINISHED_SECONDS)
            for hidden in _hidden_dirs(directory):
                logged = _real_file_mtime(hidden / LOG_NAME) or 0.0
                if max(_mtime(hidden), logged) < floor:
                    shutil.rmtree(hidden, ignore_errors=True)
        return removed

    def _sweep_one(self, directory: Path, now: float, older_than: float) -> bool:
        try:
            if _JOB_ID.fullmatch(directory.name) is None or not _is_real_dir(directory):
                return False
            ended = _real_file_mtime(directory / DONE_NAME)
            if ended is not None:
                if ended >= now - older_than:
                    return False
            else:
                touched = [
                    os.lstat(directory).st_mtime,
                    _real_file_mtime(directory / MANIFEST_NAME),
                    _real_file_mtime(directory / LOG_NAME),
                ]
                newest = max(when for when in touched if when is not None)
                if newest >= now - max(older_than, SWEEP_UNFINISHED_SECONDS):
                    return False
                # Whatever state a readable manifest implies decides it, so a
                # job still running past its own retention is kept.
                if _read_job(directory).status() in ("running", "overdue"):
                    return False
            # It refuses a symbolic link, and does not follow one inside.
            _remove_job_dir(directory)
        except OSError:
            return False
        return True

    def info(self, job: JobRecord) -> JobInfo:
        """Return what a caller across the interface is told about `job`.

        The record with its status worked out and its log measured, and without
        the pid and the paths, which mean nothing to a caller elsewhere.
        """
        status = job.status()
        if status == "done" and job.rc is None:
            # The marker landed between reading the record and asking for its
            # status. Read again, so that a done job always says how it ended.
            job = self.get(job.id) or job
        return JobInfo(
            id=job.id,
            label=job.label,
            argv=job.argv,
            cwd=WsPath(job.cwd),
            status=status,
            started_at=job.started_at,
            deadline=job.deadline,
            exit_code=job.rc,
            ended_at=job.ended_at,
            outcome=job.outcome,
            log_size=_size(job.log_path),
            reason=job.error,
            owner=job.parent_session,
            persisted=job.persisted,
        )

    def info_of(self, job_id: str) -> JobInfo:
        """Return `info` for an id. A job the registry no longer holds is ``unreadable``."""
        job = self.get(job_id)
        if job is None:
            job = _unreadable(self.root / job_id, "no such job", label=job_id)
        return self.info(job)

    def _project_dirs(self) -> list[Path]:
        """Return the project directories under the root, oldest path first."""
        try:
            return sorted(child for child in self.root.iterdir() if _is_real_dir(child))
        except OSError:
            return []

    def _job_dir_for(self, job_id: str, cwd: str | Path) -> Path:
        return self.root / project_dir_name(Path(cwd)) / job_id


def project_dir_name(cwd: Path) -> str:
    """Return ``<slug>-<hash>`` for a working directory.

    The slug of the resolved path, relative to the home directory when it is
    under it, and the first six hex characters of the path's SHA-256. Tau names
    a project's session directory the same way, so the two line up.
    """
    resolved = cwd.resolve()
    digest = sha256(str(resolved).encode("utf-8")).hexdigest()[:6]
    slug = _slugify_path(resolved)
    return f"{slug or 'project'}-{digest}"


def _slugify_path(path: Path, *, max_length: int = 72) -> str:
    parts = [part for part in path.parts if part not in (path.anchor, "")]
    try:
        relative_to_home = path.relative_to(Path.home())
    except (ValueError, RuntimeError):
        pass
    else:
        parts = ["home", *relative_to_home.parts]

    slug_parts = [
        normalized
        for part in parts
        if (normalized := re.sub(r"[^a-zA-Z0-9._-]+", "-", part).strip(".-_").lower())
    ]
    slug = "-".join(slug_parts)
    if len(slug) <= max_length:
        return slug

    suffix_parts: list[str] = []
    suffix_length = 0
    for part in reversed(slug_parts):
        next_length = suffix_length + len(part) + (1 if suffix_parts else 0)
        if next_length > max_length:
            break
        suffix_parts.append(part)
        suffix_length = next_length
    return "-".join(reversed(suffix_parts)) or slug[-max_length:].strip("-")


_STAMP_LENGTH = len("20260101-000000")


def new_job_id(started_at: float | None = None) -> str:
    """Return a job id that sorts chronologically: `"%Y%m%d-%H%M%S-<4hex>"`.

    The random suffix separates jobs created in the same second; four hex
    chars is wide enough for a project's parallel jobs and short enough to
    read in a row.
    """
    stamp = datetime.fromtimestamp(started_at if started_at is not None else _now()).strftime(
        "%Y%m%d-%H%M%S"
    )
    return f"{stamp}-{secrets.token_hex(2)}"


_JOB_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{4}")


def _pid_is_alive(pid: int) -> bool:
    """Whether the kernel will signal `pid` (POSIX liveness, not ownership)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Somebody else's process, which is still a live process.
        return True
    except OSError:
        return False
    return True


def read_cmdline(pid: int) -> list[str] | None:
    """Return `/proc/<pid>/cmdline` split into argv, or None when unreadable.

    None means "no opinion", not "mismatch": off Linux, or for a process we
    cannot read, the caller falls back to the pid alone.
    """
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]


# The reader under a name that `JobRecord.status`'s own parameter does not hide.
_READ_CMDLINE: CmdlineReader = read_cmdline


def read_process_ticks(pid: int) -> int | None:
    """Return when the process `pid` started, in clock ticks since boot, or None.

    The 22nd field of `/proc/<pid>/stat`. It is set once, when the process is
    made, and neither an `exec` nor a change of the wall clock moves it. None
    means "no opinion", as for `read_cmdline`.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        # The second field is the program's name in brackets, and may hold
        # spaces and brackets of its own. The fields after its last bracket
        # are plain.
        return int(stat[stat.rindex(")") + 2 :].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def read_process_start(pid: int) -> float | None:
    """Return when the process `pid` started, as a wall-clock time, or None.

    From `/proc`: the start in clock ticks since boot, and the time of boot.
    The time of boot is worked out from the wall clock, so this moves when the
    clock is set, and is used only for a job whose manifest has no ticks.
    None means "no opinion", as for `read_cmdline`.
    """
    ticks = read_process_ticks(pid)
    if ticks is None:
        return None
    try:
        booted = next(
            int(line.split()[1])
            for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines()
            if line.startswith("btime ")
        )
        return booted + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _pid_is_anothers(
    job: JobRecord, read: CmdlineReader, read_started: StartReader, read_ticks: TicksReader
) -> bool:
    """Whether the live process at the job's pid is plainly not the job.

    Where the manifest says at which tick the job's process started, it is
    another's exactly when it started at another. Otherwise it is when it runs
    another command and also started well after the job did. A reader having
    no opinion leaves the job its pid.
    """
    if job.pid_ticks is not None:
        ticks = read_ticks(job.pid)
        if ticks is not None:
            return ticks != job.pid_ticks
    if _cmdline_matches(job, read):
        return False
    started = read_started(job.pid)
    return started is not None and started > job.started_at + START_SLACK_SECONDS


def _cmdline_matches(job: JobRecord, read: CmdlineReader) -> bool:
    """Whether the pid still runs the command the manifest recorded."""
    actual = read(job.pid)
    if actual is None:
        return True
    recorded = list(job.argv)
    if not recorded:
        return True
    # The kernel may resolve the path and drop the interpreter's spelling, so
    # the first entry is compared by basename and the rest exactly.
    if os.path.basename(actual[0]) != os.path.basename(recorded[0]):
        return False
    return actual[1:] == recorded[1:]


def _job_from_manifest(
    job_id: str,
    directory: Path,
    *,
    label: str,
    argv: tuple[str, ...],
    cwd: str,
    pid: int,
    pgid: int,
    started_at: float,
    deadline: float | None,
    unit: str | None,
    parent_session: str | None,
    pid_ticks: int | None = None,
    persisted: bool = False,
) -> JobRecord:
    return JobRecord(
        id=job_id,
        label=label,
        argv=argv,
        cwd=cwd,
        pid=pid,
        pgid=pgid,
        started_at=started_at,
        deadline=deadline,
        unit=unit,
        parent_session=parent_session,
        dir=directory,
        log_path=directory / LOG_NAME,
        pid_ticks=pid_ticks,
        persisted=persisted,
    )


def _read_job(directory: Path) -> JobRecord:
    """Build the job for one directory, never raising on what is in it."""
    manifest = directory / MANIFEST_NAME
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        # Nothing could be read, so the row has only the directory to name it.
        return _unreadable(directory, f"manifest unreadable: {exc}")
    if not isinstance(data, dict):
        return _placeholder(directory, data, "manifest is not an object")
    # The label and id are read before anything that can fail, so an
    # unreadable job can still show what it was called and be pointed at.
    label = str(data.get("label") or "")
    job_id = _manifest_id(data.get("id"), directory)
    try:
        raw_argv = data["argv"]
        if not isinstance(raw_argv, list) or not all(isinstance(part, str) for part in raw_argv):
            raise TypeError("argv must be a list of strings")
        job = _job_from_manifest(
            job_id,
            directory,
            label=label,
            argv=tuple(raw_argv),
            cwd=str(data.get("cwd") or ""),
            pid=int(data["pid"]),
            pgid=int(data["pgid"]),
            started_at=float(data["started_at"]),
            deadline=_optional_float(data.get("deadline")),
            unit=_optional_str(data.get("unit")),
            parent_session=_optional_str(data.get("parent_session")),
            pid_ticks=_optional_int(data.get("pid_ticks")),
            # A manifest written before this was recorded says nothing, and a
            # job nobody is known to have persisted was not.
            persisted=data.get("persisted") is True,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return _placeholder(directory, data, f"manifest malformed: {exc}")
    done = directory / DONE_NAME
    if done.is_file():
        marker = _read_marker(done)
        if marker is None:
            return _unreadable(directory, "done marker malformed", label=label)
        rc, ended_at, outcome = marker
        return _with_marker(job, rc, ended_at, outcome)
    return job


def _read_listed(directory: Path) -> JobRecord | None:
    """Read a job directory that was found, or None if it has gone since.

    A job leaves the registry by being renamed out of it, so a directory
    listed a moment ago may be read part way through leaving, its manifest
    there and its marker not, or neither. What was read counts only if the
    directory is still there afterwards; a name is never used twice.
    """
    job = _read_job(directory)
    return job if directory.is_dir() else None


def _manifest_id(value: object, directory: Path) -> str:
    """The manifest's id, or the directory name when there is no usable one."""
    if isinstance(value, str) and value:
        return value
    return directory.name


def _read_marker(
    path: Path,
) -> tuple[int | None, float | None, str | None] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        rc = int(data["rc"])
    except (KeyError, TypeError, ValueError):
        return None
    ended_at = _optional_float(data.get("ended_at"))
    outcome = _optional_str(data.get("outcome"))
    return rc, ended_at, outcome


def _with_marker(
    job: JobRecord, rc: int | None, ended_at: float | None, outcome: str | None
) -> JobRecord:
    values = {field.name: getattr(job, field.name) for field in fields(JobRecord)}
    values.update({"rc": rc, "ended_at": ended_at, "outcome": outcome})
    return JobRecord(**values)


def _placeholder(directory: Path, data: object, error: str) -> JobRecord:
    """A row for a manifest we could parse but not use."""
    found = data if isinstance(data, dict) else {}
    return _unreadable(
        directory,
        error,
        job_id=_manifest_id(found.get("id"), directory),
        label=str(found.get("label") or ""),
    )


def _unreadable(
    directory: Path, error: str, *, job_id: str | None = None, label: str = ""
) -> JobRecord:
    """A row that says so.

    The id falls back to the directory name, which is what a caller can still
    point at; the label is kept when the manifest gave one, so the row shows
    what the job was called even when it cannot say what state it is in.
    """
    return JobRecord(
        id=job_id or directory.name,
        label=label or directory.name,
        argv=(),
        cwd="",
        pid=0,
        pgid=0,
        started_at=_mtime(directory),
        deadline=None,
        unit=None,
        parent_session=None,
        dir=directory,
        log_path=directory / LOG_NAME,
        error=error,
    )


def _job_dirs(directory: Path) -> list[Path]:
    """The job directories of a project directory, leaving out the hidden ones."""
    try:
        return sorted(
            child
            for child in directory.iterdir()
            if not child.name.startswith(_HIDDEN) and _is_real_dir(child)
        )
    except OSError:
        return []


def _is_real_dir(path: Path) -> bool:
    """Whether `path` is a directory itself, and not a link to one.

    The registry makes directories and never links, so a link under its root
    was put there by somebody else, and what it points at is not the
    registry's to list, read or delete.
    """
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _real_file_mtime(path: Path) -> float | None:
    """When a regular file was last written; None if it is anything else."""
    try:
        found = os.lstat(path)
    except OSError:
        return None
    return found.st_mtime if stat.S_ISREG(found.st_mode) else None


def _hidden_dirs(directory: Path) -> list[Path]:
    """A job directory still being made, or being removed."""
    try:
        return [
            child
            for child in directory.iterdir()
            if child.name.startswith(_HIDDEN) and child.is_dir()
        ]
    except OSError:
        return []


def _staging_dir(directory: Path) -> Path:
    """Where a job's directory is made, before it is renamed into the registry."""
    return directory.with_name(f"{_HIDDEN}{directory.name}.new")


def _remove_job_dir(directory: Path) -> None:
    """Take a job directory out of the registry, then remove it.

    Renamed out first, under a hidden name, so a reader sees the job whole or
    not at all, and never a directory part way through losing its files: the
    manifest is the first file `rmtree` takes, and the rest would read as an
    `unreadable` job until it was done.
    """
    leaving = directory.with_name(f"{_HIDDEN}{directory.name}.{secrets.token_hex(4)}.old")
    os.rename(directory, leaving)
    shutil.rmtree(leaving, ignore_errors=True)


# Opens the name of a directory that the registry does not list.
_HIDDEN = "."


def _mkdir_private(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _touch_private(path: Path) -> None:
    with path.open("ab"):
        pass
    os.chmod(path, 0o600)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Write JSON through a temp file in the same directory, then replace.

    A reader never sees a partial manifest, and a failed write leaves the
    previous file in place rather than a truncated one.
    """
    # The random part keeps two threads of one process, both marking one job
    # persisted, from writing through one temporary file.
    temp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _optional_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _optional_int(value: object) -> int | None:
    """An int, or None for anything else: a manifest may leave this out."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _now() -> float:
    return datetime.now().timestamp()
