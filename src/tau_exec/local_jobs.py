"""Running a job for `LocalWorkspace`: the tee'd spawn, the supervisor, the hold.

`tau_exec.local_job_store` owns what a job *is*: three files in a directory.
This module owns the process behind them: start a command with its output
already redirected, watch it to the end, and write the marker that says how it
ended. A job here is deliberately dumb: argv, a log, a cap.

The tee is a descriptor redirect and not a pipe. A pipe needs a live reader:
the moment the supervisor goes away the job takes `EPIPE` on its next write
and dies. With `stdout` pointed at the log the kernel appends without our
help, so the job keeps producing output whether or not anyone is watching,
and the supervisor stays alive only for its own bookkeeping.

    stdout=log  stderr=STDOUT  stdin=DEVNULL  start_new_session=True

The log is opened `"ab"`, mode `0600`, before the child is created, so there
is no window in which the child could be born holding the spawner's
descriptors. The manifest is written after the child is up, because a
manifest naming a pid that never ran is a lie the registry cannot check.

What survives the supervisor is the log, the manifest, and (if it got that
far) `done.json`. What does not survive is the cap: only a live supervisor
sends the TERM at a deadline. A job whose supervisor was killed runs on, and
its row reads `lost`, which is the truth rather than a guess.

Process groups, sessions, `os.killpg` and the fork in `spawn_detached` are
POSIX; on any other platform neither this module nor the registry works, and
`LocalWorkspace` says it runs no jobs.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import select
import shutil
import signal
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tau_exec.local_job_store import (
    MANIFEST_NAME,
    JobRecord,
    JobStore,
    new_job_id,
    read_process_ticks,
)
from tau_exec.workspace import FileChunk, Job, JobInfo, JobNotFoundError, KillHow

# Polling is a supervisor's only clock: a deadline is checked, never signalled.
POLL_SECONDS = 0.25
# Grace between the TERM at a deadline and the KILL that follows it.
TERM_GRACE_SECONDS = 30.0
#: Seconds a job that was not persisted has to end after ``term``, when its
#: workspace closes, before it is sent ``kill``.
CLOSE_GRACE_SECONDS = 2.0
# What a detached supervisor exits with when the job itself never started.
SPAWN_FAILED_RC = 1
# How long a detached supervisor has to report the job it started. It reports
# as soon as the job's process is up, which takes milliseconds.
REPORT_SECONDS = 30.0
# Statuses a job that is not over answers with.
LIVE_STATUSES = ("running", "overdue")

# How often a watch reads the registry: a finished job is reported within two
# seconds, for a directory listing nobody notices.
WATCH_SECONDS = 2.0
# How many of the newest jobs a watch reads each time to find the new ones. It
# reads the ones it knows are running besides, however old they are.
WATCH_LIMIT = 50

_LOG = logging.getLogger(__name__)


async def spawn(
    store: JobStore,
    *,
    label: str,
    argv: list[str] | tuple[str, ...],
    cwd: str | Path,
    cap: float | None = None,
    unit: str | None = None,
    env: Mapping[str, str] | None = None,
    parent_session: str | None = None,
    log_max_bytes: int = 0,
) -> tuple[JobRecord, asyncio.subprocess.Process]:
    """Start a job's command tee'd into its log, and register it.

    Returns the manifest and the live child. The log is opened before the
    child exists; the manifest is written only once the child is up. If
    `store.create` raises, the child's group is killed before the exception
    escapes — a job with no manifest is a job nobody is watching, and it must
    not run on unregistered.

    `start_new_session` makes the child a group and session leader, which is
    what lets `kill_job` signal everything the job spawned and not the
    spawner. `log_max_bytes` is accepted here so one call can carry a spawn's
    whole configuration to its supervisor; `supervise_async` is where the cap
    is enforced, because a spawn cannot know how big the log will get.

    `env` is added to this process's environment, as `ExecSpec.env` is.
    """
    del log_max_bytes
    argv = list(argv)
    # Resolved, because the store names a job's project directory from the
    # resolved path: a relative cwd here and a resolved one there would file
    # the manifest in one bucket and the job in another.
    cwd = str(Path(cwd).expanduser().resolve())
    # One timestamp decides both the manifest's `started_at` and the id its
    # directory is named after, so the log `prepare` makes and the manifest
    # `create` writes are the same job's. That ordering is the whole reason
    # there are two calls: the child's stdout is the log, and the manifest
    # wants a pid the child does not have until it is running.
    started_at = time.time()
    job_id = new_job_id(started_at)
    log_path = store.prepare(job_id, cwd)
    process: asyncio.subprocess.Process | None = None
    try:
        # The file object, not a descriptor: the spawn machinery moves a file
        # object onto the child's stdout itself, where a raw descriptor would
        # stay at whatever number it happened to have. Append mode, so a log
        # this directory already holds is never truncated.
        with log_path.open("ab") as log:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=None if env is None else {**os.environ, **env},
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        job = store.create(
            job_id=job_id,
            label=label,
            argv=tuple(argv),
            cwd=cwd,
            pid=process.pid,
            pgid=process.pid,
            started_at=started_at,
            deadline=(started_at + cap) if cap is not None else None,
            unit=unit,
            parent_session=parent_session,
            # The process is this one's child and has not been waited for, so
            # the pid cannot have been handed to another yet.
            pid_ticks=read_process_ticks(process.pid),
        )
    except BaseException:
        if process is not None:
            _kill_group(process.pid, how="kill")
        _discard_unregistered(log_path)
        raise
    return job, process


async def supervise_async(
    process: asyncio.subprocess.Process,
    job: JobRecord,
    store: JobStore,
    *,
    cap: float | None = None,
    log_max_bytes: int = 0,
) -> str:
    """Wait for a job to end, enforce its caps, write `done.json` once.

    Returns the outcome: `exited` for a normal return, `signalled` for a
    signal, `timeout` when the deadline passed, `log_overflow` when the log
    grew past `log_max_bytes`. A deadline sends `SIGTERM` to the group once
    and `SIGKILL` `TERM_GRACE_SECONDS` later, so a job that traps TERM still
    ends; an oversized log is a disk problem and is killed outright.

    The marker is written exactly once, after the wait resolves, whatever
    path through the loop the exit took. A deadline never fires for a job
    that has already exited — the outcome is what killed it, not what was
    nearly true when it did.

    Two clocks read one duration, and nothing compares them. This loop's
    deadline is monotonic and starts when supervision starts, because a
    signal must not fire early because the wall clock stepped. The manifest
    records the same duration as an absolute wall-clock instant
    (`started_at + cap`), which is what `JobRecord.status()` weighs against now to
    call a job `overdue`. Enforcement acts, the registry judges; a row may
    read `overdue` while this loop is still inside its poll interval or its
    TERM grace, and that is the honest reading of a job past its deadline and
    not yet dead.
    """
    loop = asyncio.get_running_loop()
    started = loop.time()
    deadline = started + cap if cap is not None else None
    term_sent_at: float | None = None
    overflow = False
    rc: int | None = None
    while True:
        try:
            # `TimeoutError` is `asyncio.TimeoutError` here, so a wait that
            # is merely not yet over is the only thing this catches.
            rc = await asyncio.wait_for(process.wait(), timeout=POLL_SECONDS)
            break
        except TimeoutError:
            pass
        now = loop.time()
        if overflow:
            continue
        if log_max_bytes > 0 and _log_size(job) > log_max_bytes:
            _kill_group(job.pgid, how="kill")
            overflow = True
            continue
        if deadline is not None and now >= deadline:
            if term_sent_at is None:
                _kill_group(job.pgid, how="term")
                term_sent_at = now
            elif now - term_sent_at >= TERM_GRACE_SECONDS:
                _kill_group(job.pgid, how="kill")
    outcome = _outcome(rc=rc, overflow=overflow, cap=cap, term_sent=term_sent_at)
    # `rc` is None only if the child vanished without a waitable status; -1
    # records "no return code" rather than inventing a clean one.
    store.finish(
        job,
        rc=rc if rc is not None else -1,
        outcome=outcome,
        ended_at=time.time(),
    )
    return outcome


def spawn_detached(
    store: JobStore,
    *,
    label: str,
    argv: list[str] | tuple[str, ...],
    cwd: str | Path,
    cap: float | None = None,
    unit: str | None = None,
    env: Mapping[str, str] | None = None,
    parent_session: str | None = None,
    log_max_bytes: int = 0,
) -> JobRecord:
    """Start a job whose supervisor outlives this process; return its manifest.

    Returns as soon as the supervisor reports the job's id, without waiting
    for the job. The caller's process is then free to exit while the job
    keeps running. `tau-job --detach` and the `jobs` tool's `spawn` are its
    callers.

    It does not wait for the supervisor. The supervisor is the job's parent,
    so it lives exactly as long as the job, and waiting for it would be
    waiting for the job, the one thing this function exists to avoid. Nor is
    the supervisor left as this process's child, to stay a zombie from the
    job's end until this process's own: the fork is done twice, the process in
    between exits at once and is reaped here, and the supervisor is `init`'s
    to reap from the start.

    Must be called on a thread with no event loop running on it: it forks,
    and a child forked on a loop's thread would inherit that loop as running
    in it. `main` therefore creates the loop only for the foreground path,
    never before forking, and `LocalWorkspace.start_job` calls this on a
    worker thread.

    No re-execution. A `setsid python -m ...` supervisor would re-import the
    world, re-parse the intent, and could never read the job's exit status,
    because the job would not be its child. Forking keeps the supervisor as
    the real parent — which is also why the child cannot reuse a process
    object handed down from a spawn: that object belongs to whoever waited on
    the pid. So the child `setsid`s out of the caller's terminal, then runs
    `spawn` and `supervise_async` inside a fresh `asyncio.run` of its own.
    The child is then the spawner, `process.wait()` is genuine, and the exit
    status is readable.

    The id crosses back over a pipe as one line, `<job_id>\\t<pid>\\n`. A
    supervisor whose spawn raised an `OSError` (a missing working directory, a
    program that is not there) reports that instead, and it is raised here as
    the same error. One that died some other way writes nothing, so an empty
    read is also a failure signal, and one that has said nothing within
    `REPORT_SECONDS` is a `TimeoutError`. Both ends are `O_CLOEXEC`, which keeps the
    pipe out of the job: the supervisor holds the write end while it spawns,
    and a job that inherited it would hold the pipe open to its own end.

    The read stops at the end of that line and does not wait for the pipe to
    close. And the pipe is made, the fork done and this side's write end closed
    under one lock, so that no supervisor started from another thread in
    between is born holding this pipe's write end. Either measure alone would
    keep one caller from waiting on another caller's job; the lock is also
    what makes a supervisor that wrote nothing an end-of-file here at once.
    """
    with _SPAWNING:
        # `os.pipe()` sets `O_CLOEXEC` on both ends (CPython 3.4+, POSIX only),
        # which is what keeps this pipe out of the job, unlike the job's own
        # log, which is opened without it because it must survive the exec.
        readable, writable = os.pipe()
        try:
            pid = os.fork()
        except BaseException:
            os.close(readable)
            os.close(writable)
            raise
        if pid == 0:  # pragma: no cover - runs only in the forked child
            try:
                if os.fork() != 0:
                    os._exit(0)
            except BaseException:
                os._exit(SPAWN_FAILED_RC)
            _supervise_detached(
                readable,
                writable,
                store,
                label=label,
                argv=argv,
                cwd=cwd,
                cap=cap,
                unit=unit,
                env=env,
                parent_session=parent_session,
                log_max_bytes=log_max_bytes,
            )
        os.close(writable)
    try:
        # The process in between, which has already left or is about to.
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
        report = _read_report(readable)
    finally:
        os.close(readable)
    if not report:
        raise OSError("detached supervisor reported no job")
    if report[0].startswith(_FAILED):
        raise _reported_error(report)
    job = store.get(report[0])
    if job is None:
        raise OSError(f"detached job {report[0]} is not in the registry")
    return job


def kill_job(job: JobRecord, *, how: str = "term") -> bool:
    """Signal a job's process group; report whether anything was signalled.

    `how` is `term` or `kill`. Signalling the group is the point of starting
    the job in its own session: a job that spawned a build tree dies with it.
    A group that is already gone returns False, which is what the caller
    wanted and not an error.

    A job that is not running is never signalled, and reports False.

    One more guard: a manifest that names *our own* group must never be signalled
    as a group, or the caller kills itself and everyone sharing its terminal.
    Such a job falls back to signalling the recorded pid alone.
    """
    if how not in ("term", "kill"):
        raise ValueError(f"unknown kill style: {how!r}")
    if job.status() not in LIVE_STATUSES:
        # Over already, so its pid may be somebody else's by now.
        return False
    if job.pgid > 1 and job.pgid != os.getpgrp():
        return _kill_group(job.pgid, how=how)
    return job.pid > 0 and _kill_pid(job.pid, how=how)


async def wait_for_finish(
    store: JobStore,
    job_id: str,
    *,
    timeout: float | None = None,
    poll: float = POLL_SECONDS,
) -> JobRecord | None:
    """Poll the registry until the job is over; return it, or None on a timeout.

    The registry is what is polled and never the process: the supervisor's
    `done.json` is the evidence of an exit, and a caller holding no process
    handle (a different process, a different day) gets the same answer. The
    refreshed `JobRecord` is returned so the caller does not read it a second
    time.

    A job is also over when it is `lost` or `unreadable`, since no marker will
    ever come for it. Between a job's exit and its supervisor writing the
    marker it reads `lost` for an instant, so that reading counts only when the
    next poll repeats it.
    """
    loop = asyncio.get_running_loop()
    limit = None if timeout is None else loop.time() + timeout
    was_over = False
    while True:
        job = await asyncio.to_thread(store.get, job_id)
        if job is None:
            return None
        status = job.status()
        if status == "done" and job.rc is None:
            # The marker landed after the record was read. Read it with it.
            continue
        if status == "done" or (was_over and status not in LIVE_STATUSES):
            return job
        was_over = status not in LIVE_STATUSES
        if limit is None:
            await asyncio.sleep(poll)
        else:
            remaining = limit - loop.time()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(poll, remaining))


def job_statuses(store: JobStore, seen: Mapping[str, JobInfo] | None = None) -> dict[str, JobInfo]:
    """Read what a watch compares, by id.

    With no `seen`, every job in the registry, which is a watch's first
    reading. With the jobs already seen, every job that is not among them,
    every one of them that was running, and the newest `WATCH_LIMIT`. The store
    reads every manifest to put the jobs in order, so a job is found wherever
    it is; what is left out is the state of the jobs known to be over.
    """
    known = {} if seen is None else seen
    read: dict[str, JobInfo] = {}
    for place, job in enumerate(store.recent(limit=_EVERY_JOB)):
        before = known.get(job.id)
        if seen is None or before is None or before.status in LIVE_STATUSES or place < WATCH_LIMIT:
            read[job.id] = store.info(job)
    for job_id, before in known.items():
        # A job that was running and whose directory is gone has a status too.
        if before.status in LIVE_STATUSES and job_id not in read:
            read[job_id] = store.info_of(job_id)
    return read


# More jobs than a registry holds.
_EVERY_JOB = 1 << 62


async def job_changes(
    store: JobStore,
    seen: dict[str, JobInfo],
    *,
    interval: float,
    wake: asyncio.Event,
) -> AsyncIterator[JobInfo]:
    """Yield a job each time it appears in the registry or changes status.

    `seen` is the reading to compare the first one against: every job there
    was when the watch began. The registry is a directory that other processes
    write to, so it is read on a timer; `wake` is set by whoever knows of a
    change sooner, and brings the next reading forward.

    A reading is of every job not seen before, however many began since the
    last one, of every job that was running at the last reading, so that a job
    is followed to its end however many were started after it, and of the
    newest `WATCH_LIMIT`. What has been seen is kept for as long as the watch
    runs. A job that falls out of the newest and comes back, when newer ones
    are swept away, is therefore not a new job.
    """
    seen = dict(seen)
    doubted: set[str] = set()
    while True:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(wake.wait(), timeout=interval)
        wake.clear()
        try:
            now = await asyncio.to_thread(job_statuses, store, seen)
        except Exception:
            # A registry that cannot be read just now has no news, and a watch
            # that ended here would end without a word to whoever relies on it.
            _LOG.exception("could not read the job registry at %s", store.root)
            continue
        held: set[str] = set()
        # Oldest first, so that two jobs are reported in the order they began.
        for job_id in sorted(now, key=lambda key: (now[key].started_at, key)):
            before, info = seen.get(job_id), now[job_id]
            if before is not None and before.status == info.status:
                continue
            if info.status == "lost" and job_id not in doubted:
                # A job reads `lost` between its exit and its supervisor's
                # marker. Keep the earlier reading, and believe the next one.
                held.add(job_id)
                if before is not None:
                    now[job_id] = before
                else:
                    del now[job_id]
                continue
            yield info
        doubted = held
        seen.update(now)


class LocalJob:
    """A `Job` of a `LocalWorkspace`: a registry and the id of one job in it.

    It holds nothing else, so two of them for one id are the same job, and one
    made for a job somebody else started reads that job just as well. The
    reclaim token of a job is its id: the registry is a directory, and whoever
    can read it can already find the job.

    `on_persist` is called when `persist` is, by the workspace that would
    otherwise end the job when it closes.
    """

    #: How often `end` looks whether the job's process group is gone.
    END_POLL_SECONDS = 0.05

    def __init__(
        self,
        store: JobStore,
        job_id: str,
        *,
        on_persist: Callable[[str], object] = lambda job_id: None,
    ) -> None:
        self._store = store
        self._id = job_id
        self._on_persist = on_persist
        # Set by `end` once it has sent ``term``: the group it was sent to, and
        # when that group is to be killed. Kept so that an `end` that was
        # cancelled can be asked again and finish what it began.
        self._ending: tuple[int, float] | None = None

    @property
    def id(self) -> str:
        return self._id

    async def info(self) -> JobInfo:
        return await asyncio.to_thread(self._store.info_of, self._id)

    async def tail(self, *, start: int | None = None, max_bytes: int) -> FileChunk:
        if max_bytes < 0:
            raise ValueError("max_bytes must not be negative")
        if start is not None and start < 0:
            raise ValueError("start must not be negative")
        return await asyncio.to_thread(self._tail, start, max_bytes)

    async def wait(self, *, timeout: float | None = None) -> JobInfo | None:
        finished = await wait_for_finish(self._store, self._id, timeout=timeout)
        if finished is not None:
            return await asyncio.to_thread(self._store.info, finished)
        info = await self.info()
        return None if info.status in LIVE_STATUSES else info

    async def kill(self, *, how: KillHow = "term") -> bool:
        return await asyncio.to_thread(self._kill, how)

    async def persist(self) -> bytes:
        if not await asyncio.to_thread(self._store.mark_persisted, self._id):
            # Not recorded, so the job is still the workspace's to end, and a
            # token would reclaim a job whose record says it was not persisted.
            raise JobNotFoundError(f"job {self._id!r} has no record to mark persisted")
        self._on_persist(self._id)
        return self._id.encode()

    async def end(self, *, grace: float) -> None:
        """Stop the job and all it started, unless somebody persisted it.

        ``term`` to the job's process group, and ``kill`` to the same group
        once `grace` seconds have passed and any of it is left. The group is
        what is watched and killed, and not the job's status: a job whose own
        process ends at ``term`` reads ``done`` at once, while a child of it
        that ignores the signal runs on in the group.

        Cancelled part way, it can be called again: the ``term`` is not sent a
        second time, and the grace still runs from when it was.
        """
        loop = asyncio.get_running_loop()
        if self._ending is None:
            pgid = await asyncio.to_thread(self._begin_ending)
            if pgid is None:
                return
            self._ending = (pgid, loop.time() + grace)
        pgid, deadline = self._ending
        while _group_exists(pgid) and loop.time() < deadline:
            await asyncio.sleep(self.END_POLL_SECONDS)
        # Whatever the status says by now. The pgid was the job's a grace ago,
        # when ``term`` reached it, and is not handed out again that soon.
        _kill_group(pgid, how="kill")

    def _begin_ending(self) -> int | None:
        """Send ``term``; return the group to follow up on, or None for none.

        None for a job that is gone, was persisted (by this holder or another,
        which is why the manifest is read), or is over already. None also for
        one whose manifest names this process's own group, which is signalled
        by pid alone and never as a group.
        """
        job = self._store.get(self._id)
        if job is None or job.persisted or not kill_job(job, how="term"):
            return None
        if job.pgid <= 1 or job.pgid == os.getpgrp():
            return None
        return job.pgid

    def _tail(self, start: int | None, max_bytes: int) -> FileChunk:
        job = self._store.get(self._id)
        if job is None:
            return FileChunk(data=b"", offset=0, total_size=0, eof=True)
        if start is None:
            # The last `max_bytes`: measured, then read forward from there. A
            # log that grows in between gives a little less than its tail.
            start = max(0, _log_size(job) - max_bytes)
        data, size = self._store.tail(job, start=start, max_bytes=max_bytes)
        offset = min(start, size)
        return FileChunk(data=data, offset=offset, total_size=size, eof=offset + len(data) >= size)

    def _kill(self, how: KillHow) -> bool:
        job = self._store.get(self._id)
        return job is not None and kill_job(job, how=how)


def _supervise_detached(
    readable: int, writable: int, store: JobStore, **kwargs: Any
) -> None:  # pragma: no cover - body runs only in the forked child
    """Run the detached supervisor, then leave without unwinding the parent.

    Never returns: the child exits by `os._exit`, so it cannot run the
    parent's `finally` blocks, flush its buffers twice, or keep its
    descriptors alive. The read end is closed immediately — the child has
    nothing to read — and the write end is closed by `_detached_run` as soon
    as it has written the id, so the parent is not left waiting on a writer
    that has nothing more to say. A supervisor that dies before writing holds
    no writer either, and the parent's empty read is the failure signal.

    Its own three standard descriptors go to `/dev/null` before anything else.
    A supervisor outlives the process that
    forked it, and whoever spawned one is often holding those descriptors open
    to read from — a pipe a caller captures, a socket, a pty. Left inherited,
    they keep that pipe's writer count above zero for the whole life of the
    job, so a caller waiting for end-of-file on its own child waits until the
    job ends and the detach is undone. `subprocess.run(..., capture_output=*)`
    is the ordinary case, not a hostile one.

    Every other descriptor it inherited is let go too, all but the report's
    write end: a listening socket, a file with a lock on it, the spawner's
    event loop. Held, they would keep a port bound and a lock taken until the
    job ended, after the spawner had closed them and gone.
    """
    os.close(readable)
    code = SPAWN_FAILED_RC
    try:
        _detach_std_streams(keep=writable)
        os.setsid()
        rc = asyncio.run(_detached_run(store, report_to=writable, **kwargs))
        code = rc if rc is not None else SPAWN_FAILED_RC
    except BaseException:
        code = SPAWN_FAILED_RC
    os._exit(code)


async def _detached_run(
    store: JobStore,
    *,
    report_to: int,
    cap: float | None = None,
    log_max_bytes: int = 0,
    **kwargs: Any,
) -> int:  # pragma: no cover - child-side path
    """Spawn in the child's own loop, report the id, supervise to the end.

    The caps stay in this signature rather than being dug back out of a
    bag of keyword arguments, because they are what supervision needs and a
    `.get()` would lose both the type and the default.

    The report is written and its descriptor closed before the supervising
    wait, so the pipe has no writer of ours while the job runs: the parent is
    waiting for an end-of-file, and every microsecond it waits is a
    millisecond the caller is not free.
    """
    try:
        job, process = await spawn(store, cap=cap, log_max_bytes=log_max_bytes, **kwargs)
    except OSError as error:
        _report_and_close(report_to, _failure_report(error))
        return SPAWN_FAILED_RC
    _report_and_close(report_to, f"{job.id}\t{process.pid}\n")
    outcome = await supervise_async(process, job, store, cap=cap, log_max_bytes=log_max_bytes)
    return _exit_code(outcome, process.returncode)


def _report_and_close(report_to: int, text: str) -> None:  # pragma: no cover
    """Write the report, then release the write end.

    Paired because the two are one decision: the parent is blocked on this
    pipe's end-of-file, and it reaches that only when no writer is left. A
    separate close in a `finally` is a correctness trap of its own — a second
    close of a descriptor the interpreter may have handed to another file.
    """
    os.write(report_to, text.encode())
    os.close(report_to)


def _detach_std_streams(*, keep: int) -> None:  # pragma: no cover - child-side path
    """Point the standard descriptors at `/dev/null`, and let the rest go.

    Done with `os.dup2` on an opened `/dev/null` rather than by reassigning
    `sys.stdout`, because the descriptor is what a grandchild inherits; a
    Python-level stub would leave the real one open. Any failure is ignored:
    a supervisor that cannot open `/dev/null` has lost its terminal but has a
    job to watch, and that is not a reason to kill it or the job.

    Each descriptor above the three, other than `keep`, is replaced by
    `/dev/null` rather than closed. The objects of the process this was forked
    from are still here, and one that is collected closes its descriptor by
    number. Were that number free, it could by then be one the supervisor's own
    loop had opened. The `/dev/null`s are close-on-exec, so the job gets none
    of them; nor does it get anything else of the supervisor's, since a
    subprocess is started with only its three.
    """
    try:
        null = os.open(os.devnull, os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return
    for inherited in _open_descriptors():
        if inherited > 2 and inherited not in (keep, null):
            with contextlib.suppress(OSError):
                os.dup2(null, inherited, inheritable=False)
    try:
        for standard in (0, 1, 2):
            os.dup2(null, standard)
    except OSError:  # pragma: no cover - only if /dev/null is unkind
        pass
    if null > 2:
        os.close(null)


def _open_descriptors() -> list[int]:  # pragma: no cover - child-side path
    """The descriptors this process has open, where the system lists them."""
    for listing in ("/proc/self/fd", "/dev/fd"):
        try:
            return [int(name) for name in os.listdir(listing)]
        except (OSError, ValueError):
            continue
    return []


def _outcome(
    *,
    rc: int | None,
    overflow: bool,
    cap: float | None,
    term_sent: float | None,
) -> str:
    """Name how a job ended, given what the supervisor did and the rc it saw.

    An overflow kills with SIGKILL, so the log rule wins over the rc it
    produces. A negative rc after we sent the deadline's TERM is the deadline
    taking effect; a negative rc with no TERM of ours is somebody else's
    signal, which is `signalled`.
    """
    if overflow:
        return "log_overflow"
    if term_sent is not None and rc is not None and rc < 0:
        return "timeout" if cap is not None else "signalled"
    if rc is None or rc < 0:
        return "signalled"
    return "exited"


def _exit_code(outcome: str, rc: int | None) -> int:
    """The code `tau-job` exits with, matching how the job ended."""
    if outcome == "timeout":
        return 124
    if rc is None:
        return 1
    return rc if rc >= 0 else 128 + abs(rc)


# Opens a report that carries an error in place of a job id.
_FAILED = "!"

# Held from making a report pipe until this process has closed its write end,
# so no two supervisors are forked with one pipe open between them.
_SPAWNING = threading.Lock()


def _failure_report(error: OSError) -> str:  # pragma: no cover - child-side path
    """One line: the errno, what went wrong, and the path it was about."""
    reason = _one_field(error.strerror or str(error))
    filename = "" if error.filename is None else _one_field(os.fsdecode(error.filename))
    return f"{_FAILED}{error.errno or 0}\t{reason}\t{filename}\n"


def _one_field(text: str) -> str:
    return text.replace("\n", " ").replace("\t", " ")


def _reported_error(report: list[str]) -> OSError:
    """Rebuild the error a supervisor reported, as the subclass its errno names."""
    try:
        number = int(report[0][len(_FAILED) :])
    except ValueError:
        number = 0
    reason = (report[1] if len(report) > 1 else "") or "the job could not be started"
    if number == 0:
        return OSError(reason)
    if len(report) > 2 and report[2]:
        return OSError(number, reason, report[2])
    return OSError(number, reason)


def _read_report(handle: int, *, timeout: float = REPORT_SECONDS) -> list[str]:
    """Read the supervisor's one-line report as its fields; nothing on a failure.

    Up to the first newline and no further. Reading to the end of the pipe
    would wait for every process that holds its write end, and one that is
    not this job's supervisor holds it for as long as some other job runs.

    Raises `TimeoutError` when no whole line has come within `timeout`
    seconds. The read is on a worker thread that a cancellation waits for, so
    a supervisor that hung before reporting would otherwise hold its caller
    for good.
    """
    deadline = time.monotonic() + timeout
    waiting = select.poll()
    waiting.register(handle, select.POLLIN)
    chunk = b""
    while b"\n" not in chunk:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not waiting.poll(remaining * 1000):
            raise TimeoutError(f"the detached supervisor did not report within {timeout:g}s")
        try:
            part = os.read(handle, 4096)
        except OSError:
            return []
        if not part:
            # Closed before a whole line: the supervisor died while reporting.
            return []
        chunk += part
    line = chunk.split(b"\n", 1)[0].decode(errors="replace")
    return line.split("\t") if line else []


def _discard_unregistered(log_path: Path) -> None:
    """Remove a job directory whose manifest was never written.

    A spawn that failed before `JobStore.create` leaves a directory with a log
    in it and nothing to say who it belongs to. That is not a job, and a row
    for it would outlive the attempt.
    """
    directory = log_path.parent
    if (directory / MANIFEST_NAME).exists():
        return
    shutil.rmtree(directory, ignore_errors=True)


def _log_size(job: JobRecord) -> int:
    try:
        return job.log_path.stat().st_size
    except OSError:
        return 0


def _kill_group(pgid: int, *, how: str) -> bool:
    """Signal a process group; False when there is none to signal.

    Group 0 is the caller's own and group 1 is every process the user may
    signal, so neither is ever a job's, whatever a manifest says.
    """
    if pgid <= 1:
        return False
    return _signal(os.killpg, pgid, how)


def _group_exists(pgid: int) -> bool:
    """Whether any process is left in the group, by asking to signal it."""
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        # Not ours to signal, which is still a group that is there.
        return True
    return True


def _kill_pid(pid: int, *, how: str) -> bool:
    return _signal(os.kill, pid, how)


def _signal(send: Any, target: int, how: str) -> bool:
    """Send TERM or KILL to one target; report whether it was there to take it."""
    sig = signal.SIGTERM if how == "term" else signal.SIGKILL
    try:
        send(target, sig)
    except OSError:
        # Includes ESRCH (already gone) and EPERM (not ours to kill).
        return False
    return True


if TYPE_CHECKING:
    # The type checker holds this implementation to the interface.
    _conforms: type[Job] = LocalJob
