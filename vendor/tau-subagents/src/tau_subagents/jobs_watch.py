"""What changed among the jobs: tell subscribers of a start and of a finish.

The workspace can say what every job is right now (`list_jobs`), and reports
each job that appears or changes status (`watch_jobs`). How it learns of a
change is its own business: a local workspace reads a directory on a timer.
This module turns those reports into the two things anyone can act on: a job
that appeared, and a job that finished. The notification path subscribes, so
nothing else in the extension watches, and no subscriber has to keep its own
copy of the world.

The workspace holds the truth. The watcher holds only what it was last told,
so restarting it costs nothing, and two watchers would disagree only about
what they had already announced.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable

from tau_exec import JobInfo, Process, Workspace

#: Statuses a live job answers with. Anything else is over: it finished,
#: went missing, or its manifest stopped making sense.
LIVE_STATUSES = ("running", "overdue")

#: How many jobs the watcher remembers. Past this the oldest that are over are
#: forgotten, so a session that runs for a week does not hold every job it saw.
REMEMBERED_JOBS = 200

#: The limit that asks a workspace for every job it has. A watcher seeds from
#: all of them: a job that was running before fifty newer ones began is still
#: one whose end is news.
EVERY_JOB = 1 << 30

_LOG = logging.getLogger(__name__)

Unsubscribe = Callable[[], None]
JobsCallback = Callable[[list[JobInfo], list[JobInfo]], None]


class JobWatcher:
    """Watches a workspace for jobs that appeared or finished.

    `start` seeds and reports nothing: a session that opens on four running
    jobs gets four rows and no notices, because it never saw them start. Only
    a change reported after the watch began is passed on, which is also why
    two watchers cannot double-announce a transition between them.

    A job is started when the watcher had not heard of it, and finished when
    it stops answering `running` or `overdue`: `done`, `lost` and `unreadable`
    are all worth telling someone about. A job first heard of when it is
    already over is both at once: it began and ended between two looks of the
    workspace, or it was running before the watcher could know of it, and
    either way nobody has been told that it ended.
    """

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace
        self._callbacks: list[JobsCallback] = []
        self._jobs: dict[str, JobInfo] = {}
        self._watch: Process | None = None
        # Reports that arrived while `start` was still listing the jobs.
        self._early: list[JobInfo] | None = None
        #: Why the workspace ended the watch, when it ended it with an error.
        self.error: str | None = None

    def subscribe(self, cb: JobsCallback) -> Unsubscribe:
        """Register `cb(started, finished)`; return its unsubscribe.

        The callback runs on the event loop, so it must not block. One that
        raises is skipped and the rest of the fan-out goes on as if it had
        returned.
        """
        self._callbacks.append(cb)

        def unsubscribe() -> None:
            with contextlib.suppress(ValueError):
                self._callbacks.remove(cb)

        return unsubscribe

    async def start(self) -> None:
        """Watch, then seed from the jobs there are; a no-op when watching.

        Watched first, seeded second. Seeded first, a job that ended between
        the listing and the watch would be in the listing as running and in
        no report, and would be shown running for good. A report that comes
        while the jobs are being listed is kept and read against the listing:
        of a job the listing has, it is news only when it says the job is
        over, and of any other job it is a start.

        Raises what the workspace raises when it runs no jobs.
        """
        if self._watch is not None or self._early is not None:
            return
        self.error = None
        self._early = []
        watch: Process | None = None
        try:
            watch = await self._workspace.watch_jobs(_Reports(self))
            listed = await self._workspace.list_jobs(limit=EVERY_JOB)
        except BaseException:
            self._early = None
            if watch is not None:
                with contextlib.suppress(Exception):
                    await watch.kill()
            raise
        early, self._early = self._early, None
        if self.error is not None:
            # The workspace ended the watch while the jobs were being listed.
            return
        self._jobs = {info.id: info for info in listed}
        listed_then = set(self._jobs)
        self._forget_the_oldest()
        self._watch = watch
        for info in early:
            if info.id not in listed_then:
                self.report(info)
                continue
            # The listing was made after this job changed, or just before:
            # it cannot say which. A job that is over is told as one that
            # ended, since nobody is told of it otherwise.
            listed_then.discard(info.id)
            self._jobs[info.id] = info
            if info.status not in LIVE_STATUSES:
                self._dispatch([], [info])

    async def stop(self) -> None:
        """Stop watching. Nothing is reported once this has been called."""
        watch, self._watch = self._watch, None
        if watch is not None:
            await watch.kill()

    @property
    def watching(self) -> bool:
        return self._watch is not None

    def snapshot(self) -> list[JobInfo]:
        """The jobs as last reported, newest first; empty before `start`."""
        return sorted(
            self._jobs.values(),
            key=lambda info: (info.started_at, info.id),
            reverse=True,
        )

    def report(self, info: JobInfo) -> None:
        """Take one report from the workspace and pass on what it changed."""
        if self._early is not None:
            self._early.append(info)
            return
        if self._watch is None:
            # Stopped, with a report still on its way: nobody is to be told.
            return
        before = self._jobs.get(info.id)
        self._jobs[info.id] = info
        self._forget_the_oldest()
        if before is None:
            over = info.status not in LIVE_STATUSES
            self._dispatch([info], [info] if over else [])
        elif before.status in LIVE_STATUSES and info.status not in LIVE_STATUSES:
            self._dispatch([], [info])

    def ended(self, error: str | None) -> None:
        """Take the workspace's word that the watch is over.

        With an error, the workspace gave up, and nothing more will be
        reported until `start` is called again. That is said where a person
        looking for the missing notices will find it.
        """
        if error is None:
            return
        self.error = error
        self._watch = None
        _LOG.warning("the watch of the workspace's jobs ended: %s", error)

    def _dispatch(self, started: list[JobInfo], finished: list[JobInfo]) -> None:
        """Hand one change to every subscriber; a broken one is skipped."""
        for callback in tuple(self._callbacks):
            try:
                callback(started, finished)
            except Exception:  # noqa: BLE001 - one cannot stop the rest
                continue

    def _forget_the_oldest(self) -> None:
        excess = len(self._jobs) - REMEMBERED_JOBS
        if excess <= 0:
            return
        over = sorted(
            (info for info in self._jobs.values() if info.status not in LIVE_STATUSES),
            key=lambda info: (info.started_at, info.id),
        )
        for info in over[:excess]:
            del self._jobs[info.id]


class _Reports:
    """The sink a workspace feeds: each `JobInfo` goes to the watcher."""

    def __init__(self, watcher: JobWatcher) -> None:
        self._watcher = watcher

    async def put(self, item: JobInfo) -> None:
        self._watcher.report(item)

    async def end(self, error: str | None = None) -> None:
        # With no error, the watch was stopped or its workspace closed, and
        # there is nobody left to tell.
        self._watcher.ended(error)
