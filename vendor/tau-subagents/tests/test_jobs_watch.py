"""The watcher's transitions: seed once, report once, survive a bad callback.

The workspace is a fake, so a job starts and ends when the test says so and
nothing here waits on a clock. What the workspace reports reaches the watcher
through a task of the workspace's, which is why a test waits for the report.
"""

from __future__ import annotations

import asyncio

import pytest
from tau_exec import JobInfo, JobSpec
from tau_exec.testing import FakeJob, FakeWorkspace

from tau_subagents.jobs_watch import REMEMBERED_JOBS, JobWatcher, _Reports

pytestmark = pytest.mark.anyio

SERVE = ("serve",)
QUICK = ("true",)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def workspace() -> FakeWorkspace:
    made = FakeWorkspace()
    made.script(SERVE, output="up\n", hangs=True)
    made.script(QUICK)
    return made


async def _wait_for(condition, *, tries: int = 500) -> None:  # noqa: ANN001
    for _ in range(tries):
        if condition():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition never became true")


async def _settle() -> None:
    """Let a report that is on its way arrive, or show that none is."""
    for _ in range(20):
        await asyncio.sleep(0)


async def _serve(workspace: FakeWorkspace, label: str = "server") -> FakeJob:
    await workspace.start_job(JobSpec(label=label, argv=SERVE))
    return workspace.jobs[-1]


class _Recorder:
    """Collects every `(started, finished)` the watcher reports."""

    def __init__(self) -> None:
        self.events: list[tuple[list[str], list[str]]] = []

    def __call__(self, started: list[JobInfo], finished: list[JobInfo]) -> None:
        self.events.append(
            ([info.id for info in started], [info.id for info in finished])
        )

    @property
    def count(self) -> int:
        return len(self.events)


async def _watching(workspace: FakeWorkspace) -> tuple[JobWatcher, _Recorder]:
    watcher = JobWatcher(workspace)
    recorder = _Recorder()
    watcher.subscribe(recorder)
    await watcher.start()
    return watcher, recorder


async def test_start_seeds_without_notices(workspace: FakeWorkspace) -> None:
    existing = [await _serve(workspace, f"j{i}") for i in range(4)]

    watcher, recorder = await _watching(workspace)
    await _settle()

    # A session that opens on four running jobs has four rows and no news.
    assert recorder.count == 0
    assert [info.id for info in watcher.snapshot()] == [
        job.id for job in reversed(existing)
    ]
    await watcher.stop()


async def test_a_job_appearing_is_reported_once(workspace: FakeWorkspace) -> None:
    watcher, recorder = await _watching(workspace)
    assert watcher.snapshot() == []

    job = await _serve(workspace)
    await _wait_for(lambda: recorder.events)
    await _settle()

    # An empty start still seeded: a job that shows up next is news, once.
    assert recorder.events == [([job.id], [])]
    await watcher.stop()


async def test_running_to_done_is_reported_as_finished_once(
    workspace: FakeWorkspace,
) -> None:
    watcher, recorder = await _watching(workspace)
    job = await _serve(workspace)
    await _wait_for(lambda: recorder.count == 1)
    finished: list[JobInfo] = []
    watcher.subscribe(lambda _started, over: finished.extend(over))

    job.finish(3)
    await _wait_for(lambda: recorder.count == 2)
    await _settle()

    assert recorder.events == [([job.id], []), ([], [job.id])]
    # The job handed over is the report itself, not the earlier running one.
    assert (finished[0].status, finished[0].exit_code) == ("done", 3)
    assert watcher.snapshot()[0].status == "done"
    await watcher.stop()


async def test_a_job_seeded_as_running_is_news_when_it_ends(
    workspace: FakeWorkspace,
) -> None:
    existing = await _serve(workspace)
    watcher, recorder = await _watching(workspace)

    existing.finish()
    await _wait_for(lambda: recorder.events)

    assert recorder.events == [([], [existing.id])]
    await watcher.stop()


async def test_a_job_first_heard_of_when_over_began_and_ended(
    workspace: FakeWorkspace,
) -> None:
    watcher, recorder = await _watching(workspace)
    await workspace.start_job(JobSpec(label="quick", argv=QUICK))
    await _settle()
    (job,) = workspace.jobs
    done = await job.info()
    # A workspace may report such a job once, already over.
    other = JobWatcher(workspace)
    seen = _Recorder()
    other.subscribe(seen)
    await other.start()
    other._jobs.clear()  # noqa: SLF001 - as if it had not been there to seed
    other.report(done)

    assert seen.events == [([job.id], [job.id])]
    # Heard of running and then over, it is told twice.
    assert recorder.events == [([job.id], []), ([], [job.id])]
    await watcher.stop()
    await other.stop()


async def test_an_old_running_job_is_news_when_it_ends_after_many_newer(
    workspace: FakeWorkspace,
) -> None:
    """A workspace lists its fifty newest jobs unless asked for more.

    A job that has been running since before fifty others began is not among
    them, and its end is still to be told.
    """
    old = await _serve(workspace, "old")
    for number in range(51):
        await workspace.start_job(JobSpec(label=f"quick-{number}", argv=QUICK))
    watcher, recorder = await _watching(workspace)

    assert old.id in [info.id for info in watcher.snapshot()]
    old.finish(0)
    await _wait_for(lambda: recorder.count == 1)

    assert recorder.events == [([], [old.id])]
    await watcher.stop()


async def test_a_job_the_watcher_no_longer_remembers_is_told_when_it_ends(
    workspace: FakeWorkspace,
) -> None:
    job = await _serve(workspace)
    watcher, recorder = await _watching(workspace)
    watcher._jobs.clear()  # noqa: SLF001 - as if it had never been listed

    job.finish(2)
    await _wait_for(lambda: recorder.count == 1)

    assert recorder.events == [([job.id], [job.id])]
    await watcher.stop()


async def test_a_broken_callback_does_not_stop_the_others(
    workspace: FakeWorkspace,
) -> None:
    watcher = JobWatcher(workspace)
    first = _Recorder()
    second = _Recorder()
    calls: list[str] = []

    def explode(started: list[JobInfo], finished: list[JobInfo]) -> None:
        del started, finished
        calls.append("explode")
        raise RuntimeError("subscriber is broken")

    watcher.subscribe(first)
    watcher.subscribe(explode)
    watcher.subscribe(second)
    await watcher.start()

    job = await _serve(workspace)
    await _wait_for(lambda: second.count == 1)
    job.finish()
    await _wait_for(lambda: second.count == 2)

    # The watch went on after the callback raised.
    assert first.count == 2
    assert calls == ["explode", "explode"]
    await watcher.stop()


async def test_a_watcher_that_was_never_started_stops_quietly(
    workspace: FakeWorkspace,
) -> None:
    watcher = JobWatcher(workspace)
    assert watcher.snapshot() == []
    assert watcher.watching is False
    await watcher.stop()


async def test_start_twice_watches_once(workspace: FakeWorkspace) -> None:
    watcher, recorder = await _watching(workspace)
    await watcher.start()

    await _serve(workspace)
    await _wait_for(lambda: recorder.events)
    await _settle()

    assert recorder.count == 1
    await watcher.stop()


async def test_stop_leaves_nothing_reported(workspace: FakeWorkspace) -> None:
    watcher, recorder = await _watching(workspace)
    job = await _serve(workspace)
    await _wait_for(lambda: recorder.count == 1)

    await watcher.stop()
    await watcher.stop()

    # Stopped means stopped: a change now goes unreported, and the workspace
    # has no watch left to feed.
    job.finish()
    await _serve(workspace, "second")
    await _settle()
    assert recorder.count == 1
    assert workspace._job_watches == set()  # noqa: SLF001


async def test_closing_the_workspace_ends_the_watch(workspace: FakeWorkspace) -> None:
    watcher, recorder = await _watching(workspace)

    await workspace.aclose()
    await watcher.stop()

    assert recorder.count == 0


async def test_unsubscribe_stops_only_that_callback(workspace: FakeWorkspace) -> None:
    watcher = JobWatcher(workspace)
    kept = _Recorder()
    dropped = _Recorder()
    watcher.subscribe(kept)
    unsubscribe = watcher.subscribe(dropped)
    await watcher.start()

    await _serve(workspace)
    await _wait_for(lambda: kept.count == 1)
    assert dropped.count == 1

    unsubscribe()
    unsubscribe()  # idempotent: removing nothing twice is still fine

    await _serve(workspace, "second")
    await _wait_for(lambda: kept.count == 2)
    assert dropped.count == 1
    await watcher.stop()


async def test_snapshot_is_a_copy_of_what_was_last_reported(
    workspace: FakeWorkspace,
) -> None:
    job = await _serve(workspace)
    watcher, _recorder = await _watching(workspace)

    snapshot = watcher.snapshot()
    snapshot.clear()

    assert [info.id for info in watcher.snapshot()] == [job.id]
    await watcher.stop()


async def test_the_oldest_finished_jobs_are_forgotten(
    workspace: FakeWorkspace,
) -> None:
    watcher, recorder = await _watching(workspace)
    running = await _serve(workspace)
    for _ in range(REMEMBERED_JOBS + 5):
        await workspace.start_job(JobSpec(label="quick", argv=QUICK))
    await _wait_for(lambda: recorder.count >= 2 * (REMEMBERED_JOBS + 5) + 1)

    remembered = watcher.snapshot()
    assert len(remembered) == REMEMBERED_JOBS
    # A job still running is kept however old it is.
    assert running.id in {info.id for info in remembered}
    await watcher.stop()


class _SlowToList(FakeWorkspace):
    """A workspace in which something happens while the jobs are listed."""

    def __init__(self) -> None:
        super().__init__()
        self.meanwhile = None
        self.stale = False

    async def list_jobs(self, *, limit: int = 50):  # noqa: ANN201
        before = await super().list_jobs(limit=limit)
        if self.meanwhile is not None:
            await self.meanwhile()
            await _settle()
        return before if self.stale else await super().list_jobs(limit=limit)


@pytest.mark.parametrize("stale", [True, False])
async def test_a_job_that_ends_while_the_watcher_starts_is_reported(
    stale: bool,
) -> None:
    workspace = _SlowToList()
    workspace.script(SERVE, output="up\n", hangs=True)
    existing = await _serve(workspace)
    workspace.stale = stale

    async def end_it() -> None:
        existing.finish(2)

    workspace.meanwhile = end_it
    watcher, recorder = await _watching(workspace)
    await _settle()

    # Whether the listing was made before the job ended or after, the job is
    # told as ended, once, and is not left showing as running.
    assert recorder.events == [([], [existing.id])]
    assert watcher.snapshot()[0].status == "done"
    await watcher.stop()


async def test_a_job_that_starts_while_the_watcher_starts_is_reported_once() -> None:
    workspace = _SlowToList()
    workspace.script(SERVE, output="up\n", hangs=True)
    workspace.stale = True

    async def start_one() -> None:
        await _serve(workspace)

    workspace.meanwhile = start_one
    watcher, recorder = await _watching(workspace)
    await _settle()
    job = workspace.jobs[-1]
    assert recorder.events == [([job.id], [])]

    job.finish()
    await _wait_for(lambda: recorder.count == 2)
    assert recorder.events == [([job.id], []), ([], [job.id])]
    await watcher.stop()


async def test_a_listing_that_fails_leaves_no_watch_behind(
    workspace: FakeWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*, limit: int = 50):  # noqa: ANN202
        raise OSError("the registry is away")

    monkeypatch.setattr(workspace, "list_jobs", refuse)
    watcher = JobWatcher(workspace)

    with pytest.raises(OSError, match="away"):
        await watcher.start()

    assert not watcher.watching
    assert workspace._job_watches == set()  # noqa: SLF001


async def test_a_watch_the_workspace_gave_up_on_says_so(
    workspace: FakeWorkspace, caplog: pytest.LogCaptureFixture
) -> None:
    watcher, recorder = await _watching(workspace)

    with caplog.at_level("WARNING", logger="tau_subagents.jobs_watch"):
        # What the workspace calls on the sink it was given.
        await _Reports(watcher).end("the registry went away")

    assert watcher.error == "the registry went away"
    assert not watcher.watching
    assert "the registry went away" in caplog.text
    # An ordinary end, of a watch that was stopped, is not an error.
    await _Reports(watcher).end()
    assert watcher.error == "the registry went away"
    assert recorder.count == 0
