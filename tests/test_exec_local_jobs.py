"""Running jobs for real: the tee, the caps, the kill.

These tests spawn `/bin/sh` and check what the registry and the log say
afterwards, so they are POSIX-only: process groups, `setsid` and `killpg`
have no equivalent elsewhere, and a skip is truer than a mock. Every test
that starts a process reaps it in a `finally`, so a failure cannot leave a
`sleep` churning on the host.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tau_exec import JobSpec, LocalWorkspace
from tau_exec import local_job_store as job_store
from tau_exec import local_jobs as job_run
from tau_exec.local_job_store import JobRecord, JobStore, read_process_ticks

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="jobs need POSIX process groups and killpg"
)

# What this process runs, for a record that stands this process in for a job's.
_OWN_ARGV = Path("/proc/self/cmdline").read_bytes().decode().split("\0")[:-1] or ["python"]

# A marker unique enough that `pgrep -f` cannot match another user's sleep.
MARKER = "47.13"


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    """A registry under the test's own directory — never the real `~/.tau`."""
    return JobStore(root=tmp_path / "jobs")


@pytest.fixture
def reaper() -> Iterator[list[int]]:
    """Collect child pids and guarantee the whole group dies after a test."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        _reap_group(pid)


def _reap_group(pid: int) -> None:
    """SIGKILL a job and everyone in its group, ignoring what is already gone.

    The negative id is the process group, which is how a grandchild the job
    `exec`'d or forked dies too. Best-effort by design: a test that already
    killed the job has nothing left to reap.
    """
    if pid <= 0:
        return
    for send, target in ((os.killpg, pid), (os.kill, pid)):
        with contextlib.suppress(OSError):
            send(target, signal.SIGKILL)
    _wait_gone(pid)


def _wait_gone(pid: int, *, timeout: float = 3.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _pgrep(needle: str) -> list[str]:
    """Pids of live processes whose command line mentions `needle`."""
    done = subprocess.run(["pgrep", "-f", needle], capture_output=True, text=True)
    return [line for line in done.stdout.splitlines() if line]


def _run(result: Any) -> Any:
    """Run one coroutine to completion; the tests stay synchronous and simple."""
    return asyncio.run(result)


async def _spawned(
    store: JobStore, command: str, **kwargs: Any
) -> tuple[JobRecord, asyncio.subprocess.Process]:
    return await job_run.spawn(
        store,
        label="test",
        argv=["/bin/sh", "-c", command],
        cwd=os.getcwd(),
        **kwargs,
    )


def test_stdout_and_stderr_land_in_one_log_in_order(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> tuple[str, int]:
        job, process = await _spawned(store, "echo one; echo two; echo err 1>&2")
        reaper.append(process.pid)
        outcome = await job_run.supervise_async(process, job, store)
        return outcome, job.log_path.read_text().count("\n")

    outcome, lines = _run(scenario())
    assert outcome == "exited"

    job = store.get(next(entry.id for entry in store.recent()))
    assert job is not None
    text = job.log_path.read_text()
    # Both streams, one file, order preserved: stdout is unbuffered `/bin/sh`.
    assert text.splitlines() == ["one", "two", "err"]
    assert lines == 3

    done = json.loads((job.dir / "done.json").read_text())
    assert done["rc"] == 0
    assert done["outcome"] == "exited"
    assert job.status() == "done"
    # Exactly one marker: a second write would mean a double supervision.
    assert sorted(p.name for p in job.dir.iterdir()) == [
        "done.json",
        "job.json",
        "out.log",
    ]


def test_log_is_created_private_before_the_child_runs(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> Path:
        job, process = await _spawned(store, "echo hi")
        reaper.append(process.pid)
        # The descriptor is handed over before the exec, so the file exists
        # with its final mode while the job is still starting.
        assert job.log_path.stat().st_mode & 0o777 == 0o600
        await job_run.supervise_async(process, job, store)
        return job.log_path

    log_path = _run(scenario())
    assert log_path.read_text() == "hi\n"


def test_a_nonzero_exit_records_the_return_code(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> str:
        job, process = await _spawned(store, "exit 7")
        reaper.append(process.pid)
        return await job_run.supervise_async(process, job, store)

    assert _run(scenario()) == "exited"
    finished = store.recent()[0]
    assert finished.rc == 7
    assert finished.status() == "done"
    assert finished.outcome == "exited"


def test_a_cap_kills_the_whole_group(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> tuple[str, float]:
        job, process = await _spawned(store, f"exec sleep {MARKER}", cap=0.4)
        reaper.append(process.pid)
        started = time.time()
        outcome = await job_run.supervise_async(process, job, store, cap=0.4)
        return outcome, time.time() - started

    outcome, elapsed = _run(scenario())
    assert outcome == "timeout"
    # A cap that waits for its own grace period is not a cap.
    assert elapsed < 5.0
    assert store.recent()[0].status() == "done"
    _assert_no_marker_left()


def _assert_no_marker_left() -> None:
    """No live process may still mention the marker, given a short grace.

    A killed process takes a moment to disappear, and `pgrep` matching this
    test's own command line is excluded by the marker's digits.
    """
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if not _pgrep(MARKER):
            return
        time.sleep(0.1)
    raise AssertionError(f"processes still match {MARKER}: {_pgrep(MARKER)}")


def test_an_oversized_log_kills_the_job(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> tuple[str, int]:
        # Slow on purpose. A job that dumps 200 KB finishes inside the
        # first 250 ms poll, and a job that finished has an outcome of
        # `exited`, which is correct. One write a quarter-second, each big
        # enough to breach the cap, is still running when the cap is checked.
        job, process = await _spawned(
            store,
            "i=0; while [ $i -lt 200 ]; do head -c 16384 /dev/zero "
            "| tr '\\0' 'x'; sleep 0.2; i=$((i+1)); done",
            log_max_bytes=4096,
        )
        reaper.append(process.pid)
        outcome = await job_run.supervise_async(process, job, store, log_max_bytes=8192)
        await asyncio.sleep(0.05)
        return outcome, job.log_path.stat().st_size

    outcome, size = _run(scenario())
    assert outcome == "log_overflow"
    # The cap is enforced by polling, so the log overshoots by whatever the
    # job wrote since the last look — but stays far under 2 MB.
    assert size < 2_000_000
    assert store.recent()[0].status() == "done"


def test_kill_job_stops_a_running_job(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> tuple[bool, int, int, JobRecord]:
        # A bare `sleep 61`, with none of `MARKER`'s digits: a job whose
        # command line contained them would be reaped by the timeout test's
        # `pgrep`, and would then report itself as already dead.
        job, process = await _spawned(store, "exec sleep 61")
        reaper.append(process.pid)
        pid = process.pid
        signalled = job_run.kill_job(job)
        rc = await process.wait()
        await asyncio.sleep(0.05)
        return signalled, rc, pid, store.get(job.id)

    signalled, rc, pid, after = _run(scenario())
    assert signalled is True
    assert rc < 0
    # `done` if a supervisor had written the marker, `lost` if only the
    # process is gone — this test has no supervisor, so either is right.
    assert after.status() in ("done", "lost")
    assert after.status() != "running"
    assert _wait_gone(pid)


def test_wait_for_finish_returns_the_finished_job(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> tuple[str | None, int | None]:
        job, process = await _spawned(store, "exit 4")
        reaper.append(process.pid)
        waiter = asyncio.create_task(job_run.wait_for_finish(store, job.id, timeout=5))
        outcome = await job_run.supervise_async(process, job, store)
        finished = await waiter
        return outcome, finished.rc if finished else None

    outcome, rc = _run(scenario())
    assert outcome == "exited"
    assert rc == 4


def test_wait_for_finish_gives_up_on_a_timeout(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> tuple[JobRecord | None, float]:
        job, process = await _spawned(store, "exec sleep 62")
        reaper.append(process.pid)
        started = time.time()
        result = await job_run.wait_for_finish(store, job.id, timeout=0.2)
        elapsed = time.time() - started
        job_run.kill_job(job, how="kill")
        await process.wait()
        return result, elapsed

    result, elapsed = _run(scenario())
    assert result is None
    # Long enough to have polled once, nowhere near the job's five seconds.
    assert 0.15 <= elapsed < 2.0


# ------------------------------------------------- through `LocalWorkspace`


def test_a_spawn_adds_its_env_to_this_processes(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> str:
        job, process = await _spawned(
            store, 'printf "%s:%s" "$TAU_JOB_ADDED" "${PATH:+kept}"', env={"TAU_JOB_ADDED": "yes"}
        )
        reaper.append(process.pid)
        await job_run.supervise_async(process, job, store)
        return job.log_path.read_text(encoding="utf-8")

    assert _run(scenario()) == "yes:kept"


def test_kill_job_leaves_a_finished_job_alone(store: JobStore, reaper: list[int]) -> None:
    async def scenario() -> bool:
        job, process = await _spawned(store, "true")
        reaper.append(process.pid)
        await job_run.supervise_async(process, job, store)
        finished = store.get(job.id)
        assert finished is not None
        return job_run.kill_job(finished)

    # Its pid may be another process's by now, so nothing is signalled.
    assert _run(scenario()) is False


def test_a_job_that_cannot_start_raises_what_the_supervisor_saw(tmp_path: Path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, jobs_dir=tmp_path / "jobs")
        with pytest.raises(FileNotFoundError):
            await workspace.start_job(JobSpec(label="x", argv=["/no/such/program-47"]))
        assert await workspace.list_jobs() == []
        # A failed spawn leaves no directory behind to be read as a job.
        assert not any((tmp_path / "jobs").glob("*/*"))

    _run(scenario())


def test_a_pid_that_now_runs_something_else_is_not_signalled(
    store: JobStore, tmp_path: Path, reaper: list[int]
) -> None:
    if not Path("/proc/self/cmdline").exists():
        pytest.skip("needs /proc to tell one process from another")
    bystander = subprocess.Popen(["sleep", "62"], start_new_session=True)
    reaper.append(bystander.pid)
    # A job long over, whose pid the bystander has since been given.
    job = store.create(
        label="old",
        argv=("/bin/sh", "-c", "make"),
        cwd=str(tmp_path),
        pid=bystander.pid,
        pgid=bystander.pid,
        started_at=time.time() - 3600,
    )

    assert job.status() == "lost"
    assert job_run.kill_job(job) is False
    assert job_run.kill_job(job, how="kill") is False
    time.sleep(0.1)
    assert bystander.poll() is None


def test_a_started_job_records_when_its_process_began(
    store: JobStore, reaper: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    if read_process_ticks(os.getpid()) is None:
        pytest.skip("needs /proc to say when a process began")

    async def scenario() -> tuple[JobRecord, int | None]:
        job, process = await _spawned(store, "exec sleep 63")
        reaper.append(process.pid)
        return job, read_process_ticks(process.pid)

    job, ticks = _run(scenario())
    assert ticks is not None
    assert job.pid_ticks == ticks
    assert store.get(job.id).pid_ticks == ticks  # type: ignore[union-attr]
    # The job became `sleep`, and the wall clock went forward an hour since it
    # began: its process now reads as begun long after the job. It is still
    # the job, and can still be stopped.
    monkeypatch.setattr(job_store, "read_process_start", lambda _pid: job.started_at + 3600.0)
    assert job.status() == "running"
    assert job_run.kill_job(job, how="kill") is True


def test_jobs_started_together_do_not_wait_for_each_other(tmp_path: Path) -> None:
    async def scenario() -> list[float]:
        workspace = LocalWorkspace(tmp_path, jobs_dir=tmp_path / "jobs")

        async def start() -> float:
            began = time.monotonic()
            job = await workspace.start_job(JobSpec(label="nap", argv=["sleep", "3"]))
            took = time.monotonic() - began
            jobs.append(job)
            return took

        jobs: list[Any] = []
        try:
            return await asyncio.gather(*(start() for _ in range(4)))
        finally:
            for job in jobs:
                await job.kill()

    # Each start returns when its own supervisor has reported, and not when
    # some other job, whose supervisor was forked in between, has ended.
    took = _run(scenario())
    assert len(took) == 4
    assert max(took) < 1.0, took


def test_a_supervisor_that_never_reports_is_not_waited_for_for_good() -> None:
    readable, writable = os.pipe()
    try:
        # Half a report, and then nothing, from a writer that stays.
        os.write(writable, b"20231114-221320-abcd")
        began = time.monotonic()
        with pytest.raises(TimeoutError):
            job_run._read_report(readable, timeout=0.2)
        assert time.monotonic() - began < 2.0
    finally:
        os.close(readable)
        os.close(writable)


def test_a_supervisor_is_not_left_for_its_starter_to_reap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not Path("/proc/self/stat").exists():
        pytest.skip("needs /proc to find a process's parent")
    store = JobStore(root=tmp_path / "jobs")
    forked: list[int] = []
    fork = os.fork

    def recording_fork() -> int:
        pid = fork()
        if pid:
            forked.append(pid)
        return pid

    monkeypatch.setattr(os, "fork", recording_fork)
    record = job_run.spawn_detached(store, label="nap", argv=["sleep", "63"], cwd=tmp_path)
    try:
        stat = Path(f"/proc/{record.pid}/stat").read_text()
        supervisor = int(stat[stat.rindex(")") + 2 :].split()[1])
        assert supervisor not in (os.getpid(), 1)
        # Not this process's child, so not this process's zombie once it ends.
        with pytest.raises(ChildProcessError):
            os.waitpid(supervisor, os.WNOHANG)
    finally:
        job_run.kill_job(record, how="kill")
    # And the process in between was reaped when the job was started.
    assert len(forked) == 1 and forked[0] != supervisor
    with pytest.raises(ChildProcessError):
        os.waitpid(forked[0], os.WNOHANG)


def test_a_supervisor_and_its_job_hold_none_of_their_starters_descriptors(
    tmp_path: Path,
) -> None:
    """A port its starter listened on, a lock it took, are free once it lets go."""
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("needs /proc to list a process's descriptors")
    store = JobStore(root=tmp_path / "jobs")
    listening = socket.socket()
    listening.bind(("127.0.0.1", 0))
    listening.listen()
    held = (tmp_path / "held.lock").open("w")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ours = {os.readlink(f"/proc/self/fd/{fd}") for fd in (listening.fileno(), held.fileno())}
    record = job_run.spawn_detached(store, label="nap", argv=["sleep", "63"], cwd=tmp_path)
    try:
        stat = Path(f"/proc/{record.pid}/stat").read_text()
        supervisor = int(stat[stat.rindex(")") + 2 :].split()[1])
        links = {
            os.readlink(f"/proc/{supervisor}/fd/{fd}")
            for fd in os.listdir(f"/proc/{supervisor}/fd")
        }
        assert not links & ours
        assert sorted(os.listdir(f"/proc/{record.pid}/fd")) == ["0", "1", "2"]
        listening.close()
        held.close()
        with (tmp_path / "held.lock").open("w") as again:
            fcntl.flock(again, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        job_run.kill_job(record, how="kill")
        listening.close()
        held.close()


def test_workspaces_given_one_registry_list_each_others_jobs(tmp_path: Path) -> None:
    async def scenario() -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        first = LocalWorkspace(tmp_path / "a", jobs_dir=tmp_path / "jobs")
        second = LocalWorkspace(tmp_path / "b", jobs_dir=tmp_path / "jobs")
        job = await first.start_job(JobSpec(label="shared", argv=["/bin/sh", "-c", "echo hi"]))
        done = await job.wait(timeout=10)
        assert done is not None
        assert [info.id for info in await second.list_jobs()] == [done.id]
        assert done.cwd == str((tmp_path / "a").resolve())

    _run(scenario())


def test_the_registry_is_under_the_state_directory_unless_named(tmp_path: Path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, state_dir=tmp_path / "state")
        job = await workspace.start_job(JobSpec(label="x", argv=["/bin/sh", "-c", "true"]))
        info = await job.wait(timeout=10)
        assert info is not None
        assert (tmp_path / "state" / "jobs").is_dir()

    _run(scenario())


def test_a_job_outlives_the_wait_that_was_cancelled(tmp_path: Path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, jobs_dir=tmp_path / "jobs")
        job = await workspace.start_job(
            JobSpec(label="x", argv=["/bin/sh", "-c", f"sleep {MARKER}"], cap_seconds=30)
        )
        try:
            waiting = asyncio.ensure_future(job.wait())
            await asyncio.sleep(0.1)
            waiting.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waiting
            assert (await job.info()).status == "running"
        finally:
            await job.kill(how="kill")
            assert await job.wait(timeout=10) is not None

    _run(scenario())


def test_a_job_whose_record_is_gone_reads_unreadable(tmp_path: Path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, jobs_dir=tmp_path / "jobs")
        job = await workspace.start_job(JobSpec(label="x", argv=["/bin/sh", "-c", "echo hi"]))
        assert await job.wait(timeout=10) is not None
        shutil.rmtree(tmp_path / "jobs")
        info = await job.info()
        assert info.status == "unreadable"
        assert info.reason == "no such job"
        assert (await job.tail(max_bytes=10)).data == b""
        assert await job.kill() is False
        gone = await job.wait(timeout=1)
        assert gone is not None and gone.status == "unreadable"

    _run(scenario())


def test_a_watch_reports_a_job_whose_supervisor_died_as_lost(store: JobStore) -> None:
    async def scenario() -> list[str]:
        gone = await asyncio.create_subprocess_exec("/bin/sh", "-c", "true")
        await gone.wait()
        # A manifest that names a process which no longer exists.
        job = store.create(
            label="orphan",
            argv=("/bin/sh", "-c", "true"),
            cwd="/",
            pid=gone.pid,
            pgid=gone.pid,
            started_at=time.time(),
        )
        seen = {job.id: dataclasses.replace(store.info(job), status="running")}
        changes = job_run.job_changes(store, seen, interval=0.01, wake=asyncio.Event())
        statuses = [(await anext(changes)).status]
        store.finish(job, rc=0, outcome="exited", ended_at=time.time())
        statuses.append((await anext(changes)).status)
        await changes.aclose()
        return statuses

    # `lost` is believed on its second reading, and a marker still counts after.
    assert _run(scenario()) == ["lost", "done"]


def _recorded(store: JobStore, label: str, started_at: float, *, over: bool = True) -> JobRecord:
    """A job in the registry: one that ended at once, or this process as one running."""
    job = store.create(
        label=label,
        argv=tuple(_OWN_ARGV),
        cwd="/",
        pid=os.getpid(),
        pgid=os.getpgid(0),
        started_at=started_at,
    )
    return store.finish(job, rc=0, outcome="exited", ended_at=started_at) if over else job


def test_a_watch_follows_a_running_job_that_newer_ones_have_pushed_out_of_view(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job_run, "WATCH_LIMIT", 2)

    async def scenario() -> list[tuple[str, str]]:
        old = _recorded(store, "old", 1_700_000_000.0, over=False)
        for second in range(1, 5):
            _recorded(store, f"newer-{second}", 1_700_000_000.0 + second)
        # The first reading is of every job, so the old one is known to run.
        seen = job_run.job_statuses(store)
        assert seen[old.id].status == "running"
        changes = job_run.job_changes(store, seen, interval=0.01, wake=asyncio.Event())
        store.finish(old, rc=3, outcome="exited", ended_at=time.time())
        told = await asyncio.wait_for(anext(changes), timeout=5)
        await changes.aclose()
        return [(told.label, told.status)]

    assert _run(scenario()) == [("old", "done")]


def test_a_watch_follows_a_job_that_left_its_view_after_it_began(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job_run, "WATCH_LIMIT", 2)

    async def scenario() -> list[tuple[str, str]]:
        changes = job_run.job_changes(store, {}, interval=0.01, wake=asyncio.Event())
        first = _recorded(store, "first", 1_700_000_000.0, over=False)
        told = [await asyncio.wait_for(anext(changes), timeout=5)]
        for second in range(1, 4):
            _recorded(store, f"newer-{second}", 1_700_000_000.0 + second)
            told.append(await asyncio.wait_for(anext(changes), timeout=5))
        store.finish(first, rc=0, outcome="exited", ended_at=time.time())
        told.append(await asyncio.wait_for(anext(changes), timeout=5))
        await changes.aclose()
        return [(info.label, info.status) for info in told]

    assert _run(scenario()) == [
        ("first", "running"),
        ("newer-1", "done"),
        ("newer-2", "done"),
        ("newer-3", "done"),
        ("first", "done"),
    ]


def test_a_job_that_comes_back_into_a_watchs_view_is_not_a_new_job(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job_run, "WATCH_LIMIT", 2)

    async def scenario() -> list[str]:
        jobs = [_recorded(store, f"job-{n}", 1_700_000_000.0 + n) for n in range(4)]
        seen = job_run.job_statuses(store)
        changes = job_run.job_changes(store, seen, interval=0.01, wake=asyncio.Event())
        reading = asyncio.ensure_future(anext(changes))
        await asyncio.sleep(0.1)
        # The two newest are swept away, and the two before them are the newest.
        for job in jobs[2:]:
            job_store._remove_job_dir(job.dir)
        await asyncio.sleep(0.1)
        assert not reading.done()
        _recorded(store, "new", 1_700_000_100.0)
        told = await asyncio.wait_for(reading, timeout=5)
        await changes.aclose()
        return [told.label]

    assert _run(scenario()) == ["new"]


def test_a_watch_reports_every_job_of_a_burst(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More jobs may begin between two readings than a watch keeps in view."""
    monkeypatch.setattr(job_run, "WATCH_LIMIT", 2)

    async def scenario() -> list[str]:
        _recorded(store, "before", 1_700_000_000.0)
        seen = job_run.job_statuses(store)
        for second in range(1, 6):
            _recorded(store, f"burst-{second}", 1_700_000_000.0 + second)
        changes = job_run.job_changes(store, seen, interval=0.01, wake=asyncio.Event())
        told = [await asyncio.wait_for(anext(changes), timeout=5) for _ in range(5)]
        await changes.aclose()
        return [info.label for info in told]

    assert _run(scenario()) == [f"burst-{second}" for second in range(1, 6)]


def test_a_watch_outlives_a_reading_that_fails(
    store: JobStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    read = job_run.job_statuses
    failures = [RuntimeError("the registry is being odd"), ValueError("and again")]

    def failing_at_first(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if failures:
            raise failures.pop(0)
        return read(*args, **kwargs)

    async def scenario() -> str:
        changes = job_run.job_changes(store, {}, interval=0.01, wake=asyncio.Event())
        monkeypatch.setattr(job_run, "job_statuses", failing_at_first)
        _recorded(store, "after", 1_700_000_000.0)
        told = await asyncio.wait_for(anext(changes), timeout=5)
        await changes.aclose()
        return told.label

    with caplog.at_level("ERROR", logger="tau_exec.local_jobs"):
        assert _run(scenario()) == "after"
    assert not failures
    assert "the registry is being odd" in caplog.text
