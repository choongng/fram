"""The on-disk job store: round-trip, the five states, tail, sweep."""

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from tau_exec import local_job_store as job_store
from tau_exec.local_job_store import (
    JobRecord,
    JobStore,
    read_cmdline,
    read_process_start,
    read_process_ticks,
)

# What this process, which stands in for a job's, is running. Empty where there
# is no `/proc` to say, and then the store checks the pid alone.
_OWN_ARGV = tuple(read_cmdline(os.getpid()) or ())
needs_proc = pytest.mark.skipif(
    not _OWN_ARGV, reason="needs /proc to tell one process from another"
)


def _always_alive(_pid: int) -> bool:
    return True


def _never_alive(_pid: int) -> bool:
    return False


def _fake_cmdline(*parts: str) -> object:
    return lambda _pid: list(parts)


def _make(
    store: JobStore,
    tmp_path: Path,
    *,
    label: str = "build",
    argv: tuple[str, ...] = ("/bin/sh", "-c", "echo hi"),
    started_at: float = 1_700_000_000.0,
    **kwargs: float | int | str | None,
) -> JobRecord:
    return store.create(
        label=label,
        argv=argv,
        cwd=str(tmp_path),
        pid=os.getpid(),
        pgid=os.getpgid(0),
        started_at=started_at,
        **kwargs,
    )


def test_create_get_list_round_trip(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path, label="compile", unit="rust")

    fetched = store.get(job.id)
    assert fetched is not None
    assert fetched.id == job.id
    assert fetched.label == "compile"
    assert fetched.argv == ("/bin/sh", "-c", "echo hi")
    assert fetched.cwd == str(tmp_path)
    assert fetched.unit == "rust"
    assert fetched.log_path == job.dir / "out.log"
    assert fetched.rc is None and fetched.outcome is None

    listed = store.recent()
    assert [entry.id for entry in listed] == [job.id]
    assert store.get("no-such-id") is None


def test_ids_sort_chronologically_newest_first(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    older = _make(store, tmp_path, started_at=1_700_000_000.0)
    newer = _make(store, tmp_path, started_at=1_700_000_060.0)

    assert older.id < newer.id
    assert [entry.id for entry in store.recent()] == [newer.id, older.id]
    assert [entry.id for entry in store.recent(limit=1)] == [newer.id]


def test_created_directories_and_files_are_private(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)

    assert (job.dir / "job.json").stat().st_mode & 0o777 == 0o600
    assert (job.dir / "out.log").stat().st_mode & 0o777 == 0o600
    # The job directory and its project parent are both 0700.
    assert job.dir.stat().st_mode & 0o777 == 0o700
    assert job.dir.parent.stat().st_mode & 0o777 == 0o700


def test_manifest_is_versioned_with_the_field_names(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path, deadline=1_700_000_100.0)

    payload = json.loads((job.dir / "job.json").read_text())
    assert payload["v"] == 1
    assert payload["id"] == job.id
    assert payload["argv"] == ["/bin/sh", "-c", "echo hi"]
    assert payload["deadline"] == 1_700_000_100.0
    assert payload["parent_session"] is None


def test_status_running_for_a_live_pid(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path, argv=_OWN_ARGV)

    assert job.status(read_cmdline=_fake_cmdline(*job.argv)) == "running"
    # A real, live pid with no fake at all: this process is definitely here.
    assert job.status() == "running"


def test_status_overdue_once_past_the_deadline(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path, argv=_OWN_ARGV, deadline=1_700_000_010.0)

    assert job.status(1_700_000_005.0) == "running"
    assert job.status(1_700_000_011.0) == "overdue"


def test_status_lost_when_the_pid_is_gone(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)

    assert job.status(is_alive=_never_alive) == "lost"


def test_status_lost_when_the_pid_has_been_recycled(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)

    hijacked = job.status(
        is_alive=_always_alive,
        read_cmdline=_fake_cmdline("/usr/bin/other", "--flag"),
    )
    assert hijacked == "lost"
    # A reader with no opinion (no /proc) leaves the job running.
    assert job.status(is_alive=_always_alive, read_cmdline=lambda _pid: None) == "running"


@needs_proc
def test_a_pid_that_now_runs_something_else_is_not_the_job_without_being_told_how_to_look(
    tmp_path: Path,
) -> None:
    store = JobStore(root=tmp_path / "jobs")
    # This process's pid, under a command it is not running, from long before
    # this process began: what a recycled pid looks like.
    job = _make(store, tmp_path, argv=("/usr/bin/other", "--flag"))

    assert job.status() == "lost"
    assert store.get(job.id).status() == "lost"  # type: ignore[union-attr]


@needs_proc
def test_a_job_that_became_another_program_keeps_its_pid(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    started = read_process_start(os.getpid())
    assert started is not None
    # `sh -c 'exec make'` is recorded as the shell and runs as `make`: another
    # command line, in a process that began when the job did.
    job = _make(store, tmp_path, argv=("/usr/bin/other", "--flag"), started_at=started)

    assert job.status() == "running"


def test_a_recycled_pid_is_told_by_both_its_command_and_its_start(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    other = _fake_cmdline("/usr/bin/other")

    def status(started: float | None) -> str:
        return job.status(
            is_alive=_always_alive, read_cmdline=other, read_started=lambda _pid: started
        )

    assert status(job.started_at + 3600) == "lost"
    assert status(job.started_at + 1) == "running"
    assert status(None) == "running"


def test_a_job_that_recorded_its_start_is_told_by_that_alone(tmp_path: Path) -> None:
    """The wall clock may be set while a job runs; the tick it started at stays.

    A job that is a script runs under another command line than the one
    recorded, and after the clock has gone forward its process reads as begun
    long after the job. Neither says the pid is another's when the tick does
    not.
    """
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path, pid_ticks=4242)
    other = _fake_cmdline("/usr/bin/other")

    def status(ticks: int | None, *, cmdline: object = other) -> str:
        return job.status(
            is_alive=_always_alive,
            read_cmdline=cmdline,  # type: ignore[arg-type]
            read_started=lambda _pid: job.started_at + 3600,
            read_ticks=lambda _pid: ticks,
        )

    assert status(4242) == "running"
    # The same command at another tick is another process all the same.
    assert status(4243, cmdline=_fake_cmdline(*job.argv)) == "lost"
    # With no tick to read now, the job is judged as one that recorded none.
    assert status(None) == "lost"
    assert status(None, cmdline=_fake_cmdline(*job.argv)) == "running"


def test_the_start_of_the_process_is_kept_in_the_manifest(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path, pid_ticks=4242)
    without = _make(store, tmp_path, label="older")

    assert json.loads((job.dir / "job.json").read_text())["pid_ticks"] == 4242
    assert store.get(job.id).pid_ticks == 4242  # type: ignore[union-attr]
    assert store.get(without.id).pid_ticks is None  # type: ignore[union-attr]
    # A finished job is read with it too.
    assert store.finish(job, rc=0, outcome="exited", ended_at=1.0).pid_ticks == 4242
    # A manifest written before the field was: no opinion, and no error.
    manifest = without.dir / "job.json"
    data = json.loads(manifest.read_text())
    del data["pid_ticks"]
    manifest.write_text(json.dumps(data))
    read = store.get(without.id)
    assert read is not None and read.error is None and read.pid_ticks is None


@needs_proc
def test_a_live_process_is_the_job_whose_manifest_has_its_start(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    ticks = read_process_ticks(os.getpid())
    assert ticks is not None
    # Under another command, and from long before this process began: by the
    # command line and the clock, a recycled pid.
    mine = _make(store, tmp_path, argv=("/usr/bin/other",), pid_ticks=ticks)
    anothers = _make(store, tmp_path, argv=_OWN_ARGV, pid_ticks=ticks + 1)

    assert mine.status() == "running"
    assert anothers.status() == "lost"


def test_an_id_no_job_could_have_names_no_job(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "job.json").write_text((job.dir / "job.json").read_text())

    assert store.get(job.id) is not None
    for bad in ("..", ".", "", f"../{job.dir.parent.name}/{job.id}", str(outside), str(job.dir)):
        assert store.get(bad) is None, bad
    assert store.get(f"{job.id}/") is None
    assert store.get(job.id.upper()) is None or job.id.upper() == job.id


def test_status_done_after_finish_carries_the_rc(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)

    finished = store.finish(job, rc=3, outcome="exited", ended_at=1_700_000_002.0)

    assert finished.status() == "done"
    assert finished.rc == 3
    assert finished.outcome == "exited"
    assert finished.ended_at == 1_700_000_002.0
    # The marker wins over the pid: done.json is the only evidence of an exit.
    assert store.get(job.id).status(is_alive=_never_alive) == "done"
    assert finished.elapsed() == 2.0
    assert json.loads((job.dir / "done.json").read_text())["v"] == 1
    assert (job.dir / "done.json").stat().st_mode & 0o777 == 0o600


def test_status_unreadable_for_a_malformed_manifest(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    (job.dir / "job.json").write_text("{not json")

    broken = store.get(job.id)
    assert broken is not None
    assert broken.status() == "unreadable"
    assert "manifest" in (broken.error or "")
    # A missing manifest is unreadable too, and listing never raises.
    listed = store.recent()
    assert [entry.status() for entry in listed] == ["unreadable"]
    (job.dir / "job.json").unlink()
    assert store.get(job.id).status() == "unreadable"
    told = store.info(store.get(job.id))  # type: ignore[arg-type]
    assert told.status == "unreadable" and told.reason
    assert store.info(_make(store, tmp_path, argv=_OWN_ARGV)).reason is None


def test_list_keeps_an_unreadable_job_alongside_the_readable_ones(
    tmp_path: Path,
) -> None:
    store = JobStore(root=tmp_path / "jobs")
    good = _make(store, tmp_path, label="good", started_at=1_700_000_000.0)
    broken = _make(store, tmp_path, label="broken", started_at=1_700_000_060.0)
    # A manifest that parses but has no usable argv: the row keeps its label.
    (broken.dir / "job.json").write_text('{"v": 1, "id": 7, "label": "broken"}')

    listed = store.recent()
    assert [entry.label for entry in listed] == ["broken", "good"]
    assert listed[0].status() == "unreadable"
    assert listed[1].id == good.id


def test_tail_reads_with_a_cursor(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)

    # create() touches the log, so an empty file is size 0, not missing.
    assert store.tail(job) == (b"", 0)
    job.log_path.write_bytes(b"first\n")
    chunk, size = store.tail(job, start=0)
    assert (chunk, size) == (b"first\n", 6)

    job.log_path.write_bytes(b"first\nsecond\n")
    # The cursor the previous call implies reads only what was appended.
    chunk, size = store.tail(job, start=6)
    assert (chunk, size) == (b"second\n", 13)
    # A start past the end is empty bytes with the real size.
    assert store.tail(job, start=999) == (b"", 13)
    # max_bytes caps the read so a caller keeps a cursor across polls.
    assert store.tail(job, start=0, max_bytes=5)[0] == b"first"


def test_tail_of_a_missing_log_is_empty(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    job.log_path.unlink()

    assert store.tail(job) == (b"", 0)


def test_last_line_skips_blanks_and_truncates(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)

    assert store.last_line(job) is None
    job.log_path.write_bytes(b"\n\n  \n")
    assert store.last_line(job) is None

    job.log_path.write_bytes(b"one\ntwo\n\n")
    assert store.last_line(job) == "two"

    job.log_path.write_bytes(("x" * 200 + " tail\n").encode())
    line = store.last_line(job)
    assert line is not None
    assert len(line) == 120
    assert line.startswith("x" * 120)

    # Undecodable bytes are replaced rather than raising.
    job.log_path.write_bytes(b"\xff\xfe done\n")
    assert store.last_line(job) == "\ufffd\ufffd done"


#: A day, in the seconds `sweep` counts an age in.
DAY = 86_400.0


def test_sweep_removes_an_old_finished_job_and_keeps_a_running_one(
    tmp_path: Path,
) -> None:
    store = JobStore(root=tmp_path / "jobs")
    finished = _make(store, tmp_path, label="finished")
    running = _make(store, tmp_path, label="running", argv=_OWN_ARGV)
    store.finish(finished, rc=0, outcome="exited", ended_at=1_700_000_001.0)

    old = 1_700_000_000.0
    os.utime(finished.dir / "done.json", (old, old))
    # The running job's directory is older still, and must survive.
    os.utime(running.dir, (old - 100, old - 100))

    assert store.sweep(older_than=DAY) == 1

    assert not finished.dir.exists()
    assert running.dir.is_dir()
    assert store.get(running.id) is not None
    # Nothing left to remove, and a running job is kept whatever the age.
    assert store.sweep(older_than=DAY) == 0
    assert store.sweep(older_than=0) == 0


def test_sweep_leaves_an_unreadable_job_to_age_by_directory_mtime(
    tmp_path: Path,
) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    (job.dir / "job.json").write_text("{not json")

    # Fresh by directory mtime: left alone, and nothing raised.
    assert store.sweep(older_than=DAY) == 0
    assert job.dir.is_dir()

    old = 1_700_000_000.0
    os.utime(job.dir, (old, old))
    # Its manifest and its log count too: the newest of the three is its age.
    assert store.sweep(older_than=DAY) == 0
    for name in ("job.json", "out.log"):
        os.utime(job.dir / name, (old, old))
    assert store.sweep(older_than=DAY) == 1
    assert not job.dir.exists()


def test_a_job_is_not_listed_until_its_manifest_is_written(tmp_path: Path) -> None:
    """Between `prepare` and `create` a job has a log and no manifest yet."""
    store = JobStore(root=tmp_path / "jobs")
    job_id = "20231114-221320-abcd"
    log_path = store.prepare(job_id, tmp_path)
    with log_path.open("ab") as log:
        assert store.recent() == []
        assert store.get(job_id) is None
        job = _make(store, tmp_path, job_id=job_id)
        # The child holds the log open across the rename and writes on.
        log.write(b"after\n")

    assert [listed.id for listed in store.recent()] == [job_id]
    assert store.tail(job) == (b"after\n", 6)


def test_sweep_takes_a_job_out_of_the_registry_before_removing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader must not see a job half removed, as an unreadable one."""
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    store.finish(job, rc=0, outcome="exited", ended_at=1_700_000_001.0)
    old = 1_700_000_000.0
    os.utime(job.dir / "done.json", (old, old))
    listed_while_removing: list[list[str]] = []
    rmtree = job_store.shutil.rmtree

    def watched_rmtree(path: Path, **kwargs: Any) -> None:
        listed_while_removing.append([found.id for found in store.recent()])
        rmtree(path, **kwargs)

    monkeypatch.setattr(job_store.shutil, "rmtree", watched_rmtree)

    assert store.sweep(older_than=DAY) == 1
    assert listed_while_removing == [[]]
    assert list(job.dir.parent.iterdir()) == []


def test_a_job_that_leaves_while_it_is_read_is_not_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read part way through leaving, a finished job would look running."""
    store = JobStore(root=tmp_path / "jobs")
    staying = _make(store, tmp_path, label="staying", started_at=1_700_000_000.0)
    leaving = _make(store, tmp_path, label="leaving", started_at=1_700_000_001.0)
    read_job = job_store._read_job

    def read_then_leave(directory: Path) -> JobRecord:
        job = read_job(directory)
        if directory == leaving.dir:
            job_store._remove_job_dir(directory)
        return job

    monkeypatch.setattr(job_store, "_read_job", read_then_leave)

    assert [job.label for job in store.recent()] == ["staying"]
    assert store.get(leaving.id) is None
    assert store.get(staying.id) is not None


def _age(directory: Path, seconds: float) -> None:
    """Make a job's directory and everything in it look `seconds` old."""
    when = time.time() - seconds
    for path in (*directory.iterdir(), directory):
        os.utime(path, (when, when), follow_symlinks=False)


def test_sweep_deletes_only_directories_named_as_job_ids(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    notes = job.dir.parent / "notes"
    notes.mkdir()
    (notes / "kept.txt").write_text("not a job")
    stray = store.root / "stray.txt"
    stray.write_text("not a project")
    _age(notes, 10 * DAY)
    _age(job.dir, 10 * DAY)

    assert store.sweep(older_than=0) == 1

    assert not job.dir.exists()
    assert (notes / "kept.txt").read_text() == "not a job"
    assert stray.read_text() == "not a project"


def test_sweep_does_not_follow_a_link_where_a_project_directory_would_be(
    tmp_path: Path,
) -> None:
    store = JobStore(root=tmp_path / "jobs")
    _make(store, tmp_path)
    victim = tmp_path / "victim"
    precious = victim / "20200101-000000-abcd"
    precious.mkdir(parents=True)
    (precious / "data").write_text("precious")
    _age(precious, 10 * DAY)
    (store.root / "link").symlink_to(victim, target_is_directory=True)

    store.sweep(older_than=0)

    assert (precious / "data").read_text() == "precious"
    # Nor is what it points at listed as this registry's.
    assert store.get(precious.name) is None
    assert precious.name not in {job.id for job in store.recent()}


def test_sweep_does_not_follow_a_link_where_a_job_directory_would_be(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "data").write_text("precious")
    _age(victim, 10 * DAY)
    link = job.dir.parent / "20200101-000000-abcd"
    link.symlink_to(victim, target_is_directory=True)
    os.utime(link, (0, 0), follow_symlinks=False)

    store.sweep(older_than=0)

    assert (victim / "data").read_text() == "precious"
    assert link.is_symlink()
    assert store.get(link.name) is None


def test_sweep_does_not_follow_a_link_inside_a_job_directory(tmp_path: Path) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "data").write_text("precious")
    (job.dir / "inside").symlink_to(victim, target_is_directory=True)
    _age(job.dir, 10 * DAY)

    assert store.sweep(older_than=0) == 1

    assert not job.dir.exists()
    assert (victim / "data").read_text() == "precious"


def test_sweep_leaves_a_job_that_is_being_started_whatever_age_is_asked(
    tmp_path: Path,
) -> None:
    """Between `prepare` and `create` a job is a hidden directory and a log.

    It is not a job, so a sweep that removes it does not count it.
    """
    store = JobStore(root=tmp_path / "jobs")
    log = store.prepare("20260101-000000-abcd", tmp_path)

    assert store.sweep(older_than=0) == 0
    assert log.is_file()

    _age(log.parent, job_store.SWEEP_UNFINISHED_SECONDS - 60)
    assert store.sweep(older_than=0) == 0
    _age(log.parent, job_store.SWEEP_UNFINISHED_SECONDS + 60)
    assert store.sweep(older_than=0) == 0
    assert not log.parent.exists()


def test_sweep_leaves_a_job_that_has_exited_and_has_no_marker_yet(tmp_path: Path) -> None:
    """It reads `lost` until its supervisor writes the marker, a moment later."""
    store = JobStore(root=tmp_path / "jobs")
    job = store.create(
        label="over", argv=("true",), cwd=str(tmp_path), pid=0, pgid=0, started_at=1_700_000_000.0
    )
    assert job.status() == "lost"

    assert store.sweep(older_than=0) == 0
    assert job.dir.is_dir()

    # A log written to lately keeps it, however long ago it started.
    _age(job.dir, 10 * DAY)
    os.utime(job.dir / "out.log")
    assert store.sweep(older_than=0) == 0
    _age(job.dir, job_store.SWEEP_UNFINISHED_SECONDS + 60)
    assert store.sweep(older_than=0) == 1


@pytest.mark.parametrize("bad", ["", "[]", "null", "{}"])
def test_malformed_manifests_are_rows_not_errors(tmp_path: Path, bad: str) -> None:
    store = JobStore(root=tmp_path / "jobs")
    job = _make(store, tmp_path)
    (job.dir / "job.json").write_text(bad)

    listed = store.recent()
    assert len(listed) == 1
    assert listed[0].status() == "unreadable"
