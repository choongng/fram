"""The `tau-job` command line, run for real.

These tests spawn `/bin/sh` and check what the registry and the log say
afterwards, so they are POSIX-only. What a job does once it is started is
tested with the local workspace, in `tests/test_exec_local_jobs.py` of the
main suite.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from tau_subagents import job_run
from tau_subagents.jobs import JobStore

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="jobs need POSIX process groups and killpg"
)


def test_cli_supervises_and_borrows_the_jobs_return_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TAU_JOBS_DIR", str(tmp_path / "cli-jobs"))
    assert job_run.main(["--label", "x", "--", "/bin/sh", "-c", "exit 3"]) == 3

    listed = JobStore(root=tmp_path / "cli-jobs").list()
    assert [entry.label for entry in listed] == ["x"]
    assert listed[0].rc == 3
    assert listed[0].status() == "done"


def test_cli_detaches_and_the_job_finishes_anyway(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "detach-jobs"
    monkeypatch.setenv("TAU_JOBS_DIR", str(root))
    started = time.time()
    assert (
        job_run.main(["--detach", "--", "/bin/sh", "-c", "sleep 4; echo bye"])
        == 0
    )
    # Returning before the job ends is the whole point of `--detach`, and the
    # job has to outlive the call by enough that a supervisor still holding
    # the report pipe, or a caller still waiting on the supervisor, would
    # show up here rather than pass on a fast machine.
    assert time.time() - started < 1.0

    registry = JobStore(root=root)
    deadline = time.time() + 10.0
    while time.time() < deadline:
        jobs = registry.list()
        if jobs and jobs[0].status() == "done":
            break
        time.sleep(0.1)
    finished = registry.list()[0]
    assert finished.status() == "done"
    assert finished.log_path.read_text() == "bye\n"


def test_cli_usage_errors_exit_two(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TAU_JOBS_DIR", str(tmp_path / "usage"))
    # No separator, an empty command, and two kinds of bad cap.
    assert job_run.main(["--label", "x", "/bin/true"]) == 2
    assert job_run.main(["--"]) == 2
    assert job_run.main(["--cap", "not-a-number", "--", "/bin/true"]) == 2
    assert job_run.main(["--cap", "0", "--", "/bin/true"]) == 2
    assert job_run.main(["--env", "NOEQUALS", "--", "/bin/true"]) == 2
    assert job_run.main(["--bogus", "--", "/bin/true"]) == 2
    assert JobStore(root=tmp_path / "usage").list() == []


def test_cli_prints_the_id_and_log_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "print-jobs"
    monkeypatch.setenv("TAU_JOBS_DIR", str(root))
    assert job_run.main(["--", "/bin/sh", "-c", "echo printed"]) == 0
    out = capsys.readouterr().out.strip().split("\t")
    assert len(out) == 2
    assert Path(out[1]).read_text() == "printed\n"
    # The default label is the command's basename and its first argument.
    assert JobStore(root=root).list()[0].label == "sh -c"
