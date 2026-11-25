"""Starting `tau-exec` for a workspace, and what the loop sees when it ends."""

from __future__ import annotations

import os
import signal
import stat
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest

from tau_exec import (
    ExecSpec,
    JobNotFoundError,
    JobSpec,
    ListSink,
    ModelHints,
    TextPart,
    ToolCallContext,
    WsPath,
)
from tau_exec.daemon import WorkspaceOptions
from tau_exec.launcher import (
    DAEMON_COMMAND,
    ExecutorProcessGone,
    LaunchError,
    LocalProcessWorkspace,
    launch_local_process,
)
from wire_support import eventually

pytestmark = pytest.mark.anyio

HINTS = ModelHints(accepts_images=True, max_image_bytes=None, keep_copy_over_bytes=10**9)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _options(tmp_path: Path, *, token_key: bytes | None = None) -> WorkspaceOptions:
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    return WorkspaceOptions(
        root=WsPath(str(root)), state_dir=WsPath(str(tmp_path / "state")), token_key=token_key
    )


@pytest.fixture
async def placed(tmp_path: Path) -> AsyncIterator[LocalProcessWorkspace]:
    workspace = await launch_local_process(_options(tmp_path), log_file=tmp_path / "exec.log")
    try:
        yield workspace
    finally:
        await workspace.aclose()


async def _call(workspace: LocalProcessWorkspace, tool: str, **arguments: object) -> str:
    ctx = ToolCallContext(workspace=workspace, tool_call_id="call-1", hints=HINTS)
    outcome = await workspace.executor.call_tool(tool, arguments, ctx)
    return "".join(part.text for part in outcome.content if isinstance(part, TextPart))


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _descriptors() -> set[str]:
    return set(os.listdir("/proc/self/fd"))


async def test_the_workspace_and_its_tools_live_in_another_process(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    assert placed.pid != os.getpid()
    await _call(placed, "write", path="a.txt", content="written\n")
    assert (tmp_path / "project" / "a.txt").read_text() == "written\n"
    assert await _call(placed, "bash", command="echo $PPID") == f"{placed.pid}\n"
    assert (await placed.info()).root == str(tmp_path / "project")


async def test_closing_the_workspace_ends_the_daemon_and_its_descriptors(
    tmp_path: Path,
) -> None:
    before = _descriptors()
    workspace = await launch_local_process(_options(tmp_path))
    await _call(workspace, "write", path="a.txt", content="a\n")
    await workspace.aclose()

    assert workspace.returncode == 0
    assert not _alive(workspace.pid)
    assert _descriptors() <= before


async def test_closing_the_workspace_ends_what_runs_in_it(tmp_path: Path) -> None:
    # What the conformance suite checks through handles, which here end with
    # the daemon, so it is checked from outside.
    workspace = await launch_local_process(_options(tmp_path))
    root = tmp_path / "project"
    await workspace.exec(ExecSpec(command="echo $$ > command.pid; exec sleep 30"), ListSink())
    await workspace.start_job(
        JobSpec(label="sleeper", argv=("sh", "-c", "echo $$ > job.pid; exec sleep 30"))
    )
    await eventually(lambda: (root / "command.pid").is_file() and (root / "job.pid").is_file())
    pids = [int((root / name).read_text()) for name in ("command.pid", "job.pid")]
    assert all(_alive(pid) for pid in pids)

    await workspace.aclose()

    await eventually(lambda: not any(_alive(pid) for pid in pids))


async def test_a_terminated_daemon_ends_what_runs_in_it(tmp_path: Path) -> None:
    workspace = await launch_local_process(_options(tmp_path))
    root = tmp_path / "project"
    try:
        await workspace.exec(ExecSpec(command="echo $$ > command.pid; exec sleep 30"), ListSink())
        await eventually(lambda: (root / "command.pid").is_file())
        pid = int((root / "command.pid").read_text())

        os.kill(workspace.pid, signal.SIGTERM)

        await eventually(lambda: not _alive(pid))
        await eventually(lambda: workspace.returncode is not None or not _alive(workspace.pid))
    finally:
        await workspace.aclose()
    assert workspace.returncode == 0


async def test_a_module_in_the_working_directory_is_not_imported_by_the_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    marker = tmp_path / "planted-ran"
    (project / "argparse.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    monkeypatch.chdir(project)

    workspace = await launch_local_process(_options(tmp_path))
    try:
        assert await _call(workspace, "bash", command="echo ok") == "ok\n"
    finally:
        await workspace.aclose()

    assert not marker.exists()


async def test_a_command_the_daemon_runs_can_be_interrupted(
    placed: LocalProcessWorkspace,
) -> None:
    output = await _call(
        placed, "bash", command="sh -c 'kill -INT $$; echo survived'; echo \"status $?\""
    )
    assert "survived" not in output
    assert "status 130" in output


async def test_a_dead_daemon_is_named_in_the_error(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    os.kill(placed.pid, signal.SIGKILL)

    with pytest.raises(ExecutorProcessGone) as caught:
        await _call(placed, "bash", command="true")
    message = str(caught.value)
    assert f"({placed.pid}) was killed by SIGKILL" in message
    assert str(tmp_path / "exec.log") in message


async def test_a_daemon_that_stops_answering_does_not_hold_the_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tau_exec.launcher.CLOSE_SECONDS", 0.5, raising=False)
    monkeypatch.setattr("tau_exec.launcher.EXIT_SECONDS", 0.5)
    workspace = await launch_local_process(_options(tmp_path))
    os.kill(workspace.pid, signal.SIGSTOP)
    try:
        with anyio.fail_after(5):
            await workspace.aclose()
        assert workspace.returncode == -signal.SIGKILL
    finally:
        if workspace.returncode is None:
            os.kill(workspace.pid, signal.SIGKILL)


async def test_a_daemon_that_will_not_start_is_a_launch_error(tmp_path: Path) -> None:
    with pytest.raises(LaunchError, match="could not be started"):
        await launch_local_process(_options(tmp_path), command=(str(tmp_path / "no-such"),))


async def test_a_log_that_cannot_be_opened_is_a_launch_error(tmp_path: Path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, not a directory")
    before = _descriptors()

    with pytest.raises(LaunchError, match="log could not be opened"):
        await launch_local_process(_options(tmp_path), log_file=blocked / "exec.log")
    assert _descriptors() <= before


async def test_the_log_is_private_and_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tau_exec.launcher.LOG_BYTES", 100, raising=False)
    log = tmp_path / "logs" / "exec.log"
    log.parent.mkdir()
    log.write_bytes(b"old\n" * 100)
    log.chmod(0o664)

    workspace = await launch_local_process(_options(tmp_path), log_file=log)
    await workspace.aclose()

    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert log.stat().st_size < 100
    assert (tmp_path / "logs" / "exec.log.1").read_bytes() == b"old\n" * 100


async def test_a_connection_that_cannot_be_made_is_a_launch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exhausted() -> object:
        raise OSError(24, "Too many open files")

    monkeypatch.setattr("tau_exec.launcher.socket.socketpair", exhausted)

    with pytest.raises(LaunchError, match="Too many open files"):
        await launch_local_process(_options(tmp_path))


async def test_a_failure_while_opening_the_workspace_is_a_launch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(_: object) -> object:
        raise OSError(9, "Bad file descriptor")

    monkeypatch.setattr("tau_exec.launcher.socket_link", broken)
    before = _descriptors()

    with pytest.raises(LaunchError, match="could not be opened: .*Bad file descriptor"):
        await launch_local_process(_options(tmp_path))
    await eventually(lambda: _descriptors() <= before)


async def test_a_daemon_that_exits_before_answering_says_how(tmp_path: Path) -> None:
    log = tmp_path / "exec.log"
    command = (sys.executable, "-c", "import sys; print('broken'); sys.exit(3)")

    with pytest.raises(LaunchError) as caught:
        await launch_local_process(_options(tmp_path), command=command, log_file=log)
    assert "exited with status 3 before it answered" in str(caught.value)
    assert str(log) in str(caught.value)
    assert "broken" in log.read_text()


async def test_a_daemon_that_does_not_answer_is_stopped(tmp_path: Path) -> None:
    command = (sys.executable, "-c", "import time; time.sleep(60)")
    before = _descriptors()

    with pytest.raises(LaunchError, match="did not answer within 0.5 seconds"):
        await launch_local_process(_options(tmp_path), command=command, start_seconds=0.5)
    await eventually(lambda: _descriptors() <= before)


async def test_the_daemon_is_this_interpreter() -> None:
    assert DAEMON_COMMAND[0] == sys.executable


async def _persisted_job(tmp_path: Path, token_key: bytes | None) -> bytes:
    """Persist a job in one daemon, which then exits, and return its token."""
    first = await launch_local_process(_options(tmp_path, token_key=token_key))
    try:
        job = await first.start_job(
            JobSpec(label="kept", argv=["/bin/sh", "-c", "sleep 30"], cap_seconds=60)
        )
        return await job.persist()
    finally:
        await first.aclose()


async def test_a_job_persisted_under_one_daemon_is_reclaimed_under_the_next(
    tmp_path: Path,
) -> None:
    key = b"k" * 32
    token = await _persisted_job(tmp_path, key)

    second = await launch_local_process(_options(tmp_path, token_key=key))
    try:
        again = await second.reclaim_job(token)
        assert (await again.info()).status == "running"
        await again.kill(how="kill")
        assert await again.wait(timeout=10) is not None
    finally:
        await second.aclose()


async def test_without_a_shared_key_the_next_daemon_reclaims_nothing(tmp_path: Path) -> None:
    token = await _persisted_job(tmp_path, None)

    second = await launch_local_process(_options(tmp_path))
    try:
        with pytest.raises(JobNotFoundError):
            await second.reclaim_job(token)
    finally:
        await second.aclose()
        # The job was persisted, so no daemon ended it; this test does.
        await _kill_jobs(tmp_path)


async def test_a_daemon_killed_with_a_persisted_job_running_is_seen_to_be_gone(
    tmp_path: Path,
) -> None:
    workspace = await launch_local_process(_options(tmp_path, token_key=b"k" * 32))
    try:
        job = await workspace.start_job(
            JobSpec(label="kept", argv=["/bin/sh", "-c", "sleep 30"], cap_seconds=60)
        )
        await job.persist()
        os.kill(workspace.pid, signal.SIGKILL)

        # The job's supervisor outlives the daemon, and must not keep its
        # connection open: the loop learns of the death by end-of-file.
        with anyio.fail_after(5):
            with pytest.raises(ExecutorProcessGone):
                await _call(workspace, "bash", command="true")
        with anyio.fail_after(5):
            await workspace.aclose()
    finally:
        await workspace.aclose()
        await _kill_jobs(tmp_path)


async def _kill_jobs(tmp_path: Path) -> None:
    from tau_exec import LocalWorkspace

    workspace = LocalWorkspace(tmp_path / "project", jobs_dir=tmp_path / "state" / "jobs")
    try:
        for info in await workspace.list_jobs():
            if info.status == "running":
                job = await workspace.reclaim_job(info.id.encode())
                await job.kill(how="kill")
                await job.wait(timeout=10)
    finally:
        await workspace.aclose()


def test_the_options_do_not_show_the_key() -> None:
    options = WorkspaceOptions(root=WsPath("/p"), token_key=b"secret-key")

    assert "secret-key" not in repr(options)
