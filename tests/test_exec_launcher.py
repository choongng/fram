"""Starting `tau-exec` for a workspace, and what the loop sees when it ends."""

from __future__ import annotations

import asyncio
import contextlib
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
from tau_exec.extension_host import ExtensionRequest, ShippedFile
from tau_exec.launcher import (
    DAEMON_COMMAND,
    ExecutorProcessGone,
    LaunchError,
    LocalProcessWorkspace,
    WorkspaceRestart,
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
    assert (
        await _call(placed, "bash", description="Testing", command="echo $PPID")
        == f"{placed.pid}\n"
    )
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
        assert await _call(workspace, "bash", description="Testing", command="echo ok") == "ok\n"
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


async def _kill_under_a_call(workspace: LocalProcessWorkspace, root: Path) -> tuple[int, str]:
    """Kill the daemon while a `bash` call is in it; return its PID and the call's error.

    The call is the one in flight when it dies, so it must fail.
    """
    started = root / "started"
    started.unlink(missing_ok=True)
    killed: list[int] = []

    async def kill_when_started() -> None:
        await eventually(lambda: started.is_file() and started.read_text().strip() != "")
        # Read now: the call may have started a new daemon in place of a dead one.
        killed.append(workspace.pid)
        os.kill(workspace.pid, signal.SIGKILL)

    async with anyio.create_task_group() as group:
        group.start_soon(kill_when_started)
        with pytest.raises(ExecutorProcessGone) as caught:
            await _call(
                workspace, "bash", description="Testing", command="echo $$ > started; exec sleep 30"
            )
    with contextlib.suppress(ProcessLookupError):
        os.kill(int(started.read_text()), signal.SIGKILL)
    [pid] = killed
    caught.match(rf"\({pid}\) was killed by SIGKILL")
    return pid, str(caught.value)


async def test_a_call_in_flight_when_the_daemon_dies_names_it(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    _, message = await _kill_under_a_call(placed, tmp_path / "project")
    assert str(tmp_path / "exec.log") in message
    assert "the next call starts a new one" in message


async def test_the_next_call_runs_in_a_new_daemon(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    dead, _ = await _kill_under_a_call(placed, tmp_path / "project")

    assert (
        await _call(placed, "bash", description="Testing", command="echo $PPID")
        == f"{placed.pid}\n"
    )
    assert placed.pid != dead
    assert placed.restarts == 1
    # The workspace's own calls reach the new daemon too.
    assert (await placed.info()).root == str(tmp_path / "project")


async def test_a_daemon_dead_between_calls_is_replaced_before_the_next(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    dead = placed.pid
    os.kill(dead, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)

    assert await _call(placed, "bash", description="Testing", command="echo ok") == "ok\n"
    assert placed.pid != dead


async def test_each_restart_is_told_to_the_restart_listeners(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    heard: list[WorkspaceRestart] = []
    stop = placed.add_restart_listener(heard.append)
    log = tmp_path / "exec.log"

    first, _ = await _kill_under_a_call(placed, tmp_path / "project")
    assert heard == []
    # This call starts the second daemon, and is killed in it.
    second, _ = await _kill_under_a_call(placed, tmp_path / "project")
    assert await _call(placed, "bash", description="Testing", command="echo ok") == "ok\n"

    assert heard == [
        WorkspaceRestart(
            ended=f"the executor process ({first}) was killed by SIGKILL; its log is {log}",
            pid=second,
            restarts=1,
            reload_problems=(),
        ),
        WorkspaceRestart(
            ended=f"the executor process ({second}) was killed by SIGKILL; its log is {log}",
            pid=placed.pid,
            restarts=2,
            reload_problems=(),
        ),
    ]
    stop()
    os.kill(placed.pid, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)
    assert await _call(placed, "bash", description="Testing", command="echo ok") == "ok\n"
    assert len(heard) == 2


def _refusing(flag: Path) -> str:
    """An extension's source whose `setup_executor` fails once `flag` exists."""
    return (
        f"import os\n\ndef setup_executor(api):\n    if os.path.exists({str(flag)!r}):\n"
        "        raise RuntimeError('refused')\n"
    )


def _held(flag: Path, started: Path, go: Path) -> str:
    """One whose `setup_executor`, once `flag` exists, writes its PID to `started`
    and waits for `go`."""
    return (
        "import os, time\n\ndef setup_executor(api):\n"
        f"    if os.path.exists({str(flag)!r}):\n"
        f"        with open({str(started)!r}, 'w') as handle:\n"
        "            handle.write(str(os.getpid()))\n"
        f"        while not os.path.exists({str(go)!r}):\n"
        "            time.sleep(0.02)\n"
    )


def _request(name: str, source: str) -> ExtensionRequest:
    return ExtensionRequest(
        name=name,
        source_id=name,
        files=(ShippedFile(f"{name}.py", source.encode()),),
        entry=f"{name}.py",
    )


async def test_a_restart_says_what_did_not_load_again(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    flag = tmp_path / "refuse"
    project = tmp_path / "project" / "extensions"
    (project / "packaged").mkdir(parents=True)
    (project / "refusing.py").write_text(_refusing(flag))
    manifest = project / "packaged" / "pyproject.toml"
    manifest.write_text("")
    (project / "packaged" / "extension.py").write_text("def setup_executor(api):\n    pass\n")
    extensions = await placed.open_extensions()
    assert (await extensions.load(_request("flaky", _refusing(flag)))).failed is None
    assert (await extensions.load_project(str(project))).problems == ()
    heard: list[WorkspaceRestart] = []
    placed.add_restart_listener(heard.append)
    flag.touch()
    manifest.write_text("[not toml")

    os.kill(placed.pid, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)
    await placed.info()

    [restart] = heard
    flaky, unparsed, refusing = restart.reload_problems
    assert flaky == "flaky did not load: RuntimeError('refused')"
    assert unparsed.startswith(f"{manifest}: could not parse pyproject.toml: ")
    assert refusing == "refusing did not load: RuntimeError('refused')"
    await extensions.aclose()


async def test_a_reload_cut_short_by_a_cancel_is_still_told(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    flag, started, go = tmp_path / "refuse", tmp_path / "started", tmp_path / "go"
    extensions = await placed.open_extensions()
    for request in (_request("flaky", _refusing(flag)), _request("held", _held(flag, started, go))):
        assert (await extensions.load(request)).failed is None
    heard: list[WorkspaceRestart] = []
    placed.add_restart_listener(heard.append)
    flag.touch()
    dead = placed.pid
    os.kill(dead, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)

    try:
        call = asyncio.create_task(placed.info())
        await eventually(started.is_file)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        [restart] = heard
        assert (restart.pid, restart.restarts) == (placed.pid, 1)
        assert placed.pid != dead
        assert restart.reload_problems == ("flaky did not load: RuntimeError('refused')",)
    finally:
        # Lets the held reload finish, so that the daemon can be closed.
        go.touch()
    await extensions.aclose()


async def test_a_generation_that_cannot_be_loaded_again_is_told(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    flag, started, go = tmp_path / "refuse", tmp_path / "started", tmp_path / "go"
    extensions = await placed.open_extensions()
    assert (await extensions.load(_request("held", _held(flag, started, go)))).failed is None
    heard: list[WorkspaceRestart] = []
    placed.add_restart_listener(heard.append)
    flag.touch()
    os.kill(placed.pid, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)

    async def kill_the_new_one() -> None:
        await eventually(lambda: started.is_file() and started.read_text() != "")
        os.kill(int(started.read_text()), signal.SIGKILL)

    killer = asyncio.create_task(kill_the_new_one())
    with pytest.raises(ExecutorProcessGone):
        await placed.info()
    await killer

    [restart] = heard
    [lost] = restart.reload_problems
    assert lost.startswith(
        "the executor process was restarted, and the extension tools it ran"
        " could not be loaded in the new one: "
    )
    await extensions.aclose()


async def test_a_generation_lost_in_one_daemon_is_loaded_in_the_next(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    flag, started, go = tmp_path / "refuse", tmp_path / "started", tmp_path / "go"
    extensions = await placed.open_extensions()
    assert (await extensions.load(_request("held", _held(flag, started, go)))).failed is None
    flag.touch()
    os.kill(placed.pid, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)

    async def kill_the_new_one() -> None:
        await eventually(lambda: started.is_file() and started.read_text() != "")
        flag.unlink()
        os.kill(int(started.read_text()), signal.SIGKILL)

    killer = asyncio.create_task(kill_the_new_one())
    with pytest.raises(ExecutorProcessGone):
        await placed.info()
    await killer

    # The third daemon loads it again, and its tools answer.
    await placed.info()
    assert placed.restarts == 2
    await extensions.executor.tool_specs()
    await extensions.aclose()


async def test_a_reload_cut_short_by_a_cancel_is_finished_by_the_next_call(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    flag, started, go = tmp_path / "refuse", tmp_path / "started", tmp_path / "go"
    extensions = await placed.open_extensions()
    assert (await extensions.load(_request("held", _held(flag, started, go)))).failed is None
    flag.touch()
    os.kill(placed.pid, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)
    call = asyncio.create_task(placed.info())
    await eventually(started.is_file)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    go.touch()

    await extensions.executor.tool_specs()
    assert placed.restarts == 1
    await extensions.aclose()


def _slow_relaunch(workspace: LocalProcessWorkspace) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the workspace's next restart before it starts a daemon.

    Returns an event set once a restart is held, and one that lets it go.
    """
    entered, release = asyncio.Event(), asyncio.Event()
    relaunch = workspace._relaunch

    async def held() -> object:
        entered.set()
        await release.wait()
        return await relaunch()

    workspace._relaunch = held  # type: ignore[assignment]
    return entered, release


async def test_a_restart_cancelled_while_it_starts_is_not_counted(tmp_path: Path) -> None:
    workspace = await launch_local_process(_options(tmp_path), restart_limit=1)
    try:
        entered, release = _slow_relaunch(workspace)
        os.kill(workspace.pid, signal.SIGKILL)
        await eventually(lambda: workspace.returncode is not None)
        call = asyncio.create_task(workspace.info())
        await entered.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        release.set()
        assert (await workspace.info()).root == str(tmp_path / "project")
        assert workspace.restarts == 1
    finally:
        await workspace.aclose()


async def test_a_restart_that_ends_after_the_close_leaves_no_daemon(tmp_path: Path) -> None:
    workspace = await launch_local_process(_options(tmp_path))
    entered, release = _slow_relaunch(workspace)
    started: list[int] = []
    held = workspace._relaunch

    async def noted() -> object:
        fresh = await held()
        started.append(fresh.daemon.pid)  # type: ignore[attr-defined]
        return fresh

    workspace._relaunch = noted  # type: ignore[assignment]
    os.kill(workspace.pid, signal.SIGKILL)
    await eventually(lambda: workspace.returncode is not None)
    call = asyncio.create_task(workspace.info())
    await entered.wait()

    await workspace.aclose()
    release.set()

    with pytest.raises(ExecutorProcessGone, match="the workspace has been closed"):
        await call
    [pid] = started
    assert not _alive(pid)


async def test_a_listener_that_raises_does_not_fail_the_call(
    placed: LocalProcessWorkspace,
) -> None:
    def broken(restart: WorkspaceRestart) -> None:
        raise RuntimeError("listener")

    heard: list[WorkspaceRestart] = []
    placed.add_restart_listener(broken)
    placed.add_restart_listener(heard.append)
    os.kill(placed.pid, signal.SIGKILL)
    await eventually(lambda: placed.returncode is not None)

    assert await _call(placed, "bash", description="Testing", command="echo ok") == "ok\n"
    assert [restart.pid for restart in heard] == [placed.pid]


class _EndCounting(ListSink):
    """A sink that keeps each end it was given."""

    def __init__(self) -> None:
        super().__init__()
        self.ends: list[str | None] = []

    async def end(self, error: str | None = None) -> None:
        self.ends.append(error)
        await super().end(error)


async def test_a_command_in_flight_when_the_daemon_dies_ends_its_streams_once(
    placed: LocalProcessWorkspace, tmp_path: Path
) -> None:
    root = tmp_path / "project"
    output, errors = _EndCounting(), _EndCounting()
    process = await placed.exec(
        ExecSpec(command="echo $$ > command.pid; exec sleep 30"), output, stderr=errors
    )
    await eventually(lambda: (root / "command.pid").is_file())
    dead = placed.pid

    os.kill(dead, signal.SIGKILL)

    with pytest.raises(ExecutorProcessGone, match=rf"\({dead}\) was killed by SIGKILL"):
        await process.wait()
    for sink in (output, errors):
        [error] = sink.ends
        assert error is not None and error.startswith("the connection ended")
    # Waiting again, or killing it, says the same and ends nothing more.
    with pytest.raises(ExecutorProcessGone):
        await process.wait()
    with pytest.raises(ExecutorProcessGone):
        await process.kill()
    assert len(output.ends) == len(errors.ends) == 1


async def test_a_daemon_that_keeps_dying_is_let_go(tmp_path: Path) -> None:
    workspace = await launch_local_process(
        _options(tmp_path), log_file=tmp_path / "exec.log", restart_limit=1
    )
    try:
        await _kill_under_a_call(workspace, tmp_path / "project")
        _, message = await _kill_under_a_call(workspace, tmp_path / "project")
        assert "restarted too often to be started again" in message

        with pytest.raises(ExecutorProcessGone, match="is not restarted again"):
            await _call(workspace, "bash", description="Testing", command="true")
        assert workspace.restarts == 1
    finally:
        await workspace.aclose()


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


async def test_a_job_persisted_before_the_daemon_died_is_reclaimed_by_its_successor(
    tmp_path: Path,
) -> None:
    workspace = await launch_local_process(_options(tmp_path, token_key=b"k" * 32))
    try:
        job = await workspace.start_job(
            JobSpec(label="kept", argv=["/bin/sh", "-c", "sleep 30"], cap_seconds=60)
        )
        token = await job.persist()
        os.kill(workspace.pid, signal.SIGKILL)

        # The job's supervisor outlives the daemon, and must not keep its
        # connection open: the loop learns of the death by end-of-file.
        with anyio.fail_after(5):
            await eventually(lambda: workspace.returncode is not None)
        with anyio.fail_after(10):
            again = await workspace.reclaim_job(token)
        assert (await again.info()).status == "running"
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
