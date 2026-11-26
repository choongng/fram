"""`LocalWorkspace` beyond the shared contract: what only a real directory has."""

from __future__ import annotations

import asyncio
import errno
import gc
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from time import monotonic, sleep

import pytest

import tau_exec.local as local_module
import tau_exec.local_process
import tau_exec.local_worktree as worktree_module
from fifo_helpers import writerless_fifo
from tau_coding.tools import create_edit_tool
from tau_exec import (
    EditResult,
    ExecSpec,
    FileStat,
    ForkDiscardedError,
    ForkNotSavedError,
    ForkUnavailableError,
    ListSink,
    LocalWorkspace,
    TextEdit,
    ToolInputError,
    WorkspaceClosedError,
    WsPath,
    run,
)
from tau_exec.local_process import LocalProcess
from tau_exec.local_worktree import git_environment

pytestmark = pytest.mark.anyio

needs_symlinks = pytest.mark.skipif(os.name != "posix", reason="needs POSIX symbolic links")
needs_posix = pytest.mark.skipif(os.name != "posix", reason="needs a POSIX system")
needs_bash = pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None, reason="needs bash on a POSIX system"
)


needs_setsid = pytest.mark.skipif(
    os.name != "posix" or shutil.which("setsid") is None, reason="needs the setsid program"
)


async def until(condition: Callable[[], bool], *, within: float = 10.0) -> None:
    """Wait for something that happens soon, without guessing how soon."""
    deadline = monotonic() + within
    while not condition():
        assert monotonic() < deadline, "the condition was not reached in time"
        await asyncio.sleep(0.01)


def gone(pid: int) -> bool:
    """Whether a process has stopped running (it may be waiting to be reaped)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rpartition(")")[2].split()[0] == "Z"


# Prints the process id of a child that would run for a long time, then waits.
SHELL_WITH_A_CHILD = "sleep 30 & echo $!; wait"


def printed_pid(output: bytes) -> int:
    return int(output.split()[0])


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_info_describes_this_machine(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path, state_dir=tmp_path.parent / "state")

    info = await workspace.info()

    assert info.root == str(tmp_path)
    assert info.home == str(Path.home())
    assert info.state_dir == str(tmp_path.parent / "state")
    assert info.platform == sys.platform
    assert info.placement == "in_process"


async def test_each_workspace_has_its_own_id_and_default_state_dir(tmp_path: Path) -> None:
    first = await LocalWorkspace(tmp_path).info()
    second = await LocalWorkspace(tmp_path).info()

    assert first.workspace_id != second.workspace_id
    assert first.state_dir != second.state_dir
    assert first.workspace_id in first.state_dir
    assert not Path(first.state_dir).exists()


async def test_a_relative_root_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "project").mkdir()
    monkeypatch.chdir(tmp_path)

    info = await LocalWorkspace("project").info()

    assert info.root == str(tmp_path / "project")


async def test_files_land_on_disk_as_bytes(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    stat = await workspace.write_file("out/data.bin", b"line\r\nnext\n")

    assert (tmp_path / "out" / "data.bin").read_bytes() == b"line\r\nnext\n"
    assert stat.path == str(tmp_path / "out" / "data.bin")
    assert stat.mtime_ns == (tmp_path / "out" / "data.bin").stat().st_mtime_ns


async def test_paths_outside_the_root_are_not_refused(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    workspace = LocalWorkspace(root)

    await workspace.write_file(str(tmp_path / "outside.txt"), b"out")
    chunk = await workspace.read_file("../outside.txt")

    assert chunk.data == b"out"


async def test_tilde_expands_to_the_home_directory(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path / "project")

    await workspace.write_file("~/from-home.txt", b"home")

    assert (Path.home() / "from-home.txt").read_bytes() == b"home"


@needs_symlinks
async def test_stat_follows_a_link_and_list_dir_does_not(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    (tmp_path / "target.txt").write_bytes(b"12345")
    (tmp_path / "link.txt").symlink_to(tmp_path / "target.txt")

    followed = await workspace.stat("link.txt")
    listed = {Path(entry.path).name: entry.kind for entry in await workspace.list_dir(".")}

    assert followed is not None
    assert (followed.kind, followed.size) == ("file", 5)
    assert followed.path == str(tmp_path / "link.txt")
    assert listed == {"link.txt": "symlink", "target.txt": "file"}


@needs_symlinks
async def test_a_link_to_nothing_is_reported_as_a_symlink(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    (tmp_path / "dangling").symlink_to(tmp_path / "gone")

    stat = await workspace.stat("dangling")

    assert stat is not None
    assert stat.kind == "symlink"
    assert await workspace.read_files(["dangling"], max_bytes_each=10) == [None]


@needs_symlinks
async def test_glob_does_not_descend_through_a_linked_directory(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.py").write_bytes(b"")
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)

    assert await workspace.glob("**/*.py") == [str(tmp_path / "real" / "a.py")]


@needs_symlinks
async def test_a_link_loop_is_reported_as_a_symlink_and_cannot_be_read(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    (tmp_path / "first").symlink_to(tmp_path / "second")
    (tmp_path / "second").symlink_to(tmp_path / "first")
    (tmp_path / "plain.txt").write_bytes(b"ok")

    stat = await workspace.stat("first")
    chunks = await workspace.read_files(["first", "plain.txt"], max_bytes_each=10)

    assert stat is not None
    assert stat.kind == "symlink"
    assert chunks[0] is None
    assert chunks[1] is not None
    assert chunks[1].data == b"ok"


@needs_posix
async def test_read_files_gives_none_for_a_file_it_is_refused(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("the superuser is refused nothing")
    workspace = LocalWorkspace(tmp_path)
    (tmp_path / "secret.txt").write_bytes(b"hidden")
    (tmp_path / "secret.txt").chmod(0)
    (tmp_path / "plain.txt").write_bytes(b"ok")

    chunks = await workspace.read_files(["secret.txt", "plain.txt"], max_bytes_each=10)

    assert chunks[0] is None
    assert chunks[1] is not None
    assert chunks[1].data == b"ok"
    with pytest.raises(PermissionError):
        await workspace.read_file("secret.txt")


@needs_posix
async def test_tilde_with_a_name_is_that_users_home(tmp_path: Path) -> None:
    import pwd

    someone = pwd.getpwuid(os.getuid())
    workspace = LocalWorkspace(tmp_path)

    stat = await workspace.stat(f"~{someone.pw_name}")

    # `~` alone follows `HOME`, which the tests point elsewhere; `~name` is
    # looked up in the user database.
    assert stat is not None
    assert stat.path == someone.pw_dir
    with pytest.raises(FileNotFoundError):
        await workspace.stat("~no-such-user-here")


@needs_posix
async def test_which_resolves_a_relative_path_against_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    for directory in (root, elsewhere):
        (directory / "bin").mkdir(parents=True)
    (root / "bin" / "in-root").write_bytes(b"#!/bin/sh\n")
    (root / "bin" / "in-root").chmod(0o755)
    (root / "bin" / "not-runnable").write_bytes(b"data")
    (root / "bin" / "not-runnable").chmod(0o644)
    (elsewhere / "bin" / "in-cwd").write_bytes(b"#!/bin/sh\n")
    (elsewhere / "bin" / "in-cwd").chmod(0o755)
    monkeypatch.chdir(elsewhere)

    found = await LocalWorkspace(root).which(
        ["bin/in-root", "bin/in-cwd", "bin/not-runnable", "bin"]
    )

    assert found == {
        "bin/in-root": str(root / "bin" / "in-root"),
        "bin/in-cwd": None,
        "bin/not-runnable": None,
        "bin": None,
    }


async def test_which_finds_the_running_interpreter_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    interpreter = Path(sys.executable)
    monkeypatch.setenv("PATH", str(interpreter.parent))

    found = await LocalWorkspace(tmp_path).which([interpreter.name])

    assert found == {interpreter.name: str(interpreter)}


async def test_a_cancelled_edit_keeps_the_file_locked_until_its_thread_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The thread cannot be stopped, so the edit it makes still lands; a write
    # let in early would run beside it and one change would be lost.
    target = tmp_path / "shared.txt"
    target.write_text("a=0\n", encoding="utf-8")
    inside = threading.Event()
    release = threading.Event()
    real_edit = local_module._edit

    def held_edit(path: Path, edits: Sequence[TextEdit]) -> EditResult:
        inside.set()
        assert release.wait(timeout=10)
        return real_edit(path, edits)

    monkeypatch.setattr(local_module, "_edit", held_edit)
    workspace = LocalWorkspace(tmp_path)
    edit = asyncio.create_task(workspace.edit_file("shared.txt", [TextEdit("a=0", "a=1")]))
    await asyncio.to_thread(inside.wait, 10)
    edit.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    write = asyncio.create_task(workspace.write_file("shared.txt", b"new=1\n"))
    for _ in range(20):
        await asyncio.sleep(0)
    waited = not write.done() and not edit.done()
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await edit
    await write
    assert waited
    assert target.read_bytes() == b"new=1\n"


async def test_the_edit_tool_waits_for_an_edit_through_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The `edit` and `write` tools and the workspace take the same lock for a
    # path, so until the tools are moved onto the workspace neither loses the
    # other's change.
    target = tmp_path / "shared.txt"
    target.write_text("a=0\nb=0\n", encoding="utf-8")
    inside = threading.Event()
    release = threading.Event()
    real_edit = local_module._edit

    def held_edit(path: Path, edits: Sequence[TextEdit]) -> EditResult:
        inside.set()
        assert release.wait(timeout=10)
        return real_edit(path, edits)

    monkeypatch.setattr(local_module, "_edit", held_edit)
    tool = create_edit_tool(cwd=tmp_path)

    through_workspace = asyncio.create_task(
        LocalWorkspace(tmp_path).edit_file("shared.txt", [TextEdit("a=0", "a=1")])
    )
    await asyncio.to_thread(inside.wait, 10)
    through_tool = asyncio.create_task(
        tool.execute(
            "call", {"path": "shared.txt", "edits": [{"oldText": "b=0", "newText": "b=1"}]}
        )
    )
    # The tool's edit has no await of its own once it holds the lock, so a few
    # turns of the loop are all it would need to finish.
    for _ in range(20):
        await asyncio.sleep(0)
    waited = not through_tool.done() and target.read_text(encoding="utf-8") == "a=0\nb=0\n"
    release.set()
    await asyncio.gather(through_workspace, through_tool)

    assert waited
    assert target.read_text(encoding="utf-8") == "a=1\nb=1\n"


# -- exec ---------------------------------------------------------------------


@needs_bash
async def test_commands_run_under_bash_so_bashisms_work(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    output, status = await run(
        workspace,
        ExecSpec(command='false | true; echo "${PIPESTATUS[0]}"; [[ a == a ]] && echo ok'),
    )
    info = await workspace.info()

    assert output == b"1\nok\n"
    assert status.exit_code == 0
    assert (info.shell, info.shell_is_bash) == (shutil.which("bash"), True)


@needs_posix
async def test_without_bash_commands_fall_back_to_the_system_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tau_exec.local_process.shutil, "which", lambda name: None)
    workspace = LocalWorkspace(tmp_path)

    output, _status = await run(workspace, ExecSpec(command="printf ok"))
    info = await workspace.info()

    assert output == b"ok"
    assert (info.shell, info.shell_is_bash) == (None, False)


@needs_posix
async def test_commands_run_in_the_root_unless_given_a_directory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    workspace = LocalWorkspace(tmp_path)

    at_root, _ = await run(workspace, ExecSpec(command="pwd"))
    relative, _ = await run(workspace, ExecSpec(command="pwd", cwd=WsPath("sub")))
    absolute, _ = await run(workspace, ExecSpec(argv=["pwd"], cwd=WsPath(str(tmp_path / "sub"))))

    assert Path(at_root.decode().strip()) == tmp_path.resolve()
    assert Path(relative.decode().strip()) == (tmp_path / "sub").resolve()
    assert absolute == relative


async def test_a_missing_working_directory_fails_before_anything_runs(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(FileNotFoundError):
        await workspace.exec(ExecSpec(command="echo hi", cwd=WsPath("absent")), ListSink())


async def test_an_argv_whose_program_is_missing_fails_to_start(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(FileNotFoundError):
        await workspace.exec(ExecSpec(argv=["no-such-program-here"]), ListSink())


@needs_posix
async def test_env_adds_to_the_inherited_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAU_EXEC_INHERITED", "kept")
    workspace = LocalWorkspace(tmp_path)

    output, _ = await run(
        workspace,
        ExecSpec(
            command='printf "%s %s" "$TAU_EXEC_INHERITED" "$TAU_EXEC_ADDED"',
            env={"TAU_EXEC_ADDED": "added"},
        ),
    )

    assert output == b"kept added"


@needs_posix
async def test_stdin_is_empty_unless_bytes_are_supplied(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    without, status = await asyncio.wait_for(run(workspace, ExecSpec(argv=["cat"])), timeout=5)
    supplied, _ = await run(workspace, ExecSpec(argv=["cat"], stdin=b"piped in\n"))
    unread, unread_status = await run(workspace, ExecSpec(command="true", stdin=b"x" * 500_000))

    assert (without, status.exit_code) == (b"", 0)
    assert supplied == b"piped in\n"
    assert (unread, unread_status.exit_code) == (b"", 0)


@needs_posix
async def test_stderr_is_merged_into_the_one_stream(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    output, _ = await run(workspace, ExecSpec(command="echo out; echo err >&2"))

    assert sorted(output.split()) == [b"err", b"out"]


@needs_posix
async def test_large_output_arrives_whole_in_several_chunks(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()

    process = await workspace.exec(ExecSpec(command="head -c 1000000 /dev/zero"), sink)
    status = await process.wait()

    assert status.exit_code == 0
    assert len(sink.items) > 1
    assert b"".join(sink.items) == bytes(1_000_000)


@needs_posix
async def test_a_timeout_kills_the_shell_and_its_children(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    start = monotonic()
    output, status = await run(workspace, ExecSpec(command=SHELL_WITH_A_CHILD, timeout=1.0))
    duration = monotonic() - start

    assert (status.timed_out, status.killed) == (True, True)
    assert status.exit_code is not None
    assert status.exit_code < 0
    assert 1.0 <= duration < 10
    await until(lambda: gone(printed_pid(output)))


@needs_posix
async def test_a_timeout_reaches_a_child_the_shell_did_not_wait_for(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    start = monotonic()
    output, status = await run(workspace, ExecSpec(command="sleep 30 & echo started", timeout=0.3))

    # The shell has exited normally, but its child still held the output open.
    assert output == b"started\n"
    assert (status.exit_code, status.timed_out, status.killed) == (0, True, True)
    assert monotonic() - start < 5


@needs_posix
async def test_cancelling_the_wait_kills_the_shell_and_its_children(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command=SHELL_WITH_A_CHILD), sink)
    waiting = asyncio.create_task(process.wait())
    await until(lambda: b"\n" in b"".join(sink.items))

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    status = await asyncio.wait_for(process.wait(), timeout=10)

    assert (status.timed_out, status.killed) == (False, True)
    assert sink.ended
    await until(lambda: gone(printed_pid(b"".join(sink.items))))


@needs_posix
async def test_a_wait_cancelled_before_it_has_run_still_kills_the_command(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command=SHELL_WITH_A_CHILD), sink)

    # Cancelled in the same turn of the loop, so the coroutine never starts.
    waiting = asyncio.create_task(process.wait())
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    status = await asyncio.wait_for(process.wait(), timeout=10)

    assert status.killed
    assert sink.ended


@needs_posix
async def test_wait_can_be_awaited_directly_and_through_wait_for(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    process = await workspace.exec(ExecSpec(command="exit 4"), ListSink())

    direct = await process.wait()
    bounded = await asyncio.wait_for(process.wait(), timeout=5)
    as_task = await asyncio.create_task(process.wait())

    assert direct == bounded == as_task
    assert direct.exit_code == 4


@needs_bash
async def test_term_lets_the_command_clean_up_and_report(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(
        ExecSpec(command="trap 'echo cleaned; exit 7' TERM; echo ready; sleep 30 & wait"), sink
    )
    while b"ready" not in b"".join(sink.items):
        await asyncio.sleep(0.01)

    await process.kill(how="term")
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert b"".join(sink.items) == b"ready\ncleaned\n"
    assert (status.exit_code, status.killed) == (7, True)


@needs_posix
async def test_kill_after_the_command_has_finished_does_nothing(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    process = await workspace.exec(ExecSpec(command="exit 4"), ListSink())
    finished = await process.wait()

    await process.kill()

    assert (finished.exit_code, finished.killed) == (4, False)
    assert await process.wait() == finished


@needs_posix
async def test_a_sink_that_fails_stops_the_command(tmp_path: Path) -> None:
    class RefusingSink:
        def __init__(self) -> None:
            self.ends: list[str | None] = []

        async def put(self, item: bytes) -> None:
            self.pid = printed_pid(item)
            raise ConnectionError("receiver went away")

        async def end(self, error: str | None = None) -> None:
            self.ends.append(error)

    workspace = LocalWorkspace(tmp_path)
    sink = RefusingSink()
    process = await workspace.exec(ExecSpec(command=SHELL_WITH_A_CHILD), sink)

    with pytest.raises(ConnectionError, match="receiver went away"):
        await asyncio.wait_for(process.wait(), timeout=10)

    assert sink.ends == ["receiver went away"]
    await until(lambda: gone(sink.pid))


@needs_posix
async def test_a_failure_nobody_waits_for_is_not_logged_as_never_retrieved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class RefusingSink(ListSink[bytes]):
        async def put(self, item: bytes) -> None:
            raise ConnectionError("receiver went away")

    workspace = LocalWorkspace(tmp_path)
    sink = RefusingSink()

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        process = await workspace.exec(ExecSpec(command="echo hi"), sink)
        await until(lambda: sink.ended)
        del process
        gc.collect()
        await asyncio.sleep(0)

    assert sink.error == "receiver went away"
    assert "never retrieved" not in caplog.text


@needs_posix
async def test_a_failure_that_is_not_the_sinks_still_ends_the_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken_feed(self: LocalProcess, data: bytes | None) -> None:
        raise RuntimeError("could not write the input")

    monkeypatch.setattr(LocalProcess, "_feed", broken_feed)
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command="sleep 30"), sink)

    with pytest.raises(RuntimeError, match="could not write the input"):
        await asyncio.wait_for(process.wait(), timeout=10)

    assert (sink.ended, sink.error) == (True, "could not write the input")


@needs_posix
async def test_a_slow_sink_does_not_make_a_quick_command_time_out(tmp_path: Path) -> None:
    class SlowSink(ListSink[bytes]):
        async def put(self, item: bytes) -> None:
            await asyncio.sleep(1.0)
            await super().put(item)

    workspace = LocalWorkspace(tmp_path)
    sink = SlowSink()

    process = await workspace.exec(ExecSpec(command="echo hi", timeout=0.3), sink)
    status = await process.wait()

    assert (status.exit_code, status.timed_out, status.killed) == (0, False, False)
    assert b"".join(sink.items) == b"hi\n"
    assert (sink.ended, sink.error) == (True, None)


@needs_posix
async def test_the_timeout_covers_a_command_that_never_reads_its_input(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    start = monotonic()
    # The output ends at once and the input is too large for the pipe, so only
    # the timeout can end this before the sleep does.
    output, status = await run(
        workspace,
        ExecSpec(command="exec >/dev/null 2>&1; sleep 30", stdin=bytes(500_000), timeout=0.3),
    )

    assert output == b""
    assert (status.timed_out, status.killed) == (True, True)
    assert monotonic() - start < 10


@needs_setsid
async def test_a_timeout_does_not_wait_for_a_child_that_left_the_group(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)

    start = monotonic()
    # `setsid` puts the sleep in a session of its own, where the kill of the
    # command's group does not reach it, and it holds the output open.
    output, status = await run(
        workspace, ExecSpec(command="setsid sleep 4 & echo hi; wait", timeout=0.3)
    )
    duration = monotonic() - start

    assert output == b"hi\n"
    assert (status.timed_out, status.killed) == (True, True)
    assert duration < 3


@needs_setsid
async def test_closing_does_not_wait_for_a_child_that_left_the_group(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command="setsid sleep 4 & echo hi"), sink)
    await until(lambda: b"hi\n" in b"".join(sink.items))

    start = monotonic()
    await workspace.aclose()
    status = await asyncio.wait_for(process.wait(), timeout=10)

    assert monotonic() - start < 3
    assert (sink.ended, sink.error) == (True, None)
    assert status.timed_out is False


@needs_posix
async def test_a_finished_command_is_not_signalled_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class HeldSink(ListSink[bytes]):
        def __init__(self) -> None:
            super().__init__()
            self.release = asyncio.Event()

        async def put(self, item: bytes) -> None:
            await self.release.wait()
            await super().put(item)

    workspace = LocalWorkspace(tmp_path)
    sink = HeldSink()
    process = await workspace.exec(ExecSpec(command="echo hi"), sink)
    # The command has exited and its output has been read; only the sink is
    # behind. Its process group is gone, and its number may be someone else's.
    await until(lambda: process._output_over)  # type: ignore[attr-defined]
    signalled: list[int] = []
    monkeypatch.setattr(os, "killpg", lambda pid, number: signalled.append(pid))

    await process.kill()
    sink.release.set()
    status = await asyncio.wait_for(process.wait(), timeout=10)

    assert signalled == []
    assert (status.exit_code, status.killed) == (0, False)
    assert b"".join(sink.items) == b"hi\n"


def refuse_to_signal(pid: int, number: int) -> None:
    raise PermissionError(1, "Operation not permitted")


@needs_posix
async def test_a_group_that_may_not_be_signalled_does_not_stop_the_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = asyncio.all_tasks()
    monkeypatch.setattr(os, "killpg", refuse_to_signal)
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()

    start = monotonic()
    process = await workspace.exec(ExecSpec(command="echo hi; sleep 30", timeout=0.2), sink)
    status = await asyncio.wait_for(process.wait(), timeout=10)
    await asyncio.sleep(0)

    assert monotonic() - start < 5
    assert (status.timed_out, status.killed) == (True, False)
    assert (sink.ended, sink.error) == (True, None)
    assert b"".join(sink.items) == b"hi\n"
    assert workspace._processes == set()
    assert asyncio.all_tasks() - before == set()


@needs_posix
async def test_a_failing_sink_is_still_ended_when_the_group_may_not_be_signalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RefusingSink(ListSink[bytes]):
        async def put(self, item: bytes) -> None:
            raise ConnectionError("receiver went away")

    before = asyncio.all_tasks()
    monkeypatch.setattr(os, "killpg", refuse_to_signal)
    workspace = LocalWorkspace(tmp_path)
    sink = RefusingSink()
    process = await workspace.exec(ExecSpec(command="echo hi; sleep 30"), sink)

    with pytest.raises(ConnectionError, match="receiver went away"):
        await asyncio.wait_for(process.wait(), timeout=10)
    await asyncio.sleep(0)

    assert (sink.ended, sink.error) == (True, "receiver went away")
    assert workspace._processes == set()
    assert asyncio.all_tasks() - before == set()


@needs_posix
async def test_a_cancelled_wait_stays_cancelled_when_the_signal_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(pid: int, number: int) -> None:
        raise OSError("signalling is broken")

    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command="echo hi; sleep 30"), sink)
    await until(lambda: b"hi\n" in b"".join(sink.items))
    monkeypatch.setattr(os, "killpg", fail)

    started = asyncio.create_task(process.wait())
    await asyncio.sleep(0)
    started.cancel()
    with pytest.raises(asyncio.CancelledError):
        await started
    unstarted = asyncio.create_task(process.wait())
    unstarted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await unstarted
    await asyncio.wait_for(process.wait(), timeout=10)

    assert sink.ended


@needs_posix
async def test_closing_does_not_wait_for_a_sink_that_never_takes_its_chunk(
    tmp_path: Path,
) -> None:
    class StuckSink(ListSink[bytes]):
        def __init__(self) -> None:
            super().__init__()
            self.asked = False

        async def put(self, item: bytes) -> None:
            self.asked = True
            await asyncio.Event().wait()

    before = asyncio.all_tasks()
    workspace = LocalWorkspace(tmp_path)
    sink = StuckSink()
    process = await workspace.exec(ExecSpec(command="echo hi"), sink)
    await until(lambda: sink.asked)

    start = monotonic()
    await asyncio.wait_for(workspace.aclose(), timeout=10)
    status = await asyncio.wait_for(process.wait(), timeout=10)
    await asyncio.sleep(0)

    assert monotonic() - start < 5
    assert (sink.ended, sink.error, sink.items) == (True, None, [])
    assert status.exit_code == 0
    assert asyncio.all_tasks() - before == set()


@needs_posix
async def test_a_task_that_waits_is_named_for_what_it_does(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    process = await workspace.exec(ExecSpec(command="exit 0"), ListSink())

    waiting = asyncio.create_task(process.wait())
    shown = repr(waiting)
    await waiting

    assert "LocalProcess.wait" in shown


@needs_posix
async def test_the_timeout_counts_without_anyone_waiting(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()

    process = await workspace.exec(ExecSpec(command="sleep 30", timeout=0.05), sink)
    await until(lambda: sink.ended)

    assert (await process.wait()).timed_out


async def test_no_shell_is_called_bash_where_bash_is_not_looked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tau_exec.local_process.os, "name", "nt")

    assert tau_exec.local_process.resolve_shell() == (None, False)


async def test_a_closed_workspace_starts_no_command(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path)
    await workspace.aclose()

    with pytest.raises(WorkspaceClosedError, match="is closed"):
        await workspace.exec(ExecSpec(command="touch started"), ListSink())

    assert not (tmp_path / "started").exists()
    # Files are still there to be read: closing is about what keeps running.
    assert await workspace.list_dir(".") == []


async def test_an_edit_waiting_behind_a_cancelled_one_sees_its_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("one\n")
    edit_now = local_module._edit

    def edit_slowly(path: Path, edits: list[TextEdit]) -> EditResult:
        sleep(0.2)
        return edit_now(path, edits)

    monkeypatch.setattr(local_module, "_edit", edit_slowly)
    workspace = LocalWorkspace(tmp_path)

    first = asyncio.ensure_future(workspace.edit_file("a.txt", [TextEdit("one", "two")]))
    await asyncio.sleep(0.05)
    second = asyncio.ensure_future(workspace.edit_file("a.txt", [TextEdit("two", "three")]))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    # The first edit could not be stopped, so it landed, and the lock was held
    # until it had: the second found the text the first wrote.
    assert (tmp_path / "a.txt").read_text() == "two\n"
    await second
    assert (tmp_path / "a.txt").read_text() == "three\n"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
async def test_a_write_or_an_edit_of_a_pipe_is_refused_before_it_is_opened(
    tmp_path: Path,
) -> None:
    # Nothing reads the FIFO, so opening it to write would never return, and
    # neither call is abandoned once it has begun.
    os.mkfifo(tmp_path / "fifo")
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(OSError) as write_error:
        await asyncio.wait_for(workspace.write_file("fifo", b"x"), 5)
    with pytest.raises(ToolInputError) as edit_error:
        await asyncio.wait_for(
            workspace.edit_file("fifo", [TextEdit(old_text="a", new_text="b")]), 5
        )

    assert str(write_error.value) == f"[Errno 22] Not a regular file: '{tmp_path}/fifo'"
    assert str(edit_error.value) == f"Could not edit file: {tmp_path}/fifo. Not a regular file."
    await workspace.aclose()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
async def test_a_read_of_a_pipe_is_refused_without_waiting_for_a_writer(
    tmp_path: Path,
) -> None:
    (tmp_path / "link").symlink_to(tmp_path / "fifo")
    (tmp_path / "plain.txt").write_bytes(b"ok")
    workspace = LocalWorkspace(tmp_path)
    async with writerless_fifo(tmp_path / "fifo"):
        with pytest.raises(OSError) as read_error:
            await asyncio.wait_for(workspace.read_file("fifo"), 5)
        with pytest.raises(OSError) as link_error:
            await asyncio.wait_for(workspace.read_file("link", limit=4), 5)
        chunks = await asyncio.wait_for(
            workspace.read_files(["fifo", "link", "plain.txt"], max_bytes_each=10), 5
        )

    # A timeout is an `OSError` too, but with no errno.
    assert read_error.value.errno == link_error.value.errno == errno.EINVAL
    assert str(read_error.value) == f"[Errno 22] Not a regular file: '{tmp_path}/fifo'"
    assert chunks[0] is None
    assert chunks[1] is None
    assert chunks[2] is not None
    assert chunks[2].data == b"ok"
    await workspace.aclose()


@needs_posix
async def test_a_read_of_a_socket_or_a_device_is_refused(tmp_path: Path) -> None:
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(tmp_path / "sock"))
        workspace = LocalWorkspace(tmp_path)
        for path in (str(tmp_path / "sock"), os.devnull):
            with pytest.raises(OSError) as error:
                await asyncio.wait_for(workspace.read_file(path), 5)
            assert error.value.errno == errno.EINVAL
        chunks = await workspace.read_files(["sock", os.devnull], max_bytes_each=10)
        assert list(chunks) == [None, None]
        await workspace.aclose()
    finally:
        listener.close()


@needs_symlinks
async def test_remove_file_removes_a_link_and_not_what_it_leads_to(tmp_path: Path) -> None:
    (tmp_path / "target.txt").write_bytes(b"kept")
    (tmp_path / "dir").mkdir()
    (tmp_path / "to-file").symlink_to(tmp_path / "target.txt")
    (tmp_path / "to-dir").symlink_to(tmp_path / "dir")
    (tmp_path / "nowhere").symlink_to(tmp_path / "missing")
    (tmp_path / "first").symlink_to(tmp_path / "second")
    (tmp_path / "second").symlink_to(tmp_path / "first")
    workspace = LocalWorkspace(tmp_path)

    for name in ("to-file", "to-dir", "nowhere", "first"):
        await workspace.remove_file(name)

    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["dir", "second", "target.txt"]
    assert (tmp_path / "target.txt").read_bytes() == b"kept"
    await workspace.aclose()


@needs_symlinks
async def test_remove_file_follows_a_link_earlier_in_the_path(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.txt").write_bytes(b"a")
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    workspace = LocalWorkspace(tmp_path)

    await workspace.remove_file("alias/a.txt")

    assert list((tmp_path / "real").iterdir()) == []
    assert (tmp_path / "alias").is_symlink()
    await workspace.aclose()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
async def test_remove_file_removes_a_pipe_without_opening_it(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "fifo")
    workspace = LocalWorkspace(tmp_path)

    await asyncio.wait_for(workspace.remove_file("fifo"), 5)

    assert not (tmp_path / "fifo").exists()
    await workspace.aclose()


async def test_a_cancelled_write_has_landed_by_the_time_it_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_now = local_module._write

    def write_slowly(path: Path, data: bytes, create_parents: bool) -> FileStat:
        sleep(0.2)
        return write_now(path, data, create_parents)

    monkeypatch.setattr(local_module, "_write", write_slowly)
    workspace = LocalWorkspace(tmp_path)

    writing = asyncio.ensure_future(workspace.write_file("a.txt", b"written"))
    await asyncio.sleep(0.05)
    writing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await writing

    assert (tmp_path / "a.txt").read_bytes() == b"written"


# -- fork: git worktrees ------------------------------------------------------


def _git(arguments: Sequence[str], cwd: Path) -> str:
    done = subprocess.run(["git", *arguments], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def _init_repository(root: Path) -> None:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("a = 1\n", encoding="utf-8")
    for arguments in (
        ["init", "-q"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "Test"],
        ["add", "-A"],
        ["commit", "-q", "-m", "init"],
    ):
        _git(arguments, root)


async def test_a_dirty_fork_is_committed_to_a_branch_of_the_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo)
    fork = await workspace.fork(kind="worktree", label="t1")
    fork_root = Path((await fork.info()).root)
    await fork.write_file("new.txt", b"dirty\n")

    result = await fork.conclude(description="my task")

    assert result.ref == "tau-agent-t1"
    assert not fork_root.exists()
    assert _git(["log", "-1", "--format=%s", "tau-agent-t1"], repo).strip() == "tau-agent: my task"
    assert _git(["show", "tau-agent-t1:new.txt"], repo) == "dirty\n"
    assert "tau-agent" not in _git(["worktree", "list"], repo)
    await workspace.aclose()


async def test_a_clean_or_discarded_fork_leaves_no_branch_and_no_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo)
    clean = await workspace.fork(kind="worktree", label="t1")
    discarded = await workspace.fork(kind="worktree", label="t2")
    await discarded.write_file("new.txt", b"dirty\n")

    await clean.conclude(description="nothing")
    await discarded.discard()

    assert _git(["branch", "--list", "tau-agent-*"], repo).strip() == ""
    assert "tau-agent" not in _git(["worktree", "list"], repo)
    await workspace.aclose()


async def test_a_fork_of_a_subdirectory_is_rooted_at_that_subdirectory(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo / "pkg")
    fork = await workspace.fork(kind="worktree", label="t1")

    assert Path((await fork.info()).root).name == "pkg"
    assert (await fork.read_file("a.py")).data == b"a = 1\n"
    await workspace.aclose()


async def test_a_fork_of_a_subdirectory_nothing_in_which_is_committed_has_it_empty(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    (repo / "new").mkdir()
    (repo / "new" / "b.py").write_text("b = 1\n", encoding="utf-8")
    workspace = LocalWorkspace(repo / "new")
    fork = await workspace.fork(kind="worktree", label="t1")

    assert await fork.list_dir(".") == []
    output, status = await run(fork, ExecSpec(argv=("pwd",), timeout=10))
    assert status.exit_code == 0
    assert Path(output.decode().strip()).name == "new"
    await fork.write_file("c.py", b"c = 1\n")
    result = await fork.conclude(description="made")
    assert _git(["show", f"{result.ref}:new/c.py"], repo) == "c = 1\n"
    await workspace.aclose()


async def test_closing_removes_the_worktrees_of_forks_left_open(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo)
    fork = await workspace.fork(kind="worktree", label="t1")
    fork_root = Path((await fork.info()).root)

    await workspace.aclose()

    assert not fork_root.exists()
    assert "tau-agent" not in _git(["worktree", "list"], repo)
    with pytest.raises(WorkspaceClosedError):
        await workspace.fork(kind="worktree", label="t2")


async def test_a_fork_its_parent_ended_cannot_be_concluded(tmp_path: Path) -> None:
    """Its changes went with it, which a result of no changes would hide."""
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo)
    parent = await workspace.fork(kind="worktree", label="t1")
    child = await parent.fork(kind="worktree", label="t2")
    await child.write_file("new.txt", b"dirty\n")
    left_open = await workspace.fork(kind="worktree", label="t3")
    discarded = await workspace.fork(kind="worktree", label="t4")

    assert not (await parent.conclude(description="parent")).has_changes
    with pytest.raises(ForkDiscardedError):
        await child.conclude(description="child")
    with pytest.raises(ForkDiscardedError):
        await child.conclude(description="child")
    await discarded.discard()
    await workspace.aclose()
    with pytest.raises(ForkDiscardedError):
        await left_open.conclude(description="left open")
    # A fork its caller discarded reports no changes, as before.
    assert not (await discarded.conclude(description="discarded")).has_changes
    assert _git(["branch", "--list", "tau-agent-*"], repo).strip() == ""


async def test_a_repository_with_no_commit_cannot_be_forked(tmp_path: Path) -> None:
    _git(["init", "-q"], tmp_path)
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(ForkUnavailableError, match="no commit yet"):
        await workspace.fork(kind="worktree", label="t1")


async def test_a_fork_does_not_have_what_its_parent_has_not_committed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    (repo / "pkg" / "a.py").write_text("a = 2\n", encoding="utf-8")
    (repo / "wip.txt").write_text("not committed\n", encoding="utf-8")
    workspace = LocalWorkspace(repo)

    fork = await workspace.fork(kind="worktree", label="t1")

    assert (await fork.read_file("pkg/a.py")).data == b"a = 1\n"
    assert await fork.stat("wip.txt") is None
    await workspace.aclose()
    assert (repo / "pkg" / "a.py").read_text(encoding="utf-8") == "a = 2\n"
    assert (repo / "wip.txt").exists()


async def test_git_variables_of_the_caller_do_not_redirect_a_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process run by a git hook or `git rebase -x` has `GIT_DIR` set.

    Git obeys it before it looks at the directory it runs in, so a worktree
    command given it would act on the caller's repository and work tree.
    """
    repo = tmp_path / "repo"
    _init_repository(repo)
    (repo / "wip.txt").write_text("not committed\n", encoding="utf-8")
    branch = _git(["branch", "--show-current"], repo).strip()
    head = _git(["rev-parse", "HEAD"], repo).strip()
    workspace = LocalWorkspace(repo)

    with monkeypatch.context() as patched:
        patched.setenv("GIT_DIR", str(repo / ".git"))
        patched.setenv("GIT_WORK_TREE", str(repo))
        patched.setenv("GIT_INDEX_FILE", str(repo / ".git" / "index"))
        fork = await workspace.fork(kind="worktree", label="t1")
        await fork.write_file("new.txt", b"from the fork\n")
        result = await fork.conclude(description="my task")
        await workspace.aclose()

    assert result.ref == "tau-agent-t1"
    assert _git(["branch", "--show-current"], repo).strip() == branch
    assert _git(["rev-parse", "HEAD"], repo).strip() == head
    assert _git(["status", "--porcelain"], repo).split() == ["??", "wip.txt"]
    assert (repo / "wip.txt").read_text(encoding="utf-8") == "not committed\n"
    assert _git(["show", "tau-agent-t1:new.txt"], repo) == "from the fork\n"
    assert _git(["rev-parse", "tau-agent-t1^"], repo).strip() == head


def test_the_environment_of_a_git_command_says_who_commits_and_not_where() -> None:
    kept = git_environment(
        {
            "PATH": "/usr/bin",
            "GIT_DIR": "/elsewhere/.git",
            "GIT_WORK_TREE": "/elsewhere",
            "GIT_INDEX_FILE": "/elsewhere/.git/index",
            "GIT_COMMON_DIR": "/elsewhere/.git",
            "GIT_CONFIG_GLOBAL": "/elsewhere/config",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "user.name",
            "GIT_CONFIG_VALUE_0": "A",
            "GIT_SSH_COMMAND": "ssh -i key",
            "GIT_AUTHOR_NAME": "A",
            "GIT_COMMITTER_EMAIL": "c@example.com",
        }
    )

    assert kept == {
        "PATH": "/usr/bin",
        "GIT_CONFIG_GLOBAL": "/elsewhere/config",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "user.name",
        "GIT_CONFIG_VALUE_0": "A",
        "GIT_SSH_COMMAND": "ssh -i key",
        "GIT_AUTHOR_NAME": "A",
        "GIT_COMMITTER_EMAIL": "c@example.com",
    }


def test_the_variables_dropped_are_known_without_a_git_to_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_git(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("git")

    worktree_module._variables_of_a_place.cache_clear()
    monkeypatch.setattr(worktree_module.subprocess, "run", no_git)
    try:
        kept = git_environment(
            {"GIT_DIR": "/elsewhere/.git", "GIT_CONFIG_COUNT": "0", "HOME": "/h"}
        )
    finally:
        worktree_module._variables_of_a_place.cache_clear()

    assert kept == {"GIT_CONFIG_COUNT": "0", "HOME": "/h"}


async def test_a_fork_commits_as_the_identity_the_environment_configures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An identity may be given as `GIT_CONFIG_COUNT`, as CI systems do."""
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo)

    with monkeypatch.context() as patched:
        for name in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME"):
            patched.delenv(name, raising=False)
        patched.setenv("GIT_CONFIG_COUNT", "2")
        patched.setenv("GIT_CONFIG_KEY_0", "user.name")
        patched.setenv("GIT_CONFIG_VALUE_0", "From The Environment")
        patched.setenv("GIT_CONFIG_KEY_1", "user.email")
        patched.setenv("GIT_CONFIG_VALUE_1", "env@example.com")
        fork = await workspace.fork(kind="worktree", label="t1")
        await fork.write_file("new.txt", b"from the fork\n")
        result = await fork.conclude(description="my task")
        await workspace.aclose()

    assert result.ref == "tau-agent-t1"
    author = _git(["log", "-1", "--format=%an <%ae>", "tau-agent-t1"], repo).strip()
    assert author == "From The Environment <env@example.com>"


async def test_a_bad_label_is_refused_before_anything_is_made(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo)

    for label in ("a b~c", "../esc/x"):
        with pytest.raises(ValueError, match="cannot label a fork"):
            await workspace.fork(kind="worktree", label=label)

    assert _git(["worktree", "list"], repo).count("\n") == 1
    assert not (tmp_path / "esc").exists()
    await workspace.aclose()


async def test_a_cancelled_fork_leaves_no_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repository(repo)
    workspace = LocalWorkspace(repo)
    started = threading.Event()
    go_on = threading.Event()
    made: list[Path] = []
    create = local_module.create_worktree

    def slow_create(root: Path, label: str) -> object:
        started.set()
        go_on.wait(timeout=10)
        worktree = create(root, label)
        assert worktree is not None
        made.append(worktree.path)
        return worktree

    monkeypatch.setattr(local_module, "create_worktree", slow_create)
    forking = asyncio.ensure_future(workspace.fork(kind="worktree", label="t1"))
    await asyncio.to_thread(started.wait, 10)

    forking.cancel()
    await asyncio.sleep(0)
    go_on.set()

    with pytest.raises(asyncio.CancelledError):
        await forking
    assert made and not made[0].exists()
    assert "tau-agent" not in _git(["worktree", "list"], repo)
    await workspace.aclose()


async def test_a_fork_whose_commit_fails_keeps_its_worktree(tmp_path: Path) -> None:
    """`--no-verify` skips two hooks. `prepare-commit-msg` is not one of them."""
    repo = tmp_path / "repo"
    _init_repository(repo)
    hook = repo / ".git" / "hooks" / "prepare-commit-msg"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\necho refused by the hook >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    workspace = LocalWorkspace(repo)
    fork = await workspace.fork(kind="worktree", label="t1")
    fork_root = Path((await fork.info()).root)
    await fork.write_file("new.txt", b"work\n")

    with pytest.raises(ForkNotSavedError, match="git commit failed") as raised:
        await fork.conclude(description="my task")

    assert raised.value.kept_at == str(fork_root)
    assert "refused by the hook" in str(raised.value)
    assert (fork_root / "new.txt").read_bytes() == b"work\n"
    # The fork is closed and the same error is its answer from now on.
    with pytest.raises(WorkspaceClosedError):
        await fork.exec(ExecSpec(command="true"), ListSink())
    with pytest.raises(ForkNotSavedError):
        await fork.conclude(description="again")
    # Neither discarding it nor closing its parent removes the work.
    await fork.discard()
    await workspace.aclose()
    assert (fork_root / "new.txt").read_bytes() == b"work\n"
    assert _git(["branch", "--list", "tau-agent-*"], repo).strip() == ""
    _git(["worktree", "remove", "--force", str(fork_root)], repo)


async def test_replace_file_keeps_the_link_and_the_mode(tmp_path: Path) -> None:
    target = tmp_path / "actual.md"
    target.write_text("Original.\n", encoding="utf-8")
    target.chmod(0o640)
    link = tmp_path / "AGENTS.md"
    link.symlink_to(target.name)
    workspace = LocalWorkspace(tmp_path)

    await workspace.replace_file("AGENTS.md", b"Updated.\n", expected=b"Original.\n")

    assert link.is_symlink()
    assert link.read_text(encoding="utf-8") == "Updated.\n"
    assert target.stat().st_mode & 0o777 == 0o640
    assert not tuple(tmp_path.glob(f".{target.name}.*.tmp"))


async def test_replace_file_refuses_a_file_with_no_write_bit(tmp_path: Path) -> None:
    target = tmp_path / "AGENTS.md"
    target.write_text("Original.\n", encoding="utf-8")
    target.chmod(0o444)
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(PermissionError):
        await workspace.replace_file("AGENTS.md", b"Updated.\n", expected=b"Original.\n")

    assert target.read_text(encoding="utf-8") == "Original.\n"
    assert not tuple(tmp_path.glob(f".{target.name}.*.tmp"))


async def test_replace_file_that_cannot_move_its_copy_leaves_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "AGENTS.md"
    target.write_bytes(b"Original.\n")

    def fail_replace(source: str | Path, destination: str | Path) -> None:
        del source, destination
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(OSError, match="replace failure"):
        await workspace.replace_file("AGENTS.md", b"Updated.\n", expected=b"Original.\n")

    assert target.read_bytes() == b"Original.\n"
    assert not tuple(tmp_path.glob(f".{target.name}.*.tmp"))


async def test_a_scratch_dir_made_as_the_exec_is_cancelled_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = LocalWorkspace(tmp_path / "root", state_dir=tmp_path / "state")
    (tmp_path / "root").mkdir()
    made = threading.Event()
    real = LocalWorkspace._make_scratch

    def slow(self: LocalWorkspace, path: Path) -> None:
        real(self, path)
        made.set()
        sleep(0.3)

    monkeypatch.setattr(LocalWorkspace, "_make_scratch", slow)
    starting = asyncio.create_task(
        workspace.exec(ExecSpec(command="true", scratch=True), ListSink())
    )
    while not made.is_set():
        await asyncio.sleep(0.01)

    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    await workspace.aclose()

    assert list((tmp_path / "state" / "scratch").iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="pids are asked about on POSIX only")
async def test_the_first_scratch_dir_clears_those_of_processes_that_are_gone(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / "state" / "scratch"
    gone = subprocess.Popen(["true"])
    gone.wait()
    left = scratch / f"exec-{gone.pid}-0a1b"
    live = scratch / f"exec-{os.getppid()}-0a1b"
    other = scratch / "not-a-scratch-dir"
    for directory in (left, live, other):
        directory.mkdir(parents=True)
    workspace = LocalWorkspace(tmp_path, state_dir=tmp_path / "state")

    try:
        output, _ = await run(workspace, ExecSpec(command='printf "%s" "$TMPDIR"', scratch=True))
    finally:
        await workspace.aclose()

    assert sorted(path.name for path in scratch.iterdir()) == sorted([live.name, other.name])
    assert not Path(output.decode()).exists()
