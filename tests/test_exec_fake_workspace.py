"""`FakeWorkspace` beyond the shared contract: its script and its test helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tau_exec import (
    ExecSpec,
    ExecStatus,
    ForkDiscardedError,
    ForkNotSavedError,
    JobSpec,
    KillHow,
    ListSink,
    OutputStreamError,
    Process,
    Sink,
    run,
)
from tau_exec.testing import (
    FAKE_HOME,
    FAKE_ROOT,
    FakeExecResult,
    FakeFork,
    FakeWorkspace,
    UnscriptedCommandError,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_the_fake_root_does_not_exist_on_the_host() -> None:
    workspace = FakeWorkspace({"notes.txt": "hello"})
    info = await workspace.info()

    assert info.root == FAKE_ROOT
    assert not Path(info.root).exists()
    assert info.home is not None
    assert not Path(info.home).exists()
    assert not Path(info.state_dir).exists()
    with pytest.raises(FileNotFoundError):
        (Path(info.root) / "notes.txt").read_text(encoding="utf-8")


async def test_seeded_files_are_readable_and_assertable() -> None:
    workspace = FakeWorkspace({"src/app.py": "print()\n", "raw.bin": b"\x00\x01"})
    workspace.add_file("later.txt", "added")
    workspace.add_dir("empty")

    assert (await workspace.read_file("src/app.py")).data == b"print()\n"
    assert workspace.file_bytes("raw.bin") == b"\x00\x01"
    assert workspace.file_bytes(f"{FAKE_ROOT}/later.txt") == b"added"
    assert list(await workspace.list_dir("empty")) == []


async def test_paths_keep_their_dot_dot_as_a_real_directory_would() -> None:
    workspace = FakeWorkspace({"src/app.py": "x"})

    stat = await workspace.stat("src/../src/./app.py")

    assert stat is not None
    assert stat.path == f"{FAKE_ROOT}/src/../src/app.py"
    assert workspace.file_bytes("src/../src/app.py") == b"x"


async def test_the_home_directory_is_there_and_no_other_user_has_one() -> None:
    workspace = FakeWorkspace()
    workspace.add_file("~/.config/tool.toml", "a = 1\n")

    home = await workspace.stat("~")

    assert home is not None
    assert (home.path, home.kind) == (FAKE_HOME, "dir")
    assert (await workspace.read_file(f"{FAKE_HOME}/.config/tool.toml")).data == b"a = 1\n"
    with pytest.raises(FileNotFoundError):
        await workspace.stat("~someone/notes.txt")


async def test_seeding_below_a_file_is_refused() -> None:
    workspace = FakeWorkspace({"plain.txt": "x"})

    with pytest.raises(NotADirectoryError):
        workspace.add_file("plain.txt/a/b.txt")
    with pytest.raises(NotADirectoryError):
        workspace.add_dir("plain.txt/a")


async def test_a_later_write_has_a_later_mtime() -> None:
    workspace = FakeWorkspace()

    first = await workspace.write_file("a.txt", b"1")
    second = await workspace.write_file("a.txt", b"2")

    assert second.mtime_ns > first.mtime_ns


async def test_an_unscripted_command_fails_the_test() -> None:
    workspace = FakeWorkspace()

    with pytest.raises(UnscriptedCommandError, match="git status"):
        await run(workspace, ExecSpec(command="git status"))


async def test_exec_calls_are_recorded() -> None:
    workspace = FakeWorkspace()
    workspace.script("make", output="built\n")
    spec = ExecSpec(command="make", timeout=5, env={"V": "1"})

    output, status = await run(workspace, spec)

    assert output == b"built\n"
    assert isinstance(status, ExecStatus)
    assert workspace.exec_calls == [spec]


async def test_a_script_may_be_a_function_of_the_spec() -> None:
    workspace = FakeWorkspace()
    workspace.script(["cat"], lambda spec: FakeExecResult(output=spec.stdin or b""))

    output, _status = await run(workspace, ExecSpec(argv=["cat"], stdin=b"piped"))

    assert output == b"piped"


async def test_which_knows_only_the_programs_it_was_given() -> None:
    workspace = FakeWorkspace(programs={"git": "/usr/bin/git"})

    assert await workspace.which(["git", "rg"]) == {"git": "/usr/bin/git", "rg": None}
    assert await workspace.which(["/usr/bin/git", "/usr/bin/rg"]) == {
        "/usr/bin/git": "/usr/bin/git",
        "/usr/bin/rg": None,
    }


async def test_a_program_can_be_added_to_the_tree_and_to_the_path() -> None:
    workspace = FakeWorkspace()
    workspace.add_program("scripts/lint")
    workspace.add_program("scripts/fmt", name="fmt")

    assert await workspace.which(["scripts/lint", "lint", "fmt"]) == {
        "scripts/lint": f"{FAKE_ROOT}/scripts/lint",
        "lint": None,
        "fmt": f"{FAKE_ROOT}/scripts/fmt",
    }


async def test_a_script_function_fails_the_wait_when_its_sink_does() -> None:
    class FullSink(ListSink[bytes]):
        async def put(self, item: bytes) -> None:
            raise OSError("disk full")

    workspace = FakeWorkspace()
    workspace.script("make", output="built\n")
    sink = FullSink()

    process = await workspace.exec(ExecSpec(command="make"), sink)
    with pytest.raises(OSError, match="disk full"):
        await process.wait()
    await workspace.aclose()

    assert (sink.ended, sink.error) == (True, "disk full")


async def test_run_refuses_output_whose_stream_ended_with_an_error() -> None:
    class Finished:
        async def wait(self) -> ExecStatus:
            return ExecStatus(exit_code=0, timed_out=False, killed=False, duration_seconds=0.0)

        async def kill(self, *, how: KillHow = "kill") -> None:
            return None

    class CutShort(FakeWorkspace):
        async def exec(self, spec: ExecSpec, output: Sink[bytes]) -> Process:
            await output.put(b"partial")
            await output.end(error="connection lost")
            return Finished()

    with pytest.raises(OutputStreamError, match="connection lost"):
        await run(CutShort(), ExecSpec(command="make"))


async def test_info_reports_the_configured_shell() -> None:
    info = await FakeWorkspace(shell=None, shell_is_bash=False, home=None).info()

    assert (info.shell, info.shell_is_bash, info.home) == (None, False, None)
    assert info.placement == "in_process"


def test_an_exec_spec_names_exactly_one_thing_to_run() -> None:
    with pytest.raises(ValueError):
        ExecSpec()
    with pytest.raises(ValueError):
        ExecSpec(command="ls", argv=["ls"])
    with pytest.raises(ValueError):
        ExecSpec(argv=[])
    with pytest.raises(ValueError):
        ExecSpec(command="ls", timeout=-1)
    with pytest.raises(ValueError):
        ExecSpec(command="ls", timeout=0)


async def test_a_job_is_a_scripted_argv() -> None:
    workspace = FakeWorkspace()
    workspace.script(("make", "all"), output="built\n", exit_code=2)

    job = await workspace.start_job(JobSpec(label="build", argv=("make", "all"), owner="s1"))

    done = await job.info()
    assert (done.status, done.exit_code, done.outcome) == ("done", 2, "exited")
    assert (await job.tail(start=0, max_bytes=100)).data == b"built\n"
    assert [started.spec.owner for started in workspace.jobs] == ["s1"]
    with pytest.raises(UnscriptedCommandError):
        await workspace.start_job(JobSpec(label="x", argv=("make", "none")))


async def test_a_test_ends_a_job_that_hangs() -> None:
    workspace = FakeWorkspace()
    workspace.script(("serve",), output="up\n", hangs=True)
    await workspace.start_job(JobSpec(label="server", argv=("serve",)))
    (job,) = workspace.jobs

    assert (await job.info()).status == "running"
    waiting = asyncio.ensure_future(job.wait())
    await asyncio.sleep(0)
    job.finish(1, output="down\n")

    done = await waiting
    assert done is not None
    assert (done.status, done.exit_code, done.outcome) == ("done", 1, "exited")
    assert (await job.tail(start=0, max_bytes=100)).data == b"up\ndown\n"
    # Over is over: a second ending changes nothing.
    job.finish(0)
    assert (await job.info()).exit_code == 1


async def test_a_fake_fork_told_not_to_save_fails_as_a_workspace_would() -> None:
    workspace = FakeWorkspace({"a.txt": "a"}, forkable=True)
    fork = await workspace.fork(kind="worktree", label="t1")
    assert isinstance(fork, FakeFork)
    fork.save_fails = True

    with pytest.raises(ForkNotSavedError) as raised:
        await fork.conclude(description="my task")

    assert raised.value.kept_at == (await fork.info()).root
    with pytest.raises(ForkNotSavedError):
        await fork.conclude(description="again")
    await fork.discard()
    assert not fork.discarded
    assert workspace.fork_refs == {}


async def test_a_fake_fork_its_parent_ended_cannot_be_concluded() -> None:
    workspace = FakeWorkspace({"a.txt": "a"}, forkable=True)
    fork = await workspace.fork(kind="worktree", label="t1")
    child = await fork.fork(kind="worktree", label="t2")
    await child.write_file("b.txt", b"b")

    await fork.conclude(description="parent")

    with pytest.raises(ForkDiscardedError):
        await child.conclude(description="child")
