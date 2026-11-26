"""What every `Workspace` implementation must do, checked against each of them.

Each test takes a `Subject`: a workspace and the few facts about it a test
cannot learn through the interface. Add an implementation by adding a factory to
`SUBJECTS`; the whole suite then runs against it.

The same suite runs against `RemoteWorkspace`, over a socketpair and over a
link in memory, serving each of the others: what is true of a workspace is true
of it from across a connection. It runs against `LocalProcessWorkspace` too, a
local workspace in a `tau-exec` process of its own (the `local_process`
placement), as a session gets it.

Symbolic links are not here. `FakeWorkspace` has none, so the cases that need
them are with the implementations that do (`test_exec_local_workspace.py`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import os
import shutil
import signal
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pytest

from tau_exec import (
    ExecSpec,
    FileChangedError,
    ForkDiscardedError,
    ForkUnavailableError,
    Job,
    JobInfo,
    JobNotFoundError,
    JobSpec,
    ListSink,
    LocalWorkspace,
    Process,
    TextEdit,
    ToolInputError,
    Workspace,
    WorkspaceClosedError,
    WsPath,
    run,
    run_split,
)
from tau_exec.daemon import WorkspaceOptions
from tau_exec.launcher import LocalProcessWorkspace, launch_local_process
from tau_exec.line_anchors import anchored_rows
from tau_exec.remote import WORKSPACE, RemoteWorkspace, WorkspaceServer
from tau_exec.testing import FAKE_ROOT, FakeExecResult, FakeWorkspace
from tau_wire import Acceptor, Served, connect, memory_link_pair, socketpair_links

# Commands the exec cases run. A fake has them scripted; a real one runs them.
PRINT_HELLO = "printf hello"
EXIT_THREE = "printf failing; exit 3"
RUN_FOREVER = "printf started; sleep 30"
PRINT_ARGV = ("printf", "%s", "from argv")
# These four show how a command was run, so a fake answers them from the spec.
PRINT_CWD = "pwd"
PRINT_ADDED_VARIABLE = 'printf "%s" "$TAU_EXEC_ADDED"'
COPY_STDIN = ("cat",)
PRINT_ON_BOTH_STREAMS = "echo out; echo err >&2"
PRINT_HOME = 'printf "%s" "${HOME-unset}"'
# Processes left in the background, the first holding the command's output.
LEAVE_A_CHILD_HOLDING_OUTPUT = "sleep 60 & echo $!"
LEAVE_A_CHILD = "sleep 60 >/dev/null 2>&1 & echo $!"
PRINT_TMPDIR = 'printf "%s" "$TMPDIR"; test -d "$TMPDIR" && touch "$TMPDIR/made" && printf " ok"'
PRINT_TMPDIR_FOREVER = 'printf "%s" "$TMPDIR"; sleep 30'
# A child that leaves the group and holds the output open past the exit.
LEAVE_A_CHILD_OUTSIDE_THE_GROUP = "setsid sleep 3 & exit 0"
LEAVE_A_CHILD_PRINTING_ON_BOTH = "sleep 60 & echo out; echo err >&2"
# What the job cases run. A job is an argv, never a shell's command line.
JOB_HELLO = ("sh", "-c", PRINT_HELLO)
JOB_EXIT_THREE = ("sh", "-c", EXIT_THREE)
JOB_RUN_FOREVER = ("sh", "-c", RUN_FOREVER)
JOB_PRINT_CWD = ("pwd",)
JOB_PRINT_ADDED_VARIABLE = ("sh", "-c", PRINT_ADDED_VARIABLE)
JOB_PRINT_MUCH = ("sh", "-c", "printf 0123456789; sleep 30")

JOB_PRINT_CWD_IN_FORK = ("pwd", "-P")


def _prints_cwd(spec: ExecSpec) -> FakeExecResult:
    return FakeExecResult(f"{spec.cwd or ''}\n".encode())


@dataclass(frozen=True, slots=True)
class Subject:
    workspace: Workspace
    known_program: str
    """A program `which` must find."""
    add_program: Callable[[str], None]
    """Put a runnable program at a path relative to the root."""
    aclose: Callable[[], Awaitable[None]] | None = None
    """Take down what the subject stands on, after its workspace is closed."""
    runs_processes: bool = True
    """Whether a command is a real process of this machine, one that can leave
    others behind and see its environment."""


def _prints_home(spec: ExecSpec) -> FakeExecResult:
    env = spec.env or {}
    if "HOME" in env:
        return FakeExecResult(env["HOME"].encode())
    return FakeExecResult(b"unset" if "HOME" in spec.unset else b"/home/fake")


def fake_subject(tmp_path: Path) -> Subject:
    workspace = FakeWorkspace(programs={"sh": "/bin/sh"})
    workspace.script(PRINT_HELLO, output="hello")
    workspace.script(EXIT_THREE, output="failing", exit_code=3)
    workspace.script(RUN_FOREVER, output="started", hangs=True)
    workspace.script(PRINT_ARGV, output="from argv")
    workspace.script(
        PRINT_CWD,
        lambda spec: FakeExecResult(f"{PurePosixPath(FAKE_ROOT) / (spec.cwd or '')}\n".encode()),
    )
    workspace.script(
        PRINT_ADDED_VARIABLE,
        lambda spec: FakeExecResult((spec.env or {}).get("TAU_EXEC_ADDED", "").encode()),
    )
    workspace.script(COPY_STDIN, lambda spec: FakeExecResult(spec.stdin or b""))
    workspace.script(PRINT_ON_BOTH_STREAMS, FakeExecResult(b"out\n", stderr=b"err\n"))
    workspace.script(PRINT_HOME, _prints_home)
    workspace.script(JOB_HELLO, output="hello")
    workspace.script(JOB_EXIT_THREE, output="failing", exit_code=3)
    workspace.script(JOB_RUN_FOREVER, output="started", hangs=True)
    workspace.script(
        JOB_PRINT_CWD,
        lambda spec: FakeExecResult(f"{PurePosixPath(FAKE_ROOT) / (spec.cwd or '')}\n".encode()),
    )
    workspace.script(
        JOB_PRINT_ADDED_VARIABLE,
        lambda spec: FakeExecResult((spec.env or {}).get("TAU_EXEC_ADDED", "").encode()),
    )
    workspace.script(JOB_PRINT_MUCH, output="0123456789", hangs=True)
    return Subject(
        workspace, known_program="sh", add_program=workspace.add_program, runs_processes=False
    )


def local_subject(tmp_path: Path) -> Subject:
    root = tmp_path / "project"
    root.mkdir()
    # A watch that reads the registry often, so the cases need not wait for it.
    workspace = LocalWorkspace(root, state_dir=tmp_path / "state", jobs_watch_seconds=0.05)

    def add_program(path: str) -> None:
        program = root / path
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_bytes(b"#!/bin/sh\n")
        program.chmod(0o755)

    return Subject(
        workspace, known_program="sh" if os.name == "posix" else "cmd", add_program=add_program
    )


async def process_subject(tmp_path: Path) -> Subject:
    """A local workspace in a daemon of its own, as `--workspace local-process` makes it."""
    local = local_subject(tmp_path)
    await local.workspace.aclose()
    workspace = await launch_local_process(
        WorkspaceOptions(
            root=WsPath(str(tmp_path / "project")),
            state_dir=WsPath(str(tmp_path / "state")),
            jobs_watch_seconds=0.05,
        ),
        log_file=tmp_path / "exec.log",
    )
    return Subject(workspace, local.known_program, local.add_program)


async def over_a_connection(
    served: Workspace, link: str
) -> tuple[Workspace, Callable[[], Awaitable[None]]]:
    """`served`, reached over a connection on that kind of link, and what takes it down."""
    near, far = memory_link_pair() if link == MEMORY else await socketpair_links()
    acceptor = Acceptor(
        version="test",
        roots={WORKSPACE.name: lambda _: Served(WorkspaceServer(served), WORKSPACE)},
    )
    await acceptor.accept(far)
    connection, stub = await connect(near, version="test", want=WORKSPACE)

    async def aclose() -> None:
        await connection.aclose()
        await acceptor.aclose()
        await served.aclose()

    return RemoteWorkspace(stub), aclose


async def remote_subject(served: Subject, link: str) -> Subject:
    """The subject's workspace, reached over a connection on that kind of link."""
    workspace, aclose = await over_a_connection(served.workspace, link)
    return Subject(
        workspace, served.known_program, served.add_program, aclose, served.runs_processes
    )


SUBJECTS: dict[str, Callable[[Path], Subject]] = {"fake": fake_subject, "local": local_subject}
# Run as they are, not again over a connection: they are reached over one already.
PLACED: dict[str, Callable[[Path], Awaitable[Subject]]] = {"process": process_subject}
REMOTE = "remote-"
MEMORY = "memory-"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(
    params=[
        *sorted(SUBJECTS),
        *(link + name for link in (REMOTE, MEMORY) for name in sorted(SUBJECTS)),
        *sorted(PLACED),
    ]
)
async def subject(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Subject]:
    name: str = request.param
    link, _, kind = name.rpartition("-")
    made = await PLACED[kind](tmp_path) if kind in PLACED else SUBJECTS[kind](tmp_path)
    if link:
        made = await remote_subject(made, link + "-")
    yield made
    await made.workspace.aclose()
    if made.aclose is not None:
        await made.aclose()


@pytest.fixture
def workspace(subject: Subject) -> Workspace:
    return subject.workspace


def handles_outlive_it(workspace: Workspace) -> None:
    """Skip a case that uses a workspace's handles after closing the workspace.

    Closing a `LocalProcessWorkspace` ends its daemon and the connection to it,
    and every handle it gave out with them; `test_exec_launcher.py` checks
    from outside what closing it ends.
    """
    if isinstance(workspace, LocalProcessWorkspace):
        pytest.skip("closing this workspace ends its process, and the handles it gave out")


def fake_repository(tmp_path: Path) -> Workspace:
    workspace = FakeWorkspace({"README.md": "hello\n"}, forkable=True)
    workspace.script(PRINT_HELLO, output="hello")
    workspace.script(RUN_FOREVER, output="started", hangs=True)
    workspace.script(JOB_PRINT_CWD_IN_FORK, _prints_cwd)
    return workspace


def local_repository(tmp_path: Path) -> Workspace:
    root = tmp_path / "repository"
    root.mkdir()
    (root / "README.md").write_text("hello\n", encoding="utf-8")
    for arguments in (
        ["init", "-q"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "Test"],
        ["add", "-A"],
        ["commit", "-q", "-m", "init"],
    ):
        subprocess.run(["git", *arguments], cwd=root, check=True)
    return LocalWorkspace(root, state_dir=tmp_path / "state")


async def process_repository(tmp_path: Path) -> Workspace:
    await local_repository(tmp_path).aclose()
    return await launch_local_process(
        WorkspaceOptions(
            root=WsPath(str(tmp_path / "repository")), state_dir=WsPath(str(tmp_path / "state"))
        ),
        log_file=tmp_path / "exec.log",
    )


# A workspace whose root is a git repository with one commit, holding README.md.
REPOSITORIES: dict[str, Callable[[Path], Workspace]] = {
    "fake": fake_repository,
    "local": local_repository,
}
PLACED_REPOSITORIES: dict[str, Callable[[Path], Awaitable[Workspace]]] = {
    "process": process_repository
}


@pytest.fixture(
    params=[
        *sorted(REPOSITORIES),
        *(link + name for link in (REMOTE, MEMORY) for name in sorted(REPOSITORIES)),
        *sorted(PLACED_REPOSITORIES),
    ]
)
async def repository(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Workspace]:
    name: str = request.param
    link, _, kind = name.rpartition("-")
    made = (
        await PLACED_REPOSITORIES[kind](tmp_path)
        if kind in PLACED_REPOSITORIES
        else REPOSITORIES[kind](tmp_path)
    )
    if not link:
        yield made
        await made.aclose()
        return
    remote, aclose = await over_a_connection(made, link + "-")
    yield remote
    await remote.aclose()
    await aclose()


pytestmark = pytest.mark.anyio


# -- info ---------------------------------------------------------------------


async def test_info_names_an_absolute_root_that_is_a_directory(workspace: Workspace) -> None:
    info = await workspace.info()

    assert info.root.startswith("/") or info.root[1:3] == ":\\"
    root = await workspace.stat(info.root)
    assert root is not None
    assert root.kind == "dir"
    assert info.workspace_id
    assert info == await workspace.info()


async def test_state_dir_is_outside_the_root(workspace: Workspace) -> None:
    info = await workspace.info()

    assert info.state_dir != info.root
    assert not info.state_dir.startswith(info.root + "/")


# -- stat ---------------------------------------------------------------------


async def test_stat_of_a_missing_path_is_none(workspace: Workspace) -> None:
    assert await workspace.stat("missing.txt") is None
    assert await workspace.stat("missing/deeper.txt") is None


async def test_stat_describes_files_and_directories(workspace: Workspace) -> None:
    await workspace.write_file("pkg/module.py", b"x = 1\n")

    file = await workspace.stat("pkg/module.py")
    directory = await workspace.stat("pkg")

    assert file is not None
    assert (file.kind, file.size) == ("file", 6)
    assert directory is not None
    assert directory.kind == "dir"


async def test_a_revision_marks_a_file_written_again(workspace: Workspace) -> None:
    first = await workspace.write_file("notes.txt", b"one")
    again = await workspace.stat("notes.txt")
    assert again is not None
    if first.revision is None:
        # This workspace cannot tell, and says so every time.
        assert again.revision is None
        return
    # The same until the file changes, and through the listing of its directory.
    assert again.revision == first.revision
    assert [entry.revision for entry in await workspace.list_dir(".")] == [first.revision]

    second = await workspace.write_file("notes.txt", b"two")

    assert second.revision != first.revision


async def test_relative_paths_resolve_against_the_root(workspace: Workspace) -> None:
    root = (await workspace.info()).root
    written = await workspace.write_file("notes.txt", b"hi")

    by_absolute_path = await workspace.stat(written.path)

    assert written.path not in ("notes.txt", "")
    assert written.path.startswith(root)
    assert by_absolute_path == await workspace.stat("notes.txt")
    assert by_absolute_path is not None


async def test_replace_file_writes_over_the_contents_it_was_shown(workspace: Workspace) -> None:
    await workspace.write_file("notes.md", b"Original.\n")

    replaced = await workspace.replace_file("notes.md", b"Updated.\n", expected=b"Original.\n")

    assert (replaced.kind, replaced.size) == ("file", 9)
    assert (await workspace.read_file("notes.md")).data == b"Updated.\n"


async def test_replace_file_refuses_contents_it_was_not_shown(workspace: Workspace) -> None:
    await workspace.write_file("notes.md", b"Changed since.\n")

    with pytest.raises(FileChangedError, match="reopen before saving"):
        await workspace.replace_file("notes.md", b"Updated.\n", expected=b"Original.\n")

    assert (await workspace.read_file("notes.md")).data == b"Changed since.\n"


async def test_replace_file_does_not_create_a_file(workspace: Workspace) -> None:
    with pytest.raises(FileNotFoundError):
        await workspace.replace_file("missing.md", b"Updated.\n", expected=b"")

    assert await workspace.stat("missing.md") is None


async def test_a_path_below_a_file_is_missing_not_an_error(workspace: Workspace) -> None:
    await workspace.write_file("plain.txt", b"hi")

    assert await workspace.stat("plain.txt/child") is None


async def test_a_path_through_a_file_is_not_a_directory(workspace: Workspace) -> None:
    await workspace.write_file("plain.txt", b"hi")

    assert await workspace.stat("plain.txt/a/b") is None
    with pytest.raises(NotADirectoryError):
        await workspace.read_file("plain.txt/a/b")
    with pytest.raises(NotADirectoryError):
        await workspace.write_file("plain.txt/a/b", b"x")
    with pytest.raises(NotADirectoryError):
        await workspace.write_file("plain.txt/a/b", b"x", create_parents=False)
    with pytest.raises(NotADirectoryError):
        await workspace.list_dir("plain.txt/a/b")
    assert await workspace.read_files(["plain.txt/a/b"], max_bytes_each=4) == [None]
    assert await workspace.glob("*", root="plain.txt/a") == []
    assert (await workspace.read_file("plain.txt")).data == b"hi"


async def test_dot_dot_is_kept_in_the_path_and_followed_by_the_executor(
    workspace: Workspace,
) -> None:
    root = (await workspace.info()).root
    await workspace.write_file("top.py", b"x")
    await workspace.write_file("pkg/inner.py", b"")

    found = await workspace.stat("pkg/../top.py")
    tidied = await workspace.stat("./pkg/")
    written = await workspace.write_file("pkg/../other.py", b"y")

    assert found is not None
    assert (found.path, found.kind) == (f"{root}/pkg/../top.py", "file")
    assert tidied is not None
    assert tidied.path == f"{root}/pkg"
    assert written.path == f"{root}/pkg/../other.py"
    assert (await workspace.read_file("other.py")).data == b"y"
    assert (await workspace.read_file("pkg/./../top.py")).data == b"x"
    assert [entry.path for entry in await workspace.list_dir("pkg/..")] == [
        f"{root}/pkg/../other.py",
        f"{root}/pkg/../pkg",
        f"{root}/pkg/../top.py",
    ]
    assert await workspace.glob("t*.py", root="pkg/..") == [f"{root}/pkg/../top.py"]


async def test_dot_dot_needs_the_directory_it_steps_out_of(workspace: Workspace) -> None:
    await workspace.write_file("top.py", b"x")

    assert await workspace.stat("missing/../top.py") is None
    assert await workspace.stat("top.py/../top.py") is None
    with pytest.raises(FileNotFoundError):
        await workspace.read_file("missing/../top.py")
    with pytest.raises(NotADirectoryError):
        await workspace.read_file("top.py/../top.py")


async def test_tilde_names_the_home_directory(workspace: Workspace) -> None:
    home = (await workspace.info()).home
    if home is None:
        pytest.skip("this workspace has no home directory")
    if await workspace.stat(home) is None:
        assert await workspace.stat("~") is None
        return

    at_tilde = await workspace.stat("~")

    assert at_tilde is not None
    assert at_tilde.path == home


async def test_the_home_of_an_unknown_user_is_not_found(workspace: Workspace) -> None:
    with pytest.raises(FileNotFoundError):
        await workspace.stat("~no-such-user-here/notes.txt")
    with pytest.raises(FileNotFoundError):
        await workspace.read_file("~no-such-user-here/notes.txt")
    with pytest.raises(FileNotFoundError):
        await workspace.write_file("~no-such-user-here/notes.txt", b"x")
    with pytest.raises(FileNotFoundError):
        # Not a file that is missing, which would be all right, but a path
        # that leads nowhere.
        await workspace.remove_file("~no-such-user-here/notes.txt", missing_ok=True)
    unread = await workspace.read_files(["~no-such-user-here/notes.txt"], max_bytes_each=4)
    assert unread == [None]


# -- write and read -----------------------------------------------------------


async def test_a_written_file_reads_back_whole(workspace: Workspace) -> None:
    data = b"first\nsecond\n\x00\xff"

    stat = await workspace.write_file("data.bin", data)
    chunk = await workspace.read_file("data.bin")

    assert (stat.kind, stat.size) == ("file", len(data))
    assert chunk.data == data
    assert (chunk.offset, chunk.total_size, chunk.eof) == (0, len(data), True)


async def test_bytes_that_are_not_text_come_back_unchanged(workspace: Workspace) -> None:
    # A byte-order mark, a byte that is not UTF-8, and both kinds of line end.
    data = b"\xef\xbb\xbfcaf\xe9\r\nnext\n\rlast"

    stat = await workspace.write_file("latin.txt", data)

    assert stat.size == len(data)
    assert (await workspace.read_file("latin.txt")).data == data
    assert (await workspace.read_file("latin.txt", offset=3, limit=4)).data == b"caf\xe9"


async def test_write_replaces_what_was_there(workspace: Workspace) -> None:
    await workspace.write_file("data.txt", b"a much longer first version")
    await workspace.write_file("data.txt", b"short")

    assert (await workspace.read_file("data.txt")).data == b"short"


async def test_write_creates_parent_directories_by_default(workspace: Workspace) -> None:
    await workspace.write_file("a/b/c.txt", b"deep")

    parent = await workspace.stat("a/b")
    assert parent is not None
    assert parent.kind == "dir"


async def test_write_without_create_parents_needs_the_directory(workspace: Workspace) -> None:
    with pytest.raises(FileNotFoundError):
        await workspace.write_file("absent/c.txt", b"x", create_parents=False)

    assert await workspace.stat("absent") is None


async def test_write_without_create_parents_into_a_directory_that_exists(
    workspace: Workspace,
) -> None:
    await workspace.write_file("pkg/first.txt", b"")

    stat = await workspace.write_file("pkg/second.txt", b"x", create_parents=False)

    assert (stat.kind, stat.size) == ("file", 1)
    assert (await workspace.read_file("pkg/second.txt")).data == b"x"


async def test_write_onto_a_directory_is_refused(workspace: Workspace) -> None:
    await workspace.write_file("pkg/module.py", b"")

    with pytest.raises(IsADirectoryError):
        await workspace.write_file("pkg", b"x")


async def test_write_below_a_file_is_refused(workspace: Workspace) -> None:
    await workspace.write_file("plain.txt", b"hi")

    with pytest.raises(NotADirectoryError):
        await workspace.write_file("plain.txt/child.txt", b"x")
    with pytest.raises(NotADirectoryError):
        await workspace.write_file("plain.txt/child.txt", b"x", create_parents=False)


async def test_remove_file_removes_a_file(workspace: Workspace) -> None:
    await workspace.write_file("pkg/gone.txt", b"bye")
    await workspace.write_file("pkg/kept.txt", b"stay")

    assert await workspace.remove_file("pkg/gone.txt") is None

    assert await workspace.stat("pkg/gone.txt") is None
    with pytest.raises(FileNotFoundError):
        await workspace.read_file("pkg/gone.txt")
    assert (await workspace.read_file("pkg/kept.txt")).data == b"stay"


async def test_remove_file_of_nothing_raises_unless_that_is_all_right(
    workspace: Workspace,
) -> None:
    with pytest.raises(FileNotFoundError):
        await workspace.remove_file("missing.txt")
    with pytest.raises(FileNotFoundError):
        await workspace.remove_file("absent/missing.txt")

    await workspace.remove_file("missing.txt", missing_ok=True)
    await workspace.remove_file("absent/missing.txt", missing_ok=True)


async def test_remove_file_leaves_a_directory_alone(workspace: Workspace) -> None:
    await workspace.write_file("pkg/module.py", b"")
    await workspace.write_file("empty/placeholder", b"")
    await workspace.remove_file("empty/placeholder")

    for path in ("pkg", "empty"):
        with pytest.raises(IsADirectoryError):
            await workspace.remove_file(path)
        with pytest.raises(IsADirectoryError):
            await workspace.remove_file(path, missing_ok=True)
        stat = await workspace.stat(path)
        assert stat is not None
        assert stat.kind == "dir"
    assert (await workspace.read_file("pkg/module.py")).data == b""


async def test_remove_file_below_a_file_is_refused(workspace: Workspace) -> None:
    await workspace.write_file("plain.txt", b"hi")

    with pytest.raises(NotADirectoryError):
        await workspace.remove_file("plain.txt/child.txt")
    with pytest.raises(NotADirectoryError):
        await workspace.remove_file("plain.txt/child.txt", missing_ok=True)
    assert (await workspace.read_file("plain.txt")).data == b"hi"


async def test_read_returns_the_requested_window(workspace: Workspace) -> None:
    await workspace.write_file("digits.txt", b"0123456789")

    middle = await workspace.read_file("digits.txt", offset=2, limit=3)
    tail = await workspace.read_file("digits.txt", offset=7)
    exact = await workspace.read_file("digits.txt", offset=7, limit=3)
    past = await workspace.read_file("digits.txt", offset=50, limit=3)
    at_end = await workspace.read_file("digits.txt", offset=10)
    beyond = await workspace.read_file("digits.txt", offset=11)

    assert (middle.data, middle.offset, middle.total_size, middle.eof) == (b"234", 2, 10, False)
    assert (tail.data, tail.eof) == (b"789", True)
    assert (exact.data, exact.eof) == (b"789", True)
    assert (past.data, past.offset, past.total_size, past.eof) == (b"", 50, 10, True)
    assert (at_end.data, at_end.offset, at_end.total_size, at_end.eof) == (b"", 10, 10, True)
    assert (beyond.data, beyond.offset, beyond.total_size, beyond.eof) == (b"", 11, 10, True)


async def test_read_of_an_empty_file_is_at_its_end(workspace: Workspace) -> None:
    await workspace.write_file("empty.txt", b"")

    chunk = await workspace.read_file("empty.txt", limit=10)

    assert (chunk.data, chunk.total_size, chunk.eof) == (b"", 0, True)


async def test_read_of_a_missing_file_raises(workspace: Workspace) -> None:
    with pytest.raises(FileNotFoundError):
        await workspace.read_file("missing.txt")


async def test_read_of_a_directory_raises(workspace: Workspace) -> None:
    await workspace.write_file("pkg/module.py", b"")

    with pytest.raises(IsADirectoryError):
        await workspace.read_file("pkg")


async def test_read_refuses_a_negative_window(workspace: Workspace) -> None:
    await workspace.write_file("digits.txt", b"0123456789")

    with pytest.raises(ValueError):
        await workspace.read_file("digits.txt", offset=-1)
    with pytest.raises(ValueError):
        await workspace.read_file("digits.txt", limit=-1)


async def test_read_files_answers_each_path_in_order(workspace: Workspace) -> None:
    await workspace.write_file("one.txt", b"1111111111")
    await workspace.write_file("dir/two.txt", b"22")

    chunks = await workspace.read_files(
        ["dir/two.txt", "missing.txt", "dir", "one.txt", "one.txt/below"], max_bytes_each=4
    )

    assert len(chunks) == 5
    two, missing, directory, one, below = chunks
    assert two is not None
    assert (two.data, two.total_size, two.eof) == (b"22", 2, True)
    assert missing is None
    assert directory is None
    assert one is not None
    assert (one.data, one.total_size, one.eof) == (b"1111", 10, False)
    assert below is None


async def test_read_files_of_nothing_is_empty(workspace: Workspace) -> None:
    assert list(await workspace.read_files([], max_bytes_each=10)) == []


async def test_read_files_refuses_a_negative_size(workspace: Workspace) -> None:
    await workspace.write_file("one.txt", b"1")

    with pytest.raises(ValueError, match="max_bytes_each must not be negative"):
        await workspace.read_files(["one.txt"], max_bytes_each=-1)
    with pytest.raises(ValueError, match="max_bytes_each must not be negative"):
        await workspace.read_files([], max_bytes_each=-1)


async def test_a_name_that_is_not_utf8_is_a_name_like_any_other(workspace: Workspace) -> None:
    # The bytes `caf\xe9.txt`, as Python carries a file name it could not decode.
    name = "odd/caf\udce9.txt"
    try:
        written = await workspace.write_file(name, b"latin")
    except OSError:
        # Only that: an encoding error is the workspace's own to fix.
        pytest.skip("this file system takes only names that are UTF-8")
    root = (await workspace.info()).root

    assert written.path == f"{root}/{name}"
    assert (await workspace.read_file(name)).data == b"latin"
    stat = await workspace.stat(name)
    assert stat is not None and stat.path == written.path
    assert [entry.path for entry in await workspace.list_dir("odd")] == [written.path]
    assert list(await workspace.glob("odd/*.txt")) == [written.path]
    assert list(await workspace.glob("*.txt", root=f"{root}/odd")) == [written.path]
    assert (await workspace.read_files([name], max_bytes_each=2))[0] is not None
    with pytest.raises(FileNotFoundError):
        await workspace.read_file("odd/missing\udce9.txt")


# -- list_dir -----------------------------------------------------------------


async def test_list_dir_gives_sorted_entries_with_their_kinds(workspace: Workspace) -> None:
    root = (await workspace.info()).root
    await workspace.write_file("top/b.txt", b"bb")
    await workspace.write_file("top/a.txt", b"a")
    await workspace.write_file("top/sub/inner.txt", b"")

    entries = await workspace.list_dir("top")

    assert [(entry.path, entry.kind) for entry in entries] == [
        (f"{root}/top/a.txt", "file"),
        (f"{root}/top/b.txt", "file"),
        (f"{root}/top/sub", "dir"),
    ]
    assert [entry.size for entry in entries[:2]] == [1, 2]


async def test_list_dir_of_a_missing_directory_raises(workspace: Workspace) -> None:
    with pytest.raises(FileNotFoundError):
        await workspace.list_dir("missing")


async def test_list_dir_of_a_file_raises(workspace: Workspace) -> None:
    await workspace.write_file("plain.txt", b"hi")

    with pytest.raises(NotADirectoryError):
        await workspace.list_dir("plain.txt")


# -- glob ---------------------------------------------------------------------


async def _seed_tree(workspace: Workspace) -> str:
    for path in ("a.py", "b.txt", "pkg/c.py", "pkg/deep/d.py", "pkg-extra/e.py", ".hidden.py"):
        await workspace.write_file(path, b"")
    return (await workspace.info()).root


async def test_glob_matches_within_one_directory(workspace: Workspace) -> None:
    root = await _seed_tree(workspace)

    assert await workspace.glob("*.py") == [f"{root}/.hidden.py", f"{root}/a.py"]
    assert await workspace.glob("pkg/*") == [f"{root}/pkg/c.py", f"{root}/pkg/deep"]
    assert await workspace.glob("?.txt") == [f"{root}/b.txt"]


async def test_glob_double_star_crosses_directories(workspace: Workspace) -> None:
    root = await _seed_tree(workspace)

    assert await workspace.glob("**/*.py") == [
        f"{root}/.hidden.py",
        f"{root}/a.py",
        f"{root}/pkg/c.py",
        f"{root}/pkg/deep/d.py",
        f"{root}/pkg-extra/e.py",
    ]
    assert await workspace.glob("pkg/**/d.py") == [f"{root}/pkg/deep/d.py"]
    assert await workspace.glob("pkg/**") == [f"{root}/pkg", f"{root}/pkg/deep"]


async def test_glob_searches_under_a_given_root(workspace: Workspace) -> None:
    root = await _seed_tree(workspace)

    assert await workspace.glob("*.py", root="pkg") == [f"{root}/pkg/c.py"]
    assert await workspace.glob("*.py", root=f"{root}/pkg/deep") == [f"{root}/pkg/deep/d.py"]
    assert await workspace.glob("*.py", root="missing") == []


async def test_glob_stops_at_its_limit(workspace: Workspace) -> None:
    root = await _seed_tree(workspace)

    assert await workspace.glob("**/*.py", limit=2) == [f"{root}/.hidden.py", f"{root}/a.py"]
    assert await workspace.glob("**/*.py", limit=0) == []


async def test_glob_with_no_match_is_empty(workspace: Workspace) -> None:
    await _seed_tree(workspace)

    assert await workspace.glob("*.rs") == []


async def test_glob_refuses_patterns_it_cannot_anchor(workspace: Workspace) -> None:
    root = await _seed_tree(workspace)

    with pytest.raises(ValueError):
        await workspace.glob(f"{root}/*.py")
    with pytest.raises(ValueError):
        await workspace.glob("")


@pytest.mark.parametrize("pattern", [".", "..", "./*.py", "../*", "pkg/../*.py", "pkg/."])
async def test_glob_refuses_dot_segments(workspace: Workspace, pattern: str) -> None:
    await _seed_tree(workspace)

    with pytest.raises(ValueError):
        await workspace.glob(pattern)


async def test_glob_with_a_trailing_slash_matches_directories_only(workspace: Workspace) -> None:
    root = await _seed_tree(workspace)

    assert await workspace.glob("*/") == [f"{root}/pkg", f"{root}/pkg-extra"]
    assert await workspace.glob("pkg/*/") == [f"{root}/pkg/deep"]
    assert await workspace.glob("pkg/") == [f"{root}/pkg"]
    assert await workspace.glob("a.py/") == []
    assert await workspace.glob("**/*.py/") == []


# -- edit_file ----------------------------------------------------------------


async def test_edit_replaces_the_text_and_describes_the_change(workspace: Workspace) -> None:
    written = await workspace.write_file("poem.txt", b"one\ntwo\nthree\n")

    result = await workspace.edit_file("poem.txt", [TextEdit("two", "2")])

    assert (await workspace.read_file("poem.txt")).data == b"one\n2\nthree\n"
    assert result.path == written.path
    assert result.diff == "  one\n- two\n+ 2\n  three"
    assert result.first_changed_line == 2
    assert result.patch.startswith(f"--- {written.path}\n+++ {written.path}\n")
    assert "-two\n+2\n" in result.patch


async def test_edit_applies_several_replacements_against_the_original(
    workspace: Workspace,
) -> None:
    await workspace.write_file("poem.txt", b"one\ntwo\nthree\n")

    result = await workspace.edit_file(
        "poem.txt", [TextEdit("three", "one"), TextEdit("one\n", "zero\n")]
    )

    assert (await workspace.read_file("poem.txt")).data == b"zero\ntwo\none\n"
    assert result.first_changed_line == 1


async def test_edit_keeps_a_byte_order_mark(workspace: Workspace) -> None:
    await workspace.write_file("bom.txt", "\ufeffalpha\n".encode())

    await workspace.edit_file("bom.txt", [TextEdit("alpha", "beta")])

    assert (await workspace.read_file("bom.txt")).data == "\ufeffbeta\n".encode()


async def test_edit_accepts_old_text_copied_with_its_row_prefixes(workspace: Workspace) -> None:
    await workspace.write_file("poem.txt", b"one\ntwo\n")
    rows = anchored_rows(["one", "two"])

    await workspace.edit_file("poem.txt", [TextEdit(rows, "1\n2")])

    assert (await workspace.read_file("poem.txt")).data == b"1\n2\n"


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ([TextEdit("four", "4")], "Could not find the exact text in"),
        ([TextEdit("o", "0")], "Found 2 occurrences of the text in"),
        ([TextEdit("", "x")], "oldText must not be empty in"),
        ([TextEdit("two", "two")], "No changes made to"),
        ([TextEdit("one\ntwo", "a"), TextEdit("two\nthree", "b")], "Edits must not overlap"),
        ([TextEdit("one", "1"), TextEdit("four", "4")], "Could not find edits[1] in"),
    ],
)
async def test_an_edit_that_cannot_apply_changes_nothing(
    workspace: Workspace, edits: list[TextEdit], message: str
) -> None:
    written = await workspace.write_file("poem.txt", b"one\ntwo\nthree\n")

    with pytest.raises(ToolInputError) as caught:
        await workspace.edit_file("poem.txt", edits)

    assert message in str(caught.value)
    if message != "Edits must not overlap":
        assert written.path in str(caught.value)
    assert (await workspace.read_file("poem.txt")).data == b"one\ntwo\nthree\n"


async def test_edit_of_a_missing_file_or_a_directory_says_which(workspace: Workspace) -> None:
    root = (await workspace.info()).root
    await workspace.write_file("pkg/module.py", b"")

    with pytest.raises(ToolInputError) as missing:
        await workspace.edit_file("absent.txt", [TextEdit("a", "b")])
    with pytest.raises(ToolInputError) as directory:
        await workspace.edit_file("pkg", [TextEdit("a", "b")])

    assert str(missing.value) == f"Could not edit file: {root}/absent.txt. File not found."
    assert str(directory.value) == f"Could not edit file: {root}/pkg. Path is a directory."


async def test_edit_of_a_file_that_is_not_utf8_raises(workspace: Workspace) -> None:
    await workspace.write_file("latin.txt", b"caf\xe9\n")

    with pytest.raises(UnicodeDecodeError):
        await workspace.edit_file("latin.txt", [TextEdit("caf", "tea")])

    assert (await workspace.read_file("latin.txt")).data == b"caf\xe9\n"


async def test_concurrent_edits_of_one_file_all_land(workspace: Workspace) -> None:
    await workspace.write_file("counter.txt", b"a=0\nb=0\nc=0\nd=0\n")

    await asyncio.gather(
        *(
            workspace.edit_file("counter.txt", [TextEdit(f"{name}=0", f"{name}=1")])
            for name in "abcd"
        )
    )

    assert (await workspace.read_file("counter.txt")).data == b"a=1\nb=1\nc=1\nd=1\n"


async def test_a_write_during_an_edit_of_the_file_waits_for_it(workspace: Workspace) -> None:
    await workspace.write_file("shared.txt", b"a=0\n")

    edit = asyncio.create_task(workspace.edit_file("shared.txt", [TextEdit("a=0", "a=1")]))
    await asyncio.sleep(0)  # the edit has read the file and not yet written it
    await workspace.write_file("shared.txt", b"new=1\n")
    await edit

    assert (await workspace.read_file("shared.txt")).data == b"new=1\n"


async def test_edit_writes_the_platform_line_ending_on_every_line(workspace: Workspace) -> None:
    # The file is read and written as text, so Windows line endings survive
    # only on Windows, and a lone carriage return nowhere.
    platform = (await workspace.info()).platform
    ending = b"\r\n" if platform == "win32" else b"\n"
    await workspace.write_file("dos.txt", b"one\r\ntwo\r\nthree\rfour\n")

    result = await workspace.edit_file("dos.txt", [TextEdit("two\nthree", "2\n3")])

    assert (await workspace.read_file("dos.txt")).data == ending.join(
        [b"one", b"2", b"3", b"four", b""]
    )
    assert result.first_changed_line == 2


async def test_edit_of_a_path_through_a_file_says_not_found(workspace: Workspace) -> None:
    root = (await workspace.info()).root
    await workspace.write_file("plain.txt", b"a")

    with pytest.raises(ToolInputError) as caught:
        await workspace.edit_file("plain.txt/a/b", [TextEdit("a", "b")])

    assert str(caught.value) == f"Could not edit file: {root}/plain.txt/a/b. File not found."


# -- which --------------------------------------------------------------------


async def test_which_answers_every_name(subject: Subject) -> None:
    found = await subject.workspace.which([subject.known_program, "no-such-program-here"])

    assert set(found) == {subject.known_program, "no-such-program-here"}
    assert found["no-such-program-here"] is None
    program = found[subject.known_program]
    assert program is not None
    assert program.endswith(subject.known_program)


async def test_which_takes_a_name_with_a_separator_as_a_path(subject: Subject) -> None:
    workspace = subject.workspace
    root = (await workspace.info()).root
    await workspace.write_file("bin/data.txt", b"not a program")
    subject.add_program("bin/tool")
    by_name = (await workspace.which([subject.known_program]))[subject.known_program]
    assert by_name is not None
    under_root = f"{root}/bin/tool"

    found = await workspace.which(
        [
            by_name,
            "bin/tool",
            under_root,
            "bin/data.txt",
            "bin/absent",
            "/no/such/program",
            "~no-such-user-here/program",
        ]
    )

    assert found == {
        by_name: by_name,
        "bin/tool": under_root,
        under_root: under_root,
        "bin/data.txt": None,
        "bin/absent": None,
        "/no/such/program": None,
        "~no-such-user-here/program": None,
    }


# -- exec ---------------------------------------------------------------------


async def test_exec_streams_output_then_ends_the_sink_once(workspace: Workspace) -> None:
    sink: ListSink[bytes] = ListSink()

    process = await workspace.exec(ExecSpec(command=PRINT_HELLO), sink)
    status = await process.wait()

    assert b"".join(sink.items) == b"hello"
    assert (sink.ended, sink.error) == (True, None)
    assert (status.exit_code, status.timed_out, status.killed) == (0, False, False)
    assert status.duration_seconds >= 0


async def test_exec_reports_a_failing_exit_code_with_its_output(workspace: Workspace) -> None:
    output, status = await run(workspace, ExecSpec(command=EXIT_THREE))

    assert output == b"failing"
    assert (status.exit_code, status.timed_out, status.killed) == (3, False, False)


async def test_exec_runs_an_argv_without_a_shell(workspace: Workspace) -> None:
    output, status = await run(workspace, ExecSpec(argv=PRINT_ARGV))

    assert output == b"from argv"
    assert status.exit_code == 0


async def test_wait_may_be_asked_again(workspace: Workspace) -> None:
    process = await workspace.exec(ExecSpec(command=PRINT_HELLO), ListSink())

    assert await process.wait() == await process.wait()


async def test_kill_stops_a_running_command_and_keeps_its_status(workspace: Workspace) -> None:
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command=RUN_FOREVER), sink)

    await process.kill()
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert (status.timed_out, status.killed) == (False, True)
    assert status.exit_code != 0
    assert sink.ended


async def test_a_timeout_stops_the_command_and_keeps_its_output(workspace: Workspace) -> None:
    output, status = await asyncio.wait_for(
        run(workspace, ExecSpec(command=RUN_FOREVER, timeout=0.2)), timeout=5
    )

    assert output == b"started"
    assert (status.timed_out, status.killed) == (True, True)
    assert 0.2 <= status.duration_seconds < 5


async def test_cancelling_the_wait_stops_the_command(workspace: Workspace) -> None:
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command=RUN_FOREVER), sink)
    waiting = asyncio.create_task(process.wait())
    await asyncio.sleep(0.05)

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert status.killed
    assert sink.ended


async def test_aclose_stops_commands_still_running(workspace: Workspace) -> None:
    handles_outlive_it(workspace)
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command=RUN_FOREVER), sink)

    await workspace.aclose()
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert status.killed
    assert sink.ended


async def test_exec_after_aclose_refuses_to_start(workspace: Workspace) -> None:
    await workspace.aclose()

    with pytest.raises(WorkspaceClosedError, match="closed"):
        await workspace.exec(ExecSpec(command=RUN_FOREVER), ListSink())


async def test_exec_runs_in_the_root_unless_given_a_directory(workspace: Workspace) -> None:
    root = (await workspace.info()).root
    await workspace.write_file("sub/keep.txt", b"")

    at_root, _ = await run(workspace, ExecSpec(command=PRINT_CWD))
    relative, _ = await run(workspace, ExecSpec(command=PRINT_CWD, cwd=WsPath("sub")))
    absolute, _ = await run(workspace, ExecSpec(command=PRINT_CWD, cwd=WsPath(f"{root}/sub")))

    assert at_root == f"{root}\n".encode()
    assert relative == f"{root}/sub\n".encode()
    assert absolute == relative


async def test_exec_in_a_directory_that_is_not_there_fails_to_start(
    workspace: Workspace,
) -> None:
    await workspace.write_file("plain.txt", b"")

    with pytest.raises(FileNotFoundError):
        await workspace.exec(ExecSpec(command=PRINT_CWD, cwd=WsPath("absent")), ListSink())
    with pytest.raises(NotADirectoryError):
        await workspace.exec(ExecSpec(command=PRINT_CWD, cwd=WsPath("plain.txt")), ListSink())


async def test_exec_adds_env_to_the_environment_of_the_command(workspace: Workspace) -> None:
    without, _ = await run(workspace, ExecSpec(command=PRINT_ADDED_VARIABLE))
    added, _ = await run(
        workspace, ExecSpec(command=PRINT_ADDED_VARIABLE, env={"TAU_EXEC_ADDED": "added"})
    )

    assert (without, added) == (b"", b"added")


async def test_exec_gives_the_command_its_stdin_or_an_empty_one(workspace: Workspace) -> None:
    without, status = await asyncio.wait_for(run(workspace, ExecSpec(argv=COPY_STDIN)), timeout=5)
    supplied, _ = await run(workspace, ExecSpec(argv=COPY_STDIN, stdin=b"piped in\n"))

    assert (without, status.exit_code) == (b"", 0)
    assert supplied == b"piped in\n"


async def test_exec_merges_stderr_into_the_one_stream(workspace: Workspace) -> None:
    output, _ = await run(workspace, ExecSpec(command=PRINT_ON_BOTH_STREAMS))

    assert sorted(output.split()) == [b"err", b"out"]


async def test_exec_takes_unset_names_out_of_the_environment(workspace: Workspace) -> None:
    removed, _ = await run(workspace, ExecSpec(command=PRINT_HOME, unset=("HOME",)))
    replaced, _ = await run(
        workspace, ExecSpec(command=PRINT_HOME, unset=["HOME"], env={"HOME": "/elsewhere"})
    )
    kept, _ = await run(workspace, ExecSpec(command=PRINT_HOME))

    assert (removed, replaced) == (b"unset", b"/elsewhere")
    assert kept not in (b"", b"unset")


def test_unset_is_a_sequence_of_names() -> None:
    assert ExecSpec(command="true", unset=["A", "B"]).unset == ("A", "B")
    with pytest.raises(ValueError, match="not one string"):
        ExecSpec(command="true", unset="HOME")


async def test_exec_delivers_stderr_apart_when_given_a_sink_for_it(
    workspace: Workspace,
) -> None:
    stdout, stderr, status = await run_split(workspace, ExecSpec(command=PRINT_ON_BOTH_STREAMS))

    assert (stdout, stderr, status.exit_code) == (b"out\n", b"err\n", 0)


async def test_both_sinks_are_ended_once(workspace: Workspace) -> None:
    stdout: ListSink[bytes] = ListSink()
    stderr: ListSink[bytes] = ListSink()

    process = await workspace.exec(ExecSpec(command=PRINT_ON_BOTH_STREAMS), stdout, stderr=stderr)
    await asyncio.wait_for(process.wait(), timeout=5)

    assert (stdout.ended, stdout.error, stderr.ended, stderr.error) == (True, None, True, None)


def _running(pid: int) -> bool:
    """Whether `pid` is a live process: there, and not a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rpartition(")")[2].split()[0] != "Z"


async def _gone(pid: int) -> bool:
    for _ in range(100):
        if not _running(pid):
            return True
        await asyncio.sleep(0.05)
    return False


def needs_processes(subject: Subject) -> None:
    if not subject.runs_processes:
        pytest.skip("a fake's commands are not processes")
    if not Path("/proc/self/stat").exists():
        pytest.skip("reads processes from /proc")


@pytest.mark.parametrize("command", [LEAVE_A_CHILD_HOLDING_OUTPUT, LEAVE_A_CHILD])
async def test_a_contained_command_leaves_nothing_running(subject: Subject, command: str) -> None:
    needs_processes(subject)

    output, status = await asyncio.wait_for(
        run(subject.workspace, ExecSpec(command=command, contained=True, timeout=20)), timeout=10
    )
    pid = int(output)

    assert await _gone(pid)
    assert (status.exit_code, status.timed_out, status.killed) == (0, False, False)


async def test_a_command_not_contained_leaves_its_children_running(subject: Subject) -> None:
    needs_processes(subject)

    output, status = await asyncio.wait_for(
        run(subject.workspace, ExecSpec(command=LEAVE_A_CHILD)), timeout=10
    )
    pid = int(output)
    try:
        assert _running(pid)
        assert status.exit_code == 0
    finally:
        os.kill(pid, signal.SIGKILL)


async def test_a_scratch_tmpdir_is_there_while_the_command_runs_and_gone_after(
    subject: Subject,
) -> None:
    needs_processes(subject)
    workspace = subject.workspace
    state_dir = (await workspace.info()).state_dir

    output, status = await run(workspace, ExecSpec(command=PRINT_TMPDIR, scratch=True))
    without, _ = await run(workspace, ExecSpec(command=PRINT_TMPDIR))
    tmpdir, _, made = output.decode().partition(" ")

    assert (made, status.exit_code) == ("ok", 0)
    assert tmpdir.startswith(f"{state_dir}/")
    assert await workspace.stat(tmpdir) is None
    assert not without.decode().startswith(f"{state_dir}/")


async def test_a_scratch_tmpdir_is_gone_after_a_timeout(subject: Subject) -> None:
    needs_processes(subject)
    workspace = subject.workspace

    output, status = await asyncio.wait_for(
        run(workspace, ExecSpec(command=PRINT_TMPDIR_FOREVER, scratch=True, timeout=0.3)),
        timeout=5,
    )

    assert status.timed_out
    assert output
    assert await workspace.stat(output.decode()) is None


async def test_a_contained_command_that_exits_in_time_has_not_timed_out(
    subject: Subject,
) -> None:
    needs_processes(subject)
    if shutil.which("setsid") is None:
        pytest.skip("needs setsid")

    _, status = await asyncio.wait_for(
        run(
            subject.workspace,
            ExecSpec(command=LEAVE_A_CHILD_OUTSIDE_THE_GROUP, contained=True, timeout=0.3),
        ),
        timeout=5,
    )

    assert (status.exit_code, status.timed_out, status.killed) == (0, False, False)


async def test_a_contained_command_keeps_its_streams_apart(subject: Subject) -> None:
    needs_processes(subject)

    stdout, stderr, status = await asyncio.wait_for(
        run_split(
            subject.workspace, ExecSpec(command=LEAVE_A_CHILD_PRINTING_ON_BOTH, contained=True)
        ),
        timeout=5,
    )

    assert (stdout, stderr, status.exit_code, status.killed) == (b"out\n", b"err\n", 0, False)


async def _scratch_of_a_running_command(
    workspace: Workspace,
) -> tuple[Process, ListSink[bytes], str]:
    """Start a command with a scratch directory, and return it once it has printed it."""
    sink: ListSink[bytes] = ListSink()
    process = await workspace.exec(ExecSpec(command=PRINT_TMPDIR_FOREVER, scratch=True), sink)
    for _ in range(100):
        if sink.items:
            break
        await asyncio.sleep(0.05)
    tmpdir = b"".join(sink.items).decode()
    assert tmpdir and await workspace.stat(tmpdir) is not None
    return process, sink, tmpdir


async def test_a_scratch_tmpdir_is_gone_after_a_kill(subject: Subject) -> None:
    needs_processes(subject)
    process, _, tmpdir = await _scratch_of_a_running_command(subject.workspace)

    await process.kill()
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert status.killed
    assert await subject.workspace.stat(tmpdir) is None


async def test_a_scratch_tmpdir_is_gone_after_a_cancelled_wait(subject: Subject) -> None:
    needs_processes(subject)
    process, _, tmpdir = await _scratch_of_a_running_command(subject.workspace)
    waiting = asyncio.create_task(process.wait())
    await asyncio.sleep(0.05)

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert status.killed
    assert await subject.workspace.stat(tmpdir) is None


async def test_no_scratch_tmpdir_is_left_by_a_command_that_cannot_start(
    subject: Subject,
) -> None:
    needs_processes(subject)
    workspace = subject.workspace
    scratch = f"{(await workspace.info()).state_dir}/scratch"

    with pytest.raises(FileNotFoundError):
        await workspace.exec(ExecSpec(argv=("no-such-program-here",), scratch=True), ListSink())

    assert await workspace.stat(scratch) is None or await workspace.list_dir(scratch) == []


class RefusingSink:
    """A sink whose receiver has gone away. It records how it was ended."""

    def __init__(self) -> None:
        self.ends: list[str | None] = []

    async def put(self, item: bytes) -> None:
        raise ConnectionError("receiver went away")

    async def end(self, error: str | None = None) -> None:
        self.ends.append(error)


async def test_a_sink_that_fails_is_ended_once_with_the_error(workspace: Workspace) -> None:
    sink = RefusingSink()
    process = await workspace.exec(ExecSpec(command=PRINT_HELLO), sink)

    with pytest.raises(ConnectionError, match="receiver went away"):
        await asyncio.wait_for(process.wait(), timeout=5)
    await process.kill()

    assert sink.ends == ["receiver went away"]


async def test_a_stderr_sink_that_fails_fails_the_wait(workspace: Workspace) -> None:
    stdout: ListSink[bytes] = ListSink()
    stderr = RefusingSink()
    process = await workspace.exec(ExecSpec(command=PRINT_ON_BOTH_STREAMS), stdout, stderr=stderr)

    with pytest.raises(ConnectionError, match="receiver went away"):
        await asyncio.wait_for(process.wait(), timeout=5)
    await process.kill()

    assert stderr.ends == ["receiver went away"]
    assert stdout.ended


# -- fork ------------------------------------------------------------------


async def test_a_workspace_says_whether_it_can_fork(
    workspace: Workspace, repository: Workspace
) -> None:
    assert "fork:worktree" in (await repository.info()).features
    assert "fork:sandbox" not in (await workspace.info()).features


async def test_a_fork_that_cannot_be_made_is_refused(
    workspace: Workspace, repository: Workspace
) -> None:
    # The plain subjects are not git repositories.
    with pytest.raises(ForkUnavailableError):
        await workspace.fork(kind="worktree", label="t1")
    with pytest.raises(ForkUnavailableError):
        await repository.fork(kind="sandbox", label="t1")


@pytest.mark.parametrize(
    "label", ["a b~c", "../esc/x", "a/b", "", ".hidden", "-n", "x.lock", "a..b"]
)
async def test_a_label_that_cannot_name_a_fork_is_refused(
    repository: Workspace, label: str
) -> None:
    with pytest.raises(ValueError, match="cannot label a fork"):
        await repository.fork(kind="worktree", label=label)


@pytest.mark.parametrize("ending", ["conclude", "discard"])
async def test_what_the_parent_has_not_committed_outlives_a_fork(
    repository: Workspace, ending: str
) -> None:
    await repository.write_file("README.md", b"edited, not committed\n")
    await repository.write_file("wip.txt", b"work in progress\n")
    fork = await repository.fork(kind="worktree", label="t1")
    await fork.write_file("README.md", b"the fork's\n")
    await fork.write_file("new.txt", b"new\n")

    if ending == "conclude":
        assert (await fork.conclude(description="my task")).has_changes
    else:
        await fork.discard()

    assert (await repository.read_file("README.md")).data == b"edited, not committed\n"
    assert (await repository.read_file("wip.txt")).data == b"work in progress\n"
    assert await repository.stat("new.txt") is None


async def test_a_fork_is_a_copy_under_a_root_of_its_own(repository: Workspace) -> None:
    fork = await repository.fork(kind="worktree", label="t1")
    await fork.write_file("README.md", b"changed\n")
    await fork.write_file("new.txt", b"new\n")

    assert (await fork.info()).root != (await repository.info()).root
    assert (await fork.read_file("README.md")).data == b"changed\n"
    assert (await repository.read_file("README.md")).data == b"hello\n"
    assert await repository.stat("new.txt") is None


async def test_a_fork_runs_commands_until_it_is_ended(repository: Workspace) -> None:
    fork = await repository.fork(kind="worktree", label="t1")
    output, status = await run(fork, ExecSpec(command=PRINT_HELLO))
    running = await fork.exec(ExecSpec(command=RUN_FOREVER), ListSink())

    await fork.conclude(description="ran things")

    assert (output, status.exit_code) == (b"hello", 0)
    assert (await asyncio.wait_for(running.wait(), timeout=5)).killed


async def test_concluding_a_clean_fork_reports_no_changes(repository: Workspace) -> None:
    fork = await repository.fork(kind="worktree", label="t1")

    result = await fork.conclude(description="nothing to do")

    assert (result.has_changes, result.ref, result.patch) == (False, None, None)
    with pytest.raises(WorkspaceClosedError):
        await fork.fork(kind="worktree", label="t2")


async def test_concluding_a_dirty_fork_saves_its_changes_under_a_ref(
    repository: Workspace,
) -> None:
    fork = await repository.fork(kind="worktree", label="t1")
    await fork.write_file("new.txt", b"dirty\n")

    result = await fork.conclude(description="my task")

    assert (result.has_changes, result.ref) == (True, "tau-agent-t1")
    with pytest.raises(WorkspaceClosedError):
        await fork.fork(kind="worktree", label="t2")
    assert await repository.stat("new.txt") is None
    assert await fork.conclude(description="again") == result


async def test_a_file_removed_in_a_fork_is_a_change_it_saves(repository: Workspace) -> None:
    fork = await repository.fork(kind="worktree", label="t1")
    await fork.remove_file("README.md")

    result = await fork.conclude(description="drop the readme")

    assert (result.has_changes, result.ref) == (True, "tau-agent-t1")
    assert (await repository.read_file("README.md")).data == b"hello\n"


async def test_a_second_fork_with_a_label_saves_under_another_ref(
    repository: Workspace,
) -> None:
    refs = []
    for content in (b"first\n", b"second\n"):
        fork = await repository.fork(kind="worktree", label="t1")
        await fork.write_file("new.txt", content)
        refs.append((await fork.conclude(description="same label")).ref)

    assert refs[0] == "tau-agent-t1"
    assert refs[1] is not None
    assert refs[1].startswith("tau-agent-t1-")


async def test_discarding_a_fork_leaves_nothing_behind(repository: Workspace) -> None:
    fork = await repository.fork(kind="worktree", label="t1")
    await fork.write_file("new.txt", b"dirty\n")

    await fork.discard()
    await fork.discard()

    with pytest.raises(WorkspaceClosedError):
        await fork.fork(kind="worktree", label="t2")
    assert (await fork.conclude(description="too late")).has_changes is False
    # The name is free: nothing was saved under it.
    again = await repository.fork(kind="worktree", label="t1")
    await again.write_file("new.txt", b"kept\n")
    assert (await again.conclude(description="kept")).ref == "tau-agent-t1"


async def test_closing_a_workspace_discards_its_open_forks(repository: Workspace) -> None:
    handles_outlive_it(repository)
    fork = await repository.fork(kind="worktree", label="t1")
    await fork.write_file("new.txt", b"dirty\n")

    await repository.aclose()

    with pytest.raises(ForkDiscardedError):
        await fork.conclude(description="too late")


# -- jobs ------------------------------------------------------------------


@pytest.fixture
async def jobs(workspace: Workspace) -> AsyncIterator[Workspace]:
    """A workspace that runs jobs. Whatever a case leaves running is killed."""
    if "jobs" not in (await workspace.info()).features:
        pytest.skip("this workspace does not run jobs here")
    started: list[Job] = []
    start_job = workspace.start_job

    async def recording(spec: JobSpec) -> Job:
        job = await start_job(spec)
        started.append(job)
        return job

    workspace.start_job = recording  # type: ignore[method-assign]
    try:
        yield workspace
    finally:
        for job in started:
            await job.kill(how="kill")


async def test_a_job_runs_to_its_end_and_says_how_it_went(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))

    done = await job.wait(timeout=20)

    assert done is not None
    assert (done.status, done.exit_code, done.outcome) == ("done", 0, "exited")
    assert (done.label, done.argv) == ("greet", JOB_HELLO)
    assert done.ended_at is not None and done.ended_at >= done.started_at
    assert done.deadline is None
    assert done.log_size == len(b"hello")
    assert await job.info() == done
    # Asked again, the answer is the same one.
    assert await job.wait(timeout=20) == done


async def test_a_job_reports_a_failing_exit_code(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="fail", argv=JOB_EXIT_THREE))

    done = await job.wait(timeout=20)

    assert done is not None
    assert (done.status, done.exit_code, done.outcome) == ("done", 3, "exited")


async def test_tail_reads_a_window_of_the_log(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))
    assert await job.wait(timeout=20) is not None

    whole = await job.tail(start=0, max_bytes=100)
    assert (whole.data, whole.offset, whole.total_size, whole.eof) == (b"hello", 0, 5, True)

    first = await job.tail(start=0, max_bytes=2)
    assert (first.data, first.offset, first.eof) == (b"he", 0, False)

    # From where the last read stopped: how a reader follows a log.
    rest = await job.tail(start=2, max_bytes=100)
    assert (rest.data, rest.offset, rest.eof) == (b"llo", 2, True)

    # With no start, the last bytes.
    last = await job.tail(max_bytes=3)
    assert (last.data, last.offset, last.total_size, last.eof) == (b"llo", 2, 5, True)

    beyond = await job.tail(start=50, max_bytes=10)
    assert (beyond.data, beyond.offset, beyond.total_size, beyond.eof) == (b"", 5, 5, True)


async def test_tail_refuses_a_negative_window(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))

    with pytest.raises(ValueError):
        await job.tail(max_bytes=-1)
    with pytest.raises(ValueError):
        await job.tail(start=-1, max_bytes=1)


async def test_a_running_job_can_be_read_waited_on_and_killed(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))

    assert (await job.info()).status == "running"
    assert await job.wait(timeout=0.3) is None
    for _ in range(100):
        if (await job.tail(start=0, max_bytes=100)).data == b"started":
            break
        await asyncio.sleep(0.05)
    assert (await job.tail(start=0, max_bytes=100)).data == b"started"

    assert await job.kill() is True
    done = await job.wait(timeout=20)

    assert done is not None
    assert (done.status, done.outcome) == ("done", "signalled")
    assert done.exit_code is not None and done.exit_code < 0
    # It is over, so there is nothing to signal.
    assert await job.kill() is False
    assert await job.kill(how="kill") is False


async def test_killing_a_finished_job_does_nothing(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))
    done = await job.wait(timeout=20)

    assert await job.kill() is False
    assert await job.info() == done


async def test_a_job_past_its_cap_is_ended(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="capped", argv=JOB_RUN_FOREVER, cap_seconds=0.5))

    running = await job.info()
    assert running.deadline == pytest.approx(running.started_at + 0.5, abs=0.2)
    done = await job.wait(timeout=20)

    assert done is not None
    assert (done.status, done.outcome) == ("done", "timeout")
    assert done.exit_code != 0


async def test_a_job_whose_log_outgrows_its_limit_is_ended(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="noisy", argv=JOB_PRINT_MUCH, log_max_bytes=4))

    done = await job.wait(timeout=20)

    assert done is not None
    assert (done.status, done.outcome) == ("done", "log_overflow")


async def test_a_job_runs_in_the_root_unless_told_otherwise(jobs: Workspace) -> None:
    root = (await jobs.info()).root
    await jobs.write_file("pkg/a.txt", b"")

    at_root = await jobs.start_job(JobSpec(label="here", argv=JOB_PRINT_CWD))
    below = await jobs.start_job(JobSpec(label="there", argv=JOB_PRINT_CWD, cwd="pkg"))

    for job, expected in ((at_root, root), (below, f"{root}/pkg")):
        done = await job.wait(timeout=20)
        assert done is not None
        assert done.cwd == expected
        log = (await job.tail(start=0, max_bytes=4096)).data.decode()
        assert PurePosixPath(log.strip()) == PurePosixPath(expected)


async def test_a_job_cannot_start_in_a_directory_that_is_not_there(jobs: Workspace) -> None:
    await jobs.write_file("a.txt", b"")

    with pytest.raises(FileNotFoundError):
        await jobs.start_job(JobSpec(label="x", argv=JOB_HELLO, cwd="missing"))
    with pytest.raises(NotADirectoryError):
        await jobs.start_job(JobSpec(label="x", argv=JOB_HELLO, cwd="a.txt"))
    assert await jobs.list_jobs() == []


async def test_a_job_gets_its_env_on_top_of_the_executors(jobs: Workspace) -> None:
    job = await jobs.start_job(
        JobSpec(label="env", argv=JOB_PRINT_ADDED_VARIABLE, env={"TAU_EXEC_ADDED": "added"})
    )

    assert await job.wait(timeout=20) is not None
    assert (await job.tail(start=0, max_bytes=100)).data == b"added"


async def test_list_jobs_gives_the_newest_first_up_to_a_limit(jobs: Workspace) -> None:
    assert await jobs.list_jobs() == []
    first = await jobs.start_job(JobSpec(label="first", argv=JOB_HELLO))
    assert await first.wait(timeout=20) is not None
    await asyncio.sleep(0.01)
    second = await jobs.start_job(JobSpec(label="second", argv=JOB_RUN_FOREVER))

    listed = await jobs.list_jobs()
    assert [(info.label, info.status) for info in listed] == [
        ("second", "running"),
        ("first", "done"),
    ]
    assert [info.id for info in listed] == [(await second.info()).id, (await first.info()).id]
    assert [info.label for info in await jobs.list_jobs(limit=1)] == ["second"]


async def test_a_closed_workspace_starts_no_jobs(jobs: Workspace) -> None:
    await jobs.aclose()

    with pytest.raises(WorkspaceClosedError):
        await jobs.start_job(JobSpec(label="x", argv=JOB_HELLO))


async def test_closing_a_workspace_ends_the_jobs_it_started(jobs: Workspace) -> None:
    handles_outlive_it(jobs)
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    assert (await job.info()).status == "running"

    await jobs.aclose()

    done = await job.wait(timeout=20)
    assert done is not None
    assert done.status == "done"
    assert done.outcome == "signalled"


async def test_a_persisted_job_outlives_its_workspace(jobs: Workspace) -> None:
    handles_outlive_it(jobs)
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    token = await job.persist()
    assert isinstance(token, bytes)
    assert token

    await jobs.aclose()

    assert await job.wait(timeout=0.5) is None
    assert (await job.info()).status == "running"


async def test_a_token_reclaims_the_job_after_every_hold_on_it_is_dropped(
    jobs: Workspace,
) -> None:
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    started = await job.info()
    token = await job.persist()
    del job

    again = await jobs.reclaim_job(token)

    assert (await again.info()).id == started.id
    assert (await again.info()).status == "running"
    for _ in range(100):
        if (await again.tail(start=0, max_bytes=100)).data == b"started":
            break
        await asyncio.sleep(0.05)
    assert (await again.tail(start=0, max_bytes=100)).data == b"started"
    assert await again.kill() is True
    done = await again.wait(timeout=20)
    assert done is not None
    assert done.outcome == "signalled"


async def test_persisting_twice_names_the_same_job(jobs: Workspace) -> None:
    job = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))
    done = await job.wait(timeout=20)
    assert done is not None

    assert done.persisted is False

    first = await jobs.reclaim_job(await job.persist())
    second = await jobs.reclaim_job(await job.persist())
    # A reclaimed job is persistent, and says so in the same way.
    third = await jobs.reclaim_job(await first.persist())

    persisted = dataclasses.replace(done, persisted=True)
    assert await first.info() == persisted
    assert await second.info() == persisted
    assert await third.info() == persisted


async def test_a_job_says_who_started_it(jobs: Workspace) -> None:
    owned = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO, owner="session-1"))
    unowned = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))

    assert (await owned.info()).owner == "session-1"
    assert (await unowned.info()).owner is None
    listed = {info.id: info.owner for info in await jobs.list_jobs()}
    assert listed == {(await owned.info()).id: "session-1", (await unowned.info()).id: None}


async def test_a_job_that_was_not_persisted_is_reclaimed_by_its_id(jobs: Workspace) -> None:
    """Both executors here give out the id as the token, and `list_jobs` gives the id."""
    if isinstance(jobs, RemoteWorkspace):
        pytest.skip("over a connection only a token from `persist` reclaims a job")
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    (listed,) = await jobs.list_jobs()

    again = await jobs.reclaim_job(listed.id.encode())

    assert (await again.info()).id == listed.id
    assert (await again.info()).persisted is False
    # The hold did not make it persistent: it still ends with its workspace.
    await jobs.aclose()
    done = await job.wait(timeout=20)
    assert done is not None
    assert done.outcome == "signalled"


async def test_persisting_through_a_reclaimed_hold_spares_the_job(jobs: Workspace) -> None:
    if isinstance(jobs, RemoteWorkspace):
        pytest.skip("over a connection only a token from `persist` reclaims a job")
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    again = await jobs.reclaim_job((await job.info()).id.encode())

    await again.persist()
    await jobs.aclose()

    assert (await job.info()).persisted is True
    assert (await job.info()).status == "running"


async def test_a_reclaimed_job_is_not_ended_with_the_workspace(jobs: Workspace) -> None:
    handles_outlive_it(jobs)
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    again = await jobs.reclaim_job(await job.persist())

    await jobs.aclose()

    assert (await again.info()).status == "running"


async def test_over_a_connection_an_id_reclaims_no_job(jobs: Workspace) -> None:
    """`list_jobs` gives every id, so over the wire an id is not a token."""
    if not isinstance(jobs, RemoteWorkspace):
        pytest.skip("a local token is the job's id")
    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    job_id = (await job.info()).id

    # Not persisted, and then persisted: an id is refused either way.
    with pytest.raises(JobNotFoundError):
        await jobs.reclaim_job(job_id.encode())
    token = await job.persist()
    assert token != job_id.encode()
    with pytest.raises(JobNotFoundError):
        await jobs.reclaim_job(job_id.encode())
    # Nor is a token with its signature changed.
    with pytest.raises(JobNotFoundError):
        await jobs.reclaim_job(bytes([token[0] ^ 1]) + token[1:])

    assert (await (await jobs.reclaim_job(token)).info()).id == job_id


@pytest.mark.parametrize("token", [b"", b"no-such-job", b"\xff\xfe", b"../../etc"])
async def test_a_token_that_names_no_job_reclaims_nothing(jobs: Workspace, token: bytes) -> None:
    with pytest.raises(JobNotFoundError):
        await jobs.reclaim_job(token)


async def test_a_sweep_forgets_the_jobs_that_ended_long_enough_ago(jobs: Workspace) -> None:
    ended = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))
    token = await ended.persist()
    done = await ended.wait(timeout=20)
    assert done is not None
    running = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))

    # Too recent to go by a day's measure, and then old enough by none.
    assert await jobs.sweep_jobs(older_than=86_400) == 0
    assert {info.id for info in await jobs.list_jobs()} == {done.id, (await running.info()).id}
    assert await jobs.sweep_jobs(older_than=0) == 1

    # The running job is kept however old, and the other is gone for good.
    assert [info.id for info in await jobs.list_jobs()] == [(await running.info()).id]
    with pytest.raises(JobNotFoundError):
        await jobs.reclaim_job(token)
    assert await jobs.sweep_jobs(older_than=0) == 0


async def test_a_sweep_refuses_a_negative_age(jobs: Workspace) -> None:
    with pytest.raises(ValueError):
        await jobs.sweep_jobs(older_than=-1)


@pytest.mark.parametrize("age", [math.nan, math.inf, -math.inf])
async def test_a_sweep_refuses_an_age_that_is_no_number_of_seconds(
    jobs: Workspace, age: float
) -> None:
    done = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))
    assert await done.wait(timeout=20) is not None

    with pytest.raises(ValueError):
        await jobs.sweep_jobs(older_than=age)
    assert len(await jobs.list_jobs()) == 1


async def test_a_closed_workspace_sweeps_no_jobs(jobs: Workspace) -> None:
    await jobs.aclose()

    with pytest.raises(WorkspaceClosedError):
        await jobs.sweep_jobs(older_than=0)


async def test_a_closed_workspace_reclaims_no_jobs(jobs: Workspace) -> None:
    handles_outlive_it(jobs)
    job = await jobs.start_job(JobSpec(label="greet", argv=JOB_HELLO))
    token = await job.persist()
    await jobs.aclose()

    with pytest.raises(WorkspaceClosedError):
        await jobs.reclaim_job(token)


async def test_a_fork_lists_its_jobs_with_its_parents(repository: Workspace) -> None:
    if "jobs" not in (await repository.info()).features:
        pytest.skip("this workspace does not run jobs here")
    fork = await repository.fork(kind="worktree", label="t1")

    job = await fork.start_job(JobSpec(label="in the fork", argv=JOB_PRINT_CWD_IN_FORK))
    done = await job.wait(timeout=20)

    assert done is not None
    assert done.cwd == (await fork.info()).root
    assert [info.id for info in await repository.list_jobs()] == [done.id]


async def _until(condition: Callable[[], bool]) -> None:
    for _ in range(1000):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


def _reports(sink: ListSink[JobInfo], job_id: str) -> list[str]:
    return [info.status for info in sink.items if info.id == job_id]


async def test_a_watch_reports_a_job_starting_and_ending(jobs: Workspace) -> None:
    sink: ListSink[JobInfo] = ListSink()
    watch = await jobs.watch_jobs(sink)

    job = await jobs.start_job(JobSpec(label="server", argv=JOB_RUN_FOREVER))
    job_id = (await job.info()).id
    await _until(lambda: _reports(sink, job_id) == ["running"])
    await job.kill()
    await _until(lambda: _reports(sink, job_id) == ["running", "done"])

    ended = sink.items[-1]
    assert (ended.label, ended.outcome) == ("server", "signalled")
    assert ended == await job.info()
    assert sink.ended is False
    await watch.kill()
    assert (sink.ended, sink.error) == (True, None)


async def test_a_watch_reports_a_job_that_was_there_only_when_it_changes(
    jobs: Workspace,
) -> None:
    before = await jobs.start_job(JobSpec(label="before", argv=JOB_RUN_FOREVER))
    finished = await jobs.start_job(JobSpec(label="finished", argv=JOB_HELLO))
    assert await finished.wait(timeout=20) is not None
    sink: ListSink[JobInfo] = ListSink()
    await jobs.watch_jobs(sink)

    after = await jobs.start_job(JobSpec(label="after", argv=JOB_HELLO))
    await before.kill()
    await _until(lambda: {info.label for info in sink.items} == {"before", "after"})
    await _until(lambda: sink.items[-1].status == "done")

    assert _reports(sink, (await before.info()).id) == ["done"]
    # Seen running or not, a job that ran to its end is reported over.
    assert _reports(sink, (await after.info()).id)[-1] == "done"


async def test_a_killed_watch_reports_nothing_more(jobs: Workspace) -> None:
    sink: ListSink[JobInfo] = ListSink()
    watch = await jobs.watch_jobs(sink)

    await watch.kill()
    await watch.kill()
    status = await watch.wait()
    job = await jobs.start_job(JobSpec(label="unseen", argv=JOB_HELLO))
    assert await job.wait(timeout=20) is not None
    await asyncio.sleep(0.2)

    assert (status.killed, status.exit_code) == (True, None)
    assert (sink.items, sink.ended, sink.error) == ([], True, None)


async def test_cancelling_the_wait_for_a_watch_stops_it(jobs: Workspace) -> None:
    sink: ListSink[JobInfo] = ListSink()
    watch = await jobs.watch_jobs(sink)

    waiting = asyncio.ensure_future(watch.wait())
    await asyncio.sleep(0.05)
    assert not waiting.done()
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    assert sink.ended is True
    assert (await watch.wait()).killed is True


async def test_closing_a_workspace_ends_its_watches(jobs: Workspace) -> None:
    handles_outlive_it(jobs)
    sink: ListSink[JobInfo] = ListSink()
    watch = await jobs.watch_jobs(sink)

    await jobs.aclose()

    assert (sink.ended, sink.error) == (True, None)
    assert (await watch.wait()).killed is True
    with pytest.raises(WorkspaceClosedError):
        await jobs.watch_jobs(ListSink())


async def test_a_watch_whose_sink_fails_ends_with_the_error(jobs: Workspace) -> None:
    class Refusing(ListSink[JobInfo]):
        async def put(self, item: JobInfo) -> None:
            raise RuntimeError("no room")

    sink = Refusing()
    watch = await jobs.watch_jobs(sink)

    await jobs.start_job(JobSpec(label="x", argv=JOB_HELLO))
    status = await asyncio.wait_for(watch.wait(), timeout=20)

    assert (status.killed, status.exit_code) == (False, 1)
    assert (sink.ended, sink.error) == (True, "no room")


async def test_two_watches_are_each_told(jobs: Workspace) -> None:
    first: ListSink[JobInfo] = ListSink()
    second: ListSink[JobInfo] = ListSink()
    await jobs.watch_jobs(first)
    await jobs.watch_jobs(second)

    job = await jobs.start_job(JobSpec(label="x", argv=JOB_HELLO))
    job_id = (await job.info()).id

    for sink in (first, second):
        await _until(lambda sink=sink: _reports(sink, job_id)[-1:] == ["done"])


@pytest.mark.parametrize(
    "fields",
    [
        {"argv": ()},
        {"argv": JOB_HELLO, "cap_seconds": 0},
        {"argv": JOB_HELLO, "cap_seconds": -1.0},
        {"argv": JOB_HELLO, "log_max_bytes": -1},
    ],
)
def test_a_job_spec_refuses_what_no_executor_could_run(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        JobSpec(label="x", **fields)  # type: ignore[arg-type]
