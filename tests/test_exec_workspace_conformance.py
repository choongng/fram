"""What every `Workspace` implementation must do, checked against each of them.

Each test takes a `Subject`: a workspace and the few facts about it a test
cannot learn through the interface. Add an implementation by adding a factory to
`SUBJECTS`; the whole suite then runs against it.

Symbolic links are not here. `FakeWorkspace` has none, so the cases that need
them are with the implementations that do (`test_exec_local_workspace.py`).
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pytest

from tau_exec import (
    ExecSpec,
    ListSink,
    LocalWorkspace,
    TextEdit,
    ToolInputError,
    Workspace,
    WsPath,
    run,
)
from tau_exec.line_anchors import anchored_rows
from tau_exec.testing import FAKE_ROOT, FakeExecResult, FakeWorkspace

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


@dataclass(frozen=True, slots=True)
class Subject:
    workspace: Workspace
    known_program: str
    """A program `which` must find."""
    add_program: Callable[[str], None]
    """Put a runnable program at a path relative to the root."""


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
    workspace.script(PRINT_ON_BOTH_STREAMS, output="out\nerr\n")
    return Subject(workspace, known_program="sh", add_program=workspace.add_program)


def local_subject(tmp_path: Path) -> Subject:
    root = tmp_path / "project"
    root.mkdir()
    workspace = LocalWorkspace(root, state_dir=tmp_path / "state")

    def add_program(path: str) -> None:
        program = root / path
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_bytes(b"#!/bin/sh\n")
        program.chmod(0o755)

    return Subject(
        workspace, known_program="sh" if os.name == "posix" else "cmd", add_program=add_program
    )


SUBJECTS: dict[str, Callable[[Path], Subject]] = {"fake": fake_subject, "local": local_subject}
# `LocalWorkspace` does not run commands yet, so the exec cases leave it out.
EXEC_SUBJECTS = ("fake",)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=sorted(SUBJECTS))
async def subject(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Subject]:
    made = SUBJECTS[request.param](tmp_path)
    yield made
    await made.workspace.aclose()


@pytest.fixture
def workspace(subject: Subject) -> Workspace:
    return subject.workspace


@pytest.fixture(params=EXEC_SUBJECTS)
async def exec_workspace(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[Workspace]:
    made = SUBJECTS[request.param](tmp_path)
    yield made.workspace
    await made.workspace.aclose()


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


async def test_relative_paths_resolve_against_the_root(workspace: Workspace) -> None:
    root = (await workspace.info()).root
    written = await workspace.write_file("notes.txt", b"hi")

    by_absolute_path = await workspace.stat(written.path)

    assert written.path not in ("notes.txt", "")
    assert written.path.startswith(root)
    assert by_absolute_path == await workspace.stat("notes.txt")
    assert by_absolute_path is not None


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


async def test_exec_streams_output_then_ends_the_sink_once(exec_workspace: Workspace) -> None:
    sink: ListSink[bytes] = ListSink()

    process = await exec_workspace.exec(ExecSpec(command=PRINT_HELLO), sink)
    status = await process.wait()

    assert b"".join(sink.items) == b"hello"
    assert (sink.ended, sink.error) == (True, None)
    assert (status.exit_code, status.timed_out, status.killed) == (0, False, False)
    assert status.duration_seconds >= 0


async def test_exec_reports_a_failing_exit_code_with_its_output(exec_workspace: Workspace) -> None:
    output, status = await run(exec_workspace, ExecSpec(command=EXIT_THREE))

    assert output == b"failing"
    assert (status.exit_code, status.timed_out, status.killed) == (3, False, False)


async def test_exec_runs_an_argv_without_a_shell(exec_workspace: Workspace) -> None:
    output, status = await run(exec_workspace, ExecSpec(argv=PRINT_ARGV))

    assert output == b"from argv"
    assert status.exit_code == 0


async def test_wait_may_be_asked_again(exec_workspace: Workspace) -> None:
    process = await exec_workspace.exec(ExecSpec(command=PRINT_HELLO), ListSink())

    assert await process.wait() == await process.wait()


async def test_kill_stops_a_running_command_and_keeps_its_status(exec_workspace: Workspace) -> None:
    sink: ListSink[bytes] = ListSink()
    process = await exec_workspace.exec(ExecSpec(command=RUN_FOREVER), sink)

    await process.kill()
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert (status.timed_out, status.killed) == (False, True)
    assert status.exit_code != 0
    assert sink.ended


async def test_a_timeout_stops_the_command_and_keeps_its_output(exec_workspace: Workspace) -> None:
    output, status = await asyncio.wait_for(
        run(exec_workspace, ExecSpec(command=RUN_FOREVER, timeout=0.2)), timeout=5
    )

    assert output == b"started"
    assert (status.timed_out, status.killed) == (True, True)
    assert 0.2 <= status.duration_seconds < 5


async def test_cancelling_the_wait_stops_the_command(exec_workspace: Workspace) -> None:
    sink: ListSink[bytes] = ListSink()
    process = await exec_workspace.exec(ExecSpec(command=RUN_FOREVER), sink)
    waiting = asyncio.create_task(process.wait())
    await asyncio.sleep(0.05)

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert status.killed
    assert sink.ended


async def test_aclose_stops_commands_still_running(exec_workspace: Workspace) -> None:
    sink: ListSink[bytes] = ListSink()
    process = await exec_workspace.exec(ExecSpec(command=RUN_FOREVER), sink)

    await exec_workspace.aclose()
    status = await asyncio.wait_for(process.wait(), timeout=5)

    assert status.killed
    assert sink.ended


async def test_exec_runs_in_the_root_unless_given_a_directory(exec_workspace: Workspace) -> None:
    root = (await exec_workspace.info()).root
    await exec_workspace.write_file("sub/keep.txt", b"")

    at_root, _ = await run(exec_workspace, ExecSpec(command=PRINT_CWD))
    relative, _ = await run(exec_workspace, ExecSpec(command=PRINT_CWD, cwd=WsPath("sub")))
    absolute, _ = await run(exec_workspace, ExecSpec(command=PRINT_CWD, cwd=WsPath(f"{root}/sub")))

    assert at_root == f"{root}\n".encode()
    assert relative == f"{root}/sub\n".encode()
    assert absolute == relative


async def test_exec_in_a_directory_that_is_not_there_fails_to_start(
    exec_workspace: Workspace,
) -> None:
    await exec_workspace.write_file("plain.txt", b"")

    with pytest.raises(FileNotFoundError):
        await exec_workspace.exec(ExecSpec(command=PRINT_CWD, cwd=WsPath("absent")), ListSink())
    with pytest.raises(NotADirectoryError):
        await exec_workspace.exec(ExecSpec(command=PRINT_CWD, cwd=WsPath("plain.txt")), ListSink())


async def test_exec_adds_env_to_the_environment_of_the_command(exec_workspace: Workspace) -> None:
    without, _ = await run(exec_workspace, ExecSpec(command=PRINT_ADDED_VARIABLE))
    added, _ = await run(
        exec_workspace, ExecSpec(command=PRINT_ADDED_VARIABLE, env={"TAU_EXEC_ADDED": "added"})
    )

    assert (without, added) == (b"", b"added")


async def test_exec_gives_the_command_its_stdin_or_an_empty_one(exec_workspace: Workspace) -> None:
    without, status = await asyncio.wait_for(
        run(exec_workspace, ExecSpec(argv=COPY_STDIN)), timeout=5
    )
    supplied, _ = await run(exec_workspace, ExecSpec(argv=COPY_STDIN, stdin=b"piped in\n"))

    assert (without, status.exit_code) == (b"", 0)
    assert supplied == b"piped in\n"


async def test_exec_merges_stderr_into_the_one_stream(exec_workspace: Workspace) -> None:
    output, _ = await run(exec_workspace, ExecSpec(command=PRINT_ON_BOTH_STREAMS))

    assert sorted(output.split()) == [b"err", b"out"]


class RefusingSink:
    """A sink whose receiver has gone away. It records how it was ended."""

    def __init__(self) -> None:
        self.ends: list[str | None] = []

    async def put(self, item: bytes) -> None:
        raise ConnectionError("receiver went away")

    async def end(self, error: str | None = None) -> None:
        self.ends.append(error)


async def test_a_sink_that_fails_is_ended_once_with_the_error(exec_workspace: Workspace) -> None:
    sink = RefusingSink()
    process = await exec_workspace.exec(ExecSpec(command=PRINT_HELLO), sink)

    with pytest.raises(ConnectionError, match="receiver went away"):
        await asyncio.wait_for(process.wait(), timeout=5)
    await process.kill()

    assert sink.ends == ["receiver went away"]
