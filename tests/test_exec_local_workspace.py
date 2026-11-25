"""`LocalWorkspace` beyond the shared contract: what only a real directory has."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import pytest

import tau_exec.local as local_module
from tau_coding.tools import create_edit_tool
from tau_exec import EditResult, LocalWorkspace, TextEdit

pytestmark = pytest.mark.anyio

needs_symlinks = pytest.mark.skipif(os.name != "posix", reason="needs POSIX symbolic links")
needs_posix = pytest.mark.skipif(os.name != "posix", reason="needs POSIX users and modes")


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
