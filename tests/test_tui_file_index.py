"""The prompt's file completion, fed from a session's workspace."""

from __future__ import annotations

from pathlib import Path

import pytest

from tau_coding.commands import create_default_command_registry
from tau_coding.tui.autocomplete import (
    CompletionFiles,
    FileEntry,
    HostFiles,
    build_completion_state,
)
from tau_coding.tui.file_index import WorkspaceFileIndex
from tau_exec import LocalWorkspace
from tau_exec.testing import FAKE_ROOT, FakeWorkspace

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _displays(text: str, files: CompletionFiles) -> list[str]:
    state = build_completion_state(
        text,
        command_registry=create_default_command_registry(),
        skills=(),
        prompt_templates=(),
        files=files,
    )
    return [item.display for item in state.items]


async def test_the_index_knows_nothing_until_its_first_walk_ends() -> None:
    workspace = FakeWorkspace({"src/app.py": "", "README.md": ""})
    changes: list[None] = []
    index = WorkspaceFileIndex(workspace, on_change=lambda: changes.append(None))

    assert index.tree() == ()
    assert index.busy
    await index.wait()

    assert index.tree() == (("README.md", False), ("src", True), ("src/app.py", False))
    assert changes == [None]
    assert not index.busy


async def test_completion_reads_the_workspace_and_not_the_host(tmp_path: Path) -> None:
    workspace = FakeWorkspace({"src/app.py": "", "docs/guide.md": ""})
    index = WorkspaceFileIndex(workspace)
    index.refresh()
    await index.wait()

    assert _displays("look at @app", index) == ["@src/app.py"]
    assert _displays("! cat do", index) == ["docs/"]
    assert not Path(FAKE_ROOT).exists()


async def test_the_walk_skips_the_folders_completion_ignores() -> None:
    workspace = FakeWorkspace({"node_modules/pkg/index.js": "", ".git/HEAD": "", "a.py": ""})
    index = WorkspaceFileIndex(workspace)
    index.refresh()
    await index.wait()

    assert index.tree() == (("a.py", False),)


async def test_a_question_starts_a_fresh_look_once_the_last_one_is_old() -> None:
    workspace = FakeWorkspace({"a.py": ""})
    now = [0.0]
    changes: list[None] = []
    index = WorkspaceFileIndex(
        workspace,
        on_change=lambda: changes.append(None),
        refresh_seconds=2.0,
        clock=lambda: now[0],
    )
    index.tree()
    await index.wait()
    workspace.add_file("b.py")

    index.tree()
    assert not index.busy
    now[0] = 3.0
    assert index.tree() == (("a.py", False),)
    await index.wait()

    assert index.tree() == (("a.py", False), ("b.py", False))
    assert len(changes) == 2


async def test_a_look_that_finds_nothing_new_reports_no_change() -> None:
    workspace = FakeWorkspace({"a.py": ""})
    changes: list[None] = []
    index = WorkspaceFileIndex(workspace, on_change=lambda: changes.append(None))
    index.refresh()
    await index.wait()
    index.refresh()
    await index.wait()

    assert len(changes) == 1


async def test_a_directory_outside_the_tree_is_listed_when_first_asked_for() -> None:
    workspace = FakeWorkspace({"a.py": ""}, root="/work/project")
    workspace.add_file("/work/sibling/notes.md")
    index = WorkspaceFileIndex(workspace)

    assert index.children("..") is None
    await index.wait()

    assert index.children("..") == (FileEntry("project", True), FileEntry("sibling", True))
    assert _displays("@../s", index) == ["@../sibling/"]


async def test_a_missing_directory_is_not_one() -> None:
    index = WorkspaceFileIndex(FakeWorkspace({"a.py": ""}))
    index.children("nowhere")
    await index.wait()

    assert index.children("nowhere") is None


async def test_the_walk_stops_at_its_limit() -> None:
    workspace = FakeWorkspace({f"f{number:02}.py": "" for number in range(20)})
    index = WorkspaceFileIndex(workspace, max_paths=5)
    index.refresh()
    await index.wait()

    assert len(index.tree()) == 5


async def test_a_closed_index_starts_nothing() -> None:
    index = WorkspaceFileIndex(FakeWorkspace({"a.py": ""}))
    index.close()

    assert index.tree() == ()
    assert not index.busy


async def test_the_index_offers_what_the_host_walk_offers(tmp_path: Path) -> None:
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "mod.py").write_text("", encoding="utf-8")
    (tmp_path / "Zeta.md").write_text("", encoding="utf-8")
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "one.txt").write_text("", encoding="utf-8")
    workspace = LocalWorkspace(tmp_path)
    index = WorkspaceFileIndex(workspace)
    index.refresh()
    await index.wait()
    host = HostFiles(tmp_path)

    # The same paths. The order differs: the index goes level by level.
    assert sorted(index.tree()) == sorted(host.tree())
    assert index.children("src") == host.children("src")
    await workspace.aclose()


async def test_the_walk_goes_level_by_level() -> None:
    workspace = FakeWorkspace({"a/deep/er/x.py": "", "b/y.py": "", "top.py": ""})
    index = WorkspaceFileIndex(workspace)
    index.refresh()
    await index.wait()

    assert [path for path, _ in index.tree()] == [
        "a",
        "b",
        "top.py",
        "a/deep",
        "b/y.py",
        "a/deep/er",
        "a/deep/er/x.py",
    ]


async def test_a_large_directory_does_not_keep_the_ones_beside_it_from_the_index() -> None:
    files = {f"zzz-huge/f{number:03}.py": "" for number in range(200)}
    files |= {"alpha/one.py": "", "beta/two.py": ""}
    index = WorkspaceFileIndex(FakeWorkspace(files), max_paths=20)
    index.refresh()
    await index.wait()

    paths = [path for path, _ in index.tree()]
    assert len(paths) == 20
    assert {"alpha/one.py", "beta/two.py"} <= set(paths)


async def test_the_walk_shows_a_linked_directory_without_going_into_it(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    (outside / "many").mkdir(parents=True)
    (outside / "many" / "deep.txt").write_text("", encoding="utf-8")
    project = tmp_path / "project"
    (project / "alpha").mkdir(parents=True)
    (project / "alpha" / "one.txt").write_text("", encoding="utf-8")
    (project / "linked").symlink_to(outside, target_is_directory=True)
    (project / "loop").symlink_to(project, target_is_directory=True)
    (project / "note").symlink_to(project / "alpha" / "one.txt")
    workspace = LocalWorkspace(project)
    index = WorkspaceFileIndex(workspace)
    index.refresh()
    await index.wait()

    assert index.tree() == (
        ("alpha", True),
        ("linked", True),
        ("loop", True),
        ("note", False),
        ("alpha/one.txt", False),
    )
    assert _displays("@deep", index) == []
    # Asked for by name, as a shell path is, what the link leads to is listed.
    assert index.children("linked") is None
    await index.wait()
    assert index.children("linked") == (FileEntry("many", True),)
    assert _displays("! ls linked/m", index) == ["linked/many/"]
    await workspace.aclose()
