"""`read`, `write` and `edit` list the file they touched as a ref, when asked.

Without `lists_refs` they list nothing (`test_builtin_tool_parity.py` pins
their `details` word for word). With it, a ref table can take what they list.
"""

from pathlib import Path

import pytest

from tau_agent import refs
from tau_coding import create_edit_tool, create_read_tool, create_write_tool
from tau_exec import file_refs
from tau_exec.local import LocalWorkspace

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def listed(details: object) -> list[object] | None:
    assert isinstance(details, dict)
    return details.get("refs")


async def test_without_being_asked_the_tools_list_nothing(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\n")
    read = await create_read_tool(cwd=tmp_path).execute("c", {"path": "a.txt"})
    write = await create_write_tool(cwd=tmp_path).execute("c", {"path": "b.txt", "content": "x"})
    edit = await create_edit_tool(cwd=tmp_path).execute(
        "c", {"path": "a.txt", "edits": [{"oldText": "one", "newText": "1"}]}
    )
    assert [listed(r.details) for r in (read, write, edit)] == [None, None, None]


async def test_a_read_lists_the_whole_file_it_showed(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    tool = create_read_tool(cwd=tmp_path, lists_refs=True)
    result = await tool.execute("c", {"path": "a.txt"})
    path = f"{tmp_path}/a.txt"
    item = {"ref": "a.txt", "title": "a.txt", "text": "one\ntwo\n", "code": True, "path": path}
    assert listed(result.details) == [item]


async def test_a_read_of_some_lines_lists_only_those(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\nfour\n")
    tool = create_read_tool(cwd=tmp_path, lists_refs=True)
    result = await tool.execute("c", {"path": "a.txt", "offset": 2, "limit": 2})
    [item] = listed(result.details)  # type: ignore[misc]
    assert (item["title"], item["text"]) == ("a.txt (lines 2-3)", "two\nthree\n")  # type: ignore[index]


async def test_a_file_outside_the_workspace_is_not_listed(tmp_path: Path) -> None:
    (tmp_path / "box").mkdir()
    (tmp_path / "secret.txt").write_text("s\n")
    box = tmp_path / "box"
    read = create_read_tool(cwd=box, lists_refs=True)
    write = create_write_tool(cwd=box, lists_refs=True)
    shown = await read.execute("c", {"path": str(tmp_path / "secret.txt")})
    written = await write.execute("c", {"path": str(tmp_path / "out.txt"), "content": "o\n"})
    assert listed(shown.details) is None
    assert listed(written.details) is None


async def test_a_read_whose_workspace_cannot_say_its_root_still_shows_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("one\n")
    tool = create_read_tool(cwd=tmp_path, lists_refs=True)

    async def lost(*args: object, **kwargs: object) -> object:
        raise RuntimeError("the connection was lost")

    monkeypatch.setattr(LocalWorkspace, "info", lost)
    result = await tool.execute("c", {"path": "a.txt"})
    assert "one" in result.text
    assert listed(result.details) is None


async def test_what_was_written_or_edited_is_listed_as_it_now_is(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x = 1\n")
    write = create_write_tool(cwd=tmp_path, lists_refs=True)
    edit = create_edit_tool(cwd=tmp_path, lists_refs=True)
    written = await write.execute("c", {"path": "sub/b.txt", "content": "y = 3\n"})
    edited = await edit.execute("c", {"path": "a.txt", "edits": [{"oldText": "1", "newText": "2"}]})
    [new] = listed(written.details)  # type: ignore[misc]
    [changed] = listed(edited.details)  # type: ignore[misc]
    assert (new["ref"], new["text"]) == ("sub/b.txt", "y = 3\n")  # type: ignore[index]
    assert (changed["ref"], changed["text"]) == ("a.txt", "x = 2\n")  # type: ignore[index]


async def test_an_edit_that_cannot_read_the_file_back_still_reports_the_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("x = 1\n")
    tool = create_edit_tool(cwd=tmp_path, lists_refs=True)

    async def lost(*args: object, **kwargs: object) -> object:
        raise RuntimeError("the connection was lost")

    # The edit is made before the file is read back to list it; a failed
    # read-back must not report the edit as failed, or the model would make
    # it again.
    monkeypatch.setattr(LocalWorkspace, "read_file", lost)
    result = await tool.execute("c", {"path": "a.txt", "edits": [{"oldText": "1", "newText": "2"}]})

    assert result.text == f"Successfully replaced 1 block(s) in {tmp_path}/a.txt."
    assert listed(result.details) is None
    assert (tmp_path / "a.txt").read_text() == "x = 2\n"


def test_the_file_tools_list_a_file_in_the_shape_a_ref_table_reads() -> None:
    assert file_refs.REFS == refs.REFS
    assert file_refs.TEXT_CHARS == refs.TEXT_CHARS
    listed = file_refs.file_refs("/w", "/w/a.py", "x" * 3000)
    item = {"ref": "a.py", "title": "a.py", "text": "x" * 2001, "code": True, "path": "/w/a.py"}
    assert listed == refs.ref_details([item])
    table = refs.RefTable()
    table.record("files", listed)
    [kept] = table.resolve(["/w/a.py"])
    assert kept.cut and len(kept.text) <= refs.TEXT_CHARS + 2
    for path, data in [
        ("/x/a.py", "x"),
        ("/w/a.py", b"\xff"),
        ("/w/a.py", " \n"),
        ("/w/", "x"),
        ("/w/../x/a.py", "x"),
        ("/w\\a.py", "x"),  # on POSIX a backslash is part of a name
    ]:
        assert file_refs.file_refs("/w", path, data) == {}, path

    def ref(root: str, path: str) -> object:
        return file_refs.file_refs(root, path, "x")["refs"][0]["ref"]  # type: ignore[index]

    assert ref("/w/", "/w/sub/../a.py") == "a.py"
    assert ref("C:\\w", "c:\\w\\sub\\a.py") == "sub/a.py"
    assert file_refs.file_refs("C:\\w", "D:\\w\\a.py", "x") == {}
    # A start cut mid-character keeps what came before it.
    cut = file_refs.file_refs("/w", "/w/a.py", "é".encode() * 3000 + b"\xc3", whole=False)
    assert cut["refs"][0]["text"] == "é" * 2001  # type: ignore[index]
