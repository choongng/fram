"""What the built-in tools return, word for word.

These pin the text, the `details` and the errors a model and a frontend see
from `read`, `write`, `edit` and `bash`, so that moving the tools behind the
executor interface cannot change them unnoticed.
"""

import asyncio
import getpass
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from tau_agent.tools import AgentTool
from tau_agent.types import JSONValue
from tau_coding import create_bash_tool, create_edit_tool, create_read_tool, create_write_tool
from tau_coding.tools import NO_OUTPUT, ToolInputError
from tau_exec.line_anchors import anchor_hash

pytestmark = pytest.mark.anyio


class Token:
    def __init__(self, cancelled: bool = False) -> None:
        self.cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self.cancelled


def row(number: int, text: str) -> str:
    return f"{number}#{anchor_hash(text)}| {text}"


posix_only = pytest.mark.skipif(os.name != "posix", reason="needs a POSIX system")
not_as_root = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="root may open any file"
)


def this_user() -> tuple[str, str]:
    """The user running the tests and their home directory, or skip the test."""
    try:
        user = getpass.getuser()
        home = str(Path(f"~{user}").expanduser())
    except (OSError, KeyError, RuntimeError):
        pytest.skip("this user cannot be looked up")
    if home.startswith("~"):
        pytest.skip("this user's home directory cannot be looked up")
    return user, home


# read


async def test_read_names_a_missing_file_by_its_full_path(tmp_path: Path) -> None:
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "sub/missing.txt"})

    assert str(error.value) == f"File not found: {tmp_path}/sub/missing.txt"


async def test_read_expands_the_home_directory_in_a_missing_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "~/missing.txt"})

    assert str(error.value) == f"File not found: {tmp_path}/home/missing.txt"


async def test_read_reports_a_link_that_leads_nowhere_as_not_found(tmp_path: Path) -> None:
    (tmp_path / "link").symlink_to(tmp_path / "gone")
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "link"})

    assert str(error.value) == f"File not found: {tmp_path}/link"


async def test_read_refuses_a_directory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "sub"})

    assert str(error.value) == f"Path is a directory: {tmp_path}/sub"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"path": "a.txt", "offset": -1}, "offset must be at least 0"),
        ({"path": "a.txt", "limit": 0}, "limit must be at least 1"),
        ({"path": "a.txt", "offset": "2"}, "offset must be an integer"),
        ({"path": "a.txt", "limit": 1.5}, "limit must be an integer"),
        ({"path": "a.txt", "offset": 4}, "Offset 4 is beyond end of file (2 lines total)"),
        ({"path": 3}, "path must be a string"),
    ],
)
async def test_read_refuses_arguments_it_cannot_honour(
    tmp_path: Path, arguments: dict[str, object], message: str
) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", arguments)  # type: ignore[arg-type]

    assert str(error.value) == message


async def test_read_returns_a_whole_file_with_its_path_and_truncation(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\rthree\n")
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "a.txt"})

    text = "\n".join([row(1, "one"), row(2, "two"), row(3, "three")])
    assert result.text == text
    assert result.details == {
        "path": f"{tmp_path}/a.txt",
        "truncation": {
            "content": text,
            "truncated": False,
            "truncated_by": None,
            "total_lines": 3,
            "total_bytes": len(text),
            "output_lines": 3,
            "output_bytes": len(text),
            "first_line_exceeds_limit": False,
            "max_lines": 2000,
            "max_bytes": 51200,
        },
    }


async def test_read_returns_an_empty_file_as_no_rows(tmp_path: Path) -> None:
    (tmp_path / "empty.txt").write_text("")
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": str(tmp_path / "empty.txt")})

    assert result.text == ""
    assert isinstance(result.details, dict)
    assert result.details["path"] == f"{tmp_path}/empty.txt"


async def test_read_says_how_to_continue_past_the_line_limit(tmp_path: Path) -> None:
    (tmp_path / "long.txt").write_text("".join(f"line {n}\n" for n in range(1, 2502)))
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "long.txt", "offset": 3})

    assert result.text.startswith(row(3, "line 3") + "\n")
    assert result.text.endswith(
        row(2002, "line 2002") + "\n\n[Showing lines 3-2002 of 2501. Use offset=2003 to continue.]"
    )


async def test_read_says_how_to_continue_past_the_byte_limit(tmp_path: Path) -> None:
    line = "x" * 100
    (tmp_path / "wide.txt").write_text("".join(f"{line}\n" for _ in range(1000)))
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "wide.txt"})

    shown = result.text.count("\n") - 1
    assert result.text.endswith(
        f"\n\n[Showing lines 1-{shown} of 1000 (50.0KB limit). Use offset={shown + 1} to continue.]"
    )
    assert isinstance(result.details, dict)
    truncation = result.details["truncation"]
    assert isinstance(truncation, dict)
    assert truncation["truncated_by"] == "bytes"
    assert truncation["output_lines"] == shown


async def test_read_points_at_sed_for_a_first_line_over_the_byte_limit(tmp_path: Path) -> None:
    (tmp_path / "one-line.txt").write_text("y" * 60_000)
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "one-line.txt"})

    assert result.text.startswith("[Line 1 is ")
    assert result.text.endswith(
        "KB, exceeds 50.0KB limit. Use bash: sed -n '1p' one-line.txt | head -c 51200]"
    )


async def test_read_fails_on_bytes_that_are_not_text(tmp_path: Path) -> None:
    (tmp_path / "binary.bin").write_bytes(b"\xff\xfe\x00\x01")
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(UnicodeDecodeError) as error:
        await tool.execute("call", {"path": "binary.bin"})

    assert str(error.value) == (
        "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"
    )


async def test_read_expands_another_users_home_in_a_missing_path(tmp_path: Path) -> None:
    user, home = this_user()
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": f"~{user}/tau-parity-no-such-file.txt"})

    assert str(error.value) == f"File not found: {home}/tau-parity-no-such-file.txt"


async def test_read_reports_a_path_no_file_can_have_as_not_found(tmp_path: Path) -> None:
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "a\x00b"})

    assert str(error.value) == f"File not found: {tmp_path}/a\x00b"


async def test_read_keeps_a_byte_order_mark_in_the_first_row(tmp_path: Path) -> None:
    (tmp_path / "bom.txt").write_bytes(b"\xef\xbb\xbfone\ntwo\n")
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "bom.txt"})

    assert result.text == "\n".join([row(1, "\ufeffone"), row(2, "two")])


@not_as_root
async def test_read_fails_as_the_filesystem_does_on_a_file_it_may_not_open(
    tmp_path: Path,
) -> None:
    (tmp_path / "locked.txt").write_text("secret")
    (tmp_path / "locked.txt").chmod(0)
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(PermissionError) as error:
        await tool.execute("call", {"path": "locked.txt"})

    assert str(error.value) == f"[Errno 13] Permission denied: '{tmp_path}/locked.txt'"


async def test_read_refuses_arguments_that_never_parsed(tmp_path: Path) -> None:
    tool = create_read_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"_raw_arguments": '{"path": "a.t'})

    assert str(error.value).startswith("The read call's arguments are not valid JSON after 13 ")
    assert "the read tool did not run." in str(error.value)


# write


async def test_write_reports_the_full_path_and_the_characters_written(tmp_path: Path) -> None:
    tool = create_write_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "sub/new.txt", "content": "héllo\n"})

    assert result.text == f"Successfully wrote to {tmp_path}/sub/new.txt."
    assert result.details == {"path": f"{tmp_path}/sub/new.txt", "characters": 6}
    assert (tmp_path / "sub" / "new.txt").read_bytes() == "héllo\n".encode()


async def test_write_replaces_a_file_and_expands_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "a.txt").write_text("old and longer")
    monkeypatch.setenv("HOME", str(home))
    tool = create_write_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "~/a.txt", "content": "new"})

    assert result.text == f"Successfully wrote to {home}/a.txt."
    assert (home / "a.txt").read_text() == "new"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"path": "a.txt", "content": 3}, "content must be a string"),
        ({"path": ["a.txt"], "content": "x"}, "path must be a string"),
        (
            {"path": "a.txt"},
            "`content` is missing: the call carried `path`, and this tool needs `content` "
            "too; nothing was run. Send the call again with `content`.",
        ),
    ],
)
async def test_write_refuses_arguments_it_cannot_honour(
    tmp_path: Path, arguments: dict[str, object], message: str
) -> None:
    tool = create_write_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", arguments)  # type: ignore[arg-type]

    assert str(error.value) == message
    assert not (tmp_path / "a.txt").exists()


async def test_write_fails_as_the_filesystem_does_under_a_file(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("in the way")
    tool = create_write_tool(cwd=tmp_path)

    with pytest.raises(FileExistsError) as error:
        await tool.execute("call", {"path": "file/new.txt", "content": "x"})

    assert str(error.value) == f"[Errno 17] File exists: '{tmp_path}/file'"


async def test_write_fails_as_the_filesystem_does_on_a_directory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    tool = create_write_tool(cwd=tmp_path)

    with pytest.raises(IsADirectoryError) as error:
        await tool.execute("call", {"path": "sub", "content": "x"})

    assert str(error.value) == f"[Errno 21] Is a directory: '{tmp_path}/sub'"


@posix_only
async def test_write_leaves_the_line_endings_it_is_given(tmp_path: Path) -> None:
    tool = create_write_tool(cwd=tmp_path)

    result = await tool.execute("call", {"path": "crlf.txt", "content": "a\r\nb\n"})

    assert result.details == {"path": f"{tmp_path}/crlf.txt", "characters": 5}
    assert (tmp_path / "crlf.txt").read_bytes() == b"a\r\nb\n"


# a home directory that cannot be found


@pytest.mark.parametrize(
    ("create_tool", "arguments"),
    [
        (create_read_tool, {}),
        (create_write_tool, {"content": "x"}),
        (create_edit_tool, {"edits": [{"oldText": "a", "newText": "b"}]}),
    ],
)
async def test_a_path_in_an_unknown_users_home_says_there_is_no_such_home(
    tmp_path: Path, create_tool: Callable[..., AgentTool], arguments: dict[str, JSONValue]
) -> None:
    tool = create_tool(cwd=tmp_path)

    # The exception's class is not part of what a model sees; its text is.
    with pytest.raises(Exception, match=r"^Could not determine home directory\.$"):
        await tool.execute("call", {"path": "~tau-parity-no-such-user/x", **arguments})


# edit


async def test_edit_reports_the_blocks_replaced_and_the_change(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    tool = create_edit_tool(cwd=tmp_path)

    result = await tool.execute(
        "call",
        {
            "path": "a.txt",
            "edits": [
                {"oldText": "two", "newText": "2"},
                {"oldText": "three", "newText": "3"},
            ],
        },
    )

    assert result.text == f"Successfully replaced 2 block(s) in {tmp_path}/a.txt."
    assert result.details == {
        "path": f"{tmp_path}/a.txt",
        "edits": 2,
        "diff": "  one\n- two\n- three\n+ 2\n+ 3",
        "patch": (
            f"--- {tmp_path}/a.txt\n+++ {tmp_path}/a.txt\n"
            "@@ -1,3 +1,3 @@\n one\n-two\n-three\n+2\n+3\n"
        ),
        "first_changed_line": 2,
    }
    # The file is read and written as text, so on POSIX its Windows line
    # endings come back as plain newlines.
    if os.name == "posix":
        assert (tmp_path / "a.txt").read_bytes() == b"one\n2\n3\n"


async def test_edit_accepts_the_legacy_single_replacement_form(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha beta\n")
    tool = create_edit_tool(cwd=tmp_path)
    assert tool.prepare_arguments is not None

    prepared = tool.prepare_arguments({"path": "a.txt", "oldText": "alpha", "newText": "A"})
    if asyncio.iscoroutine(prepared):
        prepared = await prepared
    result = await tool.execute("call", prepared)  # type: ignore[arg-type]

    assert result.text == f"Successfully replaced 1 block(s) in {tmp_path}/a.txt."
    assert (tmp_path / "a.txt").read_text() == "A beta\n"


async def test_edit_names_a_missing_file_and_a_directory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    tool = create_edit_tool(cwd=tmp_path)
    edits = [{"oldText": "a", "newText": "b"}]

    with pytest.raises(ToolInputError) as missing:
        await tool.execute("call", {"path": "gone.txt", "edits": edits})
    with pytest.raises(ToolInputError) as directory:
        await tool.execute("call", {"path": "sub", "edits": edits})

    assert str(missing.value) == f"Could not edit file: {tmp_path}/gone.txt. File not found."
    assert str(directory.value) == f"Could not edit file: {tmp_path}/sub. Path is a directory."


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ([], "Edit tool input is invalid. edits must contain at least one replacement."),
        ("nope", "Edit tool input is invalid. edits must contain at least one replacement."),
        (["x"], "edits[0] must be an object"),
        (
            [{"oldText": "a", "newText": 1}],
            "edits[0].oldText and edits[0].newText must be strings",
        ),
    ],
)
async def test_edit_refuses_edits_it_cannot_read(
    tmp_path: Path, edits: object, message: str
) -> None:
    (tmp_path / "a.txt").write_text("a\n")
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "a.txt", "edits": edits})  # type: ignore[dict-item]

    assert str(error.value) == message
    assert (tmp_path / "a.txt").read_text() == "a\n"


async def test_edit_names_the_file_when_the_text_is_not_found(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n")
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute(
            "call", {"path": "a.txt", "edits": [{"oldText": "beta", "newText": "b"}]}
        )

    assert str(error.value) == (
        f"Could not find the exact text in {tmp_path}/a.txt. The old text must match "
        "exactly including all whitespace and newlines."
    )
    assert (tmp_path / "a.txt").read_text() == "alpha\n"


EDITED_FILE = "alpha\nbeta\nbeta\ngamma\n"


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        (
            [{"oldText": "alpha", "newText": "A"}, {"oldText": "zeta", "newText": "Z"}],
            "Could not find edits[1] in {path}. The oldText must match exactly including "
            "all whitespace and newlines.",
        ),
        (
            [{"oldText": "alpha", "newText": "A"}, {"oldText": "beta", "newText": "B"}],
            "Found 2 occurrences of edits[1] in {path}. Each oldText must be unique. "
            "Please provide more context to make it unique.",
        ),
        (
            [{"oldText": "beta", "newText": "B"}],
            "Found 2 occurrences of the text in {path}. The text must be unique. "
            "Please provide more context to make it unique.",
        ),
        ([{"oldText": "", "newText": "B"}], "oldText must not be empty in {path}."),
        (
            [{"oldText": "alpha", "newText": "A"}, {"oldText": "", "newText": "B"}],
            "edits[1].oldText must not be empty in {path}.",
        ),
        (
            [{"oldText": "alpha", "newText": "alpha"}],
            "No changes made to {path}. The replacement produced identical content. "
            "This might indicate an issue with special characters or the text not "
            "existing as expected.",
        ),
        (
            [{"oldText": "alpha", "newText": "alpha"}, {"oldText": "gamma", "newText": "gamma"}],
            "No changes made to {path}. The replacements produced identical content.",
        ),
        (
            [
                {"oldText": "alpha\nbe", "newText": "x"},
                {"oldText": "a\nbeta\nbeta\ng", "newText": "y"},
            ],
            "Edits must not overlap",
        ),
    ],
)
async def test_edit_says_which_edit_it_could_not_apply(
    tmp_path: Path, edits: list[JSONValue], message: str
) -> None:
    (tmp_path / "e.txt").write_text(EDITED_FILE)
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "e.txt", "edits": edits})

    assert str(error.value) == message.format(path=f"{tmp_path}/e.txt")
    assert (tmp_path / "e.txt").read_text() == EDITED_FILE


@posix_only
async def test_edit_keeps_a_byte_order_mark_and_leaves_it_out_of_the_diff(
    tmp_path: Path,
) -> None:
    (tmp_path / "bom.txt").write_bytes(b"\xef\xbb\xbfone\r\ntwo\r\n")
    tool = create_edit_tool(cwd=tmp_path)

    result = await tool.execute(
        "call", {"path": "bom.txt", "edits": [{"oldText": "one", "newText": "1"}]}
    )

    assert isinstance(result.details, dict)
    assert result.details["diff"] == "- one\n+ 1\n  two"
    assert result.details["first_changed_line"] == 1
    # Read and written as text, so Windows line endings come back as this
    # platform's own.
    assert (tmp_path / "bom.txt").read_bytes() == b"\xef\xbb\xbf1\ntwo\n"


async def test_edit_expands_another_users_home_in_a_missing_path(tmp_path: Path) -> None:
    user, home = this_user()
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute(
            "call",
            {
                "path": f"~{user}/tau-parity-no-such-file.txt",
                "edits": [{"oldText": "a", "newText": "b"}],
            },
        )

    assert str(error.value) == (
        f"Could not edit file: {home}/tau-parity-no-such-file.txt. File not found."
    )


async def test_edit_reports_a_path_no_file_can_have_as_not_found(tmp_path: Path) -> None:
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "a\x00b", "edits": [{"oldText": "a", "newText": "b"}]})

    assert str(error.value) == f"Could not edit file: {tmp_path}/a\x00b. File not found."


@posix_only
async def test_edit_says_a_link_that_leads_back_to_itself_is_not_found(tmp_path: Path) -> None:
    (tmp_path / "loop").symlink_to("loop")
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", {"path": "loop", "edits": [{"oldText": "a", "newText": "b"}]})

    assert str(error.value) == f"Could not edit file: {tmp_path}/loop. File not found."


# bash


def details_without_duration(details: object) -> dict[str, object]:
    assert isinstance(details, dict)
    assert isinstance(details["duration_seconds"], float)
    return {key: value for key, value in details.items() if key != "duration_seconds"}


@posix_only
async def test_bash_returns_both_streams_and_the_exit_code(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    result = await tool.execute(
        "call", {"description": "Testing", "command": "echo out; echo err >&2; pwd; exit 3"}
    )

    assert result.text == f"out\nerr\n{tmp_path}\n\n\nCommand exited with code 3"
    assert details_without_duration(result.details) == {
        "command": "echo out; echo err >&2; pwd; exit 3",
        "exit_code": 3,
        "timed_out": False,
        "timeout_seconds": 600.0,
        "cancelled": False,
        "shell_command_prefix_applied": False,
    }


@posix_only
async def test_bash_says_when_a_command_printed_nothing(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path, default_timeout=None)

    quiet = await tool.execute("call", {"description": "Testing", "command": "true"})
    failed = await tool.execute("call", {"description": "Testing", "command": "false"})

    assert quiet.text == NO_OUTPUT
    assert details_without_duration(quiet.details) == {
        "command": "true",
        "exit_code": 0,
        "timed_out": False,
        "timeout_seconds": None,
        "cancelled": False,
        "shell_command_prefix_applied": False,
    }
    assert failed.text == "(no output)\n\nCommand exited with code 1"


@posix_only
async def test_bash_replaces_bytes_that_are_not_text(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    result = await tool.execute(
        "call", {"description": "Testing", "command": "printf 'a\\377b\\303'; printf '\\251c'"}
    )

    # An invalid byte is replaced; a character split across two writes is not.
    assert result.text == "a�béc"


@posix_only
async def test_bash_reports_a_timeout_with_the_output_so_far(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    result = await tool.execute(
        "call", {"description": "Testing", "command": "echo started; sleep 30", "timeout": 0.3}
    )

    assert result.text == "started\n\n\nCommand timed out after 0.3 seconds"
    assert details_without_duration(result.details) == {
        "command": "echo started; sleep 30",
        "exit_code": -9,
        "timed_out": True,
        "timeout_seconds": 0.3,
        "cancelled": False,
        "shell_command_prefix_applied": False,
    }


@posix_only
async def test_bash_says_when_the_timeout_was_the_default(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path, default_timeout=0.3)

    result = await tool.execute("call", {"description": "Testing", "command": "sleep 30"})

    assert result.text == (
        "(no output)\n\nCommand timed out after 0.3 seconds (the default; pass a larger "
        "`timeout` if the command is expected to run longer)"
    )


@posix_only
async def test_bash_returns_what_a_cancelled_command_printed(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path, shell_command_prefix=" export GREETING=hi ")
    token = Token()

    running = asyncio.ensure_future(
        tool.execute(
            "call", {"description": "Testing", "command": "echo $GREETING; sleep 30"}, token
        )
    )
    await asyncio.sleep(0.4)
    token.cancelled = True
    result = await asyncio.wait_for(running, timeout=5)

    assert result.text == "hi\n\n\nCommand cancelled"
    assert details_without_duration(result.details) == {
        "command": "echo $GREETING; sleep 30",
        "exit_code": -9,
        "timed_out": False,
        "timeout_seconds": 600.0,
        "cancelled": True,
        "shell_command_prefix_applied": True,
    }


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            {"description": "Testing", "command": "true", "timeout": 0},
            "timeout must be greater than 0",
        ),
        ({"description": "Testing", "command": "true", "timeout": "5"}, "timeout must be a number"),
        ({"description": "Testing", "command": 5}, "command must be a string"),
    ],
)
async def test_bash_refuses_arguments_it_cannot_honour(
    tmp_path: Path, arguments: dict[str, object], message: str
) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute("call", arguments)  # type: ignore[arg-type]

    assert str(error.value) == message


async def test_bash_does_not_start_a_command_already_cancelled(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as error:
        await tool.execute(
            "call", {"description": "Testing", "command": "touch ran"}, Token(cancelled=True)
        )

    assert str(error.value) == "Command cancelled"
    assert not (tmp_path / "ran").exists()


def test_bash_rejects_a_default_timeout_that_is_not_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="default_timeout must be greater than 0"):
        create_bash_tool(cwd=tmp_path, default_timeout=0)
