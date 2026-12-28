import asyncio
import base64
import os
import shlex
import shutil
import sys
import tempfile
import threading
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep

import pytest
from PIL import Image

import tau_coding.tool_proxy
import tau_exec.local
import tau_exec.local_process
from coding_tool_helpers import local_coding_tools
from fifo_helpers import writerless_fifo
from pi_event_helpers import assistant_done
from tau_agent import (
    AgentHarness,
    AgentHarnessConfig,
    AssistantMessage,
    ImageContent,
    ToolCall,
    ToolExecutionEndEvent,
    ToolResultMessage,
)
from tau_agent.tool_arguments import argument_problems
from tau_agent.tools import ToolReportedError
from tau_ai import FakeProvider
from tau_coding import (
    ImageSupportState,
    create_bash_tool,
    create_edit_tool,
    create_read_tool,
    create_write_tool,
)
from tau_coding.tools import (
    BASH_TIMEOUT_ENV_VAR,
    DEFAULT_BASH_TIMEOUT_SECONDS,
    ToolInputError,
)
from tau_exec import EditResult, FileChunk, FileStat, LocalWorkspace, TextEdit, ToolSpec
from tau_exec.bash_tool import MISSING_DESCRIPTION_NOTE
from tau_exec.edit_tool import EDIT_TOOL_SPEC, prepare_edit_arguments
from tau_exec.image_processing import DEFAULT_MAX_SOURCE_IMAGE_BYTES
from tau_exec.line_anchors import anchor_hash
from tau_exec.read_tool import READ_TOOL_SPEC
from tau_exec.testing import FAKE_ROOT, FakeWorkspace
from tau_exec.write_tool import WRITE_TOOL_SPEC


def image_bytes(format_name: str = "PNG", *, size: tuple[int, int] = (8, 6)) -> bytes:
    output = BytesIO()
    Image.new("RGB", size, "navy").save(output, format=format_name)
    return output.getvalue()


def animated_png_bytes() -> bytes:
    png = image_bytes()
    idat_offset = png.index(b"IDAT") - 4
    animated_chunk = b"\x00\x00\x00\x08acTL\x00\x00\x00\x02\x00\x00\x00\x00" + b"\x00" * 4
    return png[:idat_offset] + animated_chunk + png[idat_offset:]


class FakeCancellationToken:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def is_cancelled(self) -> bool:
        return self.cancelled


@pytest.mark.anyio
async def test_the_builtin_tools_are_read_write_edit_and_bash(tmp_path: Path) -> None:
    tools = local_coding_tools(tmp_path)

    assert [tool.name for tool in tools] == ["read", "write", "edit", "bash"]
    edit_tool = tools[2]
    assert edit_tool.prompt_snippet is not None
    assert "Use edit for precise changes" in edit_tool.prompt_guidelines[0]
    assert "present-participle description" in tools[3].prompt_guidelines[0]


def test_bash_tool_schema_offers_optional_display_description(tmp_path: Path) -> None:
    definition = create_bash_tool(cwd=tmp_path)
    properties = definition.parameters["properties"]

    assert isinstance(properties, dict)
    assert properties["description"]["type"] == "string"
    assert "present-participle summary" in properties["description"]["description"]
    assert definition.parameters["required"] == ["command"]
    assert (
        argument_problems(definition.parameters, {"description": "Testing", "command": "ls"}) == []
    )


def test_edit_tool_prepares_legacy_arguments_to_fit_its_schema() -> None:
    for arguments in (
        {"path": "a.txt", "oldText": "alpha", "newText": "A"},
        {"path": "a.txt", "edits": '[{"oldText": "alpha", "newText": "A"}]'},
    ):
        prepared = prepare_edit_arguments(arguments)
        assert prepared["edits"] == [{"oldText": "alpha", "newText": "A"}]
        assert argument_problems(EDIT_TOOL_SPEC.parameters, prepared) == []


def test_tool_definitions_expose_pi_style_prompt_metadata() -> None:
    assert EDIT_TOOL_SPEC.prompt_snippet is not None
    assert EDIT_TOOL_SPEC.prompt_snippet.startswith("Make precise file edits")
    assert len(EDIT_TOOL_SPEC.prompt_guidelines) == 4


def test_read_tool_schema_defines_line_controls_as_integers() -> None:
    properties = READ_TOOL_SPEC.parameters["properties"]

    assert isinstance(properties, dict)
    assert properties["offset"]["type"] == "integer"
    assert properties["limit"]["type"] == "integer"


@pytest.mark.anyio
async def test_read_tool_reads_file_with_offset_and_limit(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("one\ntwo\nthree\n")
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "notes.txt", "offset": 2, "limit": 1})

    assert result.text
    # Three lines: the final newline ends "three" and starts no fourth.
    assert result.text == (
        f"2#{anchor_hash('two')}| two\n\n[1 more lines in file. Use offset=3 to continue.]"
    )
    assert result.details is not None
    assert result.details["path"] == str(path)
    assert isinstance(result.details["truncation"], dict)


@pytest.mark.anyio
async def test_read_tool_returns_images_as_model_content(tmp_path: Path) -> None:
    image_data = image_bytes()
    path = tmp_path / "diagram.png"
    path.write_bytes(image_data)
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "diagram.png"})

    assert result.text == "Read image file [image/png]"
    image = next(block for block in result.content if isinstance(block, ImageContent))
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data) == image_data
    assert result.details == {
        "path": str(path),
        "source_mime_type": "image/png",
        "mime_type": "image/png",
        "bytes": len(image_data),
        "processed_bytes": len(image_data),
        "width": 8,
        "height": 6,
    }


@pytest.mark.anyio
async def test_read_tool_detects_images_by_content_not_extension(tmp_path: Path) -> None:
    path = tmp_path / "diagram.txt"
    path.write_bytes(image_bytes())
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "diagram.txt"})

    assert any(isinstance(block, ImageContent) for block in result.content)


@pytest.mark.anyio
async def test_read_tool_resizes_over_dimension_images(tmp_path: Path) -> None:
    path = tmp_path / "large.png"
    path.write_bytes(image_bytes(size=(2_500, 100)))
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "large.png"})

    assert "Image resized from 2500x100 to 2000x80" in result.text
    image = next(block for block in result.content if isinstance(block, ImageContent))
    with Image.open(BytesIO(base64.b64decode(image.data))) as processed:
        assert processed.size == (2_000, 80)


@pytest.mark.anyio
async def test_read_tool_explicitly_omits_images_for_text_only_model(tmp_path: Path) -> None:
    path = tmp_path / "galaxy.png"
    path.write_bytes(image_bytes())
    image_support = ImageSupportState(supported=False)
    tool = create_read_tool(cwd=tmp_path, image_support=image_support)

    omitted = await tool.execute("test-call", {"path": "galaxy.png"})

    assert "current model does not support image input" in omitted.text
    assert "do not infer or describe" in omitted.text
    assert "switch to a vision-capable model" in omitted.text
    assert not any(isinstance(block, ImageContent) for block in omitted.content)

    image_support.supported = True
    attached = await tool.execute("test-call", {"path": "galaxy.png"})

    assert any(isinstance(block, ImageContent) for block in attached.content)


@pytest.mark.anyio
async def test_read_tool_converts_bmp_to_png(tmp_path: Path) -> None:
    path = tmp_path / "legacy.bmp"
    path.write_bytes(image_bytes("BMP"))
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "legacy.bmp"})

    assert "Read image file [image/png]" in result.text
    assert "Image converted from image/bmp to image/png" in result.text
    image = next(block for block in result.content if isinstance(block, ImageContent))
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data).startswith(b"\x89PNG\r\n\x1a\n")
    assert result.details is not None
    assert result.details["source_mime_type"] == "image/bmp"


@pytest.mark.anyio
async def test_read_tool_reports_decode_failure_without_attachment(tmp_path: Path) -> None:
    malformed = (
        b"\x89PNG\r\n\x1a\n"
        b"\x00\x00\x00\x0dIHDR" + b"\x00" * 17 + b"\x00\x00\x00\x00IDAT" + b"\x00" * 4
    )
    (tmp_path / "broken.png").write_bytes(malformed)
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "broken.png"})

    assert "Image omitted: could not decode a valid image" in result.text
    assert not any(isinstance(block, ImageContent) for block in result.content)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("filename", "data", "reason"),
    [
        ("animated.png", animated_png_bytes(), "animated PNG images are not supported"),
        ("image.jxl", b"\xff\xd8\xff\xf7not-jpeg", "JPEG XL images are not supported"),
    ],
)
async def test_read_tool_reports_known_unsupported_image_variants(
    tmp_path: Path, filename: str, data: bytes, reason: str
) -> None:
    (tmp_path / filename).write_bytes(data)
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": filename})

    assert reason in result.text
    assert not any(isinstance(block, ImageContent) for block in result.content)


class OversizedFileWorkspace(LocalWorkspace):
    """A local workspace whose every file is reported as over the image size limit."""

    def __init__(self, root: Path, *, content: bytes) -> None:
        super().__init__(root)
        self.content = content
        self.reads: list[tuple[str, int | None]] = []

    async def stat(self, path: str) -> FileStat | None:
        found = await super().stat(path)
        assert found is not None
        return replace(found, size=DEFAULT_MAX_SOURCE_IMAGE_BYTES + 1)

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        self.reads.append((path, limit))
        data = self.content if limit is None else self.content[:limit]
        return FileChunk(data=data, offset=0, total_size=len(self.content), eof=limit is None)


@pytest.mark.anyio
async def test_read_tool_rejects_oversized_image_from_prefix_before_full_read(
    tmp_path: Path,
) -> None:
    (tmp_path / "huge.png").write_bytes(b"")
    workspace = OversizedFileWorkspace(tmp_path, content=image_bytes())
    tool = create_read_tool(workspace=workspace)

    result = await tool.execute("test-call", {"path": "huge.png"})

    assert "exceeding the 50.0MB processing limit" in result.text
    assert not any(isinstance(block, ImageContent) for block in result.content)
    assert result.details is not None
    assert result.details["bytes"] == DEFAULT_MAX_SOURCE_IMAGE_BYTES + 1
    # Only the start of the file was read, to tell that it is an image.
    assert workspace.reads == [(str(tmp_path / "huge.png"), 64 * 1024)]


@pytest.mark.anyio
async def test_read_tool_still_reads_large_text_files(tmp_path: Path) -> None:
    (tmp_path / "large.txt").write_bytes(b"")
    workspace = OversizedFileWorkspace(tmp_path, content=b"large text")
    tool = create_read_tool(workspace=workspace)

    result = await tool.execute("test-call", {"path": "large.txt"})

    assert result.text == f"1#{anchor_hash('large text')}| large text"


@pytest.mark.anyio
async def test_read_tool_reads_through_the_workspace_it_is_given() -> None:
    workspace = FakeWorkspace()
    await workspace.write_file("not-local.txt", b"remote text")
    tool = create_read_tool(workspace=workspace)

    result = await tool.execute("test-call", {"path": "not-local.txt"})

    assert result.text == f"1#{anchor_hash('remote text')}| remote text"
    assert result.details is not None
    assert result.details["path"] == f"{FAKE_ROOT}/not-local.txt"


@pytest.mark.anyio
async def test_read_tool_treats_zero_offset_as_start_of_file(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("one\ntwo\nthree\n")
    tool = create_read_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "notes.txt", "offset": 0, "limit": 1})

    assert result.text
    assert result.text == (
        f"1#{anchor_hash('one')}| one\n\n[2 more lines in file. Use offset=2 to continue.]"
    )


@pytest.mark.anyio
async def test_write_tool_creates_parent_directories(tmp_path: Path) -> None:
    tool = create_write_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"path": "nested/file.txt", "content": "hello"})

    assert result.text
    assert (tmp_path / "nested" / "file.txt").read_text() == "hello"


@pytest.mark.anyio
async def test_edit_tool_applies_multiple_exact_replacements(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_text("alpha\nbeta\ngamma\n")
    tool = create_edit_tool(cwd=tmp_path)

    result = await tool.execute(
        "test-call",
        {
            "path": "file.txt",
            "edits": [
                {"oldText": "alpha", "newText": "one"},
                {"oldText": "gamma", "newText": "three"},
            ],
        },
    )

    assert result.text
    assert path.read_text() == "one\nbeta\nthree\n"


@pytest.mark.anyio
async def test_edit_tool_preserves_crlf_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    tool = create_edit_tool(cwd=tmp_path)

    await tool.execute(
        "test-call",
        {"path": "file.txt", "edits": [{"oldText": "alpha\nbeta", "newText": "one\ntwo"}]},
    )

    assert path.read_bytes() == b"one\r\ntwo\r\ngamma\r\n"


@pytest.mark.anyio
async def test_edit_tool_rolls_back_when_any_edit_fails(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    original = "alpha\nbeta\ngamma\n"
    path.write_text(original)
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ValueError, match="Could not find edits\\[1\\]"):
        await tool.execute(
            "test-call",
            {
                "path": "file.txt",
                "edits": [
                    {"oldText": "alpha", "newText": "one"},
                    {"oldText": "missing", "newText": "nope"},
                ],
            },
        )

    assert path.read_text() == original


@pytest.mark.anyio
async def test_edit_tool_requires_unique_matches(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_text("repeat\nrepeat\n")
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ValueError, match="Found 2 occurrences"):
        await tool.execute(
            "test-call",
            {
                "path": "file.txt",
                "edits": [{"oldText": "repeat", "newText": "once"}],
            },
        )


@pytest.mark.anyio
async def test_edit_tool_counts_overlapping_matches(tmp_path: Path) -> None:
    # "  }\n  }" matches at line 1 and at line 2 of three closing braces; the two
    # matches overlap, so a non-overlapping count saw one and edited the first silently.
    path = tmp_path / "file.txt"
    original = "  }\n  }\n  }\n"
    path.write_text(original)
    tool = create_edit_tool(cwd=tmp_path)

    with pytest.raises(ValueError, match="Found 2 occurrences"):
        await tool.execute(
            "test-call",
            {
                "path": "file.txt",
                "edits": [{"oldText": "  }\n  }", "newText": "  }"}],
            },
        )

    assert path.read_text() == original


@pytest.mark.anyio
async def test_edit_tool_uniqueness_check_stays_fast_on_a_repetitive_file(
    tmp_path: Path,
) -> None:
    # Walking every overlapping match costs matches x old-text length: minutes
    # here, holding the file lock all the while.
    path = tmp_path / "file.txt"
    path.write_text("a" * 400_000)
    tool = create_edit_tool(cwd=tmp_path)
    started = monotonic()

    with pytest.raises(ValueError, match="Found 2 occurrences"):
        await tool.execute(
            "test-call",
            {"path": "file.txt", "edits": [{"oldText": "a" * 200_000, "newText": ""}]},
        )
    assert monotonic() - started < 5


@pytest.mark.anyio
async def test_bash_tool_runs_a_call_without_a_description_and_asks_for_one(
    tmp_path: Path,
) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"command": "printf hello"})

    assert result.text == f"hello\n\n{MISSING_DESCRIPTION_NOTE}"
    assert result.details is not None
    assert result.details["exit_code"] == 0
    assert result.details["timed_out"] is False


@pytest.mark.anyio
async def test_bash_tool_asks_for_no_description_where_a_person_writes_the_calls(
    tmp_path: Path,
) -> None:
    tool = create_bash_tool(cwd=tmp_path, asks_for_description=False)

    result = await tool.execute("test-call", {"command": "printf hello"})

    assert result.text == "hello"


@pytest.mark.anyio
async def test_bash_tool_disconnects_stdin_from_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subprocess_options: dict[str, object] = {}
    start_subprocess = asyncio.create_subprocess_shell

    async def recording_create_subprocess_shell(
        command: str,
        **options: object,
    ) -> asyncio.subprocess.Process:
        subprocess_options.update(options)
        return await start_subprocess(command, **options)

    monkeypatch.setattr(asyncio, "create_subprocess_shell", recording_create_subprocess_shell)
    tool = create_bash_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"description": "Testing", "command": "cat"})

    assert result.text == "(no output)"
    assert subprocess_options["stdin"] == asyncio.subprocess.DEVNULL


@pytest.mark.anyio
async def test_the_tool_set_applies_shell_command_prefix(
    tmp_path: Path,
) -> None:
    tools = local_coding_tools(
        tmp_path,
        shell_command_prefix="shopt -s expand_aliases\nalias greet='printf coding-tool-alias'",
    )
    bash_tool = next(tool for tool in tools if tool.name == "bash")

    result = await bash_tool.execute("test-call", {"description": "Testing", "command": "greet"})

    assert result.text
    assert result.text == "coding-tool-alias"
    assert result.details is not None
    assert result.details["shell_command_prefix_applied"] is True


@pytest.mark.anyio
async def test_bash_tool_applies_opt_in_shell_command_prefix(tmp_path: Path) -> None:
    rc_path = tmp_path / ".zshrc"
    marker = tmp_path / "sourced"
    rc_path.write_text(
        f"alias greet='printf alias-output'\ntouch {shlex.quote(str(marker))}\n",
        encoding="utf-8",
    )
    prefix = f"shopt -s expand_aliases\neval \"$(grep '^alias ' {shlex.quote(str(rc_path))})\""
    tool = create_bash_tool(cwd=tmp_path, shell_command_prefix=prefix)

    result = await tool.execute("test-call", {"description": "Testing", "command": "greet"})

    assert result.text
    assert result.text == "alias-output"
    assert result.details is not None
    assert result.details["shell_command_prefix_applied"] is True
    assert not marker.exists()


@pytest.mark.anyio
@pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None, reason="needs bash on a POSIX system"
)
async def test_bash_tool_runs_bash_so_bashisms_work(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    result = await tool.execute(
        "test-call",
        {
            "description": "Testing",
            "command": 'false | true; echo "${PIPESTATUS[0]}"; [[ a == a ]] && echo ok',
        },
    )

    assert result.text.strip() == "1\nok"
    assert "Execute a bash command" in create_bash_tool(cwd=tmp_path).description


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="POSIX shell resolution")
async def test_bash_tool_falls_back_to_sh_and_says_so_without_bash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tau_exec.local_process.shutil, "which", lambda name: None)
    definition = create_bash_tool(cwd=tmp_path)

    result = await definition.execute(
        "test-call", {"description": "Testing", "command": "printf ok"}
    )

    assert result.text == "ok"
    assert "not bash" in definition.description
    assert "Execute a bash command" not in definition.description
    assert "bash" not in (definition.prompt_snippet or "")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("args", "is_error", "output"),
    [
        ({"command": "printf ok"}, False, "ok"),
        ({"command": "printf failed; exit 7"}, True, "Command exited with code 7"),
        ({"command": "sleep 1", "timeout": 0.01}, True, "Command timed out"),
    ],
)
async def test_bash_status_reaches_event_and_provider_history(
    tmp_path: Path, args: dict[str, object], is_error: bool, output: str
) -> None:
    call = ToolCall(id="cmd", name="bash", arguments=args)
    provider = FakeProvider(
        [
            [assistant_done(AssistantMessage(content=[call]))],
            [assistant_done(AssistantMessage(content="Done"))],
        ]
    )
    harness = AgentHarness(
        AgentHarnessConfig(
            provider=provider, model="fake", system="", tools=[create_bash_tool(cwd=tmp_path)]
        )
    )
    events = [event async for event in harness.prompt("Run")]
    end = next(event for event in events if isinstance(event, ToolExecutionEndEvent))
    result = provider.calls[1][2][-1]
    assert isinstance(result, ToolResultMessage)
    assert end.is_error is result.is_error is is_error
    assert output in result.text
    assert result.details == end.result.details
    assert result.details["command"] == args["command"]
    assert "isError" not in end.result.model_dump(by_alias=True)


@pytest.mark.anyio
async def test_bash_tool_reports_timeout(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    result = await tool.execute("test-call", {"command": "sleep 1", "timeout": 0.01})

    assert result.details is not None
    assert result.details is not None
    assert result.details["timed_out"] is True
    assert "timed out" in result.text


@pytest.mark.anyio
async def test_bash_tool_applies_default_timeout_when_call_names_none(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path, default_timeout=0.05)

    start = monotonic()
    result = await tool.execute("test-call", {"command": "sleep 5"})

    assert monotonic() - start < 1.0
    assert result.details is not None
    assert result.details["timed_out"] is True
    assert result.details["timeout_seconds"] == 0.05
    assert "pass a larger `timeout`" in result.text


@pytest.mark.anyio
async def test_bash_tool_explicit_timeout_overrides_default(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path, default_timeout=0.01)

    result = await tool.execute("test-call", {"command": "sleep 0.1; echo done", "timeout": 5})

    assert result.details is not None
    assert result.details["timed_out"] is False
    assert "done" in result.text


def test_bash_tool_default_timeout_is_bounded_and_advertised(tmp_path: Path) -> None:
    definition = create_bash_tool(cwd=tmp_path)
    timeout_schema = definition.parameters["properties"]["timeout"]

    assert DEFAULT_BASH_TIMEOUT_SECONDS > 0
    assert f"default {DEFAULT_BASH_TIMEOUT_SECONDS:g}" in timeout_schema["description"]
    assert "killed after" in definition.description

    unbounded = create_bash_tool(cwd=tmp_path, default_timeout=None)
    assert "no default timeout" in unbounded.parameters["properties"]["timeout"]["description"]


@pytest.mark.anyio
async def test_bash_default_timeout_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bash_of(tools: list) -> object:
        return next(tool for tool in tools if tool.name == "bash")

    monkeypatch.delenv(BASH_TIMEOUT_ENV_VAR, raising=False)
    unset = bash_of(local_coding_tools(tmp_path))
    assert f"default {DEFAULT_BASH_TIMEOUT_SECONDS:g}" in str(unset.parameters)

    for bad in ("", "soon", "0", "-3"):
        monkeypatch.setenv(BASH_TIMEOUT_ENV_VAR, bad)
        fallback = bash_of(local_coding_tools(tmp_path))
        assert f"default {DEFAULT_BASH_TIMEOUT_SECONDS:g}" in str(fallback.parameters)

    monkeypatch.setenv(BASH_TIMEOUT_ENV_VAR, "0.05")
    tool = bash_of(local_coding_tools(tmp_path))
    start = monotonic()
    result = await tool.execute("test-call", {"command": "sleep 5"})
    assert monotonic() - start < 1.0
    assert result.details is not None
    assert result.details["timed_out"] is True
    assert result.details["timeout_seconds"] == 0.05

    explicit = await tool.execute("test-call", {"command": "sleep 0.1; echo done", "timeout": 5})
    assert explicit.details is not None
    assert explicit.details["timed_out"] is False
    assert "done" in explicit.text


@pytest.mark.anyio
async def test_bash_tool_timeout_kills_shell_children(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)
    marker = tmp_path / "marker"

    start = monotonic()
    result = await tool.execute(
        "test-call", {"command": "(sleep 0.25; touch marker) & wait", "timeout": 0.01}
    )
    duration = monotonic() - start
    await asyncio.sleep(0.35)

    assert result.details is not None
    assert result.details is not None
    assert result.details["timed_out"] is True
    assert duration < 0.5
    assert not marker.exists()


@pytest.mark.anyio
async def test_bash_tool_cancellation_kills_shell_children(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)
    token = FakeCancellationToken()

    task = asyncio.create_task(
        tool.execute("test-call", {"command": "sleep 1 & wait"}, signal=token)
    )
    await asyncio.sleep(0.05)
    token.cancel()
    start = monotonic()
    result = await task
    duration = monotonic() - start

    assert result.is_error
    assert result.details is not None
    assert result.details["cancelled"] is True
    assert "cancelled" in result.text
    assert duration < 0.5


@pytest.mark.anyio
async def test_bash_tool_returns_long_output_whole_for_the_session_to_buffer(
    tmp_path: Path,
) -> None:
    # Output this long is kept by the workspace, so its state is put here.
    workspace = LocalWorkspace(tmp_path, state_dir=tmp_path / "state")
    tool = create_bash_tool(workspace=workspace)

    result = await tool.execute("test-call", {"description": "Testing", "command": "seq 1 100000"})

    assert result.text.splitlines() == [str(n) for n in range(1, 100_001)]


@pytest.mark.anyio
async def test_a_bash_tool_built_on_its_own_leaves_no_copy_of_a_large_output_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    project = tmp_path / "project"
    project.mkdir()
    tool = create_bash_tool(cwd=project)

    result = await tool.execute(
        "test-call",
        {
            "description": "Testing",
            "command": f"{shlex.quote(sys.executable)} -c \"print('x' * 200000)\"",
        },
    )

    # Nothing closes the workspace such a tool makes, so it must write nothing
    # of its own.
    assert len(result.text) > 200_000
    assert result.kept_at is None
    assert list(temporary.iterdir()) == []
    assert list(project.iterdir()) == []


@pytest.mark.anyio
@pytest.mark.skipif(
    os.name != "posix" or shutil.which("setsid") is None, reason="needs the setsid program"
)
async def test_bash_tool_returns_partial_output_when_an_escaped_child_holds_the_pipe(
    tmp_path: Path,
) -> None:
    # `setsid` takes the first sleep out of the command's process group, so the
    # kill misses it and it keeps the output pipe open after the shell is gone.
    tool = create_bash_tool(cwd=tmp_path)
    token = FakeCancellationToken()

    task = asyncio.create_task(
        tool.execute(
            "test-call",
            {"description": "Testing", "command": "echo p; setsid sleep 3 & sleep 30"},
            signal=token,
        )
    )
    await asyncio.sleep(0.3)
    token.cancel()
    result = await task

    assert result.text.startswith("p\n")
    assert result.text.endswith("Command cancelled")
    assert result.details is not None
    assert result.details["cancelled"] is True


@pytest.mark.anyio
async def test_cut_off_write_names_the_cut_off_not_the_path(tmp_path: Path) -> None:
    tool = create_write_tool(cwd=tmp_path)
    text = '{"path":"x.txt","content":"abc'

    with pytest.raises(ToolInputError) as caught:
        await tool.execute("call-1", {"_raw_arguments": text})

    message = str(caught.value)
    assert f"after {len(text)} characters" in message
    assert "cut off" in message
    assert "nothing was written" in message
    assert "path must be a string" not in message
    assert not (tmp_path / "x.txt").exists()


@pytest.mark.anyio
async def test_cut_off_bash_does_not_run(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as caught:
        await tool.execute("call-1", {"_raw_arguments": '{"command":"touch MARK'})

    assert "the bash tool did not run" in str(caught.value)
    assert not (tmp_path / "MARK").exists()


@pytest.mark.anyio
async def test_parsed_arguments_still_reach_the_tool(tmp_path: Path) -> None:
    tool = create_write_tool(cwd=tmp_path)

    await tool.execute("call-1", {"path": "x.txt", "content": "abc"})

    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "abc"


@pytest.mark.anyio
async def test_missing_path_names_the_missing_argument(tmp_path: Path) -> None:
    tool = create_write_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as caught:
        await tool.execute("call-1", {"content": "abc"})

    message = str(caught.value)
    assert "`path` is missing" in message
    assert "must be a string" not in message
    assert "nothing was run" in message
    assert list(tmp_path.iterdir()) == []


@pytest.mark.anyio
async def test_missing_argument_lists_the_keys_the_call_sent(tmp_path: Path) -> None:
    tool = create_bash_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as caught:
        await tool.execute("call-1", {"description": "list files"})

    message = str(caught.value)
    assert "`command` is missing" in message
    assert "`description`" in message


@pytest.mark.anyio
async def test_non_string_path_still_says_must_be_a_string(tmp_path: Path) -> None:
    tool = create_write_tool(cwd=tmp_path)

    with pytest.raises(ToolInputError) as caught:
        await tool.execute("call-1", {"path": 3, "content": "abc"})

    assert "path must be a string" in str(caught.value)


@pytest.mark.anyio
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
async def test_a_read_that_cannot_finish_can_be_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A read held up by the disk: it returns only once the test lets it.
    (tmp_path / "slow.txt").write_text("late\n")
    released = threading.Event()
    read_now = tau_exec.local._read

    def read_slowly(path: Path, offset: int, limit: int | None) -> FileChunk:
        released.wait(10)
        return read_now(path, offset, limit)

    monkeypatch.setattr(tau_exec.local, "_read", read_slowly)
    monkeypatch.setattr(tau_coding.tool_proxy, "CANCEL_GRACE_SECONDS", 0.02)
    tool = create_read_tool(cwd=tmp_path)
    token = FakeCancellationToken()

    running = asyncio.ensure_future(tool.execute("call", {"path": "slow.txt"}, token))
    try:
        await asyncio.sleep(0.05)
        assert not running.done()
        token.cancel()
        with pytest.raises(ToolReportedError, match="^Operation aborted$"):
            await asyncio.wait_for(running, 5)
    finally:
        # Let the thread that is reading go, or the test run waits for it.
        released.set()

    assert READ_TOOL_SPEC.abort_on_cancel is True


@pytest.mark.anyio
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
async def test_a_read_of_a_pipe_is_refused_at_once(tmp_path: Path) -> None:
    tool = create_read_tool(cwd=tmp_path)

    async with writerless_fifo(tmp_path / "fifo"):
        with pytest.raises(OSError, match="Not a regular file"):
            await asyncio.wait_for(tool.execute("call", {"path": "fifo"}), 5)


@pytest.mark.anyio
async def test_a_cancelled_edit_finishes_and_returns_what_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("one\n")
    edit_now = tau_exec.local._edit

    def edit_slowly(path: Path, edits: list[TextEdit]) -> EditResult:
        sleep(0.3)
        return edit_now(path, edits)

    monkeypatch.setattr(tau_exec.local, "_edit", edit_slowly)
    # Long past the point where a tool that may be aborted would have been.
    monkeypatch.setattr(tau_coding.tool_proxy, "CANCEL_GRACE_SECONDS", 0.02)
    tool = create_edit_tool(cwd=tmp_path)
    token = FakeCancellationToken()

    running = asyncio.ensure_future(
        tool.execute(
            "call", {"path": "a.txt", "edits": [{"oldText": "one", "newText": "two"}]}, token
        )
    )
    await asyncio.sleep(0.05)
    token.cancel()
    result = await running

    assert result.text == f"Successfully replaced 1 block(s) in {tmp_path}/a.txt."
    assert (tmp_path / "a.txt").read_text() == "two\n"


@pytest.mark.parametrize("spec", [WRITE_TOOL_SPEC, EDIT_TOOL_SPEC])
def test_the_tools_that_change_files_are_left_to_finish_when_cancelled(spec: ToolSpec) -> None:
    assert spec.abort_on_cancel is False
