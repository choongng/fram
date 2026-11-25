"""The copy an executor keeps of a large tool output."""

from __future__ import annotations

import stat
from collections.abc import Mapping
from pathlib import Path

import pytest

from tau_exec import (
    LocalExecutor,
    LocalWorkspace,
    ModelHints,
    TextPart,
    ToolCallContext,
    ToolOutcome,
    ToolSpec,
    Workspace,
)
from tau_exec.builtin_tools import register_read_tool
from tau_exec.testing import FAKE_ROOT, FakeWorkspace

SAY = ToolSpec(
    name="say",
    label="say",
    description="Return the text given.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}},
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def say(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
    return ToolOutcome(content=[TextPart(str(arguments["text"]))], is_error="error" in arguments)


def _ctx(workspace: Workspace, call_id: str = "call-1", keep_over: int = 10) -> ToolCallContext:
    hints = ModelHints(accepts_images=True, max_image_bytes=None, keep_copy_over_bytes=keep_over)
    return ToolCallContext(workspace=workspace, tool_call_id=call_id, hints=hints)


def _executor(workspace: Workspace) -> LocalExecutor:
    executor = LocalExecutor(workspace)
    executor.register_tool(SAY, say)
    return executor


@pytest.mark.anyio
async def test_a_large_output_is_kept_under_the_state_directory_of_the_calls_workspace() -> None:
    shared = FakeWorkspace()
    fork = FakeWorkspace(root="/fake-workspace/fork", state_dir="/fake-state/fork")
    executor = _executor(shared)

    outcome = await executor.call_tool("say", {"text": "x" * 11}, _ctx(fork, "toolu/7"))

    assert outcome.kept_at == "/fake-state/fork/outputs/say-toolu_7.txt"
    assert (await fork.read_file(outcome.kept_at)).data == b"x" * 11
    assert outcome.content == [TextPart("x" * 11)]


@pytest.mark.anyio
async def test_an_output_no_larger_than_the_hint_is_not_kept() -> None:
    workspace = FakeWorkspace()

    outcome = await _executor(workspace).call_tool("say", {"text": "x" * 10}, _ctx(workspace))

    assert outcome.kept_at is None
    assert await workspace.stat((await workspace.info()).state_dir) is None


@pytest.mark.anyio
async def test_size_is_counted_in_bytes_and_a_reported_failure_is_kept_too() -> None:
    workspace = FakeWorkspace()

    outcome = await _executor(workspace).call_tool(
        "say", {"text": "é" * 6, "error": True}, _ctx(workspace)
    )

    assert outcome.is_error
    assert outcome.kept_at is not None
    assert (await workspace.read_file(outcome.kept_at)).data == ("é" * 6).encode()


@pytest.mark.anyio
async def test_a_reused_call_id_does_not_overwrite_the_earlier_copy() -> None:
    workspace = FakeWorkspace()
    executor = _executor(workspace)

    first = await executor.call_tool("say", {"text": "first output"}, _ctx(workspace))
    second = await executor.call_tool("say", {"text": "second output"}, _ctx(workspace))

    assert first.kept_at is not None and second.kept_at is not None
    assert second.kept_at == first.kept_at.removesuffix(".txt") + "-2.txt"
    assert (await workspace.read_file(first.kept_at)).data == b"first output"


@pytest.mark.anyio
async def test_a_read_names_the_file_it_read_and_no_copy_is_made() -> None:
    workspace = FakeWorkspace(files={"notes.txt": "alpha\n" * 50})
    executor = LocalExecutor(workspace)
    register_read_tool(executor)

    outcome = await executor.call_tool("read", {"path": "notes.txt"}, _ctx(workspace))

    assert outcome.kept_at == f"{FAKE_ROOT}/notes.txt"
    assert await workspace.stat((await workspace.info()).state_dir) is None


@pytest.mark.anyio
async def test_a_copy_that_cannot_be_written_does_not_fail_the_call(tmp_path: Path) -> None:
    blocker = tmp_path / "state"
    blocker.write_text("a file where the state directory should be")
    workspace = LocalWorkspace(tmp_path, state_dir=blocker)

    outcome = await _executor(workspace).call_tool("say", {"text": "x" * 11}, _ctx(workspace))

    assert outcome.kept_at is None
    assert outcome.content == [TextPart("x" * 11)]


@pytest.mark.anyio
@pytest.mark.skipif(not hasattr(stat, "S_IMODE"), reason="POSIX permissions")
async def test_a_local_workspace_keeps_its_state_directory_private(tmp_path: Path) -> None:
    workspace = LocalWorkspace(tmp_path / "project", state_dir=tmp_path / "state")
    (tmp_path / "project").mkdir()

    outcome = await _executor(workspace).call_tool("say", {"text": "x" * 11}, _ctx(workspace))

    assert outcome.kept_at == str(tmp_path / "state" / "outputs" / "say-call-1.txt")
    assert stat.S_IMODE((tmp_path / "state").stat().st_mode) == 0o700


@pytest.mark.anyio
async def test_a_state_directory_the_workspace_made_for_itself_goes_when_it_closes(
    tmp_path: Path,
) -> None:
    workspace = LocalWorkspace(tmp_path)
    named = LocalWorkspace(tmp_path, state_dir=tmp_path / "state")

    made = await _executor(workspace).call_tool("say", {"text": "x" * 11}, _ctx(workspace))
    kept = await _executor(named).call_tool("say", {"text": "x" * 11}, _ctx(named))
    assert made.kept_at is not None and Path(made.kept_at).exists()
    await workspace.aclose()
    await named.aclose()

    assert not Path((await workspace.info()).state_dir).exists()
    assert kept.kept_at is not None and Path(kept.kept_at).exists()
