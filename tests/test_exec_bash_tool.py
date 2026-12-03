"""The `bash` tool over a workspace that is not this machine's."""

from __future__ import annotations

import asyncio

import pytest

from tau_exec import LocalExecutor, ModelHints, TextPart, ToolCallContext, ToolOutcome
from tau_exec.bash_tool import bash_tool_spec
from tau_exec.builtin_tools import register_bash_tool, register_builtin_tools
from tau_exec.errors import ToolInputError
from tau_exec.testing import FakeWorkspace

HINTS = ModelHints(accepts_images=True, max_image_bytes=None, keep_copy_over_bytes=50_000)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _ctx(workspace: FakeWorkspace) -> ToolCallContext:
    return ToolCallContext(workspace=workspace, tool_call_id="call-1", hints=HINTS)


def _text(outcome: ToolOutcome) -> str:
    return "".join(part.text for part in outcome.content if isinstance(part, TextPart))


@pytest.mark.anyio
async def test_the_builtin_tools_are_published_in_the_order_the_prompt_lists_them() -> None:
    executor = LocalExecutor(FakeWorkspace())

    await register_builtin_tools(executor)

    assert [spec.name for spec in await executor.tool_specs()] == ["read", "write", "edit", "bash"]


@pytest.mark.anyio
async def test_bash_is_worded_for_the_shell_its_workspace_runs() -> None:
    with_bash = await register_bash_tool(LocalExecutor(FakeWorkspace()))
    without = await register_bash_tool(LocalExecutor(FakeWorkspace(shell_is_bash=False)))

    assert with_bash.description.startswith("Execute a bash command")
    assert "not bash" in without.description
    assert without.prompt_snippet == "Execute shell commands (ls, grep, find, etc.)"


def test_bash_lists_description_before_command() -> None:
    # A model tends to write arguments in the order they are listed.
    properties = bash_tool_spec().parameters["properties"]

    assert isinstance(properties, dict)
    assert list(properties)[:2] == ["description", "command"]


@pytest.mark.anyio
async def test_bash_runs_the_prefix_and_the_command_as_one_script() -> None:
    workspace = FakeWorkspace()
    workspace.script("source rc\nls", output="a\n")
    executor = LocalExecutor(workspace)
    await register_bash_tool(executor, shell_command_prefix="  source rc\n", default_timeout=None)

    outcome = await executor.call_tool(
        "bash", {"description": "Testing", "command": "ls"}, _ctx(workspace)
    )

    assert _text(outcome) == "a\n"
    assert outcome.details is not None
    assert outcome.details["command"] == "ls"
    assert outcome.details["shell_command_prefix_applied"] is True
    assert outcome.details["timeout_seconds"] is None


@pytest.mark.anyio
async def test_a_cancelled_command_is_killed_and_its_output_so_far_returned() -> None:
    workspace = FakeWorkspace()
    workspace.script("serve", output="listening\n", hangs=True)
    executor = LocalExecutor(workspace)
    await register_bash_tool(executor)
    ctx = _ctx(workspace)

    call = asyncio.ensure_future(
        executor.call_tool("bash", {"description": "Testing", "command": "serve"}, ctx)
    )
    await asyncio.sleep(0.05)
    ctx.cancel.set()
    outcome = await asyncio.wait_for(call, 2)

    assert _text(outcome) == "listening\n\n\nCommand cancelled"
    assert outcome.details is not None
    assert outcome.details["cancelled"] is True
    assert outcome.details["timed_out"] is False


@pytest.mark.anyio
async def test_a_command_out_of_time_says_whether_the_timeout_was_the_default() -> None:
    workspace = FakeWorkspace()
    workspace.script("serve", output="listening\n", hangs=True)
    executor = LocalExecutor(workspace)
    await register_bash_tool(executor, default_timeout=0.05)

    defaulted = await executor.call_tool(
        "bash", {"description": "Testing", "command": "serve"}, _ctx(workspace)
    )
    named = await executor.call_tool(
        "bash", {"description": "Testing", "command": "serve", "timeout": 0.02}, _ctx(workspace)
    )

    assert _text(defaulted) == (
        "listening\n\n\nCommand timed out after 0.05 seconds (the default; pass a larger"
        " `timeout` if the command is expected to run longer)"
    )
    assert _text(named) == "listening\n\n\nCommand timed out after 0.02 seconds"
    assert named.details is not None
    assert named.details["timed_out"] is True


@pytest.mark.anyio
async def test_a_call_cancelled_before_it_starts_runs_nothing() -> None:
    workspace = FakeWorkspace()
    executor = LocalExecutor(workspace)
    await register_bash_tool(executor)
    ctx = _ctx(workspace)
    ctx.cancel.set()

    with pytest.raises(ToolInputError, match="Command cancelled"):
        await executor.call_tool("bash", {"description": "Testing", "command": "ls"}, ctx)

    assert workspace.exec_calls == []


@pytest.mark.anyio
async def test_cancelling_the_task_that_awaits_a_command_kills_the_command() -> None:
    workspace = FakeWorkspace()
    workspace.script("serve", hangs=True)
    executor = LocalExecutor(workspace)
    await register_bash_tool(executor)

    call = asyncio.ensure_future(
        executor.call_tool("bash", {"description": "Testing", "command": "serve"}, _ctx(workspace))
    )
    await asyncio.sleep(0.05)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert not workspace._processes


def test_bash_describes_the_cut_its_output_window_makes() -> None:
    spec = bash_tool_spec()

    # The session keeps both ends of an oversized result and cuts the middle,
    # so the description must not say only the end is kept.
    assert spec.output_window == "ends"
    assert "keeps its start and end" in spec.description
    assert "shortened to its end" not in spec.description
