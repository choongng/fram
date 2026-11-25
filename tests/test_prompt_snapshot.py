"""What the model is sent does not depend on which entry point registered a tool.

The files under `tests/fixtures/prompt_snapshots` were written from Tau as it
was before extensions had per-environment entry points: the system prompt and
the tool definitions of one request, for a session with no extensions and for
one whose extension registered a tool, a guideline and a prompt section from
`setup(tau)`. The same registrations made through `setup_loop` and
`setup_executor` must produce the same bytes.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

import tau_coding
from tau_agent import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_ai.events import AssistantDoneEvent, AssistantStartEvent
from tau_coding.session import CodingSession, CodingSessionConfig

SNAPSHOTS = Path(__file__).parent / "fixtures" / "prompt_snapshots"

_PROMPT_REGISTRATIONS = """
    api.add_prompt_guideline("Prefer small steps.")
    api.add_prompt_section("Snapshot", "This section comes from an extension.")
"""

_SCHEMA = """{
    "type": "object",
    "properties": {"path": {"type": "string", "description": "File to measure."}},
    "required": ["path"],
    "additionalProperties": False,
}"""

LOOP_TOOL = f"""
from tau_agent import AgentTool, AgentToolResult, TextContent


async def _count(tool_call_id, arguments, signal=None, on_update=None):
    return AgentToolResult(content=[TextContent(text="0")])


def setup_loop(api):
    api.register_tool(
        AgentTool(
            name="count_bytes",
            label="Count bytes",
            description="Count the bytes of a file in the workspace.",
            parameters={_SCHEMA},
            execute_fn=_count,
            prompt_snippet="Count the bytes of a file",
            prompt_guidelines=("Use count_bytes before reading a file you have not seen.",),
            execution_mode="sequential",
        )
    )
{_PROMPT_REGISTRATIONS}
"""

EXECUTOR_TOOL = f"""
from tau_exec import TextPart, ToolOutcome, ToolSpec


async def _count(arguments, ctx):
    return ToolOutcome(content=[TextPart("0")])


def setup_executor(api):
    api.register_tool(
        ToolSpec(
            name="count_bytes",
            label="Count bytes",
            description="Count the bytes of a file in the workspace.",
            parameters={_SCHEMA},
            prompt_snippet="Count the bytes of a file",
            prompt_guidelines=("Use count_bytes before reading a file you have not seen.",),
            execution_mode="sequential",
        ),
        _count,
    )


def setup_loop(api):
{_PROMPT_REGISTRATIONS}
"""


async def _sent_to_the_model(tmp_path: Path, extension: str | None) -> str:
    """Return one request's system prompt and tool definitions, with local paths named."""
    extension_paths: tuple[Path, ...] = ()
    if extension is not None:
        path = tmp_path / "snapshot_ext.py"
        path.write_text(extension, encoding="utf-8")
        extension_paths = (path,)
    message = AssistantMessage(content="ok", model="fake")
    provider = FakeProvider(
        [[AssistantStartEvent(partial=message), AssistantDoneEvent(reason="stop", message=message)]]
    )
    cwd = tmp_path / "project"
    cwd.mkdir()
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "s.jsonl"),
            cwd=cwd,
            extension_paths=extension_paths,
        )
    )
    assert session.extension_runtime.diagnostics == ()
    async for _ in session.prompt("hi"):
        pass
    _, system, _, tools = provider.calls[0]
    tool_text = json.dumps(
        [
            {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}
            for tool in tools
        ],
        indent=2,
    )
    text = f"{system}\n=== tools ===\n{tool_text}\n"
    return (
        text.replace(str(tmp_path), "<tmp>")
        .replace(str(Path(tau_coding.__file__).parent), "<tau_coding>")
        .replace(date.today().isoformat(), "<today>")
    )


@pytest.mark.anyio
async def test_a_session_without_extensions_sends_what_it_did_before(tmp_path: Path) -> None:
    expected = (SNAPSHOTS / "no_extensions.txt").read_text(encoding="utf-8")

    assert await _sent_to_the_model(tmp_path, None) == expected


@pytest.mark.anyio
@pytest.mark.parametrize("extension", [LOOP_TOOL, EXECUTOR_TOOL], ids=["loop", "executor"])
async def test_a_tool_reads_the_same_to_the_model_from_either_entry_point(
    tmp_path: Path, extension: str
) -> None:
    expected = (SNAPSHOTS / "with_extension.txt").read_text(encoding="utf-8")

    assert await _sent_to_the_model(tmp_path, extension) == expected
