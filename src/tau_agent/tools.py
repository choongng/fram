"""Pi-compatible provider-neutral tool definitions and execution results."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import Field, model_validator

from tau_agent.messages import ImageContent, TextContent, ToolCall, WireModel
from tau_agent.types import JSONValue


class ToolCancellationToken(Protocol):
    def is_cancelled(self) -> bool:
        """Return whether tool execution should stop."""
        ...


class AgentToolResult(WireModel):
    """Final or partial result produced by a tool."""

    content: list[TextContent | ImageContent] = Field(default_factory=list)
    details: JSONValue = None
    added_tool_names: list[str] | None = None
    # Preserve output and details on failure. The event and transcript carry
    # the final post-hook isError flag, not the nested result on the wire.
    is_error: bool = Field(default=False, exclude=True)
    # Runtime-only: skip automatic follow-up when every final batch result opts in.
    terminate: bool | None = None
    # Runtime-only, never serialized: where the tool's own side kept the whole
    # output, as a path the model's tools can read. Set by tools that run
    # somewhere other than the loop, whose files the loop cannot name.
    kept_at: str | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _normalize_text_content(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        content = data.get("content")
        if isinstance(content, str):
            data["content"] = [TextContent(text=content)] if content else []
        return data

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextContent))


class ToolCallRenderer(Protocol):
    def __call__(self, arguments: Mapping[str, JSONValue]) -> str | None:
        """Return a frontend-friendly tool invocation, or ``None``."""
        ...


class ToolResultRenderer(Protocol):
    def __call__(self, result: AgentToolResult, *, expanded: bool) -> str | None:
        """Return frontend markup for a tool result, or ``None``."""
        ...


ToolUpdateCallback = Callable[[AgentToolResult], None]


class ToolExecutor(Protocol):
    def __call__(
        self,
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> Awaitable[AgentToolResult]:
        """Execute one validated tool call."""
        ...


ToolExecutionMode = Literal["sequential", "parallel"]
ToolArgumentPreparer = Callable[[object], Mapping[str, JSONValue]]
#: A preparer that has to wait for its answer, as one that asks another process
#: does. The loop awaits what a preparer returns when it is awaitable.
AsyncToolArgumentPreparer = Callable[[object], Awaitable[Mapping[str, JSONValue]]]
#: Which part of a result too large to show whole a tool asks its host to keep:
#: both ends, the start, the end, or all of it. The agent loop does not read
#: it; a host that cuts large results does, and decides what each value costs.
ToolOutputWindow = Literal["ends", "head", "tail", "whole"]


@dataclass(frozen=True, slots=True)
class AgentTool:
    """A tool exposed to the portable agent loop."""

    name: str
    label: str
    description: str
    parameters: Mapping[str, JSONValue]
    execute_fn: ToolExecutor
    prompt_snippet: str | None = None
    prompt_guidelines: tuple[str, ...] = ()
    #: Rewrites a model's raw arguments into the shape `parameters` describes,
    #: before they are checked against it. Sync or async.
    prepare_arguments: ToolArgumentPreparer | AsyncToolArgumentPreparer | None = None
    execution_mode: ToolExecutionMode = "parallel"
    render_call: ToolCallRenderer | None = None
    render_result: ToolResultRenderer | None = None
    #: The call can change the files other calls read (write, edit), so a
    #: harness that remembers what a call gave forgets it after this one.
    changes_workspace: bool = False
    #: The part of an oversized result worth keeping (see `ToolOutputWindow`).
    #: "head" suits a tool that returns a file's text from a line on, "tail"
    #: one whose output ends with what matters, and "whole" one whose result
    #: is a finished report that is useless with a piece missing.
    output_window: ToolOutputWindow = "ends"

    @property
    def input_schema(self) -> Mapping[str, JSONValue]:
        """Alias used by provider payload builders."""
        return self.parameters

    async def execute(
        self,
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> AgentToolResult:
        """Execute a tool with Pi-compatible call-id and progress semantics."""
        return await self.execute_fn(tool_call_id, arguments, signal, on_update)


class ToolReportedError(Exception):
    """A tool ran and its result reports a failure.

    The loop treats it as a returned result with `is_error` set. A plain
    exception leaves the loop only a message to show the model. This one
    carries the whole result, so its images, `details`, `terminate` and
    `added_tool_names` reach the session as they would for a success. The
    message is the result's text.
    """

    def __init__(self, result: AgentToolResult) -> None:
        super().__init__(result.text)
        self.result = result


__all__ = [
    "AgentTool",
    "AgentToolResult",
    "AsyncToolArgumentPreparer",
    "ToolArgumentPreparer",
    "ToolCall",
    "ToolCallRenderer",
    "ToolCancellationToken",
    "ToolExecutionMode",
    "ToolResultRenderer",
    "ToolExecutor",
    "ToolOutputWindow",
    "ToolReportedError",
    "ToolUpdateCallback",
]
