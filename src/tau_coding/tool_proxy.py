"""Offer a tool an executor publishes to the agent loop.

An executor describes each of its tools with a `ToolSpec`, which is plain data.
The loop wants an `AgentTool`, which carries the functions it calls. A proxy is
the `AgentTool` built from a spec: its functions ask the executor to prepare
the arguments and to run the call. Nothing in `tau_agent` knows a proxy from a
tool that runs in the loop's own process.

Three things are translated on the way:

- a `ToolOutcome` becomes an `AgentToolResult`. An outcome that reports a
  failure (`is_error`) is raised as `ToolReportedError`, because raising is the
  one way a tool tells the loop its result is an error. The exception carries
  the whole result, so the failure keeps its images and `details`;
- the loop's cancellation token, which can only be asked, sets the call's
  `CancelSignal`, which a tool can wait on. A tool that has not answered
  `CANCEL_GRACE_SECONDS` later has its task cancelled, and one that ignores
  that for as long again is abandoned: the call ends as aborted without it;
- partial outcomes put on the call's `updates` sink reach the loop's update
  callback.

A `ToolInputError` and any other exception pass through unchanged. The loop
turns either into an error result that carries the message.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import cast

from tau_agent.messages import ImageContent, TextContent
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
    ToolReportedError,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_exec import (
    Executor,
    ModelHints,
    TextPart,
    ToolCallContext,
    ToolOutcome,
    ToolSpec,
    Workspace,
)
from tau_exec.local_process import KILL_GRACE_SECONDS

#: The hints a call carries when no session supplies its model's own: a proxy
#: built for a test, or an extension tool called with no session bound.
DEFAULT_MODEL_HINTS = ModelHints(
    accepts_images=True,
    max_image_bytes=None,
    keep_copy_over_bytes=50_000,
)

_logger = logging.getLogger(__name__)

# How often a running call looks at the loop's cancellation token. The token
# cannot be waited on, and a tool call is long next to this.
_CANCEL_POLL_SECONDS = 0.05

#: How long a tool has, once its cancel signal is set, to answer with what it
#: has before its task is cancelled. It is the grace a killed process gets.
CANCEL_GRACE_SECONDS = KILL_GRACE_SECONDS


def executor_tool_proxy(
    executor: Executor,
    spec: ToolSpec,
    *,
    workspace: Callable[[], Awaitable[Workspace]] | None = None,
    hints: Callable[[], ModelHints] = lambda: DEFAULT_MODEL_HINTS,
) -> AgentTool:
    """Return the `AgentTool` that calls `spec`'s tool on `executor`.

    The workspace handle is asked for at each call, so a proxy holds no
    directory of its own. `workspace` says whose handle a call carries: a
    session passes its own, so that tools published once serve every session
    that offers them. Left out, a call carries the executor's.
    """
    call_workspace = executor.workspace if workspace is None else workspace

    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> AgentToolResult:
        ctx = ToolCallContext(
            workspace=await call_workspace(),
            tool_call_id=tool_call_id,
            hints=hints(),
            updates=None if on_update is None else _UpdateSink(on_update),
        )
        call = asyncio.ensure_future(executor.call_tool(spec.name, arguments, ctx))
        watcher = (
            None if signal is None else asyncio.ensure_future(_relay_cancel(signal, ctx, call))
        )
        try:
            # `wait` rather than `await call`: a cancellation raised here is
            # then the caller's own, and one found on `call` is the watcher's.
            # The watcher returns only when it has given up on the tool.
            await asyncio.wait(
                {call} if watcher is None else {call, watcher},
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if watcher is not None:
                watcher.cancel()
            if not call.done():
                # Abandoned, by the watcher or by a cancelled caller. Nobody
                # awaits the task now, so its end is collected here.
                call.cancel()
                call.add_done_callback(lambda done: _log_abandoned(spec.name, done))
        if not call.done() or call.cancelled():
            raise ToolReportedError(
                AgentToolResult(content=[TextContent(text="Operation aborted")], details={})
            )
        outcome = call.result()
        if outcome.is_error:
            raise ToolReportedError(tool_result(outcome))
        return tool_result(outcome)

    async def prepare(arguments: object) -> Mapping[str, JSONValue]:
        prepared = await executor.prepare_arguments(
            spec.name, cast("Mapping[str, object]", arguments)
        )
        return cast("Mapping[str, JSONValue]", prepared)

    return AgentTool(
        name=spec.name,
        label=spec.label,
        description=spec.description,
        parameters=cast("Mapping[str, JSONValue]", spec.parameters),
        execute_fn=execute,
        prompt_snippet=spec.prompt_snippet,
        prompt_guidelines=tuple(spec.prompt_guidelines),
        prepare_arguments=prepare if spec.has_prepare else None,
        execution_mode=spec.execution_mode,
        changes_workspace=spec.changes_workspace,
        output_window=spec.output_window,
    )


def tool_result(outcome: ToolOutcome) -> AgentToolResult:
    """Return the loop's form of an executor's outcome."""
    return AgentToolResult(
        content=[
            TextContent(text=part.text)
            if isinstance(part, TextPart)
            else ImageContent(data=part.data, mime_type=part.mime_type)
            for part in outcome.content
        ],
        details=outcome.details,
        added_tool_names=list(outcome.added_tool_names) or None,
        terminate=True if outcome.terminate else None,
    )


class _UpdateSink:
    """The `updates` sink of one call, feeding the loop's update callback."""

    def __init__(self, on_update: ToolUpdateCallback) -> None:
        self._on_update = on_update

    async def put(self, item: ToolOutcome) -> None:
        self._on_update(tool_result(item))

    async def end(self, error: str | None = None) -> None:
        del error


async def _relay_cancel(
    signal: ToolCancellationToken, ctx: ToolCallContext, call: asyncio.Future[ToolOutcome]
) -> None:
    """Set the call's cancel signal once the loop's token says to stop.

    The tool then has `CANCEL_GRACE_SECONDS` to return what it has. One that
    is still running after that is not listening, and its task is cancelled.
    A task can swallow that too, so it gets the same time again to end.
    Returning tells the caller to stop waiting for it.
    """
    while not signal.is_cancelled():
        await asyncio.sleep(_CANCEL_POLL_SECONDS)
    ctx.cancel.set()
    await asyncio.sleep(CANCEL_GRACE_SECONDS)
    call.cancel()
    await asyncio.sleep(CANCEL_GRACE_SECONDS)


def _log_abandoned(tool_name: str, call: asyncio.Future[ToolOutcome]) -> None:
    """Collect the end of a call nobody waits for, so its error is not lost."""
    if call.cancelled():
        return
    error = call.exception()
    if error is not None:
        _logger.warning("abandoned call of tool `%s` failed: %r", tool_name, error)


__all__ = [
    "CANCEL_GRACE_SECONDS",
    "DEFAULT_MODEL_HINTS",
    "ToolReportedError",
    "executor_tool_proxy",
    "tool_result",
]
