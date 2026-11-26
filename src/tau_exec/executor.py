"""The `Executor` interface: the tools an executor publishes, and how one is called.

An executor owns a workspace and the tools that act on it. A loop does not run
those tools; it asks the executor what tools it has (`ToolSpec`), builds a proxy
for each, and calls them by name with the calling session's workspace handle in
the `ToolCallContext`. Because the handle arrives with each call, one set of
tools serves a session, its children, and their forks.

Everything here is plain data or an interface over plain data, so the same
calls can later cross a process boundary. `LocalExecutor` is the in-process
implementation: calling a tool is a function call.

How a tool call fails
---------------------

A call has two ways to say it went wrong, and they mean different things:

- It **returns** `ToolOutcome(is_error=True)` when the tool ran and has a
  failure to report: the file was not there, the command exited non-zero and
  the tool counts that as an error. The content is the report, written for the
  model. This is an ordinary reply, and everything else in the outcome
  (`details`, `kept_at`) still counts.
- It **raises** `ToolInputError` when the arguments could not be honoured, with
  a message written for the model. It raises anything else only for a bug or
  for a failure of the machinery under the tool (`UnknownToolError` for a name
  that is not published is one of these).

A proxy that offers the tool to a loop maps them so: an outcome becomes the
tool's result, error flag included; a `ToolInputError` becomes an error result
that carries its message; any other exception is re-raised and reaches the
loop as a failed tool does today. Across a process boundary an outcome travels
as the reply, a `ToolInputError` as an error with the code ``bad_arguments``
and its message intact, and anything else as ``failed``.

How a tool call is stopped
--------------------------

Cancelling the task that awaits `call_tool` cancels the tool: its ``finally``
blocks run and no outcome comes back. A caller that would rather have what the
tool managed to do first sets `ToolCallContext.cancel`. A tool that watches the
signal stops early and returns a partial outcome; one that does not carries on,
and the caller cancels the task when it has waited long enough. A tool whose
spec says `abort_on_cancel=False` is not cancelled that way: it is left to
finish, and its outcome is the call's.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from inspect import isawaitable
from typing import TYPE_CHECKING, Literal, Protocol

from tau_exec.workspace import Sink, Workspace, WsPath

OutputWindow = Literal["ends", "head", "tail", "whole"]
ExecutionMode = Literal["sequential", "parallel"]

type JSONPrimitive = str | int | float | bool | None
type JSONValue = JSONPrimitive | list[JSONValue] | dict[str, JSONValue]
"""Any JSON value: what `AgentToolResult.details` accepts in `tau_agent`."""


@dataclass(frozen=True, slots=True)
class TextPart:
    """Text in a tool's output."""

    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    """An image in a tool's output, ready to send to a model."""

    data: str
    """The image bytes, base64-encoded."""
    mime_type: str


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """What a loop needs to know to offer a tool to a model and call it."""

    name: str
    label: str
    description: str
    parameters: Mapping[str, object]
    """The arguments, as JSON Schema."""
    prompt_snippet: str | None = None
    prompt_guidelines: tuple[str, ...] = ()
    output_window: OutputWindow = "ends"
    """The part of an oversized result worth keeping."""
    execution_mode: ExecutionMode = "parallel"
    changes_workspace: bool = False
    """A call can change the files other calls read."""
    has_prepare: bool = False
    """Arguments must pass through `Executor.prepare_arguments` before validation."""
    abort_on_cancel: bool = True
    """Whether a call that does not answer its cancel signal may be cut short.

    False for a tool whose work cannot be stopped part way, such as one that
    changes a file: the caller lets such a call finish and takes its real
    result. A tool with no effects leaves it true, so that a call that cannot
    finish, such as a read of a FIFO nobody writes to, can still be cancelled.
    """


@dataclass(frozen=True, slots=True)
class ModelHints:
    """What the loop tells the executor about the model, for this one call."""

    accepts_images: bool
    max_image_bytes: int | None
    keep_copy_over_bytes: int
    """Output larger than this is worth the executor keeping a copy of.

    It is a size in UTF-8 bytes, and need not be exact. A loop that measures
    what it shows in characters can pass that number: text is at least as many
    bytes as characters, so a copy is kept of everything the loop will cut.
    """


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """What a tool call produced."""

    content: Sequence[TextPart | ImagePart]
    """The full output, never windowed."""
    details: JSONValue = None
    """Anything a frontend wants to show besides the content."""
    is_error: bool = False
    """The tool ran and is reporting a failure (see the module docstring)."""
    kept_at: WsPath | None = None
    """Where on the executor the whole output can be read again, if anywhere.

    A tool sets it when it knows of such a place, as `read` does with the file
    it read. Left unset, `LocalExecutor` keeps a copy of a large output and
    names that (see `tau_exec.kept_output`).
    """
    terminate: bool = False
    """The tool asks that the turn end here, with no follow-up from the model."""
    added_tool_names: tuple[str, ...] = ()
    """Tools this call made available to the session."""


class CancelSignal:
    """A request that a tool call stop and return what it has.

    It is a flag with a way to wait for it, and nothing else, so whatever drives
    the call can set it: a loop whose user pressed escape, or the receiving end
    of a connection when a cancel frame arrives. It only ever goes from unset to
    set.
    """

    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = asyncio.Event()

    def set(self) -> None:
        """Ask the tool to stop. Asking again changes nothing."""
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        """Return once the tool has been asked to stop."""
        await self._event.wait()


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    """What a tool is given besides its arguments."""

    workspace: Workspace
    """The calling session's handle, not a directory fixed when the tool was made."""
    tool_call_id: str
    hints: ModelHints
    updates: Sink[ToolOutcome] | None = None
    """Where partial results go, when the caller wants them."""
    cancel: CancelSignal = field(default_factory=CancelSignal)
    """Set when the caller wants the tool to stop and return what it has."""
    env: Mapping[str, str] = field(default_factory=dict)
    """Additions to the executor's environment for the commands the tool runs."""


class Executor(Protocol):
    """What a loop gets when it connects to an executor."""

    async def workspace(self) -> Workspace: ...

    async def tool_specs(self) -> Sequence[ToolSpec]: ...

    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        """Rewrite a model's raw arguments into the shape the tool's schema describes."""
        ...

    async def call_tool(
        self, tool: str, arguments: Mapping[str, object], ctx: ToolCallContext
    ) -> ToolOutcome:
        """Run a tool and return what it produced.

        A failure the tool reports comes back as an outcome with `is_error`
        set. `ToolInputError` is raised for arguments the tool cannot honour,
        `UnknownToolError` for a name that is not published, and anything else
        only for a bug. Setting `ctx.cancel` asks the tool to stop and return a
        partial outcome; cancelling the task that awaits this stops it without
        one.
        """
        ...


type ToolExecute = Callable[[Mapping[str, object], ToolCallContext], Awaitable[ToolOutcome]]
type ToolPrepare = Callable[
    [Mapping[str, object]], Mapping[str, object] | Awaitable[Mapping[str, object]]
]


class UnknownToolError(LookupError):
    """A caller named a tool the executor has not published."""


@dataclass(frozen=True, slots=True)
class _RegisteredTool:
    spec: ToolSpec
    execute: ToolExecute
    prepare: ToolPrepare | None


class LocalExecutor:
    """An `Executor` in this process, over one workspace.

    It starts with no tools. Each `register_tool` publishes one.
    """

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace
        self._tools: dict[str, _RegisteredTool] = {}

    def register_tool(
        self,
        spec: ToolSpec,
        execute: ToolExecute,
        *,
        prepare_arguments: ToolPrepare | None = None,
    ) -> None:
        """Publish a tool. Its name must be new, and `spec.has_prepare` must be honest.

        A name already taken raises `ValueError`, and the first registration
        stands. This is the strict half of a first-wins rule: a caller that
        loads several sources of tools can catch the error and report the
        clash, so that one source's clash does not stop the rest from loading.
        """
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        if spec.has_prepare != (prepare_arguments is not None):
            raise ValueError(
                f"tool {spec.name!r}: has_prepare must be set exactly when "
                "prepare_arguments is given"
            )
        self._tools[spec.name] = _RegisteredTool(spec, execute, prepare_arguments)

    def unregister_tool(self, name: str, execute: ToolExecute) -> bool:
        """Withdraw the tool `name` that runs `execute`; return whether it went.

        The function a tool was registered with is the proof of owning it: a
        name that is not registered, or that another registration holds, is
        left alone and reported as `False`. A caller can use this to take back
        the tools of a source that failed part-way through registering them,
        so that a half-loaded source publishes nothing.
        """
        registered = self._tools.get(name)
        if registered is None or registered.execute != execute:
            return False
        del self._tools[name]
        return True

    async def workspace(self) -> Workspace:
        return self._workspace

    async def tool_specs(self) -> Sequence[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        prepare = self._tool(tool).prepare
        if prepare is None:
            return arguments
        prepared = prepare(arguments)
        if isawaitable(prepared):
            return await prepared
        return prepared

    async def call_tool(
        self, tool: str, arguments: Mapping[str, object], ctx: ToolCallContext
    ) -> ToolOutcome:
        # Imported here because that module is written in terms of this one.
        from tau_exec.kept_output import keeping_large_output

        outcome = await self._tool(tool).execute(arguments, ctx)
        return await keeping_large_output(tool, outcome, ctx)

    def _tool(self, name: str) -> _RegisteredTool:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(f"no tool named {name!r}") from None


if TYPE_CHECKING:
    # The type checker holds this implementation to the interface.
    _conforms: type[Executor] = LocalExecutor


__all__ = [
    "CancelSignal",
    "ExecutionMode",
    "Executor",
    "ImagePart",
    "JSONPrimitive",
    "JSONValue",
    "LocalExecutor",
    "ModelHints",
    "OutputWindow",
    "TextPart",
    "ToolCallContext",
    "ToolExecute",
    "ToolOutcome",
    "ToolPrepare",
    "ToolSpec",
    "UnknownToolError",
]
