"""Adapters: code that connects Fram to a resource outside the workspace.

An adapter holds a connection to something such as a chat, a feed, a folder
or a board. It reports what happened there as `InboundEvent`s, and it is the
only thing that can mint a `ScopeHost`: the tools for one unit of the
resource (a thread, a card, a receipt) and nothing else. A loop-side host
routes events and gives each scope's session the tools of its scope host
(see `dev-notes/design/adapters.md`).

Adapters live in an `AdapterRegistry`, which lasts as long as its process,
not in an extension generation, which is rebuilt per session load. A
registry built with ``allow_credentialed=False``, as one beside a workspace
is, refuses an adapter that holds credentials, so a platform token is never
in a process that runs a model's commands.

`ScopeTools` is a convenience for adapter authors: a `ScopeHost` assembled
from plain async functions.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from tau_exec.errors import ToolInputError
from tau_exec.executor import (
    JSONValue,
    ModelHints,
    TextPart,
    ToolOutcome,
    ToolSpec,
    UnknownToolError,
)

type Reach = Literal["scope", "container", "requester", "all"]
"""How far a scope's session may read: see `Grant.read`."""

REACH_ORDER: tuple[Reach, ...] = ("scope", "container", "requester", "all")


@dataclass(frozen=True, slots=True)
class ScopeRef:
    """One unit of a resource, named by the adapter that owns it."""

    adapter: str
    key: str
    """Chosen by the adapter: a card id, a file hash, a thread id."""


@dataclass(frozen=True, slots=True)
class Sender:
    """Who caused an event, as the adapter authenticated them.

    It names no adapter: a sender belongs to the adapter whose event it is in,
    so no adapter can speak for another's users.
    """

    user: str
    """The platform's own identifier, never a display name."""
    display: str = ""


@dataclass(frozen=True, slots=True)
class InboundEvent:
    """Something that happened on a resource, in one scope."""

    scope: ScopeRef
    kind: str
    """What happened, in the adapter's terms: "card_todo", "message", "mention"."""
    text: str = ""
    """Untrusted content, shown to a model only inside an escaped envelope."""
    sender: Sender | None = None
    details: Mapping[str, JSONValue] = field(default_factory=dict)
    title: str = ""
    """A short label for the scope, for envelopes and logs."""


@dataclass(frozen=True, slots=True)
class Grant:
    """What a host asks an adapter to allow a scope's session."""

    read: Reach = "scope"


@dataclass(frozen=True, slots=True)
class Audience:
    """Who can see what a scope's tools write."""

    key: str
    """Stable across runs, such as "dm:U012ABC" or "channel:C042"."""
    members: frozenset[str] | None = None
    """This adapter's own user ids of the people in it, not the robot's own;
    None for a group the adapter cannot list. The host maps them to principals
    through the correlation table; the adapter never sees principal ids."""


@dataclass(frozen=True, slots=True)
class ScopeCallContext:
    """What a scope tool is given besides its arguments."""

    tool_call_id: str
    hints: ModelHints


@runtime_checkable
class ScopeHost(Protocol):
    """The tools of one scope, minted by its adapter."""

    @property
    def ref(self) -> ScopeRef: ...

    @property
    def audience(self) -> Audience: ...

    @property
    def read(self) -> Reach:
        """The reach the adapter actually granted, which may be narrower."""
        ...

    def tool_specs(self) -> Sequence[ToolSpec]: ...

    async def call_tool(
        self, name: str, arguments: Mapping[str, object], ctx: ScopeCallContext
    ) -> ToolOutcome:
        """Run one of this scope's tools.

        Raises `ToolInputError` for arguments the tool cannot honour and
        `UnknownToolError` for a tool the scope does not offer.
        """
        ...

    async def close(self) -> None: ...


class Adapter(Protocol):
    """A connection to a resource, its events, and the scopes in it."""

    @property
    def name(self) -> str: ...

    @property
    def credentialed(self) -> bool:
        """Whether it holds secrets, such as a platform token."""
        ...

    async def poll(self, cursor: str | None) -> tuple[Sequence[InboundEvent], str | None]:
        """Return the events after `cursor`, and the cursor to pass next.

        The cursor is opaque to the caller. An adapter may report state rather
        than changes, so the same event can come again.
        """
        ...

    async def open_scope(self, ref: ScopeRef, grant: Grant) -> ScopeHost:
        """Mint the tools for `ref`, as far as `grant` asks and the adapter allows.

        Raises `ScopeRefused` for a ref the adapter will not open.
        """
        ...


@runtime_checkable
class ToolCatalog(Protocol):
    """An adapter that can say what its scopes' tools are before opening one.

    A shared session holds every adapter's tools from its start, before any
    scope is open, so its host needs each tool's schema up front. A scope host
    may offer fewer of them; a call to one it does not offer is refused there.
    """

    def scope_tool_specs(self) -> Sequence[ToolSpec]: ...


@runtime_checkable
class AdapterTools(Protocol):
    """An adapter with tools that act on it as a whole, not on one scope.

    A shared session offers them with no handle, so that it can do what no
    event asked about, such as add a card when a person asks for one at its
    frontend. An adapter tool takes the place, there, of a scope tool of the
    same name; a run of one scope still has that scope's.
    """

    def adapter_tool_specs(self) -> Sequence[ToolSpec]: ...

    async def call_adapter_tool(
        self, name: str, arguments: Mapping[str, object], ctx: ScopeCallContext
    ) -> ToolOutcome: ...


@runtime_checkable
class PrivateScopes(Protocol):
    """An adapter that can reach a scope private to one of its users.

    The host uses it to hand a request off from a shared scope to its sender's
    own, and to ask them there to confirm it. Both take the adapter's own ids.
    The host opens a private scope to check its audience, possibly while a run
    of it has it open too.
    """

    async def private_scope(self, user: str) -> ScopeRef | None:
        """The scope only `user` and the robot can see, such as a direct message.

        None if there is none. It may open one, on platforms where that is a
        call. The host opens it and checks its audience before using it.
        """
        ...

    async def send(self, ref: ScopeRef, text: str) -> None:
        """Post the host's `text` to the private scope `ref`, literally.

        No mentions, markup or link previews: the text quotes other people.
        """
        ...


@runtime_checkable
class RunReplies(Protocol):
    """An adapter whose scopes are answered by what a run says last.

    A chat robot replies by talking, not by calling a tool: a small model
    asked to call one to speak often fails to. A shared session runs such a
    scope's events in a prompt of their own, with nothing from any other
    scope, tells the adapter when that prompt starts, and passes it the
    model's last text when it ends. The adapter decides what reaches the
    scope: the text as a reply, nothing if it already replied with a tool,
    or a line of its own if the run failed.
    """

    async def run_started(self, ref: ScopeRef) -> None:
        """A prompt carrying `ref`'s events has started: show that it is being answered."""
        ...

    async def run_ended(self, ref: ScopeRef, text: str, *, failed: bool) -> None:
        """The prompt has ended. `text` is the model's last text, without its
        thinking; empty for none, or when it was stopped. `failed` if it ended
        on a model or provider error."""
        ...


@dataclass(frozen=True, slots=True)
class Line:
    """One thing said in a conversation."""

    who: str
    """Who said it, as people there see them; empty for the robot itself."""
    text: str


@runtime_checkable
class Converses(Protocol):
    """An adapter whose scopes are conversations, which the robot is one of
    the people in.

    A shared session shows a scope's events with what was said there just
    before them, the robot's own words among it, so the model reads them as
    the next part of a conversation and not as requests one by one.
    """

    def earlier(self, event: InboundEvent) -> Sequence[Line]:
        """What was said in `event`'s scope just before it, oldest first."""
        ...


class ScopeRefused(LookupError):
    """An adapter will not open a scope."""


class CredentialedAdapterRefused(PermissionError):
    """A registry that allows no credentials was given an adapter that holds some."""


class AdapterRegistry:
    """The adapters of one process, kept for as long as it runs."""

    def __init__(self, *, allow_credentialed: bool) -> None:
        self._allow_credentialed = allow_credentialed
        self._adapters: dict[str, Adapter] = {}

    @property
    def allow_credentialed(self) -> bool:
        return self._allow_credentialed

    def add(self, adapter: Adapter) -> None:
        if adapter.credentialed and not self._allow_credentialed:
            raise CredentialedAdapterRefused(
                f"adapter {adapter.name!r} holds credentials, and this registry allows none"
            )
        if adapter.name in self._adapters:
            raise ValueError(f"an adapter named {adapter.name!r} is already registered")
        self._adapters[adapter.name] = adapter

    def get(self, name: str) -> Adapter:
        try:
            return self._adapters[name]
        except KeyError:
            raise LookupError(f"no adapter named {name!r}") from None

    def __iter__(self) -> Iterator[Adapter]:
        return iter(self._adapters.values())

    def __len__(self) -> int:
        return len(self._adapters)


type ScopeToolFunction = Callable[[Mapping[str, object], ScopeCallContext], Awaitable[ToolOutcome]]


@dataclass(frozen=True, slots=True)
class _ScopeTool:
    spec: ToolSpec
    run: ScopeToolFunction


class ScopeTools:
    """A `ScopeHost` built from async functions, for adapter authors.

    The adapter adds each tool with `add`, and passes the reach it allows.
    """

    def __init__(self, ref: ScopeRef, audience: Audience, read: Reach = "scope") -> None:
        self._ref = ref
        self._audience = audience
        self._read: Reach = read
        self._tools: dict[str, _ScopeTool] = {}
        self._closers: list[Callable[[], Awaitable[None]]] = []

    @property
    def ref(self) -> ScopeRef:
        return self._ref

    @property
    def audience(self) -> Audience:
        return self._audience

    @property
    def read(self) -> Reach:
        return self._read

    def add(
        self,
        name: str,
        description: str,
        parameters: Mapping[str, object],
        run: ScopeToolFunction,
        *,
        label: str | None = None,
    ) -> None:
        if name in self._tools:
            raise ValueError(f"scope tool {name!r} is already added")
        spec = ToolSpec(
            name=name,
            label=label or name,
            description=description,
            parameters=parameters,
            abort_on_cancel=False,
        )
        self._tools[name] = _ScopeTool(spec, run)

    def on_close(self, closer: Callable[[], Awaitable[None]]) -> None:
        self._closers.append(closer)

    def tool_specs(self) -> Sequence[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    async def call_tool(
        self, name: str, arguments: Mapping[str, object], ctx: ScopeCallContext
    ) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(name)
        return await tool.run(arguments, ctx)

    async def close(self) -> None:
        closers, self._closers = self._closers, []
        for closer in reversed(closers):
            await closer()


def text_outcome(text: str, *, details: JSONValue = None, is_error: bool = False) -> ToolOutcome:
    """A tool outcome holding one piece of text."""
    return ToolOutcome(content=(TextPart(text),), details=details, is_error=is_error)


def require_str(arguments: Mapping[str, object], name: str, *, allow_empty: bool = False) -> str:
    """The string argument `name`, or `ToolInputError`."""
    value = arguments.get(name)
    if not isinstance(value, str):
        raise ToolInputError(f"{name} must be a string")
    if not allow_empty and not value.strip():
        raise ToolInputError(f"{name} must not be empty")
    return value


__all__ = [
    "REACH_ORDER",
    "Adapter",
    "AdapterRegistry",
    "AdapterTools",
    "Audience",
    "Converses",
    "CredentialedAdapterRefused",
    "Grant",
    "InboundEvent",
    "Line",
    "PrivateScopes",
    "RunReplies",
    "Reach",
    "ScopeCallContext",
    "ScopeHost",
    "ScopeRef",
    "ScopeRefused",
    "ScopeToolFunction",
    "ScopeTools",
    "Sender",
    "ToolCatalog",
    "require_str",
    "text_outcome",
]
