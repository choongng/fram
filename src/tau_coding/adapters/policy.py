"""What a plugin's author decides: where each event goes, and what a run gets.

An adapter reports events; a `Policy` decides, in code, what each one does to
its scope. `route` returns `Record`, `Wake` or `Drop`. `plan` says what one
wake of the scope's session gets: its prompt, its grant, its decision tools.
The prompts carry the author's judgement; `route` carries the rules that must
not depend on a model, such as "a mention always gets another look".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from tau_exec.adapters import Grant, InboundEvent, ScopeRef

type Disposition = Literal["new", "engaged", "declined", "closed"]
type WakeMode = Literal["triage", "engaged"]
type Decision = Literal["engage", "decline", "close"]

DEFAULT_DECISIONS: dict[WakeMode, tuple[Decision, ...]] = {
    "triage": ("engage", "decline"),
    "engaged": ("close",),
}


@dataclass(frozen=True, slots=True)
class Record:
    """Keep the event in the scope's backlog; wake no one."""


@dataclass(frozen=True, slots=True)
class Wake:
    """Run the scope's session with its backlog and this event."""

    mode: WakeMode


@dataclass(frozen=True, slots=True)
class Drop:
    """Ignore the event."""


type Route = Record | Wake | Drop


@dataclass(frozen=True, slots=True)
class ScopeState:
    """What a policy is shown of a scope."""

    ref: ScopeRef
    disposition: Disposition
    title: str = ""
    backlog: Sequence[InboundEvent] = ()


@dataclass(frozen=True, slots=True)
class SessionPlan:
    """What one wake of a scope's session gets."""

    system: str
    grant: Grant = field(default_factory=Grant)
    decisions: tuple[Decision, ...] | None = None
    """The decision tools to offer; None for the mode's defaults."""
    memory: bool = False
    """Whether to offer `recall` and `remember` on the audience's store."""
    hand_off: frozenset[str] = frozenset()
    """The event kinds whose requests may be handed off to their sender's own
    scope, with the host's `hand_off` tool; none to offer no tool. Name only
    kinds whose text is the sender's own, such as "message" or "mention"."""
    workspace: bool = False
    """Whether to offer the `ws_*` file tools on the audience's workspace. The
    run is refused unless its audience is one person the table gives one."""
    max_turns: int | None = 12
    model: str | None = None
    """None for the host's model."""


class Policy(Protocol):
    """The loop-side half of a plugin."""

    def route(self, event: InboundEvent, scope: ScopeState) -> Route: ...

    def plan(self, scope: ScopeState, mode: WakeMode) -> SessionPlan: ...


__all__ = [
    "DEFAULT_DECISIONS",
    "Decision",
    "Disposition",
    "Drop",
    "Policy",
    "Record",
    "Route",
    "ScopeState",
    "SessionPlan",
    "Wake",
    "WakeMode",
]
