"""The audience rule: what a session may read, given who sees what it writes.

> A session may read reach R and write to audience W only if everyone in W can
> already see R.

The adapter says what a scope host may read (`ScopeHost.read`) and who sees
what it writes (`ScopeHost.audience`), as its own users' ids. The host maps
those to principals through the correlation table, and checks the pair before a
run, in the cases it can decide, refusing the run otherwise:

- `scope` and `container` are always allowed: the audience is the scope's own;
- `requester` only when the audience is exactly one known principal, the person
  the scope is private to, such as a direct message;
- `all` only when the audience is exactly the owner.

An audience with a member the table does not know, or knows under two
principals, is not known, and gets neither.
"""

from __future__ import annotations

from tau_coding.adapters.principals import PrincipalTable
from tau_exec.adapters import REACH_ORDER, Grant, ScopeHost


class ReachRefused(PermissionError):
    """A run would let a session read what its audience cannot see."""


def check_reach(grant: Grant, host: ScopeHost, principals: PrincipalTable) -> None:
    """Raise `ReachRefused` unless `host`'s reach is safe for its audience."""
    if REACH_ORDER.index(host.read) > REACH_ORDER.index(grant.read):
        raise ReachRefused(f"the adapter granted {host.read!r} reach; {grant.read!r} was asked")
    if host.read in ("scope", "container"):
        return
    audience = principals.audience(host.ref.adapter, host.audience.members)
    if host.read == "requester":
        if audience is None or len(audience) != 1:
            raise ReachRefused(
                f"requester reach with audience {host.audience.key!r}, not one known person"
            )
        return
    owners = frozenset(p.id for p in principals.principals.values() if p.is_owner)
    if len(owners) != 1 or audience != owners:
        raise ReachRefused(f"all reach with audience {host.audience.key!r}, not the owner")


__all__ = ["ReachRefused", "check_reach"]
