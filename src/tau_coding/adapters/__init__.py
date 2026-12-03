"""The loop-side half of adapters: routing events and running scope sessions.

`tau_exec.adapters` holds what runs beside a resource: adapters, their scope
hosts and the registry. This package holds what runs beside the model: the
`AdapterHost`, which polls adapters, keeps each scope's state with a
`ScopeStore`, asks the plugin's `Policy` where each event goes, and runs each
scope's own session, a `CodingSession` from an `InstanceFactory`. See
`dev-notes/design/adapters.md`.
"""

from tau_coding.adapters.envelope import ENVELOPE_TYPE, envelope
from tau_coding.adapters.host import AdapterHost, RunFailure, ScopeHostMismatch
from tau_coding.adapters.instances import CodingInstances, InstanceFactory, InstanceRequest
from tau_coding.adapters.memory import MemoryStore
from tau_coding.adapters.policy import (
    Decision,
    Disposition,
    Drop,
    Policy,
    Record,
    Route,
    ScopeState,
    SessionPlan,
    Wake,
    WakeMode,
)
from tau_coding.adapters.principals import Principal, PrincipalTable, PrincipalTableError
from tau_coding.adapters.reach import ReachRefused, check_reach
from tau_coding.adapters.store import ScopeRecord, ScopeStore, scope_id

__all__ = [
    "ENVELOPE_TYPE",
    "AdapterHost",
    "CodingInstances",
    "Decision",
    "Disposition",
    "Drop",
    "InstanceFactory",
    "InstanceRequest",
    "MemoryStore",
    "Policy",
    "Principal",
    "PrincipalTable",
    "PrincipalTableError",
    "ReachRefused",
    "Record",
    "Route",
    "RunFailure",
    "ScopeHostMismatch",
    "ScopeRecord",
    "ScopeState",
    "ScopeStore",
    "SessionPlan",
    "Wake",
    "WakeMode",
    "check_reach",
    "envelope",
    "scope_id",
]
