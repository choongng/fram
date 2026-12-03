"""Handing a request in a shared scope off to its sender's own scope.

A shared thread is planned as its channel, so a request that needs the sender's
own reach ("summarise what I missed in my DMs") cannot be done where it is
asked. The thread's run points at the message with the host's `hand_off` tool;
the host finds the sender through the correlation table, saves a pending
hand-off on the scope private to them, and asks them there to confirm it with a
code. Only their reply, in that scope, with that code, puts a `handoff` event in
the scope's backlog and wakes it. So no run does work for a person until that
person has said so, where only they can.

See `dev-notes/design/adapters-handoff.md`.
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import asdict, dataclass
from pathlib import Path

from tau_agent.session import CustomMessageEntry
from tau_coding.adapters.store import ScopeStore
from tau_exec.adapters import InboundEvent, ScopeRef, Sender

HANDOFF_KIND = "handoff"
"""The kind of the event that delivers a confirmed hand-off. Only the host makes one."""
MAX_TASK = 200
"""The longest `task` the thread robot may give, in characters."""
EXPIRY_SECONDS = 24 * 60 * 60
"""How long a hand-off waits for its confirmation."""

CONFIRMING_KINDS = frozenset({"message", "mention"})
"""The kinds of event whose text is its sender's own, so may confirm a hand-off."""

_CODE_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
_CODE_LENGTH = 4
_FILE = "handoff.json"
_MAX_TITLE = 100
_MAX_QUOTE = 500
_ANSWER = re.compile(r"^yes\s+([a-z0-9]{4})$")


def _flat(text: str, limit: int) -> str:
    """`text` on one line, at most `limit` characters."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def answer_code(event: InboundEvent) -> str | None:
    """The code of a `yes <code>` reply, from an event that may give one."""
    if event.kind not in CONFIRMING_KINDS:
        return None
    match = _ANSWER.match(" ".join(event.text.strip().rstrip(".!").lower().split()))
    return match.group(1) if match else None


class HandoffRefused(Exception):
    """A hand-off the host will not make. The reason is for the log, not the model."""


@dataclass(frozen=True, slots=True)
class PendingHandoff:
    """A hand-off saved on a private scope, waiting for its user's confirmation."""

    code: str
    user: str
    """The private scope's adapter's id of the person it is for."""
    display: str
    source: ScopeRef
    source_title: str
    text: str
    """The sender's words, verbatim."""
    task: str
    """The thread robot's one-line reading of them."""
    created: float

    def question(self) -> str:
        """What the host sends to the private scope."""
        where = _flat(self.source_title, _MAX_TITLE) or "another conversation"
        return (
            f'You asked in {where}: "{_flat(self.text, _MAX_QUOTE)}"\n'
            f"The robot there read it as: {self.task}\n"
            f'Reply "yes {self.code}" to start it here.'
        )

    def expired(self, now: float) -> bool:
        return now - self.created > EXPIRY_SECONDS

    def confirmed_by(self, event: InboundEvent) -> bool:
        """Whether `event` is this hand-off's user replying `yes <code>`."""
        return self.from_user(event) and answer_code(event) == self.code

    def from_user(self, event: InboundEvent) -> bool:
        return event.sender is not None and event.sender.user == self.user

    def event(self, ref: ScopeRef) -> InboundEvent:
        """The `handoff` event that delivers this hand-off to the scope `ref`."""
        where = _flat(self.source_title, _MAX_TITLE) or "another conversation"
        return InboundEvent(
            scope=ref,
            kind=HANDOFF_KIND,
            text=f"Asked in {where}:\n{self.text}\n\nThe robot there read it as:\n{self.task}",
            sender=Sender(self.user, self.display),
            details={"code": self.code, "from": f"{self.source.adapter}:{self.source.key}"},
        )


def new_code() -> str:
    return "".join(secrets.choice(_CODE_ALPHABET) for _ in range(_CODE_LENGTH))


def check_task(task: object) -> str:
    """The task, if it is one line of at most `MAX_TASK` characters."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if "\n" in task or "\r" in task:
        raise ValueError("task must be one line")
    if len(task) > MAX_TASK:
        raise ValueError(f"task must be at most {MAX_TASK} characters")
    return task.strip()


def _path(store: ScopeStore, ref: ScopeRef) -> Path:
    return store.scope_dir(ref) / _FILE


def load_pending(store: ScopeStore, ref: ScopeRef) -> PendingHandoff | None:
    path = _path(store, ref)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    source = data.pop("source")
    return PendingHandoff(source=ScopeRef(source["adapter"], source["key"]), **data)


def save_pending(store: ScopeStore, ref: ScopeRef, pending: PendingHandoff) -> None:
    store.write_file(ref, _FILE, json.dumps(asdict(pending), indent=2) + "\n")


def clear_pending(store: ScopeStore, ref: ScopeRef, code: str | None = None) -> None:
    """Delete the pending hand-off; with `code`, only if it is still that one."""
    if code is not None:
        pending = load_pending(store, ref)
        if pending is None or pending.code != code:
            return
    _path(store, ref).unlink(missing_ok=True)


def _is_handoff(data: object, code: str) -> bool:
    if not isinstance(data, dict) or data.get("kind") != HANDOFF_KIND:
        return False
    details = data.get("details")
    return isinstance(details, dict) and details.get("code") == code


async def already_recorded(store: ScopeStore, ref: ScopeRef, code: str) -> bool:
    """Whether this hand-off's event is in the backlog or the transcript already.

    It is in one or the other from when it is recorded: the backlog drops an
    event only once the envelope that delivered it is in the transcript. So a
    confirmation read again after a crash, before or after a resumed run
    delivered it, finds it.
    """
    if any(
        event.kind == HANDOFF_KIND and event.details.get("code") == code
        for event in store.backlog(ref)
    ):
        return True
    for entry in await store.transcript(ref).read_all():
        if isinstance(entry, CustomMessageEntry) and isinstance(entry.details, dict):
            events = entry.details.get("events")
            if isinstance(events, list) and any(_is_handoff(data, code) for data in events):
                return True
    return False


__all__ = [
    "CONFIRMING_KINDS",
    "EXPIRY_SECONDS",
    "HANDOFF_KIND",
    "MAX_TASK",
    "HandoffRefused",
    "PendingHandoff",
    "already_recorded",
    "answer_code",
    "check_task",
    "clear_pending",
    "load_pending",
    "new_code",
    "save_pending",
]
