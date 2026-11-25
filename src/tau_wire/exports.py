"""Capabilities: what each side hosts for the other, and handles on them.

The export table maps the IDs a peer may address to the objects behind them.
An ID is 64 random bits, so it cannot be guessed, and the table is the only
way a frame reaches an object: a peer holds exactly the capabilities it was
handed.

Each time a capability is sent, its entry gains a reference. The receiver
gives references back with `RELEASE`, and the entry's target is closed when
the last one goes. `RemoteRef` is the receiver's handle: it holds one
reference and returns it when closed or collected.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tau_wire.errors import ProtocolError

if TYPE_CHECKING:
    from tau_wire.connection import Connection, Target

BOOTSTRAP_ID = 0
"""The capability each side exports from the start. It is never released."""

DEFAULT_MAX_EXPORTS = 65536


@dataclass(slots=True)
class Export:
    target: Target
    interface: str
    key: object
    references: int


class ExportTable:
    """The capabilities one side of a connection hosts."""

    def __init__(self, *, max_exports: int = DEFAULT_MAX_EXPORTS) -> None:
        self._entries: dict[int, Export] = {}
        self._ids: dict[int, int] = {}
        self._max_exports = max_exports

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, capability_id: object) -> bool:
        return capability_id in self._entries

    def set_bootstrap(self, target: Target, interface: str = "Bootstrap") -> None:
        self._entries[BOOTSTRAP_ID] = Export(target, interface, target, 1)

    def add(self, key: object, interface: str, make: Callable[[], Target]) -> int:
        """Add a reference to the capability for `key`, making its entry if new.

        `key` is the object the capability stands for: sending the same
        object twice gives the same ID with two references.
        """
        known = self._ids.get(id(key))
        if known is not None:
            entry = self._entries[known]
            if entry.interface != interface:
                raise ValueError(
                    f"object is already exported as {entry.interface!r}, not {interface!r}"
                )
            entry.references += 1
            return known
        if len(self._entries) >= self._max_exports:
            raise OverflowError("too many capabilities exported on this connection")
        capability_id = secrets.randbits(64)
        while capability_id == BOOTSTRAP_ID or capability_id in self._entries:
            capability_id = secrets.randbits(64)
        self._entries[capability_id] = Export(make(), interface, key, 1)
        self._ids[id(key)] = capability_id
        return capability_id

    def get(self, capability_id: int) -> Export | None:
        return self._entries.get(capability_id)

    def release(self, capability_id: int, count: int) -> Target | None:
        """Give back `count` references. Returns the target to close, if that was the last.

        Raises `ProtocolError` for references the peer never held.
        """
        entry = self._entries.get(capability_id)
        if capability_id == BOOTSTRAP_ID or entry is None or not 0 < count <= entry.references:
            raise ProtocolError("release of references that are not held")
        entry.references -= count
        if entry.references:
            return None
        del self._entries[capability_id]
        del self._ids[id(entry.key)]
        return entry.target

    def remove(self, capability_id: int) -> None:
        """Forget an entry whose references all went at once, as a stream's do at its end."""
        entry = self._entries.pop(capability_id, None)
        if entry is not None:
            del self._ids[id(entry.key)]

    def drop(self, capability_id: int) -> None:
        """Take back one reference that was never sent. The target is not closed."""
        entry = self._entries.get(capability_id)
        if entry is None:
            return
        entry.references -= 1
        if not entry.references:
            del self._entries[capability_id]
            del self._ids[id(entry.key)]

    def clear(self) -> list[Target]:
        """Empty the table and return every target, for the connection to close."""
        targets = [entry.target for entry in self._entries.values()]
        self._entries.clear()
        self._ids.clear()
        return targets


class RemoteRef:
    """One reference to a capability the peer hosts.

    Close it to give the reference back. A reference that is dropped without
    being closed is given back when it is collected, so a forgotten handle
    costs the host nothing for long.
    """

    __slots__ = ("__weakref__", "_released", "capability_id", "connection", "interface")

    def __init__(self, connection: Connection, capability_id: int, interface: str) -> None:
        self.connection = connection
        self.capability_id = capability_id
        self.interface = interface
        self._released = False

    def __repr__(self) -> str:
        state = "released" if self._released else "held"
        return f"<RemoteRef {self.interface} {self.capability_id:#018x} {state}>"

    @property
    def released(self) -> bool:
        return self._released

    async def call(self, method: str, arguments: object) -> object:
        """Call a method of the capability. See `Connection.call`."""
        if self._released:
            raise RuntimeError(f"the reference to {self.interface} was released")
        return await self.connection.call(self.capability_id, method, arguments)

    def release(self) -> None:
        """Give the reference back. Releasing again does nothing."""
        if self._released:
            return
        self._released = True
        self.connection.release_remote(self.capability_id)

    def forget(self) -> None:
        """Drop the reference without telling the peer, which already let go of it."""
        self._released = True

    def __del__(self) -> None:
        if not self._released:
            self._released = True
            self.connection.release_remote_from_anywhere(self.capability_id)


__all__ = ["BOOTSTRAP_ID", "DEFAULT_MAX_EXPORTS", "Export", "ExportTable", "RemoteRef"]
