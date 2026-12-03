"""Where the host keeps each scope's state, under `<tau home>/adapters/`.

```text
<root>/
  <adapter>/
    cursor.json              the adapter's last cursor
    <scope id>/
      scope.json             the ref, the disposition, whether a run finished
      backlog.jsonl          events recorded since the last wake
      messages.jsonl         the scope session's transcript
      handoff.json           a hand-off waiting for its confirmation, if any
```

The scope id is a hash of the ref, which keeps platform identifiers out of
file names. Every file here is the host's; no session's tools can reach it.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from tau_agent.session import JsonlSessionStorage
from tau_coding.adapters.policy import Disposition, WakeMode
from tau_exec import JSONValue
from tau_exec.adapters import InboundEvent, ScopeRef, Sender

_DISPOSITIONS: frozenset[str] = frozenset({"new", "engaged", "declined", "closed"})
_MODES: frozenset[str] = frozenset({"triage", "engaged"})
_RESERVED = frozenset({"memory", "principals.toml"})
"""Names under the root that are the host's own, so no adapter may take them."""


def scope_id(ref: ScopeRef) -> str:
    """The directory name of `ref`'s state."""
    digest = hashlib.sha256(f"{ref.adapter}\0{ref.key}".encode()).hexdigest()
    return digest[:32]


def _check_adapter_name(name: str) -> str:
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\0" in name:
        raise ValueError(f"adapter name {name!r} cannot be a directory name")
    if name in _RESERVED:
        raise ValueError(f"adapter name {name!r} is the host's own")
    return name


@dataclass(frozen=True, slots=True)
class ScopeRecord:
    """What `scope.json` holds."""

    ref: ScopeRef
    disposition: Disposition = "new"
    title: str = ""
    unfinished: bool = False
    """A run was started and did not finish: wake it again when the host starts."""
    wakes: int = 0
    mode: WakeMode | None = None
    """The mode of the latest run, so an unfinished one resumes as it began."""


def event_to_json(event: InboundEvent) -> dict[str, JSONValue]:
    sender: JSONValue = None
    if event.sender is not None:
        sender = {
            "user": event.sender.user,
            "display": event.sender.display,
        }
    return {
        "scope": {"adapter": event.scope.adapter, "key": event.scope.key},
        "kind": event.kind,
        "text": event.text,
        "sender": sender,
        "details": dict(event.details),
        "title": event.title,
    }


def event_from_json(data: Mapping[str, object]) -> InboundEvent:
    scope = cast("Mapping[str, str]", data["scope"])
    raw_sender = cast("Mapping[str, str] | None", data.get("sender"))
    sender = None
    if raw_sender is not None:
        sender = Sender(raw_sender["user"], raw_sender.get("display", ""))
    return InboundEvent(
        scope=ScopeRef(scope["adapter"], scope["key"]),
        kind=str(data["kind"]),
        text=str(data.get("text", "")),
        sender=sender,
        details=cast("Mapping[str, JSONValue]", data.get("details") or {}),
        title=str(data.get("title", "")),
    )


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w", encoding="utf-8") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)


class ScopeStore:
    """The scopes' state on disk."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _adapter_dir(self, adapter: str) -> Path:
        return self.root / _check_adapter_name(adapter)

    def scope_dir(self, ref: ScopeRef) -> Path:
        return self._adapter_dir(ref.adapter) / scope_id(ref)

    # The cursor.

    def cursor(self, adapter: str) -> str | None:
        path = self._adapter_dir(adapter) / "cursor.json"
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8")).get("cursor")
        return value if isinstance(value, str) else None

    def save_cursor(self, adapter: str, cursor: str | None) -> None:
        path = self._adapter_dir(adapter) / "cursor.json"
        _write_atomic(path, json.dumps({"cursor": cursor}) + "\n")

    # The scope record.

    def load(self, ref: ScopeRef) -> ScopeRecord:
        path = self.scope_dir(ref) / "scope.json"
        if not path.exists():
            return ScopeRecord(ref)
        data = json.loads(path.read_text(encoding="utf-8"))
        disposition = data.get("disposition", "new")
        if disposition not in _DISPOSITIONS:
            raise ValueError(f"{path}: unknown disposition {disposition!r}")
        return ScopeRecord(
            ref=ref,
            disposition=cast("Disposition", disposition),
            title=str(data.get("title", "")),
            unfinished=bool(data.get("unfinished", False)),
            wakes=int(data.get("wakes", 0)),
            mode=cast("WakeMode", data["mode"]) if data.get("mode") in _MODES else None,
        )

    def save(self, record: ScopeRecord) -> None:
        data = {
            "adapter": record.ref.adapter,
            "key": record.ref.key,
            "disposition": record.disposition,
            "title": record.title,
            "unfinished": record.unfinished,
            "wakes": record.wakes,
            "mode": record.mode,
        }
        _write_atomic(self.scope_dir(record.ref) / "scope.json", json.dumps(data, indent=2) + "\n")

    def update(self, ref: ScopeRef, **changes: object) -> ScopeRecord:
        record = replace(self.load(ref), **changes)  # type: ignore[arg-type]
        self.save(record)
        return record

    def unfinished(self, adapter: str) -> Iterator[ScopeRecord]:
        """The scopes of `adapter` whose last run did not finish."""
        directory = self._adapter_dir(adapter)
        if not directory.is_dir():
            return
        for path in sorted(directory.glob("*/scope.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("unfinished"):
                yield self.load(ScopeRef(str(data["adapter"]), str(data["key"])))

    # The backlog.

    def append_backlog(self, event: InboundEvent) -> None:
        path = self.scope_dir(event.scope) / "backlog.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event_to_json(event)) + "\n")
            file.flush()
            os.fsync(file.fileno())

    def backlog(self, ref: ScopeRef) -> list[InboundEvent]:
        path = self.scope_dir(ref) / "backlog.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [event_from_json(json.loads(line)) for line in lines if line.strip()]

    def remove_backlog(self, ref: ScopeRef, events: Sequence[InboundEvent]) -> None:
        """Drop `events`, which a run has delivered, leaving any recorded since."""
        path = self.scope_dir(ref) / "backlog.jsonl"
        if not path.exists() or not events:
            return
        delivered = [event_to_json(event) for event in events]
        rest: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            if data in delivered:
                delivered.remove(data)
            else:
                rest.append(line)
        _write_atomic(path, "".join(f"{line}\n" for line in rest))

    def write_file(self, ref: ScopeRef, name: str, text: str) -> None:
        """Write a file of the scope's own, such as a pending hand-off, atomically."""
        _write_atomic(self.scope_dir(ref) / name, text)

    # The transcript.

    def transcript(self, ref: ScopeRef) -> JsonlSessionStorage:
        return JsonlSessionStorage(self.scope_dir(ref) / "messages.jsonl")


__all__ = [
    "ScopeRecord",
    "ScopeStore",
    "event_from_json",
    "event_to_json",
    "scope_id",
]
