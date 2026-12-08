"""Agents another extension runs outside this process, followed through their transcripts.

An extension that runs agents of its own, for example as ``tau -p``
processes, can list them in the agent strip and ``/agents`` without importing
this package: it emits ``EXTERNAL_START`` on ``tau.events`` when an agent
starts, naming the agent's session transcript, and ``EXTERNAL_END`` when it
ends. The manager lists each as an *external* run, and this reader keeps the
run's messages current as the transcript grows, so the strip and the
conversation viewer show it like any spawned agent. External runs cannot be
steered or stopped from here: the process belongs to the extension that
started it, and no tool of this extension sees them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tau_agent.messages import AgentMessage, AssistantMessage, TextContent, ToolCall
from tau_agent.session import (
    MessageEntry,
    SessionEntry,
    SessionState,
    entry_from_json_line,
)

#: The ``tau.events`` channel an external agent's start arrives on. Its data
#: is a dict with ``source`` (the emitting extension's name), ``id`` (unique
#: among that source's runs) and ``transcript`` (the path of the agent's
#: session JSONL file, which may not exist yet; a relative path is resolved
#: against the current directory when the start arrives), all non-empty
#: strings, and optionally ``task`` (shown as the run's description),
#: ``role`` (shown as its agent type) and ``model``. A start for a
#: ``(source, id)`` already listed ends that run and replaces it, as when an
#: agent is resumed.
EXTERNAL_START = "subagents:external_start"
#: The channel an external agent's end arrives on: ``source`` and ``id`` as in
#: its start, ``ok`` (``True`` when it succeeded; anything else is a failure)
#: and optionally ``problem`` (why it failed). An end for a run not listed, or
#: already ended, is ignored. Every start must be followed by an end: a run
#: that never ends stays listed as running until it is dismissed in /agents.
EXTERNAL_END = "subagents:external_end"
#: How often a live external run's transcript is checked for growth.
EXTERNAL_POLL_SECONDS = 0.5
#: Finished external runs kept for /agents; an extension may start hundreds.
EXTERNAL_RUNS_KEPT = 30
#: Live external runs listed at once. A start past this ends the oldest live
#: one, so emitters that never send an end cannot grow the list without bound.
EXTERNAL_LIVE_MAX = 16


@dataclass(frozen=True, slots=True)
class ExternalStart:
    """A parsed ``EXTERNAL_START`` announcement."""

    source: str
    id: str
    transcript: Path
    task: str = ""
    role: str = ""
    model: str = ""

    @property
    def key(self) -> str:
        return external_key(self.source, self.id)


@dataclass(frozen=True, slots=True)
class ExternalEnd:
    """A parsed ``EXTERNAL_END`` announcement."""

    source: str
    id: str
    ok: bool
    problem: str = ""

    @property
    def key(self) -> str:
        return external_key(self.source, self.id)


def external_key(source: str, run_id: str) -> str:
    """The id an external run is listed under.

    It holds a colon, which a spawned agent's id (``agent-N``) never does, so
    an external run cannot shadow a spawned one, and the source keeps two
    extensions' ids apart.
    """
    return f"{source}:{run_id}"


def _text(data: Mapping[object, object], name: str) -> str:
    value = data.get(name)
    return value if isinstance(value, str) else ""


def parse_start(data: object) -> ExternalStart | None:
    """Read a start announcement; None when a required field is missing."""
    if not isinstance(data, Mapping):
        return None
    source, run_id = _text(data, "source"), _text(data, "id")
    transcript = _text(data, "transcript")
    if not (source and run_id and transcript):
        return None
    return ExternalStart(
        source=source,
        id=run_id,
        transcript=Path(transcript).expanduser().absolute(),
        task=_text(data, "task"),
        role=_text(data, "role"),
        model=_text(data, "model"),
    )


def parse_end(data: object) -> ExternalEnd | None:
    """Read an end announcement; None when ``source`` or ``id`` is missing."""
    if not isinstance(data, Mapping):
        return None
    source, run_id = _text(data, "source"), _text(data, "id")
    if not (source and run_id):
        return None
    return ExternalEnd(
        source=source,
        id=run_id,
        ok=data.get("ok") is True,
        problem=_text(data, "problem"),
    )


@dataclass(frozen=True, slots=True)
class TranscriptView:
    """What a transcript says so far, replaced whole on each refresh.

    ``turns`` and ``tool_calls`` count every assistant message the file holds,
    so a compaction, which shortens ``messages``, does not lower them.
    """

    messages: tuple[AgentMessage, ...] = ()
    turns: int = 0
    tool_calls: int = 0
    last_text: str = ""
    #: The tool the last message calls, when the agent is waiting on one.
    current_tool: str | None = None


class ExternalTranscript:
    """A session JSONL file read incrementally as another process appends to it.

    Each refresh reads only what was appended since the last one, and only
    whole lines: the writer's last line may be half-written, and is picked up
    on the next refresh once its newline lands. A line that does not parse, or
    an entry that does not fit the session tree, is skipped rather than
    stopping the view. ``refresh`` does blocking file I/O, so the manager runs
    it in a worker thread; ``view`` is replaced in one assignment, so the
    event loop always reads a consistent snapshot.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.view = TranscriptView()
        self._entries: list[SessionEntry] = []
        self._offset = 0
        self._stamp: tuple[int, int, int] | None = None

    @property
    def messages(self) -> tuple[AgentMessage, ...]:
        return self.view.messages

    def refresh(self) -> bool:
        """Read what was appended since the last refresh; True when the view changed."""
        try:
            stat = self.path.stat()
        except OSError:
            return False
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if stamp == self._stamp:
            return False
        if self._stamp is not None and (
            stat.st_ino != self._stamp[0] or stat.st_size < self._offset
        ):
            # Replaced or truncated (tau rewrites a session file atomically): start over.
            self._entries = []
            self._offset = 0
        self._stamp = stamp
        try:
            with self.path.open("rb") as handle:
                handle.seek(self._offset)
                data = handle.read()
        except OSError:
            return False
        end = data.rfind(b"\n")
        if end >= 0:
            self._offset += end + 1
            text = data[: end + 1].decode("utf-8", errors="replace")
            self._add([line for line in text.splitlines() if line.strip()])
        view = self._build_view()
        if view == self.view:
            return False
        self.view = view
        return True

    def _add(self, lines: list[str]) -> None:
        new: list[SessionEntry] = []
        for line in lines:
            try:
                new.append(entry_from_json_line(line))
            except Exception:  # noqa: BLE001 - one bad line must not stop the view
                continue
        if not new:
            return
        if _fits([*self._entries, *new]):
            self._entries = [*self._entries, *new]
            return
        # Something in this batch breaks the tree (an entry whose parent is
        # missing, say): keep the entries that fit, one at a time.
        for entry in new:
            if _fits([*self._entries, entry]):
                self._entries = [*self._entries, entry]

    def _build_view(self) -> TranscriptView:
        try:
            messages = SessionState.from_entries(self._entries).messages
        except Exception:  # noqa: BLE001 - _add keeps the tree valid; be safe anyway
            return self.view
        assistants = [
            entry.message
            for entry in self._entries
            if isinstance(entry, MessageEntry)
            and isinstance(entry.message, AssistantMessage)
        ]
        tool_calls = sum(len(_calls_of(message)) for message in assistants)
        last_text = ""
        for message in reversed(assistants):
            last_text = _text_of(message)
            if last_text:
                break
        last = messages[-1] if messages else None
        calls = _calls_of(last) if isinstance(last, AssistantMessage) else []
        return TranscriptView(
            messages=messages,
            turns=len(assistants),
            tool_calls=tool_calls,
            last_text=last_text,
            current_tool=calls[-1].name if calls else None,
        )


def _fits(entries: list[SessionEntry]) -> bool:
    try:
        SessionState.from_entries(entries)
    except Exception:  # noqa: BLE001 - SessionTreeError, or any entry that does not fit
        return False
    return True


def _calls_of(message: AssistantMessage) -> list[ToolCall]:
    return [part for part in message.content if isinstance(part, ToolCall)]


def _text_of(message: AssistantMessage) -> str:
    return "".join(
        part.text for part in message.content if isinstance(part, TextContent)
    ).strip()
