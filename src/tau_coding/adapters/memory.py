"""Memory per audience: what a bot remembers, kept apart by who can see it.

A store is one Markdown file per audience, under `<root>/memory/`, named by a
hash of the adapter's name and the audience's key, since two adapters may use
the same key for different people. A session is given only its own audience's store,
through two tools, `recall` and `remember`. So what a bot learns in Alice's
direct messages reaches only sessions whose audience is Alice, and a shared
channel's sessions use the channel's store. The separation is in which file
each session's tools close over, not in a prompt.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

from tau_agent.messages import TextContent
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
    ToolReportedError,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue
from tau_exec.adapters import Audience

#: The most a store may hold, in bytes of UTF-8.
DEFAULT_MEMORY_LIMIT = 16_000


class MemoryStore:
    """One audience's memory file, for the audiences of one adapter."""

    def __init__(
        self, root: Path, adapter: str, audience: Audience, *, limit: int = DEFAULT_MEMORY_LIMIT
    ) -> None:
        digest = hashlib.sha256(f"{adapter}\0{audience.key}".encode()).hexdigest()[:32]
        self.path = root / "memory" / f"{digest}.md"
        self.audience = audience
        self.limit = limit

    def read(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def remember(self, text: str) -> None:
        line = " ".join(text.split())
        if not line:
            raise ValueError("there is nothing to remember")
        current = self.read()
        entry = f"- {line}\n"
        if len((current + entry).encode()) > self.limit:
            raise ValueError(
                f"memory is full ({self.limit} bytes); it cannot take more in this version"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(entry)
            file.flush()
            os.fsync(file.fileno())

    def tools(self) -> list[AgentTool]:
        async def recall(
            tool_call_id: str,
            arguments: Mapping[str, JSONValue],
            signal: ToolCancellationToken | None = None,
            on_update: ToolUpdateCallback | None = None,
        ) -> AgentToolResult:
            del tool_call_id, arguments, signal, on_update
            text = self.read() or "(nothing remembered yet)"
            return AgentToolResult(content=[TextContent(text=text)])

        async def remember(
            tool_call_id: str,
            arguments: Mapping[str, JSONValue],
            signal: ToolCancellationToken | None = None,
            on_update: ToolUpdateCallback | None = None,
        ) -> AgentToolResult:
            del tool_call_id, signal, on_update
            text = arguments.get("text")
            try:
                self.remember(text if isinstance(text, str) else "")
            except ValueError as error:
                raise ToolReportedError(
                    AgentToolResult(content=[TextContent(text=str(error))])
                ) from error
            return AgentToolResult(content=[TextContent(text="Remembered.")])

        return [
            AgentTool(
                name="recall",
                label="recall",
                description="Read what you have remembered for the people here.",
                parameters={"type": "object", "properties": {}},
                execute_fn=recall,
            ),
            AgentTool(
                name="remember",
                label="remember",
                description=(
                    "Remember one short fact for later conversations with the same people. "
                    "Only they will be shown it."
                ),
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                execute_fn=remember,
            ),
        ]


__all__ = ["DEFAULT_MEMORY_LIMIT", "MemoryStore"]
