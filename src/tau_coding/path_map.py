"""Where the executor finds a file that exists only on the loop's host.

Nearly everything the model is told to open is already in its workspace. Two
kinds of file are not: the user's own skills, and the transcripts and reports
of sub-agents. Both live under the Tau home, on the machine the loop runs on,
while the model's `read` and `bash` run in the executor. A `PathMap` gives the
path the executor reads such a file under, and is consulted wherever prompt
text or a tool result names one.

A workspace in the loop's process, or in a process beside it, sees the host's
files under the host's names, so its map is the identity and nothing is
copied. That is the only map there is until a workspace can be somewhere else.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from tau_exec import WsPath


class PathMap(Protocol):
    """Translates the path of a host-only file into the executor's path for it."""

    def to_workspace(self, host_path: Path) -> WsPath:
        """Return the path under which the executor reads `host_path`."""
        ...


class IdentityPathMap:
    """The map for an executor that sees the host's files under their own names."""

    def to_workspace(self, host_path: Path) -> WsPath:
        return WsPath(str(host_path))


__all__ = ["IdentityPathMap", "PathMap"]
