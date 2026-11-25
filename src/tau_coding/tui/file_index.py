"""The files of a session's workspace, kept ready for prompt completion.

Completion runs on every keypress and may not wait, and a workspace may be
another machine. So `WorkspaceFileIndex` answers from what it already knows and
learns in the background: it walks the workspace with `Workspace.list_dir`, and
tells the application when what it knows has changed.

The walk goes level by level, nearest the root first, and stops at a limit. So
a tree too large to hold is known from its top down, and one huge directory
cannot keep the rest from being seen. It shows a link to a directory as a
directory but does not go into it: what is behind a link may be any size, and
may be the tree itself. Such a directory is still listed when it is asked for by
name, as any directory outside the walk is.

What it knows goes stale as files change. Each question it is asked also starts
a fresh look, unless one finished a moment ago, so an open completion list
catches up with the workspace within a few seconds.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable, Coroutine
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import Any

from tau_coding.tui.autocomplete import FileEntry, ignored_completion_dirs
from tau_exec import Workspace

#: The walk stops after this many paths. A tree larger than this is completed
#: from the levels nearest its root only.
MAX_INDEXED_PATHS = 50_000

#: The walk goes no deeper than this many names below the root.
MAX_INDEXED_DEPTH = 32

#: How long an answer stands before the next question starts a fresh look.
REFRESH_SECONDS = 2.0


class WorkspaceFileIndex:
    """A `CompletionFiles` over a workspace, filled in the background.

    The index must be used from a running event loop: that is where its
    background work runs. `on_change` is called, on that loop, each time a walk
    or a listing ends with something different from what was known.
    """

    def __init__(
        self,
        workspace: Workspace,
        *,
        on_change: Callable[[], None] | None = None,
        refresh_seconds: float = REFRESH_SECONDS,
        max_paths: int = MAX_INDEXED_PATHS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._workspace = workspace
        self._on_change = on_change
        self._refresh_seconds = refresh_seconds
        self._max_paths = max_paths
        self._clock = clock
        self._root: PurePath | None = None
        self._tree: tuple[tuple[str, bool], ...] = ()
        self._listings: dict[str, tuple[FileEntry, ...] | None] = {}
        # When each thing was last looked at; the tree is under ``None``.
        self._looked_at: dict[str | None, float] = {}
        self._looking: dict[str | None, asyncio.Task[None]] = {}
        self._closed = False

    @property
    def workspace(self) -> Workspace:
        """Return the workspace this index describes."""
        return self._workspace

    @property
    def busy(self) -> bool:
        """Whether a look at the workspace is under way."""
        return bool(self._looking)

    def tree(self) -> tuple[tuple[str, bool], ...]:
        self._look(None, self._walk)
        return self._tree

    def children(self, directory: str) -> tuple[FileEntry, ...] | None:
        self._look(directory, lambda: self._list_one(directory))
        return self._listings.get(directory)

    def refresh(self) -> None:
        """Start a walk of the workspace now, unless one is under way."""
        self._looked_at.pop(None, None)
        self._look(None, self._walk)

    async def wait(self) -> None:
        """Wait until no look at the workspace is under way."""
        while self._looking:
            await asyncio.gather(*self._looking.values(), return_exceptions=True)

    def close(self) -> None:
        """Stop the background work. The index answers nothing new after this."""
        self._closed = True
        for task in self._looking.values():
            task.cancel()
        self._looking.clear()

    def _look(self, key: str | None, work: Callable[[], Coroutine[Any, Any, bool]]) -> None:
        if self._closed or key in self._looking:
            return
        looked_at = self._looked_at.get(key)
        if looked_at is not None and self._clock() - looked_at < self._refresh_seconds:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._run(key, work))
        self._looking[key] = task

    async def _run(self, key: str | None, work: Callable[[], Coroutine[Any, Any, bool]]) -> None:
        try:
            changed = await work()
        except Exception:
            # The workspace failed or was closed under the look. What was known
            # stands, and the next question tries again.
            changed = False
        finally:
            if self._looking.get(key) is asyncio.current_task():
                del self._looking[key]
        self._looked_at[key] = self._clock()
        if changed and not self._closed and self._on_change is not None:
            self._on_change()

    async def _absolute(self, directory: str) -> str:
        if self._root is None:
            info = await self._workspace.info()
            flavour = PureWindowsPath if info.platform == "win32" else PurePosixPath
            self._root = flavour(info.root)
        return str(self._root / directory) if directory else str(self._root)

    async def _list(self, directory: str) -> tuple[FileEntry, ...] | None:
        listed = await self._list_with_links(directory)
        return None if listed is None else listed[0]

    async def _list_with_links(
        self, directory: str
    ) -> tuple[tuple[FileEntry, ...], frozenset[str]] | None:
        """Return a directory's entries, and the names among them that are links."""
        absolute = await self._absolute(directory)
        try:
            listed = await self._workspace.list_dir(absolute)
        except OSError:
            return None
        assert self._root is not None
        # A listing does not follow links, and completion shows a link to a
        # directory as a directory.
        links = [entry.path for entry in listed if entry.kind == "symlink"]
        followed = await asyncio.gather(*(self._workspace.stat(path) for path in links))
        targets = dict(zip(links, followed, strict=True))
        entries: list[FileEntry] = []
        linked: set[str] = set()
        for entry in listed:
            target = targets.get(entry.path, entry)
            name = type(self._root)(entry.path).name
            entries.append(FileEntry(name=name, is_dir=target is not None and target.kind == "dir"))
            if entry.kind == "symlink":
                linked.add(name)
        return tuple(sorted(entries, key=lambda item: item.name.lower())), frozenset(linked)

    async def _list_one(self, directory: str) -> bool:
        entries = await self._list(directory)
        known = directory in self._listings
        changed = not known or self._listings[directory] != entries
        self._listings[directory] = entries
        return changed

    async def _walk(self) -> bool:
        ignored = ignored_completion_dirs()
        paths: list[tuple[str, bool]] = []
        listings: dict[str, tuple[FileEntry, ...] | None] = {}
        # Level by level: a directory's entries together, then those of each
        # directory beside it, then the level below. When the limit ends the
        # walk, what is missing is the deepest part and not a whole branch.
        queue = deque([""])
        while queue and len(paths) < self._max_paths:
            directory = queue.popleft()
            listed = await self._list_with_links(directory)
            if listed is None:
                listings[directory] = None
                continue
            entries, linked = listed
            listings[directory] = entries
            for entry in entries:
                if entry.name in ignored:
                    continue
                child = f"{directory}/{entry.name}" if directory else entry.name
                paths.append((child, entry.is_dir))
                if (
                    entry.is_dir
                    # A linked directory is shown and not entered.
                    and entry.name not in linked
                    and child.count("/") + 1 < MAX_INDEXED_DEPTH
                ):
                    queue.append(child)
        tree = tuple(paths[: self._max_paths])
        changed = tree != self._tree or any(
            directory not in self._listings or self._listings[directory] != entries
            for directory, entries in listings.items()
        )
        self._tree = tree
        self._listings.update(listings)
        now = self._clock()
        for directory in listings:
            self._looked_at[directory] = now
        return changed


__all__ = [
    "MAX_INDEXED_DEPTH",
    "MAX_INDEXED_PATHS",
    "REFRESH_SECONDS",
    "WorkspaceFileIndex",
]
