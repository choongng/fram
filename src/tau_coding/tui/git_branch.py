"""The git branch checked out in a session's workspace, for the session chrome.

The chrome is redrawn after every message, and the workspace may be another
machine, so drawing never waits for git. `WorkspaceGitBranch` hands back the
branch it last saw and asks again in the background, through `Workspace.exec`,
every few seconds for as long as it is open.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from tau_exec import ExecSpec, Workspace, run

#: What is shown when no branch is known: outside a repository, on a detached
#: head, without git, or before the first answer.
NO_GIT_BRANCH = "--"

#: How long an answer stands before the branch is asked for again.
GIT_BRANCH_RECHECK_SECONDS = 5.0

#: How long git may take to answer before the question is given up.
GIT_BRANCH_TIMEOUT_SECONDS = 5.0


class WorkspaceGitBranch:
    """The workspace's checked-out branch, kept up to date in the background.

    It must be used from a running event loop. The first `current()` starts the
    watch. From then until `close()`, git is asked again every
    `recheck_seconds`, whether or not anything draws, so a branch switched while
    the application sits idle is still seen. `on_change` is called, on that
    loop, each time git names a different branch from the one last seen.
    """

    def __init__(
        self,
        workspace: Workspace,
        *,
        on_change: Callable[[], None] | None = None,
        recheck_seconds: float = GIT_BRANCH_RECHECK_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._workspace = workspace
        self._on_change = on_change
        self._recheck_seconds = recheck_seconds
        self._clock = clock
        self._branch = NO_GIT_BRANCH
        self._checked_at: float | None = None
        self._check: asyncio.Task[None] | None = None
        self._recheck: asyncio.TimerHandle | None = None
        # Whether the branch was asked for while the check under way was
        # running, and whether that check is the one such a question started.
        self._asked_during_check = False
        self._check_is_follow_up = False
        self._closed = False

    @property
    def workspace(self) -> Workspace:
        """Return the workspace whose branch this is."""
        return self._workspace

    def current(self) -> str:
        """Return the branch last seen, and see that it is checked again soon.

        A check starts now when the last one is old enough. One already under
        way may have read the branch before whatever prompted this question, so
        one more follows it. That one is not followed in turn: a busy screen
        asks all the time, and git is not to run without pause for it.
        """
        if self._closed:
            return self._branch
        if self._check is not None:
            self._asked_during_check = not self._check_is_follow_up
            return self._branch
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._branch
        if self._checked_at is None or self._due_in() <= 0:
            self._start(loop)
        elif self._recheck is None:
            self._arm(loop)
        return self._branch

    async def wait(self) -> None:
        """Wait until no check is under way."""
        while self._check is not None:
            await asyncio.gather(self._check, return_exceptions=True)

    def close(self) -> None:
        """Stop the background work."""
        self._closed = True
        if self._recheck is not None:
            self._recheck.cancel()
            self._recheck = None
        if self._check is not None:
            self._check.cancel()
            self._check = None

    def _due_in(self) -> float:
        assert self._checked_at is not None
        return self._recheck_seconds - (self._clock() - self._checked_at)

    def _arm(self, loop: asyncio.AbstractEventLoop) -> None:
        self._recheck = loop.call_later(max(self._due_in(), 0.0), self._recheck_now)

    def _recheck_now(self) -> None:
        self._recheck = None
        if not self._closed and self._check is None:
            self._start(asyncio.get_running_loop())

    def _start(self, loop: asyncio.AbstractEventLoop, *, follow_up: bool = False) -> None:
        if self._recheck is not None:
            self._recheck.cancel()
            self._recheck = None
        self._asked_during_check = False
        self._check_is_follow_up = follow_up
        self._check = loop.create_task(self._run())

    async def _run(self) -> None:
        try:
            branch = await self._read()
        finally:
            if self._check is asyncio.current_task():
                self._check = None
        if self._closed:
            return
        self._checked_at = self._clock()
        changed = branch != self._branch
        self._branch = branch
        # The next check is set before anyone is told, so the watch goes on
        # whatever the answer was and whatever is done about it.
        loop = asyncio.get_running_loop()
        if self._asked_during_check:
            self._start(loop, follow_up=True)
        else:
            self._arm(loop)
        if changed and self._on_change is not None:
            self._on_change()

    async def _read(self) -> str:
        spec = ExecSpec(
            argv=("git", "branch", "--show-current"),
            timeout=GIT_BRANCH_TIMEOUT_SECONDS,
        )
        try:
            output, status = await run(self._workspace, spec)
        except Exception:
            # No git there, or the workspace failed or was closed: no branch.
            return NO_GIT_BRANCH
        if status.exit_code != 0:
            return NO_GIT_BRANCH
        # The output is git's stdout and stderr together, so a warning may come
        # before the name or after it. A branch name has no space and no colon
        # in it, and a line of warning has one or the other, so the name is the
        # lowest line with neither. With no such line there is no branch to show.
        lines = output.decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            candidate = line.strip()
            if candidate and ":" not in candidate and not any(c.isspace() for c in candidate):
                return candidate
        return NO_GIT_BRANCH


__all__ = [
    "GIT_BRANCH_RECHECK_SECONDS",
    "NO_GIT_BRANCH",
    "WorkspaceGitBranch",
]
