"""Keep a waiting session's prompt cache warm, or compact before it expires.

A long-lived session that waits on its user loses its Anthropic prompt cache
an hour after the last request touched it, and the next message pays to write
the whole context back. Two opt-in actions run just before that expiry:

- a keepalive resends the last request, which reads the cache and so restarts
  its lifetime. At most ``floor(cacheWrite1h / cacheRead)`` of them: by then
  the keepalives have cost what one rewrite would (the ski-rental bound);
- timed compaction, at the last expiry the session lets happen, compacts while
  the cache is warm if the context is at least a fraction of the auto-compact
  threshold.

The rules are fixed: the same idle time and context size always give the same
action. See ``dev-notes/design/idle-prompt-cache.md``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from os import environ
from typing import Literal, Protocol

from tau_agent.messages import Usage

_logger = logging.getLogger(__name__)

#: The cache lifetime these actions keep: Anthropic's 1-hour entry.
CACHE_LIFETIME_MS = 3_600_000
#: How long before an entry expires its action is due. Covers the estimate of
#: when the last request started and the action's own latency.
IDLE_CACHE_LEAD_MS = 5 * 60_000
#: Where an action is not started any more: too close to the expiry for the
#: request to reach the server in time.
_TOO_LATE_MS = 30_000
#: How often the timer checks the wall clock. Short, so a host that slept
#: through an expiry notices it instead of waiting on a monotonic sleep.
_STEP_SECONDS = 30.0
#: The fraction of the auto-compact threshold when the catalog sets none.
DEFAULT_TIMED_COMPACT_FRACTION = 0.6
#: The custom-entry namespace a keepalive's usage is recorded under.
KEEPALIVE_NAMESPACE = "tau.cache_keepalive"


#: Environment variables the CLI sets for `--cache-keepalive` and
#: `--timed-compact`: print, RPC and the TUI each build their session.
CACHE_KEEPALIVE_ENV = "TAU_CACHE_KEEPALIVE"
TIMED_COMPACT_ENV = "TAU_TIMED_COMPACT"


def startup_switch(name: str) -> bool | None:
    """The on/off the environment variable `name` asks for; None when unset or unreadable."""
    try:
        return parse_switch(environ.get(name, ""))
    except ValueError:
        return None


def parse_switch(text: str) -> bool:
    """`on` or `off` (also `true`/`false`, `yes`/`no`, `1`/`0`)."""
    value = text.strip().lower()
    if value in {"1", "on", "true", "yes"}:
        return True
    if value in {"0", "off", "false", "no"}:
        return False
    raise ValueError(f"Expected on or off, not {text.strip()!r}")


def keepalive_count_for_rates(rates: Mapping[str, float] | None) -> int | None:
    """``floor(cacheWrite1h / cacheRead)``: keepalives that cost one rewrite.

    None when the rates do not have both prices.
    """
    if rates is None:
        return None
    read = rates.get("cacheRead")
    write = rates.get("cacheWrite1h")
    if read is None or write is None or read <= 0 or write <= 0:
        return None
    # The epsilon absorbs float division: 2 / 0.1 is 20, not 19.99.
    return math.floor(write / read + 1e-9)


@dataclass(frozen=True, slots=True)
class IdleCachePolicy:
    """What the session will do over an idle, as its settings resolve now.

    ``keepalive_count`` is 0 when keepalive is off or has no count;
    ``timed_compact_fraction`` is None when timed compaction is off.
    """

    keepalive_count: int = 0
    timed_compact_fraction: float | None = None

    @property
    def active(self) -> bool:
        return self.keepalive_count > 0 or self.timed_compact_fraction is not None


@dataclass(frozen=True, slots=True)
class IdleCacheAnchor:
    """The last request that wrote the cache, as the session's history has it.

    ``key`` identifies the conversation at that point; the timer acts only
    while the session's key is the same, so any new message, compaction,
    branch or model change stops it.
    """

    key: object
    touched_ms: int


IdleAction = Literal["keepalive", "compact"]


@dataclass(frozen=True, slots=True)
class IdleStep:
    """The next action and the wall-clock time it is due."""

    action: IdleAction
    due_ms: int
    expires_ms: int


def next_idle_step(
    policy: IdleCachePolicy, *, touched_ms: int, keepalives_done: int, compact_due: bool
) -> IdleStep | None:
    """The action to take before the entry touched at ``touched_ms`` expires.

    Keepalives come first, up to the count; at the expiry after the last,
    compaction when it is on and ``compact_due``; otherwise nothing.
    """
    expires_ms = touched_ms + CACHE_LIFETIME_MS
    due_ms = expires_ms - IDLE_CACHE_LEAD_MS
    if keepalives_done < policy.keepalive_count:
        return IdleStep("keepalive", due_ms, expires_ms)
    if policy.timed_compact_fraction is not None and compact_due:
        return IdleStep("compact", due_ms, expires_ms)
    return None


def describe_idle_plan(
    policy: IdleCachePolicy,
    *,
    touched_ms: int,
    keepalives_done: int,
    compact_due: bool,
    now_ms: int,
) -> str:
    """One line saying what the session will do while it waits."""
    left = max(0, policy.keepalive_count - keepalives_done)
    final_touch = touched_ms + left * (CACHE_LIFETIME_MS - IDLE_CACHE_LEAD_MS)
    warm_until = final_touch + CACHE_LIFETIME_MS
    if warm_until <= now_ms:
        return "Prompt cache: expired."
    parts = [f"Prompt cache: warm until {_clock(warm_until)}"]
    if policy.keepalive_count:
        parts.append(f" ({left} of {policy.keepalive_count} keepalives left)")
    if policy.timed_compact_fraction is not None and compact_due:
        parts.append(f"; compacts at {_clock(warm_until - IDLE_CACHE_LEAD_MS)}")
    elif policy.timed_compact_fraction is not None:
        parts.append("; then lapses (context below the timed-compaction size)")
    else:
        parts.append("; then lapses")
    return "".join(parts) + "."


def _clock(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).strftime("%H:%M")


class IdleCacheHost(Protocol):
    """What the timer needs from the session it serves."""

    def idle_cache_policy(self) -> IdleCachePolicy: ...

    def idle_cache_anchor(self) -> IdleCacheAnchor | None: ...

    def idle_compaction_due(self) -> bool: ...

    async def refresh_idle_cache(self, anchor: IdleCacheAnchor) -> Usage | None: ...

    async def compact_idle(self) -> bool: ...


def _wall_ms() -> int:
    return time.time_ns() // 1_000_000


class IdleCacheTimer:
    """Runs the actions of one session's idle, one task at a time.

    ``arm`` starts it when a run settles; ``disarm`` stops it, waiting for an
    action already sending. Keepalives done are kept across a re-arm while the
    conversation is the same, so a settings change does not restart the count.
    """

    def __init__(
        self,
        host: IdleCacheHost,
        *,
        now_ms: Callable[[], int] = _wall_ms,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        self._host = host
        self._now_ms = now_ms
        self._sleep = sleep
        self._task: asyncio.Task[None] | None = None
        self._key: object = None
        self._touched_ms = 0
        self._done = 0
        self._committing = False
        self._closed = False
        #: Set by `disarm`, cleared by `arm`: the timer was stopped on purpose
        #: since the last run settled, and `resume` leaves it so.
        self._stopped = False

    def arm(self) -> None:
        """Start (or restart) the timer from the session's current state.

        Called where a run ends, so it never raises: a failure only leaves the
        cache to lapse.
        """
        if self._task is not None and not self._task.done():
            if self._committing:
                return  # a compaction being written: it ends the idle anyway
            self._task.cancel()
        self._task = None
        self._stopped = False
        if self._closed:
            return
        try:
            anchor = self._host.idle_cache_anchor()
            if anchor is None or not self._host.idle_cache_policy().active:
                return
        except Exception:  # noqa: BLE001 - see the docstring
            _logger.exception("could not arm the idle prompt-cache timer")
            return
        if anchor.key is not self._key:
            self._key = anchor.key
            self._touched_ms = anchor.touched_ms
            self._done = 0
        self._task = asyncio.create_task(self._run(), name="tau-idle-cache")

    def resume(self) -> None:
        """Start the timer after a settings change, where nothing stopped it.

        A running timer reads the settings when its next action is due, so it
        is left alone, and so is one stopped since the last run settled (a
        thinking-level or model change, a compaction, a run starting).
        """
        if self._stopped or (self._task is not None and not self._task.done()):
            return
        self.arm()

    async def close(self) -> None:
        """Stop the timer for good: a run that ends after this does not arm it."""
        self._closed = True
        await self.disarm()

    async def disarm(self) -> None:
        """Stop the timer, and any keepalive it is sending.

        A compaction that has its summary and is writing it is let finish:
        stopped there, the session would be left half compacted.
        """
        self._stopped = True
        task = self._task
        if task is None or task.done() or task is asyncio.current_task():
            # From inside the task (its compaction going through a path that
            # disarms): the task ends on its own.
            return
        if not self._committing:
            task.cancel()
        # The task stays `_task` until it has ended, so a second disarm made
        # meanwhile waits for it too instead of going ahead of a commit.
        await asyncio.wait({task})
        if self._task is task:
            self._task = None

    async def wait_for_commit(self) -> None:
        """Wait for a compaction being written, without stopping anything else.

        For a write to the session that leaves the timer running: made during
        the commit it would share the compaction's parent entry.
        """
        task = self._task
        while (
            self._committing
            and task is not None
            and not task.done()
            and task is not asyncio.current_task()
        ):
            await asyncio.wait({task})

    def describe(self) -> str | None:
        """What the session will do over this idle, or None when nothing."""
        anchor = self._host.idle_cache_anchor()
        if anchor is None:
            return None
        policy = self._host.idle_cache_policy()
        running = anchor.key is self._key and self._task is not None and not self._task.done()
        return describe_idle_plan(
            policy,
            touched_ms=self._touched_ms if running else anchor.touched_ms,
            # A timer that is not running sends no more keepalives: none left.
            keepalives_done=self._done if running else policy.keepalive_count,
            compact_due=self._host.idle_compaction_due(),
            now_ms=self._now_ms(),
        )

    def _next_step(self) -> IdleStep | None:
        return next_idle_step(
            self._host.idle_cache_policy(),
            touched_ms=self._touched_ms,
            keepalives_done=self._done,
            compact_due=self._host.idle_compaction_due(),
        )

    def committing(self) -> None:
        """Mark the timer's compaction as past the point it can be cancelled.

        Only from the timer's own task; elsewhere it does nothing.
        """
        if self._task is not None and asyncio.current_task() is self._task:
            self._committing = True

    def committed(self) -> None:
        """The compaction is written: what the task does after it may be cancelled."""
        if self._task is not None and asyncio.current_task() is self._task:
            self._committing = False

    async def _run(self) -> None:
        try:
            while True:
                step = self._next_step()
                if step is None:
                    return
                while self._now_ms() < step.due_ms:
                    await self._sleep(min(_STEP_SECONDS, (step.due_ms - self._now_ms()) / 1000))
                # The settings may have changed while it slept: act on them as
                # they are now. The time due is the same, set by the last touch.
                step = self._next_step()
                if step is None:
                    return
                if self._now_ms() > step.expires_ms - _TOO_LATE_MS:
                    return  # slept through the expiry: the cache is gone
                anchor = self._host.idle_cache_anchor()
                if anchor is None or anchor.key is not self._key:
                    return
                if step.action == "compact":
                    await self._host.compact_idle()
                    # Done, or failed: either way, not to be tried again
                    # because a setting changed.
                    self._stopped = True
                    return
                sent_ms = self._now_ms()
                usage = await self._host.refresh_idle_cache(anchor)
                if usage is None or usage.cache_read == 0 or usage.cache_write > 0:
                    # Failed, or the request no longer matched the cached
                    # prefix (a setting changed since) and part of it was
                    # written: further keepalives would not save a rewrite.
                    # Nor would sending it again because a setting changed.
                    self._stopped = True
                    return
                self._touched_ms = sent_ms
                self._done += 1
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - an idle action must never break the session
            _logger.exception("idle prompt-cache action failed")
            self._stopped = True
        finally:
            self._committing = False
