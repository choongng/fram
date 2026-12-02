"""Keeping an idle session's prompt cache warm (`tau_coding.idle_cache`).

The rules are fixed: keepalives just before each 1-hour expiry, up to
`floor(cacheWrite1h / cacheRead)`, stopping on the first that fails or reads
nothing. The timer runs on an injected clock, so the tests step through hours
of idle without waiting.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from pi_event_helpers import assistant_done, assistant_start, text_delta
from tau_agent import AssistantMessage
from tau_agent.messages import Usage
from tau_agent.session import CustomEntry, JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.idle_cache import (
    CACHE_LIFETIME_MS,
    IDLE_CACHE_LEAD_MS,
    KEEPALIVE_NAMESPACE,
    IdleCacheAnchor,
    IdleCachePolicy,
    IdleCacheTimer,
    describe_idle_plan,
    keepalive_count_for_rates,
    next_idle_step,
)

HOUR = CACHE_LIFETIME_MS
LEAD = IDLE_CACHE_LEAD_MS


# The rules


def test_the_count_is_the_one_hour_write_over_the_read() -> None:
    assert keepalive_count_for_rates({"cacheRead": 0.5, "cacheWrite1h": 10.0}) == 20
    assert keepalive_count_for_rates({"cacheRead": 0.1, "cacheWrite1h": 2.0}) == 20
    assert keepalive_count_for_rates({"cacheRead": 0.3, "cacheWrite1h": 1.0}) == 3


@pytest.mark.parametrize(
    "rates",
    [None, {}, {"cacheRead": 0.5}, {"cacheWrite1h": 10.0}, {"cacheRead": 0, "cacheWrite1h": 1}],
)
def test_there_is_no_count_without_both_prices(rates: dict[str, float] | None) -> None:
    assert keepalive_count_for_rates(rates) is None


def test_keepalives_come_due_before_each_expiry_up_to_the_count() -> None:
    policy = IdleCachePolicy(keepalive_count=2)

    first = next_idle_step(policy, touched_ms=0, keepalives_done=0, compact_due=False)
    last = next_idle_step(policy, touched_ms=0, keepalives_done=2, compact_due=False)

    assert first is not None
    assert (first.action, first.due_ms, first.expires_ms) == ("keepalive", HOUR - LEAD, HOUR)
    assert last is None


def test_compaction_comes_after_the_keepalives_only_when_due() -> None:
    policy = IdleCachePolicy(keepalive_count=1, timed_compact_fraction=0.6)

    assert next_idle_step(policy, touched_ms=0, keepalives_done=1, compact_due=False) is None
    step = next_idle_step(policy, touched_ms=0, keepalives_done=1, compact_due=True)
    assert step is not None and step.action == "compact"


def test_the_plan_states_when_the_cache_lapses() -> None:
    policy = IdleCachePolicy(keepalive_count=20)

    line = describe_idle_plan(
        policy, touched_ms=0, keepalives_done=12, compact_due=False, now_ms=HOUR
    )

    assert "8 of 20 keepalives left" in line
    assert line.endswith("then lapses.")
    assert describe_idle_plan(
        IdleCachePolicy(), touched_ms=0, keepalives_done=0, compact_due=False, now_ms=2 * HOUR
    ) == ("Prompt cache: expired.")


# The timer


class _Clock:
    def __init__(self) -> None:
        self.now = 0

    def __call__(self) -> int:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(1, int(seconds * 1000))
        await asyncio.sleep(0)


class _Host:
    def __init__(self, clock: _Clock, *, count: int = 3) -> None:
        self.clock = clock
        self.policy = IdleCachePolicy(keepalive_count=count)
        self.anchor: IdleCacheAnchor | None = IdleCacheAnchor(key=object(), touched_ms=0)
        self.sent: list[int] = []
        self.replies: list[Usage | None] = []
        self.compacted = False

    def idle_cache_policy(self) -> IdleCachePolicy:
        return self.policy

    def idle_cache_anchor(self) -> IdleCacheAnchor | None:
        return self.anchor

    def idle_compaction_due(self) -> bool:
        return False

    async def refresh_idle_cache(self, anchor: IdleCacheAnchor) -> Usage | None:
        self.sent.append(self.clock.now)
        if self.replies:
            return self.replies.pop(0)
        return Usage(cache_read=1000)

    async def compact_idle(self) -> bool:
        self.compacted = True
        return True


async def _idle(timer: IdleCacheTimer) -> None:
    task = timer._task
    assert task is not None
    await asyncio.wait_for(task, timeout=5)


@pytest.mark.anyio
async def test_the_timer_sends_each_keepalive_before_the_entry_it_renews_expires() -> None:
    clock = _Clock()
    host = _Host(clock, count=3)
    timer = IdleCacheTimer(host, now_ms=clock, sleep=clock.sleep)

    timer.arm()
    await _idle(timer)

    step = HOUR - LEAD
    assert host.sent == [step, 2 * step, 3 * step]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "reply",
    [None, Usage(cache_read=0, cache_write=1000), Usage(cache_read=4000, cache_write=1000)],
    ids=["failed", "missed", "partly rewritten"],
)
async def test_a_keepalive_that_fails_or_reads_nothing_stops_them(reply: Usage | None) -> None:
    clock = _Clock()
    host = _Host(clock, count=3)
    host.replies = [reply]
    timer = IdleCacheTimer(host, now_ms=clock, sleep=clock.sleep)

    timer.arm()
    await _idle(timer)

    assert len(host.sent) == 1


@pytest.mark.anyio
async def test_a_host_that_slept_through_the_expiry_sends_nothing() -> None:
    clock = _Clock()
    host = _Host(clock)

    async def oversleep(seconds: float) -> None:
        clock.now += 2 * HOUR
        await asyncio.sleep(0)

    timer = IdleCacheTimer(host, now_ms=clock, sleep=oversleep)

    timer.arm()
    await _idle(timer)

    assert host.sent == []


@pytest.mark.anyio
async def test_a_changed_conversation_stops_the_timer() -> None:
    clock = _Clock()
    host = _Host(clock)
    timer = IdleCacheTimer(host, now_ms=clock, sleep=clock.sleep)

    timer.arm()
    host.anchor = IdleCacheAnchor(key=object(), touched_ms=0)
    await _idle(timer)

    assert host.sent == []


@pytest.mark.anyio
async def test_disarm_stops_a_waiting_timer() -> None:
    clock = _Clock()
    host = _Host(clock)
    timer = IdleCacheTimer(host, now_ms=clock, sleep=lambda _s: asyncio.sleep(3600))

    timer.arm()
    await asyncio.sleep(0)
    waiting = timer._task
    await timer.disarm()

    assert host.sent == []
    assert timer._task is None
    assert waiting is not None and waiting.cancelled()


@pytest.mark.anyio
async def test_a_rearm_on_the_same_conversation_keeps_the_count() -> None:
    clock = _Clock()
    host = _Host(clock, count=2)
    timer = IdleCacheTimer(host, now_ms=clock, sleep=clock.sleep)
    host.policy = IdleCachePolicy(keepalive_count=1)

    timer.arm()
    await _idle(timer)
    host.policy = IdleCachePolicy(keepalive_count=2)
    timer.arm()
    await _idle(timer)

    step = HOUR - LEAD
    assert host.sent == [step, 2 * step]


@pytest.mark.anyio
async def test_nothing_is_armed_when_the_policy_does_nothing() -> None:
    host = _Host(_Clock(), count=0)
    timer = IdleCacheTimer(host)

    timer.arm()

    assert timer._task is None


# The session


class _RefreshingProvider(FakeProvider):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.refreshes: list[dict[str, Any]] = []

    async def refresh_prompt_cache(self, **arguments: Any) -> Usage | None:
        self.refreshes.append(arguments)
        return Usage(input=3, cache_read=50_000, output=1, cache_ttl="1h")


def _reply(ttl: str | None = "1h") -> AssistantMessage:
    return AssistantMessage(
        content="hi",
        model="fake",
        provider="fake",
        usage=Usage(input=10, cache_read=50_000, cache_write=0, output=2, cache_ttl=ttl),
    )


async def _session(tmp_path: Path, reply: AssistantMessage, **config: Any) -> CodingSession:
    provider = _RefreshingProvider([[assistant_start(), text_delta("hi"), assistant_done(reply)]])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            **config,
        )
    )
    async for _event in session.prompt("hello"):
        pass
    return session


@pytest.mark.anyio
async def test_the_anchor_is_the_last_reply_written_to_the_hour_cache(tmp_path: Path) -> None:
    session = await _session(tmp_path, _reply())
    try:
        anchor = session.idle_cache_anchor()
        assert anchor is not None
        reply = session.messages[-1]
        assert isinstance(reply, AssistantMessage) and reply.timing is not None
        assert anchor.key is reply
        # Timed from when the request started: its entry was written then.
        assert anchor.touched_ms == reply.timestamp - reply.timing.total_duration_ms
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_reply_on_the_short_cache_has_no_anchor(tmp_path: Path) -> None:
    session = await _session(tmp_path, _reply(ttl="5m"))
    try:
        assert session.idle_cache_anchor() is None
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_keepalive_is_off_unless_enabled(tmp_path: Path) -> None:
    session = await _session(tmp_path, _reply())
    try:
        assert session.cache_keepalive_enabled is False
        assert session.idle_cache_policy() == IdleCachePolicy()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_the_count_comes_from_the_prices_of_the_last_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    monkeypatch.setattr(
        session, "_pricing_for_response", lambda *_a: {"cacheRead": 0.5, "cacheWrite1h": 10.0}
    )
    try:
        assert session.idle_cache_policy() == IdleCachePolicy(keepalive_count=20)
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_without_prices_keepalive_does_nothing(tmp_path: Path) -> None:
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    try:
        assert session.idle_cache_policy().active is False
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_keepalive_resends_the_last_request_and_records_its_usage(tmp_path: Path) -> None:
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    provider = session._harness.config.provider
    assert isinstance(provider, _RefreshingProvider)
    try:
        anchor = session.idle_cache_anchor()
        assert anchor is not None

        usage = await session.refresh_idle_cache(anchor)

        assert usage is not None and usage.cache_read == 50_000
        (sent,) = provider.refreshes
        _model, system, messages, tools = provider.calls[0]
        assert (sent["model"], sent["system"], sent["tools"]) == ("fake", system, tools)
        assert sent["messages"] == messages
        assert sent["cache_ttl"] == "1h"
        entries = [
            entry
            for entry in session._state.entries
            if isinstance(entry, CustomEntry) and entry.namespace == KEEPALIVE_NAMESPACE
        ]
        assert len(entries) == 1
        assert session.session_stats.cached_input_tokens == 100_000
        # The conversation is the same, so the timer keeps going.
        after = session.idle_cache_anchor()
        assert after is not None and after.key is anchor.key
        # A keepalive is not a request of the conversation.
        assert session.session_stats.latest_cached_input_tokens == 50_000
        assert session.session_stats.latest_prompt_tokens == 50_010
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_prompt_disarms_the_timer(tmp_path: Path) -> None:
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    session._idle_cache._sleep = lambda _s: asyncio.sleep(3600)
    session._idle_cache._task = asyncio.create_task(asyncio.sleep(3600))
    waiting = session._idle_cache._task
    try:
        async for _event in session.prompt("again"):
            pass
        assert waiting.cancelled()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_closed_timer_is_not_armed_again() -> None:
    host = _Host(_Clock())
    timer = IdleCacheTimer(host)

    await timer.close()
    timer.arm()

    assert timer._task is None


@pytest.mark.anyio
async def test_arm_never_raises() -> None:
    host = _Host(_Clock())

    def broken() -> IdleCachePolicy:
        raise RuntimeError("no prices")

    host.idle_cache_policy = broken  # type: ignore[method-assign]
    timer = IdleCacheTimer(host)

    timer.arm()

    assert timer._task is None


@pytest.mark.anyio
async def test_a_wrapped_provider_still_refreshes(tmp_path: Path) -> None:
    from tau_coding.request_gate import ConcurrencyLimitedProvider

    provider = _RefreshingProvider(
        [[assistant_start(), text_delta("hi"), assistant_done(_reply())]]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=ConcurrencyLimitedProvider(provider, provider_name="fake", limit=1),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )
    try:
        async for _event in session.prompt("hello"):
            pass
        anchor = session.idle_cache_anchor()
        assert anchor is not None
        assert await session.refresh_idle_cache(anchor) is not None
        assert len(provider.refreshes) == 1
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_prompt_that_never_runs_leaves_the_timer_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    waiting = asyncio.create_task(asyncio.sleep(3600))
    session._idle_cache._task = waiting

    async def handled(*_a: Any, **_k: Any) -> None:
        return None  # an input hook took the text

    monkeypatch.setattr(session, "_prepare_prompt_input", handled)
    try:
        async for _event in session.prompt("/handled"):
            pass
        assert not waiting.done()
    finally:
        await session.aclose()
    assert waiting.cancelled()


@pytest.mark.anyio
async def test_a_prompt_during_a_keepalive_cancels_it_and_records_nothing(
    tmp_path: Path,
) -> None:
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    provider = session._harness.config.provider
    assert isinstance(provider, _RefreshingProvider)
    started = asyncio.Event()

    async def slow(**arguments: Any) -> Usage | None:
        started.set()
        await asyncio.sleep(3600)
        return Usage(cache_read=1)

    provider.refresh_prompt_cache = slow  # type: ignore[method-assign]
    anchor = session.idle_cache_anchor()
    assert anchor is not None
    session._idle_cache._task = asyncio.create_task(session.refresh_idle_cache(anchor))  # type: ignore[arg-type]
    await started.wait()
    try:
        async for _event in session.prompt("again"):
            pass
        assert not any(
            isinstance(entry, CustomEntry) and entry.namespace == KEEPALIVE_NAMESPACE
            for entry in session._state.entries
        )
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_close_stops_the_timer_for_good(tmp_path: Path) -> None:
    session = await _session(tmp_path, _reply(), cache_keepalive=True)

    await session.aclose()
    session._idle_cache.arm()

    assert session._idle_cache._task is None
