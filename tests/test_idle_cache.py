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
from tau_agent.messages import Usage, UserMessage
from tau_agent.session import CustomEntry, JsonlSessionStorage, MessageEntry
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.events import CompactionEndEvent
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
from tau_coding.local_session_client import LocalSessionClient
from tau_coding.session_client import SessionEvent, TranscriptReplaced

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
        self.compacted_at: int | None = None
        self.due = False

    def idle_cache_policy(self) -> IdleCachePolicy:
        return self.policy

    def idle_cache_anchor(self) -> IdleCacheAnchor | None:
        return self.anchor

    def idle_compaction_due(self) -> bool:
        return self.due

    async def refresh_idle_cache(self, anchor: IdleCacheAnchor) -> Usage | None:
        self.sent.append(self.clock.now)
        if self.replies:
            return self.replies.pop(0)
        return Usage(cache_read=1000)

    async def compact_idle(self) -> bool:
        self.compacted_at = self.clock.now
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


# Timed compaction


@pytest.mark.anyio
async def test_compaction_comes_at_the_expiry_after_the_last_keepalive() -> None:
    clock = _Clock()
    host = _Host(clock, count=1)
    host.policy = IdleCachePolicy(keepalive_count=1, timed_compact_fraction=0.6)
    host.due = True
    timer = IdleCacheTimer(host, now_ms=clock, sleep=clock.sleep)

    timer.arm()
    await _idle(timer)

    assert host.sent == [HOUR - LEAD]
    assert host.compacted_at == (HOUR - LEAD) + HOUR - LEAD


async def _long_session(tmp_path: Path, *replies: AssistantMessage, **config: Any) -> CodingSession:
    """Three turns on record, the last written to the hour cache."""
    storage = JsonlSessionStorage(tmp_path / "s.jsonl")
    parent = None
    for n in range(3):
        reply = AssistantMessage(content=f"answer {n}", model="fake")
        if n == 2:
            # Usage the size of the text, which is what the estimate reads.
            reply = AssistantMessage(
                content="answer 2",
                model="fake",
                provider="fake",
                usage=Usage(input=10, cache_read=12_000, cache_ttl="1h"),
            )
        for message in (UserMessage(content=f"task {n} " + "context " * 2_000), reply):
            entry = MessageEntry(parent_id=parent, message=message)
            await storage.append(entry)
            parent = entry.id
    provider = _RefreshingProvider(
        [[assistant_start(model="fake"), assistant_done(message=reply)] for reply in replies]
    )
    return await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            tools=[],
            **config,
        )
    )


@pytest.mark.anyio
async def test_timed_compaction_is_off_unless_enabled(tmp_path: Path) -> None:
    off = await _long_session(tmp_path / "off")
    on = await _long_session(tmp_path / "on", timed_compaction=True)
    manual = await _long_session(
        tmp_path / "manual", timed_compaction=True, auto_compact_enabled=False
    )
    try:
        assert off.idle_cache_policy().timed_compact_fraction is None
        assert on.idle_cache_policy().timed_compact_fraction == 0.6
        # A form of auto-compaction: off with it.
        assert manual.idle_cache_policy().timed_compact_fraction is None
        assert not manual.idle_compaction_due()
    finally:
        for session in (off, on, manual):
            await session.aclose()


@pytest.mark.anyio
async def test_it_is_due_from_the_fraction_of_the_threshold(tmp_path: Path) -> None:
    session = await _long_session(tmp_path, timed_compaction=True)
    try:
        tokens = session.context_token_estimate
        session.set_auto_compact_token_threshold(int(tokens / 0.6) + 100)
        assert not session.idle_compaction_due()
        session.set_auto_compact_token_threshold(tokens + 1)
        assert session.idle_compaction_due()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_timed_compaction_compacts_and_tells_the_listeners(tmp_path: Path) -> None:
    summary = AssistantMessage(content="```captions\n#1-#2: Did task 0.\n```\n## Goal\nShip it")
    session = await _long_session(tmp_path, summary, timed_compaction=True)
    heard: list[int] = []

    async def listener() -> None:
        heard.append(len(session.messages))

    remove = session.add_idle_compaction_listener(listener)
    try:
        session.set_auto_compact_token_threshold(session.context_token_estimate + 1)
        before = len(session.messages)

        assert await session.compact_idle() is True

        assert len(session.messages) < before
        assert session.messages[0].text.startswith("Previous conversation summary:")
        assert heard == [len(session.messages)]
        remove()
        assert session._idle_compaction_listeners == []
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_small_context_is_not_compacted(tmp_path: Path) -> None:
    session = await _long_session(tmp_path, timed_compaction=True)
    try:
        session.set_auto_compact_token_threshold(session.context_token_estimate * 10)
        before = list(session.messages)

        assert await session.compact_idle() is False

        assert list(session.messages) == before
    finally:
        await session.aclose()


class _Received:
    def __init__(self) -> None:
        self.events: list[SessionEvent] = []

    async def put(self, item: SessionEvent) -> None:
        self.events.append(item)

    async def end(self, error: str | None = None) -> None:
        pass


@pytest.mark.anyio
async def test_a_local_client_sends_the_compacted_transcript(tmp_path: Path) -> None:
    summary = AssistantMessage(content="## Goal\nShip it")
    session = await _long_session(tmp_path, summary, timed_compaction=True)
    client = LocalSessionClient(session)
    received = _Received()
    await client.attach(received)
    session.set_auto_compact_token_threshold(session.context_token_estimate + 1)
    try:
        assert await session.compact_idle() is True

        [replaced] = [e for e in received.events if isinstance(e, TranscriptReplaced)]
        assert replaced.messages == tuple(session.messages)
    finally:
        await client.aclose()
    assert session._idle_compaction_listeners == []


def _timer_now_due(session: CodingSession) -> IdleCacheTimer:
    """A timer on `session` whose clock reads the moment its compaction is due."""
    anchor = session.idle_cache_anchor()
    assert anchor is not None
    now = anchor.touched_ms + HOUR - LEAD

    async def no_sleep(_seconds: float) -> None:
        await asyncio.sleep(0)

    timer = IdleCacheTimer(session, now_ms=lambda: now, sleep=no_sleep)
    session._idle_cache = timer
    return timer


def _record_events(session: CodingSession, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    events: list[object] = []
    emit = session._extension_runtime.emit_event

    async def recording(event: Any) -> Any:
        events.append(event)
        return await emit(event)

    monkeypatch.setattr(session._extension_runtime, "emit_event", recording)
    return events


@pytest.mark.anyio
async def test_a_prompt_during_the_summary_cancels_a_timed_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await _long_session(tmp_path, timed_compaction=True)
    session.set_auto_compact_token_threshold(session.context_token_estimate + 1)
    events = _record_events(session, monkeypatch)
    started = asyncio.Event()

    async def slow_summary(*_a: Any, **_k: Any) -> Any:
        started.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(session, "_generate_compaction_summary", slow_summary)
    timer = _timer_now_due(session)
    before = list(session.messages)
    try:
        timer.arm()
        await asyncio.wait_for(started.wait(), 5)

        await session._stop_background_requests()

        assert list(session.messages) == before
        end = events[-1]
        assert isinstance(end, CompactionEndEvent) and end.aborted
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_compaction_being_written_is_waited_for_by_every_disarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = AssistantMessage(content="## Goal\nShip it")
    session = await _long_session(tmp_path, summary, timed_compaction=True)
    session.set_auto_compact_token_threshold(session.context_token_estimate + 1)
    writing, release = asyncio.Event(), asyncio.Event()
    append = session._append_compaction

    async def slow_append(*args: Any, **kwargs: Any) -> Any:
        writing.set()
        await release.wait()
        return await append(*args, **kwargs)

    monkeypatch.setattr(session, "_append_compaction", slow_append)
    timer = _timer_now_due(session)
    try:
        timer.arm()
        await asyncio.wait_for(writing.wait(), 5)
        first = asyncio.create_task(timer.disarm())
        second = asyncio.create_task(timer.disarm())
        waiting_label = asyncio.create_task(session.append_custom_entry("test", {"n": 1}))
        timer.arm()  # a re-arm meanwhile does not cancel the commit
        await asyncio.sleep(0.01)
        assert not first.done() and not second.done() and not waiting_label.done()

        release.set()
        await asyncio.wait_for(asyncio.gather(first, second, waiting_label), 5)

        assert session.messages[0].text.startswith("Previous conversation summary:")
        # Written after the compaction, so it is on the compacted branch.
        assert session._state.entries[-1].type == "custom"
    finally:
        await session.aclose()


# Switches


@pytest.mark.anyio
async def test_the_command_line_switches_apply_when_the_session_sets_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAU_CACHE_KEEPALIVE", "on")
    monkeypatch.setenv("TAU_TIMED_COMPACT", "on")
    session = await _session(tmp_path, _reply())
    try:
        assert session.cache_keepalive_enabled
        assert session.timed_compaction_enabled
        session.set_cache_keepalive(False)
        session.set_timed_compaction(False)
        assert not session.cache_keepalive_enabled
        assert not session.timed_compaction_enabled
    finally:
        await session.aclose()


@pytest.mark.parametrize(
    ("session_value", "env", "catalog", "expected"),
    [
        (None, None, True, True),  # the catalog, where nothing else says
        (None, "off", True, False),  # the command line beats the catalog
        (None, "maybe", True, True),  # an unreadable value is not a setting
        (True, "off", False, True),  # the session beats the command line
        (False, "on", True, False),
        (None, None, None, False),  # built in: off
    ],
)
@pytest.mark.anyio
async def test_each_switch_resolves_session_then_command_line_then_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    session_value: bool | None,
    env: str | None,
    catalog: bool | None,
    expected: bool,
) -> None:
    from tau_coding.provider_catalog import IdleCacheSettings

    for name in ("TAU_CACHE_KEEPALIVE", "TAU_TIMED_COMPACT"):
        if env is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, env)
    settings = (
        None if catalog is None else IdleCacheSettings(keepalive=catalog, timed_compact=catalog)
    )
    monkeypatch.setattr(CodingSession, "_idle_cache_settings", lambda _self: settings)
    session = await _session(
        tmp_path, _reply(), cache_keepalive=session_value, timed_compaction=session_value
    )
    try:
        assert session.cache_keepalive_enabled is expected
        assert session.timed_compaction_enabled is expected
    finally:
        await session.aclose()


def _priced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        CodingSession,
        "_pricing_for_response",
        lambda *_a, **_k: {"cacheRead": 0.3, "cacheWrite1h": 6.0},
    )


@pytest.mark.anyio
async def test_turning_keepalive_on_while_idle_starts_the_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _priced(monkeypatch)
    session = await _session(tmp_path, _reply())
    try:
        assert session._idle_cache._task is None
        session.set_cache_keepalive(True)
        task = session._idle_cache._task
        assert task is not None
        # Set again, or another switch changed: the waiting timer is left be.
        session.set_cache_keepalive(True)
        session.set_timed_compaction(False)
        assert session._idle_cache._task is task
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_timer_stopped_on_purpose_stays_stopped_when_a_switch_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _priced(monkeypatch)
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    try:
        assert session._idle_cache._task is not None
        # A thinking-level change stops the timer: the next request differs.
        await session.set_thinking_level("high")
        session.set_timed_compaction(True)
        session.set_auto_compaction_enabled(True)
        task = session._idle_cache._task
        assert task is None or task.done()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_switch_turned_on_during_a_run_waits_for_the_run_to_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _priced(monkeypatch)
    provider = _RefreshingProvider(
        [[assistant_start(), text_delta("hi"), assistant_done(_reply())]] * 2
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )
    try:
        armed_during_run: list[bool] = []
        async for _event in session.prompt("hello"):
            if not armed_during_run:
                session.set_cache_keepalive(True)
                task = session._idle_cache._task
                armed_during_run.append(task is not None and not task.done())
        assert armed_during_run == [False]
        assert session._idle_cache._task is not None
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_a_waiting_timer_acts_on_the_switches_as_they_are_when_it_is_due() -> None:
    clock = _Clock()
    host = _Host(clock, count=3)
    timer = IdleCacheTimer(host, now_ms=clock, sleep=clock.sleep)

    timer.arm()
    await asyncio.sleep(0)
    host.policy = IdleCachePolicy()  # keepalive turned off while it waits
    await _idle(timer)

    assert host.sent == []


@pytest.mark.anyio
async def test_a_keepalive_that_failed_is_not_sent_again_when_a_switch_changes() -> None:
    clock = _Clock()
    host = _Host(clock, count=3)
    host.replies = [None]
    timer = IdleCacheTimer(host, now_ms=clock, sleep=clock.sleep)

    timer.arm()
    await _idle(timer)
    timer.resume()

    assert len(host.sent) == 1
    assert timer._task is None or timer._task.done()


@pytest.mark.anyio
async def test_an_unchanged_thinking_level_leaves_the_timer_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _priced(monkeypatch)
    session = await _session(tmp_path, _reply(), cache_keepalive=True)
    try:
        task = session._idle_cache._task
        assert task is not None
        await session.set_thinking_level(session.thinking_level)
        assert session._idle_cache._task is task and not task.done()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_the_plan_says_why_nothing_happens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await _session(tmp_path, _reply(ttl="5m"), cache_keepalive=True)
    try:
        assert "no 1-hour cache entry" in (session.describe_idle_cache() or "")
    finally:
        await session.aclose()
    unpriced = await _session(tmp_path / "unpriced", _reply(), cache_keepalive=True)
    try:
        assert "No keepalives" in (unpriced.describe_idle_cache() or "")
    finally:
        await unpriced.aclose()


@pytest.mark.anyio
async def test_rpc_sets_the_switches(tmp_path: Path) -> None:
    from test_runtime_autocompact import _rpc

    session = await _session(tmp_path, _reply())
    try:
        keepalive, timed, state = await _rpc(
            session,
            {"id": "k", "type": "set_cache_keepalive", "enabled": True},
            {"id": "t", "type": "set_timed_compaction", "enabled": True},
            {"id": "state", "type": "get_state"},
        )
        assert keepalive["data"] == {"cacheKeepaliveEnabled": True}
        assert timed["data"] == {"timedCompactionEnabled": True}
        assert state["data"]["cacheKeepaliveEnabled"] is True  # type: ignore[index]
        assert state["data"]["timedCompactionEnabled"] is True  # type: ignore[index]
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_the_wire_carries_the_switches(tmp_path: Path) -> None:
    from tau_coding.local_session_client import LocalSessionClient
    from tau_coding.session_state import SessionState
    from test_session_client import _Collector
    from test_session_wire import served
    from wire_support import eventually

    session = await _session(tmp_path, _reply())
    try:
        async with served(LocalSessionClient(session)) as remote:
            changes: _Collector[object] = _Collector()
            state = SessionState(await remote.attach(changes))
            await remote.set_cache_keepalive(True)
            await remote.set_timed_compaction(True)
            await eventually(lambda: len(changes.items) >= 2)
            for change in changes.items:
                state.apply(change)  # type: ignore[arg-type]

            assert session.cache_keepalive_enabled and session.timed_compaction_enabled
            assert state.cache_keepalive_enabled and state.timed_compaction_enabled
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_clearing_a_setting_returns_it_to_the_value_the_session_started_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tau_coding.reasoning_guard import ReasoningGuardSetting

    monkeypatch.setenv("TAU_CACHE_KEEPALIVE", "on")
    monkeypatch.delenv("TAU_REASONING_GUARD", raising=False)
    session = await _session(tmp_path, _reply(), auto_compact_token_threshold=50_000)
    try:
        assert session.changed_settings == ()
        session.set_cache_keepalive(False)
        session.set_timed_compaction(True)
        session.set_auto_compaction_enabled(False)
        session.set_reasoning_guard(ReasoningGuardSetting(enabled=False))
        assert session.changed_settings == (
            "auto-compact",
            "timed-compaction",
            "keepalive",
            "reasoning-guard",
        )

        for setting in session.changed_settings:
            session.clear_setting(setting)
        assert session.changed_settings == ()
        # The environment's keepalive, the launch threshold, the built-in rest.
        assert session.cache_keepalive_enabled
        assert not session.timed_compaction_enabled
        assert session.auto_compaction_enabled
        assert session.auto_compact_token_threshold == 50_000
        assert session.reasoning_guard == ReasoningGuardSetting()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_the_wire_clears_a_setting(tmp_path: Path) -> None:
    from tau_coding.local_session_client import LocalSessionClient
    from tau_coding.session_state import SessionState
    from test_session_client import _Collector
    from test_session_wire import served
    from wire_support import eventually

    session = await _session(tmp_path, _reply())
    try:
        async with served(LocalSessionClient(session)) as remote:
            changes: _Collector[object] = _Collector()
            state = SessionState(await remote.attach(changes))
            await remote.set_cache_keepalive(True)
            await eventually(lambda: len(changes.items) >= 1)
            for change in changes.items:
                state.apply(change)  # type: ignore[arg-type]
            assert state.changed_settings == ("keepalive",)

            await remote.clear_setting("keepalive")
            await eventually(lambda: len(changes.items) >= 2)
            state.apply(changes.items[-1])  # type: ignore[arg-type]
            assert state.changed_settings == ()
            assert not state.cache_keepalive_enabled
            assert state.default_thinking_level == session.default_thinking_level
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_shared_instances_pass_their_cache_switches_to_the_sessions_they_open(
    tmp_path: Path,
) -> None:
    from tau_agent.session import JsonlSessionStorage
    from tau_coding.adapters.instances import CodingInstances

    instances = CodingInstances(
        FakeProvider([]), "fake", cache_keepalive=True, timed_compaction=False
    )
    session = await instances.open_session(
        session_id="desk",
        system=None,
        tools=(),
        storage=JsonlSessionStorage(tmp_path / "desk.jsonl"),
        max_turns=None,
    )
    try:
        assert session.cache_keepalive_enabled
        assert not session.timed_compaction_enabled
    finally:
        await session.aclose()


def _written(write: int, write_1h: int | None) -> AssistantMessage:
    return AssistantMessage(
        content="hi",
        model="fake",
        provider="fake",
        usage=Usage(
            input=10,
            cache_read=50_000,
            cache_write=write,
            cache_write_1h=write_1h,
            output=2,
            cache_ttl="1h",
        ),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(("write_1h", "anchored"), [(1_000, True), (0, False), (None, True)])
async def test_the_hour_entry_is_the_one_the_server_reported_writing(
    tmp_path: Path, write_1h: int | None, anchored: bool
) -> None:
    # Asked for an hour, the server may write five minutes; with no report,
    # the request's TTL is all there is to go by.
    session = await _session(tmp_path, _written(1_000, write_1h))
    try:
        assert (session.idle_cache_anchor() is not None) is anchored
    finally:
        await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(("write_1h", "anchored"), [(1_000, True), (0, False)])
async def test_a_read_keeps_the_lifetime_of_the_last_write(
    tmp_path: Path, write_1h: int, anchored: bool
) -> None:
    provider = _RefreshingProvider(
        [
            [assistant_start(), text_delta("hi"), assistant_done(reply)]
            for reply in (_written(1_000, write_1h), _written(0, None))
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )
    try:
        for text in ("hello", "again"):
            async for _event in session.prompt(text):
                pass
        assert (session.idle_cache_anchor() is not None) is anchored
    finally:
        await session.aclose()
