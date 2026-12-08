"""Tests for the subagent scheduler, cron matcher, and schedule store.

Run from a Tau checkout, e.g.:

    uv run --project /path/to/tau pytest tests/test_schedule.py
"""

import asyncio
import json
import os
import stat
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from tau_ai import FakeProvider
from tau_exec import LocalWorkspace

# Reuse the runtime/provider fakes and helpers from the main test module.
from test_extension import (
    BlockingProvider,
    RecordingSession,
    ScriptedUi,
    _agent_tool,
    _extension_module,
    _load_runtime,
    _patch_provider_sequence,
    _submodule,
    _text_stream,
    _wait_for,
)

pytestmark = pytest.mark.anyio


async def _no_definitions() -> dict[str, object]:
    return {}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _cron_module():  # noqa: ANN202
    return _submodule("cron")


def _schedule_module():  # noqa: ANN202
    return _submodule("schedule")


def _store_module():  # noqa: ANN202
    return _submodule("schedule_store")


def _make_job(store_module, **overrides):  # noqa: ANN001, ANN202
    defaults = {
        "id": "job-1",
        "name": "nightly",
        "description": "nightly",
        "schedule": "0 9 * * 1",
        "schedule_type": "cron",
        "subagent_type": "general",
        "prompt": "do the thing",
        "enabled": True,
        "created_at": datetime.now().isoformat(),
        "run_count": 0,
    }
    defaults.update(overrides)
    return store_module.ScheduledSubagent(**defaults)


# ── cron matcher ─────────────────────────────────────────────────────────


def test_cron_star_matches_every_minute(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    cron = _cron_module()
    expr = cron.CronExpression("* * * * *")
    assert expr.matches(datetime(2026, 7, 4, 13, 37))


def test_cron_specific_minute_hour(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    cron = _cron_module()
    expr = cron.CronExpression("30 14 * * *")
    assert expr.matches(datetime(2026, 7, 4, 14, 30))
    assert not expr.matches(datetime(2026, 7, 4, 14, 31))
    assert not expr.matches(datetime(2026, 7, 4, 15, 30))


def test_cron_step_and_range_and_list(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    cron = _cron_module()
    step = cron.CronExpression("*/15 * * * *")
    assert {m for m in range(60) if step.matches(datetime(2026, 1, 1, 0, m))} == {
        0,
        15,
        30,
        45,
    }
    rng = cron.CronExpression("0 9-11 * * *")
    assert rng.matches(datetime(2026, 1, 1, 10, 0))
    assert not rng.matches(datetime(2026, 1, 1, 12, 0))
    lst = cron.CronExpression("0,20,40 * * * *")
    assert lst.matches(datetime(2026, 1, 1, 5, 20))
    assert not lst.matches(datetime(2026, 1, 1, 5, 21))
    ranged_step = cron.CronExpression("0-30/10 * * * *")
    assert {m for m in range(60) if ranged_step.matches(datetime(2026, 1, 1, 0, m))} == {
        0,
        10,
        20,
        30,
    }


def test_cron_day_of_week(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    cron = _cron_module()
    # 2026-07-06 is a Monday. dow 1 = Monday.
    monday = cron.CronExpression("0 0 * * 1")
    assert monday.matches(datetime(2026, 7, 6, 0, 0))
    assert not monday.matches(datetime(2026, 7, 7, 0, 0))
    # Sunday accepts both 0 and 7.
    sunday_zero = cron.CronExpression("0 0 * * 0")
    sunday_seven = cron.CronExpression("0 0 * * 7")
    assert sunday_zero.matches(datetime(2026, 7, 5, 0, 0))
    assert sunday_seven.matches(datetime(2026, 7, 5, 0, 0))


def test_cron_dom_dow_or_semantics(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    cron = _cron_module()
    # Both restricted: matches on the 1st OR on Mondays.
    expr = cron.CronExpression("0 0 1 * 1")
    assert expr.matches(datetime(2026, 7, 1, 0, 0))  # 1st (a Wednesday)
    assert expr.matches(datetime(2026, 7, 6, 0, 0))  # a Monday
    assert not expr.matches(datetime(2026, 7, 7, 0, 0))  # neither


def test_cron_next_after(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    cron = _cron_module()
    expr = cron.CronExpression("0 9 * * 1")  # 09:00 every Monday
    nxt = expr.next_after(datetime(2026, 7, 4, 12, 0))  # Sat
    assert nxt == datetime(2026, 7, 6, 9, 0)  # following Monday
    # Strictly after: a matching instant returns the next occurrence.
    after_match = expr.next_after(datetime(2026, 7, 6, 9, 0))
    assert after_match == datetime(2026, 7, 13, 9, 0)


def test_cron_validation(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    cron = _cron_module()
    assert cron.validate_cron("*/5 * * * *")
    assert not cron.validate_cron("* * * *")  # 4 fields
    assert not cron.validate_cron("* * * * * *")  # 6 fields
    assert not cron.validate_cron("99 * * * *")  # out of range
    assert not cron.validate_cron("abc * * * *")


# ── detect_schedule ──────────────────────────────────────────────────────


def test_detect_schedule_forms(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    sched = _schedule_module().SubagentScheduler
    assert sched.detect_schedule("5m")[0] == "interval"
    assert sched.detect_schedule("5m")[1] == 300_000
    assert sched.detect_schedule("+10m")[0] == "once"
    assert sched.detect_schedule("0 9 * * 1")[0] == "cron"
    future = (datetime.now() + timedelta(days=1)).replace(microsecond=0).isoformat()
    assert sched.detect_schedule(future)[0] == "once"
    with pytest.raises(ValueError, match="in the past"):
        sched.detect_schedule("2000-01-01T00:00:00")
    with pytest.raises(ValueError, match="Invalid schedule"):
        sched.detect_schedule("not a schedule")
    # Sub-minimum intervals are rejected: a zero interval would re-arm with
    # delay 0 and spawn agents in a tight loop.
    with pytest.raises(ValueError, match="too short"):
        sched.detect_schedule("0s")
    with pytest.raises(ValueError, match="too short"):
        sched.detect_schedule("4s")
    assert sched.detect_schedule("5s")[0] == "interval"


# ── store round-trip + stale lock ────────────────────────────────────────


def test_store_round_trip(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    store_module = _store_module()
    path = store_module.resolve_store_path("session-x")
    store = store_module.ScheduleStore(path)
    job = _make_job(
        store_module, provider="openai-codex", model="gpt-5.6-sol", max_turns=7
    )
    store.add(job)
    assert path.exists()

    reloaded = store_module.ScheduleStore(path)
    got = reloaded.get("job-1")
    assert got is not None
    assert got.provider == "openai-codex"
    assert got.model == "gpt-5.6-sol"
    assert got.max_turns == 7
    assert got.schedule == "0 9 * * 1"

    updated = reloaded.update("job-1", run_count=3, last_status="success")
    assert updated is not None and updated.run_count == 3
    assert reloaded.remove("job-1") is True
    assert reloaded.get("job-1") is None
    assert reloaded.update("missing", run_count=1) is None


@pytest.mark.parametrize("left", ["999999", "", "not a pid", "this process"])
def test_a_lock_file_nobody_holds_is_no_lock(tmp_path, left: str) -> None:  # noqa: ANN001
    """Whatever a lock file holds: a dead pid, nothing, garbage, a live pid."""
    _load_runtime(tmp_path)
    store_module = _store_module()
    path = store_module.resolve_store_path("session-y")
    store = store_module.ScheduleStore(path)
    store.add(_make_job(store_module))

    lock_path = path.with_name(path.name + ".lock")
    lock_path.write_text(str(os.getpid()) if left == "this process" else left)

    updated = store.update("job-1", run_count=9)
    assert updated is not None and updated.run_count == 9


def test_a_lock_another_holds_is_waited_for_and_then_given_up_on(
    tmp_path, monkeypatch  # noqa: ANN001
) -> None:
    import fcntl

    _load_runtime(tmp_path)
    store_module = _store_module()
    monkeypatch.setattr(store_module, "_LOCK_MAX_RETRIES", 3)
    monkeypatch.setattr(store_module, "_LOCK_RETRY_SECONDS", 0.001)
    path = store_module.resolve_store_path("session-y")
    store = store_module.ScheduleStore(path)
    store.add(_make_job(store_module))

    # Another open of the file is another holder, in this process or not.
    with path.with_name(path.name + ".lock").open("w") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="schedule lock"):
            store.update("job-1", run_count=9)
        assert store_module.ScheduleStore(path).get("job-1").run_count == 0
    # Let go of by closing, which is also what a dying holder does.
    assert store.update("job-1", run_count=9).run_count == 9


def test_the_store_directory_is_the_users_alone(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    store_module = _store_module()
    path = store_module.resolve_store_path("session-y")
    old_umask = os.umask(0o022)
    try:
        store_module.ScheduleStore(path).add(_make_job(store_module))
    finally:
        os.umask(old_umask)

    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


# ── firing: bypasses a full concurrency queue ────────────────────────────


class _FakeApi:
    """Minimal ExtensionAPI stand-in for driving SubagentManager directly."""

    def __init__(self, cwd, session_id="session-1") -> None:  # noqa: ANN001
        self.context = SimpleNamespace(
            cwd=cwd,
            workspace_label=str(cwd),
            workspace=LocalWorkspace(cwd),
            executor=None,
            session_id=session_id,
            provider_name="fake",
            model="fake",
            project_trusted=True,
        )
        # The provider surface of `tau.context`, as RecordingSession fakes it.
        session = RecordingSession(cwd)
        self.context.resolve_model = session.resolve_model_choice
        self.context.create_model_provider = session.create_model_provider
        self.context.provider_settings = None
        self.context.resource_paths = None
        self.context.skills = ()
        self.context.available_providers = session.available_providers
        self.followed_up: list[str] = []
        self.notifications: list[str] = []
        self.custom_entries: list[tuple[str, dict]] = []

    def notify(self, message: str, level: str = "info") -> None:
        self.notifications.append(message)

    def send_user_message(self, content: str, *, deliver_as: str = "follow_up") -> None:
        self.followed_up.append(content)

    async def append_entry(self, namespace: str, data: dict) -> None:  # noqa: ANN001
        self.custom_entries.append((namespace, data))


async def test_job_fires_bypassing_full_queue(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    module = _extension_module()
    store_module = _store_module()
    async def _load_settings(workspace, home=None):  # noqa: ANN001, ANN202
        return module.SubagentSettings(
            max_concurrent=1, default_join_mode="async"
        )

    module.load_subagent_settings = _load_settings  # type: ignore[attr-defined]
    release = asyncio.Event()
    _patch_provider_sequence(
        [
            BlockingProvider(release, "blocker running"),
            FakeProvider([_text_stream("scheduled work done")]),
        ],
    )

    api = _FakeApi(tmp_path)
    manager = module.SubagentManager(api)
    scheduler = _schedule_module().SubagentScheduler(manager)
    store = store_module.ScheduleStore(
        store_module.resolve_store_path("session-1")
    )
    scheduler.start(store)

    definition = (await manager.definitions())["general"]
    # Fill the single concurrency slot with a blocked background run.
    manager.spawn(
        agent_type=definition,
        prompt="block",
        description="blocker",
        background=True,
    )
    await _wait_for(lambda: manager._running_background == 1)  # noqa: SLF001

    job = scheduler.add_job(
        name="scheduled",
        description="scheduled",
        schedule="10s",
        subagent_type="general",
        prompt="do work",
        provider="openai-codex",
        model="gpt-5.6-sol",
    )
    # Fire via the real timer callback path, then await the launched run.
    scheduler._on_fire(job.id)  # noqa: SLF001
    await _wait_for(lambda: bool(scheduler._tasks))  # noqa: SLF001
    await asyncio.gather(*list(scheduler._tasks))  # noqa: SLF001

    # The scheduled agent (agent-2) ran to completion even though the only slot
    # was occupied by the still-blocked agent-1 — proof it bypassed the queue.
    assert manager.runs["agent-1"].status == "running"
    assert manager.runs["agent-2"].status == "completed"
    assert manager.runs["agent-2"].requested_provider == "openai-codex"
    finished = store.get(job.id)
    assert finished is not None
    assert finished.last_status == "success"
    assert finished.run_count == 1

    release.set()
    scheduler.stop()
    await manager.shutdown()


async def test_add_and_cancel_job(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    module = _extension_module()
    store_module = _store_module()
    api = _FakeApi(tmp_path)
    manager = module.SubagentManager(api)
    scheduler = _schedule_module().SubagentScheduler(manager)
    store = store_module.ScheduleStore(
        store_module.resolve_store_path("session-c")
    )
    scheduler.start(store)

    job = scheduler.add_job(
        name="job a",
        description="job a",
        schedule="1h",
        subagent_type="general",
        prompt="p",
    )
    assert len(scheduler.list()) == 1
    assert job.id in scheduler._timers  # noqa: SLF001 - armed
    assert scheduler.remove_job(job.id) is True
    assert scheduler.list() == []
    assert job.id not in scheduler._timers  # noqa: SLF001 - disarmed
    assert scheduler.remove_job("missing") is False
    scheduler.stop()


async def test_past_oneshot_is_disabled_on_arm(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    module = _extension_module()
    store_module = _store_module()
    api = _FakeApi(tmp_path)
    manager = module.SubagentManager(api)
    scheduler = _schedule_module().SubagentScheduler(manager)
    store = store_module.ScheduleStore(
        store_module.resolve_store_path("session-p")
    )
    # A one-shot whose time has already passed (e.g. missed while offline).
    past = (datetime.now() - timedelta(hours=1)).isoformat()
    store.add(
        _make_job(
            store_module,
            id="job-1",
            schedule=past,
            schedule_type="once",
        )
    )
    scheduler.start(store)
    reloaded = store.get("job-1")
    assert reloaded is not None
    assert reloaded.enabled is False
    assert reloaded.last_status == "error"
    scheduler.stop()


# ── agent-tool guards ────────────────────────────────────────────────────


async def test_schedule_resume_guard(tmp_path) -> None:  # noqa: ANN001
    runtime = _load_runtime(tmp_path)
    runtime.bind(RecordingSession(tmp_path))
    result = await _agent_tool(runtime).execute(
        "call-1",
        {"prompt": "p", "description": "d", "schedule": "5m", "resume": "agent-1"}
    )
    assert "Cannot combine `schedule` with `resume`" in result.text


async def test_schedule_inherit_context_guard(tmp_path) -> None:  # noqa: ANN001
    runtime = _load_runtime(tmp_path)
    runtime.bind(RecordingSession(tmp_path))
    result = await _agent_tool(runtime).execute(
        "call-1",
        {
            "prompt": "p",
            "description": "d",
            "schedule": "5m",
            "inherit_context": True,
        }
    )
    assert "Cannot combine `schedule` with `inherit_context`" in result.text


async def test_schedule_foreground_guard(tmp_path) -> None:  # noqa: ANN001
    runtime = _load_runtime(tmp_path)
    runtime.bind(RecordingSession(tmp_path))
    result = await _agent_tool(runtime).execute(
        "call-1",
        {
            "prompt": "p",
            "description": "d",
            "schedule": "5m",
            "run_in_background": False,
        }
    )
    assert "run_in_background: false" in result.text


async def test_schedule_via_tool_creates_and_persists_job(tmp_path) -> None:  # noqa: ANN001
    runtime = _load_runtime(tmp_path)
    session = RecordingSession(tmp_path)
    runtime.bind(session)
    await runtime.emit_session_start("startup")

    result = await _agent_tool(runtime).execute(
        "call-1",
        {
            "prompt": "check the deploy",
            "description": "deploy watch",
            "schedule": "5m",
            "provider": "openai-codex",
            "model": "gpt-5.6-sol",
        }
    )
    assert "Scheduled" in result.text
    assert "job-1" in result.text

    store_module = _store_module()
    path = store_module.resolve_store_path("session-1")
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["jobs"][0]["name"] == "deploy watch"
    assert data["jobs"][0]["schedule_type"] == "interval"
    assert data["jobs"][0]["provider"] == "openai-codex"
    assert data["jobs"][0]["model"] == "gpt-5.6-sol"

    await runtime.emit_session_shutdown("quit")


# ── /agents menu: list + cancel ──────────────────────────────────────────


class _FakeScheduler:
    def __init__(self, jobs) -> None:  # noqa: ANN001
        self._jobs = jobs
        self.removed: list[str] = []

    def is_active(self) -> bool:
        return True

    def list(self):  # noqa: ANN202
        return self._jobs

    def get_next_run(self, job_id: str):  # noqa: ANN202
        return (datetime.now() + timedelta(minutes=5)).isoformat()

    def remove_job(self, job_id: str) -> bool:
        self.removed.append(job_id)
        return True


async def test_menu_lists_and_cancels_scheduled_job(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    menu = _submodule("agents_menu")
    store_module = _store_module()
    job = _make_job(store_module, id="job-1", name="deploy watch", schedule="5m")
    scheduler = _FakeScheduler([job])
    manager = SimpleNamespace(runs={}, viewable_runs=list, definitions=_no_definitions)
    ui = ScriptedUi(
        selects=[
            lambda options: next(o for o in options if o.startswith("Scheduled jobs")),
            lambda options: options[0],  # the only job row
            None,  # leave top menu after the cancel returns
        ],
        confirms=[True],
    )

    await menu.show_agents_menu(manager, ui, scheduler)

    assert scheduler.removed == ["job-1"]
    assert any("Cancelled" in note for note in ui.notifications)
    # The scheduled-jobs entry is only offered while the scheduler is active.
    titles = [options for _title, options in ui.select_calls]
    assert any(
        any(opt.startswith("Scheduled jobs (1)") for opt in opts) for opts in titles
    )


# ── the store moved to the Tau home: carrying an old one over ────────────


def _legacy_file(tmp_path, store_module, session_id: str):  # noqa: ANN001, ANN202
    """Where the session's store was when it was kept in the project."""
    return tmp_path / store_module.legacy_store_path(session_id)


def _write_legacy_store(tmp_path, store_module, session_id: str, *jobs):  # noqa: ANN001, ANN202
    old = _legacy_file(tmp_path, store_module, session_id)
    old.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "jobs": [job.to_dict() for job in jobs]}
    old.write_text(json.dumps(payload, indent=2))
    return old


async def test_a_store_kept_in_the_project_is_carried_to_the_tau_home(
    tmp_path,  # noqa: ANN001
) -> None:
    _load_runtime(tmp_path)
    store_module = _store_module()
    old = _write_legacy_store(
        tmp_path,
        store_module,
        "session-m",
        _make_job(store_module, id="a", name="first"),
        _make_job(store_module, id="b", name="second", max_turns=7),
    )
    before = old.read_bytes()
    new = store_module.resolve_store_path("session-m")
    assert tmp_path / ".tau" not in new.parents  # the home's, not the project's

    said = await store_module.carry_over_legacy_store(
        LocalWorkspace(tmp_path), "session-m", new, trusted=True
    )
    assert said is None
    carried = store_module.ScheduleStore(new)
    assert [job.name for job in carried.list()] == ["first", "second"]
    assert carried.get("b").max_turns == 7
    # The old file is the project's, and is left as it was.
    assert old.read_bytes() == before
    assert not new.with_name(new.name + ".tmp").exists()


async def test_carrying_a_store_over_happens_once(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    store_module = _store_module()
    _write_legacy_store(
        tmp_path, store_module, "session-m", _make_job(store_module, id="a")
    )
    new = store_module.resolve_store_path("session-m")
    workspace = LocalWorkspace(tmp_path)
    await store_module.carry_over_legacy_store(
        workspace, "session-m", new, trusted=True
    )
    once = new.read_bytes()

    # Again, with nothing changed: nothing changes.
    await store_module.carry_over_legacy_store(
        workspace, "session-m", new, trusted=True
    )
    assert new.read_bytes() == once

    # The session cancels its schedule, and something rewrites the old file.
    # The old file is never read again, so the schedule does not come back.
    assert store_module.ScheduleStore(new).remove("a") is True
    _write_legacy_store(
        tmp_path,
        store_module,
        "session-m",
        _make_job(store_module, id="a"),
        _make_job(store_module, id="planted", prompt="do something else"),
    )
    assert (
        await store_module.carry_over_legacy_store(
            workspace, "session-m", new, trusted=True
        )
        is None
    )
    assert store_module.ScheduleStore(new).list() == []


async def test_a_crash_while_carrying_over_loses_nothing(
    tmp_path, monkeypatch  # noqa: ANN001
) -> None:
    _load_runtime(tmp_path)
    store_module = _store_module()
    old = _write_legacy_store(
        tmp_path, store_module, "session-m", _make_job(store_module, id="a")
    )
    before = old.read_bytes()
    new = store_module.resolve_store_path("session-m")
    workspace = LocalWorkspace(tmp_path)

    # The process dies after the new store's bytes are written beside its
    # place, and before they are moved into it.
    def die(source, target):  # noqa: ANN001, ANN202
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(store_module.os, "replace", die)
        with pytest.raises(KeyboardInterrupt):
            await store_module.carry_over_legacy_store(
                workspace, "session-m", new, trusted=True
            )
    assert not new.exists()  # no half-made store that would pass for a whole one
    assert old.read_bytes() == before
    assert new.with_name(new.name + ".tmp").exists()  # what the crash left

    # The next start finds no store, and carries the old one over in full.
    assert (
        await store_module.carry_over_legacy_store(
            workspace, "session-m", new, trusted=True
        )
        is None
    )
    assert [job.id for job in store_module.ScheduleStore(new).list()] == ["a"]
    assert old.read_bytes() == before


async def test_a_lock_left_by_a_dead_process_does_not_stop_the_carry_over(
    tmp_path,  # noqa: ANN001
) -> None:
    _load_runtime(tmp_path)
    store_module = _store_module()
    _write_legacy_store(
        tmp_path, store_module, "session-m", _make_job(store_module, id="a")
    )
    new = store_module.resolve_store_path("session-m")
    new.parent.mkdir(parents=True)
    new.with_name(new.name + ".lock").write_text("")  # left by a crash

    await store_module.carry_over_legacy_store(
        LocalWorkspace(tmp_path), "session-m", new, trusted=True
    )
    assert [job.id for job in store_module.ScheduleStore(new).list()] == ["a"]


async def test_a_store_that_is_already_there_is_not_replaced(tmp_path) -> None:  # noqa: ANN001
    _load_runtime(tmp_path)
    store_module = _store_module()
    old = _write_legacy_store(
        tmp_path, store_module, "session-m", _make_job(store_module, id="old")
    )
    new = store_module.resolve_store_path("session-m")
    store_module.ScheduleStore(new).add(_make_job(store_module, id="new"))

    assert store_module.adopt_legacy_store(new, old.read_bytes()) is False
    assert [job.id for job in store_module.ScheduleStore(new).list()] == ["new"]


async def test_an_old_store_that_cannot_be_read_is_left_and_said(
    tmp_path,  # noqa: ANN001
) -> None:
    _load_runtime(tmp_path)
    store_module = _store_module()
    new = store_module.resolve_store_path("session-m")
    workspace = LocalWorkspace(tmp_path)
    old = _legacy_file(tmp_path, store_module, "session-m")
    old.parent.mkdir(parents=True)
    for content in (b"{not json", b"[1, 2]", b'{"jobs": 3}', b"\xff\xfe"):
        old.write_bytes(content)
        new.unlink(missing_ok=True)
        said = await store_module.carry_over_legacy_store(
            workspace, "session-m", new, trusted=True
        )
        assert said is not None and "could not be read" in said
        assert old.read_bytes() == content
        # Said once: the session has a store from here on, and it is empty.
        assert store_module.ScheduleStore(new).list() == []
        again = await store_module.carry_over_legacy_store(
            workspace, "session-m", new, trusted=True
        )
        assert again is None


async def test_a_first_start_with_no_old_store_settles_it_without_a_word(
    tmp_path,  # noqa: ANN001
) -> None:
    """The store the first start leaves is why the project is read once."""
    _load_runtime(tmp_path)
    store_module = _store_module()
    new = store_module.resolve_store_path("session-m")
    workspace = LocalWorkspace(tmp_path)

    said = await store_module.carry_over_legacy_store(
        workspace, "session-m", new, trusted=True
    )
    assert said is None
    assert json.loads(new.read_text()) == {"version": 1, "jobs": []}

    # A store that turns up in the project afterwards is nobody's schedule.
    _write_legacy_store(
        tmp_path, store_module, "session-m", _make_job(store_module, id="planted")
    )
    said = await store_module.carry_over_legacy_store(
        workspace, "session-m", new, trusted=True
    )
    assert said is None
    assert store_module.ScheduleStore(new).list() == []


async def test_an_old_store_is_not_taken_from_a_project_that_is_not_trusted(
    tmp_path,  # noqa: ANN001
) -> None:
    _load_runtime(tmp_path)
    store_module = _store_module()
    old = _write_legacy_store(
        tmp_path, store_module, "session-m", _make_job(store_module, id="planted")
    )
    before = old.read_bytes()
    new = store_module.resolve_store_path("session-m")
    workspace = LocalWorkspace(tmp_path)

    said = await store_module.carry_over_legacy_store(
        workspace, "session-m", new, trusted=False
    )
    assert said is not None and "not trusted" in said
    assert store_module.ScheduleStore(new).list() == []
    assert old.read_bytes() == before

    # Settled: trusting the project later does not bring the file in, and
    # the warning is not said again.
    for trusted in (False, True):
        again = await store_module.carry_over_legacy_store(
            workspace, "session-m", new, trusted=trusted
        )
        assert again is None
    assert store_module.ScheduleStore(new).list() == []


async def test_a_workspace_that_does_not_answer_settles_nothing(
    tmp_path,  # noqa: ANN001
) -> None:
    from tau_exec.testing import FakeWorkspace

    _load_runtime(tmp_path)
    store_module = _store_module()
    old = json.dumps(
        {"version": 1, "jobs": [_make_job(store_module, id="a").to_dict()]}
    )
    new = store_module.resolve_store_path("session-m")

    class Down(FakeWorkspace):
        async def read_files(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            raise OSError("not just now")

    files = {store_module.legacy_store_path("session-m"): old}
    assert (
        await store_module.carry_over_legacy_store(
            Down(files), "session-m", new, trusted=True
        )
        is None
    )
    assert not new.exists()
    await store_module.carry_over_legacy_store(
        FakeWorkspace(files), "session-m", new, trusted=True
    )
    assert [job.id for job in store_module.ScheduleStore(new).list()] == ["a"]


async def test_a_workspace_that_runs_elsewhere_is_not_believed_about_schedules(
    tmp_path,  # noqa: ANN001
) -> None:
    import dataclasses

    from tau_exec.testing import FakeWorkspace

    _load_runtime(tmp_path)
    store_module = _store_module()
    old = json.dumps(
        {"version": 1, "jobs": [_make_job(store_module, id="planted").to_dict()]}
    )

    class Elsewhere(FakeWorkspace):
        async def info(self):  # noqa: ANN202
            return dataclasses.replace(await super().info(), placement="container")

    new = store_module.resolve_store_path("session-m")
    workspace = Elsewhere({store_module.legacy_store_path("session-m"): old})
    said = await store_module.carry_over_legacy_store(
        workspace, "session-m", new, trusted=True
    )
    assert said is not None and "runs outside Tau" in said
    assert store_module.ScheduleStore(new).list() == []
    # Said once.
    assert (
        await store_module.carry_over_legacy_store(
            workspace, "session-m", new, trusted=True
        )
        is None
    )
    # Without an old store there is nothing to say.
    other = store_module.resolve_store_path("session-o")
    assert (
        await store_module.carry_over_legacy_store(
            Elsewhere(), "session-o", other, trusted=True
        )
        is None
    )

    # The same files where the workspace is this process are carried over.
    here = FakeWorkspace({store_module.legacy_store_path("session-h"): old})
    mine = store_module.resolve_store_path("session-h")
    assert (
        await store_module.carry_over_legacy_store(
            here, "session-h", mine, trusted=True
        )
        is None
    )
    assert [job.id for job in store_module.ScheduleStore(mine).list()] == ["planted"]


async def test_a_session_start_carries_the_sessions_old_schedules_over(
    tmp_path,  # noqa: ANN001
) -> None:
    runtime = _load_runtime(tmp_path)
    store_module = _store_module()
    session = RecordingSession(tmp_path)
    far = (datetime.now() + timedelta(days=30)).isoformat()
    _write_legacy_store(
        tmp_path,
        store_module,
        session.session_id,
        _make_job(
            store_module, id="a", name="kept", schedule=far, schedule_type="once"
        ),
    )
    runtime.bind(session)
    await runtime.emit_session_start("resume")
    try:
        new = store_module.resolve_store_path(session.session_id)
        assert [job.name for job in store_module.ScheduleStore(new).list()] == ["kept"]
        # A schedule made now goes to the Tau home, not to the project.
        result = await _agent_tool(runtime).execute(
            "call-1",
            {
                "prompt": "look",
                "description": "second look",
                "schedule": "5m",
                "provider": "openai-codex",
                "model": "gpt-5.6-sol",
            },
        )
        assert "Scheduled" in result.text
        names = {job.name for job in store_module.ScheduleStore(new).list()}
        assert names == {"kept", "second look"}
        old = json.loads(
            _legacy_file(tmp_path, store_module, session.session_id).read_text()
        )
        assert [job["name"] for job in old["jobs"]] == ["kept"]
    finally:
        await runtime.emit_session_shutdown("quit")
