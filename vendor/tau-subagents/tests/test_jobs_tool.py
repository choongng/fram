"""The `jobs` tool's five verbs, `/jobs`, and the text both render from.

The tool speaks to a workspace and nothing else, so most of these run against
`FakeWorkspace`: a job there is a scripted result, it ends when the test says
so, and nothing waits on a clock. The cases at the end run real commands
through a `LocalWorkspace` whose registry is the directory `conftest.py`
points `TAU_JOBS_DIR` at, because a cap, a working directory and a signal are
only shown to work by a process.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from tau_agent.tools import AgentToolResult
from tau_exec import (
    FileChunk,
    Job,
    JobInfo,
    JobNotFoundError,
    JobSpec,
    LocalWorkspace,
    WsPath,
)
from tau_exec.testing import FakeWorkspace

from tau_subagents.jobs_tool import (
    ACTIONS,
    DEFAULT_LIST_LIMIT,
    DEFAULT_LOG_TAIL_BYTES,
    DEFAULT_WAIT_SECONDS,
    LABEL_COLUMN,
    MAX_LOG_TAIL_BYTES,
    MAX_WAIT_SECONDS,
    OWN_MARK,
    JobActions,
    build_jobs_tool,
    job_entry,
    format_job_list,
    format_job_log,
    format_job_row,
)

pytestmark = pytest.mark.anyio

#: A live job long enough that its starter returns while it runs.
LONG_SLEEP_SECONDS = 25

#: The instant the format fixtures are measured from. A finished job's
#: elapsed time is `ended_at - started_at`, both given, so its row does not
#: move while the test runs.
NOW = time.time()

GREET = ("greet",)
SERVE = ("serve",)
FAIL = ("fail",)
TEN_BYTES = ("ten",)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def workspace() -> FakeWorkspace:
    made = FakeWorkspace()
    made.script(GREET, output="one\ntwo\n")
    made.script(SERVE, output="up\n", hangs=True)
    made.script(FAIL, exit_code=3)
    made.script(TEN_BYTES, output="abcdefghij")
    return made


def _actions(workspace: object, *, log_max_bytes: int = 0) -> JobActions:
    return JobActions(
        lambda: workspace,  # type: ignore[arg-type, return-value]
        session_id=lambda: "session-1",
        log_max_bytes=lambda: log_max_bytes,
    )


@pytest.fixture
def actions(workspace: FakeWorkspace) -> JobActions:
    """The verbs, against a fake workspace."""
    return _actions(workspace)


async def _spawn(
    actions: JobActions, argv: tuple[str, ...] | list[str], **arguments: Any
) -> tuple[str, str]:
    """Run the `spawn` action; return its text and the id of the job."""
    before = set(actions.started)
    result = await actions.call({"action": "spawn", "argv": list(argv), **arguments})
    (job_id,) = set(actions.started) - before or {None}
    assert job_id is not None, result.text
    return result.text, job_id


# ---------------------------------------------------------------- spawn


async def test_spawn_starts_a_job_and_names_its_id(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    text, job_id = await _spawn(actions, GREET, label="greeter")

    assert text.startswith(f"Started job {job_id} (greeter).")
    # No path crosses the workspace's interface, so none is in the text.
    assert "Log:" not in text
    (job,) = workspace.jobs
    assert job.id == job_id
    assert job.spec.argv == GREET


async def test_a_spawned_job_outlives_the_workspace_that_started_it(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    """A workspace ends the jobs it started, unless they were persisted."""
    await _spawn(actions, SERVE)

    await workspace.aclose()

    (job,) = workspace.jobs
    assert job.persisted
    assert (await job.info()).status == "running"


async def test_spawn_records_the_session_and_the_defaults(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    workspace.script(("/bin/sh", "-c", "true"))
    await _spawn(actions, ["/bin/sh", "-c", "true"])

    spec = workspace.jobs[-1].spec
    assert spec.owner == "session-1"
    # No cap means no deadline; no label means the command named itself, as
    # `job_run._default_label` names it: the basename and the first argument.
    assert spec.cap_seconds is None
    assert spec.label == "sh -c"
    # No directory named: where the job runs is the workspace's to decide.
    assert spec.cwd is None
    assert spec.log_max_bytes == 0


async def test_spawn_passes_the_cap_and_zero_is_an_error(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    await _spawn(actions, SERVE, cap=30, label="capped")
    assert workspace.jobs[-1].spec.cap_seconds == 30

    bad = await actions.call({"action": "spawn", "argv": list(GREET), "cap": 0})
    assert bad.details == {"is_error": True}
    assert "cap must be greater than zero" in bad.text
    assert len(workspace.jobs) == 1  # the rejected spawn started nothing


async def test_spawn_passes_the_configured_log_cap_unless_told_another(
    workspace: FakeWorkspace,
) -> None:
    capped = _actions(workspace, log_max_bytes=4096)

    await _spawn(capped, GREET)
    await _spawn(capped, GREET, log_max_bytes=16)

    assert [job.spec.log_max_bytes for job in workspace.jobs] == [4096, 16]


async def test_spawn_hands_the_directory_to_the_workspace_as_written(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    workspace.add_dir("sub")

    await _spawn(actions, GREET, cwd=" sub ")

    # Anchoring a relative directory is the workspace's business.
    assert workspace.jobs[-1].spec.cwd == "sub"
    assert (await workspace.jobs[-1].info()).cwd.endswith("/sub")


# ----------------------------------------------------------------- list


async def test_list_shows_the_row_with_its_status_and_rc(
    actions: JobActions,
) -> None:
    _, job_id = await _spawn(actions, FAIL, label="broken")
    body = (await actions.call({"action": "list"})).text
    assert body.startswith("1 job(s), newest first:")
    assert f"{job_id}  done  broken" in body
    assert "rc=3" in body
    assert "log=0B" in body


async def test_list_is_newest_first_and_honours_the_limit(
    actions: JobActions,
) -> None:
    _, first = await _spawn(actions, GREET, label="first")
    _, second = await _spawn(actions, GREET, label="second")

    body = (await actions.call({"action": "list"})).text
    rows = body.splitlines()[1:-1]  # between the header and the hint
    assert [row.split()[0] for row in rows] == [second, first]

    one = (await actions.call({"action": "list", "limit": 1})).text
    assert "1 job(s), newest first:" in one
    assert len(one.splitlines()) == 3  # header, one row, the hint

    bad = await actions.call({"action": "list", "limit": 0})
    assert bad.details == {"is_error": True}
    assert "limit must be at least 1" in bad.text


async def test_list_shows_a_job_this_session_did_not_start(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    await workspace.start_job(JobSpec(label="from a shell", argv=SERVE))

    body = (await actions.call({"action": "list"})).text

    assert f"{workspace.jobs[0].id}  running  from a shell" in body


# ------------------------------------------------------------------ log


async def test_log_returns_the_whole_log_when_it_fits(actions: JobActions) -> None:
    _, job_id = await _spawn(actions, GREET, label="two lines")
    body = (await actions.call({"action": "log", "id": job_id})).text
    assert body == f"Log of job {job_id} (two lines):\none\ntwo"


async def test_log_smaller_than_the_file_starts_with_the_skipped_rule(
    actions: JobActions,
) -> None:
    _, job_id = await _spawn(actions, TEN_BYTES, label="ten bytes")
    lines = (await actions.call({"action": "log", "id": job_id, "tail": 4})).text
    body = lines.splitlines()
    assert body[1] == "…6 bytes above"
    assert body[2] == "ghij"

    whole = (await actions.call({"action": "log", "id": job_id, "tail": 4096})).text
    assert "bytes above" not in whole
    assert whole.endswith("abcdefghij")

    # A tail past the ceiling is the ceiling, which still holds the file.
    clamped = (await actions.call({"action": "log", "id": job_id, "tail": 10**7})).text
    assert clamped.endswith("abcdefghij")


async def test_log_of_a_job_that_printed_nothing_says_so(actions: JobActions) -> None:
    _, job_id = await _spawn(actions, FAIL, label="quiet")
    body = (await actions.call({"action": "log", "id": job_id})).text
    assert body.endswith("(the log is empty)")


async def test_log_rejects_a_tail_that_is_not_a_count(actions: JobActions) -> None:
    _, job_id = await _spawn(actions, GREET, label="quiet")
    for bad_tail in (0, -1, "abc", True):
        result = await actions.call({"action": "log", "id": job_id, "tail": bad_tail})
        assert result.details == {"is_error": True}, bad_tail


# ----------------------------------------------------------------- wait


async def test_wait_on_a_finished_job_returns_it(actions: JobActions) -> None:
    _, job_id = await _spawn(actions, GREET, label="final")
    body = (await actions.call({"action": "wait", "id": job_id, "timeout": 5})).text
    assert body.splitlines()[0].startswith(f"{job_id}  done  final")
    assert body.splitlines()[1] == "Outcome: exited."
    assert "Log:" not in body


async def test_wait_returns_when_the_job_ends(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    _, job_id = await _spawn(actions, SERVE, label="server")
    waiting = asyncio.ensure_future(
        actions.call({"action": "wait", "id": job_id, "timeout": 30})
    )
    await asyncio.sleep(0)

    workspace.jobs[0].finish(2)

    body = (await asyncio.wait_for(waiting, 5)).text
    assert "rc=2" in body
    assert "Outcome: exited." in body


async def test_wait_on_a_running_job_times_out_gracefully(
    actions: JobActions,
) -> None:
    _, job_id = await _spawn(actions, SERVE, label="server")
    result = await actions.call({"action": "wait", "id": job_id, "timeout": 0.05})
    assert result.details != {"is_error": True}
    assert f"{job_id}  running" in result.text
    assert "Still running after 0.05s." in result.text


async def test_wait_clamps_the_timeout_and_rejects_a_bad_one(
    actions: JobActions,
) -> None:
    assert DEFAULT_WAIT_SECONDS == 60.0 and MAX_WAIT_SECONDS == 300.0
    _, job_id = await _spawn(actions, GREET, label="brief")
    # Past the ceiling is the ceiling, and a finished job answers it at once.
    body = (await actions.call({"action": "wait", "id": job_id, "timeout": 10**4})).text
    assert "Outcome: exited." in body

    missing = await actions.call({"action": "wait"})
    assert "Missing id" in missing.text
    for bad in (-1, "soon"):
        result = await actions.call({"action": "wait", "id": job_id, "timeout": bad})
        assert result.details == {"is_error": True}, bad


# ----------------------------------------------------------------- kill


async def test_kill_signals_a_running_job(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    _, job_id = await _spawn(actions, SERVE, label="server")

    body = (await actions.call({"action": "kill", "id": job_id})).text

    assert f"Sent TERM to job {job_id}'s process group." in body
    assert "Status now: done." in body
    assert (await workspace.jobs[0].info()).outcome == "signalled"


async def test_kill_a_job_that_was_already_gone_is_a_reported_no_op(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    _, job_id = await _spawn(actions, GREET, label="brief")
    before = await workspace.jobs[0].info()
    body = (await actions.call({"action": "kill", "id": job_id, "how": "kill"})).text
    assert format_job_row(before) in body
    assert "Nothing was signalled: the job is not running." in body
    assert "Status now: done" in body


async def test_kill_rejects_an_unknown_how(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    _, job_id = await _spawn(actions, SERVE, label="server")
    bad = await actions.call({"action": "kill", "id": job_id, "how": "burn"})
    assert bad.details == {"is_error": True}
    assert "Pass 'term' or 'kill'" in bad.text
    assert (await workspace.jobs[0].info()).status == "running"


# ------------------------------------------------------------ bad input


async def test_unknown_id_is_an_error_result_and_not_an_exception(
    actions: JobActions,
) -> None:
    _, known = await _spawn(actions, GREET)
    for action in ("log", "wait", "kill"):
        result = await actions.call({"action": action, "id": "no-such-job"})
        assert result.details == {"is_error": True}, action
        assert "Unknown job id: 'no-such-job'" in result.text
        # The suggestion names what the action could have been given.
        assert f"Jobs this session started, newest first: {known}." in result.text


async def test_an_unknown_id_is_not_answered_with_jobs_out_of_reach(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    await workspace.start_job(JobSpec(label="theirs", argv=SERVE))
    theirs = workspace.jobs[0].id

    result = await actions.call({"action": "log", "id": "no-such-job"})

    assert theirs not in result.text
    assert "This session has started no jobs." in result.text
    assert "action='list'" in result.text


async def test_list_marks_the_jobs_this_session_started(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    await workspace.start_job(JobSpec(label="theirs", argv=SERVE))
    _, mine = await _spawn(actions, SERVE, label="mine")

    rows = (await actions.call({"action": "list"})).text.splitlines()

    assert rows[1].startswith(f"{mine}  running  mine")
    assert rows[1].endswith(OWN_MARK)
    assert "theirs" in rows[2] and OWN_MARK not in rows[2]
    assert rows[3] == "From a shell: tau-job --help."
    assert (await actions.command("")).splitlines()[1] == rows[1]


async def test_the_mark_is_the_jobs_owner_and_not_what_the_session_recorded(
    workspace: FakeWorkspace,
) -> None:
    """After `/tree` to before a spawn, its entry is on a branch left behind."""
    entries: list[dict[str, Any]] = []
    _, mine = await _spawn(_session_actions(workspace, entries), SERVE, label="mine")
    # Another session's entry for a job proves nothing about this session.
    other = JobActions(lambda: workspace, session_id=lambda: "session-2")
    _, theirs = await _spawn(other, SERVE, label="theirs")

    left_branch = _session_actions(workspace, [job_entry(theirs, theirs.encode())])
    rows = (await left_branch.call({"action": "list"})).text.splitlines()

    assert mine in rows[2] and rows[2].endswith(OWN_MARK)
    assert theirs in rows[1] and OWN_MARK not in rows[1]
    assert (await left_branch.command("")).splitlines()[1:3] == rows[1:3]


async def test_a_session_with_no_id_marks_the_jobs_it_started_itself(
    workspace: FakeWorkspace,
) -> None:
    await workspace.start_job(JobSpec(label="theirs", argv=SERVE))
    nameless = JobActions(lambda: workspace, session_id=lambda: None)
    _, mine = await _spawn(nameless, SERVE, label="mine")

    rows = (await nameless.call({"action": "list"})).text.splitlines()

    assert mine in rows[1] and rows[1].endswith(OWN_MARK)
    assert OWN_MARK not in rows[2]


async def test_an_unknown_id_is_answered_only_with_jobs_that_are_still_listed(
    workspace: FakeWorkspace,
) -> None:
    entries: list[dict[str, Any]] = []
    actions = _session_actions(workspace, entries)
    _, swept = await _spawn(actions, GREET)
    _, kept = await _spawn(actions, SERVE)
    assert await workspace.sweep_jobs(older_than=0) == 1
    assert set(actions.started) == {swept, kept}

    for answer in (
        (await actions.call({"action": "log", "id": "no-such-job"})).text,
        await actions.command("no-such-job"),
        (await actions.call({"action": "log", "id": swept})).text,
    ):
        assert f"Jobs this session started, newest first: {kept}." in answer


def test_the_tool_says_that_other_sessions_jobs_are_listed_and_can_be_killed() -> None:
    async def execute(*args: object, **kwargs: object) -> AgentToolResult:
        raise AssertionError("not called")

    tool = build_jobs_tool(execute)
    action = tool.parameters["properties"]["action"]["description"]

    assert "list shows the jobs other sessions started too" in action
    assert "kill can end those as well" in action


def _session_actions(
    workspace: object, entries: list[dict[str, Any]]
) -> JobActions:
    """The verbs for a session that keeps its entries in `entries`."""

    async def record(entry: dict[str, Any]) -> None:
        entries.append(entry)

    return JobActions(
        lambda: workspace,  # type: ignore[arg-type, return-value]
        session_id=lambda: "session-1",
        recorded=lambda: entries,
        record=record,
    )


async def test_the_jobs_a_session_started_are_recorded_in_the_session(
    workspace: FakeWorkspace,
) -> None:
    entries: list[dict[str, Any]] = []
    _, job_id = await _spawn(_session_actions(workspace, entries), SERVE)

    assert entries == [{"id": job_id, "token": job_id.encode().hex()}]

    # What a reload or a resume leaves: other actions, on the same session.
    again = _session_actions(workspace, entries)
    assert list(again.started) == [job_id]
    rows = (await again.call({"action": "list"})).text.splitlines()
    assert rows[1].endswith(OWN_MARK)
    killed = await again.call({"action": "kill", "id": job_id})
    assert killed.text.startswith(f"Sent TERM to job {job_id}")


async def test_a_job_is_reclaimed_by_the_token_the_session_recorded(
    workspace: FakeWorkspace,
) -> None:
    """The token is the workspace's to choose; an id need not be one."""
    entries: list[dict[str, Any]] = []
    _, job_id = await _spawn(_session_actions(workspace, entries), SERVE)
    asked: list[bytes] = []
    reclaim = workspace.reclaim_job

    async def opaque(token: bytes) -> object:
        asked.append(token)
        if token != b"opaque":
            raise JobNotFoundError("no such job")
        return await reclaim(job_id.encode())

    workspace.reclaim_job = opaque  # type: ignore[method-assign]
    entries[0]["token"] = b"opaque".hex()

    result = await _session_actions(workspace, entries).call(
        {"action": "log", "id": job_id}
    )

    assert asked == [b"opaque"]
    assert result.text.endswith("up")


async def test_entries_that_are_not_a_jobs_are_passed_over(
    workspace: FakeWorkspace,
) -> None:
    entries: list[dict[str, Any]] = [
        {"id": "a", "token": "not hex"},
        {"id": 7, "token": "00"},
        {"token": "00"},
        {},
    ]

    assert _session_actions(workspace, entries).started == {}


async def test_a_session_that_cannot_be_written_to_still_starts_the_job(
    workspace: FakeWorkspace,
) -> None:
    async def record(entry: dict[str, Any]) -> None:
        raise RuntimeError("the session file is read-only")

    actions = JobActions(
        lambda: workspace, session_id=lambda: "session-1", record=record
    )

    _, job_id = await _spawn(actions, SERVE)

    assert job_id in actions.started
    assert workspace.jobs[0].persisted


async def test_a_job_that_cannot_be_persisted_is_ended_and_reported(
    workspace: FakeWorkspace, actions: JobActions, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(self: object) -> bytes:
        raise RuntimeError("this executor keeps no jobs")

    monkeypatch.setattr("tau_exec.testing.FakeJob.persist", refuse)

    result = await actions.call({"action": "spawn", "argv": list(SERVE)})

    assert result.details == {"is_error": True}
    assert "Could not keep the job past this session" in result.text
    assert (await workspace.jobs[0].info()).status == "done"
    assert actions.started == {}


async def test_a_job_another_session_started_is_reached_by_its_id(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    other = JobActions(lambda: workspace, session_id=lambda: "session-2")
    _, theirs = await _spawn(other, SERVE, label="theirs")

    assert theirs not in actions.started
    log = await actions.call({"action": "log", "id": theirs})
    assert log.text.endswith("up")
    waited = await actions.call({"action": "wait", "id": theirs, "timeout": 0.01})
    assert "Still running" in waited.text
    killed = await actions.call({"action": "kill", "id": theirs})
    assert killed.text.startswith(f"Sent TERM to job {theirs}")
    assert (await actions.command(theirs)).endswith("up")


def _hands_over_nothing(workspace: FakeWorkspace) -> None:
    """Make `workspace` one that lists every job and reclaims none.

    What an executor reached over a wire is to do for a job that was not
    persisted, or whose token the caller does not hold.
    """

    async def refuse(token: bytes) -> Job:
        raise JobNotFoundError(f"no job for the token {token!r}")

    workspace.reclaim_job = refuse  # type: ignore[method-assign]


async def test_a_job_the_workspace_will_not_hand_over_is_listed_and_not_reached(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    await workspace.start_job(JobSpec(label="theirs", argv=SERVE))
    theirs = workspace.jobs[0]
    _hands_over_nothing(workspace)

    for action in ("log", "wait", "kill"):
        result = await actions.call({"action": action, "id": theirs.id})
        assert result.details == {"is_error": True}, action
        assert "would not hand it to this session" in result.text
        assert "Unknown job id" not in result.text
        # And what can be done about it from here.
        assert "action='list' shows its status" in result.text
        assert "told when it finishes" in result.text
    assert (await theirs.info()).status == "running"


async def test_unknown_action_and_missing_argv(actions: JobActions) -> None:
    unknown = await actions.call({"action": "terminate"})
    assert unknown.details == {"is_error": True}
    assert "Unknown action: 'terminate'" in unknown.text
    assert ", ".join(ACTIONS) in unknown.text

    omitted = await actions.call({})
    assert "Unknown action" in omitted.text

    missing = await actions.call({"action": "spawn"})
    assert "Missing argv" in missing.text
    assert '["make", "-j4"]' in missing.text

    shell = await actions.call({"action": "spawn", "argv": "make -j4"})
    assert "not one shell string" in shell.text

    empty = await actions.call({"action": "spawn", "argv": []})
    assert "at least one entry" in empty.text

    for action in ("log", "wait", "kill"):
        assert "Missing id" in (await actions.call({"action": action})).text


class _Unreachable:
    """A workspace whose every job call fails, as a dropped link would."""

    async def start_job(self, spec: JobSpec) -> Any:
        raise ConnectionError("the link is down")

    async def list_jobs(self, *, limit: int = 50) -> Any:
        raise ConnectionError("the link is down")

    async def reclaim_job(self, token: bytes) -> Any:
        raise ConnectionError("the link is down")


async def test_a_workspace_that_cannot_be_asked_is_a_reported_error() -> None:
    actions = _actions(_Unreachable())

    for arguments in (
        {"action": "spawn", "argv": list(GREET)},
        {"action": "list"},
        {"action": "log", "id": "no-such-job"},
    ):
        result = await actions.call(arguments)
        assert result.details == {"is_error": True}, arguments
        assert "the link is down" in result.text, arguments
    assert "the link is down" in await actions.command()


async def test_call_is_awaitable_and_never_raises(actions: JobActions) -> None:
    """Every action, given nonsense, returns a result rather than raising.

    The tool's contract with tau is that an argument mistake is data. A
    handler that raises turns a typo into a failed turn.
    """
    for arguments in (
        {"action": "spawn", "argv": 3},
        {"action": "spawn", "argv": ["not", "scripted"]},
        {"action": "list", "limit": "many"},
        {"action": "log", "id": 42},
        {"action": "wait", "id": None},
        {"action": "kill", "id": [], "how": 1},
        {"action": None},
        {},
    ):
        result = await actions.call(arguments)
        assert isinstance(result.text, str), arguments
        assert result.text, arguments


# ----------------------------------------------------------- one schema


def test_the_tool_is_one_jobs_tool_with_an_action_enum() -> None:
    tool = build_jobs_tool(lambda *args, **kwargs: None)
    assert tool.name == "jobs"
    assert tool.parameters["required"] == ["action"]
    assert tool.parameters["properties"]["action"]["enum"] == list(ACTIONS)
    assert {
        "argv",
        "label",
        "cwd",
        "cap",
        "log_max_bytes",
        "id",
        "tail",
        "timeout",
        "limit",
        "how",
    } <= set(tool.parameters["properties"])


# ------------------------------------------------------- formatting voices


def _info(job_id: str, label: str, **fields: Any) -> JobInfo:
    values: dict[str, Any] = {
        "id": job_id,
        "label": label,
        "argv": ("/bin/sh", "-c", "make"),
        "cwd": WsPath("/workspace"),
        "status": "running",
        "started_at": NOW - 900.0,
        "deadline": None,
        "exit_code": None,
        "ended_at": None,
        "outcome": None,
        "log_size": 0,
    }
    return JobInfo(**{**values, **fields})


#: Ran from NOW-64 to NOW-1: an exact 63 seconds, so the row reads `63s`
#: whatever the test then takes to run.
DONE = _info(
    "20260101-000001-aaaa",
    "build",
    status="done",
    started_at=NOW - 64.0,
    ended_at=NOW - 1.0,
    exit_code=0,
    outcome="exited",
    log_size=10,
)
RUNNING = _info(
    "20260101-000002-bbbb",
    "a very long label indeed for a job that is still going",
)


def test_format_job_row_is_one_stable_line() -> None:
    assert format_job_row(DONE) == (
        "20260101-000001-aaaa  done  build  63s  rc=0  log=10B"
    )
    # A label is cut at LABEL_COLUMN, never wrapped, and a job that left no
    # exit code shows no rc.
    row = format_job_row(RUNNING, now=NOW)
    assert row == (
        "20260101-000002-bbbb  running"
        "  a very long label indeed for a job that…  900s  log=0B"
    )
    assert len(row.split("  ")[2]) == LABEL_COLUMN
    assert "\n" not in row
    # A running job is measured to the clock it is given.
    assert "  960s  " in format_job_row(RUNNING, now=NOW + 60.0)
    # The status is the workspace's word, shown as it came.
    assert "  overdue  " in format_job_row(_info("x", "late", status="overdue"))
    assert "  lost  " in format_job_row(_info("x", "gone", status="lost"))
    # A job that could not be read says why, as the workspace put it.
    unreadable = _info(
        "x", "x", status="unreadable", reason="manifest is not JSON"
    )
    assert format_job_row(unreadable).endswith("  (manifest is not JSON)")
    assert format_job_row(DONE, own=True).endswith(f"  {OWN_MARK}")


def test_format_job_list_is_a_stable_table() -> None:
    table = format_job_list([RUNNING, DONE], now=NOW)
    assert table == "\n".join(
        [
            "2 job(s), newest first:",
            format_job_row(RUNNING, now=NOW),
            format_job_row(DONE),
            "From a shell: tau-job --help.",
        ]
    )
    assert len(format_job_list([DONE]).splitlines()) == 3
    marked = format_job_list([RUNNING, DONE], now=NOW, own={DONE.id})
    assert marked.splitlines()[1:4] == [
        format_job_row(RUNNING, now=NOW),
        format_job_row(DONE, own=True),
        "From a shell: tau-job --help.",
    ]
    assert format_job_list([]).startswith("No jobs in this project's registry.")
    assert DEFAULT_LIST_LIMIT == 50


def test_format_job_log_marks_the_bytes_it_skipped() -> None:
    def chunk(data: bytes, offset: int, total: int) -> FileChunk:
        return FileChunk(data=data, offset=offset, total_size=total, eof=True)

    assert format_job_log(DONE, chunk(b"ghij", 6, 10)) == (
        f"Log of job {DONE.id} (build):\n…6 bytes above\nghij"
    )
    assert (
        format_job_log(DONE, chunk(b"abcdefghij", 0, 10))
        == f"Log of job {DONE.id} (build):\nabcdefghij"
    )  # nothing skipped, so no rule line
    empty = format_job_log(DONE, chunk(b"", 0, 0))
    assert empty == f"Log of job {DONE.id} (build):\n(the log is empty)"
    assert DEFAULT_LOG_TAIL_BYTES == 4096 and MAX_LOG_TAIL_BYTES == 65_536


# ------------------------------------------------------------ the command


async def test_jobs_command_lists_and_tails_without_any_ui(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    _, done = await _spawn(actions, GREET, label="build")
    _, running = await _spawn(actions, SERVE, label="server")
    finished_row = format_job_row(await workspace.jobs[0].info())

    table = await actions.command()
    assert table.startswith("2 job(s), newest first:\n")
    assert table.endswith("From a shell: tau-job --help.")
    assert finished_row in table
    assert running in table
    # The table is rows only; a log appears when one job is asked for.
    assert "two" not in table

    one = await actions.command(f" {done} ")
    assert one.splitlines()[0] == finished_row
    assert one.endswith(f"Log of job {done} (build):\none\ntwo")
    assert "tau-job --help" not in one

    unknown = await actions.command("no-such-job")
    assert "Unknown job id: 'no-such-job'" in unknown
    assert done in unknown  # the suggestion names what does exist


async def test_jobs_command_shows_the_row_of_a_job_it_cannot_read(
    workspace: FakeWorkspace, actions: JobActions
) -> None:
    await workspace.start_job(JobSpec(label="theirs", argv=SERVE))
    theirs = workspace.jobs[0].id
    _hands_over_nothing(workspace)

    text = await actions.command(theirs)

    assert text.splitlines()[0].startswith(f"{theirs}  running  theirs")
    assert "would not hand it to this session" in text
    assert "Log of job" not in text


# ------------------------------------------------- against real processes


@pytest.fixture
async def local(tmp_path: Path) -> AsyncIterator[JobActions]:
    """The verbs over a local workspace; whatever is left running is killed."""
    workspace = LocalWorkspace(tmp_path, jobs_dir=os.environ["TAU_JOBS_DIR"])
    if "jobs" not in (await workspace.info()).features:
        pytest.skip("a local workspace runs jobs on POSIX systems only")
    actions = _actions(workspace)
    yield actions
    for token in actions.started.values():
        await (await workspace.reclaim_job(token)).kill(how="kill")
    await workspace.aclose()


async def test_a_real_job_runs_in_the_directory_named_and_is_read_back(
    local: JobActions, tmp_path: Path
) -> None:
    (tmp_path / "sub").mkdir()

    _, job_id = await _spawn(local, ["/bin/sh", "-c", "pwd"], cwd="sub", label="where")
    waited = (await local.call({"action": "wait", "id": job_id, "timeout": 10})).text
    log = (await local.call({"action": "log", "id": job_id})).text

    assert "Outcome: exited." in waited
    # A relative directory is anchored at the workspace, not at this process.
    assert log.endswith(str((tmp_path / "sub").resolve()))
    assert job_id in await local.command()
    assert str((tmp_path / "sub").resolve()) in await local.command(job_id)


async def test_a_real_spawn_returns_well_before_the_job_ends(
    local: JobActions,
) -> None:
    started = time.monotonic()
    _, job_id = await _spawn(
        local,
        ["/bin/sh", "-c", f"sleep {LONG_SLEEP_SECONDS}"],
        cap=LONG_SLEEP_SECONDS + 5,
        label="slow",
    )
    elapsed = time.monotonic() - started

    assert elapsed < 5.0
    listed = (await local.call({"action": "list"})).text
    assert f"{job_id}  running  slow" in listed


async def test_a_real_kill_ends_the_job(local: JobActions) -> None:
    _, job_id = await _spawn(
        local,
        ["/bin/sh", "-c", f"sleep {LONG_SLEEP_SECONDS}"],
        cap=LONG_SLEEP_SECONDS + 5,
        label="sleeper",
    )

    body = (await local.call({"action": "kill", "id": job_id})).text
    waited = (await local.call({"action": "wait", "id": job_id, "timeout": 10})).text

    assert "Sent TERM to job" in body
    assert "Outcome: signalled." in waited


async def test_the_configured_log_cap_ends_a_real_job(tmp_path: Path) -> None:
    """`jobsLogMaxBytes` reaches the supervisor, which enforces it by polling.

    A job that writes its oversized log in one go has exited before the first
    poll, which is correct, so this job keeps writing and the cap has to catch
    it while it is still running.
    """
    workspace = LocalWorkspace(tmp_path, jobs_dir=os.environ["TAU_JOBS_DIR"])
    if "jobs" not in (await workspace.info()).features:
        pytest.skip("a local workspace runs jobs on POSIX systems only")
    capped = _actions(workspace, log_max_bytes=4096)
    _, job_id = await _spawn(
        capped,
        [
            "/bin/sh",
            "-c",
            "i=0; while [ $i -lt 200 ]; do head -c 16384 /dev/zero"
            " | tr '\\0' 'x'; sleep 0.2; i=$((i+1)); done",
        ],
        label="chatty",
    )

    waited = (await capped.call({"action": "wait", "id": job_id, "timeout": 30})).text

    assert "Outcome: log_overflow." in waited
    await workspace.aclose()


async def test_a_command_the_system_refuses_is_a_reported_error(
    local: JobActions,
) -> None:
    """A command the OS refuses must come back as a result, not a traceback."""
    missing = await local.call({"action": "spawn", "argv": ["/no/such/command"]})
    assert missing.details == {"is_error": True}
    assert "Could not start job" in missing.text
    assert local.started == {}

    no_such_dir = await local.call(
        {"action": "spawn", "argv": ["/bin/true"], "cwd": "/no/such/directory"}
    )
    assert no_such_dir.details == {"is_error": True}
