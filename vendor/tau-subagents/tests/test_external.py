"""External runs: agents another extension runs in its own process (external.py).

Another extension announces the agents it runs on tau.events; these tests
drive the announcement parsing, the transcript reader, the manager's external
runs, the /agents menu, strip and viewer, and the wiring through tau's real
extension runtime.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tau_agent.messages import AssistantMessage, TextContent, ToolCall, UserMessage
from tau_agent.session import CompactionEntry, MessageEntry, entry_to_json_line
from tau_coding.tui.config import TAU_DARK_THEME
from tau_subagents.agents_menu import show_external_actions, show_run_actions
from tau_subagents.extension import SubagentManager
from tau_subagents.external import (
    EXTERNAL_END,
    EXTERNAL_LIVE_MAX,
    EXTERNAL_RUNS_KEPT,
    EXTERNAL_START,
    ExternalTranscript,
    parse_end,
    parse_start,
)
from tau_subagents.ui.strip import AgentStripWidget
from tau_subagents.ui.viewer import ConversationViewer, run_messages

# Sibling test module (pytest prepend import mode puts tests/ on sys.path).
from test_extension import (  # noqa: E402
    RecordingSession,
    _load_runtime,
)

pytestmark = pytest.mark.anyio

SOURCE = "builder-ext"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _Writer:
    """Appends message entries to a session file, chaining their parents."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.last: str | None = None

    def append(self, *messages: object, partial: str = "") -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            for message in messages:
                entry = MessageEntry(message=message, parent_id=self.last)
                self.last = entry.id
                handle.write(entry_to_json_line(entry) + "\n")
            handle.write(partial)


def _call(name: str) -> AssistantMessage:
    return AssistantMessage(
        content=[ToolCall(id=f"c-{name}", name=name, arguments={})],
        stop_reason="toolUse",
    )


def _start(run_id: str, path: Path, **fields: object) -> dict[str, object]:
    return {"source": SOURCE, "id": run_id, "transcript": str(path), **fields}


def _end(run_id: str, **fields: object) -> dict[str, object]:
    return {"source": SOURCE, "id": run_id, **fields}


def _manager() -> SubagentManager:
    return SubagentManager(SimpleNamespace())  # type: ignore[arg-type]


# --- announcements ---------------------------------------------------------


def test_announcements_need_source_id_and_transcript(tmp_path: Path) -> None:
    for bad in (
        None,
        "build-1",
        {"id": "build-1", "transcript": "x"},  # no source
        {"source": SOURCE, "transcript": "x"},  # no id
        {"source": SOURCE, "id": "build-1"},  # no transcript
        {"source": SOURCE, "id": 3, "transcript": "x"},
    ):
        assert parse_start(bad) is None
    assert parse_end({"id": "build-1", "ok": True}) is None


def test_a_relative_transcript_is_resolved_when_the_start_arrives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    start = parse_start(_start("build-1", Path("run.jsonl")))
    assert start is not None and start.transcript == tmp_path / "run.jsonl"


def test_only_a_true_ok_counts_as_success() -> None:
    for ok in (True, False, "yes", 1, None):
        end = parse_end(_end("build-1", ok=ok))
        assert end is not None and end.ok is (ok is True)


# --- transcript reader -----------------------------------------------------


def test_external_transcript_reads_whole_lines_as_they_land(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    writer = _Writer(path)
    reader = ExternalTranscript(path)
    assert reader.refresh() is False  # not written yet

    writer.append(UserMessage(content="Write a.txt"), partial='{"type": "mess')
    assert reader.refresh() is True
    assert [m.role for m in reader.messages] == ["user"]
    assert reader.refresh() is False  # nothing new

    with path.open("a") as handle:  # the half-written line is skipped, not fatal
        handle.write('age"}\n')
    writer.append(_call("bash"))
    assert reader.refresh() is True
    assert [m.role for m in reader.messages] == ["user", "assistant"]

    path.write_text("")  # replaced or truncated: start over
    writer = _Writer(path)
    writer.append(UserMessage(content="again"))
    assert reader.refresh() is True
    assert [m.content for m in reader.messages] == ["again"]


def test_an_entry_that_breaks_the_tree_does_not_stop_the_view(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    writer = _Writer(path)
    reader = ExternalTranscript(path)
    writer.append(UserMessage(content="Write a.txt"))
    orphan = MessageEntry(
        message=AssistantMessage(content=[TextContent(text="lost")]),
        parent_id="no-such-entry",
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(entry_to_json_line(orphan) + "\n")
    writer.append(AssistantMessage(content=[TextContent(text="Wrote a.txt.")]))

    assert reader.refresh() is True
    assert [m.role for m in reader.messages] == ["user", "assistant"]
    assert reader.view.last_text == "Wrote a.txt."

    writer.append(UserMessage(content="next"))
    assert reader.refresh() is True  # later lines still arrive
    assert len(reader.messages) == 3


# --- manager -----------------------------------------------------------------


async def test_manager_follows_an_external_run_from_start_to_end(
    tmp_path: Path,
) -> None:
    path = tmp_path / "run.jsonl"
    writer = _Writer(path)
    manager = _manager()
    roster_changes: list[None] = []
    manager.sources_changed = lambda: roster_changes.append(None)

    manager.add_external(
        _start("build-1", path, task="Write a.txt", role="tester", model="small-model")
    )
    [run] = manager.viewable_runs()
    assert manager.runs == {}  # tools, stall notices and shutdown never see it
    assert (run.agent_id, run.agent_type, run.description, run.model) == (
        f"{SOURCE}:build-1",
        "tester",
        "Write a.txt",
        "small-model",
    )
    assert run.status == "running" and roster_changes

    pushes: list[None] = []
    run.listeners.append(lambda: pushes.append(None))
    writer.append(UserMessage(content="Write a.txt"), _call("bash"))
    assert await manager.poll_external() is True
    assert pushes and run.revision >= 1
    assert (run.turns, run.tool_calls, run.current_tool) == (1, 1, "bash")
    assert [m.role for m in run_messages(run)] == ["user", "assistant"]

    # The last message lands just before the end: the end's final read sees it.
    writer.append(AssistantMessage(content=[TextContent(text="Wrote a.txt.")]))
    manager.end_external(_end("build-1", ok=True))
    assert run.status == "completed" and run.completed_at is not None
    assert run.current_tool is None
    assert await manager.poll_external() is False  # nothing left to follow
    assert run.result_text == "Wrote a.txt."
    manager.end_external(_end("build-1", ok=False))  # a second end changes nothing
    assert run.status == "completed"

    manager.add_external(_start("build-2", path, role="tester"))
    manager.end_external(_end("build-2", ok=False, problem="ran out of turns"))
    assert manager.viewable_runs()[-1].error == "ran out of turns"
    manager.end_external(_end("unknown", ok=True))  # an unknown id is ignored
    manager.clear_external()
    assert manager.viewable_runs() == []


def test_turn_counts_survive_a_compaction(tmp_path: Path) -> None:
    # Counting from the current branch's messages would drop the turns a
    # compaction folded into its summary.
    path = tmp_path / "run.jsonl"
    writer = _Writer(path)
    reader = ExternalTranscript(path)
    writer.append(UserMessage(content="go"), _call("bash"), _call("read"))
    compaction = CompactionEntry(summary="did two things", parent_id=writer.last)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(entry_to_json_line(compaction) + "\n")
    writer.last = compaction.id
    writer.append(UserMessage(content="more"), _call("edit"))

    assert reader.refresh() is True
    assert len(reader.messages) < 5  # the compaction shortened them
    assert (reader.view.turns, reader.view.tool_calls) == (3, 3)
    assert reader.view.current_tool == "edit"


async def test_the_poll_reads_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads: list[object] = []

    async def to_thread(func, *args):  # noqa: ANN001, ANN202
        threads.append(func)
        return func(*args)

    monkeypatch.setattr(asyncio, "to_thread", to_thread)
    manager = _manager()
    manager.add_external(_start("build-1", tmp_path / "run.jsonl"))
    await manager.poll_external()
    [run] = manager.viewable_runs()
    assert threads == [run.external.refresh]
    manager.clear_external()


async def test_two_polls_never_read_a_transcript_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reading = 0
    most = 0

    async def to_thread(func, *args):  # noqa: ANN001, ANN202
        nonlocal reading, most
        reading += 1
        most = max(most, reading)
        await asyncio.sleep(0.01)
        reading -= 1
        return func(*args)

    monkeypatch.setattr(asyncio, "to_thread", to_thread)
    manager = _manager()
    manager.add_external(_start("build-1", tmp_path / "run.jsonl"))
    await asyncio.gather(manager.poll_external(), manager.poll_external())
    assert most == 1
    manager.clear_external()


async def test_a_start_for_a_listed_id_ends_the_old_run(tmp_path: Path) -> None:
    manager = _manager()
    manager.add_external(_start("build-1", tmp_path / "run.jsonl"))
    [old] = manager.viewable_runs()
    pushes: list[None] = []
    old.listeners.append(lambda: pushes.append(None))

    manager.add_external(_start("build-1", tmp_path / "run.jsonl"))
    [new] = manager.viewable_runs()
    assert new is not old and new.status == "running"
    assert old.status == "cancelled" and old.completed_at is not None
    assert pushes  # a viewer open on the old run hears that it ended
    manager.clear_external()


def test_two_sources_with_the_same_id_are_two_runs(tmp_path: Path) -> None:
    manager = _manager()
    path = str(tmp_path / "run.jsonl")
    manager.add_external({"source": "one", "id": "agent-1", "transcript": path})
    manager.add_external({"source": "two", "id": "agent-1", "transcript": path})
    ids = [run.agent_id for run in manager.viewable_runs()]
    assert ids == ["one:agent-1", "two:agent-1"]
    # Neither can shadow a spawned run, whose ids are agent-N.
    assert "agent-1" not in ids
    manager.end_external({"source": "one", "id": "agent-1", "ok": True})
    assert [run.status for run in manager.viewable_runs()] == ["completed", "running"]


def test_finished_runs_are_trimmed_and_live_ones_kept(tmp_path: Path) -> None:
    manager = _manager()
    path = tmp_path / "run.jsonl"
    manager.add_external(_start("live", path))
    for index in range(EXTERNAL_RUNS_KEPT + 10):
        manager.add_external(_start(f"build-{index}", path))
        manager.end_external(_end(f"build-{index}", ok=True))
    runs = manager.viewable_runs()
    finished = [run for run in runs if run.status == "completed"]
    assert len(finished) == EXTERNAL_RUNS_KEPT
    assert finished[-1].agent_id == f"{SOURCE}:build-{EXTERNAL_RUNS_KEPT + 9}"
    assert [run.agent_id for run in runs if run.status == "running"] == [
        f"{SOURCE}:live"
    ]


def test_runs_that_never_end_are_capped(tmp_path: Path) -> None:
    manager = _manager()
    path = tmp_path / "run.jsonl"
    for index in range(EXTERNAL_LIVE_MAX + 2):
        manager.add_external(_start(f"build-{index}", path))
    runs = manager.viewable_runs()
    live = [run for run in runs if run.status == "running"]
    assert len(live) == EXTERNAL_LIVE_MAX
    assert live[0].agent_id == f"{SOURCE}:build-2"
    dropped = [run for run in runs if run.status == "cancelled"]
    assert [run.agent_id for run in dropped] == [
        f"{SOURCE}:build-0",
        f"{SOURCE}:build-1",
    ]
    assert "newer external runs" in (dropped[0].error or "")


# --- /agents menu ----------------------------------------------------------


class _Ui:
    def __init__(self, *choices: str) -> None:
        self.choices = list(choices)
        self.offered: list[list[str]] = []
        self.notes: list[str] = []

    async def select(self, title: str, options: list[str]) -> str | None:
        self.offered.append(options)
        return self.choices.pop(0) if self.choices else None

    def notify(self, message: str, level: str = "info") -> None:
        self.notes.append(message)


async def test_external_run_offers_no_steer_or_stop(tmp_path: Path) -> None:
    manager = _manager()
    manager.add_external(_start("build-1", tmp_path / "run.jsonl"))
    [run] = manager.viewable_runs()

    ui = _Ui()
    await show_run_actions(ui, run)  # type: ignore[arg-type]
    assert ui.offered == [["Back"]]

    ui = _Ui()
    controller = SimpleNamespace(open_conversation=lambda run: True)
    await show_external_actions(manager, ui, run, controller=controller)  # type: ignore[arg-type]
    assert ui.offered == [["View conversation", "Dismiss", "Back"]]
    manager.clear_external()


async def test_dismiss_drops_a_run_whose_end_never_came(tmp_path: Path) -> None:
    manager = _manager()
    manager.add_external(_start("build-1", tmp_path / "run.jsonl"))
    [run] = manager.viewable_runs()

    ui = _Ui("Dismiss")
    closed = await show_external_actions(manager, ui, run)  # type: ignore[arg-type]
    assert ui.offered == [["View result", "Dismiss", "Back"]]
    assert closed is False
    assert manager.viewable_runs() == []
    assert run.status == "cancelled"
    assert await manager.poll_external() is False  # nothing left to poll


# --- strip and viewer ------------------------------------------------------


def test_the_strip_shows_a_live_external_run(tmp_path: Path) -> None:
    manager = _manager()
    manager.add_external(_start("build-1", tmp_path / "run.jsonl", role="tester"))
    strip = AgentStripWidget(
        manager, TAU_DARK_THEME, open_conversation=lambda run: True
    )
    text = " ".join(getattr(part, "plain", "") for part in strip.render().renderables)
    assert "tester" in text
    manager.clear_external()


def test_the_viewer_cannot_steer_or_stop_an_external_run(tmp_path: Path) -> None:
    manager = _manager()
    manager.add_external(_start("build-1", tmp_path / "run.jsonl"))
    [run] = manager.viewable_runs()
    handle = SimpleNamespace(close=lambda: None, is_open=True)
    viewer = ConversationViewer(run, handle, manager, TAU_DARK_THEME)  # type: ignore[arg-type]
    assert run.status == "running"
    assert viewer._can_steer() is False
    assert viewer._is_stoppable() is False
    manager.clear_external()


# --- through tau's extension runtime ---------------------------------------


async def test_start_and_end_on_tau_events_list_the_run_in_agents(
    tmp_path: Path,
) -> None:
    runtime = _load_runtime(tmp_path)
    runtime.bind(RecordingSession(tmp_path))
    path = tmp_path / "run.jsonl"
    runtime.bus_emit(EXTERNAL_START, _start("build-1", path, task="Write a.txt"))

    agents = await runtime._commands["agents"].handler("", None)
    assert f"{SOURCE}:build-1 [running] type=external" in agents
    assert "Write a.txt" in agents

    runtime.bus_emit(EXTERNAL_END, _end("build-1", ok=True))
    agents = await runtime._commands["agents"].handler("", None)
    assert f"{SOURCE}:build-1 [completed]" in agents
    assert json.dumps(runtime.diagnostics, default=str).count("events:") == 0


@pytest.mark.parametrize(
    ("reason", "kept"),
    [("new", True), ("resume", True), ("branch", True), ("quit", False)],
)
async def test_a_live_external_run_outlasts_a_session_switch(
    tmp_path: Path, reason: str, kept: bool
) -> None:
    runtime = _load_runtime(tmp_path)
    runtime.bind(RecordingSession(tmp_path))
    runtime.bus_emit(EXTERNAL_START, _start("build-1", tmp_path / "run.jsonl"))

    await runtime.emit_session_shutdown(reason)

    agents = await runtime._commands["agents"].handler("", None)
    assert (f"{SOURCE}:build-1 [running]" in agents) is kept
    if kept:
        runtime.bus_emit(EXTERNAL_END, _end("build-1", ok=True))
        await runtime.emit_session_shutdown("quit")
