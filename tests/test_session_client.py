"""`SessionClient`, the state a frontend keeps of it, and the in-process client."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from conftest import isolate_home
from pi_event_helpers import assistant_done, assistant_start
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding.commands import CommandResult
from tau_coding.local_session_client import LocalSessionClient, local_session_client
from tau_coding.project_trust import TrustOverride
from tau_coding.session import CodingSession, CodingSessionConfig
from tau_coding.session_client import (
    OPTIONAL_CALLS,
    SessionClient,
    SessionEvent,
    SessionStateChanged,
    TranscriptReplaced,
)
from tau_coding.session_state import SessionState
from tau_coding.session_stats import SessionStats
from tau_coding.session_types import ModelChoice
from tau_coding.system_prompt import ProjectContextFile
from tau_exec import FileChangedError, FileChunk, FileStat, LocalWorkspace


class _Collector[T]:
    """A sink that keeps what it was given."""

    def __init__(self) -> None:
        self.items: list[T] = []
        self.ended: list[str | None] = []

    async def put(self, item: T) -> None:
        self.items.append(item)

    async def end(self, error: str | None = None) -> None:
        self.ended.append(error)


class _CountingWorkspace:
    """A workspace that notes which files were read and replaced through it."""

    def __init__(self, inner: LocalWorkspace) -> None:
        self.inner = inner
        self.calls: list[tuple[str, str]] = []

    async def read_file(self, path: str, **options: Any) -> FileChunk:
        self.calls.append(("read_file", path))
        return await self.inner.read_file(path, **options)

    async def replace_file(self, path: str, data: bytes, *, expected: bytes) -> FileStat:
        self.calls.append(("replace_file", path))
        return await self.inner.replace_file(path, data, expected=expected)


@dataclass
class _Record:
    id: str
    cwd: Path


class _Manager:
    def __init__(self, records: list[_Record]) -> None:
        self.records = records
        self.archived: list[str] = []

    def list_sessions(self) -> list[_Record]:
        return list(self.records)

    def archive_session(self, session_id: str) -> bool:
        self.archived.append(session_id)
        return True


@dataclass
class _Session:
    """As little of a session as a frontend's test double has."""

    cwd: Path
    model: str = "small"
    provider_name: str = "acme"
    available_models: tuple[str, ...] = ("small", "large")
    available_providers: tuple[str, ...] = ("acme",)
    tools: tuple[Any, ...] = ()
    extension_names: tuple[str, ...] = ()
    skills: tuple[Any, ...] = ()
    prompt_templates: tuple[Any, ...] = ()
    context_files: tuple[Any, ...] = ()
    system_prompt_files: tuple[Path, ...] = ()
    context_token_estimate: int = 0
    has_provider_context_usage: bool = False
    auto_compact_token_threshold: int | None = None
    context_window_tokens: int = 1000
    session_stats: SessionStats = field(default_factory=SessionStats)
    messages: tuple[Any, ...] = ()
    is_running: bool = False
    events: tuple[Any, ...] = ()
    closed: list[str] = field(default_factory=list)
    prompts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    async def prompt(self, content: str, **options: Any) -> AsyncIterator[Any]:
        self.prompts.append((content, options))
        try:
            for event in self.events:
                self.is_running = True
                yield event
        finally:
            self.is_running = False
            self.closed.append(content)

    def set_model(self, model: str) -> None:
        self.model = model

    def set_provider(self, provider_name: str) -> None:
        self.provider_name = provider_name

    def handle_command(self, text: str) -> CommandResult:
        async def later() -> str | None:
            return f"ran {text}"

        return CommandResult(handled=True, pending_message=later())

    async def resume(self, session_id: str) -> str:
        self.messages = (session_id,)
        return f"Resumed {session_id}"


def test_local_client_is_a_session_client(tmp_path: Path) -> None:
    client = LocalSessionClient(_Session(tmp_path))

    assert isinstance(client, SessionClient)
    assert local_session_client(client) is client
    assert local_session_client(client.session).session is client.session


def test_snapshot_reads_what_the_session_has_and_defaults_the_rest(tmp_path: Path) -> None:
    snapshot = LocalSessionClient(_Session(tmp_path)).snapshot()

    assert snapshot.cwd == tmp_path
    assert snapshot.model == "small"
    assert snapshot.available_model_choices == (
        ModelChoice("acme", "small"),
        ModelChoice("acme", "large"),
    )
    assert snapshot.available_thinking_levels is None
    assert snapshot.thinking_level is None
    assert snapshot.can_queue_messages is None
    assert snapshot.queue is None
    assert snapshot.capabilities == frozenset()


def test_capabilities_name_the_optional_calls_a_session_answers(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    session.cancel = lambda: None  # type: ignore[attr-defined]
    session.preview_thinking_level = lambda level: level  # type: ignore[attr-defined]
    session.session_manager = _Manager([])  # type: ignore[attr-defined]

    capabilities = LocalSessionClient(session).snapshot().capabilities

    assert capabilities == {"cancel", "set_thinking_level", "sessions", "archive_session"}
    assert capabilities <= OPTIONAL_CALLS


def test_a_looked_at_state_is_never_stale(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    state = LocalSessionClient(session).open_state()

    assert (state.model, state.is_running, state.can("cancel")) == ("small", False, False)
    session.model = "large"
    session.is_running = True
    session.cancel = lambda: None  # type: ignore[attr-defined]
    session.messages = ("m",)

    assert (state.model, state.is_running, state.can("cancel")) == ("large", True, True)
    assert state.messages == ("m",)


def test_a_state_needs_somewhere_to_read_from() -> None:
    with pytest.raises(ValueError, match="attachment"):
        SessionState()


@pytest.mark.anyio
async def test_an_attached_state_follows_the_clients_events(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    client = LocalSessionClient(session)
    events: _Collector[SessionEvent] = _Collector()
    state = SessionState(await client.attach(events))

    session.model = "elsewhere"
    assert state.model == "small"  # nothing told it yet

    await client.select_model(ModelChoice("other", "large"))
    for event in events.items:
        state.apply(event)

    assert [type(event) for event in events.items] == [SessionStateChanged]
    assert (state.provider_name, state.model) == ("other", "large")

    await client.select_model(ModelChoice("other", "large"))
    assert len(events.items) == 1  # unchanged state is not sent again

    await client.resume("s2")
    state.apply(events.items[-1])
    assert isinstance(events.items[-1], TranscriptReplaced)
    assert state.messages == ("s2",)

    await client.detach(events)
    await client.select_model(ModelChoice("acme", "small"))
    assert events.ended == [None]
    assert len(events.items) == 2


@pytest.mark.anyio
async def test_a_change_no_call_made_reaches_a_sink_that_attached_earlier(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    client = LocalSessionClient(session)
    earlier: _Collector[SessionEvent] = _Collector()
    earlier_state = SessionState(await client.attach(earlier))

    session.model = "large"  # changed outside any call of the client
    later: _Collector[SessionEvent] = _Collector()
    await client.attach(later)
    await client.publish()
    for change in earlier.items:
        earlier_state.apply(change)

    assert earlier_state.model == "large"
    assert later.items == []


@pytest.mark.anyio
async def test_prompt_puts_the_runs_events_to_the_sink_and_ends_it(tmp_path: Path) -> None:
    session = _Session(tmp_path, events=("a", "b"))
    client = LocalSessionClient(session)
    events: _Collector[Any] = _Collector()

    await client.prompt("hello", events, custom_type="note")

    assert events.items == ["a", "b"]
    assert events.ended == [None]
    assert session.closed == ["hello"]
    # Only what the caller set: a session whose `prompt` takes less still runs.
    assert session.prompts == [("hello", {"custom_type": "note"})]


@pytest.mark.anyio
async def test_a_state_sees_the_run_before_the_sink_sees_its_events(tmp_path: Path) -> None:
    session = _Session(tmp_path, events=("a",))
    client = LocalSessionClient(session)
    changes: _Collector[SessionEvent] = _Collector()
    state = SessionState(await client.attach(changes))
    seen: list[bool] = []

    class Watching(_Collector[Any]):
        async def put(self, item: Any) -> None:
            for change in changes.items:
                state.apply(change)
            seen.append(state.is_running)

    await client.prompt("hello", Watching())
    for change in changes.items:
        state.apply(change)

    assert seen == [True]
    assert state.is_running is False


@pytest.mark.anyio
async def test_the_end_of_a_run_sends_the_conversation_as_it_was_left(tmp_path: Path) -> None:
    session = _Session(tmp_path, events=("a",))
    client = LocalSessionClient(session)
    changes: _Collector[SessionEvent] = _Collector()
    state = SessionState(await client.attach(changes))

    class Interrupted(_Collector[Any]):
        async def put(self, item: Any) -> None:
            # What a stopped compaction does: the run leaves other turns behind.
            session.messages = ("kept",)
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await client.prompt("hello", Interrupted())
    for change in changes.items:
        state.apply(change)

    assert changes.items[-1] == TranscriptReplaced(("kept",))
    assert state.messages == ("kept",)


@pytest.mark.anyio
async def test_a_runs_end_comes_after_the_state_it_left(tmp_path: Path) -> None:
    session = _Session(tmp_path, events=("a",))
    client = LocalSessionClient(session)
    changes: _Collector[SessionEvent] = _Collector()
    state = SessionState(await client.attach(changes))
    seen: list[tuple[bool, Any]] = []

    class Watching(_Collector[Any]):
        async def end(self, error: str | None = None) -> None:
            for change in changes.items:
                state.apply(change)
            seen.append((state.is_running, type(changes.items[-1])))

    await client.prompt("hello", Watching())

    assert seen == [(False, TranscriptReplaced)]


@pytest.mark.anyio
async def test_a_run_with_nobody_attached_starts_nothing_to_tell_them(tmp_path: Path) -> None:
    session = _Session(tmp_path, events=("a",))
    client = LocalSessionClient(session)
    loop = asyncio.get_running_loop()
    started: list[object] = []
    factory = loop.get_task_factory()

    def counting(loop: asyncio.AbstractEventLoop, coro: Any, **options: Any) -> Any:
        started.append(coro)
        if factory is not None:
            return factory(loop, coro, **options)
        return asyncio.Task(coro, loop=loop, **options)

    loop.set_task_factory(counting)
    try:
        await client.prompt("hello", _Collector())
    finally:
        loop.set_task_factory(factory)

    # The end of a run tells whoever is attached what it left. With nobody
    # there, no task is started to do it.
    assert started == []
    assert session.closed == ["hello"]


@pytest.mark.anyio
async def test_a_put_that_raises_stops_the_run_and_is_raised(tmp_path: Path) -> None:
    session = _Session(tmp_path, events=("a", "b"))
    client = LocalSessionClient(session)

    class Refusing(_Collector[Any]):
        async def put(self, item: Any) -> None:
            raise RuntimeError("enough")

    events = Refusing()
    with pytest.raises(RuntimeError, match="enough"):
        await client.prompt("hello", events)

    assert session.closed == ["hello"]
    assert events.ended == ["RuntimeError: enough"]


@pytest.mark.anyio
async def test_a_sink_detached_while_its_put_fails_does_not_stop_the_others(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    client = LocalSessionClient(session)

    class DetachingThenFailing(_Collector[SessionEvent]):
        async def put(self, item: SessionEvent) -> None:
            await client.detach(self)
            raise RuntimeError("gone")

    failing = DetachingThenFailing()
    later: _Collector[SessionEvent] = _Collector()
    await client.attach(failing)
    await client.attach(later)

    await client.select_model(ModelChoice("other", "large"))

    assert failing.ended == [None]
    assert [type(event) for event in later.items] == [SessionStateChanged]


@pytest.mark.anyio
async def test_cancelling_the_prompt_closes_the_run(tmp_path: Path) -> None:
    session = _Session(tmp_path, events=("a", "b"))
    client = LocalSessionClient(session)
    reached = asyncio.Event()

    class Stalling(_Collector[Any]):
        async def put(self, item: Any) -> None:
            reached.set()
            await asyncio.Event().wait()

    events = Stalling()
    task = asyncio.ensure_future(client.prompt("hello", events))
    await reached.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert session.closed == ["hello"]
    assert events.ended == ["CancelledError: "]


@pytest.mark.anyio
async def test_handle_command_answers_with_the_message_worked_out(tmp_path: Path) -> None:
    result = await LocalSessionClient(_Session(tmp_path)).handle_command("/x")

    assert result.message == "ran /x"
    assert result.pending_message is None


@pytest.mark.anyio
async def test_set_provider_falls_back_for_a_session_with_no_say_in_persistence(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    client = LocalSessionClient(session)

    await client.set_provider("other", persist_default=False)

    assert session.provider_name == "other"


@pytest.mark.anyio
async def test_setting_a_label_sends_the_state_it_left(tmp_path: Path) -> None:
    session = _Session(tmp_path)

    @dataclass
    class Entry:
        timestamp: float

    def set_label(target_id: str, label: str | None) -> Entry:
        session.session_title = label  # type: ignore[attr-defined]
        return Entry(timestamp=1.0)

    session.set_label = set_label  # type: ignore[attr-defined]
    client = LocalSessionClient(session)
    changes: _Collector[SessionEvent] = _Collector()
    state = SessionState(await client.attach(changes))

    await client.set_label("e1", "named")
    for change in changes.items:
        state.apply(change)

    assert state.session_title == "named"


@pytest.mark.anyio
async def test_sessions_are_listed_by_scope_and_archived_through_the_manager(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    manager = _Manager([_Record("far", elsewhere), _Record("near", tmp_path)])
    session.session_manager = manager  # type: ignore[attr-defined]
    client = LocalSessionClient(session)

    assert [record.id for record in await client.list_sessions("local")] == ["near"]
    assert [record.id for record in await client.list_sessions("all")] == ["near", "far"]
    assert await client.list_sessions("archived") == ()
    assert await client.archive_session("near") is True
    assert manager.archived == ["near"]


@pytest.mark.anyio
async def test_a_coding_session_runs_through_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider = FakeProvider([[assistant_start(), assistant_done({"content": "hi there"})]])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )
    client = LocalSessionClient(session)
    changes: _Collector[SessionEvent] = _Collector()
    attachment = await client.attach(changes)
    state = SessionState(attachment)
    events: _Collector[Any] = _Collector()

    await client.prompt("hello", events)
    for change in changes.items:
        state.apply(change)

    assert attachment.messages == ()
    assert attachment.snapshot.capabilities >= {"cancel", "tree_choices", "new_session"}
    assert events.ended == [None]
    assert [event.type for event in events.items][-1] == "agent_settled"
    assert state.is_running is False
    assert state.session_stats.turn_count == 1
    assert client.workspace is session.workspace
    assert client.frontend_host is session.extension_runtime
    await client.aclose()
    assert changes.ended == [None]


@pytest.mark.anyio
async def test_a_resource_file_is_read_and_saved_where_the_resource_is(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("Project rules.\n")
    (tmp_path / "home.md").write_text("Home rules.\n")
    workspace = _CountingWorkspace(LocalWorkspace(project))
    session = _Session(
        cwd=project,
        context_files=(
            ProjectContextFile(str(project / "AGENTS.md"), "Project rules.", origin="workspace"),
            ProjectContextFile(str(tmp_path / "home.md"), "Home rules."),
        ),
    )
    session.workspace = workspace  # type: ignore[attr-defined]
    client = LocalSessionClient(session)

    in_project = await client.read_resource_file(str(project / "AGENTS.md"))
    await client.save_resource_file(str(project / "AGENTS.md"), b"New.\n", expected=in_project)
    at_home = await client.read_resource_file(str(tmp_path / "home.md"))
    await client.save_resource_file(str(tmp_path / "home.md"), b"New home.\n", expected=at_home)

    assert (in_project, at_home) == (b"Project rules.\n", b"Home rules.\n")
    assert (project / "AGENTS.md").read_text() == "New.\n"
    assert (tmp_path / "home.md").read_text() == "New home.\n"
    # Only the project's file went through the workspace.
    assert workspace.calls == [
        ("read_file", str(project / "AGENTS.md")),
        ("replace_file", str(project / "AGENTS.md")),
    ]
    with pytest.raises(FileChangedError):
        await client.save_resource_file(str(tmp_path / "home.md"), b"x", expected=at_home)
    await workspace.inner.aclose()


@pytest.mark.anyio
async def test_a_file_that_is_no_resource_of_the_session_is_refused(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("secret\n")
    client = LocalSessionClient(_Session(cwd=tmp_path))

    with pytest.raises(PermissionError, match="Not a resource"):
        await client.read_resource_file(str(tmp_path / "secret.txt"))
    with pytest.raises(PermissionError, match="Not a resource"):
        await client.save_resource_file(str(tmp_path / "secret.txt"), b"x", expected=b"secret\n")

    assert (tmp_path / "secret.txt").read_text() == "secret\n"


@pytest.mark.anyio
@pytest.mark.parametrize("trust", ["approve", "decline"])
async def test_theme_files_are_the_users_and_the_projects_read_through_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trust: TrustOverride
) -> None:
    isolate_home(monkeypatch, tmp_path)
    project = tmp_path / "project"
    for directory, name in ((tmp_path / ".tau", "mine"), (project / ".tau", "ours")):
        (directory / "themes").mkdir(parents=True)
        (directory / "themes" / f"{name}.json").write_text(f'{{"name": "{name}"}}')
    (project / ".tau" / "themes" / "notes.txt").write_text("not a theme")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=project,
            trust_override=trust,
        )
    )
    listed: list[str] = []
    list_dir = session.workspace.list_dir

    async def noting_list_dir(path: str) -> Any:
        listed.append(path)
        return await list_dir(path)

    monkeypatch.setattr(session.workspace, "list_dir", noting_list_dir)
    client = LocalSessionClient(session)

    files = await client.read_theme_files()

    # The project's come first: a theme of one name is the project's. A
    # project that is not trusted is not asked for any.
    trusted = trust == "approve"
    assert [(file.path.name, file.text) for file in files] == [
        *([("ours.json", '{"name": "ours"}')] if trusted else []),
        ("mine.json", '{"name": "mine"}'),
    ]
    assert listed == ([str(project / ".tau" / "themes")] if trusted else [])
    await client.aclose()


@pytest.mark.anyio
async def test_a_session_that_reads_no_themes_has_its_directories_read_on_the_host(
    tmp_path: Path,
) -> None:
    (tmp_path / "themes").mkdir()
    (tmp_path / "themes" / "bad.json").write_bytes(b"\xff")
    session = _Session(cwd=tmp_path)
    session.theme_dirs = (tmp_path / "themes", tmp_path / "missing")  # type: ignore[attr-defined]

    (file,) = await LocalSessionClient(session).read_theme_files()

    assert (file.path, file.text) == (tmp_path / "themes" / "bad.json", None)
    assert file.error is not None and "utf-8" in file.error


class _RecordingFrontend:
    """A frontend that notes what the session asks of it and answers by rote."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def notify(self, message: str, level: str = "info") -> None:
        self.calls.append(("notify", message, level))

    async def select(self, title: str, options: Any, *, timeout: float | None = None) -> str | None:
        self.calls.append(("select", title, tuple(options), timeout))
        return str(options[-1])

    async def confirm(self, title: str, message: str, *, timeout: float | None = None) -> bool:
        self.calls.append(("confirm", title, message, timeout))
        return True

    async def input(
        self, title: str, placeholder: str = "", *, timeout: float | None = None
    ) -> str | None:
        self.calls.append(("input", title, placeholder, timeout))
        return "typed"

    async def editor(
        self, title: str, prefill: str = "", *, timeout: float | None = None
    ) -> str | None:
        self.calls.append(("editor", title, prefill, timeout))
        return prefill + "!"

    def set_status(self, key: str, text: str | None) -> None:
        self.calls.append(("set_status", key, text))

    def set_widget(self, key: str, lines: Any, *, placement: str = "above_prompt") -> None:
        self.calls.append(("set_widget", key, lines, placement))

    def set_title(self, title: str) -> None:
        self.calls.append(("set_title", title))

    def set_editor_text(self, text: str) -> None:
        self.calls.append(("set_editor_text", text))


@pytest.mark.anyio
async def test_an_attached_frontend_is_asked_what_the_sessions_extensions_ask(
    tmp_path: Path,
) -> None:
    from tau_coding.extensions.runtime import ExtensionRuntime

    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    client = LocalSessionClient(session)
    frontend = _RecordingFrontend()
    assert runtime.ui.has_ui is False

    await client.attach_frontend(frontend)
    ui = runtime.ui

    assert ui.has_ui is True
    ui.notify("careful", "warning")
    assert await ui.select("Pick", ["a", "b"], timeout=1.5) == "b"
    assert await ui.confirm("Sure?", "really") is True
    assert await ui.input("Name", "hint") == "typed"
    assert await ui.editor("Message", "draft", timeout=2) == "draft!"
    ui.set_status("lint", None)
    ui.set_widget("todo", ["one"], placement="below_prompt")
    ui.set_title("review")
    ui.set_editor_text("/commit ")
    assert frontend.calls == [
        ("notify", "careful", "warning"),
        ("select", "Pick", ("a", "b"), 1.5),
        ("confirm", "Sure?", "really", None),
        ("input", "Name", "hint", None),
        ("editor", "Message", "draft", 2),
        ("set_status", "lint", None),
        ("set_widget", "todo", ["one"], "below_prompt"),
        ("set_title", "review"),
        ("set_editor_text", "/commit "),
    ]
    # Only data crosses: nothing of the frontend's toolkit can be mounted.
    assert ui.supports_components is False
    assert ui.supports_sidebar is False

    await client.attach_frontend(None)
    assert runtime.ui.has_ui is False
    assert await runtime.ui.editor("Message", "draft") is None


@pytest.mark.anyio
async def test_attaching_a_frontend_to_a_session_without_extensions_does_nothing(
    tmp_path: Path,
) -> None:
    await LocalSessionClient(_Session(tmp_path)).attach_frontend(_RecordingFrontend())


class _TwoWaySession(_Session):
    """A session that can hold a selection back, and can also commit one."""

    def __init__(self, cwd: Path) -> None:
        super().__init__(cwd)
        self.calls: list[tuple[str, Any]] = []

    def preview_model_choice(self, choice: ModelChoice) -> None:
        self.calls.append(("preview_model_choice", choice))

    def set_model_choice(self, choice: ModelChoice) -> None:
        self.calls.append(("set_model_choice", choice))

    def preview_thinking_level(self, level: str) -> str:
        self.calls.append(("preview_thinking_level", level))
        return level

    async def set_thinking_level(self, level: str) -> str:
        self.calls.append(("set_thinking_level", level))
        return level


@pytest.mark.anyio
async def test_a_selection_is_held_back_unless_the_caller_commits_it(tmp_path: Path) -> None:
    session = _TwoWaySession(tmp_path)
    client = LocalSessionClient(session)
    choice = ModelChoice("acme", "large")

    await client.select_model(choice)
    await client.select_model(choice, commit=True)
    await client.set_thinking_level("high")
    await client.set_thinking_level("high", commit=True)

    assert session.calls == [
        ("preview_model_choice", choice),
        ("set_model_choice", choice),
        ("preview_thinking_level", "high"),
        ("set_thinking_level", "high"),
    ]


@pytest.mark.anyio
async def test_a_model_nothing_describes_is_described_as_a_pi_client_expects(
    tmp_path: Path,
) -> None:
    client = LocalSessionClient(_Session(tmp_path))

    (info,) = await client.describe_models([ModelChoice("acme", "large")])

    assert (info.provider_name, info.model, info.name) == ("acme", "large", "large")
    assert (info.api, info.input, info.context_window) == ("openai-completions", ("text",), 1000)
    assert (
        client.snapshot().model_info
        == (await client.describe_models([ModelChoice("acme", "small")]))[0]
    )


@pytest.mark.anyio
async def test_a_session_is_found_by_its_id_or_by_its_file(tmp_path: Path) -> None:
    @dataclass
    class _Filed:
        id: str
        path: Path

    class _Index:
        records = [_Filed("s1", tmp_path / "one.jsonl")]

        def get_session(self, reference: str) -> _Filed | None:
            return next((r for r in self.records if r.id == reference), None)

        def list_sessions(self) -> list[_Filed]:
            return list(self.records)

    session = _Session(tmp_path)
    client = LocalSessionClient(session)
    with pytest.raises(ValueError, match="Session manager is not available"):
        await client.find_session("s1")
    session.session_manager = _Index()  # type: ignore[attr-defined]

    assert await client.find_session("s1") == "s1"
    assert await client.find_session(str(tmp_path / "one.jsonl")) == "s1"
    with pytest.raises(ValueError, match="Unknown session: nowhere"):
        await client.find_session("nowhere")


@pytest.mark.anyio
async def test_the_name_asked_for_after_the_first_run_reaches_an_attached_frontend(
    tmp_path: Path,
) -> None:
    from tau_agent.messages import AgentMessage, AssistantMessage, UserMessage
    from tau_coding.paths import TauPaths
    from tau_coding.session import SESSION_NAME_REQUEST
    from tau_coding.session_manager import SessionManager

    release = asyncio.Event()

    class Provider:
        def stream_response(self, **kwargs: Any) -> AsyncIterator[Any]:
            messages: list[AgentMessage] = kwargs["messages"]
            last = messages[-1]
            naming = isinstance(last, UserMessage) and last.text == SESSION_NAME_REQUEST

            async def iterator() -> AsyncIterator[Any]:
                yield assistant_start(model="fake")
                if naming:
                    await release.wait()
                text = "Named later" if naming else "Done"
                yield assistant_done(message=AssistantMessage(content=text))

            return iterator()

    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=Provider(),  # type: ignore[arg-type]
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
        )
    )
    client = LocalSessionClient(session)
    events: _Collector[SessionEvent] = _Collector()
    state = SessionState(await client.attach(events))
    try:
        await client.prompt("Hello", _Collector())
        for event in events.items:
            state.apply(event)
        assert state.session_title is None

        release.set()
        await session.wait_for_session_name()
        for _ in range(5):
            await asyncio.sleep(0)
        for event in events.items:
            state.apply(event)
        assert state.session_title == "Named later"
    finally:
        await client.aclose()


@pytest.mark.anyio
async def test_a_failure_publishing_the_session_name_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Session:
        async def wait_for_session_name(self) -> None:
            raise RuntimeError("naming broke")

    client = LocalSessionClient(Session())
    client._publish_session_name_when_ready()  # noqa: SLF001
    publisher = client._name_publisher  # noqa: SLF001
    assert publisher is not None

    with caplog.at_level("ERROR", logger="tau_coding.local_session_client"):
        await asyncio.wait({publisher})

    assert publisher.exception() is None
    assert "Could not publish the session name" in caplog.text
