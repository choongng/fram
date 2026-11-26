"""Child sessions: what `LoopAPI.start_child` and `resume_child` promise."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import pytest

import tau_coding.child_sessions as child_sessions_module
import tau_coding.session as coding_session_module
from pi_event_helpers import assistant_done, assistant_start, text_delta, tool_call_end
from tau_agent.events import AgentStartEvent, MessageEndEvent, ToolExecutionStartEvent
from tau_agent.messages import (
    AssistantMessage,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from tau_agent.session import JsonlSessionStorage
from tau_agent.tools import AgentTool, AgentToolResult
from tau_ai import FakeProvider
from tau_ai.events import AssistantMessageEvent
from tau_coding.child_sessions import CHILD_EVENT_BUFFER, ChildHandle, ChildLaunch
from tau_coding.events import AgentSettledEvent, SessionAgentEndEvent
from tau_coding.extensions import (
    ChildLoad,
    ChildSpec,
    DynamicProvider,
    LoopAPI,
    ProviderModel,
    current_child_load,
)
from tau_coding.paths import TauPaths
from tau_coding.provider_config import (
    OpenAICompatibleProviderConfig,
    ProviderSettings,
    save_provider_settings,
)
from tau_coding.reasoning_guard import ReasoningGuardSetting
from tau_coding.resources import TauResourcePaths
from tau_coding.session import CodingSession, CodingSessionConfig
from tau_coding.session_manager import SessionManager
from tau_coding.thinking import THINKING_LEVELS
from tau_exec.bash_tool import bash_tool_spec, restate_default_timeout
from tau_exec.testing import FakeExecResult, FakeWorkspace
from tau_exec.workspace import ExecSpec

pytestmark = pytest.mark.anyio

EXPOSE_API = """
def setup_loop(tau):
    tau.events.on("child-api", lambda sink: sink.append(tau))
"""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class ScriptedProvider(FakeProvider):
    """A fake provider a dynamic provider can hand out: one per model, reused."""

    async def aclose(self) -> None:
        pass


class RaisingProvider(ScriptedProvider):
    def stream_response(self, **kwargs: object) -> AsyncIterator[AssistantMessageEvent]:
        raise RuntimeError("the model is on fire")


def _reply(text: str, *, usage: Usage | None = None) -> list[AssistantMessageEvent]:
    message = AssistantMessage(content=text, usage=usage or Usage(input=3, output=2))
    return [assistant_start(), text_delta(text), assistant_done(message)]


def _call(tool: str, arguments: dict[str, object], call_id: str = "call-1") -> list:
    call = ToolCall(id=call_id, name=tool, arguments=arguments)
    message = AssistantMessage(content=[call], usage=Usage(input=1, output=1))
    return [assistant_start(), tool_call_end(call), assistant_done(message, "toolUse")]


async def _parent(
    tmp_path: Path,
    models: dict[str, ScriptedProvider],
    workspace: FakeWorkspace | None = None,
    **overrides: object,
) -> tuple[CodingSession, LoopAPI]:
    extensions = tmp_path / "home-tau" / "extensions"
    extensions.mkdir(parents=True, exist_ok=True)
    (extensions / "expose.py").write_text(EXPOSE_API)
    values: dict[str, object] = {
        "provider": FakeProvider([]),
        "model": "fake",
        "system": "You are Tau.",
        "storage": JsonlSessionStorage(tmp_path / "parent.jsonl"),
        "cwd": tmp_path,
        "workspace": workspace or FakeWorkspace(forkable=True),
        "resource_paths": TauResourcePaths(
            root=tmp_path / "home-tau", cwd=tmp_path, agents_root=tmp_path / "home-agents"
        ),
    }
    values.update(overrides)
    session = await CodingSession.load(CodingSessionConfig(**values))  # type: ignore[arg-type]
    return session, _api(session, models)


def _api(session: CodingSession, models: dict[str, ScriptedProvider]) -> LoopAPI:
    """Offer `models` as provider ``scripted``, and return the extension API."""
    session.extension_runtime.provider_registry.register(
        "test-children",
        DynamicProvider(
            id="scripted",
            display_name="Scripted",
            models=tuple(ProviderModel(name) for name in models),
            runtime_factory=lambda context, model: models[model.id],
        ),
    )
    sink: list[LoopAPI] = []
    session.extension_runtime.bus_emit("child-api", sink)
    [api] = sink
    return api


async def _tool_started(handle: ChildHandle) -> None:
    """Read the child's events until a tool starts; fail if none does soon."""

    async def read() -> None:
        async for event in handle.events:
            if isinstance(event, ToolExecutionStartEvent):
                return
        raise AssertionError("the child's events ended before a tool started")

    await asyncio.wait_for(read(), 10)


def _spec(prompt: str, model: str = "m1", **fields: object) -> ChildSpec:
    return ChildSpec(prompt=prompt, provider="scripted", model=model, **fields)  # type: ignore[arg-type]


def _texts(messages: list) -> list[str]:
    return [message.text for message in messages if hasattr(message, "text")]


async def test_a_child_runs_to_its_final_text_and_usage(tmp_path: Path) -> None:
    child = ScriptedProvider([_reply("done", usage=Usage(input=10, output=4))])
    parent, api = await _parent(tmp_path, {"m1": child})

    handle = await api.start_child(_spec("count the files", append_system_prompt="Be brief."))
    result = await handle.wait()

    assert result.child_id == handle.id
    assert (result.final_text, result.stop_reason, result.error) == ("done", "stop", None)
    assert (result.usage.input, result.usage.output) == (10, 4)
    [(model, system, messages, _tools)] = child.calls
    assert model == "m1"
    assert "Be brief." in system
    assert _texts(messages) == ["count the files"]
    path = Path(result.session_path)
    assert path == (
        parent.extension_runtime.paths.project_session_dir(parent.cwd)
        / "children"
        / f"{handle.id}.jsonl"
    )
    assert path.exists()
    [record] = parent.read_custom_entries("tau:child")
    assert (record["id"], record["path"], record["model"]) == (handle.id, str(path), "m1")
    json.dumps(record)
    await parent.aclose()


async def test_events_come_in_order_and_end_with_the_run(tmp_path: Path) -> None:
    parent, api = await _parent(tmp_path, {"m1": ScriptedProvider([_reply("hello")])})

    handle = await api.start_child(_spec("hi"))
    await handle.wait()
    # Read only after the run ended: every event was kept for the late reader.
    events = [event async for event in handle.events]

    assert isinstance(events[0], AgentStartEvent)
    assert isinstance(events[-1], AgentSettledEvent)
    assert isinstance(events[-2], SessionAgentEndEvent)
    ends = [event.message for event in events if isinstance(event, MessageEndEvent)]
    assert [type(message) for message in ends] == [UserMessage, AssistantMessage]
    assert ends[-1].text == "hello"
    assert handle.dropped_events == 0
    for event in events:
        event.model_dump_json()
    await parent.aclose()


async def test_unread_events_past_the_buffer_are_dropped_oldest_first(tmp_path: Path) -> None:
    deltas = [text_delta("x") for _ in range(CHILD_EVENT_BUFFER + 50)]
    final = AssistantMessage(content="x" * len(deltas))
    stream = [assistant_start(), *deltas, assistant_done(final)]
    parent, api = await _parent(tmp_path, {"m1": ScriptedProvider([stream])})

    handle = await api.start_child(_spec("talk"))
    result = await handle.wait()
    events = [event async for event in handle.events]

    assert result.stop_reason == "stop"
    assert len(events) == CHILD_EVENT_BUFFER
    assert handle.dropped_events > 0
    assert result.dropped_events == handle.dropped_events
    assert isinstance(events[-1], AgentSettledEvent)
    await parent.aclose()


async def test_steering_reaches_the_childs_next_turn(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    child = ScriptedProvider([_call("bash", {"command": "make"}), _reply("steered")])
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)
    handles: list[ChildHandle] = []

    def make(spec: object) -> FakeExecResult:
        assert handles[0].steer("use ninja instead")
        return FakeExecResult(output=b"built\n")

    workspace.script("make", make)
    handles.append(await api.start_child(_spec("build it")))
    result = await handles[0].wait()

    assert result.final_text == "steered"
    last_turn = child.calls[-1][2]
    assert isinstance(last_turn[-2], ToolResultMessage)
    assert _texts(last_turn)[-1] == "use ninja instead"
    assert not handles[0].steer("too late")
    await parent.aclose()


async def test_cancel_during_a_tool_ends_the_child_cleanly(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    workspace.script("sleep 1000", hangs=True)
    child = ScriptedProvider([_call("bash", {"command": "sleep 1000"}), _reply("never")])
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    handle = await api.start_child(_spec("wait"))
    await _tool_started(handle)
    handle.cancel()
    result = await asyncio.wait_for(handle.wait(), 10)

    assert result.stop_reason == "aborted"
    assert result.final_text == ""
    assert len(child.calls) == 1
    assert handle.done
    # The parent is untouched and its children's registry is empty again.
    assert parent.read_custom_entries("tau:child")[0]["id"] == handle.id
    assert not parent._children._live and not parent._children._loading
    await parent.aclose()


async def test_a_child_saves_no_provider_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It runs with its parent's settings; what it chooses lasts for its run.
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    monkeypatch.setattr(
        coding_session_module, "create_model_provider", lambda p, **k: ScriptedProvider([])
    )
    home = TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "home-agents")
    saved = home.home / "providers.json"
    parent, api = await _parent(
        tmp_path,
        {"m1": ScriptedProvider([_reply("ok")])},
        model="small",
        provider_name="main",
        provider_settings=_configured("main"),
        resource_paths=TauResourcePaths(
            root=home.home, cwd=tmp_path, agents_root=home.agents_home, paths=home
        ),
    )
    handle = await api.start_child(ChildSpec(prompt="look", provider="main", model="small"))
    await handle.wait()

    await handle._session.set_thinking_level("high")
    assert not saved.exists()
    # The same choice in the parent is saved.
    await parent.set_thinking_level("high")
    assert saved.exists()
    await parent.aclose()


async def test_max_turns_and_allowed_tool_names_hold(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    workspace.script("ls", output="a\n")
    child = ScriptedProvider(
        [
            _call("bash", {"command": "ls"}),
            _call("bash", {"command": "ls"}, "call-2"),
            _reply("report"),
        ]
    )
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    handle = await api.start_child(
        _spec("look", max_turns=1, allowed_tool_names=frozenset({"bash", "read"}))
    )
    result = await handle.wait()

    tool_names = {tool.name for tool in child.calls[0][3]}
    assert tool_names == {"bash", "read"}
    # One turn, then the report turn the cap allows, whose tool call is not run.
    assert len(child.calls) == 2
    assert [spec.command for spec in workspace.exec_calls] == ["ls"]
    assert result.stop_reason == "toolUse"
    await parent.aclose()


async def test_a_dropped_child_resumes_from_its_file(tmp_path: Path) -> None:
    child = ScriptedProvider([_reply("first answer"), _reply("second answer")])
    parent, api = await _parent(tmp_path, {"m1": child})

    handle = await api.start_child(_spec("first question", max_turns=3))
    child_id = handle.id
    await handle.wait()
    del handle

    resumed = await api.resume_child(child_id, "second question")
    result = await resumed.wait()

    assert resumed.id == child_id
    assert result.final_text == "second answer"
    assert _texts(child.calls[-1][2]) == ["first question", "first answer", "second question"]
    lines = Path(result.session_path).read_text().splitlines()
    assert sum('"second answer"' in line for line in lines) == 1
    with pytest.raises(ValueError, match="no child session"):
        await api.resume_child("not-a-child", "hello")
    await parent.aclose()


async def test_a_child_resumes_after_the_parent_is_loaded_again(tmp_path: Path) -> None:
    child = ScriptedProvider([_reply("first answer"), _reply("second answer")])
    parent, api = await _parent(tmp_path, {"m1": child})
    handle = await api.start_child(_spec("first question"))
    await handle.wait()
    await parent.aclose()

    again, api = await _parent(tmp_path, {"m1": child})
    result = await (await api.resume_child(handle.id, "second question")).wait()

    assert result.final_text == "second answer"
    assert _texts(child.calls[-1][2]) == ["first question", "first answer", "second question"]
    await again.aclose()


async def test_two_children_run_at_once(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    started: list[str] = []

    def blocking(name: str):
        def handler(spec: object) -> FakeExecResult:
            started.append(name)
            return FakeExecResult(output=name.encode())

        return handler

    workspace.script("one", blocking("one"))
    workspace.script("two", blocking("two"))
    parent, api = await _parent(
        tmp_path,
        {
            "m1": ScriptedProvider([_call("bash", {"command": "one"}), _reply("one done")]),
            "m2": ScriptedProvider([_call("bash", {"command": "two"}), _reply("two done")]),
        },
        workspace,
    )

    first = await api.start_child(_spec("first", "m1"))
    second = await api.start_child(_spec("second", "m2"))
    results = await asyncio.wait_for(asyncio.gather(first.wait(), second.wait()), 10)

    assert first.id != second.id
    assert [result.final_text for result in results] == ["one done", "two done"]
    assert sorted(started) == ["one", "two"]
    assert len(parent.read_custom_entries("tau:child")) == 2
    await parent.aclose()


async def test_closing_the_parent_cancels_its_live_children(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    workspace.script("sleep 1000", hangs=True)
    child = ScriptedProvider([_call("bash", {"command": "sleep 1000"}), _reply("never")])
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    handle = await api.start_child(_spec("wait"))
    await _tool_started(handle)
    await asyncio.wait_for(parent.aclose(), 15)

    assert handle.done
    result = await handle.wait()
    assert result.stop_reason == "aborted"
    assert len(child.calls) == 1


async def test_reloading_the_parent_cancels_its_live_children(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    workspace.script("sleep 1000", hangs=True)
    child = ScriptedProvider([_call("bash", {"command": "sleep 1000"}), _reply("resumed")])
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    handle = await api.start_child(_spec("wait"))
    await _tool_started(handle)
    await asyncio.wait_for(parent.reload(), 15)

    assert handle.done
    assert (await handle.wait()).stop_reason == "aborted"
    fresh = _api(parent, {"m1": child})
    assert (await (await fresh.resume_child(handle.id, "go on")).wait()).final_text == "resumed"
    await parent.aclose()


async def _move(parent: CodingSession, manager: SessionManager, how: str) -> None:
    """Move `parent` to another session, by `/new` or by `/resume`."""
    if how == "new":
        await parent.new_session()
        return
    other = manager.create_session(cwd=parent.cwd, model="fake", title="Other")
    Path(other.path).parent.mkdir(parents=True, exist_ok=True)
    await parent.resume(other.id)


@pytest.mark.parametrize("how", ["new", "resume"])
async def test_moving_the_parent_to_another_session_cancels_its_live_children(
    tmp_path: Path, how: str
) -> None:
    workspace = FakeWorkspace(forkable=True)
    workspace.script("sleep 1000", hangs=True)
    child = ScriptedProvider([_call("bash", {"command": "sleep 1000"}), _reply("never")])
    manager = SessionManager(TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "agents"))
    record = manager.create_session(cwd=tmp_path, model="fake", title="Parent")
    parent, api = await _parent(
        tmp_path,
        {"m1": child},
        workspace,
        storage=JsonlSessionStorage(record.path),
        session_id=record.id,
        session_manager=manager,
    )

    handle = await api.start_child(_spec("wait"))
    await _tool_started(handle)
    await asyncio.wait_for(_move(parent, manager, how), 15)

    assert handle.done
    assert (await handle.wait()).stop_reason == "aborted"
    await parent.aclose()


START_ON_SESSION_START = """
import child_gate
from tau_coding.extensions import ChildSpec

def setup_loop(tau):
    async def started(event, ctx):
        if event.reason in ("new", "resume"):
            child_gate.handles.append(await tau.start_child(ChildSpec(prompt="wait")))
    tau.on("session_start", started)
"""


@pytest.mark.parametrize("how", ["new", "resume"])
async def test_a_child_started_as_the_parent_moves_closes_with_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    # The handler runs in the session the parent moves to, before the parent
    # adopts it; the child is the parent's all the same.
    gate = types.ModuleType("child_gate")
    gate.handles = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "child_gate", gate)
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    workspace = FakeWorkspace(forkable=True)
    workspace.script("sleep 1000", hangs=True)
    child = ScriptedProvider([_call("bash", {"command": "sleep 1000"}), _reply("never")])
    monkeypatch.setattr(
        coding_session_module, "create_model_provider", lambda *args, **kwargs: child
    )
    _extension(tmp_path, "start_on_move", START_ON_SESSION_START)
    settings = ProviderSettings(
        default_provider="main",
        providers=(
            OpenAICompatibleProviderConfig(
                name="main",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("fake",),
                default_model="fake",
                thinking_levels=THINKING_LEVELS,
            ),
        ),
    )
    manager = SessionManager(TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "agents"))
    record = manager.create_session(
        cwd=tmp_path, model="fake", title="Parent", provider_name="main"
    )
    parent, _ = await _parent(
        tmp_path,
        {},
        workspace,
        provider_name="main",
        provider_settings=settings,
        storage=JsonlSessionStorage(record.path),
        session_id=record.id,
        session_manager=manager,
    )

    await asyncio.wait_for(_move(parent, manager, how), 15)
    [handle] = gate.handles  # type: ignore[attr-defined]
    await _tool_started(handle)
    await asyncio.wait_for(parent.aclose(), 15)

    assert handle.done
    assert (await handle.wait()).stop_reason == "aborted"


async def test_a_raising_child_ends_with_an_error_and_the_parent_goes_on(
    tmp_path: Path,
) -> None:
    parent, api = await _parent(
        tmp_path,
        {"bad": RaisingProvider([]), "m1": ScriptedProvider([_reply("fine")])},
    )

    bad = await (await api.start_child(_spec("explode", "bad"))).wait()
    good = await (await api.start_child(_spec("calm", "m1"))).wait()

    assert bad.stop_reason == "error"
    assert bad.error is not None and "the model is on fire" in bad.error
    assert (good.stop_reason, good.final_text) == ("stop", "fine")
    await parent.aclose()


async def test_a_worktree_child_runs_in_its_fork(tmp_path: Path) -> None:
    workspace = FakeWorkspace({"README.md": "hello\n"}, forkable=True)
    child = ScriptedProvider(
        [_call("write", {"path": "notes.txt", "content": "from the child\n"}), _reply("wrote")]
    )
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    handle = await api.start_child(_spec("write notes", fork="worktree"))
    result = await handle.wait()

    [fork] = workspace.forks
    assert fork.label == handle.id
    assert fork.concluded is not None and fork.concluded.has_changes
    assert result.fork_ref == fork.concluded.ref
    assert workspace.fork_refs[result.fork_ref]["notes.txt"] == b"from the child\n"
    with pytest.raises(FileNotFoundError):
        workspace.file_bytes("notes.txt")
    with pytest.raises(ValueError, match="worktree"):
        await api.resume_child(handle.id, "more")
    await parent.aclose()


def test_a_spec_is_plain_checked_data() -> None:
    with pytest.raises(ValueError):
        ChildSpec(prompt="x", cwd="/tmp", fork="worktree")
    with pytest.raises(ValueError):
        ChildSpec(prompt="x", max_turns=0)
    with pytest.raises(ValueError):
        ChildSpec(prompt="x", fork="clone")  # type: ignore[arg-type]


# -- what a child's extensions can know ------------------------------------

LAUNCH_PROBE = """
import json


def setup_loop(tau):
    if tau.launch_data is not None:
        # Changing one copy changes nothing another reader sees.
        tau.launch_data["probe"]["role"] = "changed"
    seen = {"data": tau.launch_data, "parent": tau.context.parent_session_id}
    tau.add_prompt_section("Launch", json.dumps(seen, sort_keys=True))

    def started(event, ctx):
        tau.set_prompt_section("Started", "session_start: " + event.reason)

    tau.on("session_start", started)
"""

OWN_TOOL_ENV = """
def setup_loop(tau):
    tau.set_tool_env("C", "own")
    tau.set_tool_env("D", "own")
"""


def _extension(tmp_path: Path, name: str, source: str) -> None:
    extensions = tmp_path / "home-tau" / "extensions"
    extensions.mkdir(parents=True, exist_ok=True)
    (extensions / f"{name}.py").write_text(source)


def _probe(workspace: FakeWorkspace, command: str) -> list[ExecSpec]:
    """Script `command`, and return the list each run of it is recorded in."""
    seen: list[ExecSpec] = []

    def handler(spec: ExecSpec) -> FakeExecResult:
        seen.append(spec)
        return FakeExecResult(output=b"ok\n")

    workspace.script(command, handler)
    return seen


async def test_launch_data_is_read_in_the_childs_setup_loop_and_none_at_top_level(
    tmp_path: Path,
) -> None:
    _extension(tmp_path, "probe", LAUNCH_PROBE)
    child = ScriptedProvider([_reply("one"), _reply("two")])
    # The parent builds its system prompt, so that it carries the probe's section.
    parent, api = await _parent(tmp_path, {"m1": child}, session_id="parent-id", system=None)
    data = {"probe": {"role": "reviewer", "scope": ["src/"]}}

    handle = await api.start_child(_spec("look", data=data))
    await handle.wait()
    resumed = await (await api.resume_child(handle.id, "again")).wait()

    expected = json.dumps({"data": data, "parent": "parent-id"}, sort_keys=True)
    assert expected in child.calls[0][1]
    # A resumed child is told what it was launched with.
    assert resumed.final_text == "two"
    assert expected in child.calls[1][1]
    assert api.launch_data is None
    assert api.context.parent_session_id is None
    top_level = json.dumps({"data": None, "parent": None}, sort_keys=True)
    assert top_level in api.context.system_prompt
    with pytest.raises(ValueError, match="JSON"):
        _spec("x", data={"not": object()})
    await parent.aclose()


LOAD_PROBE = """
import asyncio
import sys

from tau_coding.extensions import current_child_load


def setup_loop(tau):
    seen = sys.modules["child_load_probe"].seen
    seen.append(("setup", current_child_load()))

    async def later():
        seen.append(("started", current_child_load()))

    asyncio.get_running_loop().create_task(later())
"""


async def test_current_child_load_names_the_child_in_its_load_task_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = types.ModuleType("child_load_probe")
    probe.seen = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "child_load_probe", probe)
    _extension(tmp_path, "load_probe", LOAD_PROBE)
    child = ScriptedProvider([_reply("one"), _reply("two")])
    parent, api = await _parent(tmp_path, {"m1": child}, session_id="parent-id")
    seen: list[tuple[str, ChildLoad | None]] = probe.seen  # type: ignore[attr-defined]
    # The parent's own load is no child's.
    assert seen[0] == ("setup", None)
    seen.clear()

    handle = await api.start_child(_spec("look"))
    await handle.wait()
    await (await api.resume_child(handle.id, "again")).wait()
    await asyncio.sleep(0)

    expected = ChildLoad(parent_session_id="parent-id", child_id=handle.id)
    assert sorted(seen, key=lambda item: item[0]) == [
        ("setup", expected),
        ("setup", expected),
        ("started", None),
        ("started", None),
    ]
    assert current_child_load() is None
    await parent.aclose()


async def test_a_child_inherits_the_parents_tool_env_and_its_spec_wins(tmp_path: Path) -> None:
    _extension(tmp_path, "own_env", OWN_TOOL_ENV)
    workspace = FakeWorkspace(forkable=True)
    seen = _probe(workspace, "env-probe")
    child = ScriptedProvider([_call("bash", {"command": "env-probe"}), _reply("done")])
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)
    api.set_tool_env("A", "parent")
    api.set_tool_env("B", "parent")
    api.set_tool_env("D", "parent")

    handle = await api.start_child(_spec("env", tool_env={"B": "spec", "C": "spec"}))
    await handle.wait()

    [spec] = seen
    assert spec.env is not None
    assert {name: spec.env[name] for name in "ABCD"} == {
        "A": "parent",
        "B": "spec",
        "C": "spec",
        "D": "own",
    }
    await parent.aclose()


async def test_a_session_built_without_start_child_does_not_inherit_tool_env(
    tmp_path: Path,
) -> None:
    # How tau-subagents builds a child: `CodingSession.load` on the parent's
    # executor. It is unchanged, and sees none of the parent's tool env.
    workspace = FakeWorkspace(forkable=True)
    seen = _probe(workspace, "env-probe")
    parent, api = await _parent(tmp_path, {}, workspace)
    api.set_tool_env("A", "parent")
    child = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "subagent.jsonl"),
            cwd=tmp_path,
            executor=parent.executor,
            workspace=parent.workspace,
            extensions_enabled=False,
            resource_paths=TauResourcePaths(
                root=tmp_path / "home-tau", cwd=tmp_path, agents_root=tmp_path / "home-agents"
            ),
        )
    )

    bash = next(tool for tool in child.tools if tool.name == "bash")
    await bash.execute("call-1", {"command": "env-probe"})

    [spec] = seen
    assert "A" not in (spec.env or {})
    assert child.extension_runtime.launch is None
    await child.aclose()
    await parent.aclose()


async def test_bash_timeout_and_reasoning_guard_are_set_per_child(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    first_runs = _probe(workspace, "probe-one")
    second_runs = _probe(workspace, "probe-two")
    parent, api = await _parent(
        tmp_path,
        {
            "m1": ScriptedProvider([_call("bash", {"command": "probe-one"}), _reply("one")]),
            "m2": ScriptedProvider(
                [
                    _call("bash", {"command": "probe-two"}),
                    _call("bash", {"command": "probe-two", "timeout": 3}, "call-2"),
                    _reply("two"),
                ]
            ),
        },
        workspace,
    )

    first = await api.start_child(_spec("one", "m1", bash_timeout=7, reasoning_guard="off"))
    second = await api.start_child(_spec("two", "m2", bash_timeout=42, reasoning_guard="1234"))
    await asyncio.gather(first.wait(), second.wait())

    assert [spec.timeout for spec in first_runs] == [7.0]
    # A call that names its timeout keeps it.
    assert [spec.timeout for spec in second_runs] == [42.0, 3.0]
    assert first._session.reasoning_guard == ReasoningGuardSetting(enabled=False)
    assert second._session.reasoning_guard == ReasoningGuardSetting(chars=1234)
    with pytest.raises(ValueError):
        _spec("x", reasoning_guard="sometimes")
    with pytest.raises(ValueError):
        _spec("x", bash_timeout=0)
    await parent.aclose()


async def test_a_child_inherits_the_parents_bash_timeout_and_reasoning_guard(
    tmp_path: Path,
) -> None:
    workspace = FakeWorkspace(forkable=True)
    runs = _probe(workspace, "probe")
    parent, api = await _parent(
        tmp_path,
        {"m1": ScriptedProvider([_call("bash", {"command": "probe"}), _reply("done")])},
        workspace,
        bash_timeout=11.0,
        reasoning_guard=ReasoningGuardSetting(chars=99),
    )

    handle = await api.start_child(_spec("probe"))
    await handle.wait()

    assert [spec.timeout for spec in runs] == [11.0]
    assert handle._session.reasoning_guard == ReasoningGuardSetting(chars=99)
    await parent.aclose()


async def test_the_parents_bash_timeout_survives_its_resume(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    runs = _probe(workspace, "probe")
    manager = SessionManager(TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "agents"))
    record = manager.create_session(cwd=tmp_path, model="fake", title="Parent")
    other = manager.create_session(cwd=tmp_path, model="fake", title="Other")
    Path(other.path).parent.mkdir(parents=True, exist_ok=True)
    parent, _ = await _parent(
        tmp_path,
        {},
        workspace,
        bash_timeout=11.0,
        storage=JsonlSessionStorage(record.path),
        session_id=record.id,
        session_manager=manager,
    )

    await parent.resume(other.id)
    api = _api(
        parent, {"m1": ScriptedProvider([_call("bash", {"command": "probe"}), _reply("ok")])}
    )
    bash = next(tool for tool in parent.tools if tool.name == "bash")
    await (await api.start_child(_spec("probe"))).wait()

    assert "11 seconds" in bash.description
    assert [spec.timeout for spec in runs] == [11.0]
    await parent.aclose()


async def test_session_start_is_sent_with_child_only_when_asked_for(tmp_path: Path) -> None:
    _extension(tmp_path, "probe", LAUNCH_PROBE)
    plain = ScriptedProvider([_reply("plain")])
    started = ScriptedProvider([_reply("started")])
    parent, api = await _parent(tmp_path, {"plain": plain, "started": started})

    await (await api.start_child(_spec("a", "plain"))).wait()
    await (await api.start_child(_spec("b", "started", session_start=True))).wait()

    assert "session_start:" not in plain.calls[0][1]
    assert "session_start: child" in started.calls[0][1]
    await parent.aclose()


async def test_a_child_naming_no_model_runs_on_the_parents_configured_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The parent's provider comes from its provider settings, as a configured one does;
    # only the HTTP client at the end of that path is replaced.
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    made: list[tuple[str, str, object]] = []
    child = ScriptedProvider([_reply("from main")])

    def create(provider: object, **kwargs: object) -> ScriptedProvider:
        made.append((getattr(provider, "name", ""), str(kwargs["model"]), kwargs["thinking_level"]))
        return child

    monkeypatch.setattr(coding_session_module, "create_model_provider", create)
    settings = ProviderSettings(
        providers=(
            OpenAICompatibleProviderConfig(
                name="main",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("big", "small"),
                default_model="big",
            ),
        )
    )
    parent, api = await _parent(
        tmp_path,
        {},
        model="small",
        provider_name="main",
        provider_settings=settings,
    )

    handle = await api.start_child(ChildSpec(prompt="hello"))
    result = await handle.wait()

    assert result.final_text == "from main"
    assert made[-1] == ("main", "small", parent.thinking_level)
    assert child.calls[0][0] == "small"
    [record] = parent.read_custom_entries("tau:child")
    assert (record["provider"], record["model"]) == ("main", "small")
    assert record["thinking"] is None
    await parent.aclose()


def _configured(*names: str) -> ProviderSettings:
    """Settings with an OpenAI-compatible provider of each of `names`."""
    return ProviderSettings(
        default_provider=names[0],
        providers=tuple(
            OpenAICompatibleProviderConfig(
                name=name,
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("big", "small"),
                default_model="big",
                thinking_levels=THINKING_LEVELS,
            )
            for name in names
        ),
    )


async def test_a_child_gets_the_provider_settings_the_parent_has_reloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    child = ScriptedProvider([_reply("from other")])
    monkeypatch.setattr(coding_session_module, "create_model_provider", lambda p, **k: child)
    home = TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "home-agents")
    save_provider_settings(_configured("main"), home)
    parent, api = await _parent(
        tmp_path,
        {},
        model="small",
        provider_name="main",
        provider_settings=_configured("main"),
        resource_paths=TauResourcePaths(
            root=home.home, cwd=tmp_path, agents_root=home.agents_home, paths=home
        ),
    )

    save_provider_settings(_configured("main", "other"), home)
    parent.reload_provider_settings()
    handle = await api.start_child(ChildSpec(prompt="hello", provider="other", model="big"))
    result = await handle.wait()

    assert result.final_text == "from other"
    settings = handle._session._provider_settings
    assert settings is not None
    assert [config.name for config in settings.providers] == ["main", "other"]
    await parent.aclose()


async def test_the_first_reply_and_a_tool_turn_are_summed_into_the_usage(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    workspace.script("ls", output="a\n")
    child = ScriptedProvider(
        [_call("bash", {"command": "ls"}), _reply("done", usage=Usage(input=10, output=4))]
    )
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    result = await (await api.start_child(_spec("look"))).wait()

    assert (result.usage.input, result.usage.output) == (11, 5)
    await parent.aclose()


async def test_a_child_shares_its_parents_trust_decision(tmp_path: Path) -> None:
    for decision, trusted in (("approve", True), ("decline", False)):
        root = tmp_path / decision
        root.mkdir()
        parent, api = await _parent(
            root, {"m1": ScriptedProvider([_reply("ok")])}, trust_override=decision
        )
        handle = await api.start_child(_spec("look"))
        resolution = handle._session.project_trust_resolution
        await handle.wait()

        assert resolution is not None and resolution.trusted is trusted
        await parent.aclose()


async def test_a_cwd_child_gets_a_workspace_of_its_own(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    parent, api = await _parent(tmp_path, {"m1": ScriptedProvider([_reply("ok")])})

    handle = await api.start_child(_spec("look", cwd=str(other)))
    session = handle._session
    await handle.wait()

    assert session.workspace is not parent.workspace
    assert session.executor is not parent.executor
    assert Path(session.cwd) == other
    await parent.aclose()


async def test_a_cancelled_run_that_also_raises_is_aborted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handles: list[ChildHandle] = []

    async def cancel_then_raise(
        self: CodingSession, content: str, **kwargs: object
    ) -> AsyncIterator[object]:
        # Only the child prompts here; the parent is never run.
        while not handles:
            await asyncio.sleep(0)
        handles[0].cancel()
        raise RuntimeError("raised while cancelling")
        yield  # an async generator, as `prompt` is

    monkeypatch.setattr(CodingSession, "prompt", cancel_then_raise)
    parent, api = await _parent(tmp_path, {"m1": ScriptedProvider([_reply("never")])})
    handles.append(await api.start_child(_spec("go")))
    result = await handles[0].wait()

    assert result.stop_reason == "aborted"
    assert result.error is not None and "raised while cancelling" in result.error
    await parent.aclose()


async def test_resuming_a_child_whose_file_is_gone_raises(tmp_path: Path) -> None:
    child = ScriptedProvider([_reply("first"), _reply("never")])
    parent, api = await _parent(tmp_path, {"m1": child})
    result = await (await api.start_child(_spec("look"))).wait()
    Path(result.session_path).unlink()

    with pytest.raises(FileNotFoundError, match="no session file"):
        await api.resume_child(result.child_id, "again")
    assert len(child.calls) == 1
    await parent.aclose()


# -- one id, one run; nothing outlives the parent ----------------------------

HOLD_INPUT = """
import child_gate


def setup_loop(tau):
    async def held(event, ctx):
        await child_gate.hold()

    tau.on("input", held)
"""

START_AT_SHUTDOWN = """
import child_gate
from tau_coding.extensions import ChildSpec


def setup_loop(tau):
    async def closing(event, ctx):
        try:
            await tau.start_child(ChildSpec(prompt="late", provider="scripted", model="m1"))
        except RuntimeError as exc:
            child_gate.refused.append(str(exc))

    tau.on("session_shutdown", closing)
"""


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A module the tests' extensions import, to share state with the test."""
    module = types.ModuleType("child_gate")
    monkeypatch.setitem(sys.modules, "child_gate", module)
    return module


def _holding(gate: types.ModuleType) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold each child's prompt in an `input` hook: set `entered`, wait on `release`."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        entered.set()
        await release.wait()

    gate.hold = hold
    return entered, release


class ClosingProvider(ScriptedProvider):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


def _gate_child_loads(
    monkeypatch: pytest.MonkeyPatch, before: Callable[[], Awaitable[None]]
) -> None:
    """Run `before` as each child's `CodingSession.load` begins."""
    original = CodingSession.load.__func__  # type: ignore[attr-defined]

    async def load(cls: type[CodingSession], config: CodingSessionConfig) -> CodingSession:
        # A child owns the provider made for it; the parent here does not.
        if config.owns_initial_provider:
            await before()
        return await original(cls, config)

    monkeypatch.setattr(CodingSession, "load", classmethod(load))


async def test_two_resumes_of_one_child_cannot_both_run(
    tmp_path: Path, gate: types.ModuleType
) -> None:
    child = ScriptedProvider([_reply("first"), _reply("second"), _reply("third")])
    parent, api = await _parent(tmp_path, {"m1": child})
    first = await (await api.start_child(_spec("one"))).wait()

    outcomes = await asyncio.gather(
        api.resume_child(first.child_id, "a"),
        api.resume_child(first.child_id, "b"),
        return_exceptions=True,
    )

    [handle] = [outcome for outcome in outcomes if isinstance(outcome, ChildHandle)]
    [refused] = [outcome for outcome in outcomes if isinstance(outcome, RuntimeError)]
    assert "still running" in str(refused)
    assert (await handle.wait()).final_text == "second"
    assert len(child.calls) == 2
    await parent.aclose()


async def test_a_running_child_cannot_be_resumed(tmp_path: Path, gate: types.ModuleType) -> None:
    _extension(tmp_path, "hold", HOLD_INPUT)
    entered, release = _holding(gate)
    parent, api = await _parent(tmp_path, {"m1": ScriptedProvider([_reply("one")])})

    handle = await api.start_child(_spec("one"))
    await asyncio.wait_for(entered.wait(), 10)
    with pytest.raises(RuntimeError, match="still running"):
        await api.resume_child(handle.id, "two")
    release.set()
    assert (await handle.wait()).final_text == "one"
    await parent.aclose()


async def test_cancelling_a_waiter_does_not_cancel_the_child(
    tmp_path: Path, gate: types.ModuleType
) -> None:
    _extension(tmp_path, "hold", HOLD_INPUT)
    entered, release = _holding(gate)
    parent, api = await _parent(tmp_path, {"m1": ScriptedProvider([_reply("finished")])})

    handle = await api.start_child(_spec("go"))
    await asyncio.wait_for(entered.wait(), 10)
    waiter = asyncio.create_task(handle.wait())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    result = await asyncio.wait_for(handle.wait(), 10)

    assert (result.stop_reason, result.final_text) == ("stop", "finished")
    await parent.aclose()


async def test_a_cancel_before_the_run_begins_still_stops_it(
    tmp_path: Path, gate: types.ModuleType
) -> None:
    _extension(tmp_path, "hold", HOLD_INPUT)
    entered, release = _holding(gate)
    child = ScriptedProvider([_reply("never")])
    parent, api = await _parent(tmp_path, {"m1": child})

    handle = await api.start_child(_spec("one"))
    await asyncio.wait_for(entered.wait(), 10)
    handle.cancel()
    release.set()
    result = await asyncio.wait_for(handle.wait(), 10)

    assert result.stop_reason == "aborted"
    assert child.calls == []
    await parent.aclose()


async def test_a_child_that_ignores_its_cancel_is_cancelled_after_the_grace(
    tmp_path: Path, gate: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _extension(tmp_path, "hold", HOLD_INPUT)
    entered, _release = _holding(gate)
    monkeypatch.setattr(child_sessions_module, "CHILD_CLOSE_GRACE_SECONDS", 0.05)
    parent, api = await _parent(tmp_path, {"m1": ScriptedProvider([_reply("never")])})

    handle = await api.start_child(_spec("one"))
    await asyncio.wait_for(entered.wait(), 10)
    await asyncio.wait_for(parent.aclose(), 5)

    assert handle.done
    result = await handle.wait()
    assert result.stop_reason == "aborted"
    assert result.error is not None and "cancelled" in result.error


async def test_a_child_cannot_be_started_once_the_parent_is_closing(
    tmp_path: Path, gate: types.ModuleType
) -> None:
    _extension(tmp_path, "late", START_AT_SHUTDOWN)
    gate.refused = []
    child = ScriptedProvider([_reply("never")])
    parent, api = await _parent(tmp_path, {"m1": child})

    await parent.aclose()

    assert any("closing" in message for message in gate.refused)
    assert child.calls == []
    assert parent.read_custom_entries("tau:child") == ()


RESUME_AT_SHUTDOWN = """
import child_gate


def setup_loop(tau):
    async def closing(event, ctx):
        try:
            await tau.resume_child(child_gate.child_id, "late")
        except RuntimeError as exc:
            child_gate.refused.append(str(exc))

    tau.on("session_shutdown", closing)
"""

HOLD_RELOAD_SHUTDOWN = """
import child_gate


def setup_loop(tau):
    async def closing(event, ctx):
        if event.reason == "reload":
            await child_gate.hold()

    tau.on("session_shutdown", closing)
"""


async def test_a_child_cannot_be_resumed_once_the_parent_is_closing(
    tmp_path: Path, gate: types.ModuleType
) -> None:
    gate.refused = []
    child = ScriptedProvider([_reply("first"), _reply("never")])
    parent, api = await _parent(tmp_path, {"m1": child})
    gate.child_id = (await (await api.start_child(_spec("one"))).wait()).child_id
    _extension(tmp_path, "late", RESUME_AT_SHUTDOWN)
    await parent.reload()
    _api(parent, {"m1": child})
    gate.refused.clear()

    await parent.aclose()

    assert any("closing" in message for message in gate.refused)
    assert len(child.calls) == 1


async def test_a_close_begun_during_a_reload_is_not_undone_by_it(
    tmp_path: Path, gate: types.ModuleType
) -> None:
    _extension(tmp_path, "hold", HOLD_RELOAD_SHUTDOWN)
    entered, release = _holding(gate)
    child = ScriptedProvider([_reply("never")])
    parent, _api_before = await _parent(tmp_path, {"m1": child})

    reloading = asyncio.create_task(parent.reload())
    await asyncio.wait_for(entered.wait(), 10)
    closing = asyncio.create_task(parent.aclose())
    await asyncio.sleep(0.05)
    release.set()
    await asyncio.wait_for(asyncio.gather(reloading, closing, return_exceptions=True), 10)

    with pytest.raises(RuntimeError, match="closing"):
        await parent.start_child(_spec("late"))
    assert child.calls == []


async def test_a_parent_moved_to_a_new_session_takes_children_again(tmp_path: Path) -> None:
    child = ScriptedProvider([_reply("after")])
    manager = SessionManager(TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "agents"))
    record = manager.create_session(cwd=tmp_path, model="fake", title="Parent")
    parent, api = await _parent(
        tmp_path,
        {"m1": child},
        storage=JsonlSessionStorage(record.path),
        session_id=record.id,
        session_manager=manager,
    )

    await parent.new_session()
    api = _api(parent, {"m1": child})

    assert (await (await api.start_child(_spec("one"))).wait()).final_text == "after"
    await parent.aclose()


async def test_a_cancelled_caller_cancels_the_load_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loading, never = asyncio.Event(), asyncio.Event()

    async def stall() -> None:
        loading.set()
        await never.wait()

    _gate_child_loads(monkeypatch, stall)
    child = ClosingProvider([_reply("never")])
    workspace = FakeWorkspace(forkable=True)
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    start = asyncio.create_task(api.start_child(_spec("one", fork="worktree")))
    await asyncio.wait_for(loading.wait(), 10)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start

    [fork] = workspace.forks
    assert fork.discarded
    assert child.closed == 1
    assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("tau-child")]
    await parent.aclose()


async def test_a_reloaded_parent_takes_children_again(tmp_path: Path) -> None:
    child = ScriptedProvider([_reply("after")])
    parent, _api_before = await _parent(tmp_path, {"m1": child})
    await parent.reload()
    api = _api(parent, {"m1": child})

    assert (await (await api.start_child(_spec("one"))).wait()).final_text == "after"
    await parent.aclose()


async def test_closing_the_parent_cancels_a_child_still_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loading, never = asyncio.Event(), asyncio.Event()

    async def stall() -> None:
        loading.set()
        await never.wait()

    _gate_child_loads(monkeypatch, stall)
    child = ClosingProvider([_reply("never")])
    workspace = FakeWorkspace(forkable=True)
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    start = asyncio.create_task(api.start_child(_spec("one", fork="worktree")))
    await asyncio.wait_for(loading.wait(), 10)
    await asyncio.wait_for(parent.aclose(), 5)

    with pytest.raises(RuntimeError, match="closed while child session"):
        await start
    [fork] = workspace.forks
    assert fork.discarded
    assert child.closed == 1
    assert child.calls == []
    assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("tau-child")]


async def test_a_child_that_fails_to_load_leaves_no_fork_or_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail() -> None:
        raise RuntimeError("the child would not load")

    _gate_child_loads(monkeypatch, fail)
    child = ClosingProvider([_reply("never")])
    workspace = FakeWorkspace(forkable=True)
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)

    with pytest.raises(RuntimeError, match="would not load"):
        await api.start_child(_spec("one", fork="worktree"))

    [fork] = workspace.forks
    assert fork.discarded
    assert child.closed == 1
    assert parent.read_custom_entries("tau:child") == ()
    await parent.aclose()


async def _forked_child_holding_a_tool(
    tmp_path: Path,
) -> tuple[CodingSession, ChildHandle, FakeWorkspace]:
    workspace = FakeWorkspace(forkable=True)
    workspace.script("sleep 1000", hangs=True)
    child = ScriptedProvider(
        [
            _call("write", {"path": "notes.txt", "content": "kept\n"}),
            _call("bash", {"command": "sleep 1000"}, "call-2"),
            _reply("never"),
        ]
    )
    parent, api = await _parent(tmp_path, {"m1": child}, workspace)
    handle = await api.start_child(_spec("work", fork="worktree"))
    await _tool_started(handle)
    await _tool_started(handle)
    return parent, handle, workspace


async def test_a_slow_child_close_still_ends_its_fork_and_answers_its_waiters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(child_sessions_module, "CHILD_CLOSE_GRACE_SECONDS", 0.05)
    parent, handle, workspace = await _forked_child_holding_a_tool(tmp_path)
    session = handle._session
    close = session.aclose

    async def slow_close() -> None:
        await asyncio.sleep(0.3)
        await close()

    session.aclose = slow_close  # type: ignore[method-assign]
    waiter = asyncio.create_task(handle.wait())
    await asyncio.wait_for(parent.aclose(), 5)

    result = await waiter
    assert result.stop_reason == "aborted"
    [fork] = workspace.forks
    assert fork.concluded is not None and result.fork_ref == fork.concluded.ref
    assert workspace.fork_refs[result.fork_ref]["notes.txt"] == b"kept\n"


async def test_a_raising_child_close_still_concludes_its_fork(tmp_path: Path) -> None:
    parent, handle, workspace = await _forked_child_holding_a_tool(tmp_path)
    session = handle._session
    close = session.aclose

    async def raising_close() -> None:
        await close()
        raise RuntimeError("close went wrong")

    session.aclose = raising_close  # type: ignore[method-assign]
    handle.cancel()
    result = await asyncio.wait_for(handle.wait(), 10)

    assert result.error is not None and "close went wrong" in result.error
    [fork] = workspace.forks
    assert fork.concluded is not None and result.fork_ref == fork.concluded.ref
    await parent.aclose()


async def test_the_parent_stops_waiting_for_a_child_that_will_not_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(child_sessions_module, "CHILD_CLOSE_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(child_sessions_module, "CHILD_HARD_CANCEL_SECONDS", 0.2)
    parent, handle, workspace = await _forked_child_holding_a_tool(tmp_path)
    session = handle._session
    close = session.aclose
    stuck = asyncio.Event()

    async def stuck_close() -> None:
        await stuck.wait()
        await close()

    session.aclose = stuck_close  # type: ignore[method-assign]
    # Not `wait_for`: a session's close is not cancelled by its caller's timeout.
    closing = asyncio.create_task(parent.aclose())
    done, _ = await asyncio.wait({closing}, timeout=5)
    stuck_after_close = not handle.done
    stuck.set()
    await closing

    assert done and stuck_after_close
    result = await asyncio.wait_for(handle.wait(), 10)
    assert result.stop_reason == "aborted"
    [fork] = workspace.forks
    assert fork.concluded is not None


# -- the settings a child keeps ----------------------------------------------


async def test_a_childs_launch_and_bash_timeout_survive_its_reload(tmp_path: Path) -> None:
    workspace = FakeWorkspace(forkable=True)
    runs = _probe(workspace, "probe")
    launch = ChildLaunch(parent_session_id="parent-id", data={"probe": {"role": "r"}})
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "child.jsonl"),
            cwd=tmp_path,
            workspace=workspace,
            child_launch=launch,
            bash_timeout=13.0,
            resource_paths=TauResourcePaths(
                root=tmp_path / "home-tau", cwd=tmp_path, agents_root=tmp_path / "home-agents"
            ),
        )
    )

    await session.reload()
    bash = next(tool for tool in session.tools if tool.name == "bash")
    await bash.execute("call-1", {"command": "probe"})

    assert session.extension_runtime.launch is launch
    assert [spec.timeout for spec in runs] == [13.0]
    assert "13 seconds" in bash.description
    await session.aclose()


async def test_the_default_timeout_passes_the_cancel_signal_and_updates_through() -> None:
    seen: list[tuple[object, ...]] = []

    async def execute(
        call_id: str, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        seen.append((call_id, arguments, signal, on_update))
        return AgentToolResult(content=[])

    tool = AgentTool(
        name="bash",
        label="bash",
        description="Runs. Optionally provide a timeout in seconds.",
        parameters={"type": "object", "properties": {"timeout": {"type": "number"}}},
        execute_fn=execute,  # type: ignore[arg-type]
    )
    signal, on_update = object(), object()

    timed = coding_session_module._with_default_timeout(tool, 5.0)
    await timed.execute("call-1", {"command": "x"}, signal, on_update)  # type: ignore[arg-type]

    assert seen == [("call-1", {"command": "x", "timeout": 5.0}, signal, on_update)]
    assert timed.description.endswith("killed after 5 seconds.")
    assert timed.parameters["properties"]["timeout"]["description"] == (  # type: ignore[index]
        "Timeout in seconds (optional, default 5)"
    )


@pytest.mark.parametrize("runs_bash", [True, False])
@pytest.mark.parametrize("executor_default", [600.0, 2.5, None])
def test_restating_the_bash_default_reads_as_a_spec_with_that_default(
    runs_bash: bool, executor_default: float | None
) -> None:
    given = bash_tool_spec(runs_bash=runs_bash, default_timeout=executor_default)
    wanted = bash_tool_spec(runs_bash=runs_bash, default_timeout=42)

    assert restate_default_timeout(given.description, given.parameters, 42) == (
        wanted.description,
        wanted.parameters,
    )
