"""A coding session does the same in either placement of its workspace.

Each case here runs twice: with the workspace in this process (`in_process`)
and in a `tau-exec` process of its own (`local_process`). They are the
session-level representatives of the suite; the workspace conformance suite
(`test_exec_workspace_conformance.py`) runs against the daemon's workspace as
well. What only `local_process` has, the daemon dying under a turn and the
processes and descriptors it must not leave behind, is at the end.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from pi_event_helpers import assistant_done, assistant_start, tool_call_end
from tau_agent import ImageContent, ToolCall, ToolResultMessage
from tau_agent.messages import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths
from tau_coding.events import WorkspaceRestartedEvent
from tau_coding.extensions import NullUiBridge, StderrUiBridge
from tau_coding.extensions.api import NotifyLevel
from tau_coding.paths import TauPaths
from tau_coding.session_manager import SessionManager
from tau_exec import WsPath
from tau_exec.daemon import WorkspaceOptions
from tau_exec.launcher import LocalProcessWorkspace, launch_local_process
from tau_exec.line_anchors import anchor_hash
from wire_support import eventually

pytestmark = pytest.mark.anyio

PLACEMENTS = ["in_process", "local_process"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=PLACEMENTS)
def placement(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _config(tmp_path: Path, placement: str, **overrides: object) -> CodingSessionConfig:
    values: dict[str, object] = {
        "provider": FakeProvider([]),
        "model": "fake",
        "system": "You are Tau.",
        "storage": JsonlSessionStorage(tmp_path / "session.jsonl"),
        "cwd": tmp_path,
        "resource_paths": TauResourcePaths(
            root=tmp_path / "home-tau", cwd=tmp_path, agents_root=tmp_path / "home-agents"
        ),
        "workspace_placement": placement,
    }
    values.update(overrides)
    return CodingSessionConfig(**values)  # type: ignore[arg-type]


async def _load(tmp_path: Path, placement: str, **overrides: object) -> CodingSession:
    session = await CodingSession.load(_config(tmp_path, placement, **overrides))
    expected = LocalProcessWorkspace if placement == "local_process" else object
    assert isinstance(session.workspace, expected)
    return session


def _tool(session: CodingSession, name: str):  # type: ignore[no-untyped-def]
    return next(tool for tool in session.tools if tool.name == name)


def _calls(*calls: ToolCall) -> list[list[object]]:
    """A provider's script: one turn per call, then a turn that ends the run."""
    script: list[list[object]] = []
    for call in calls:
        message = AssistantMessage(content=[call], model="fake")
        script.append([assistant_start(), tool_call_end(call), assistant_done(message, "toolUse")])
    script.append([assistant_start(), assistant_done(AssistantMessage(content="Done"))])
    return script


def _results(session: CodingSession) -> list[tuple[str, bool]]:
    return [
        ("".join(getattr(block, "text", "") for block in message.content), message.is_error)
        for message in session.messages
        if isinstance(message, ToolResultMessage)
    ]


async def _prompt(session: CodingSession, text: str) -> None:
    async for _ in session.prompt(text):
        pass


# -- the same in both ---------------------------------------------------------


async def test_the_builtin_tools_act_on_the_directory(tmp_path: Path, placement: str) -> None:
    session = await _load(tmp_path, placement)

    wrote = await _tool(session, "write").execute(
        "call-1", {"path": "notes.txt", "content": "alpha\n"}
    )
    edited = await _tool(session, "edit").execute(
        "call-2", {"path": "notes.txt", "edits": [{"oldText": "alpha", "newText": "beta"}]}
    )
    read = await _tool(session, "read").execute("call-3", {"path": "notes.txt"})
    ran = await _tool(session, "bash").execute(
        "call-4", {"description": "Testing", "command": "cat notes.txt; exit 2"}
    )
    typed = await session.run_terminal_command("ls", add_to_context=False)

    assert wrote.text == f"Successfully wrote to {tmp_path}/notes.txt."
    assert edited.text == f"Successfully replaced 1 block(s) in {tmp_path}/notes.txt."
    assert read.text == f"1#{anchor_hash('beta')}| beta"
    assert ran.text == "beta\n\n\nCommand exited with code 2"
    assert "notes.txt" in typed.output.split()
    assert (tmp_path / "notes.txt").read_text() == "beta\n"
    await session.aclose()


async def test_bash_sees_the_environment_an_extension_set_after_the_executor_started(
    tmp_path: Path, placement: str
) -> None:
    extension = tmp_path / "env_ext.py"
    extension.write_text(
        "from tau_exec import TextPart, ToolOutcome, ToolSpec\n"
        "async def env_of(arguments, ctx):\n"
        "    return ToolOutcome(content=[TextPart(ctx.env.get('TAU_FROM_START', 'unset'))])\n"
        "def setup_executor(api):\n"
        "    spec = ToolSpec(name='env_of', label='env_of', description='Say the call env.',\n"
        "                    parameters={'type': 'object', 'properties': {}})\n"
        "    api.register_tool(spec, env_of)\n"
        "def setup_loop(tau):\n"
        "    tau.set_tool_env('TAU_FROM_SETUP', 'set-up')\n"
        "    def started(event, ctx):\n"
        "        tau.set_tool_env('TAU_FROM_START', 'started')\n"
        "    tau.on('session_start', started)\n"
    )
    session = await _load(tmp_path, placement, extension_paths=[extension])
    await session.emit_pending_session_start()
    command = "echo ${TAU_FROM_SETUP-unset} ${TAU_FROM_START-unset}"

    ran = await _tool(session, "bash").execute(
        "call-1", {"description": "Testing", "command": command}
    )

    assert ran.text.split() == ["set-up", "started"]
    typed = await session.run_terminal_command(command, add_to_context=False)
    assert typed.output.split() == ["set-up", "started"]
    assert (await _tool(session, "env_of").execute("call-2", {})).text == "started"
    assert "TAU_FROM_SETUP" not in os.environ
    await session.aclose()


async def test_executor_call_times_are_recorded_when_the_session_closes(
    tmp_path: Path, placement: str
) -> None:
    provider = FakeProvider(
        _calls(
            ToolCall(id="c1", name="write", arguments={"path": "a.txt", "content": "a\n"}),
            ToolCall(id="c2", name="read", arguments={"path": "a.txt"}),
        )
    )
    session = await _load(tmp_path, placement, provider=provider)
    await _prompt(session, "Write it, then read it.")
    await session.aclose()

    lines = (tmp_path / "session.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines if '"executor_calls"' in line]
    if placement == "in_process":
        assert entries == []
        return
    [entry] = entries
    methods = entry["data"]["methods"]
    assert entry["data"]["restarts"] == 0
    assert sum(row["count"] for row in methods.values()) >= 2, methods
    assert all(set(row) == {"count", "mean_ms", "max_ms", "total_ms"} for row in methods.values())


async def test_a_session_closed_idle_leaves_no_file(tmp_path: Path, placement: str) -> None:
    session = await _load(tmp_path, placement)
    await session.aclose()

    assert not (tmp_path / "session.jsonl").exists()


async def test_a_new_session_records_the_outgoing_executor_call_times(
    tmp_path: Path, placement: str
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "agents"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    write = ToolCall(id="c1", name="write", arguments={"path": "a.txt", "content": "a\n"})
    session = await _load(
        tmp_path,
        placement,
        provider=FakeProvider(_calls(write)),
        session_manager=manager,
        session_id=record.id,
        storage=JsonlSessionStorage(record.path),
    )
    try:
        await _prompt(session, "Write it.")
        await asyncio.wait_for(session.new_session(), 20)
    finally:
        await session.aclose()

    lines = Path(record.path).read_text().splitlines()
    entries = [json.loads(line) for line in lines if '"executor_calls"' in line]
    assert len(entries) == (1 if placement == "local_process" else 0)


async def test_an_image_is_read_for_a_model_that_takes_one(tmp_path: Path, placement: str) -> None:
    output = BytesIO()
    Image.new("RGB", (4, 4), "navy").save(output, format="PNG")
    (tmp_path / "dot.png").write_bytes(output.getvalue())
    session = await _load(tmp_path, placement)

    seen = await _tool(session, "read").execute("call-1", {"path": "dot.png"})
    session._image_support.supported = False  # what a switch to a text-only model does
    omitted = await _tool(session, "read").execute("call-2", {"path": "dot.png"})

    assert any(isinstance(block, ImageContent) for block in seen.content)
    assert "current model does not support image input" in omitted.text
    await session.aclose()


async def test_a_turn_runs_the_models_tool_calls(tmp_path: Path, placement: str) -> None:
    provider = FakeProvider(
        _calls(
            ToolCall(id="c1", name="write", arguments={"path": "a.txt", "content": "one\n"}),
            ToolCall(
                id="c2", name="bash", arguments={"description": "Testing", "command": "cat a.txt"}
            ),
            ToolCall(id="c3", name="read", arguments={"path": "missing.txt"}),
        )
    )
    session = await _load(tmp_path, placement, provider=provider)

    await _prompt(session, "Go.")

    [wrote, ran, missing] = _results(session)
    assert wrote == (f"Successfully wrote to {tmp_path}/a.txt.", False)
    assert ran == ("one\n", False)
    assert missing[1] is True
    await session.aclose()


async def test_the_projects_resources_are_read(tmp_path: Path, placement: str) -> None:
    (tmp_path / "AGENTS.md").write_text("PROJECT-INSTRUCTIONS")
    skill = tmp_path / ".tau" / "skills" / "nearby"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\ndescription: near\n---\nDo it.\n")
    session = await _load(tmp_path, placement, system=None, trust_override="approve")

    assert [skill.name for skill in session.skills] == ["nearby"]
    assert [file.content for file in session.context_files] == ["PROJECT-INSTRUCTIONS"]
    await session.aclose()


EXTENSION = """
import os

from tau_exec import TextPart, ToolOutcome, ToolSpec


async def where(arguments, ctx):
    root = (await ctx.workspace.info()).root
    return ToolOutcome(content=[TextPart(f"{root} {os.getpid()}")])


def setup_executor(api):
    api.register_tool(
        ToolSpec(
            name="where",
            label="where",
            description="Say where the tool ran.",
            parameters={"type": "object", "properties": {}},
        ),
        where,
    )
"""


async def test_an_extensions_tool_runs_beside_the_workspace(tmp_path: Path, placement: str) -> None:
    for directory in (tmp_path / "home-tau" / "extensions", tmp_path / ".tau" / "extensions"):
        directory.mkdir(parents=True)
    (tmp_path / "home-tau" / "extensions" / "where.py").write_text(EXTENSION)
    (tmp_path / ".tau" / "extensions" / "nearby.py").write_text(
        EXTENSION.replace('"where"', '"nearby"')
    )
    session = await _load(
        tmp_path, placement, trust_override="approve", project_extensions_enabled=True
    )
    workspace = session.workspace
    pid = workspace.pid if isinstance(workspace, LocalProcessWorkspace) else os.getpid()

    for name in ("where", "nearby"):
        result = await _tool(session, name).execute("call-1", {})
        assert result.text == f"{tmp_path} {pid}"
    await session.reload()
    assert (await _tool(session, "nearby").execute("call-2", {})).text == f"{tmp_path} {pid}"
    await session.aclose()


# -- what only a daemon can do --------------------------------------------------
async def test_extension_tools_are_loaded_again_in_a_replacement_daemon(tmp_path: Path) -> None:
    for directory in (tmp_path / "home-tau" / "extensions", tmp_path / ".tau" / "extensions"):
        directory.mkdir(parents=True)
    (tmp_path / "home-tau" / "extensions" / "where.py").write_text(EXTENSION)
    (tmp_path / ".tau" / "extensions" / "nearby.py").write_text(
        EXTENSION.replace('"where"', '"nearby"')
    )
    session = await _load(
        tmp_path, "local_process", trust_override="approve", project_extensions_enabled=True
    )
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)
    dead = workspace.pid
    os.kill(dead, signal.SIGKILL)
    await eventually(lambda: workspace.returncode is not None)

    for name in ("where", "nearby"):
        result = await _tool(session, name).execute("call-1", {})
        assert result.text == f"{tmp_path} {workspace.pid}"
    assert workspace.pid != dead
    assert workspace.restarts == 1
    await session.aclose()


RESTART_LISTENER = """
held = {}


def setup_loop(api):
    api.events.on("restart-probe", lambda probe: held.update(probe=probe))

    async def heard(event, ctx):
        probe = held["probe"]
        probe.events.append(event)
        # Waits for the call that restarted the daemon: awaited under the
        # restart, this would never return.
        await probe.release.wait()
        probe.events.append("handled")
        probe.done.set()

    def shutdown(event, ctx):
        if "probe" in held:
            held["probe"].events.append(("shutdown", event.reason))

    api.on("workspace_restarted", heard)
    api.on("session_shutdown", shutdown)
"""

REFUSING = """
import os


def setup_executor(api):
    if os.path.exists(FLAG):
        raise RuntimeError("refused")
"""


class _Probe:
    """What the listening extension is handed, and fills in."""

    def __init__(self) -> None:
        self.events: list[object] = []
        self.release = asyncio.Event()
        self.done = asyncio.Event()

    async def heard(self) -> WorkspaceRestartedEvent:
        """Let the handler finish, and return the one event it was given."""
        self.release.set()
        await asyncio.wait_for(self.done.wait(), 20)
        [event] = self.restarts()
        return event

    def restarts(self) -> list[WorkspaceRestartedEvent]:
        return [event for event in self.events if isinstance(event, WorkspaceRestartedEvent)]


class _Notices(NullUiBridge):
    def __init__(self) -> None:
        self.notices: list[tuple[str, NotifyLevel]] = []

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        self.notices.append((message, level))


async def _listening(
    tmp_path: Path, **overrides: object
) -> tuple[CodingSession, LocalProcessWorkspace, _Probe]:
    directory = tmp_path / "home-tau" / "extensions"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "listener.py").write_text(RESTART_LISTENER)
    session = await _load(tmp_path, "local_process", **overrides)
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)
    probe = _Probe()
    session.extension_runtime.bus_emit("restart-probe", probe)
    return session, workspace, probe


async def _kill(workspace: LocalProcessWorkspace) -> int:
    dead = workspace.pid
    os.kill(dead, signal.SIGKILL)
    await eventually(lambda: workspace.returncode is not None)
    return dead


async def test_a_restart_is_told_to_the_extensions_and_the_user(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, workspace, probe = await _listening(tmp_path)
    session.extension_runtime.set_ui_bridge(StderrUiBridge())
    dead = await _kill(workspace)

    ran = await asyncio.wait_for(
        _tool(session, "bash").execute("c1", {"description": "Testing", "command": "echo ok"}), 20
    )
    assert ran.text.strip() == "ok"
    event = await probe.heard()

    assert (event.pid, event.restarts, event.reload_problems) == (workspace.pid, 1, ())
    assert event.ended.startswith(f"the executor process ({dead}) was killed by SIGKILL")
    assert capsys.readouterr().err == f"[extension:warning] {event.status_text}\n"
    await session.aclose()


async def test_a_restart_from_a_call_in_a_thread_does_not_deadlock(tmp_path: Path) -> None:
    session, workspace, probe = await _listening(tmp_path)
    notices = _Notices()
    session.extension_runtime.set_ui_bridge(notices)
    await _kill(workspace)
    loop = asyncio.get_running_loop()

    def in_a_thread() -> str:
        call = _tool(session, "bash").execute(
            "c1", {"description": "Testing", "command": "echo ok"}
        )
        return asyncio.run_coroutine_threadsafe(call, loop).result(timeout=20).text

    assert (await asyncio.to_thread(in_a_thread)).strip() == "ok"
    event = await probe.heard()

    assert event.pid == workspace.pid
    assert notices.notices == [(event.status_text, "warning")]
    await session.aclose()


async def test_a_restart_just_before_the_close_reaches_the_extensions_first(
    tmp_path: Path,
) -> None:
    flag = tmp_path / "refuse"
    directory = tmp_path / "home-tau" / "extensions"
    directory.mkdir(parents=True)
    (directory / "refusing.py").write_text(f"FLAG = {str(flag)!r}\n" + REFUSING)
    session, workspace, probe = await _listening(tmp_path)
    flag.touch()
    await _kill(workspace)

    await asyncio.wait_for(
        _tool(session, "bash").execute("c1", {"description": "Testing", "command": "true"}), 20
    )
    asyncio.get_running_loop().call_later(0.2, probe.release.set)
    await asyncio.wait_for(session.aclose(), 20)

    [event] = probe.restarts()
    assert event.reload_problems == ("refusing did not load: RuntimeError('refused')",)
    assert probe.events == [event, "handled", ("shutdown", "quit")]


async def test_a_restart_just_before_a_reload_reaches_the_old_extensions_first(
    tmp_path: Path,
) -> None:
    session, workspace, probe = await _listening(tmp_path)
    await _kill(workspace)

    await asyncio.wait_for(
        _tool(session, "bash").execute("c1", {"description": "Testing", "command": "true"}), 20
    )
    asyncio.get_running_loop().call_later(0.2, probe.release.set)
    await asyncio.wait_for(session.reload(), 20)

    [event] = probe.restarts()
    assert probe.events == [event, "handled", ("shutdown", "reload")]
    await asyncio.wait_for(session.aclose(), 20)


async def test_a_closed_session_hears_no_more_restarts(tmp_path: Path) -> None:
    workspace = await launch_local_process(WorkspaceOptions(root=WsPath(str(tmp_path))))
    try:
        session, _, probe = await _listening(tmp_path, workspace=workspace)
        notices = _Notices()
        session.extension_runtime.set_ui_bridge(notices)
        await session.aclose()

        await _kill(workspace)
        await workspace.info()
        await asyncio.sleep(0.1)

        assert notices.notices == []
        assert probe.restarts() == []
    finally:
        await workspace.aclose()


async def test_a_new_session_hears_each_restart_once_after_the_last_reaches_the_old(
    tmp_path: Path,
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "agents"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    workspace = await launch_local_process(WorkspaceOptions(root=WsPath(str(tmp_path))))
    try:
        session, _, probe = await _listening(
            tmp_path,
            workspace=workspace,
            session_manager=manager,
            session_id=record.id,
            storage=JsonlSessionStorage(record.path),
        )
        await _kill(workspace)
        await workspace.info()
        asyncio.get_running_loop().call_later(0.2, probe.release.set)
        await asyncio.wait_for(session.new_session(), 20)

        [event] = probe.restarts()
        assert probe.events == [event, "handled", ("shutdown", "new")]

        notices = _Notices()
        session.extension_runtime.set_ui_bridge(notices)
        after = _Probe()
        session.extension_runtime.bus_emit("restart-probe", after)
        await _kill(workspace)
        await workspace.info()
        again = await after.heard()

        assert again.restarts == 2
        assert notices.notices == [(again.status_text, "warning")]
        assert probe.restarts() == [event]
        await asyncio.wait_for(session.aclose(), 20)
    finally:
        await workspace.aclose()


async def test_a_daemon_killed_under_a_turn_fails_that_call_and_is_replaced(
    tmp_path: Path,
) -> None:
    command = "echo $$ > started; exec sleep 30"
    provider = FakeProvider(
        [
            *_calls(
                ToolCall(
                    id="c1", name="bash", arguments={"description": "Testing", "command": command}
                )
            ),
            *_calls(ToolCall(id="c2", name="read", arguments={"path": "started"})),
        ]
    )
    session = await _load(tmp_path, "local_process", provider=provider)
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)
    started = tmp_path / "started"

    async def kill_when_started() -> None:
        await eventually(started.is_file)
        await eventually(lambda: started.read_text().strip() != "")
        os.kill(workspace.pid, signal.SIGKILL)

    killer = asyncio.create_task(kill_when_started())
    try:
        await asyncio.wait_for(_prompt(session, "Run it."), 20)
        await killer
        dead = workspace.pid
        [(text, failed)] = _results(session)
        assert failed
        assert f"the executor process ({dead}) was killed by SIGKILL" in text

        # The session goes on, and its next call runs in a new daemon.
        await asyncio.wait_for(_prompt(session, "And again."), 20)
        [_, (text, failed)] = _results(session)
        assert not failed
        assert text.strip().endswith(started.read_text().strip())
        assert workspace.pid != dead
        assert workspace.restarts == 1
        await asyncio.wait_for(session.aclose(), 20)
    finally:
        killer.cancel()
        # Its command outlived the daemon that started it; this test ends it.
        if started.is_file():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(started.read_text()), signal.SIGKILL)


def _children() -> set[int]:
    """The processes whose parent is this one."""
    children: set[int] = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        # The parent's PID is the second field after the command's parentheses.
        if int(stat.rpartition(")")[2].split()[1]) == os.getpid():
            children.add(int(entry))
    return children


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")
async def test_a_long_session_leaves_no_process_or_descriptor_behind(tmp_path: Path) -> None:
    rounds = 25
    calls = [
        call
        for n in range(rounds)
        for call in (
            ToolCall(id=f"w{n}", name="write", arguments={"path": f"f{n}.txt", "content": "x\n"}),
            ToolCall(
                id=f"e{n}",
                name="edit",
                arguments={"path": f"f{n}.txt", "edits": [{"oldText": "x", "newText": "y"}]},
            ),
            ToolCall(
                id=f"b{n}",
                name="bash",
                arguments={"description": "Testing", "command": f"cat f{n}.txt"},
            ),
            ToolCall(id=f"r{n}", name="read", arguments={"path": f"f{n}.txt"}),
        )
    ]
    children = _children()
    descriptors = set(os.listdir("/proc/self/fd"))

    for session_number in range(3):
        session = await _load(
            tmp_path,
            "local_process",
            provider=FakeProvider(_calls(*calls)),
            storage=JsonlSessionStorage(tmp_path / f"session-{session_number}.jsonl"),
        )
        await _prompt(session, "Work.")
        await session.reload()
        assert all(not failed for _, failed in _results(session))
        assert len(_results(session)) == 4 * rounds
        await session.aclose()

    await eventually(lambda: _children() <= children)
    assert set(os.listdir("/proc/self/fd")) <= descriptors


# -- one scripted session, replayed in each placement -------------------------

#: A run's tool calls, from success through each kind of failure. The two
#: placements must answer each the same and leave the same files.
_REPLAY = (
    ToolCall(
        id="call-1", name="write", arguments={"path": "src/a.py", "content": "x = 1\ny = 2\n"}
    ),
    ToolCall(id="call-2", name="read", arguments={"path": "src/a.py"}),
    ToolCall(
        id="call-3",
        name="edit",
        arguments={"path": "src/a.py", "edits": [{"oldText": "y = 2", "newText": "y = 3"}]},
    ),
    ToolCall(
        id="call-4",
        name="edit",
        arguments={"path": "src/a.py", "edits": [{"oldText": "absent", "newText": "z"}]},
    ),
    ToolCall(id="call-5", name="read", arguments={"path": "src/a.py", "offset": 2, "limit": 1}),
    ToolCall(id="call-6", name="read", arguments={"path": "missing.txt"}),
    ToolCall(id="call-7", name="read", arguments={"path": "src"}),
    ToolCall(
        id="call-8",
        name="bash",
        arguments={"description": "Testing", "command": "printf 'out\\n'; echo err >&2"},
    ),
    ToolCall(
        id="call-9",
        name="bash",
        arguments={"description": "Testing", "command": "echo before; exit 3"},
    ),
    ToolCall(
        id="call-10",
        name="bash",
        arguments={"description": "Testing", "command": "echo made > b.txt && ls src"},
    ),
    ToolCall(id="call-11", name="history", arguments={"tool": "write"}),
)


def _tree(root: Path) -> dict[str, str]:
    """The files a run left in `root`, apart from the session's own and Tau's homes."""
    files = (path for path in sorted(root.rglob("*")) if path.is_file())
    return {
        str(path.relative_to(root)): path.read_text()
        for path in files
        if not path.relative_to(root).parts[0].lstrip(".").startswith(("home-", "session"))
    }


async def test_a_scripted_session_replays_alike_in_both_placements(tmp_path: Path) -> None:
    answers: dict[str, list[tuple[str, bool]]] = {}
    trees: dict[str, dict[str, str]] = {}
    for placement in PLACEMENTS:
        cwd = tmp_path / placement
        (cwd / "home-tau").mkdir(parents=True)
        session = await _load(cwd, placement, provider=FakeProvider(_calls(*_REPLAY)))
        await _prompt(session, "Go.")
        await session.aclose()
        answers[placement] = [
            (text.replace(str(cwd), "<cwd>"), failed) for text, failed in _results(session)
        ]
        trees[placement] = _tree(cwd)

    in_process, local_process = answers["in_process"], answers["local_process"]
    assert len(in_process) == len(_REPLAY)
    for call, mine, theirs in zip(_REPLAY, in_process, local_process, strict=True):
        assert mine == theirs, call.id
    assert [failed for _, failed in in_process] == [
        False,
        False,
        False,
        True,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    # A command's own failure is its output, as in Pi, not a failed call.
    assert in_process[8][0].endswith("Command exited with code 3")
    assert trees["in_process"] == trees["local_process"]
    assert trees["in_process"] == {"b.txt": "made\n", "src/a.py": "x = 1\ny = 3\n"}
