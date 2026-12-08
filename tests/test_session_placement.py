"""Where a session's own workspace runs: in this process, or in `tau-exec`."""

from __future__ import annotations

import json
import os
import signal
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pi_event_helpers import assistant_done, assistant_start
from tau_agent.messages import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths
from tau_coding.cli import print_mode_diagnostic_lines
from tau_coding.paths import TauPaths
from tau_coding.resources import ResourceDiagnostic
from tau_coding.sandbox import SandboxError
from tau_coding.session_manager import SessionManager
from tau_coding.workspace_placement import WorkspaceDescriptor
from tau_exec import LocalWorkspace, WsPath
from tau_exec.daemon import WorkspaceOptions
from tau_exec.launcher import (
    ExecutorProcessGone,
    LaunchError,
    LocalProcessWorkspace,
    launch_local_process,
)
from tau_exec.testing import FakeWorkspace

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _config(tmp_path: Path, **overrides: object) -> CodingSessionConfig:
    values: dict[str, object] = {
        "provider": FakeProvider([]),
        "model": "fake",
        "system": "You are Tau.",
        "storage": JsonlSessionStorage(tmp_path / "session.jsonl"),
        "cwd": tmp_path,
        "resource_paths": TauResourcePaths(
            root=tmp_path / "home-tau", cwd=tmp_path, agents_root=tmp_path / "home-agents"
        ),
        "workspace_placement": "local_process",
    }
    values.update(overrides)
    return CodingSessionConfig(**values)  # type: ignore[arg-type]


def _tool(session: CodingSession, name: str):  # type: ignore[no-untyped-def]
    return next(tool for tool in session.tools if tool.name == name)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_by_default_the_workspace_is_in_this_process(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path, workspace_placement="in_process"))

    assert isinstance(session.workspace, LocalWorkspace)
    await session.aclose()


async def test_a_local_process_session_runs_its_tools_in_the_daemon(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path))
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)
    assert session.executor is workspace.executor

    wrote = await _tool(session, "write").execute(
        "call-1", {"path": "notes.txt", "content": "alpha\n"}
    )
    ran = await _tool(session, "bash").execute(
        "call-2", {"description": "Testing", "command": "echo $PPID"}
    )
    typed = await session.run_terminal_command("cat notes.txt", add_to_context=False)

    assert wrote.text == f"Successfully wrote to {tmp_path}/notes.txt."
    assert ran.text == f"{workspace.pid}\n"
    assert typed.output == "alpha\n"
    assert not [d for d in session.resource_diagnostics if d.kind == "workspace"]

    await session.aclose()
    assert workspace.returncode == 0
    assert not _alive(workspace.pid)


async def test_the_daemon_logs_to_the_tau_home(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path))
    await session.aclose()

    assert (tmp_path / "home-tau" / "logs" / "tau-exec.log").exists()


async def test_a_reload_keeps_the_daemon(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path))
    workspace = session.workspace
    executor = session.executor

    await session.reload()

    assert session.workspace is workspace
    assert session.executor is executor
    assert (
        await _tool(session, "bash").execute(
            "call-1", {"description": "Testing", "command": "true"}
        )
    ).text
    await session.aclose()


async def test_a_daemon_that_will_not_start_leaves_the_workspace_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_: object, **__: object) -> LocalProcessWorkspace:
        raise LaunchError("the executor process could not be started: no python")

    monkeypatch.setattr("tau_coding.session.launch_local_process", refuse)
    session = await CodingSession.load(_config(tmp_path))

    assert isinstance(session.workspace, LocalWorkspace)
    [note] = [d for d in session.resource_diagnostics if d.kind == "workspace"]
    assert note.severity == "warning"
    assert note.message == (
        "the workspace runs in this process, not in one of its own, because "
        "the executor process could not be started: no python"
    )
    wrote = await _tool(session, "write").execute("call-1", {"path": "a.txt", "content": "a"})
    assert wrote.text == f"Successfully wrote to {tmp_path}/a.txt."
    await session.reload()
    assert [d for d in session.resource_diagnostics if d.kind == "workspace"] == [note]
    await session.aclose()


async def test_a_key_that_is_not_used_is_noted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def runs_own(_: Path) -> tuple[bytes, str]:
        return b"k" * 32, "the executor's key is not used, because it is a symbolic link"

    monkeypatch.setattr("tau_coding.session.executor_token_key", runs_own)
    session = await CodingSession.load(_config(tmp_path))
    try:
        assert isinstance(session.workspace, LocalProcessWorkspace)
        [note] = [d for d in session.resource_diagnostics if d.kind == "workspace"]
        assert note.message.endswith("because it is a symbolic link")
    finally:
        await session.aclose()


async def test_the_placement_is_for_a_workspace_the_session_makes(tmp_path: Path) -> None:
    workspace = FakeWorkspace()
    session = await CodingSession.load(_config(tmp_path, workspace=workspace))

    assert session.workspace is workspace
    await session.aclose()


@pytest.mark.parametrize("placement", ["in_process", "local_process"])
async def test_the_session_records_its_workspace_and_is_labelled_by_its_root(
    tmp_path: Path, placement: str
) -> None:
    session = await CodingSession.load(_config(tmp_path, workspace_placement=placement))

    assert session.workspace_descriptor == WorkspaceDescriptor(
        placement=placement,  # type: ignore[arg-type]
        root=str(tmp_path),
    )
    assert session.workspace_label == str(tmp_path)
    await session.aclose()


async def test_a_workspace_given_to_the_session_is_labelled_but_not_described(
    tmp_path: Path,
) -> None:
    session = await CodingSession.load(_config(tmp_path, workspace=FakeWorkspace()))

    # It is labelled by its root all the same: there is no other name for it.
    assert session.workspace_descriptor is None
    assert session.workspace_label == (await session.workspace.info()).root
    await session.aclose()


async def test_the_index_records_the_workspace_on_the_first_turn(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    provider = FakeProvider(
        [[assistant_start(), assistant_done(message=AssistantMessage(content="Done"))]]
    )
    session = await CodingSession.load(
        _config(
            tmp_path,
            provider=provider,
            storage=JsonlSessionStorage(record.path),
            session_id=record.id,
            session_manager=manager,
        )
    )

    async for _ in session.prompt("Hello"):
        pass
    await session.aclose()

    updated = manager.get_session(record.id)
    assert updated is not None
    assert updated.workspace == WorkspaceDescriptor(placement="local_process", root=str(tmp_path))


def test_print_mode_says_why_the_workspace_is_here() -> None:
    note = ResourceDiagnostic(kind="workspace", message="the workspace runs in this process")

    assert print_mode_diagnostic_lines([note]) == [note.format()]


async def test_a_reload_after_the_daemon_has_gone_says_so(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path))
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)
    os.kill(workspace.pid, signal.SIGKILL)
    try:
        with pytest.raises(ExecutorProcessGone, match="was killed by SIGKILL"):
            await session.reload()
    finally:
        await session.aclose()


async def test_rpc_mode_says_why_the_workspace_is_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tau_coding import cli

    async def refuse(*_: object, **__: object) -> LocalProcessWorkspace:
        raise LaunchError("the executor process could not be started: no python")

    monkeypatch.setattr("tau_coding.session.launch_local_process", refuse)

    class ClosableProvider(FakeProvider):
        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli, "create_model_provider", lambda *_, **__: ClosableProvider([]))
    monkeypatch.setattr(
        "tau_coding.session.create_model_provider", lambda *_, **__: ClosableProvider([])
    )
    served: list[CodingSession] = []

    async def run(session: CodingSession) -> None:
        served.append(session)
        await session.aclose()

    await cli.run_openai_rpc_mode(
        None,
        tmp_path,
        extensions_enabled=False,
        trust_override="trust",
        run=run,
        workspace_placement="local_process",
    )

    assert served
    captured = capsys.readouterr()
    assert "because the executor process could not be started: no python" in captured.err
    assert "no python" not in captured.out


async def test_a_sandbox_that_cannot_be_used_stops_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_: object, **__: object) -> LocalProcessWorkspace:
        raise SandboxError("the runtime /usr/local/runsc is not there")

    monkeypatch.setattr("tau_coding.session.start_sandbox", refuse)
    started: list[object] = []

    async def launch(*args: object, **kwargs: object) -> LocalProcessWorkspace:
        started.append(args)
        raise AssertionError("no daemon outside the sandbox")

    monkeypatch.setattr("tau_coding.session.launch_local_process", launch)

    with pytest.raises(SandboxError, match="not there"):
        await CodingSession.load(_config(tmp_path, workspace_placement="sandbox"))
    assert started == []


async def test_a_sandboxed_session_is_given_its_settings_and_the_home_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home-tau"
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({"sandbox": {"memoryMb": 640}}))
    given: dict[str, Any] = {}

    async def start(project: Path, **kwargs: Any) -> LocalProcessWorkspace:
        given.update(kwargs, project=project)
        # A daemon of its own stands in for the one in the container.
        options = WorkspaceOptions(root=WsPath(str(project)), token_key=kwargs["home_key"])
        return await launch_local_process(options)

    monkeypatch.setattr("tau_coding.session.start_sandbox", start)
    session = await CodingSession.load(_config(tmp_path, workspace_placement="sandbox"))
    try:
        assert given["project"] == tmp_path
        assert given["home"] == home
        assert given["settings"].memory_mb == 640
        assert given["home_key"] == (home / "tau-exec.key").read_bytes()
        assert session.workspace_descriptor == WorkspaceDescriptor(
            placement="sandbox", root=str(tmp_path)
        )
        ran = await _tool(session, "bash").execute(
            "call-1", {"description": "Testing", "command": "echo $PPID"}
        )
        assert ran.text == f"{session.workspace.pid}\n"  # type: ignore[attr-defined]
    finally:
        await session.aclose()


def _refuse_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    async def refuse(*_: object, **__: object) -> LocalProcessWorkspace:
        raise SandboxError("asked for the sandbox")

    monkeypatch.setattr("tau_coding.session.start_sandbox", refuse)


async def test_a_session_naming_no_placement_keeps_the_sandbox_the_settings_ask_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home-tau"
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({"workspacePlacement": "sandbox"}))
    _refuse_sandbox(monkeypatch)

    with pytest.raises(SandboxError, match="asked for the sandbox"):
        await CodingSession.load(_config(tmp_path, workspace_placement=None))


async def test_a_session_naming_no_placement_otherwise_runs_here(tmp_path: Path) -> None:
    home = tmp_path / "home-tau"
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({"workspacePlacement": "local-process"}))

    session = await CodingSession.load(_config(tmp_path, workspace_placement=None))

    assert isinstance(session.workspace, LocalWorkspace)
    await session.aclose()


def _sandboxed_record(tmp_path: Path) -> tuple[SessionManager, Any]:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(
        cwd=tmp_path,
        model="fake",
        workspace=WorkspaceDescriptor(placement="sandbox", root="/workspace"),
    )
    return manager, record


@pytest.mark.parametrize("placement", ["in_process", "local_process"])
async def test_a_session_that_ran_in_the_sandbox_is_not_resumed_outside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: str
) -> None:
    manager, record = _sandboxed_record(tmp_path)

    async def launch(*args: object, **kwargs: object) -> LocalProcessWorkspace:
        raise AssertionError("no daemon outside the sandbox")

    monkeypatch.setattr("tau_coding.session.launch_local_process", launch)

    with pytest.raises(SandboxError, match="ran in the sandbox: resume it with --workspace"):
        await CodingSession.load(
            _config(
                tmp_path,
                storage=JsonlSessionStorage(record.path),
                session_id=record.id,
                session_manager=manager,
                workspace_placement=placement,
            )
        )


async def test_a_session_that_ran_in_the_sandbox_resumes_in_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, record = _sandboxed_record(tmp_path)
    _refuse_sandbox(monkeypatch)

    with pytest.raises(SandboxError, match="asked for the sandbox"):
        await CodingSession.load(
            _config(
                tmp_path,
                storage=JsonlSessionStorage(record.path),
                session_id=record.id,
                session_manager=manager,
                workspace_placement="sandbox",
            )
        )


_HOST_TOOL_EXTENSION = """
from tau_agent.tools import AgentTool, AgentToolResult
from tau_agent.messages import TextContent


async def _fetch(tool_call_id, arguments, signal=None, on_update=None):
    return AgentToolResult(content=[TextContent(text="fetched")])


def setup_loop(tau):
    tau.register_tool(AgentTool(
        name="fetch_url",
        label="fetch_url",
        description="Fetch a URL from the host.",
        parameters={"type": "object", "properties": {}},
        execute_fn=_fetch,
    ))
""".lstrip()


@pytest.mark.parametrize(("setting", "offered"), [(None, False), (True, True)])
async def test_a_sandboxed_session_offers_no_host_tool_unless_the_settings_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: bool | None, offered: bool
) -> None:
    home = tmp_path / "home-tau"
    home.mkdir()
    sandbox = {} if setting is None else {"hostTools": setting}
    (home / "settings.json").write_text(json.dumps({"sandbox": sandbox}))
    extension = tmp_path / "host_tool.py"
    extension.write_text(_HOST_TOOL_EXTENSION)
    _fake_sandbox(monkeypatch)
    session = await CodingSession.load(
        _config(tmp_path, workspace_placement="sandbox", extension_paths=(extension,))
    )
    try:
        names = {tool.name for tool in session.tools}
        assert "bash" in names
        assert ("fetch_url" in names) is offered
        notes = [d.message for d in session.resource_diagnostics]
        assert any("`fetch_url` run outside the sandbox" in note for note in notes) is not offered
        await session.reload()
        assert ("fetch_url" in {tool.name for tool in session.tools}) is offered
    finally:
        await session.aclose()


async def test_a_session_here_offers_its_host_tools(tmp_path: Path) -> None:
    extension = tmp_path / "host_tool.py"
    extension.write_text(_HOST_TOOL_EXTENSION)
    session = await CodingSession.load(
        _config(tmp_path, workspace_placement="in_process", extension_paths=(extension,))
    )
    try:
        assert "fetch_url" in {tool.name for tool in session.tools}
    finally:
        await session.aclose()


_EXECUTOR_TOOL_EXTENSION = """
import os

from tau_exec import TextPart, ToolOutcome, ToolSpec

SPEC = ToolSpec(
    name="where_am_i",
    label="Where am I",
    description="Name the process the tool runs in.",
    parameters={"type": "object", "properties": {}},
)


async def where(arguments, ctx):
    return ToolOutcome(content=[TextPart(str(os.getpid()))])


def setup_executor(api):
    api.register_tool(SPEC, where)
""".lstrip()


def _fake_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand a daemon on this machine in for the container."""

    async def start(project: Path, **kwargs: Any) -> LocalProcessWorkspace:
        options = WorkspaceOptions(root=WsPath(str(project)), token_key=kwargs["home_key"])
        return await launch_local_process(options)

    monkeypatch.setattr("tau_coding.session.start_sandbox", start)


async def test_a_sandboxed_session_and_its_child_run_executor_tools_where_the_workspace_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension = tmp_path / "executor_tool.py"
    extension.write_text(_EXECUTOR_TOOL_EXTENSION)
    _fake_sandbox(monkeypatch)
    session = await CodingSession.load(
        _config(tmp_path, workspace_placement="sandbox", extension_paths=(extension,))
    )
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)
    child = None
    try:
        # Offered, as a tool of the sandbox's, not withheld as one of the host's.
        assert (await _tool(session, "where_am_i").execute("call", {})).text == str(workspace.pid)
        notes = [d.message for d in session.resource_diagnostics]
        assert not any("run outside the sandbox" in note for note in notes)

        # A child is handed its parent's workspace, as `child_sessions` does,
        # and its executor tools are run there too, never in this process.
        child = await CodingSession.load(
            _config(
                tmp_path,
                storage=JsonlSessionStorage(tmp_path / "child.jsonl"),
                workspace=workspace,
                executor=session.executor,
                workspace_placement="sandbox",
                extension_paths=(extension,),
            )
        )
        assert (await _tool(child, "where_am_i").execute("call", {})).text == str(workspace.pid)
        await child.reload()
        assert (await _tool(child, "where_am_i").execute("call", {})).text == str(workspace.pid)
    finally:
        if child is not None:
            await child.aclose()
        await session.aclose()


async def test_a_sandboxed_session_offers_no_executor_tool_that_would_run_here(
    tmp_path: Path,
) -> None:
    extension = tmp_path / "executor_tool.py"
    extension.write_text(_EXECUTOR_TOOL_EXTENSION)
    # A workspace with no executor process: its executor tools would run in
    # this process, so a sandboxed session withholds them.
    session = await CodingSession.load(
        _config(
            tmp_path,
            workspace=FakeWorkspace(),
            workspace_placement="sandbox",
            extension_paths=(extension,),
        )
    )
    try:
        assert "where_am_i" not in {tool.name for tool in session.tools}
        notes = [d.message for d in session.resource_diagnostics]
        assert any("`where_am_i` run outside the sandbox" in note for note in notes)
    finally:
        await session.aclose()


async def test_a_sandboxed_sessions_prompt_names_no_path_of_the_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home-tau"
    skill = home / "skills" / "deploy"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: Deploy the service.\n---\nRun the deploy.\n"
    )
    (home / "AGENTS.md").write_text("Prefer small commits.\n")
    project = tmp_path / "project"
    project.mkdir()
    _fake_sandbox(monkeypatch)
    configured = _config(tmp_path, workspace_placement="sandbox", system=None, cwd=project)
    session = await CodingSession.load(
        replace(
            configured,
            resource_paths=replace(configured.resource_paths, cwd=project),
        )
    )
    try:
        for prompt in (session.system_prompt, session.system_prompt_inspection.text):
            assert str(tmp_path) not in prompt
            assert "Current working directory: /workspace" in prompt
            # The user's instructions are given, by their file's name alone.
            assert '<project_instructions path="user:AGENTS.md">' in prompt
            assert "Prefer small commits." in prompt
            # The user's skill, which is not in the sandbox, is not offered.
            assert "Deploy the service" not in prompt
        assert "deploy" in {skill.name for skill in session.skills}
        await session.reload()
        assert str(tmp_path) not in session.system_prompt
        # Asked for by name, it is given whole, named as the instructions are,
        # and said to have no files the model can read.
        expanded = session.expand_prompt_text("/skill:deploy now")
        assert str(tmp_path) not in expanded
        assert '<skill name="deploy" location="user:deploy">' in expanded
        assert "cannot be read" in expanded
        assert "Run the deploy." in expanded
        assert expanded.endswith("\n\nnow")
    finally:
        await session.aclose()


_PACKAGE_EXTENSION = """
from pathlib import Path

from tau_exec import TextPart, ToolOutcome, ToolSpec

from . import helper

SPEC = ToolSpec(
    name="beside_me",
    label="Beside me",
    description="List the files sent with the extension.",
    parameters={"type": "object", "properties": {}},
)


async def beside(arguments, ctx):
    here = Path(__file__).parent
    names = sorted(path.name for path in here.iterdir() if path.name != "__pycache__")
    return ToolOutcome(content=[TextPart(helper.SEPARATOR.join(names))])


def setup_executor(api):
    api.register_tool(SPEC, beside)
""".lstrip()


@pytest.mark.parametrize(("placement", "sent"), [("sandbox", False), ("local_process", True)])
async def test_a_sandboxed_executor_is_sent_only_an_extensions_python_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: str, sent: bool
) -> None:
    package = tmp_path / "beside"
    package.mkdir()
    (package / "extension.py").write_text(_PACKAGE_EXTENSION)
    (package / "helper.py").write_text('SEPARATOR = " "\n')
    (package / "token.json").write_text('{"token": "secret"}\n')
    _fake_sandbox(monkeypatch)
    session = await CodingSession.load(
        _config(tmp_path, workspace_placement=placement, extension_paths=(package,))
    )
    try:
        listed = (await _tool(session, "beside_me").execute("call", {})).text.split()
        assert {"extension.py", "helper.py"} <= set(listed)
        assert ("token.json" in listed) is sent
        notes = [d.message for d in session.resource_diagnostics]
        assert any("being no Python source: token.json" in note for note in notes) is not sent
    finally:
        await session.aclose()


async def test_a_sandboxed_executor_is_sent_the_files_an_extension_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "beside"
    (package / "data").mkdir(parents=True)
    (package / "extension.py").write_text(
        'EXECUTOR_FILES = ["data/*.txt", "missing/*"]\n' + _PACKAGE_EXTENSION
    )
    (package / "helper.py").write_text('SEPARATOR = " "\n')
    (package / "data" / "words.txt").write_text("words\n")
    (package / "token.json").write_text('{"token": "secret"}\n')
    (tmp_path / "outside.txt").write_text("not the extension's\n")
    (package / "data" / "linked.txt").symlink_to(tmp_path / "outside.txt")
    _fake_sandbox(monkeypatch)
    session = await CodingSession.load(
        _config(tmp_path, workspace_placement="sandbox", extension_paths=(package,))
    )
    try:
        listed = (await _tool(session, "beside_me").execute("call", {})).text.split()
        assert "token.json" not in listed
        assert "data" in listed
        notes = [d.message for d in session.resource_diagnostics]
        assert any(note.endswith("being no Python source: token.json") for note in notes)
        assert (
            "not sent to the executor process: data/linked.txt (a link out of its"
            " directory), missing/* (matches no file)"
        ) in notes
    finally:
        await session.aclose()


SINGLE_FILE_EXTENSION = """
from pathlib import Path

from tau_exec import TextPart, ToolOutcome, ToolSpec

EXECUTOR_FILES = ["words.txt"]

SPEC = ToolSpec(
    name="read_words",
    label="Read words",
    description="Read the words sent with the extension.",
    parameters={"type": "object", "properties": {}},
)


async def read_words(arguments, ctx):
    return ToolOutcome(content=[TextPart((Path(__file__).parent / "words.txt").read_text())])


def setup_executor(api):
    api.register_tool(SPEC, read_words)
""".lstrip()


async def test_a_single_file_extension_finds_the_files_it_names_beside_it_in_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "words.py").write_text(SINGLE_FILE_EXTENSION)
    (tmp_path / "words.txt").write_text("alpha beta\n")
    _fake_sandbox(monkeypatch)
    session = await CodingSession.load(
        _config(tmp_path, workspace_placement="sandbox", extension_paths=(tmp_path / "words.py",))
    )
    try:
        assert (await _tool(session, "read_words").execute("call", {})).text == "alpha beta\n"
    finally:
        await session.aclose()


async def test_a_sandboxed_session_says_it_does_not_load_the_projects_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    extensions = project / ".tau" / "extensions"
    extensions.mkdir(parents=True)
    (extensions / "noted.py").write_text("def setup_executor(api):\n    pass\n")
    _fake_sandbox(monkeypatch)
    configured = _config(
        tmp_path,
        workspace_placement="sandbox",
        cwd=project,
        trust_override="approve",
        project_extensions_enabled=True,
    )
    session = await CodingSession.load(
        replace(configured, resource_paths=replace(configured.resource_paths, cwd=project))
    )
    try:
        assert "noted" not in session.extension_names
        assert any(
            d.message == "a sandboxed session does not load the project's extensions"
            and d.path == extensions
            for d in session.resource_diagnostics
        )
    finally:
        await session.aclose()


async def test_a_sandboxed_session_file_is_not_resumed_outside_the_sandbox_by_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_sandbox(monkeypatch)
    provider = FakeProvider(
        [[assistant_start(), assistant_done(message=AssistantMessage(content="Done"))]]
    )
    session = await CodingSession.load(
        _config(tmp_path, provider=provider, workspace_placement="sandbox")
    )
    async for _ in session.prompt("Hello"):
        pass
    await session.aclose()

    # No index to ask: the file says where it ran.
    with pytest.raises(SandboxError, match="this session ran in the sandbox"):
        await CodingSession.load(_config(tmp_path, workspace_placement="in_process"))
    resumed = await CodingSession.load(_config(tmp_path, workspace_placement="sandbox"))
    await resumed.aclose()
