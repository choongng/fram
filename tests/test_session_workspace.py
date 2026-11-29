"""A coding session's workspace: whose it is, who closes it, and which tools get it."""

from __future__ import annotations

import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from tau_agent import ImageContent
from tau_agent.session import JsonlSessionStorage, ModelChangeEntry, SessionInfoEntry
from tau_ai import FakeProvider
from tau_coding import (
    CodingSession,
    CodingSessionConfig,
    IdentityPathMap,
    SessionManager,
    TauPaths,
    TauResourcePaths,
)
from tau_coding.project_trust import ProjectTrustRequest, TrustChoice
from tau_exec import (
    JobSpec,
    LocalExecutor,
    LocalWorkspace,
    ModelHints,
    Workspace,
    WorkspaceInfo,
    WsPath,
)
from tau_exec.builtin_tools import register_bash_tool, register_read_tool
from tau_exec.line_anchors import anchor_hash
from tau_exec.testing import FAKE_ROOT, FakeWorkspace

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
    }
    values.update(overrides)
    return CodingSessionConfig(**values)  # type: ignore[arg-type]


class ElsewhereWorkspace(FakeWorkspace):
    """A fake that says it is not on this machine, as a container's would."""

    async def info(self) -> WorkspaceInfo:
        return replace(await super().info(), placement="container", workspace_id="box-1")


class ClosingRecorder(FakeWorkspace):
    """A workspace that counts how often it was closed."""

    closes = 0

    async def aclose(self) -> None:
        self.closes += 1
        await super().aclose()


WHERE_EXTENSION = """
from tau_exec import TextPart, ToolOutcome, ToolSpec

SEEN = []


HINTS = []


async def where(arguments, ctx):
    HINTS.append(ctx.hints)
    return ToolOutcome(content=[TextPart((await ctx.workspace.info()).root)])


def setup_executor(api):
    api.register_tool(
        ToolSpec(
            name="where",
            label="where",
            description="Say where the workspace is rooted.",
            parameters={"type": "object", "properties": {}},
        ),
        where,
    )


def setup_loop(api):
    api.on("session_start", lambda event, ctx: SEEN.append(ctx.workspace))
    api.events.on("seen", lambda sink: sink.extend(SEEN))
    api.events.on("hints", lambda sink: sink.extend(HINTS))
"""


def _with_where_extension(tmp_path: Path) -> Path:
    """Install the `where` extension for sessions loaded under `tmp_path`."""
    directory = tmp_path / "home-tau" / "extensions"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "where.py").write_text(WHERE_EXTENSION, encoding="utf-8")
    return tmp_path


def _tool(session: CodingSession, name: str):  # type: ignore[no-untyped-def]
    return next(tool for tool in session.tools if tool.name == name)


async def test_a_session_makes_the_local_workspace_over_its_directory_and_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await CodingSession.load(_config(tmp_path))
    workspace = session.workspace
    closes: list[str] = []
    original = workspace.aclose

    async def aclose() -> None:
        closes.append("closed")
        await original()

    monkeypatch.setattr(workspace, "aclose", aclose)

    assert isinstance(workspace, LocalWorkspace)
    assert (await workspace.info()).root == str(tmp_path)

    await session.aclose()
    await session.aclose()

    assert closes == ["closed"]


@pytest.mark.parametrize(
    ("failing", "overrides"),
    [
        ("ProjectTrustCoordinator.resolve_workspace", {}),
        ("_load_session_resources", {}),
        # With no provider passed, one is chosen after the project is read.
        ("_prepare_provider_selection", {"provider": None}),
        ("_default_tools", {}),
        ("CodingSession._persist_active_tool_history_repairs", {}),
        # The session is built by now and closes the workspace itself.
        ("CodingSession._refresh_runtime_model_limits", {}),
    ],
)
async def test_the_workspace_a_session_made_is_closed_when_loading_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
    overrides: dict[str, object],
) -> None:
    closed: list[LocalWorkspace] = []
    original = LocalWorkspace.aclose

    async def aclose(self: LocalWorkspace) -> None:
        closed.append(self)
        await original(self)

    async def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("could not go on")

    monkeypatch.setattr(LocalWorkspace, "aclose", aclose)
    monkeypatch.setattr(f"tau_coding.session.{failing}", fail)

    with pytest.raises(RuntimeError, match="could not go on"):
        await CodingSession.load(_config(tmp_path, **overrides))

    assert len(closed) == 1


async def test_a_passed_workspace_is_left_open_when_loading_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("could not read the project")

    monkeypatch.setattr("tau_coding.session._load_session_resources", fail)
    workspace = ClosingRecorder()

    with pytest.raises(RuntimeError):
        await CodingSession.load(_config(tmp_path, workspace=workspace))

    assert workspace.closes == 0


async def test_a_workspace_the_caller_passed_is_used_and_left_open(tmp_path: Path) -> None:
    workspace = ClosingRecorder()
    session = await CodingSession.load(_config(tmp_path, workspace=workspace))

    assert session.workspace is workspace

    await session.aclose()

    assert workspace.closes == 0


async def test_a_session_takes_its_workspace_from_the_executor_it_was_given(
    tmp_path: Path,
) -> None:
    workspace = ClosingRecorder()
    session = await CodingSession.load(_config(tmp_path, executor=LocalExecutor(workspace)))

    assert session.workspace is workspace

    await session.aclose()

    assert workspace.closes == 0


async def test_a_passed_workspace_wins_over_the_executors(tmp_path: Path) -> None:
    fork = FakeWorkspace(root="/fake-workspace/fork")
    session = await CodingSession.load(
        _config(tmp_path, executor=LocalExecutor(FakeWorkspace()), workspace=fork)
    )

    assert session.workspace is fork
    await session.aclose()


async def test_an_extensions_executor_tool_acts_on_the_session_that_calls_it(
    tmp_path: Path,
) -> None:
    workspace = FakeWorkspace()
    session = await CodingSession.load(
        _config(_with_where_extension(tmp_path), workspace=workspace)
    )
    await session.emit_pending_session_start()
    seen: list[Workspace] = []
    session.extension_runtime.bus_emit("seen", seen)

    result = await _tool(session, "where").execute("call-1", {})

    # Not the directory the runtime was loaded for, which is `tmp_path`.
    assert result.text == FAKE_ROOT
    # `ctx.workspace` in a handler is the same handle.
    assert seen == [workspace]
    await session.aclose()


async def test_a_child_session_acts_on_its_own_workspace(tmp_path: Path) -> None:
    child_dir = tmp_path / "child"
    child_dir.mkdir()
    parent = await CodingSession.load(_config(_with_where_extension(tmp_path)))
    child = await CodingSession.load(
        _config(
            _with_where_extension(tmp_path),
            cwd=child_dir,
            storage=JsonlSessionStorage(tmp_path / "child.jsonl"),
        )
    )

    assert child.workspace is not parent.workspace
    assert (await _tool(parent, "where").execute("call-1", {})).text == str(tmp_path)
    assert (await _tool(child, "where").execute("call-2", {})).text == str(child_dir)

    await child.aclose()
    # Closing the child leaves the parent's workspace usable.
    assert (await _tool(parent, "where").execute("call-3", {})).text == str(tmp_path)
    await parent.aclose()


def _tool_section(session: CodingSession) -> list[tuple[str, str, object]]:
    """What the model is told about each of a session's tools."""
    return [(tool.name, tool.description, tool.parameters) for tool in session.tools]


async def test_a_child_given_its_parents_executor_offers_the_same_tools(tmp_path: Path) -> None:
    home = _with_where_extension(tmp_path)
    workspace = FakeWorkspace({"notes.txt": "parent\n"}, forkable=True)
    parent = await CodingSession.load(_config(home, workspace=workspace))
    fork = await workspace.fork(kind="worktree", label="child")
    fork.add_file("notes.txt", "fork\n")

    child = await CodingSession.load(
        _config(
            home,
            executor=parent.executor,
            workspace=fork,
            storage=JsonlSessionStorage(tmp_path / "child.jsonl"),
        )
    )

    assert child.executor is parent.executor
    assert _tool_section(child) == _tool_section(parent)
    # The same tools, each acting on the session that called it.
    fork_root = (await fork.info()).root
    assert (await _tool(child, "where").execute("call-1", {})).text == fork_root
    assert (await _tool(parent, "where").execute("call-2", {})).text == FAKE_ROOT
    assert "fork" in (await _tool(child, "read").execute("call-3", {"path": "notes.txt"})).text
    assert "parent" in (await _tool(parent, "read").execute("call-4", {"path": "notes.txt"})).text

    await child.aclose()
    # Neither the executor nor the fork was the child's to close.
    assert "parent" in (await _tool(parent, "read").execute("call-5", {"path": "notes.txt"})).text
    assert (await fork.info()).root == fork_root
    await parent.aclose()


async def test_a_session_keeps_one_executor_across_a_reload(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path))
    executor = session.executor
    assert executor is not None
    assert [spec.name for spec in await executor.tool_specs()] == ["read", "write", "edit", "bash"]

    await session.reload()

    assert session.executor is executor
    await session.aclose()


async def test_a_session_given_its_tools_has_no_executor(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path, tools=[]))

    assert session.executor is None
    await session.aclose()


async def test_an_extension_can_reach_the_sessions_executor(tmp_path: Path) -> None:
    directory = tmp_path / "home-tau" / "extensions"
    directory.mkdir(parents=True)
    (directory / "which.py").write_text(
        "def setup_loop(api):\n"
        "    api.events.on('executor', lambda sink: sink.append(api.context.executor))\n",
        encoding="utf-8",
    )
    session = await CodingSession.load(_config(tmp_path))
    seen: list[object] = []

    session.extension_runtime.bus_emit("executor", seen)

    assert seen == [session.executor]
    await session.aclose()


async def test_a_reload_keeps_the_sessions_workspace_open(tmp_path: Path) -> None:
    workspace = ClosingRecorder()
    session = await CodingSession.load(
        _config(_with_where_extension(tmp_path), workspace=workspace)
    )

    await session.reload()

    assert session.workspace is workspace
    assert workspace.closes == 0
    assert workspace.closed is False
    assert (await _tool(session, "where").execute("call-1", {})).text == FAKE_ROOT
    await session.aclose()


async def test_resuming_a_session_of_another_directory_moves_to_its_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    second_cwd = tmp_path / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    first_record = manager.create_session(cwd=first_cwd, model="fake", title="First")
    second_record = manager.create_session(cwd=second_cwd, model="fake", title="Second")
    second_storage = JsonlSessionStorage(second_record.path)
    session = await CodingSession.load(
        _config(
            tmp_path,
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
        )
    )
    await second_storage.append(SessionInfoEntry(cwd=str(second_record.cwd)))
    await second_storage.append(ModelChangeEntry(model="fake"))
    first_workspace = session.workspace
    first_executor = session.executor
    assert first_executor is not None
    first_tools = [spec.name for spec in await first_executor.tool_specs()]
    closes: list[str] = []
    original = first_workspace.aclose

    async def aclose() -> None:
        closes.append("closed")
        await original()

    monkeypatch.setattr(first_workspace, "aclose", aclose)

    await session.resume(second_record.id)

    assert (await session.workspace.info()).root == str(second_cwd)
    # The workspace the session made for the first directory is released.
    assert closes == ["closed"]
    # The executor moved with it, so a child given it acts on the new directory.
    assert session.executor is not None
    assert session.executor is not first_executor
    assert await session.executor.workspace() is session.workspace
    assert [spec.name for spec in await session.executor.tool_specs()] == first_tools
    await session.aclose()
    assert closes == ["closed"]


@pytest.mark.parametrize("handle", ["workspace", "executor"])
async def test_a_host_workspace_is_not_carried_to_a_session_of_another_directory(
    tmp_path: Path, handle: str
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    second_cwd = tmp_path / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    first_record = manager.create_session(cwd=first_cwd, model="fake", title="First")
    second_record = manager.create_session(cwd=second_cwd, model="fake", title="Second")
    same_record = manager.create_session(cwd=first_cwd, model="fake", title="Same")
    for record in (second_record, same_record):
        storage = JsonlSessionStorage(record.path)
        await storage.append(SessionInfoEntry(cwd=str(record.cwd)))
        await storage.append(ModelChangeEntry(model="fake"))
    # A workspace somewhere else: its root is no directory on this machine, so
    # only where the sessions were recorded can say whether they match.
    workspace = FakeWorkspace()
    passed: dict[str, object] = (
        {"workspace": workspace}
        if handle == "workspace"
        else {"executor": LocalExecutor(workspace)}
    )
    session = await CodingSession.load(
        _config(
            tmp_path,
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
            **passed,
        )
    )

    with pytest.raises(ValueError, match="Cannot resume session") as error:
        await session.resume(second_record.id)

    assert str(error.value) == (
        f"Cannot resume session {second_record.id} here: it was recorded in {second_cwd}, "
        f"and this session's workspace was passed in for {first_cwd}. Resume it from a "
        f"session started in {second_cwd}."
    )
    assert session.session_id == first_record.id
    # A session recorded in the handle's own directory is resumed on it.
    await session.resume(same_record.id)
    assert session.session_id == same_record.id
    assert session.workspace is workspace
    await session.aclose()


async def test_a_tool_call_is_told_about_the_model_active_when_it_runs(tmp_path: Path) -> None:
    session = await CodingSession.load(
        _config(_with_where_extension(tmp_path), tool_result_inline_tokens=100)
    )
    where = _tool(session, "where")

    await where.execute("call-1", {})
    session._image_support.supported = False  # what a switch to a text-only model does
    await where.execute("call-2", {})

    hints: list[ModelHints] = []
    session.extension_runtime.bus_emit("hints", hints)
    # 100 tokens inline at four characters a token.
    assert hints == [
        ModelHints(accepts_images=True, max_image_bytes=None, keep_copy_over_bytes=400),
        ModelHints(accepts_images=False, max_image_bytes=None, keep_copy_over_bytes=400),
    ]
    await session.aclose()


async def test_the_read_tool_reads_from_the_sessions_workspace(tmp_path: Path) -> None:
    workspace = FakeWorkspace()
    await workspace.write_file("notes.txt", b"from the workspace\n")
    (tmp_path / "notes.txt").write_text("from the directory\n")
    session = await CodingSession.load(_config(tmp_path, workspace=workspace))

    result = await _tool(session, "read").execute("call-1", {"path": "notes.txt"})

    assert result.text == f"1#{anchor_hash('from the workspace')}| from the workspace"
    await session.aclose()


async def test_the_read_tool_is_told_whether_the_active_model_takes_images(
    tmp_path: Path,
) -> None:
    output = BytesIO()
    Image.new("RGB", (4, 4), "navy").save(output, format="PNG")
    (tmp_path / "dot.png").write_bytes(output.getvalue())
    session = await CodingSession.load(_config(tmp_path))
    read = _tool(session, "read")

    seen = await read.execute("call-1", {"path": "dot.png"})
    session._image_support.supported = False  # what a switch to a text-only model does
    omitted = await read.execute("call-2", {"path": "dot.png"})

    assert any(isinstance(block, ImageContent) for block in seen.content)
    assert "current model does not support image input" in omitted.text
    assert not any(isinstance(block, ImageContent) for block in omitted.content)
    await session.aclose()


async def test_write_and_edit_change_the_sessions_workspace(tmp_path: Path) -> None:
    workspace = FakeWorkspace()
    session = await CodingSession.load(_config(tmp_path, workspace=workspace))

    wrote = await _tool(session, "write").execute(
        "call-1", {"path": "notes.txt", "content": "alpha\n"}
    )
    edited = await _tool(session, "edit").execute(
        "call-2", {"path": "notes.txt", "edits": [{"oldText": "alpha", "newText": "beta"}]}
    )

    assert wrote.text == f"Successfully wrote to {FAKE_ROOT}/notes.txt."
    assert edited.text == f"Successfully replaced 1 block(s) in {FAKE_ROOT}/notes.txt."
    assert (await workspace.read_file("notes.txt")).data == b"beta\n"
    assert not (tmp_path / "notes.txt").exists()
    await session.aclose()


async def test_bash_and_the_users_shell_commands_run_in_the_sessions_workspace(
    tmp_path: Path,
) -> None:
    workspace = FakeWorkspace()
    workspace.script("make", output="built\n", exit_code=2)
    workspace.script("ls", output="notes.txt\n")
    session = await CodingSession.load(_config(tmp_path, workspace=workspace))

    ran = await _tool(session, "bash").execute(
        "call-1", {"description": "Testing", "command": "make", "timeout": 5}
    )
    typed = await session.run_terminal_command("ls", add_to_context=False)

    assert ran.text == "built\n\n\nCommand exited with code 2"
    assert typed.output == "notes.txt\n"
    assert typed.ok
    # The model's command is bounded; the one the user typed is not.
    assert [(spec.command, spec.timeout) for spec in workspace.exec_calls] == [
        ("make", 5.0),
        ("ls", None),
    ]
    await session.aclose()


async def test_a_session_offers_the_tools_its_executor_publishes(tmp_path: Path) -> None:
    shared = FakeWorkspace()
    fork = FakeWorkspace(root="/fake-workspace/fork")
    fork.script("pwd", output="/fake-workspace/fork\n")
    executor = LocalExecutor(shared)
    register_read_tool(executor)
    await register_bash_tool(executor)
    session = await CodingSession.load(_config(tmp_path, executor=executor, workspace=fork))

    assert [tool.name for tool in session.tools] == ["read", "bash", "history"]

    ran = await _tool(session, "bash").execute(
        "call-1", {"description": "Testing", "command": "pwd"}
    )

    # The executor is shared; the call acted on this session's own workspace.
    assert ran.text == "/fake-workspace/fork\n"
    assert shared.exec_calls == []
    await session.aclose()


async def test_a_session_without_an_executor_offers_the_builtin_tools(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path))

    assert [tool.name for tool in session.tools] == ["read", "write", "edit", "bash", "history"]
    await session.aclose()


def _skill(description: str) -> str:
    return f"---\ndescription: {description}\n---\nDo it.\n"


async def test_a_sessions_project_resources_are_read_from_its_workspace(tmp_path: Path) -> None:
    # The session's directory on this machine holds a project of its own. A
    # session whose workspace is elsewhere must not take it for its project.
    (tmp_path / "AGENTS.md").write_text("HOST-INSTRUCTIONS")
    (tmp_path / ".tau" / "skills" / "host-skill").mkdir(parents=True)
    (tmp_path / ".tau" / "skills" / "host-skill" / "SKILL.md").write_text(_skill("host"))
    (tmp_path / ".tau" / "prompts").mkdir()
    (tmp_path / ".tau" / "prompts" / "host-prompt.md").write_text("host")
    (tmp_path / ".tau" / "APPEND_SYSTEM.md").write_text("HOST-APPEND")
    # The user's own resources are on this machine wherever the workspace is.
    (tmp_path / "home-tau" / "skills" / "user-skill").mkdir(parents=True)
    (tmp_path / "home-tau" / "skills" / "user-skill" / "SKILL.md").write_text(_skill("user"))
    (tmp_path / "home-tau" / "AGENTS.md").write_text("USER-INSTRUCTIONS")
    workspace = ElsewhereWorkspace(
        {
            ".git/HEAD": "ref: refs/heads/main\n",
            "AGENTS.md": "WORKSPACE-INSTRUCTIONS",
            # The same instructions under a second name are given once.
            ".tau/AGENTS.md": "WORKSPACE-INSTRUCTIONS",
            ".tau/skills/ws-skill/SKILL.md": _skill("workspace"),
            ".agents/skills/shared-skill/SKILL.md": _skill("shared"),
            ".tau/prompts/ws-prompt.md": "From the workspace.",
            ".tau/APPEND_SYSTEM.md": "WORKSPACE-APPEND",
        }
    )

    session = await CodingSession.load(
        _config(tmp_path, workspace=workspace, system=None, trust_override="approve")
    )

    assert [skill.name for skill in session.skills] == ["shared-skill", "user-skill", "ws-skill"]
    assert [str(skill.path) for skill in session.skills] == [
        f"{FAKE_ROOT}/.agents/skills/shared-skill/SKILL.md",
        str(tmp_path / "home-tau" / "skills" / "user-skill" / "SKILL.md"),
        f"{FAKE_ROOT}/.tau/skills/ws-skill/SKILL.md",
    ]
    assert [template.name for template in session.prompt_templates] == ["ws-prompt"]
    assert [(file.path, file.content) for file in session.context_files] == [
        (str(tmp_path / "home-tau" / "AGENTS.md"), "USER-INSTRUCTIONS"),
        (f"{FAKE_ROOT}/AGENTS.md", "WORKSPACE-INSTRUCTIONS"),
    ]
    assert "WORKSPACE-APPEND" in session.system_prompt
    assert "HOST-" not in session.system_prompt
    await session.aclose()


async def test_a_reload_reads_the_projects_resources_from_the_workspace_again(
    tmp_path: Path,
) -> None:
    workspace = FakeWorkspace({"AGENTS.md": "FIRST"})
    session = await CodingSession.load(
        _config(tmp_path, workspace=workspace, system=None, trust_override="approve")
    )
    workspace.add_file("AGENTS.md", "SECOND")
    workspace.add_file(".tau/skills/late/SKILL.md", _skill("added later"))

    await session.reload()

    assert [file.content for file in session.context_files] == ["SECOND"]
    assert [skill.name for skill in session.skills] == ["late"]
    await session.aclose()


async def test_a_childs_resources_can_be_read_from_another_workspace(tmp_path: Path) -> None:
    parent = FakeWorkspace({"AGENTS.md": "COMMITTED"}, forkable=True)
    fork = await parent.fork(kind="worktree", label="child")
    # Written after the fork was made: the fork's copy does not have them.
    parent.add_file("AGENTS.md", "UNCOMMITTED")
    parent.add_file(".tau/skills/new/SKILL.md", _skill("new"))

    own = await CodingSession.load(
        _config(tmp_path, workspace=fork, system=None, trust_override="approve")
    )
    pinned = await CodingSession.load(
        _config(
            tmp_path,
            workspace=fork,
            resources_workspace=parent,
            system=None,
            trust_override="approve",
            storage=JsonlSessionStorage(tmp_path / "pinned.jsonl"),
        )
    )

    assert [file.content for file in own.context_files] == ["COMMITTED"]
    assert own.skills == ()
    assert [file.content for file in pinned.context_files] == ["UNCOMMITTED"]
    assert [str(skill.path) for skill in pinned.skills] == [f"{FAKE_ROOT}/.tau/skills/new/SKILL.md"]
    # Only the resources: the session still acts on its own workspace.
    assert pinned.workspace is fork

    parent.add_file(".tau/skills/later/SKILL.md", _skill("later"))
    await pinned.reload()

    assert [skill.name for skill in pinned.skills] == ["later", "new"]
    await own.aclose()
    await pinned.aclose()


async def test_an_untrusted_project_in_the_workspace_is_not_read(tmp_path: Path) -> None:
    workspace = FakeWorkspace(
        {"AGENTS.md": "WORKSPACE-INSTRUCTIONS", ".tau/skills/ws-skill/SKILL.md": _skill("ws")}
    )

    session = await CodingSession.load(
        _config(tmp_path, workspace=workspace, system=None, trust_override="decline")
    )

    assert session.skills == ()
    assert session.context_files == ()
    await session.aclose()


def _fram_config(tmp_path: Path, **overrides: object) -> CodingSessionConfig:
    """A session whose project folder is `.fram` by configuration, not by environment."""
    paths = TauPaths(
        home=tmp_path / "home-tau", agents_home=tmp_path / "home-agents", project_dirname=".fram"
    )
    resource_paths = TauResourcePaths(
        root=paths.home, cwd=tmp_path, agents_root=paths.agents_home, paths=paths
    )
    return _config(tmp_path, resource_paths=resource_paths, system=None, **overrides)


async def test_the_project_folder_read_is_the_configured_one_trust_checked(
    tmp_path: Path,
) -> None:
    asked: list[ProjectTrustRequest] = []

    async def approve(request: ProjectTrustRequest) -> TrustChoice:
        asked.append(request)
        return "trust-run"

    workspace = FakeWorkspace(
        {
            ".fram/skills/ours/SKILL.md": _skill("ours"),
            ".fram/APPEND_SYSTEM.md": "FRAM-APPEND",
            ".tau/skills/other/SKILL.md": _skill("other"),
            ".tau/SYSTEM.md": "TAU-SYSTEM",
        }
    )

    session = await CodingSession.load(
        _fram_config(tmp_path, workspace=workspace, trust_interactive=True, trust_prompt=approve)
    )

    # Trust was asked about the folder that is then read, and only it is read.
    assert len(asked) == 1
    assert [str(path) for path in asked[0].resources.sample_paths] == [
        f"{FAKE_ROOT}/.fram/skills/ours/SKILL.md",
        f"{FAKE_ROOT}/.fram/APPEND_SYSTEM.md",
    ]
    assert [skill.name for skill in session.skills] == ["ours"]
    assert "FRAM-APPEND" in session.system_prompt
    assert "TAU-SYSTEM" not in session.system_prompt
    await session.aclose()


async def test_a_folder_trust_did_not_check_is_not_read(tmp_path: Path) -> None:
    # Under the configured name there is nothing protected, so nothing is asked.
    # What sits under another name was never checked and must stay unread.
    workspace = FakeWorkspace(
        {".tau/skills/other/SKILL.md": _skill("other"), ".tau/SYSTEM.md": "TAU-SYSTEM"}
    )

    session = await CodingSession.load(_fram_config(tmp_path, workspace=workspace))

    assert session.project_trust_resolution is not None
    assert session.project_trust_resolution.source == "empty"
    assert session.skills == ()
    assert "TAU-SYSTEM" not in session.system_prompt
    await session.aclose()


async def test_instructions_are_found_from_the_project_root_down_to_the_workspace_root(
    tmp_path: Path,
) -> None:
    workspace = FakeWorkspace(
        {
            "/repo/pyproject.toml": "",
            "/repo/AGENTS.md": "ROOT",
            "/repo/pkg/AGENTS.md": "PACKAGE",
            "/repo/pkg/sub/AGENTS.md": "HERE",
            "/AGENTS.md": "ABOVE-THE-PROJECT",
        },
        root="/repo/pkg/sub",
    )

    session = await CodingSession.load(
        _config(tmp_path, workspace=workspace, system=None, trust_override="approve")
    )

    assert [(file.path, file.content) for file in session.context_files] == [
        ("/repo/AGENTS.md", "ROOT"),
        ("/repo/pkg/AGENTS.md", "PACKAGE"),
        ("/repo/pkg/sub/AGENTS.md", "HERE"),
    ]
    await session.aclose()


async def test_trust_is_asked_about_the_workspaces_project_not_the_hosts_directory(
    tmp_path: Path,
) -> None:
    # Protected inputs in the session's directory on this machine. The session
    # works elsewhere, so they are neither a reason to ask nor loaded.
    (tmp_path / "AGENTS.md").write_text("HOST-INSTRUCTIONS")
    empty = await CodingSession.load(
        _config(tmp_path, workspace=FakeWorkspace({"README.md": "hello"}), system=None)
    )
    protected = await CodingSession.load(
        _config(
            tmp_path,
            workspace=FakeWorkspace({"AGENTS.md": "WORKSPACE-INSTRUCTIONS"}),
            system=None,
            storage=JsonlSessionStorage(tmp_path / "protected.jsonl"),
        )
    )

    assert empty.project_trust_resolution is not None
    assert empty.project_trust_resolution.source == "empty"
    assert empty.context_files == ()
    # Nobody was there to ask, so the workspace's project stays unread.
    assert protected.project_trust_resolution is not None
    assert protected.project_trust_resolution.trusted is False
    assert protected.context_files == ()
    assert any(
        diagnostic.kind == "project-trust" and f"{FAKE_ROOT}: untrusted" in diagnostic.message
        for diagnostic in protected.resource_diagnostics
    )
    await empty.aclose()
    await protected.aclose()


async def test_project_extension_code_on_this_machine_is_not_loaded_for_a_workspace_elsewhere(
    tmp_path: Path,
) -> None:
    extensions = tmp_path / ".tau" / "extensions"
    extensions.mkdir(parents=True)
    (extensions / "where.py").write_text(WHERE_EXTENSION, encoding="utf-8")

    own = await CodingSession.load(
        _config(tmp_path, trust_override="approve", project_extensions_enabled=True)
    )
    elsewhere = await CodingSession.load(
        _config(
            tmp_path,
            workspace=FakeWorkspace(),
            trust_override="approve",
            project_extensions_enabled=True,
            storage=JsonlSessionStorage(tmp_path / "elsewhere.jsonl"),
        )
    )

    # Approval was given for the workspace's project. The code under the
    # session's directory here is that project only for the session's own
    # workspace.
    assert "where" in [tool.name for tool in own.tools]
    assert "where" not in [tool.name for tool in elsewhere.tools]
    await elsewhere.reload()
    assert "where" not in [tool.name for tool in elsewhere.tools]
    await own.aclose()
    await elsewhere.aclose()


class UnderStateDir:
    """A map for an executor that holds copies of the host's files elsewhere."""

    def to_workspace(self, host_path: Path) -> WsPath:
        return WsPath(f"/state/host{host_path}")


async def test_a_host_only_skill_is_named_to_the_model_by_its_executor_path(
    tmp_path: Path,
) -> None:
    user_skill = tmp_path / "home-tau" / "skills" / "user-skill" / "SKILL.md"
    user_skill.parent.mkdir(parents=True)
    user_skill.write_text(_skill("user"))
    workspace = FakeWorkspace({".tau/skills/ws-skill/SKILL.md": _skill("workspace")})

    session = await CodingSession.load(
        _config(
            tmp_path,
            workspace=workspace,
            system=None,
            trust_override="approve",
            path_map=UnderStateDir(),
        )
    )

    assert session.path_map.to_workspace(user_skill) == f"/state/host{user_skill}"
    by_name = {skill.name: skill for skill in session.skills}
    # The skill keeps its own path, which is where this machine edits it.
    assert by_name["user-skill"].path == user_skill
    assert str(by_name["user-skill"].model_path) == f"/state/host{user_skill}"
    # A skill of the project is in the workspace already.
    assert str(by_name["ws-skill"].model_path) == f"{FAKE_ROOT}/.tau/skills/ws-skill/SKILL.md"
    assert f"In /state/host{user_skill.parent.parent}/, each at" in session.system_prompt
    assert f"In {FAKE_ROOT}/.tau/skills/, each at" in session.system_prompt
    assert f"In {user_skill.parent.parent}/" not in session.system_prompt
    invoked = session.expand_prompt_text("/skill:user-skill")
    assert f'location="/state/host{user_skill}"' in invoked
    assert f"References are relative to /state/host{user_skill.parent}." in invoked
    await session.reload()
    assert f"In /state/host{user_skill.parent.parent}/, each at" in session.system_prompt
    await session.aclose()


async def test_by_default_a_host_only_skill_is_named_by_its_own_path(tmp_path: Path) -> None:
    user_skill = tmp_path / "home-tau" / "skills" / "user-skill" / "SKILL.md"
    user_skill.parent.mkdir(parents=True)
    user_skill.write_text(_skill("user"))

    session = await CodingSession.load(_config(tmp_path, system=None))

    assert isinstance(session.path_map, IdentityPathMap)
    (skill,) = session.skills
    assert skill.workspace_path is None
    assert skill.model_path == user_skill
    assert f"In {user_skill.parent.parent}/, each at" in session.system_prompt
    await session.aclose()


async def test_a_workspace_rooted_at_a_link_reads_the_project_trust_looked_at(
    tmp_path: Path,
) -> None:
    # Trust looks at the directory the link leads to; the instructions of the
    # directory the link sits in are not that project's, and were not asked
    # about.
    outer = tmp_path / "outer"
    (outer / ".git").mkdir(parents=True)
    (outer / "AGENTS.md").write_text("OUTER-INSTRUCTIONS")
    target = tmp_path / "target"
    target.mkdir()
    (outer / "link").symlink_to(target, target_is_directory=True)
    workspace = LocalWorkspace(outer / "link")

    session = await CodingSession.load(_config(tmp_path, workspace=workspace, system=None))

    assert all("OUTER" not in file.content for file in session.context_files)
    await session.aclose()
    await workspace.aclose()


async def test_a_local_project_folder_that_is_the_users_is_read_once(tmp_path: Path) -> None:
    home_tau = tmp_path / "home-tau"
    (home_tau / "skills" / "user-skill").mkdir(parents=True)
    (home_tau / "skills" / "user-skill" / "SKILL.md").write_text(_skill("user"))
    (home_tau / "APPEND_SYSTEM.md").write_text("USER-APPEND")
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".tau").symlink_to(home_tau, target_is_directory=True)

    session = await CodingSession.load(
        _config(tmp_path, cwd=project, system=None, trust_override="approve")
    )

    assert session.system_prompt.count("USER-APPEND") == 1
    assert [skill.name for skill in session.skills] == ["user-skill"]
    assert [str(skill.path) for skill in session.skills] == [
        str(home_tau / "skills" / "user-skill" / "SKILL.md")
    ]
    await session.aclose()


async def test_a_local_context_file_that_is_a_link_is_named_by_where_it_leads(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / "CLAUDE.md").write_text("INSTRUCTIONS")
    (project / "AGENTS.md").symlink_to(project / "CLAUDE.md")

    session = await CodingSession.load(
        _config(tmp_path, cwd=project, system=None, trust_override="approve")
    )

    assert [(file.path, file.content) for file in session.context_files] == [
        (str(project / "CLAUDE.md"), "INSTRUCTIONS")
    ]
    await session.aclose()


@pytest.mark.skipif(os.name != "posix", reason="a local workspace runs jobs on POSIX only")
async def test_a_session_keeps_its_jobs_in_the_registry_of_the_tau_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TAU_JOBS_DIR", raising=False)
    session = await CodingSession.load(_config(tmp_path))
    try:
        job = await session.workspace.start_job(JobSpec(label="x", argv=["/bin/sh", "-c", "true"]))
        assert await job.wait(timeout=20) is not None
    finally:
        await session.aclose()

    # Not beside the session file: every session of this home lists the job.
    assert [path.name for path in (tmp_path / "home-tau" / "jobs").glob("*/*")] == [
        (await job.info()).id
    ]
