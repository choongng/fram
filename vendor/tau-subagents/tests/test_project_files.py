"""A project's agent types, settings and memory are read through its workspace.

The user's are files of this machine, in the Tau home. The project's are
wherever the project is, which the workspace knows and the extension does not.
"""

from pathlib import Path

import pytest
from tau_ai import FakeProvider
from tau_exec import LocalWorkspace
from tau_exec.testing import FAKE_ROOT, FakeWorkspace
from tau_wire import Disconnected, RemoteError
from test_extension import (
    RecordingSession,
    _agent_tool,
    _extension_module,
    _load_runtime,
    _patch_provider_factory,
    _submodule,
    _text_stream,
)

pytestmark = pytest.mark.anyio

# How a workspace fails to read: a file's errors, and a remote one's.
_UNREADABLE = (
    OSError("gone"),
    ValueError("no such path"),
    Disconnected("the connection ended"),
    RemoteError("failed", "the far side failed"),
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _agent(name: str, description: str = "d", **frontmatter: str) -> str:
    extra = "".join(f"{key}: {value}\n" for key, value in frontmatter.items())
    return f"---\ndescription: {description}\n{extra}---\nBody of {name}.\n"


async def test_project_settings_are_read_from_the_workspace(tmp_path: Path) -> None:
    _load_runtime(tmp_path)
    settings = _submodule("settings")
    home = tmp_path / "home"
    (home / ".tau").mkdir(parents=True)
    (home / ".tau" / "subagents.json").write_text(
        '{"maxConcurrent": 8, "graceTurns": 9}'
    )
    # Nothing of the project is on this machine's disk.
    workspace = FakeWorkspace({".tau/subagents.json": '{"maxConcurrent": 2}'})

    loaded = await settings.load_subagent_settings(workspace, home=home)  # type: ignore[attr-defined]
    assert loaded.max_concurrent == 2  # the project's wins
    assert loaded.grace_turns == 9  # the user's is kept

    user_only = settings.load_user_settings(home)  # type: ignore[attr-defined]
    assert user_only.max_concurrent == 8


async def test_a_project_settings_file_that_is_no_json_object_is_ignored(
    tmp_path: Path,
) -> None:
    _load_runtime(tmp_path)
    settings = _submodule("settings")
    home = tmp_path / "home"
    for content in ("{not json", "[1, 2]", b"\xff\xfe"):
        workspace = FakeWorkspace({".tau/subagents.json": content})
        loaded = await settings.load_subagent_settings(workspace, home=home)  # type: ignore[attr-defined]
        assert loaded == settings.SubagentSettings()  # type: ignore[attr-defined]


async def test_project_agent_types_are_read_from_the_workspace(
    tmp_path: Path,
) -> None:
    _load_runtime(tmp_path)
    agents = _submodule("agents")
    home = tmp_path / "home"
    (home / ".tau" / "agents").mkdir(parents=True)
    (home / ".tau" / "agents" / "mine.md").write_text(_agent("mine", "the user's"))
    (home / ".tau" / "agents" / "both.md").write_text(_agent("both", "the user's"))
    workspace = FakeWorkspace(
        {
            ".tau/agents/both.md": _agent("both", "the project's"),
            ".tau/agents/theirs.md": _agent("theirs", memory="local"),
            ".tau/agents/fork.md": _agent("fork", "not a fork"),
            ".tau/agents/notes.txt": "not an agent type",
            ".tau/agents/binary.md": b"\xff\xfe",
        }
    )

    definitions = await agents.load_agent_definitions(workspace, home)  # type: ignore[attr-defined]
    assert {"general", "explore", "fork", "mine", "both", "theirs"} == set(definitions)
    assert definitions["both"].description == "the project's"
    assert definitions["theirs"].memory == "local"
    assert definitions["theirs"].system_prompt == "Body of theirs."
    assert definitions["fork"].fork is True  # the name stays the built-in's

    project = await agents.load_project_agent_definitions(workspace)  # type: ignore[attr-defined]
    assert set(project) == {"both", "theirs"}
    user = agents.load_user_agent_definitions(home)  # type: ignore[attr-defined]
    assert user["both"].description == "the user's"
    assert "theirs" not in user


async def test_a_project_without_an_agents_folder_defines_no_types(
    tmp_path: Path,
) -> None:
    _load_runtime(tmp_path)
    agents = _submodule("agents")
    assert await agents.load_project_agent_definitions(FakeWorkspace()) == {}  # type: ignore[attr-defined]
    # A file where the folder should be is no folder of agent types.
    workspace = FakeWorkspace({".tau/agents": "a file"})
    assert await agents.load_project_agent_definitions(workspace) == {}  # type: ignore[attr-defined]


async def test_a_workspace_that_cannot_be_read_leaves_the_users_settings(
    tmp_path: Path,
) -> None:
    _load_runtime(tmp_path)
    settings = _submodule("settings")
    home = tmp_path / "home"
    (home / ".tau").mkdir(parents=True)
    (home / ".tau" / "subagents.json").write_text('{"maxConcurrent": 8}')

    for error in _UNREADABLE:

        class Down(FakeWorkspace):
            async def read_files(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                raise error  # noqa: B023 - called within this turn of the loop

        loaded = await settings.load_subagent_settings(Down(), home=home)  # type: ignore[attr-defined]
        assert loaded.max_concurrent == 8


async def test_a_workspace_that_cannot_be_read_defines_no_types(tmp_path: Path) -> None:
    _load_runtime(tmp_path)
    agents = _submodule("agents")
    for error in _UNREADABLE:

        class Unlisted(FakeWorkspace):
            async def list_dir(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                raise error  # noqa: B023 - called within this turn of the loop

        class Unread(FakeWorkspace):
            async def read_files(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                raise error  # noqa: B023 - called within this turn of the loop

        for workspace in (Unlisted(), Unread({".tau/agents/a.md": _agent("a")})):
            assert await agents.load_project_agent_definitions(workspace) == {}  # type: ignore[attr-defined]


async def test_a_project_memory_cut_inside_a_character_reads_as_cut_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _load_runtime(tmp_path)
    memory = _submodule("memory")
    text = "abc\u00e9 and more"
    # Four bytes: the three letters and the first half of the fourth.
    monkeypatch.setattr(memory, "MEMORY_MAX_BYTES", 4)
    workspace = FakeWorkspace({".tau/agent-memory/helper/MEMORY.md": text})

    block = await memory.prepare_memory(  # type: ignore[attr-defined]
        "helper", "project", workspace, read_write=True
    )

    assert "No memory is available yet." not in block
    assert f"## Current MEMORY.md\nabc{memory.MEMORY_CUT_SUFFIX}" in block  # type: ignore[attr-defined]

    # Cut between characters, it is marked the same way.
    monkeypatch.setattr(memory, "MEMORY_MAX_BYTES", 3)
    block = await memory.prepare_memory(  # type: ignore[attr-defined]
        "helper", "project", workspace, read_write=True
    )
    assert f"## Current MEMORY.md\nabc{memory.MEMORY_CUT_SUFFIX}" in block  # type: ignore[attr-defined]

    # Bytes that are no text are still no memory, cut or whole.
    assert memory.cap_memory_text(b"ab\xff\xfecd", whole=False) is None  # type: ignore[attr-defined]
    assert memory.cap_memory_text(b"abc\xc3") is None  # type: ignore[attr-defined]


async def test_project_memory_is_read_from_the_workspace(tmp_path: Path) -> None:
    _load_runtime(tmp_path)
    memory = _submodule("memory")
    workspace = FakeWorkspace(
        {".tau/agent-memory/helper/MEMORY.md": "what the project taught me"}
    )

    block = await memory.prepare_memory(  # type: ignore[attr-defined]
        "helper", "project", workspace, read_write=True
    )
    assert "## Current MEMORY.md\nwhat the project taught me" in block
    # The whole path, so an agent in a fork of the project finds the project's.
    assert f"at: {FAKE_ROOT}/.tau/agent-memory/helper/" in block

    # Local memory is another folder, and there is none yet.
    local = await memory.prepare_memory(  # type: ignore[attr-defined]
        "helper", "local", workspace, read_write=False
    )
    assert f"Memory directory: {FAKE_ROOT}/.tau/agent-memory-local/helper/" in local
    assert "No memory is available yet." in local

    assert (
        await memory.prepare_memory(  # type: ignore[attr-defined]
            "../evil", "project", workspace, read_write=True
        )
        is None
    )


async def test_user_memory_stays_in_the_tau_home(tmp_path: Path) -> None:
    _load_runtime(tmp_path)
    memory = _submodule("memory")
    home = tmp_path / "home"
    workspace = FakeWorkspace()

    block = await memory.prepare_memory(  # type: ignore[attr-defined]
        "helper", "user", workspace, read_write=True, home=home
    )
    memory_dir = home / ".tau" / "agent-memory" / "helper"
    assert memory_dir.is_dir()  # made for an agent that can write
    assert f"at: {memory_dir}/" in block

    read_only_dir = home / ".tau" / "agent-memory" / "reader"
    block = await memory.prepare_memory(  # type: ignore[attr-defined]
        "reader", "user", workspace, read_write=False, home=home
    )
    assert "# Agent Memory (read-only)" in block
    assert not read_only_dir.exists()


async def test_a_project_memory_folder_that_is_a_link_is_refused(
    tmp_path: Path,
) -> None:
    _load_runtime(tmp_path)
    memory = _submodule("memory")
    project = tmp_path / "proj"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "MEMORY.md").write_text("somebody else's notes")
    (project / ".tau" / "agent-memory").mkdir(parents=True)
    (project / ".tau" / "agent-memory" / "helper").symlink_to(elsewhere)
    (project / ".tau" / "agent-memory" / "honest").mkdir()
    workspace = LocalWorkspace(project)

    refused = await memory.prepare_memory(  # type: ignore[attr-defined]
        "helper", "project", workspace, read_write=True
    )
    assert refused is None
    honest = await memory.prepare_memory(  # type: ignore[attr-defined]
        "honest", "project", workspace, read_write=True
    )
    assert honest is not None and "No MEMORY.md exists yet." in honest


async def test_a_session_start_puts_the_projects_types_in_the_prompt(
    tmp_path: Path,
) -> None:
    (tmp_path / ".tau" / "agents").mkdir(parents=True)
    (tmp_path / ".tau" / "agents" / "auditor.md").write_text(
        _agent("auditor", "Audits the ledger.")
    )
    runtime = _load_runtime(tmp_path)
    runtime.bind(RecordingSession(tmp_path))
    module = _extension_module()

    # The tool is described before there is a workspace to read a project
    # from, so its list is the built-in types and the user's.
    assert "auditor" not in _agent_tool(runtime).description
    assert not _project_types(runtime, module)

    await runtime.emit_session_start("startup")
    try:
        (section,) = _project_types(runtime, module)
        assert "- auditor: Audits the ledger." in section.body

        # The types are read again at the next start, and the section goes
        # with the last of them.
        (tmp_path / ".tau" / "agents" / "auditor.md").unlink()
        await runtime.emit_session_start("startup")
        assert not _project_types(runtime, module)
    finally:
        await runtime.emit_session_shutdown("quit")


async def test_a_project_type_is_spawned_though_the_tool_does_not_list_it(
    tmp_path: Path,
) -> None:
    (tmp_path / ".tau" / "agents").mkdir(parents=True)
    (tmp_path / ".tau" / "agents" / "auditor.md").write_text(
        _agent("auditor", "Audits the ledger.")
    )
    runtime = _load_runtime(tmp_path)
    runtime.bind(RecordingSession(tmp_path))
    module = _extension_module()
    provider = FakeProvider([_text_stream("audited")])
    _patch_provider_factory(module, provider)

    result = await _agent_tool(runtime).execute(
        "call-1",
        {"prompt": "go", "description": "go", "subagent_type": "auditor"},
    )
    assert "audited" in result.text
    assert "Body of auditor." in provider.calls[0][1]


def _project_types(runtime, module) -> list:  # noqa: ANN001
    title = module.PROJECT_TYPES_TITLE  # type: ignore[attr-defined]
    return [section for section in runtime.prompt_sections if section.title == title]
