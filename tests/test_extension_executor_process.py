"""`setup_executor` in the executor process, for a session whose workspace is there."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths
from tau_exec import LocalWorkspace
from tau_exec.extension_host import (
    ExecutorExtensionAPI,
    ExtensionGeneration,
    ExtensionRequest,
    ShippedFile,
)
from tau_exec.launcher import LaunchError, LocalProcessWorkspace
from tau_wire import RemoteError

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


WHERE_TOOL = """
import os
import sys

from tau_exec import TextPart, ToolOutcome, ToolSpec

from_loop = []


async def where(arguments, ctx):
    info = await ctx.workspace.info()
    return ToolOutcome(content=[TextPart(f"{os.getpid()} {info.root} {GREETING}")])


def setup_executor(api):
    api.register_tool(
        ToolSpec(
            name="where",
            label="Where",
            description="Say where the tool ran.",
            parameters={"type": "object", "properties": {}},
        ),
        where,
    )


def setup_loop(api):
    api.events.on("from-loop", lambda sink: sink.append(os.getpid()))
"""

FAILING = """
def setup_loop(api):
    api.events.on("failing", lambda sink: sink.append("still here"))


def setup_executor(api):
    raise RuntimeError("boom")
"""


def _config(tmp_path: Path, **overrides: object) -> CodingSessionConfig:
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    values: dict[str, object] = {
        "provider": FakeProvider([]),
        "model": "fake",
        "system": "You are Tau.",
        "storage": JsonlSessionStorage(tmp_path / "session.jsonl"),
        "cwd": project,
        "resource_paths": TauResourcePaths(
            root=tmp_path / "home-tau", cwd=project, agents_root=tmp_path / "home-agents"
        ),
        "workspace_placement": "local_process",
    }
    values.update(overrides)
    return CodingSessionConfig(**values)  # type: ignore[arg-type]


def _user_extension(tmp_path: Path, name: str, body: str) -> None:
    directory = tmp_path / "home-tau" / "extensions"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.py").write_text(body, encoding="utf-8")


def _where(greeting: str) -> str:
    return f"GREETING = {greeting!r}\n" + WHERE_TOOL


def _package_extension(tmp_path: Path) -> None:
    package = tmp_path / "home-tau" / "extensions" / "packaged"
    package.mkdir(parents=True)
    (package / "greeting.py").write_text("GREETING = 'sibling'\n", encoding="utf-8")
    (package / "extension.py").write_text(
        "from .greeting import GREETING\n" + WHERE_TOOL,
        encoding="utf-8",
    )
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "junk.pyc").write_bytes(b"\0")


def _tool(session: CodingSession, name: str):  # type: ignore[no-untyped-def]
    return next(tool for tool in session.tools if tool.name == name)


def _errors(session: CodingSession) -> list[str]:
    return [d.message for d in session.resource_diagnostics if d.kind == "extension"]


async def test_a_user_extension_publishes_its_tool_in_the_executor_process(
    tmp_path: Path,
) -> None:
    _user_extension(tmp_path, "where", _where("single"))
    session = await CodingSession.load(_config(tmp_path))
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)

    result = await _tool(session, "where").execute("call-1", {})
    from_loop: list[int] = []
    session.extension_runtime.bus_emit("from-loop", from_loop)

    assert result.text == f"{workspace.pid} {tmp_path / 'project'} single"
    assert from_loop == [os.getpid()]
    assert _errors(session) == []
    await session.aclose()


async def test_a_package_extension_ships_with_its_siblings(tmp_path: Path) -> None:
    _package_extension(tmp_path)
    session = await CodingSession.load(_config(tmp_path))
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)

    result = await _tool(session, "where").execute("call-1", {})

    assert result.text == f"{workspace.pid} {tmp_path / 'project'} sibling"
    await session.aclose()


async def test_a_package_file_that_is_not_regular_is_left_behind(tmp_path: Path) -> None:
    _package_extension(tmp_path)
    package = tmp_path / "home-tau" / "extensions" / "packaged"
    (package / "dangling.py").symlink_to(package / "nowhere.py")
    os.mkfifo(package / "pipe")
    session = await CodingSession.load(_config(tmp_path))

    result = await _tool(session, "where").execute("call-1", {})

    assert result.text.endswith(" sibling")
    assert _errors(session) == [
        "not sent to the executor process, being no regular file or unreadable: dangling.py, pipe"
    ]
    await session.aclose()


async def test_a_failure_in_the_executor_process_unloads_the_extension(tmp_path: Path) -> None:
    _user_extension(tmp_path, "failing", FAILING)
    session = await CodingSession.load(_config(tmp_path))

    heard: list[str] = []
    session.extension_runtime.bus_emit("failing", heard)

    assert heard == []
    assert "failing" not in session.extension_runtime.extension_names
    assert _errors(session) == ["setup_executor failed: RuntimeError('boom')"]
    await session.aclose()


async def test_a_reload_loads_the_extensions_again_in_the_executor_process(
    tmp_path: Path,
) -> None:
    _user_extension(tmp_path, "where", _where("before"))
    session = await CodingSession.load(_config(tmp_path))
    _user_extension(tmp_path, "where", _where("after"))

    await session.reload()
    result = await _tool(session, "where").execute("call-1", {})

    assert result.text.endswith(" after")
    await session.aclose()


async def test_without_the_executor_process_setup_executor_runs_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_: object, **__: object) -> LocalProcessWorkspace:
        raise LaunchError("the executor process could not be started: no python")

    monkeypatch.setattr("tau_coding.session.launch_local_process", refuse)
    _user_extension(tmp_path, "where", _where("here"))
    session = await CodingSession.load(_config(tmp_path))
    assert isinstance(session.workspace, LocalWorkspace)

    result = await _tool(session, "where").execute("call-1", {})

    assert result.text == f"{os.getpid()} {tmp_path / 'project'} here"
    await session.aclose()


async def test_a_generation_that_cannot_be_opened_unloads_the_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(self: LocalProcessWorkspace) -> object:
        raise RemoteError("failed", "no generation today")

    monkeypatch.setattr(LocalProcessWorkspace, "open_extensions", refuse)
    _user_extension(tmp_path, "where", _where("single"))
    session = await CodingSession.load(_config(tmp_path))

    assert "where" not in session.extension_runtime.extension_names
    [error] = _errors(session)
    assert error.startswith("setup_executor could not run in the executor process:")
    assert "no generation today" in error
    await session.aclose()


# -- the daemon's side --------------------------------------------------------


async def test_a_shipped_file_may_not_leave_the_extension(tmp_path: Path) -> None:
    generation = ExtensionGeneration(LocalWorkspace(tmp_path))
    outcome = await generation.load(
        ExtensionRequest(
            name="escape",
            source_id="escape",
            files=(ShippedFile("../escape.py", b"def setup_executor(api): pass\n"),),
            entry="../escape.py",
        )
    )

    assert outcome.unloadable == "a shipped file has a path outside the extension: '../escape.py'"
    assert not (tmp_path.parent / "escape.py").exists()
    await generation.aclose()


async def test_source_that_cannot_be_written_is_reported(tmp_path: Path) -> None:
    generation = ExtensionGeneration(LocalWorkspace(tmp_path))
    outcome = await generation.load(
        ExtensionRequest(
            name="clash",
            source_id="clash",
            files=(
                ShippedFile("clash.py", b"def setup_executor(api): pass\n"),
                ShippedFile("clash.py/inner.py", b""),
            ),
            entry="clash.py",
        )
    )

    assert outcome.unloadable is not None
    assert outcome.unloadable.startswith("its source could not be written here:")
    await generation.aclose()


async def test_a_module_that_will_not_import_is_reported(tmp_path: Path) -> None:
    generation = ExtensionGeneration(LocalWorkspace(tmp_path))
    outcome = await generation.load(
        ExtensionRequest(name="gone", source_id="gone", module="no_such_module_here")
    )

    assert outcome.unloadable == (
        "failed to import no_such_module_here:"
        " ModuleNotFoundError(\"No module named 'no_such_module_here'\")"
    )
    await generation.aclose()


async def test_letting_go_of_a_generation_forgets_its_source(tmp_path: Path) -> None:
    generation = ExtensionGeneration(LocalWorkspace(tmp_path))
    source = b"def setup_executor(api):\n    pass\n"
    outcome = await generation.load(
        ExtensionRequest(
            name="quiet",
            source_id="quiet",
            files=(ShippedFile("quiet.py", source),),
            entry="quiet.py",
        )
    )
    assert outcome.tools == () and outcome.failed is None and outcome.unloadable is None
    directory = generation._directory
    assert directory is not None and directory.exists()

    await generation.aclose()

    assert not directory.exists()
    assert not [name for name in sys.modules if "_quiet" in name]


def test_the_api_offers_only_what_setup_executor_may_use(tmp_path: Path) -> None:
    from tau_exec import LocalExecutor

    api = ExecutorExtensionAPI("named", LocalExecutor(LocalWorkspace(tmp_path)))

    assert api.name == "named"
    with pytest.raises(AttributeError, match="only `name` and `register_tool`"):
        _ = api.events
