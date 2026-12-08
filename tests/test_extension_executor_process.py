"""`setup_executor` in the executor process, for a session whose workspace is there."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths
from tau_coding.extensions.loader import LoadedExtension
from tau_coding.extensions.runtime import _executor_request
from tau_exec import LocalWorkspace
from tau_exec.extension_host import (
    SHIPPED_SOURCE_BYTES,
    ExecutorExtensionAPI,
    ExtensionGeneration,
    ExtensionRequest,
    ShippedFile,
)
from tau_exec.launcher import LaunchError, LocalProcessWorkspace
from tau_exec.remote_executor import RemoteExecutor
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
        "not sent to the executor process:"
        " dangling.py (not a regular file), pipe (not a regular file)"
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


# -- a project's extensions ---------------------------------------------------

PROJECT_TOOL = """
import os
from pathlib import Path

from tau_exec import TextPart, ToolOutcome, ToolSpec

with open(Path(__file__).parent / "imported-by", "a") as record:
    record.write(f"{os.getpid()}\\n")


async def where(arguments, ctx):
    return ToolOutcome(content=[TextPart(str(os.getpid()))])


def setup_executor(api):
    api.register_tool(
        ToolSpec(
            name="project_where",
            label="Where",
            description="Say where the tool ran.",
            parameters={"type": "object", "properties": {}},
        ),
        where,
    )


def setup_loop(api):
    raise AssertionError("a project extension's setup_loop is never called")
"""


def _project_extension(tmp_path: Path, name: str, body: str) -> Path:
    directory = tmp_path / "project" / ".tau" / "extensions"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.py").write_text(body, encoding="utf-8")
    return directory


def _trusting(tmp_path: Path, **overrides: object) -> CodingSessionConfig:
    return _config(tmp_path, trust_override="approve", project_extensions_enabled=True, **overrides)


async def test_a_project_extension_is_found_and_loaded_only_in_the_executor_process(
    tmp_path: Path,
) -> None:
    directory = _project_extension(tmp_path, "nearby", PROJECT_TOOL)
    session = await CodingSession.load(_trusting(tmp_path))
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)

    result = await _tool(session, "project_where").execute("call-1", {})

    assert result.text == str(workspace.pid)
    # Its module ran in the executor process alone, and its setup_loop never ran.
    assert (directory / "imported-by").read_text() == f"{workspace.pid}\n"
    assert "nearby" in session.extension_runtime.extension_names
    [refused] = _errors(session)
    assert refused.startswith("`setup_loop` not called: a project extension runs only")
    await session.aclose()


async def test_a_project_extension_is_reloaded_in_the_executor_process(tmp_path: Path) -> None:
    directory = _project_extension(tmp_path, "nearby", PROJECT_TOOL)
    session = await CodingSession.load(_trusting(tmp_path))
    workspace = session.workspace
    assert isinstance(workspace, LocalProcessWorkspace)

    await session.reload()

    assert (directory / "imported-by").read_text() == f"{workspace.pid}\n" * 2
    assert (await _tool(session, "project_where").execute("call-1", {})).text
    await session.aclose()


async def test_an_untrusted_project_extension_is_not_loaded_anywhere(tmp_path: Path) -> None:
    directory = _project_extension(tmp_path, "nearby", PROJECT_TOOL)
    session = await CodingSession.load(
        _config(tmp_path, trust_override="decline", project_extensions_enabled=True)
    )

    assert not (directory / "imported-by").exists()
    assert "nearby" not in session.extension_runtime.extension_names
    await session.aclose()


async def test_a_project_extension_that_will_not_import_says_where_imports_come_from(
    tmp_path: Path,
) -> None:
    _project_extension(tmp_path, "needy", "import no_such_package_here\n")
    session = await CodingSession.load(_trusting(tmp_path))

    [error] = _errors(session)
    assert error.startswith("failed to import extension: ModuleNotFoundError(")
    assert error.endswith("so what an extension imports must be installed there")
    assert "needy" not in session.extension_runtime.extension_names
    await session.aclose()


async def test_without_the_executor_process_a_project_extension_loads_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_: object, **__: object) -> LocalProcessWorkspace:
        raise LaunchError("the executor process could not be started: no python")

    monkeypatch.setattr("tau_coding.session.launch_local_process", refuse)
    directory = _project_extension(tmp_path, "nearby", PROJECT_TOOL)
    session = await CodingSession.load(_trusting(tmp_path))
    assert isinstance(session.workspace, LocalWorkspace)

    result = await _tool(session, "project_where").execute("call-1", {})

    assert result.text == str(os.getpid())
    assert (directory / "imported-by").read_text() == f"{os.getpid()}\n"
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


async def test_a_tool_the_executor_names_but_does_not_describe_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An executor that is not trusted may say anything; this one says it
    # loaded `where` and then describes no tools at all.
    async def no_specs(self: RemoteExecutor) -> list[object]:
        return []

    monkeypatch.setattr(RemoteExecutor, "tool_specs", no_specs)
    _user_extension(tmp_path, "where", _where("single"))
    session = await CodingSession.load(_config(tmp_path))

    assert all(tool.name != "where" for tool in session.tools)
    [error] = _errors(session)
    assert "tool `where` was reported loaded" in error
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
        "; the executor process imports from the Python environment it runs in, so"
        " what an extension imports must be installed there"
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


async def test_the_daemon_finds_a_projects_extensions_by_the_loops_rules(tmp_path: Path) -> None:
    directory = tmp_path / "extensions"
    (directory / "packaged").mkdir(parents=True)
    (directory / "packaged" / "helper.py").write_text("NAME = 'helper'\n")
    (directory / "packaged" / "extension.py").write_text(
        "from .helper import NAME\ndef setup_executor(api):\n    pass\n"
    )
    (directory / "plain.py").write_text("def setup_frontend(api):\n    pass\n")
    (directory / "_skipped.py").write_text("raise SystemExit\n")
    (directory / "broken").mkdir()
    (directory / "broken" / "pyproject.toml").write_text("[tool.tau]\nextensions = 3\n")
    generation = ExtensionGeneration(LocalWorkspace(tmp_path))

    found = await generation.load_project(str(directory))

    assert [(e.name, e.entry_points) for e in found.extensions] == [
        ("packaged", ("setup_executor",)),
        ("plain", ("setup_frontend",)),
    ]
    assert found.extensions[0].source_id == (
        f"extension:{(directory / 'packaged' / 'extension.py').resolve().as_uri()}"
    )
    assert [(p.message, p.severity) for p in found.problems] == [
        ("`tool.tau.extensions` must be a list of file paths", "error")
    ]
    await generation.aclose()


def _named(root: Path, *patterns: str, package: bool = True) -> LoadedExtension:
    entry = root / "extension.py"
    entry.write_text("def setup_executor(api): ...\n")
    return LoadedExtension(
        name="named",
        path=entry,
        source_id="test",
        package_dir=root if package else None,
        executor_files=patterns,
    )


def _sent(request: ExtensionRequest | str) -> list[str]:
    assert not isinstance(request, str), request
    return sorted(file.path for file in request.files)


def test_executor_files_match_the_same_way_on_every_python(tmp_path: Path) -> None:
    # `**` is any number of directories, `*` keeps off hidden names and
    # caches, and a pattern that pathlib's own glob would raise on, or a
    # link that loops, leaves the other extensions alone.
    (tmp_path / "data" / "deep").mkdir(parents=True)
    (tmp_path / "data" / "a.txt").write_text("a")
    (tmp_path / "data" / "deep" / "b.txt").write_text("b")
    (tmp_path / "data" / ".hidden").write_text("h")
    (tmp_path / ".env").write_text("SECRET=1")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"\0")
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    skipped: list[str] = []

    request = _executor_request(
        _named(tmp_path, "data/**", "**/*.txt", "**.txt", "**/*"), skipped, withheld=[]
    )

    assert _sent(request) == ["data/a.txt", "data/deep/b.txt", "extension.py"]
    assert skipped == ["**.txt (matches no file)", "loop (not a regular file)"]


def test_a_hidden_file_is_sent_when_a_pattern_names_it(tmp_path: Path) -> None:
    (tmp_path / ".settings.json").write_text("{}")
    skipped: list[str] = []

    request = _executor_request(_named(tmp_path, ".settings.json"), skipped, withheld=[])

    assert _sent(request) == [".settings.json", "extension.py"]


@pytest.mark.parametrize("sandboxed", [True, False])
def test_a_named_link_out_of_the_directory_is_not_sent(tmp_path: Path, sandboxed: bool) -> None:
    root = tmp_path / "ext"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("not the extension's")
    (root / "linked.txt").symlink_to(tmp_path / "outside.txt")
    skipped: list[str] = []

    request = _executor_request(_named(root, "*.txt"), skipped, withheld=[] if sandboxed else None)

    assert _sent(request) == ["extension.py"]
    assert skipped == ["linked.txt (a link out of its directory)"]


def test_named_files_over_the_size_cap_are_refused_unread(tmp_path: Path) -> None:
    big = tmp_path / "big.bin"
    with big.open("wb") as handle:
        handle.truncate(SHIPPED_SOURCE_BYTES + 1)

    request = _executor_request(_named(tmp_path, "big.bin", package=False), [])

    assert request == f"its source and EXECUTOR_FILES are over {SHIPPED_SOURCE_BYTES} bytes"
