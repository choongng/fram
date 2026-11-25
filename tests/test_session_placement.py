"""Where a session's own workspace runs: in this process, or in `tau-exec`."""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest

from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths
from tau_exec import LocalWorkspace
from tau_exec.launcher import ExecutorProcessGone, LaunchError, LocalProcessWorkspace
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
    ran = await _tool(session, "bash").execute("call-2", {"command": "echo $PPID"})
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
    assert (await _tool(session, "bash").execute("call-1", {"command": "true"})).text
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


async def test_the_placement_is_for_a_workspace_the_session_makes(tmp_path: Path) -> None:
    workspace = FakeWorkspace()
    session = await CodingSession.load(_config(tmp_path, workspace=workspace))

    assert session.workspace is workspace
    await session.aclose()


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
