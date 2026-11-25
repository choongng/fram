"""Every folder the extension uses follows `TAU_HOME` and `TAU_PROJECT_DIRNAME`.

Fram sets them to `~/.fram` and `.fram`, and a Fram install must not touch
`~/.tau` or a project `.tau/`.
"""

import asyncio
from pathlib import Path

import pytest
from tau_exec import LocalWorkspace

from tau_subagents.agents import load_agent_definitions
from tau_subagents.memory import project_memory_path, user_memory_dir
from tau_subagents.paths import (
    jobs_home,
    project_tau_dirname,
    tau_home,
    transcripts_root,
)
from tau_subagents.prompts import user_resource_paths
from tau_subagents.schedule_store import legacy_store_path, resolve_store_path
from tau_subagents.settings import load_subagent_settings

AGENT = "---\nname: {name}\ndescription: d\n---\nbody\n"


@pytest.fixture
def fram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "fram-home"
    monkeypatch.setenv("TAU_HOME", str(home))
    monkeypatch.setenv("TAU_PROJECT_DIRNAME", ".fram")
    monkeypatch.delenv("TAU_SUBAGENTS_DIR", raising=False)
    monkeypatch.delenv("TAU_JOBS_DIR", raising=False)
    return home


def test_defaults_are_tau_folders() -> None:
    assert tau_home() == Path.home() / ".tau"
    assert project_tau_dirname() == ".tau"


def test_explicit_home_ignores_the_environment(fram: Path, tmp_path: Path) -> None:
    assert tau_home(tmp_path) == tmp_path / ".tau"


def test_user_folders_follow_tau_home(fram: Path) -> None:
    assert tau_home() == fram
    assert transcripts_root() == fram / "subagents"
    assert jobs_home() == fram / "jobs"
    assert user_resource_paths().root == fram
    assert resolve_store_path("s") == fram / "subagent-schedules" / "s.json"


def test_project_folders_follow_tau_project_dirname(fram: Path, tmp_path: Path) -> None:
    cwd = tmp_path / "proj"
    assert project_memory_path("project", "a") == ".fram/agent-memory/a"
    assert project_memory_path("local", "a") == ".fram/agent-memory-local/a"
    assert user_memory_dir("a") == fram / "agent-memory" / "a"
    assert legacy_store_path("s") == ".fram/subagent-schedules/s.json"


def test_agents_and_settings_come_from_fram_folders(fram: Path, tmp_path: Path) -> None:
    asyncio.run(_agents_and_settings_come_from_fram_folders(fram, tmp_path))


async def _agents_and_settings_come_from_fram_folders(fram: Path, tmp_path: Path) -> None:
    cwd = tmp_path / "proj"
    for folder, name in ((fram / "agents", "home"), (cwd / ".fram" / "agents", "project")):
        folder.mkdir(parents=True)
        (folder / f"{name}.md").write_text(AGENT.format(name=name))
    stale = cwd / ".tau" / "agents"
    stale.mkdir(parents=True)
    (stale / "stale.md").write_text(AGENT.format(name="stale"))
    definitions = await load_agent_definitions(LocalWorkspace(cwd))
    assert set(definitions) >= {"home", "project"}
    assert "stale" not in definitions

    (fram / "subagents.json").write_text('{"maxConcurrent": 3}')
    assert (await load_subagent_settings(LocalWorkspace(cwd))).max_concurrent == 3
