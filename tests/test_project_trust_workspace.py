"""Project trust decided about a workspace's project, looked at through it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tau_coding.paths import TauPaths
from tau_coding.project_trust import (
    CanonicalProjectPath,
    ProjectTrustCoordinator,
    ProjectTrustError,
    ProjectTrustRequest,
    ProjectTrustStore,
    ProtectedResourceDetector,
    TrustChoice,
    canonicalize_project_path,
    workspace_project_path,
)
from tau_coding.resource_files import WorkspaceReader
from tau_exec import LocalWorkspace, Workspace, WorkspaceInfo
from tau_exec.testing import FAKE_ROOT, FakeWorkspace

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class ElsewhereWorkspace(FakeWorkspace):
    """A fake that says it is not on this machine, as a container's would."""

    async def info(self) -> WorkspaceInfo:
        return replace(await super().info(), placement="container", workspace_id="box-1")


def _coordinator(tmp_path: Path) -> ProjectTrustCoordinator:
    return ProjectTrustCoordinator(ProjectTrustStore(TauPaths(home=tmp_path / "home" / ".tau")))


async def test_a_workspace_and_the_host_find_the_same_protected_inputs(tmp_path: Path) -> None:
    project = tmp_path / "repo" / "pkg"
    for name in (
        "repo/pyproject.toml",
        "repo/AGENTS.md",
        "repo/pkg/.tau/skills/one/SKILL.md",
        "repo/pkg/.tau/skills/empty/README.md",
        "repo/pkg/.agents/prompts/ask.md",
        "repo/pkg/.agents/prompts/reload.md",
        "repo/pkg/.tau/themes/dark.json",
        "repo/pkg/.tau/APPEND_SYSTEM.md",
        "repo/pkg/.tau/extensions/simple.py",
        "repo/pkg/.tau/extensions/_private.py",
        "repo/pkg/.tau/extensions/package/extension.py",
        "elsewhere/SKILL.md",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("protected", encoding="utf-8")
    # A link counts wherever it leads, and a linked directory is looked into.
    (project / "AGENTS.md").symlink_to(tmp_path / "missing")
    (project / ".tau" / "SYSTEM.md").symlink_to(tmp_path / "elsewhere")
    (project / ".tau" / "skills" / "linked").symlink_to(tmp_path / "elsewhere")
    cwd = canonicalize_project_path(project)
    detector = ProtectedResourceDetector(project_dirname=".tau", max_sample_paths=100)
    workspace = LocalWorkspace(project)

    through_workspace = await detector.detect_in(
        cwd, WorkspaceReader(workspace, await workspace.info())
    )

    assert through_workspace == detector.detect(cwd)
    assert through_workspace.counts == {
        "context": 2,
        "extensions": 2,
        "prompts": 1,
        "skills": 2,
        "system-prompts": 2,
        "themes": 1,
    }
    await workspace.aclose()


async def test_trust_is_decided_about_the_workspaces_root(tmp_path: Path) -> None:
    workspace = FakeWorkspace({"AGENTS.md": "instructions", ".tau/skills/s/SKILL.md": "skill"})

    summary, resolution = await _coordinator(tmp_path).resolve_workspace(workspace)

    # The fake's root is no directory of this machine, so it is the fake's own.
    assert summary.cwd == CanonicalProjectPath(Path(FAKE_ROOT), "fake")
    assert summary.counts == {"context": 1, "skills": 1}
    assert [str(path) for path in summary.sample_paths] == [
        f"{FAKE_ROOT}/AGENTS.md",
        f"{FAKE_ROOT}/.tau/skills/s/SKILL.md",
    ]
    assert (resolution.trusted, resolution.source) == (False, "default")


async def test_a_workspace_with_nothing_protected_needs_no_decision(tmp_path: Path) -> None:
    summary, resolution = await _coordinator(tmp_path).resolve_workspace(
        FakeWorkspace({"README.md": "hello"})
    )

    assert summary.categories == ()
    assert (resolution.trusted, resolution.source) == (True, "empty")


async def test_a_workspace_of_this_machine_shares_the_hosts_saved_decisions(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("instructions", encoding="utf-8")
    coordinator = _coordinator(tmp_path)
    coordinator.store.set(canonicalize_project_path(project), "trusted")
    workspace = LocalWorkspace(project)

    _, resolution = await coordinator.resolve_workspace(workspace)

    assert (resolution.trusted, resolution.source) == (True, "saved")
    await workspace.aclose()


async def test_a_link_inside_a_trusted_directory_is_the_directory_it_leads_to(
    tmp_path: Path,
) -> None:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (other / "AGENTS.md").write_text("instructions", encoding="utf-8")
    (trusted / "link").symlink_to(other, target_is_directory=True)
    coordinator = _coordinator(tmp_path)
    # A saved decision covers what is under the directory, as the link is by name.
    coordinator.store.set(canonicalize_project_path(trusted), "trusted")
    workspace = LocalWorkspace(trusted / "link")

    summary, resolution = await coordinator.resolve_workspace(workspace)

    assert summary.cwd == canonicalize_project_path(other)
    assert summary.counts == {"context": 1}
    assert (resolution.trusted, resolution.source) == (False, "default")
    await workspace.aclose()


async def test_a_step_back_out_of_a_link_leaves_from_where_the_link_led(tmp_path: Path) -> None:
    trusted = tmp_path / "trusted"
    (trusted / "proj").mkdir(parents=True)
    evil = tmp_path / "evil"
    (evil / "sub").mkdir(parents=True)
    (evil / "proj").mkdir()
    (evil / "proj" / "AGENTS.md").write_text("instructions", encoding="utf-8")
    (trusted / "link").symlink_to(evil / "sub", target_is_directory=True)
    coordinator = _coordinator(tmp_path)
    coordinator.store.set(canonicalize_project_path(trusted), "trusted")
    # By its spelling this is `trusted/proj`. The host reads `evil/proj`.
    workspace = LocalWorkspace(f"{trusted}/link/../proj")

    summary, resolution = await coordinator.resolve_workspace(workspace)

    assert summary.cwd == canonicalize_project_path(evil / "proj")
    assert summary.counts == {"context": 1}
    assert (resolution.trusted, resolution.source) == (False, "default")
    await workspace.aclose()


async def test_a_link_to_a_trusted_directory_shares_its_decision(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("instructions", encoding="utf-8")
    (tmp_path / "alias").symlink_to(project, target_is_directory=True)
    coordinator = _coordinator(tmp_path)
    coordinator.store.set(canonicalize_project_path(project), "trusted")
    workspace = LocalWorkspace(tmp_path / "alias")

    _, resolution = await coordinator.resolve_workspace(workspace)

    assert (resolution.trusted, resolution.source) == (True, "saved")
    await workspace.aclose()


async def test_the_same_path_in_a_workspace_elsewhere_is_another_project(tmp_path: Path) -> None:
    coordinator = _coordinator(tmp_path)
    coordinator.store.set(CanonicalProjectPath(Path(FAKE_ROOT)), "trusted")
    workspace: Workspace = ElsewhereWorkspace({"AGENTS.md": "instructions"})

    summary, resolution = await coordinator.resolve_workspace(workspace)

    assert summary.cwd == CanonicalProjectPath(Path(FAKE_ROOT), "box-1")
    assert workspace_project_path(await workspace.info()) == summary.cwd
    # The host's decision for a directory of that name says nothing about it.
    assert (resolution.trusted, resolution.source) == (False, "default")


@pytest.mark.parametrize(
    ("choice", "trusted"),
    [("trust-exact", True), ("trust-parent", True), ("trust-run", True), ("decline-exact", False)],
)
async def test_a_decision_about_a_workspace_elsewhere_lasts_for_the_run_only(
    tmp_path: Path, choice: TrustChoice, trusted: bool
) -> None:
    coordinator = _coordinator(tmp_path)
    workspace = ElsewhereWorkspace({"AGENTS.md": "instructions"})
    requests: list[ProjectTrustRequest] = []

    async def prompt(request: ProjectTrustRequest) -> TrustChoice:
        requests.append(request)
        # A frontend that offers a saved choice all the same.
        return choice

    summary, resolution = await coordinator.resolve_workspace(
        workspace, interactive=True, prompt=prompt
    )

    assert requests[0].choices == ("trust-run", "decline-run")
    assert (resolution.trusted, resolution.source) == (trusted, "ui")
    assert resolution.saved_path is None
    assert resolution.needs_persistence is False
    assert coordinator.store.read() == {}
    # The run remembers it, under the workspace and not the bare path.
    _, again = await coordinator.resolve_workspace(workspace, interactive=True, prompt=prompt)
    assert again == resolution
    assert len(requests) == 1
    assert summary.cwd in coordinator._cache
    assert CanonicalProjectPath(Path(FAKE_ROOT)) not in coordinator._cache


def test_the_store_refuses_a_path_that_is_not_the_hosts(tmp_path: Path) -> None:
    store = _coordinator(tmp_path).store
    elsewhere = CanonicalProjectPath(Path("/work"), "box-1")

    with pytest.raises(ProjectTrustError, match="host directories only"):
        store.set(elsewhere, "trusted")
    with pytest.raises(ProjectTrustError, match="host directories only"):
        store.trust_parent(elsewhere)
    assert store.nearest(elsewhere) is None
    assert store.read() == {}
