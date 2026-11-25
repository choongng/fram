"""Readers of resource files: the host's and a workspace's, under one contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest

from tau_coding.context import read_project_context
from tau_coding.prompt_templates import read_prompt_templates
from tau_coding.resource_files import (
    RESOURCE_READ_BYTES,
    HostReader,
    ResourceDir,
    ResourceReader,
    WorkspaceReader,
    run_host,
    unique_dirs,
)
from tau_coding.resources import TauResourcePaths, project_resources
from tau_coding.skills import read_skills
from tau_exec import LocalWorkspace
from tau_exec.testing import FakeWorkspace

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["host", "workspace"])
async def reader(
    request: pytest.FixtureRequest, tmp_path: Path, anyio_backend: str
) -> AsyncIterator[ResourceReader]:
    if request.param == "host":
        yield HostReader()
        return
    workspace = LocalWorkspace(tmp_path)
    yield WorkspaceReader(workspace, await workspace.info())
    await workspace.aclose()


async def test_a_directory_is_listed_by_name_with_links_followed(
    reader: ResourceReader, tmp_path: Path
) -> None:
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "skills" / "plain").mkdir(parents=True)
    (tmp_path / "skills" / "note.md").write_text("note")
    (tmp_path / "skills" / "linked").symlink_to(tmp_path / "elsewhere")
    (tmp_path / "skills" / "broken").symlink_to(tmp_path / "missing")

    entries = await reader.list_dir(reader.path(tmp_path / "skills"))

    assert entries is not None
    assert [(entry.name, entry.is_dir, entry.is_file) for entry in entries] == [
        ("broken", False, False),
        ("linked", True, False),
        ("note.md", False, True),
        ("plain", True, False),
    ]


async def test_what_is_not_a_directory_has_no_listing(
    reader: ResourceReader, tmp_path: Path
) -> None:
    (tmp_path / "file").write_text("x")

    assert await reader.list_dir(reader.path(tmp_path / "missing")) is None
    assert await reader.list_dir(reader.path(tmp_path / "file")) is None


async def test_texts_come_back_one_per_path_with_what_went_wrong(
    reader: ResourceReader, tmp_path: Path
) -> None:
    long_text = "x" * (RESOURCE_READ_BYTES + 10)
    (tmp_path / "a.md").write_bytes(b"one\r\ntwo\n")
    (tmp_path / "long.md").write_text(long_text)
    (tmp_path / "binary.md").write_bytes(b"\xff\xfe")
    (tmp_path / "dir.md").mkdir()

    texts = await reader.read_texts(
        [
            reader.path(tmp_path / name)
            for name in ("a.md", "missing.md", "long.md", "binary.md", "dir.md", "a.md/under")
        ]
    )

    assert texts[:3] == ["one\ntwo\n", None, long_text]
    assert isinstance(texts[3], UnicodeDecodeError)
    assert isinstance(texts[4], IsADirectoryError)
    assert texts[5] is None


async def test_a_file_a_directory_and_a_live_link_exist(
    reader: ResourceReader, tmp_path: Path
) -> None:
    (tmp_path / "file").write_text("x")
    (tmp_path / "dir").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "file")
    (tmp_path / "broken").symlink_to(tmp_path / "missing")

    found = await reader.exists(
        [reader.path(tmp_path / name) for name in ("file", "dir", "link", "broken", "missing")]
    )

    assert found == [True, True, True, False, False]


def test_host_reads_run_without_an_event_loop(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha")
    host = HostReader()

    assert run_host(host.read_texts([tmp_path / "a.md"])) == ["alpha"]


async def test_a_read_that_waits_cannot_be_run_without_a_loop() -> None:
    workspace = LocalWorkspace("/")
    reader = WorkspaceReader(workspace, await workspace.info())

    with pytest.raises(RuntimeError, match="waited"):
        run_host(reader.exists([reader.path("/")]))
    await workspace.aclose()


async def test_a_directory_named_twice_is_kept_once(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    host = HostReader()
    local = LocalWorkspace(tmp_path)
    beside = WorkspaceReader(local, await local.info())
    fake = FakeWorkspace(root=str(tmp_path))
    far = WorkspaceReader(
        fake, replace(await fake.info(), placement="container", workspace_id="far")
    )

    kept = unique_dirs(
        [
            ResourceDir(host, tmp_path / "real"),
            # The host follows its own links.
            ResourceDir(host, tmp_path / "link"),
            # A workspace in this process names the host's files.
            ResourceDir(beside, beside.path(tmp_path / "real")),
            # A container's directory of the same name is another directory.
            ResourceDir(far, far.path(tmp_path / "real")),
        ]
    )

    assert [(directory.reader.namespace, str(directory.path)) for directory in kept] == [
        ("host", str(tmp_path / "real")),
        ("workspace:far", str(tmp_path / "real")),
    ]
    await local.aclose()


async def test_a_resource_is_marked_with_where_it_was_read(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    for root, dirname in ((home, "."), (project, ".tau")):
        (root / dirname / "skills" / root.name).mkdir(parents=True)
        (root / dirname / "skills" / root.name / "SKILL.md").write_text(f"{root.name} skill\n")
        (root / dirname / "prompts").mkdir(parents=True)
        (root / dirname / "prompts" / f"{root.name}.md").write_text(f"{root.name} prompt\n")
    (project / "AGENTS.md").write_text("Rules.\n")
    paths = TauResourcePaths(root=home, agents_root=None)
    workspace = LocalWorkspace(project)
    located = await project_resources(workspace, dirname=paths.project_dirname)

    skills, _ = await read_skills(paths, located)
    templates, _ = await read_prompt_templates(paths, located)
    context_files, _ = await read_project_context(paths, located)
    await workspace.aclose()

    assert {skill.name: skill.origin for skill in skills} == {
        "home": "host",
        "project": "workspace",
    }
    assert {template.name: template.origin for template in templates} == {
        "home": "host",
        "project": "workspace",
    }
    assert [context_file.origin for context_file in context_files] == ["workspace"]
