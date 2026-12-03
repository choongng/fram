"""A session that discovers nothing: `CodingSessionConfig.discover_resources`."""

from __future__ import annotations

from pathlib import Path

import pytest

from pi_event_helpers import assistant_done, assistant_start
from tau_agent import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths


def _resources(tmp_path: Path) -> TauResourcePaths:
    root = tmp_path / "resources"
    (root / "skills" / "testing").mkdir(parents=True)
    (root / "skills" / "testing" / "SKILL.md").write_text(
        "---\ndescription: Test code\n---\n# Testing", encoding="utf-8"
    )
    (root / "prompts").mkdir()
    (root / "prompts" / "review.md").write_text("Review this.", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("Follow project rules.", encoding="utf-8")
    return TauResourcePaths(root=root, agents_root=None)


def _provider(replies: int) -> FakeProvider:
    return FakeProvider(
        [
            [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Ok"))]
            for _ in range(replies)
        ]
    )


@pytest.mark.anyio
async def test_a_session_that_discovers_nothing(tmp_path: Path) -> None:
    provider = _provider(1)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            trust_default="always",
            resource_paths=_resources(tmp_path),
            discover_resources=False,
        )
    )
    try:
        assert session.skills == ()
        assert session.prompt_templates == ()
        assert session.context_files == ()
        assert session.extension_names == ()
        # Not even a hidden built-in, such as llama.cpp's.
        assert session.extension_runtime.extension_metadata == ()
        resolution = session.project_trust_resolution
        assert resolution is not None and not resolution.trusted
        assert resolution.source == "empty"
        async for _event in session.prompt("Hello"):
            pass
        system = provider.calls[0][1]
        assert "Follow project rules." not in system
        assert "<available_skills>" not in system

        await session.reload()
        assert session.skills == () and session.context_files == ()
        assert session.extension_runtime.extension_metadata == ()
        assert session.prompt_templates == ()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_discovery_is_on_by_default(tmp_path: Path) -> None:
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=_provider(0),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            trust_default="always",
            resource_paths=_resources(tmp_path),
        )
    )
    try:
        assert [skill.name for skill in session.skills] == ["testing"]
        assert [Path(file.path).name for file in session.context_files] == ["AGENTS.md"]
    finally:
        await session.aclose()
