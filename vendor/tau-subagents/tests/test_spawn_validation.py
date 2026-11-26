"""The agent tool checks provider, model, and credentials before it reports a spawn.

Most of these run on a real `CodingSession`, so the checks are the session's
own: its provider settings, its credentials, and the providers extensions
registered with it, wherever its home is.
"""

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.extensions import CreatedModelProvider, ProviderSettings
from tau_coding.extensions.providers import DynamicProvider, ProviderModel
from tau_coding.credentials import FileCredentialStore, credentials_path
from tau_coding.paths import TauPaths
from tau_coding.provider_config import OpenAICompatibleProviderConfig, load_provider_settings
from test_extension import (
    EXTENSION_DIR,
    PROVIDER_HOOKS,
    RecordingSession,
    _agent_tool,
    _extension_module,
    _load_runtime,
    _paths,
    _record_child_sessions,
    _text_stream,
    _wait_for,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def only_deepseek_has_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear every builtin provider's key env var, then give deepseek one."""
    for provider in load_provider_settings().providers:
        if provider.api_key_env:
            monkeypatch.delenv(provider.api_key_env, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")


@pytest.fixture
async def parent(tmp_path: Path) -> AsyncIterator[CodingSession]:
    """A session on provider "fake", with the builtin providers configured."""
    session = await _parent_session(tmp_path, load_provider_settings())
    yield session
    await session.aclose()


async def _parent_session(tmp_path: Path, settings: ProviderSettings) -> CodingSession:
    return await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            provider_name="fake",
            provider_settings=settings,
            session_id="parent",
            system="You are Tau.",
            cwd=tmp_path,
            storage=JsonlSessionStorage(tmp_path / "parent.jsonl"),
            resource_paths=_paths(tmp_path),
            extension_paths=(EXTENSION_DIR,),
        )
    )


def _fake_children(
    monkeypatch: pytest.MonkeyPatch, text: str = "done"
) -> list[tuple[str, str]]:
    """Give a real session's children a fake provider; record what each was for.

    The session still resolves and checks the choice, as it would for a real
    provider.
    """
    created: list[tuple[str, str]] = []

    async def create(self, *, provider=None, model=None, thinking_level=None):  # noqa: ANN001, ANN202
        choice = self.resolve_model_choice(provider=provider, model=model)
        created.append((choice.provider_name, choice.model))
        return CreatedModelProvider(
            provider=FakeProvider([_text_stream(text)]),
            provider_name=choice.provider_name,
            model=choice.model,
        )

    monkeypatch.setattr(CodingSession, "create_model_provider", create)
    return created


def _get_result_tool(runtime):  # noqa: ANN001, ANN202
    return next(
        tool for tool in runtime.extension_tools if tool.name == "get_subagent_result"
    )


async def _assert_no_run(runtime) -> None:  # noqa: ANN001
    fetched = await _get_result_tool(runtime).execute("c", {"agent_id": "agent-1"})
    assert "Unknown agent_id: agent-1. Known agents: none" in fetched.text


async def test_unknown_provider_fails_the_call_and_names_usable_ones(
    only_deepseek_has_credentials: None, parent: CodingSession
) -> None:
    runtime = parent.extension_runtime

    result = await _agent_tool(runtime).execute(
        "call-1",
        {
            "prompt": "p",
            "description": "d",
            "run_in_background": True,
            "provider": "no-such-provider",
        },
    )

    assert "Unknown provider: no-such-provider" in result.text
    assert "Providers this session can use: deepseek." in result.text
    assert "started" not in result.text
    await _assert_no_run(runtime)


async def test_unknown_model_fails_the_call_and_lists_configured_models(
    only_deepseek_has_credentials: None, parent: CodingSession
) -> None:
    runtime = parent.extension_runtime

    result = await _agent_tool(runtime).execute(
        "call-1",
        {
            "prompt": "p",
            "description": "d",
            "provider": "deepseek",
            "model": "made-up-model",
        },
    )

    assert "Model is not configured for provider deepseek" in result.text
    assert "Available models:" in result.text
    await _assert_no_run(runtime)


async def test_provider_without_credentials_fails_the_call(
    only_deepseek_has_credentials: None, parent: CodingSession
) -> None:
    runtime = parent.extension_runtime

    result = await _agent_tool(runtime).execute(
        "call-1",
        {
            "prompt": "p",
            "description": "d",
            "run_in_background": True,
            "provider": "anthropic",
        },
    )

    assert "Provider anthropic has no credentials" in result.text
    assert "Providers this session can use: deepseek." in result.text
    await _assert_no_run(runtime)


async def test_schedule_checks_the_provider_too(
    only_deepseek_has_credentials: None, parent: CodingSession
) -> None:
    runtime = parent.extension_runtime
    await parent.emit_pending_session_start()

    result = await _agent_tool(runtime).execute(
        "call-1",
        {"prompt": "p", "description": "d", "schedule": "5m", "provider": "xai"},
    )

    assert "Provider xai has no credentials" in result.text
    await runtime.emit_session_shutdown("quit")


async def test_parent_provider_skips_the_credential_check(
    only_deepseek_has_credentials: None,
    parent: CodingSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Provider "fake" is configured nowhere and has no credentials; the parent
    # is using it, so it works.
    created = _fake_children(monkeypatch)

    result = await _agent_tool(parent.extension_runtime).execute(
        "call-1", {"prompt": "p", "description": "d"}
    )
    assert "done" in result.text
    assert created == [("fake", "fake")]


async def test_late_setup_failure_writes_a_stub_transcript(tmp_path: Path) -> None:
    runtime = _load_runtime(tmp_path)
    session = RecordingSession(tmp_path)
    runtime.bind(session)

    def failing_create(provider_name, model, thinking_level):  # noqa: ANN001, ANN202
        raise RuntimeError("Missing OpenAI Codex OAuth credentials")

    PROVIDER_HOOKS.create = failing_create

    result = await _agent_tool(runtime).execute(
        "call-1", {"prompt": "Do it", "description": "d", "run_in_background": True}
    )
    assert "Agent started in background." in result.text

    await _wait_for(lambda: session.followed_up)
    note = session.followed_up[0]
    assert "<status>error</status>" in note
    output_path = Path(
        note.split("<output-file>", 1)[1].split("</output-file>", 1)[0]
    )
    entries = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert [entry["type"] for entry in entries] == ["user", "error"]
    assert entries[0]["message"]["content"] == "Do it"
    assert "Missing OpenAI Codex OAuth credentials" in entries[1]["message"]["content"]


def test_provider_and_model_schema_discourage_guessing(tmp_path: Path) -> None:
    runtime = _load_runtime(tmp_path)
    tool = next(tool for tool in runtime.extension_tools if tool.name == "agent")
    properties = tool.parameters["properties"]
    provider_text = properties["provider"]["description"]
    model_text = properties["model"]["description"]
    assert "never guess" in provider_text
    assert "never guess" in model_text
    assert "the error names the ones that work" in provider_text


async def test_other_provider_gets_its_own_default_model(
    only_deepseek_has_credentials: None,
    parent: CodingSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _fake_children(monkeypatch)

    # The parent runs model "fake" on provider "fake". That model is not
    # configured for deepseek, so deepseek runs its own default model.
    result = await _agent_tool(parent.extension_runtime).execute(
        "call-1", {"prompt": "p", "description": "d", "provider": "deepseek"}
    )
    assert "done" in result.text
    default = load_provider_settings().get_provider("deepseek").default_model
    assert created == [("deepseek", default)]


async def test_a_provider_an_extension_registered_runs_a_subagent(
    only_deepseek_has_credentials: None, parent: CodingSession
) -> None:
    # Tau's provider settings never hold an extension's provider; the session's
    # registry does, and makes the child's provider from it.
    made: list[str] = []

    class LocalProvider(FakeProvider):
        """A runtime Tau owns has to close."""

        async def aclose(self) -> None:
            pass

    def factory(context: object, model: ProviderModel) -> FakeProvider:
        made.append(model.id)
        return LocalProvider([_text_stream("local done")])

    parent.extension_runtime.provider_registry.register(
        "test-local",
        DynamicProvider(
            id="local",
            display_name="Local",
            models=(ProviderModel("tiny"),),
            default_model="tiny",
            runtime_factory=factory,  # type: ignore[arg-type]
        ),
    )

    result = await _agent_tool(parent.extension_runtime).execute(
        "call-1", {"prompt": "p", "description": "d", "provider": "local"}
    )

    assert "local done" in result.text
    assert made == ["tiny"]


async def test_providers_come_from_the_sessions_settings_not_tau_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The session was given settings that its TAU_HOME does not hold.
    monkeypatch.setenv("TAU_HOME", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("LAB_API_KEY", "sk-test")
    lab = OpenAICompatibleProviderConfig(
        name="lab",
        api_key_env="LAB_API_KEY",
        credential_name=None,
        models=("lab-model",),
        default_model="lab-model",
        base_url="http://localhost:9/v1",
    )
    session = await _parent_session(tmp_path, ProviderSettings(providers=(lab,)))
    created = _fake_children(monkeypatch)
    try:
        result = await _agent_tool(session.extension_runtime).execute(
            "call-1", {"prompt": "p", "description": "d", "provider": "lab"}
        )
    finally:
        await session.aclose()

    assert "done" in result.text, result.text
    assert created == [("lab", "lab-model")]


async def test_a_child_reads_credentials_from_the_parents_home(
    only_deepseek_has_credentials: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child, and so its own children, find what the parent's home holds,
    not what `TAU_HOME` does: here a key for anthropic."""
    monkeypatch.setenv("TAU_HOME", str(tmp_path / "elsewhere"))
    home = replace(
        _paths(tmp_path),
        paths=TauPaths(home=tmp_path / "home-tau", agents_home=tmp_path / "home-agents"),
    )
    FileCredentialStore(credentials_path(home.paths)).set("anthropic", "sk-test")
    parent = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            provider_name="fake",
            provider_settings=load_provider_settings(home.paths),
            session_id="parent",
            system="You are Tau.",
            cwd=tmp_path,
            storage=JsonlSessionStorage(tmp_path / "parent.jsonl"),
            resource_paths=home,
            extension_paths=(EXTENSION_DIR,),
        )
    )
    try:
        assert "anthropic" in parent.available_providers
        _fake_children(monkeypatch)
        module = _extension_module()
        sessions = _record_child_sessions(module, monkeypatch)

        result = await _agent_tool(parent.extension_runtime).execute(
            "call-1", {"prompt": "p", "description": "d"}
        )

        assert "done" in result.text
        [child] = sessions
        assert child.resource_paths.paths == home.paths  # type: ignore[attr-defined]
        assert "anthropic" in child.available_providers  # type: ignore[attr-defined]
    finally:
        await parent.aclose()
