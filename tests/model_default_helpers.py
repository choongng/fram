"""A session whose models have saved default thinking levels, for the Models dialog tests."""

from pathlib import Path

import pytest

from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import (
    CodingSession,
    CodingSessionConfig,
    ModelChoice,
    OpenAICompatibleProviderConfig,
    ProviderSettings,
    TauPaths,
    TauResourcePaths,
)

_OPENAI_PLAIN = ModelChoice("openai", "plain")


def _thinking_provider(
    name: str,
    models: tuple[str, ...],
    thinking_models: tuple[str, ...],
    thinking_defaults: dict[str, str] | None = None,
) -> OpenAICompatibleProviderConfig:
    return OpenAICompatibleProviderConfig(
        name=name,
        api_key_env="OPENAI_API_KEY",
        credential_name=None,
        models=models,
        default_model=models[0],
        thinking_levels=("low", "high"),
        thinking_models=thinking_models,
        thinking_default="low",
        thinking_parameter="reasoning_effort",
        thinking_defaults=thinking_defaults or {},  # type: ignore[arg-type]
    )


async def model_default_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    thinking_defaults: dict[str, str] | None = None,
    persist_provider_settings: bool = True,
    start: ModelChoice = _OPENAI_PLAIN,
) -> tuple[CodingSession, TauPaths]:
    """A session on `start`, with the home it saves provider settings in.

    `openai` serves `plain`, which has no thinking levels, and `reasoner`,
    whose saved defaults are `thinking_defaults`. `other` serves `plain`
    and `deep`, which offers the same levels as `reasoner`. Both providers
    default to `low`.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model=start.model,
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name=start.provider_name,
            provider_settings=ProviderSettings(
                default_provider="openai",
                providers=(
                    _thinking_provider(
                        "openai", ("plain", "reasoner"), ("reasoner",), thinking_defaults
                    ),
                    _thinking_provider("other", ("plain", "deep"), ("deep",)),
                ),
            ),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
            persist_provider_settings=persist_provider_settings,
        )
    )
    return session, tau_paths
